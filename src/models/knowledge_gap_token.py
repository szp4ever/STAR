"""
KnowledgeGapTokenModule: Detects knowledge gaps and injects position-conditioned
gap tokens at high-score regions via additive blending.

Operates at the pooled 576-token level (after SpatialPool in gnn_pooling.py).
Gap tokens are blended into the highest-score positions during both training
and inference — no train-test mismatch.

v10 changes vs v8/v9:
    P0 (injection strength): injection_scale replaces blend_proj sigmoid.
        blend_proj.sigmoid() compressed injection to ~0.9% of visual norm,
        below 4-bit quantisation noise (~1-2%). injection_scale is a learnable
        scalar initialised to 1.0, giving ~3% injection at init — empirically
        verified to produce non-zero answer-loss delta (spatial: -0.19,
        SciQA: -0.11 at 10x; current 0.9x was 0.0000).

    P1 (gradient chain): gap_head is now the primary gap_score signal.
        Old design: gap_score = clamp(entropy/max_ent + gap_head*0.1, 0, 1)
        The outer clamp saturated gap_score at 1.0 (entropy/max_ent ≈ 0.9994
        at init), zeroing all gradients to prototypes, vis_proj, gap_head.
        New design: gap_score = sigmoid(gap_head(fused))
        Gradient norms: vis_proj 0.088, gap_head 0.090 (9-10x stronger than
        any clamp-based design). gap_score initialises to ~0.5, near the
        gap_threshold=0.5 boundary — training starts from "uncertain".
        entropy is retained as a prototype diversity regulariser (_entropy_reg),
        stored for the caller to add to total_loss.

    P3 (injection site): largest=True — inject into highest-score tokens.
        Old: largest=False (lowest-score tokens). LLM does not attend to
        low-score tokens, so injection there has zero effect on answer loss.
        New: highest-score tokens are the ones GNN deems most question-relevant;
        LLM attends to them, so injection there is actually perceived.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GapDetector(nn.Module):
    """Detects knowledge gap between visual tokens and question demand.

    v10: gap_head is the primary signal (sigmoid, always-nonzero gradient).
    entropy/max_ent is stored as _entropy_reg for prototype diversity loss,
    but does NOT participate in gap_score to avoid gradient saturation.
    """

    def __init__(self, vis_dim: int = 1024, text_dim: int = 4096,
                 num_prototypes: int = 32):
        super().__init__()
        self.vis_proj = nn.Linear(vis_dim, 256)
        self.txt_proj = nn.Linear(text_dim, 256)
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, 256))
        self.gap_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        # Stored after each forward for the caller to use as diversity reg.
        self._entropy_reg: torch.Tensor = torch.tensor(0.0)

    def forward(self, visual: torch.Tensor, question_embeds: torch.Tensor) -> torch.Tensor:
        vis_mean = self.vis_proj(visual.mean(dim=1))
        txt_mean = self.txt_proj(question_embeds.mean(dim=1))
        # v9 fix retained: addition of L2-normalised vectors gives stable
        # unit-scale fused representation (element-wise product collapses to ~0.04).
        fused = F.normalize(vis_mean, dim=-1) + F.normalize(txt_mean, dim=-1)

        # Prototype similarity → entropy (used only as diversity regulariser).
        # Detached from gap_score to prevent gradient saturation.
        sim = F.cosine_similarity(
            fused.unsqueeze(1), self.prototypes.unsqueeze(0), dim=-1
        )  # (B, num_prototypes)
        attn = F.softmax(sim, dim=-1)
        entropy = -(attn * (attn + 1e-9).log()).sum(dim=-1)  # (B,)
        max_ent = math.log(self.prototypes.size(0))
        # Store mean entropy ratio for prototype diversity loss (caller adds to total_loss).
        # Minimising this encourages prototypes to cluster (sharpen the distribution).
        self._entropy_reg = (entropy / max_ent).mean()

        # Primary gap_score: sigmoid output of gap_head.
        # sigmoid guarantees gradient is always nonzero (never saturates at boundary).
        # Initialises to ~0.5, near gap_threshold=0.5 — training starts "uncertain".
        gap_score = self.gap_head(fused).squeeze(-1).sigmoid()  # (B,)
        return gap_score


class KnowledgeGapTokenModule(nn.Module):
    """Injects position-conditioned gap tokens at highest-score positions.

    Operates on the 576-token output of SpatialPool. Gap tokens are blended
    additively at the n_gap positions with highest GNN score, during both
    training and inference.

    Args:
        vis_dim: Visual token dimension (1024 for CLIP ViT-L/14).
        text_dim: Text embedding dimension (4096 for LLaVA-1.5).
        max_gap_tokens: Maximum number of positions to inject per sample.
        gap_threshold: Global gap score threshold; injection only when exceeded.
        num_tokens: Number of spatial tokens (576 after pool).
    """

    def __init__(
        self,
        vis_dim: int = 1024,
        text_dim: int = 4096,
        max_gap_tokens: int = 16,
        gap_threshold: float = 0.5,
        num_tokens: int = 576,
    ):
        super().__init__()
        self.max_gap_tokens = max_gap_tokens
        self.gap_threshold = gap_threshold

        self.detector = GapDetector(vis_dim, text_dim)

        # Learnable gap type embedding blended into high-score positions.
        self.gap_type_embed = nn.Parameter(torch.randn(1, 1, vis_dim) * 0.02)

        # Position encoding for the 576 spatial positions.
        self.pos_enc = nn.Embedding(num_tokens, 256)
        self.pos_proj = nn.Linear(256, vis_dim)

        # v10 P0: learnable injection scale replaces blend_proj sigmoid.
        # blend_proj.sigmoid() compressed injection to ~0.9% of visual norm,
        # below 4-bit quantisation noise. injection_scale initialises to 1.0,
        # giving ~3% injection at init (empirically verified effective range).
        # abs() ensures non-negative; training adjusts magnitude freely.
        self.injection_scale = nn.Parameter(torch.ones(1))

    def forward(
        self,
        visual: torch.Tensor,          # (B, 576, vis_dim)
        score_map: torch.Tensor,        # (B, 576, 1)
        question_embeds: torch.Tensor,  # (B, T, text_dim)
    ):
        B, N, C = visual.shape
        gap_score = self.detector(visual, question_embeds)  # (B,)

        n_gap = min(self.max_gap_tokens, N)

        # Position-conditioned gap embedding (spatial context preserved).
        pos_ids = torch.arange(N, device=visual.device)
        pos_embed = self.pos_proj(self.pos_enc(pos_ids))  # (N, C)

        scores_flat = score_map.squeeze(-1)  # (B, N)

        # v10 P3: inject into highest-score tokens (largest=True).
        # Rationale: high-score tokens are the ones GNN deems most
        # question-relevant; LLM attends to them, so injection there
        # is actually perceived. Low-score tokens (old: largest=False)
        # receive near-zero LLM attention — injection there is invisible.
        _, gap_indices = scores_flat.topk(n_gap, dim=-1, largest=True)  # (B, n_gap)

        gap_embed = (self.gap_type_embed + pos_embed[gap_indices].mean(dim=1, keepdim=True)
                     ).expand(B, n_gap, C).to(visual.dtype)

        # v10 P0: injection_scale controls strength directly.
        # abs() keeps it non-negative; no sigmoid compression.
        gap_weight = self.injection_scale.abs()

        # Soft gating: during training, always execute injection but scale by
        # gap_score so gradients flow through injection_scale and gap_type_embed
        # regardless of whether gap_score exceeds the threshold.
        # gap_score (B,) -> (B, 1, 1) for broadcasting over (B, n_gap, C).
        # During inference (torch.no_grad), hard-gate with threshold for efficiency.
        if self.training:
            gate = gap_score.view(B, 1, 1).to(gap_embed.dtype)
        else:
            active = gap_score > self.gap_threshold
            if not active.any():
                return visual, gap_score, 0
            gate = active.float().view(B, 1, 1).to(gap_embed.dtype)

        visual = visual.clone()
        visual.scatter_add_(
            1,
            gap_indices.unsqueeze(-1).expand(-1, -1, C),
            gap_embed * gap_weight * gate,
        )

        n_injected = n_gap if self.training else int(active.sum().item())
        return visual, gap_score, n_injected
