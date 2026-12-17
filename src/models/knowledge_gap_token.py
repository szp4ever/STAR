import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GapDetector(nn.Module):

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
        self._entropy_reg: torch.Tensor = torch.tensor(0.0)

    def forward(self, visual: torch.Tensor, question_embeds: torch.Tensor) -> torch.Tensor:
        vis_mean = self.vis_proj(visual.mean(dim=1))
        txt_mean = self.txt_proj(question_embeds.mean(dim=1))
        fused = F.normalize(vis_mean, dim=-1) + F.normalize(txt_mean, dim=-1)

        sim = F.cosine_similarity(
            fused.unsqueeze(1), self.prototypes.unsqueeze(0), dim=-1
        )
        attn = F.softmax(sim, dim=-1)
        entropy = -(attn * (attn + 1e-9).log()).sum(dim=-1)
        max_ent = math.log(self.prototypes.size(0))
        self._entropy_reg = (entropy / max_ent).mean()

        gap_score = self.gap_head(fused).squeeze(-1).sigmoid()
        return gap_score


class KnowledgeGapTokenModule(nn.Module):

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

        self.gap_type_embed = nn.Parameter(torch.randn(1, 1, vis_dim) * 0.02)

        self.pos_enc = nn.Embedding(num_tokens, 256)
        self.pos_proj = nn.Linear(256, vis_dim)

        self.injection_scale = nn.Parameter(torch.ones(1))

    def forward(
        self,
        visual: torch.Tensor,
        score_map: torch.Tensor,
        question_embeds: torch.Tensor,
    ):
        B, N, C = visual.shape
        gap_score = self.detector(visual, question_embeds)

        n_gap = min(self.max_gap_tokens, N)

        pos_ids = torch.arange(N, device=visual.device)
        pos_embed = self.pos_proj(self.pos_enc(pos_ids))

        scores_flat = score_map.squeeze(-1)

        _, gap_indices = scores_flat.topk(n_gap, dim=-1, largest=True)

        gap_embed = (self.gap_type_embed + pos_embed[gap_indices].mean(dim=1, keepdim=True)
                     ).expand(B, n_gap, C).to(visual.dtype)

        gap_weight = self.injection_scale.abs()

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
