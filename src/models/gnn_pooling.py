"""
GNNTokenSelector: Question-aware visual token reweighting with self-attention
and distillation loss.

Architecture:
    CLIP tokens (B, 576, 1024) -> proj -> 2D sinusoidal PE (24x24)
    -> Self-Attention (4 heads, QK-LayerNorm) -> Scorer -> sigmoid
    -> score_map (B, 576, 1) — soft weights for soft-merge modulation

Loss design (v14):
    Distillation loss (primary training signal):
        KL(softmax(score_map * λ_t) || pseudo_label)
        where pseudo_label is the FlashVLM-style fused score computed in
        GNNLLaVA.patched_get_image_features:
            pseudo = 0.7 * S_cross_modal + 0.3 * S_clip_cls
            S_cross_modal = cosine(proj(visual), text_embed) in LLM space
            S_clip_cls    = CLIP CLS min-entropy head attention
        λ_t is the curriculum temperature, linearly annealed from
        lambda_t_start to lambda_t_end over lambda_t_warmup_steps.
        Early training (λ_t small): KL loss is weak, lm_loss dominates,
        GNN learns not to destroy token information.
        Late training (λ_t large): KL loss is strong, GNN is forced to
        match the FlashVLM score distribution, score_map develops structure.

    Diversity loss (secondary, anti-saturation):
        Binary entropy of score_map.  Maximising entropy prevents score_map
        from collapsing to all-0 or all-1.
        div_loss = -H(score_map).mean()   [negative entropy, minimise → max H]

QK-LayerNorm (v8, unchanged):
    Normalizes Q and K per head before attention dot-product.
    Prevents attention score explosion and entropy collapse.
    Validated: attn entropy 81% -> 91%, ao_erank 27 -> 34 (validate_v8.py).

instNorm: REMOVED in v14.
    Diagnosis (2026-05-22): FlashVLM pseudo-label is nearly question-agnostic
    (cross_q_corr=0.98), so instNorm-induced question-awareness cannot be
    supervised by the pseudo-label.  Removing instNorm simplifies the
    gradient path and avoids unsupervised score_map variation across questions.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------
# 2-D sinusoidal positional encoding (unchanged from v8)
# ------------------------------------------------------------------

def _sinusoidal_2d_pe(H: int, W: int, dim: int, device) -> torch.Tensor:
    """Return (H*W, dim) sinusoidal 2-D positional encoding."""
    assert dim % 4 == 0, "dim must be divisible by 4 for 2-D sin/cos PE"
    half = dim // 2
    div  = torch.exp(
        torch.arange(0, half, 2, device=device).float()
        * -(math.log(10000.0) / half)
    )
    pos_h = torch.arange(H, device=device).float().unsqueeze(1)  # (H, 1)
    pos_w = torch.arange(W, device=device).float().unsqueeze(1)  # (W, 1)

    pe_h = torch.zeros(H, half, device=device)
    pe_h[:, 0::2] = torch.sin(pos_h * div)
    pe_h[:, 1::2] = torch.cos(pos_h * div)

    pe_w = torch.zeros(W, half, device=device)
    pe_w[:, 0::2] = torch.sin(pos_w * div)
    pe_w[:, 1::2] = torch.cos(pos_w * div)

    # Broadcast: (H, W, dim)
    pe = torch.cat([
        pe_h.unsqueeze(1).expand(H, W, half),
        pe_w.unsqueeze(0).expand(H, W, half),
    ], dim=-1)
    return pe.view(H * W, dim)


# ------------------------------------------------------------------
# GNNTokenSelector
# ------------------------------------------------------------------

class GNNTokenSelector(nn.Module):
    """
    Lightweight GNN-style token scorer.

    Parameters
    ----------
    in_dim : int
        Dimension of CLIP visual tokens (1024 for ViT-L/14).
    text_dim : int
        Dimension of LLM text embeddings (5120 for LLaVA-1.5-13B).
    hidden_dim : int
        Internal hidden dimension (default 512).
    lambda_coverage : float
        Kept for checkpoint compatibility; unused in v14.
    """

    def __init__(
        self,
        in_dim:    int   = 1024,
        text_dim:  int   = 5120,
        hidden_dim: int  = 512,
        lambda_coverage: float = 0.1,   # compat only
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Visual projection: CLIP dim -> hidden_dim
        self.proj = nn.Linear(in_dim, hidden_dim, bias=True)

        # Self-attention with QK-LayerNorm (4 heads)
        self.attn      = nn.MultiheadAttention(hidden_dim, num_heads=4,
                                               batch_first=True)
        self.q_norm    = nn.LayerNorm(hidden_dim // 4)
        self.k_norm    = nn.LayerNorm(hidden_dim // 4)
        self.attn_norm = nn.LayerNorm(hidden_dim)

        # Output projection
        self.out_proj  = nn.Linear(hidden_dim, hidden_dim, bias=True)

        # Text projection: text_dim -> hidden_dim (for question context)
        self.text_proj = nn.Linear(text_dim, hidden_dim, bias=True)

        # Scorer: hidden_dim -> 1, sigmoid output
        # No LayerNorm before scorer — LN fixes input variance and caps score_map
        # dynamic range, preventing score_std from growing with training.
        # Instead, scorer.2 is initialized with larger std=0.3 to widen initial
        # logit range (~[-1,1] vs default ~[-0.1,0.1]), giving strong KL gradient
        # signal from the start without capping the output range.
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1, bias=True),
        )
        nn.init.normal_(self.scorer[2].weight, mean=0.0, std=0.3)
        nn.init.constant_(self.scorer[2].bias, 0.0)

        # Kept for compat
        self.lambda_coverage = lambda_coverage

    def _qk_norm_attn(self, x: torch.Tensor) -> torch.Tensor:
        """Self-attention with per-head QK-LayerNorm."""
        B, N, D = x.shape
        H = self.attn.num_heads
        head_dim = D // H

        # Project to Q, K, V
        qkv_weight = self.attn.in_proj_weight   # (3D, D)
        qkv_bias   = self.attn.in_proj_bias     # (3D,)
        qkv = F.linear(x, qkv_weight, qkv_bias)  # (B, N, 3D)
        q, k, v = qkv.chunk(3, dim=-1)           # each (B, N, D)

        # Reshape to (B, H, N, head_dim) for per-head norm
        q = q.view(B, N, H, head_dim).transpose(1, 2)  # (B, H, N, head_dim)
        k = k.view(B, N, H, head_dim).transpose(1, 2)
        v = v.view(B, N, H, head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        # Scaled dot-product attention
        scale = math.sqrt(head_dim)
        attn_w = torch.softmax((q @ k.transpose(-2, -1)) / scale, dim=-1)
        out = (attn_w @ v)                              # (B, H, N, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, N, D)  # (B, N, D)

        # Output projection
        out = F.linear(out, self.attn.out_proj.weight,
                       self.attn.out_proj.bias)
        return out

    def forward(
        self,
        visual:          torch.Tensor,           # (B, 576, in_dim)  float32
        question_embeds: torch.Tensor,           # (B, T, text_dim)  float32
        cls_attn:        torch.Tensor = None,    # kept for call-site compat, unused
        pseudo_label:    torch.Tensor = None,    # (B, 576) float32, [0,1] range
        lambda_t:        float        = 1.0,     # curriculum temperature
    ) -> tuple:
        """
        Returns
        -------
        score_map   : (B, 576, 1)  sigmoid scores
        div_loss    : scalar       diversity loss (negative binary entropy)
        zero        : scalar zero  (contrast_loss slot, kept for compat)
        distill_loss: scalar       KL distillation loss (0 if pseudo_label is None)
        """
        B, N, _ = visual.shape

        # --- Visual branch ---
        x = self.proj(visual)                          # (B, 576, hidden_dim)
        pe = _sinusoidal_2d_pe(24, 24, self.hidden_dim, visual.device)
        x = x + pe.unsqueeze(0)                        # broadcast over batch

        # --- Question context (mean-pooled, projected) ---
        q_ctx = self.text_proj(question_embeds.mean(dim=1, keepdim=True))  # (B, 1, hidden_dim)
        x = x + q_ctx                                  # broadcast over tokens

        # --- Self-attention with QK-LayerNorm ---
        attn_out = self._qk_norm_attn(x)               # (B, 576, hidden_dim)
        attn_out = self.attn_norm(attn_out)

        # --- Output projection + residual ---
        x = x + self.out_proj(attn_out)                # (B, 576, hidden_dim)

        # --- Scorer ---
        score_logits = self.scorer(x)                      # (B, 576, 1)
        score_map    = torch.sigmoid(score_logits)         # (B, 576, 1)

        # --- Diversity loss: maximise binary entropy of score_map ---
        # div_loss = -H(score_map).mean()  (negative entropy)
        # Minimising div_loss = maximising entropy = preventing saturation.
        # Binary entropy has large gradients at saturation (p→0 or p→1),
        # which prevents score_map from getting stuck at all-0 or all-1.
        score_flat = score_map.squeeze(-1).clamp(1e-6, 1 - 1e-6)  # (B, N)
        entropy    = -(score_flat * score_flat.log()
                       + (1 - score_flat) * (1 - score_flat).log())  # (B, N)
        div_loss   = -entropy.mean()

        zero = score_logits.new_zeros(1).squeeze()

        # --- Distillation loss: KL(softmax(score_map * λ_t) || pseudo_label) ---
        # pseudo_label is the FlashVLM-style fused score (values in [0,1]).
        # λ_t is the curriculum temperature: small early (weak signal, lm_loss
        # dominates), large later (strong signal, GNN forced to match pseudo).
        # KL divergence is computed in log-space for numerical stability.
        if pseudo_label is not None:
            sm_sq  = score_map.squeeze(-1)                          # (B, 576)
            pred   = F.log_softmax(sm_sq * lambda_t, dim=-1)       # (B, 576)
            tgt    = F.softmax(pseudo_label * lambda_t, dim=-1).detach()  # (B, 576)
            distill_loss = F.kl_div(pred, tgt, reduction='batchmean')
        else:
            distill_loss = zero

        return score_map, div_loss, zero, distill_loss
