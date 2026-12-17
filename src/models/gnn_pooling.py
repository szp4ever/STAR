import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sinusoidal_2d_pe(H: int, W: int, dim: int, device) -> torch.Tensor:
    """Return (H*W, dim) sinusoidal 2-D positional encoding."""
    assert dim % 4 == 0, "dim must be divisible by 4 for 2-D sin/cos PE"
    half = dim // 2
    div  = torch.exp(
        torch.arange(0, half, 2, device=device).float()
        * -(math.log(10000.0) / half)
    )
    pos_h = torch.arange(H, device=device).float().unsqueeze(1)
    pos_w = torch.arange(W, device=device).float().unsqueeze(1)

    pe_h = torch.zeros(H, half, device=device)
    pe_h[:, 0::2] = torch.sin(pos_h * div)
    pe_h[:, 1::2] = torch.cos(pos_h * div)

    pe_w = torch.zeros(W, half, device=device)
    pe_w[:, 0::2] = torch.sin(pos_w * div)
    pe_w[:, 1::2] = torch.cos(pos_w * div)

    pe = torch.cat([
        pe_h.unsqueeze(1).expand(H, W, half),
        pe_w.unsqueeze(0).expand(H, W, half),
    ], dim=-1)
    return pe.view(H * W, dim)


class QuestionConditionedAffinityGraph(nn.Module):
    """One message-passing layer on the dense affinity graph in Eqs. (6)–(11)."""

    def __init__(self, visual_dim: int, text_dim: int, hidden_dim: int):
        super().__init__()
        affinity_dim = 64
        self.visual_relevance = nn.Linear(visual_dim, affinity_dim, bias=False)
        self.text_relevance = nn.Linear(text_dim, affinity_dim, bias=False)
        self.text_pool_score = nn.Linear(affinity_dim, 1, bias=False)
        self.node_projection = nn.Linear(hidden_dim, affinity_dim)
        self.score = nn.Linear(affinity_dim, 1, bias=False)
        nn.init.zeros_(self.score.weight)

        coordinates = torch.cartesian_prod(torch.arange(24), torch.arange(24)).float()
        distance_squared = (coordinates[:, None] - coordinates[None, :]).square().sum(dim=-1)
        spatial_sigma = 2.0
        self.register_buffer(
            "spatial_affinity",
            torch.exp(-distance_squared / (2 * spatial_sigma ** 2)),
            persistent=False,
        )

    def affinity(self, visual, question_embeds, question_mask=None):
        question = self.text_relevance(question_embeds)
        pool_logits = self.text_pool_score(question).squeeze(-1)
        if question_mask is not None:
            pool_logits = pool_logits.masked_fill(~question_mask, torch.finfo(pool_logits.dtype).min)
            question = question.masked_fill(~question_mask.unsqueeze(-1), 0.0)
        pooled_question = (pool_logits.softmax(dim=1).unsqueeze(-1) * question).sum(dim=1)

        visual_query = self.visual_relevance(visual)
        relevance = (visual_query @ pooled_question.unsqueeze(-1)).squeeze(-1)
        relevance = torch.sigmoid(relevance / math.sqrt(visual_query.shape[-1]))

        unit_visual = F.normalize(visual, dim=-1)
        semantic = unit_visual @ unit_visual.transpose(-1, -2)
        relevance_pairs = relevance.unsqueeze(-1) * relevance.unsqueeze(-2)
        return ((1.0 + relevance_pairs) * semantic + self.spatial_affinity).softmax(dim=-1)

    def forward(self, visual, visual_features, question_embeds, question_mask=None):
        affinity = self.affinity(visual, question_embeds, question_mask)
        nodes = self.node_projection(visual_features)
        propagated = F.gelu(nodes + affinity @ nodes)
        logits = self.score(propagated)
        return F.log_softmax(logits, dim=1) + math.log(visual.shape[1])


class GNNTokenSelector(nn.Module):

    def __init__(
        self,
        in_dim:    int   = 1024,
        text_dim:  int   = 5120,
        hidden_dim: int  = 512,
        lambda_coverage: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.proj = nn.Linear(in_dim, hidden_dim, bias=True)

        self.attn      = nn.MultiheadAttention(hidden_dim, num_heads=4,
                                               batch_first=True)
        self.q_norm    = nn.LayerNorm(hidden_dim // 4)
        self.k_norm    = nn.LayerNorm(hidden_dim // 4)
        self.attn_norm = nn.LayerNorm(hidden_dim)

        self.out_proj  = nn.Linear(hidden_dim, hidden_dim, bias=True)

        self.text_proj = nn.Linear(text_dim, hidden_dim, bias=True)

        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1, bias=True),
        )
        nn.init.normal_(self.scorer[2].weight, mean=0.0, std=0.3)
        nn.init.constant_(self.scorer[2].bias, 0.0)

        self.lambda_coverage = lambda_coverage
        self.affinity_graph = None

    def enable_affinity_graph(self):
        if self.affinity_graph is None:
            self.affinity_graph = QuestionConditionedAffinityGraph(
                self.proj.in_features, self.text_proj.in_features, self.hidden_dim,
            ).to(device=self.proj.weight.device, dtype=self.proj.weight.dtype)

    def load_selector_state(self, state, strict=True):
        if any(key.startswith("affinity_graph.") for key in state):
            self.enable_affinity_graph()
        else:
            self.affinity_graph = None
        self.load_state_dict(state, strict=strict)

    def _qk_norm_attn(self, x: torch.Tensor) -> torch.Tensor:
        """Self-attention with per-head QK-LayerNorm."""
        B, N, D = x.shape
        H = self.attn.num_heads
        head_dim = D // H

        qkv_weight = self.attn.in_proj_weight
        qkv_bias   = self.attn.in_proj_bias
        qkv = F.linear(x, qkv_weight, qkv_bias)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, N, H, head_dim).transpose(1, 2)
        k = k.view(B, N, H, head_dim).transpose(1, 2)
        v = v.view(B, N, H, head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        scale = math.sqrt(head_dim)
        attn_w = torch.softmax((q @ k.transpose(-2, -1)) / scale, dim=-1)
        out = (attn_w @ v)
        out = out.transpose(1, 2).contiguous().view(B, N, D)

        out = F.linear(out, self.attn.out_proj.weight,
                       self.attn.out_proj.bias)
        return out

    def forward(
        self,
        visual:          torch.Tensor,
        question_embeds: torch.Tensor,
        cls_attn:        torch.Tensor = None,
        pseudo_label:    torch.Tensor = None,
        lambda_t:        float        = 1.0,
        *,
        prompt_mask: torch.Tensor = None,
        question_mask: torch.Tensor = None,
    ) -> tuple:
        B, N, _ = visual.shape

        visual_features = self.proj(visual)
        pe = _sinusoidal_2d_pe(24, 24, self.hidden_dim, visual.device)
        x = visual_features + pe.unsqueeze(0)

        if prompt_mask is None:
            pooled_prompt = question_embeds.mean(dim=1, keepdim=True)
        else:
            weights = prompt_mask.unsqueeze(-1)
            pooled_prompt = (question_embeds * weights).sum(dim=1, keepdim=True)
            pooled_prompt = pooled_prompt / weights.sum(dim=1, keepdim=True).clamp_min(1)
        q_ctx = self.text_proj(pooled_prompt)
        x = x + q_ctx

        attn_out = self._qk_norm_attn(x)
        attn_out = self.attn_norm(attn_out)

        x = x + self.out_proj(attn_out)

        score_logits = self.scorer(x)
        if self.affinity_graph is not None:
            log_multiplier = self.affinity_graph(
                visual, visual_features, question_embeds, question_mask,
            )
            score_logits = score_logits + 0.1 * log_multiplier.tanh()
        score_map    = torch.sigmoid(score_logits)

        score_flat = score_map.squeeze(-1).clamp(1e-6, 1 - 1e-6)
        entropy    = -(score_flat * score_flat.log()
                       + (1 - score_flat) * (1 - score_flat).log())
        div_loss   = -entropy.mean()

        zero = score_logits.new_zeros(1).squeeze()

        if pseudo_label is not None:
            sm_sq  = score_map.squeeze(-1)
            pred   = F.log_softmax(sm_sq * lambda_t, dim=-1)
            tgt    = F.softmax(pseudo_label * lambda_t, dim=-1).detach()
            distill_loss = F.kl_div(pred, tgt, reduction='batchmean')
        else:
            distill_loss = zero

        return score_map, div_loss, zero, distill_loss
