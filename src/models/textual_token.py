"""
Knowledge-gap driven textual token enhancement.

This module implements only the textual-token branch described in the paper:

    reweighted visual tokens + question tokens
        -> cross-conditioned summaries
        -> latent knowledge-gap token and gap intensity
        -> prototype-bank based continuous knowledge tokens
        -> append/insert into the text stream

It is intentionally standalone. Importing this file does not patch or change
the existing visual-token path, training loop, configs, or package exports.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _masked_mean(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    dim: int = 1,
    eps: float = 1e-6,
) -> torch.Tensor:
    if mask is None:
        return x.mean(dim=dim)
    w = mask.to(dtype=x.dtype, device=x.device).unsqueeze(-1)
    return (x * w).sum(dim=dim) / w.sum(dim=dim).clamp(min=eps)


class CrossConditionedAttnPool(nn.Module):
    """
    Attention-pool one token set while conditioning it on another token set.

    For Eq. (13) in the paper:
        u_v = AttnPool(Proj_v(V_hat), T)
        u_t = AttnPool(T, Proj_v(V_hat))

    The module first lets query tokens attend to context tokens, then predicts
    a scalar pooling score for every query token and returns a weighted sum.
    """

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.fuse = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.LayerNorm(dim),
        )
        self.pool_score = nn.Linear(dim, 1)

    def forward(
        self,
        query_tokens: torch.Tensor,
        context_tokens: torch.Tensor,
        query_mask: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key_padding_mask = None
        if context_mask is not None:
            key_padding_mask = ~context_mask.to(dtype=torch.bool, device=context_tokens.device)

        attended, _ = self.attn(
            self.query_norm(query_tokens),
            self.context_norm(context_tokens),
            self.context_norm(context_tokens),
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        fused = self.fuse(torch.cat([query_tokens, attended], dim=-1))
        logits = self.pool_score(fused).squeeze(-1)

        if query_mask is not None:
            query_mask = query_mask.to(dtype=torch.bool, device=query_tokens.device)
            logits = logits.masked_fill(~query_mask, torch.finfo(logits.dtype).min)

        weights = torch.softmax(logits.float(), dim=-1).to(dtype=query_tokens.dtype)
        summary = torch.bmm(weights.unsqueeze(1), fused).squeeze(1)
        return summary, weights


@dataclass
class TextualTokenOutput:
    enhanced_text_embeds: torch.Tensor
    knowledge_tokens: torch.Tensor
    gap_token: torch.Tensor
    gap_score: torch.Tensor
    gap_loss: torch.Tensor
    token_sparsity_loss: torch.Tensor
    prototype_weights: torch.Tensor
    recruitment_weights: torch.Tensor
    visual_pool_weights: torch.Tensor
    text_pool_weights: torch.Tensor


class KnowledgeGapTextTokenModule(nn.Module):
    """
    Paper-aligned textual-token branch.

    Args:
        visual_dim: Dimension of reweighted visual tokens before projection.
            Use 1024 for CLIP ViT-L/14 tokens from the current visual branch.
        text_dim: LLM embedding dimension, e.g. 4096 for LLaVA-1.5-7B and
            5120 for LLaVA-1.5-13B.
        num_prototypes: Prototype-bank size N_b in Eq. (17). These become
            continuous knowledge-token identities.
        num_heads: Cross-attention heads used by AttnPool.
        prototype_temperature: tau_b in Eq. (18).
        recruitment_threshold: eta in Eq. (21).
        recruitment_temperature: tau_omega in Eq. (21).
        lambda_tok: Weight for the sparse recruitment regularizer.
        gate_by_gap: Optional practical gate. False keeps Eq. (22) faithful:
            [T; k0; {omega_m k_m}]. True additionally scales generated tokens
            by the estimated gap score.
    """

    def __init__(
        self,
        visual_dim: int = 1024,
        text_dim: int = 4096,
        hidden_dim: Optional[int] = None,
        num_prototypes: int = 16,
        num_heads: int = 8,
        dropout: float = 0.0,
        prototype_temperature: float = 0.07,
        recruitment_threshold: float = 0.5,
        recruitment_temperature: float = 0.1,
        lambda_tok: float = 0.01,
        gate_by_gap: bool = False,
    ):
        super().__init__()
        hidden_dim = hidden_dim or text_dim
        self.text_dim = text_dim
        self.num_prototypes = num_prototypes
        self.prototype_temperature = prototype_temperature
        self.recruitment_threshold = recruitment_threshold
        self.recruitment_temperature = recruitment_temperature
        self.lambda_tok = lambda_tok
        self.gate_by_gap = gate_by_gap

        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, text_dim),
            nn.LayerNorm(text_dim),
        )
        self.visual_pool = CrossConditionedAttnPool(text_dim, num_heads, dropout)
        self.text_pool = CrossConditionedAttnPool(text_dim, num_heads, dropout)

        self.gap_proj = nn.Sequential(
            nn.Linear(text_dim * 4, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, text_dim),
            nn.LayerNorm(text_dim),
        )
        self.gap_head = nn.Linear(text_dim, 1)

        self.prototype_bank = nn.Parameter(torch.randn(num_prototypes, text_dim) * 0.02)
        self.gap_query_proj = nn.Linear(text_dim, text_dim, bias=False)
        self.prototype_key_proj = nn.Linear(text_dim, text_dim, bias=False)

        self.token_mlp = nn.Sequential(
            nn.Linear(text_dim * 5, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, text_dim),
        )
        self.token_norm = nn.LayerNorm(text_dim)

    def forward(
        self,
        reweighted_visual_tokens: torch.Tensor,
        question_embeds: torch.Tensor,
        visual_mask: Optional[torch.Tensor] = None,
        question_mask: Optional[torch.Tensor] = None,
        base_confidence: Optional[torch.Tensor] = None,
    ) -> TextualTokenOutput:
        question_float = question_embeds.float()
        visual_text = self.visual_proj(reweighted_visual_tokens.float())

        u_v, visual_pool_weights = self.visual_pool(
            visual_text,
            question_float,
            query_mask=visual_mask,
            context_mask=question_mask,
        )
        u_t, text_pool_weights = self.text_pool(
            question_float,
            visual_text,
            query_mask=question_mask,
            context_mask=visual_mask,
        )

        gap_features = torch.cat([u_t, u_v, u_t - u_v, u_t * u_v], dim=-1)
        gap_token = self.gap_proj(gap_features)
        gap_score = torch.sigmoid(self.gap_head(gap_token)).squeeze(-1)

        gap_loss = gap_token.new_zeros(())
        if base_confidence is not None:
            target = (1.0 - base_confidence.to(gap_score.device, gap_score.dtype)).detach()
            gap_loss = F.mse_loss(gap_score, target)

        proto = self.prototype_bank.to(dtype=gap_token.dtype, device=gap_token.device)
        q = F.normalize(self.gap_query_proj(gap_token), dim=-1)
        k = F.normalize(self.prototype_key_proj(proto), dim=-1)
        proto_logits = q @ k.t()
        proto_weights = torch.softmax(
            proto_logits / max(self.prototype_temperature, 1e-6),
            dim=-1,
        )

        B = gap_token.shape[0]
        proto_b = proto.unsqueeze(0).expand(B, -1, -1)
        gap_b = gap_token.unsqueeze(1).expand(-1, self.num_prototypes, -1)
        uv_b = u_v.unsqueeze(1).expand_as(gap_b)
        ut_b = u_t.unsqueeze(1).expand_as(gap_b)
        weighted_proto = proto_weights.unsqueeze(-1).to(proto_b.dtype) * proto_b

        token_input = torch.cat([gap_b, proto_b, uv_b, ut_b, weighted_proto], dim=-1)
        delta = self.token_mlp(token_input)
        candidate_tokens = self.token_norm(proto_b + delta)

        recruitment_weights = torch.sigmoid(
            (proto_weights - self.recruitment_threshold)
            / max(self.recruitment_temperature, 1e-6)
        ).to(candidate_tokens.dtype)

        token_scale = recruitment_weights.unsqueeze(-1)
        if self.gate_by_gap:
            token_scale = token_scale * gap_score.view(B, 1, 1).to(candidate_tokens.dtype)
        knowledge_tokens = token_scale * candidate_tokens

        enhanced_text_embeds = torch.cat(
            [question_float, gap_token.unsqueeze(1), knowledge_tokens],
            dim=1,
        )
        token_sparsity_loss = recruitment_weights.mean() * self.lambda_tok

        return TextualTokenOutput(
            enhanced_text_embeds=enhanced_text_embeds,
            knowledge_tokens=knowledge_tokens,
            gap_token=gap_token,
            gap_score=gap_score,
            gap_loss=gap_loss,
            token_sparsity_loss=token_sparsity_loss,
            prototype_weights=proto_weights,
            recruitment_weights=recruitment_weights,
            visual_pool_weights=visual_pool_weights,
            text_pool_weights=text_pool_weights,
        )


@torch.no_grad()
def sequence_confidence_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    Compute c_base from Eq. (15) using the same labels produced by train_vqa.py.

    c_base is the geometric mean probability of the ground-truth answer tokens
    under the frozen base MLLM. Prompt and inserted-token positions should be
    masked with ignore_index.
    """
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid = shift_labels.ne(ignore_index)
    safe_labels = shift_labels.masked_fill(~valid, 0)

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    token_logp = token_logp.masked_fill(~valid, 0.0)

    lengths = valid.sum(dim=1).clamp(min=1)
    mean_logp = token_logp.sum(dim=1) / lengths
    return mean_logp.exp()


def insert_text_tokens(
    inputs_embeds: torch.Tensor,
    insert_tokens: torch.Tensor,
    insert_positions: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    labels: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Insert continuous textual tokens into an embedding sequence.

    This helper is for future integration with the existing LLaVA forward path.
    It does not call or mutate any model. For the current dataset format, pass
    an insert position just before the answer span so generated knowledge tokens
    are part of the prompt context and their labels are ignored.
    """
    B, T, D = inputs_embeds.shape
    K = insert_tokens.shape[1]
    device = inputs_embeds.device
    insert_positions = insert_positions.to(device=device, dtype=torch.long).clamp(0, T)

    new_embeds = inputs_embeds.new_zeros(B, T + K, D)
    new_mask = None
    if attention_mask is not None:
        new_mask = attention_mask.new_zeros(B, T + K)
    new_labels = None
    if labels is not None:
        new_labels = labels.new_full((B, T + K), ignore_index)

    for b in range(B):
        p = int(insert_positions[b].item())
        new_embeds[b, :p] = inputs_embeds[b, :p]
        new_embeds[b, p:p + K] = insert_tokens[b]
        new_embeds[b, p + K:] = inputs_embeds[b, p:]

        if new_mask is not None:
            new_mask[b, :p] = attention_mask[b, :p]
            new_mask[b, p:p + K] = 1
            new_mask[b, p + K:] = attention_mask[b, p:]

        if new_labels is not None:
            new_labels[b, :p] = labels[b, :p]
            new_labels[b, p + K:] = labels[b, p:]

    return new_embeds, new_mask, new_labels
