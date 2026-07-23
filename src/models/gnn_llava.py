"""
GNNLLaVA: LLaVA-1.5 + question-aware GNN token reweighting via soft reweight (v16).

Architecture (336x336 input, standard CLIP):
    LlavaProcessor (336x336) -> pixel_values (3,336,336)
    CLIP ViT-L/14 (frozen) -> (B, 576, 1024)
    GNNTokenSelector -> score_map (B, 576, 1)  [sigmoid, range 0-1]
    Soft reweight (v14b):
        weight_i = 1 + alpha * (score_i - 0.5)
        modulated_i = x_i * weight_i
        Preserves all token positions — critical for spatial tasks.
    multi_modal_projector (frozen) -> (B, 576, 4096/5120)
    norm_vision_tokens (fixed target=13.0) — applied during both train and inference
    LLaVA LLM (frozen 4-bit NF4)

Loss design (v16):
    total_loss = lm_loss
               + lambda_distill * distill_loss   (primary, curriculum-annealed)
               + lambda_div     * div_loss        (secondary, anti-saturation)

    distill_loss:
        KL(softmax(score_map * λ_t) || softmax(pseudo_label * λ_t))
        pseudo_label = CLIP CLS attention (last layer, mean over heads)
            entropy ≈ 4.58 nats (effective tokens ~98/576) — meaningful signal.
            Diagnosis: all question-aware signals (cross-modal cosine, FlashVLM)
            have entropy 5.6-6.3 nats (near-uniform), KL gradient too weak.
            CLIP CLS attention is content-aware; question-awareness handled by LLM.
        λ_t linearly annealed from lambda_t_start to lambda_t_end.

    div_loss:
        -H(score_map).mean()  [negative binary entropy]

Changes from v15:
    - AdaptiveVisionNorm REMOVED from training path: train-test mismatch
      (gain=0.031 → norm≈1.5 during training vs target=13.0 at inference)
      caused systematic degradation. Fixed norm=13.0 used for both.
    - pseudo-label redesigned: CLIP CLS attention replaces FlashVLM cosine.
      Diagnosis: FlashVLM/cross-modal cosine entropy=5.6-6.3 nats (near-uniform),
      KL gradient too weak to train GNN. CLIP CLS attention entropy=4.58 nats,
      provides meaningful content-aware saliency signal.
      output_attentions=True triggers SDPA→eager fallback during training only.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, Optional

from .gnn_pooling import GNNTokenSelector


class AdaptiveVisionNorm(nn.Module):
    """
    Learnable RMSNorm after the visual projector (arxiv 2512.08374).

    Initialises gain to text_norm_target / sqrt(D) so that vision token norms
    are brought close to text token norms at init.  A Global Weight
    Compensation (GWC) backward hook rescales gradients by 1/mean(|gain|) to
    prevent vanishing gradients caused by the small initial gain value.

    During training the gain is updated by the optimiser and converges to the
    value that maximises task performance — no manual target_norm needed.
    """

    def __init__(self, dim: int, text_norm_target: float = 0.79):
        super().__init__()
        ginit = text_norm_target / (dim ** 0.5)
        self.gain = nn.Parameter(torch.full((dim,), ginit))
        self.gain.register_hook(self._gwc_hook)

    def _gwc_hook(self, grad: torch.Tensor) -> torch.Tensor:
        g_mean = self.gain.detach().abs().mean().clamp(min=1e-8)
        return grad / g_mean

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6)
        return (x.float() / rms * self.gain).to(x.dtype)


def _windows_safetensors_load_patch():
    if os.name != "nt":
        return None
    v = os.environ.get("GNNLLAVA_DISABLE_WIN_SAFETENSORS_WORKAROUND", "").lower()
    if v in ("1", "true", "yes"):
        return None
    try:
        import safetensors.torch as _st
        _orig = _st.load_file

        def _patched_load_file(filename, device="cpu"):
            return _orig(filename, device="cpu")

        _st.load_file = _patched_load_file
        return _orig
    except Exception:
        return None


def _build_neighbor_index(H: int = 24, W: int = 24) -> torch.Tensor:
    """
    Precompute 8-connected spatial neighbour indices for a H×W token grid.

    Returns: LongTensor of shape (H*W, 8).
    Each row i contains the flat indices of the (up to 8) spatial neighbours
    of token i.  Boundary tokens have fewer than 8 real neighbours; the
    remaining slots are filled by repeating the first real neighbour so that
    the tensor is always dense (no padding / masking needed in soft merge).
    """
    nb = []
    for i in range(H):
        for j in range(W):
            row = []
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    ni, nj = i + di, j + dj
                    if 0 <= ni < H and 0 <= nj < W:
                        row.append(ni * W + nj)
            while len(row) < 8:
                row.append(row[0])
            nb.append(row[:8])
    return torch.tensor(nb, dtype=torch.long)  # (576, 8)


class GNNLLaVA(nn.Module):
    """LLaVA-1.5 + question-aware GNN token reweighting via soft merge (v13)."""

    def __init__(
        self,
        llava_model,
        gnn_topk: int = 288,
        gnn_k_neighbors: int = 8,
        gnn_hidden_dim: int = 512,
        gnn_text_dim: int = 4096,
        lambda_div: float = 0.05,
        lambda_distill: float = 1.0,
        lambda_t_start: float = 0.5,
        lambda_t_end: float = 5.0,
        lambda_t_warmup_steps: int = 9375,
        reweight_alpha: float = 2.0,
        norm_vision_tokens: bool = False,
        vision_token_target_norm: float = 13.0,
        use_adaptive_norm: bool = False,   # v15: learnable AdaptiveVisionNorm
        adaptive_norm_text_target: float = 0.79,  # text token norm ≈ 0.79
        # Legacy params kept for checkpoint / config compat — not used in v14
        max_gap_tokens: int = 16,
        gap_threshold: float = 0.5,
        lambda_gap: float = 0.05,
        lambda_proto: float = 0.01,
        lambda_cov: float = 1.0,
        lambda_qdiv: float = 0.5,
        instNorm_scale: float = 0.0,
        phase2_start: int = 9375,
        alpha_max: float = -1.0,
        **kwargs,
    ):
        super().__init__()
        self.llava = llava_model
        self._lambda_div              = lambda_div
        self._lambda_distill          = lambda_distill
        self._lambda_t_start          = lambda_t_start
        self._lambda_t_end            = lambda_t_end
        self._lambda_t_warmup_steps   = lambda_t_warmup_steps
        self._reweight_alpha          = reweight_alpha
        self._norm_vision_tokens      = norm_vision_tokens
        self._vision_token_target_norm = vision_token_target_norm
        self._use_adaptive_norm       = use_adaptive_norm
        self._global_step             = 0

        _device = next(llava_model.parameters()).device

        self.gnn_selector = GNNTokenSelector(
            in_dim=1024,
            text_dim=gnn_text_dim,
            hidden_dim=gnn_hidden_dim,
            lambda_coverage=0.1,   # kept for compat, unused in v14
        ).to(_device)

        # v15: learnable AdaptiveVisionNorm (replaces fixed target_norm).
        # Only instantiated when use_adaptive_norm=True; otherwise the legacy
        # norm_vision_tokens / vision_token_target_norm path is used.
        if use_adaptive_norm:
            self.adaptive_norm = AdaptiveVisionNorm(
                dim=gnn_text_dim,
                text_norm_target=adaptive_norm_text_target,
            ).to(_device)
        else:
            self.adaptive_norm = None

        # Precompute neighbour index on CPU; moved to GPU on first use.
        self._nb_idx: Optional[torch.Tensor] = None

        self.processor = None  # set by from_pretrained

        # Runtime state (set inside patched get_image_features, read in forward)
        self._last_score_map: Optional[torch.Tensor] = None  # (B, 576, 1)
        self._question_embeds: Optional[torch.Tensor] = None
        self._distill_loss: Optional[torch.Tensor] = None
        self._div_loss: Optional[torch.Tensor] = None
        self._concat_global_proj: Optional[torch.Tensor] = None  # (B, 576, D) saved proj_out

        self._patch_get_image_features()

    # ------------------------------------------------------------------
    # Global step helper (called by training loop each optimiser step)
    # ------------------------------------------------------------------

    def step(self):
        """Call once per optimiser step to advance the global step counter."""
        self._global_step += 1

    # ------------------------------------------------------------------
    # Neighbour index
    # ------------------------------------------------------------------

    def _get_nb_idx(self, device: torch.device) -> torch.Tensor:
        if self._nb_idx is None:
            self._nb_idx = _build_neighbor_index(24, 24)
        if self._nb_idx.device != device:
            self._nb_idx = self._nb_idx.to(device)
        return self._nb_idx

    # ------------------------------------------------------------------
    # Soft merge
    # ------------------------------------------------------------------

    def _soft_reweight(
        self,
        visual: torch.Tensor,     # (B, 576, C) float32
        score_map: torch.Tensor,  # (B, 576, 1) float32
        alpha: float = 2.0,
    ) -> torch.Tensor:
        """
        Soft reweighting: scale each token's features by its score.

        Unlike soft_merge (which replaces low-score tokens with neighbour
        averages and destroys spatial position information), soft_reweight
        preserves ALL tokens at their original positions.  Only the
        magnitude of each token's contribution is modulated.

        Formula:
            weight_i = 1 + alpha * (score_i - 0.5)
            modulated_i = x_i * weight_i

        When score_i = 0.5 (neutral): weight = 1.0, no change.
        When score_i = 1.0 (high):    weight = 1 + alpha/2, amplified.
        When score_i = 0.0 (low):     weight = 1 - alpha/2, attenuated.

        With alpha=2.0: weights range from 0.0 to 2.0.
        With alpha=1.0: weights range from 0.5 to 1.5 (gentler).

        Spatial position information is fully preserved because no token
        is moved or replaced.  This directly benefits spatial_relationship
        and other position-sensitive tasks.

        Returns: (B, 576, C) float32
        """
        sm = score_map.squeeze(-1)                    # (B, 576)
        weight = 1.0 + alpha * (sm - 0.5)            # (B, 576), range [1-α/2, 1+α/2]
        weight = weight.clamp(min=0.0)                # prevent negative weights
        return visual * weight.unsqueeze(-1)          # (B, 576, C)

    # ------------------------------------------------------------------
    # from_pretrained
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(cls, model_path: str, load_4bit: bool = True, **kw):
        from transformers import (
            LlavaForConditionalGeneration, BitsAndBytesConfig, LlavaProcessor,
        )

        _orig = _windows_safetensors_load_patch()

        _gnn_keys = {
            'gnn_topk', 'gnn_k_neighbors', 'gnn_hidden_dim', 'gnn_text_dim',
            'lambda_div', 'lambda_distill',
            'lambda_t_start', 'lambda_t_end', 'lambda_t_warmup_steps',
            'reweight_alpha', 'norm_vision_tokens', 'vision_token_target_norm',
            'use_adaptive_norm', 'adaptive_norm_text_target',
            # legacy compat (accepted but ignored in v14)
            'lambda_qdiv', 'instNorm_scale', 'phase2_start',
            'max_gap_tokens', 'gap_threshold', 'lambda_gap',
            'lambda_proto', 'lambda_cov', 'alpha_max',
        }
        gnn_kw = {k: kw.pop(k) for k in list(kw) if k in _gnn_keys}

        # device_map can be overridden by caller (e.g. {"": rank} for DDP)
        device_map = kw.pop('device_map', 'auto')

        if load_4bit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            llava = LlavaForConditionalGeneration.from_pretrained(
                model_path,
                quantization_config=bnb_cfg,
                device_map=device_map,
                **kw,
            )
        else:
            llava = LlavaForConditionalGeneration.from_pretrained(
                model_path, device_map=device_map, torch_dtype=torch.float16,
                **kw,
            )

        model = cls(llava, **gnn_kw)
        model.processor = LlavaProcessor.from_pretrained(model_path)

        if _orig is not None:
            import safetensors.torch as _st
            _st.load_file = _orig

        return model

    # ------------------------------------------------------------------
    # Monkey-patch: inject GNN + soft merge into image feature pipeline
    # ------------------------------------------------------------------

    def _patch_get_image_features(self):
        _llava = self.llava
        _self  = self

        if hasattr(_llava, '_original_get_image_features'):
            return
        _llava._original_get_image_features = _llava.get_image_features

        def patched_get_image_features(
            pixel_values,
            vision_feature_layer=None,
            vision_feature_select_strategy=None,
        ):
            vfl  = (vision_feature_layer
                    if vision_feature_layer is not None
                    else _llava.config.vision_feature_layer)
            vfss = (vision_feature_select_strategy
                    if vision_feature_select_strategy is not None
                    else _llava.config.vision_feature_select_strategy)

            # ----------------------------------------------------------------
            # CLIP forward: hidden states always; attentions only during training.
            # output_attentions=True triggers SDPA→eager fallback (warning only).
            # ----------------------------------------------------------------
            image_outputs = _llava.vision_tower(
                pixel_values,
                output_hidden_states=True,
                output_attentions=_self.training,
            )
            hidden   = image_outputs.hidden_states[vfl]   # (B, 577, 1024)
            selected = (hidden[:, 1:, :] if vfss == "default"
                        else hidden)                       # (B, 576, 1024)
            selected_fp32 = selected.float()

            q_embeds = _self._question_embeds

            if q_embeds is not None:
                # ------------------------------------------------------------
                # v16 pseudo-label: CLIP CLS attention (content-aware saliency)
                #
                # Diagnosis (2026-05-24): all question-aware signals (cross-modal
                # cosine, FlashVLM) have Shannon entropy 5.6-6.3 nats (near-uniform
                # over 576 tokens) — KL gradient is too weak to train GNN.
                # CLIP CLS attention has entropy 4.58 nats (effective tokens ~98),
                # providing a meaningful training signal.
                # Question-awareness is handled by the LLM, not the GNN.
                # ------------------------------------------------------------
                pseudo_label = None
                if _self.training:
                    with torch.no_grad():
                        # CLIP CLS attention: last layer, mean over heads, CLS→patch
                        # attentions[-1]: (B, heads, 577, 577)
                        # [:, :, 0, 1:]: CLS row, patch columns → (B, heads, 576)
                        cls_attn = image_outputs.attentions[-1][:, :, 0, 1:].mean(1)  # (B, 576)
                        # Already a softmax output (sums to ~1 per head before mean).
                        # Renormalise to get a clean distribution.
                        pseudo_label = cls_attn / cls_attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                        # Power-law sharpening (γ=2.5): amplifies high-attention tokens,
                        # suppresses low-attention tokens. Matches v15 FlashVLM sharpening
                        # intensity, ensuring strong KL gradient signal for GNN training.
                        pseudo_label = pseudo_label ** 2.5
                        pseudo_label = pseudo_label / pseudo_label.sum(dim=-1, keepdim=True).clamp(min=1e-6)

                # ------------------------------------------------------------
                # GNN forward — fp32 for numerical stability
                # No instNorm: raw LLM embeddings passed directly.
                # lm_loss flows freely through score_map → soft_merge (no stop-grad).
                # ------------------------------------------------------------
                # Compute current curriculum temperature λ_t
                t_frac   = min(1.0, _self._global_step
                               / max(1, _self._lambda_t_warmup_steps))
                lambda_t = (_self._lambda_t_start
                            + (_self._lambda_t_end - _self._lambda_t_start) * t_frac)

                with torch.autocast("cuda", enabled=False):
                    score_map, div_loss, _, distill_loss = _self.gnn_selector(
                        selected_fp32,
                        q_embeds.float(),
                        pseudo_label=pseudo_label,
                        lambda_t=lambda_t,
                    )
                    # v14b: soft reweighting (replaces soft_merge).
                    # Preserves all token positions — critical for spatial tasks.
                    modulated = _self._soft_reweight(selected_fp32, score_map,
                                                     alpha=_self._reweight_alpha)

                _self._div_loss      = div_loss
                _self._distill_loss  = distill_loss
                _self._last_score_map = score_map

                proj_out = _llava.multi_modal_projector(modulated.half())

                # v16: fixed norm=13.0 for both training and inference.
                # AdaptiveNorm removed from training path — gain converged to 0.031
                # (norm≈1.5) causing train-test mismatch vs inference target=13.0.
                if _self._norm_vision_tokens:
                    target   = _self._vision_token_target_norm
                    cur_norm = proj_out.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    proj_out = (proj_out.float() / cur_norm * target).to(proj_out.dtype)

                # ── VPT-style concat augmentation (training only, adaptive) ──────
                # Trigger concat only when GNN score_map has sufficient spatial
                # concentration (std > threshold), meaning GNN has identified a
                # clear region of interest worth re-encoding at higher resolution.
                # This naturally implements a curriculum: early training (low std)
                # → concat rarely fires, projector trains normally via lm_loss;
                # later training (higher std) → concat fires more, LLM adapts to
                # 1152 tokens. Threshold 0.015 ≈ midpoint of v15 early-training range.
                score_std_val = score_map.float().std().item()
                if _self.training and score_std_val > 0.015:
                    bbox = _self._get_roi_bbox_from_score_map(score_map)
                    crop_pv = _self._crop_pixel_values(pixel_values, bbox)
                    with torch.no_grad():
                        local_h = _llava.vision_tower(
                            crop_pv, output_hidden_states=True,
                        ).hidden_states[vfl]
                        local_vis = (local_h[:, 1:, :] if vfss == "default"
                                     else local_h).float()
                        local_proj = _llava.multi_modal_projector(local_vis.half())
                        if _self._norm_vision_tokens:
                            ln = local_proj.float().norm(dim=-1, keepdim=True).clamp(1e-6)
                            local_proj = (local_proj.float() / ln * target).to(local_proj.dtype)
                    # Signal to forward() that we have 1152 tokens
                    _self._concat_local_proj  = local_proj            # (B, 576, D)
                    _self._concat_global_proj = proj_out.detach()     # (B, 576, D)
                else:
                    _self._concat_local_proj = None

                return proj_out

            else:
                # No question context: pass through unchanged (e.g. eval)
                _self._div_loss       = torch.tensor(0.0, device=selected.device)
                _self._distill_loss   = torch.tensor(0.0, device=selected.device)
                _self._last_score_map = None
                return _llava.multi_modal_projector(selected)

        _llava.get_image_features = patched_get_image_features

    # ------------------------------------------------------------------
    # Question embedding extraction
    # ------------------------------------------------------------------

    def _extract_question_embeds(
        self, input_ids: torch.Tensor
    ) -> torch.Tensor:
        embed_fn = self.llava.get_input_embeddings()
        with torch.no_grad():
            return embed_fn(input_ids.clamp(min=0))

    # ------------------------------------------------------------------
    # Forward (training)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Concat crop helpers (VPT-style local refinement)
    # ------------------------------------------------------------------

    def _get_roi_bbox_from_score_map(self, score_map: torch.Tensor,
                                     crop_ratio: float = 0.5) -> tuple:
        """
        Convert GNN score_map (B, 576, 1) to a crop bbox in [0,1] coordinates.
        Returns (x1, y1, x2, y2) in [0,1] relative to image size.
        """
        sm = score_map[0, :, 0].float()          # (576,)
        grid = sm.reshape(24, 24)
        cw = max(1, int(24 * crop_ratio))
        ch = max(1, int(24 * crop_ratio))
        # Find window with highest sum
        best_s, best_r, best_c = -1e9, 0, 0
        step = max(1, cw // 2)
        for r in range(0, 24 - ch + 1, step):
            for c in range(0, 24 - cw + 1, step):
                s = grid[r:r+ch, c:c+cw].sum().item()
                if s > best_s:
                    best_s, best_r, best_c = s, r, c
        x1 = best_c / 24.0
        y1 = best_r / 24.0
        x2 = (best_c + cw) / 24.0
        y2 = (best_r + ch) / 24.0
        return (x1, y1, x2, y2)

    def _crop_pixel_values(self, pixel_values: torch.Tensor,
                           bbox: tuple) -> torch.Tensor:
        """
        Crop pixel_values (B, C, H, W) by relative bbox and resize back to (B, C, H, W).
        Uses bilinear interpolation — differentiable, no PIL needed.
        """
        x1, y1, x2, y2 = bbox
        B, C, H, W = pixel_values.shape
        # Convert to pixel coords
        px1 = int(x1 * W); py1 = int(y1 * H)
        px2 = int(x2 * W); py2 = int(y2 * H)
        px2 = max(px2, px1 + 1); py2 = max(py2, py1 + 1)
        cropped = pixel_values[:, :, py1:py2, px1:px2]
        resized = torch.nn.functional.interpolate(
            cropped.float(), size=(H, W), mode='bilinear', align_corners=False
        ).to(pixel_values.dtype)
        return resized

    def _build_concat_inputs_embeds(
        self,
        input_ids:      torch.Tensor,
        global_vis:     torch.Tensor,
        local_vis:      torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        labels:         Optional[torch.Tensor],
    ):
        """
        Build inputs_embeds with [global_576, local_576] visual tokens.
        Returns (inputs_embeds, new_attention_mask, new_labels).
        """
        image_token_id = self.llava.config.image_token_index
        ids = input_ids[0]
        img_pos   = (ids == image_token_id).nonzero(as_tuple=True)[0]
        vis_start = img_pos[0].item()
        vis_end   = vis_start + 576

        embed_fn   = self.llava.get_input_embeddings()
        emb_before = embed_fn(input_ids[:, :vis_start])          # (B, T1, D)
        emb_after  = embed_fn(input_ids[:, vis_end:])            # (B, T2, D)

        # Project both visual token sets (called once, inside concat forward)
        global_proj = self.llava.multi_modal_projector(global_vis.half())  # (B, 576, D)
        local_proj  = self.llava.multi_modal_projector(local_vis.half())   # (B, 576, D)

        # Apply norm to both
        if self._norm_vision_tokens:
            target = self._vision_token_target_norm
            for proj in [global_proj, local_proj]:
                cur_norm = proj.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                proj = (proj.float() / cur_norm * target).to(proj.dtype)

        combined_vis   = torch.cat([global_proj, local_proj], dim=1)  # (B, 1152, D)
        inputs_embeds  = torch.cat([emb_before, combined_vis, emb_after], dim=1)

        # Extend attention_mask
        new_mask = None
        if attention_mask is not None:
            extra = torch.ones(attention_mask.shape[0], 576,
                               dtype=attention_mask.dtype,
                               device=attention_mask.device)
            new_mask = torch.cat([
                attention_mask[:, :vis_start],
                extra,
                attention_mask[:, vis_start:],
            ], dim=1)

        # Extend labels (ignore local visual tokens)
        new_labels = None
        if labels is not None:
            ignore = torch.full((labels.shape[0], 576), -100,
                                dtype=labels.dtype, device=labels.device)
            new_labels = torch.cat([
                labels[:, :vis_start],
                ignore,
                labels[:, vis_start:],
            ], dim=1)

        return inputs_embeds, new_mask, new_labels

    def forward(
        self,
        input_ids:       torch.Tensor,
        pixel_values:    torch.Tensor,
        attention_mask:  Optional[torch.Tensor] = None,
        labels:          Optional[torch.Tensor] = None,
        questions:       Optional[list] = None,
        **kwargs,
    ):
        self._question_embeds   = self._extract_question_embeds(input_ids)
        self._concat_local_proj  = None  # reset; set by patched_get_image_features
        self._concat_global_proj = None  # reset; set by patched_get_image_features

        # Standard forward — patched_get_image_features runs inside.
        # If VPT concat is triggered (training, 50%), it sets _concat_local_proj.
        outputs = self.llava(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            labels=labels,
            **kwargs,
        )

        self._question_embeds = None

        if outputs.loss is not None:
            total_loss = outputs.loss.float()

            # Distillation loss: KL(score_map || pseudo-label)
            # lambda_distill_eff = lambda_distill / λ_t keeps the actual distill
            # weight constant regardless of λ_t, preventing distill_loss from
            # dominating lm_loss as λ_t grows (which causes gradient conflict).
            if (self._distill_loss is not None
                    and isinstance(self._distill_loss, torch.Tensor)
                    and self._distill_loss.requires_grad):
                lambda_t_cur = getattr(self, '_lambda_t', 1.0)
                lambda_distill_eff = self._lambda_distill / max(lambda_t_cur, 1.0)
                total_loss = (total_loss
                              + lambda_distill_eff * self._distill_loss.float())

            # Diversity loss (secondary): anti-saturation, always active.
            if (self._div_loss is not None
                    and isinstance(self._div_loss, torch.Tensor)
                    and self._div_loss.requires_grad):
                total_loss = total_loss + self._lambda_div * self._div_loss.float()

            # ── VPT concat auxiliary loss ────────────────────────────────────
            # patched_get_image_features produced local_proj (no_grad) and stored
            # it in _concat_local_proj.  We now build a second LLM forward with
            # [global_proj_detach, local_proj] as visual tokens and average the
            # two lm_losses.  This exposes the LLM to 1152-token inputs during
            # training, eliminating mismatch at eval time.
            # GNN gradient flows only through the standard forward above.
            if self._concat_local_proj is not None:
                local_proj = self._concat_local_proj  # (B, 576, D), no_grad

                image_token_id = self.llava.config.image_token_index
                ids       = input_ids[0]
                img_pos   = (ids == image_token_id).nonzero(as_tuple=True)[0]
                vis_start = img_pos[0].item()
                vis_end   = vis_start + 576

                # Use the global proj already computed in patched_get_image_features
                # (saved as _concat_global_proj.detach()) — no second forward needed.
                global_proj_d = self._concat_global_proj  # (B, 576, D), detached

                embed_fn      = self.llava.get_input_embeddings()
                emb_before    = embed_fn(input_ids[:, :vis_start])
                emb_after     = embed_fn(input_ids[:, vis_end:])
                combined      = torch.cat([global_proj_d, local_proj], dim=1)
                inputs_embeds = torch.cat([emb_before, combined, emb_after], dim=1)

                B = input_ids.shape[0]
                extra = torch.ones(B, 576, dtype=torch.long, device=input_ids.device)
                new_mask = (torch.cat([attention_mask[:, :vis_start], extra,
                                       attention_mask[:, vis_start:]], dim=1)
                            if attention_mask is not None else None)
                ignore     = torch.full((B, 576), -100,
                                        dtype=labels.dtype, device=labels.device)
                new_labels = (torch.cat([labels[:, :vis_start], ignore,
                                         labels[:, vis_start:]], dim=1)
                              if labels is not None else None)

                concat_out = self.llava.language_model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=new_mask,
                    labels=new_labels,
                )
                if (concat_out.loss is not None
                        and concat_out.loss.requires_grad):
                    total_loss = (total_loss + concat_out.loss.float()) / 2.0

                self._concat_local_proj  = None
                self._concat_global_proj = None

            outputs.loss = total_loss

        return outputs

    # ------------------------------------------------------------------
    # Generate (inference)
    # ------------------------------------------------------------------

    def generate(
        self,
        input_ids:      torch.Tensor,
        pixel_values:   torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        self._question_embeds = self._extract_question_embeds(input_ids)
        out = self.llava.generate(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            **kwargs,
        )
        self._question_embeds = None
        return out

    # ------------------------------------------------------------------
    # Checkpoint save / load
    # ------------------------------------------------------------------

    def load_modules(self, ckpt: Dict[str, Any], strict: bool = True):
        if "gnn_selector" in ckpt:
            self.gnn_selector.load_state_dict(
                ckpt["gnn_selector"], strict=strict,
            )
        if "adaptive_norm" in ckpt and self.adaptive_norm is not None:
            self.adaptive_norm.load_state_dict(ckpt["adaptive_norm"], strict=strict)

    def train(self, mode: bool = True):
        super().train(mode)
        self.llava.eval()           # LLM stays frozen (4-bit NF4)
        self.gnn_selector.train(mode)
        if self.adaptive_norm is not None:
            self.adaptive_norm.train(mode)
        return self

    def eval(self):
        return self.train(False)
