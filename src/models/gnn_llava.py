import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, Optional

from .gnn_pooling import GNNTokenSelector


class AdaptiveVisionNorm(nn.Module):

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
    return torch.tensor(nb, dtype=torch.long)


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
        use_adaptive_norm: bool = False,
        adaptive_norm_text_target: float = 0.79,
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
            lambda_coverage=0.1,
        ).to(_device)

        if use_adaptive_norm:
            self.adaptive_norm = AdaptiveVisionNorm(
                dim=gnn_text_dim,
                text_norm_target=adaptive_norm_text_target,
            ).to(_device)
        else:
            self.adaptive_norm = None

        self._nb_idx: Optional[torch.Tensor] = None

        self.processor = None

        self._last_score_map: Optional[torch.Tensor] = None
        self._question_embeds = None
        self._distill_loss: Optional[torch.Tensor] = None
        self._div_loss: Optional[torch.Tensor] = None
        self._concat_global_proj: Optional[torch.Tensor] = None

        self._patch_get_image_features()

    def step(self):
        """Call once per optimiser step to advance the global step counter."""
        self._global_step += 1

    def _get_nb_idx(self, device: torch.device) -> torch.Tensor:
        if self._nb_idx is None:
            self._nb_idx = _build_neighbor_index(24, 24)
        if self._nb_idx.device != device:
            self._nb_idx = self._nb_idx.to(device)
        return self._nb_idx

    def _soft_reweight(
        self,
        visual: torch.Tensor,
        score_map: torch.Tensor,
        alpha: float = 2.0,
    ) -> torch.Tensor:
        sm = score_map.squeeze(-1)
        weight = 1.0 + alpha * (sm - 0.5)
        weight = weight.clamp(min=0.0)
        return visual * weight.unsqueeze(-1)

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
            'lambda_qdiv', 'instNorm_scale', 'phase2_start',
            'max_gap_tokens', 'gap_threshold', 'lambda_gap',
            'lambda_proto', 'lambda_cov', 'alpha_max',
        }
        gnn_kw = {k: kw.pop(k) for k in list(kw) if k in _gnn_keys}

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

            image_outputs = _llava.vision_tower(
                pixel_values,
                output_hidden_states=True,
                output_attentions=_self.training,
            )
            hidden   = image_outputs.hidden_states[vfl]
            selected = (hidden[:, 1:, :] if vfss == "default"
                        else hidden)
            selected_fp32 = selected.float()

            q_embeds = _self._question_embeds

            if q_embeds is not None:
                pseudo_label = None
                if _self.training:
                    with torch.no_grad():
                        cls_attn = image_outputs.attentions[-1][:, :, 0, 1:].mean(1)
                        pseudo_label = cls_attn / cls_attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                        pseudo_label = pseudo_label ** 2.5
                        pseudo_label = pseudo_label / pseudo_label.sum(dim=-1, keepdim=True).clamp(min=1e-6)

                t_frac   = min(1.0, _self._global_step
                               / max(1, _self._lambda_t_warmup_steps))
                lambda_t = (_self._lambda_t_start
                            + (_self._lambda_t_end - _self._lambda_t_start) * t_frac)

                with torch.autocast("cuda", enabled=False):
                    score_map, div_loss, _, distill_loss = _self._score_visual_tokens(
                        selected_fp32,
                        q_embeds,
                        pseudo_label=pseudo_label,
                        lambda_t=lambda_t,
                    )
                    modulated = _self._soft_reweight(selected_fp32, score_map,
                                                     alpha=_self._reweight_alpha)

                _self._div_loss      = div_loss
                _self._distill_loss  = distill_loss
                _self._last_score_map = score_map

                proj_out = _llava.multi_modal_projector(modulated.half())

                if _self._norm_vision_tokens:
                    target   = _self._vision_token_target_norm
                    cur_norm = proj_out.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    proj_out = (proj_out.float() / cur_norm * target).to(proj_out.dtype)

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
                    _self._concat_local_proj  = local_proj
                    _self._concat_global_proj = proj_out.detach()
                else:
                    _self._concat_local_proj = None

                return proj_out

            else:
                _self._div_loss       = torch.tensor(0.0, device=selected.device)
                _self._distill_loss   = torch.tensor(0.0, device=selected.device)
                _self._last_score_map = None
                return _llava.multi_modal_projector(selected)

        _llava.get_image_features = patched_get_image_features

    def _extract_question_embeds(
        self, input_ids: torch.Tensor, attention_mask=None, labels=None,
    ):
        embed_fn = self.llava.get_input_embeddings()
        with torch.no_grad():
            embeddings = embed_fn(input_ids.clamp(min=0))
        if self.gnn_selector.affinity_graph is None:
            return embeddings, None, None

        prompt_mask = torch.ones_like(input_ids, dtype=torch.bool)
        if attention_mask is not None:
            prompt_mask = attention_mask.bool()
        if labels is not None:
            before_answer = labels.ne(-100).cumsum(dim=1).eq(0)
            prompt_mask = prompt_mask & before_answer
        question_mask = prompt_mask & input_ids.ne(self.llava.config.image_token_index)
        return embeddings, prompt_mask if labels is not None else None, question_mask

    def _score_visual_tokens(self, visual, question_context, **kwargs):
        question_embeds, prompt_mask, question_mask = question_context
        return self.gnn_selector(
            visual, question_embeds.float(),
            prompt_mask=prompt_mask, question_mask=question_mask, **kwargs,
        )

    def _get_roi_bbox_from_score_map(self, score_map: torch.Tensor,
                                     crop_ratio: float = 0.5) -> tuple:
        sm = score_map[0, :, 0].float()
        grid = sm.reshape(24, 24)
        cw = max(1, int(24 * crop_ratio))
        ch = max(1, int(24 * crop_ratio))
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
        x1, y1, x2, y2 = bbox
        B, C, H, W = pixel_values.shape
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
        image_token_id = self.llava.config.image_token_index
        ids = input_ids[0]
        img_pos   = (ids == image_token_id).nonzero(as_tuple=True)[0]
        vis_start = img_pos[0].item()
        vis_end   = vis_start + 576

        embed_fn   = self.llava.get_input_embeddings()
        emb_before = embed_fn(input_ids[:, :vis_start])
        emb_after  = embed_fn(input_ids[:, vis_end:])

        global_proj = self.llava.multi_modal_projector(global_vis.half())
        local_proj  = self.llava.multi_modal_projector(local_vis.half())

        if self._norm_vision_tokens:
            target = self._vision_token_target_norm
            for proj in [global_proj, local_proj]:
                cur_norm = proj.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                proj = (proj.float() / cur_norm * target).to(proj.dtype)

        combined_vis   = torch.cat([global_proj, local_proj], dim=1)
        inputs_embeds  = torch.cat([emb_before, combined_vis, emb_after], dim=1)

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
        self._question_embeds = self._extract_question_embeds(input_ids, attention_mask, labels)
        self._concat_local_proj  = None
        self._concat_global_proj = None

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

            if (self._distill_loss is not None
                    and isinstance(self._distill_loss, torch.Tensor)
                    and self._distill_loss.requires_grad):
                lambda_t_cur = getattr(self, '_lambda_t', 1.0)
                lambda_distill_eff = self._lambda_distill / max(lambda_t_cur, 1.0)
                total_loss = (total_loss
                              + lambda_distill_eff * self._distill_loss.float())

            if (self._div_loss is not None
                    and isinstance(self._div_loss, torch.Tensor)
                    and self._div_loss.requires_grad):
                total_loss = total_loss + self._lambda_div * self._div_loss.float()

            if self._concat_local_proj is not None:
                local_proj = self._concat_local_proj

                image_token_id = self.llava.config.image_token_index
                ids       = input_ids[0]
                img_pos   = (ids == image_token_id).nonzero(as_tuple=True)[0]
                vis_start = img_pos[0].item()
                vis_end   = vis_start + 576

                global_proj_d = self._concat_global_proj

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

    def generate(
        self,
        input_ids:      torch.Tensor,
        pixel_values:   torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        self._question_embeds = self._extract_question_embeds(input_ids, attention_mask)
        out = self.llava.generate(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            **kwargs,
        )
        self._question_embeds = None
        return out

    def load_modules(self, ckpt: Dict[str, Any], strict: bool = True):
        if "gnn_selector" in ckpt:
            self.gnn_selector.load_selector_state(
                ckpt["gnn_selector"], strict=strict,
            )
        if "adaptive_norm" in ckpt and self.adaptive_norm is not None:
            self.adaptive_norm.load_state_dict(ckpt["adaptive_norm"], strict=strict)

    def train(self, mode: bool = True):
        super().train(mode)
        self.llava.eval()
        self.gnn_selector.train(mode)
        if self.adaptive_norm is not None:
            self.adaptive_norm.train(mode)
        return self

    def eval(self):
        return self.train(False)
