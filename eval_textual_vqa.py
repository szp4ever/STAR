"""
Standalone VLMEvalKit evaluation for the combined visual + textual modules.

The final SCORE evaluation uses the trained visual GNN reweighting branch and
the trained knowledge-gap textual-token branch in one inference path. Use
--textual-only only for the old textual ablation.
"""
import argparse
import datetime
import glob
import json
import os
import os.path as osp
import re
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image


ROOT = Path(__file__).resolve().parent
VLM_ROOT = ROOT / "third_party" / "VLMEvalKit"
for p in (ROOT, VLM_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from vlmeval.dataset import build_dataset
from vlmeval.inference import infer_data_job
from vlmeval.smp import (dump, get_pred_file_path, get_pred_file_format, githash,
                         listinstr, load, ls, prepare_reuse_files, setup_logger,
                         timestr)
from vlmeval.vlm.base import BaseModel

from src.models.gnn_llava import GNNLLaVA
from src.models.textual_token import KnowledgeGapTextTokenModule
from src.utils.paths import resolve_pretrained_model_path


DEFAULT_DATASETS = [
    "POPE", "MME", "MMBench_DEV_EN", "ScienceQA_VAL", "RealWorldQA",
    "VStarBench", "CV-Bench-2D", "CV-Bench-3D",
]


def checkpoint_has_nonfinite(path: str) -> bool:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("textual_token", ckpt)
    for value in state.values():
        if torch.is_tensor(value) and not torch.isfinite(value).all():
            return True
    return False


def auto_select_finite_checkpoint(path: str) -> str:
    if path and osp.exists(path) and not checkpoint_has_nonfinite(path):
        return path
    base_dir = osp.dirname(path)
    candidates = []
    candidates.extend(glob.glob(osp.join(base_dir, "textual_epoch_*.pth")))
    candidates.extend(glob.glob(osp.join(base_dir, "textual_step_*.pth")))

    def key_fn(p):
        name = osp.basename(p)
        nums = re.findall(r"(\d+)", name)
        return int(nums[-1]) if nums else -1

    for candidate in sorted(candidates, key=key_fn, reverse=True):
        if not checkpoint_has_nonfinite(candidate):
            print(f"[TextualEval] auto-finite selected: {candidate}", flush=True)
            return candidate
    raise RuntimeError(f"No finite textual checkpoint found under {base_dir}")


class TextualTokenLLaVAEval(BaseModel):
    INTERLEAVE = False

    def build_prompt(self, line, dataset):
        raise NotImplementedError

    def __init__(
        self,
        model_path: str,
        textual_ckpt: str,
        load_4bit: bool = True,
        gnn_text_dim: int = 5120,
        textual_hidden_dim: int = 1024,
        textual_num_prototypes: int = 8,
        max_new_tokens: int = 512,
        norm_vision_tokens: bool = True,
        vision_token_target_norm: float = 13.0,
        use_bold: bool = True,
        auto_finite: bool = True,
        visual_ckpt: Optional[str] = None,
        use_visual_branch: bool = True,
        visual_reweight_alpha: float = 2.0,
    ):
        super().__init__()
        textual_ckpt = auto_select_finite_checkpoint(textual_ckpt) if auto_finite else textual_ckpt
        if checkpoint_has_nonfinite(textual_ckpt):
            raise RuntimeError(f"Textual checkpoint contains NaN/Inf: {textual_ckpt}")
        if use_visual_branch and not visual_ckpt:
            raise RuntimeError(
                "Combined visual+textual eval requires --visual-ckpt. "
                "Pass --textual-only only when running the textual ablation."
            )

        self.model = GNNLLaVA.from_pretrained(
            model_path=model_path,
            load_4bit=load_4bit,
            gnn_text_dim=gnn_text_dim,
            device_map={"": torch.cuda.current_device()} if torch.cuda.is_available() else None,
            use_adaptive_norm=False,
            norm_vision_tokens=norm_vision_tokens,
            vision_token_target_norm=vision_token_target_norm,
            reweight_alpha=visual_reweight_alpha if use_visual_branch else 0.0,
        )
        self._use_visual_branch = use_visual_branch
        self._visual_reweight_alpha = visual_reweight_alpha
        if visual_ckpt:
            ckpt = torch.load(visual_ckpt, map_location="cpu", weights_only=False)
            self.model.load_modules(ckpt, strict=False)
            print(f"[TextualEval] visual checkpoint loaded: {visual_ckpt}", flush=True)
        else:
            print("[TextualEval] textual-only ablation: visual GNN disabled.", flush=True)

        self.textual = KnowledgeGapTextTokenModule(
            visual_dim=1024,
            text_dim=gnn_text_dim,
            hidden_dim=textual_hidden_dim,
            num_prototypes=textual_num_prototypes,
            num_heads=8,
            dropout=0.0,
            lambda_tok=0.01,
        )
        ckpt = torch.load(textual_ckpt, map_location="cpu", weights_only=False)
        self.textual.load_state_dict(ckpt["textual_token"], strict=True)

        self.model.eval()
        self.textual.eval()
        self.processor = self.model.processor
        if not hasattr(self.processor, "patch_size"):
            self.processor.patch_size = 14
        if not hasattr(self.processor, "vision_feature_select_strategy"):
            self.processor.vision_feature_select_strategy = "default"

        self._device = next(self.model.gnn_selector.parameters()).device
        self.textual.to(self._device)
        self.max_new_tokens = max_new_tokens
        self._use_bold = use_bold
        self._textual_ckpt = textual_ckpt
        print(f"[TextualEval] textual checkpoint loaded: {textual_ckpt}", flush=True)

        tok = self.processor.tokenizer
        self._option_ids = {x: tok.encode(x, add_special_tokens=False)[0] for x in "ABCDEF"}
        self._bold_prior = self._compute_bold_prior() if use_bold else {x: 0.0 for x in "ABCDEF"}

    def _compute_bold_prior(self):
        tok = self.processor.tokenizer
        prompt = "Answer with the option's letter from the given choices directly. ASSISTANT:"
        enc = tok(prompt, return_tensors="pt").to(self._device)
        embed = self.model.llava.get_input_embeddings()
        with torch.inference_mode():
            out = self.model.llava.language_model(
                inputs_embeds=embed(enc["input_ids"]),
                attention_mask=enc["attention_mask"],
            )
        logits = out.logits[0, -1, :]
        return {k: logits[v].item() for k, v in self._option_ids.items()}

    @staticmethod
    def _is_mcq(text: str) -> bool:
        return bool(re.search(r"\b[A-D]\s*[\.\:\)]\s*\S", text))

    def _visual_branch(self, pixel_values, input_ids, use_visual_reweight: bool = True):
        llava = self.model.llava
        vfl = llava.config.vision_feature_layer
        vfss = llava.config.vision_feature_select_strategy
        with torch.no_grad():
            image_outputs = llava.vision_tower(
                pixel_values,
                output_hidden_states=True,
                output_attentions=False,
            )
            hidden = image_outputs.hidden_states[vfl]
            selected = hidden[:, 1:, :] if vfss == "default" else hidden
            selected = selected.float()

            if self._use_visual_branch and use_visual_reweight:
                q_all = self.model._extract_question_embeds(input_ids).float()
                score_map, _, _, _ = self.model.gnn_selector(
                    selected,
                    q_all,
                    pseudo_label=None,
                    lambda_t=1.0,
                )
                visual_tokens = self.model._soft_reweight(
                    selected,
                    score_map,
                    alpha=self._visual_reweight_alpha,
                )
                self.model._last_score_map = score_map
            else:
                visual_tokens = selected
                self.model._last_score_map = None

            projected = llava.multi_modal_projector(visual_tokens.half())
            if getattr(self.model, "_norm_vision_tokens", False):
                target = getattr(self.model, "_vision_token_target_norm", 13.0)
                cur_norm = projected.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                projected = (projected.float() / cur_norm * target).to(projected.dtype)
        return visual_tokens, projected

    def _question_prompt_embeds(self, input_ids, attention_mask):
        image_token_id = self.model.llava.config.image_token_index
        embed = self.model.llava.get_input_embeddings()
        mask = attention_mask.bool() & input_ids.ne(image_token_id)
        ids = input_ids.clamp(min=0)
        emb = embed(ids).float()
        out, out_mask = [], []
        for b in range(input_ids.shape[0]):
            if mask[b].any():
                item = emb[b, mask[b]]
            else:
                item = emb[b, :1]
            out.append(item)
            out_mask.append(torch.ones(item.shape[0], dtype=torch.bool, device=item.device))
        max_len = max(x.shape[0] for x in out)
        padded = emb.new_zeros(len(out), max_len, emb.shape[-1])
        padded_mask = torch.zeros(len(out), max_len, dtype=torch.bool, device=emb.device)
        for i, item in enumerate(out):
            padded[i, :item.shape[0]] = item
            padded_mask[i, :item.shape[0]] = True
        return padded, padded_mask

    def _build_embeds(self, input_ids, attention_mask, projected_visual, insert_tokens=None):
        embed = self.model.llava.get_input_embeddings()
        image_token_id = self.model.llava.config.image_token_index
        rows, masks = [], []
        for b in range(input_ids.shape[0]):
            ids = input_ids[b]
            img_pos = ids.eq(image_token_id).nonzero(as_tuple=True)[0]
            if img_pos.numel() == 0:
                row = embed(ids.clamp(min=0).unsqueeze(0)).squeeze(0)
                mask = attention_mask[b]
            else:
                start = int(img_pos[0].item())
                end = start + int(img_pos.numel())
                before = embed(ids[:start].clamp(min=0).unsqueeze(0)).squeeze(0)
                after = embed(ids[end:].clamp(min=0).unsqueeze(0)).squeeze(0)
                row = torch.cat([before, projected_visual[b], after], dim=0)
                mask = torch.cat([
                    attention_mask[b, :start],
                    attention_mask.new_ones(projected_visual.shape[1]),
                    attention_mask[b, end:],
                ], dim=0)
            if insert_tokens is not None:
                ins = insert_tokens[b].to(dtype=row.dtype, device=row.device)
                row = torch.cat([row, ins], dim=0)
                mask = torch.cat([mask, mask.new_ones(ins.shape[0])], dim=0)
            rows.append(row)
            masks.append(mask)

        max_len = max(x.shape[0] for x in rows)
        dim = rows[0].shape[-1]
        embeds = rows[0].new_zeros(len(rows), max_len, dim)
        attn = masks[0].new_zeros(len(rows), max_len)
        for i, row in enumerate(rows):
            embeds[i, :row.shape[0]] = row
            attn[i, :masks[i].shape[0]] = masks[i]
        return embeds, attn

    def _textual_inputs(self, inputs, use_visual_reweight: bool = True):
        visual_tokens, projected = self._visual_branch(
            inputs["pixel_values"],
            inputs["input_ids"],
            use_visual_reweight=use_visual_reweight,
        )
        question_embeds, question_mask = self._question_prompt_embeds(
            inputs["input_ids"], inputs["attention_mask"],
        )
        text_out = self.textual(
            visual_tokens,
            question_embeds,
            question_mask=question_mask,
            base_confidence=None,
        )
        insert_tokens = torch.cat(
            [text_out.gap_token.unsqueeze(1), text_out.knowledge_tokens],
            dim=1,
        )
        return self._build_embeds(
            inputs["input_ids"],
            inputs["attention_mask"],
            projected,
            insert_tokens=insert_tokens,
        )

    def _score_mcq(self, combined_text, inputs):
        present = re.findall(r"\b([A-F])\s*[\.\:\)]\s*\S", combined_text)
        present = list(dict.fromkeys(present)) or ["A", "B", "C", "D"]
        q_lower = combined_text.lower()
        is_counting = q_lower.lstrip().startswith("how many") or "how many" in q_lower[:80]
        is_binary_ab = set(present) == {"A", "B"}

        spatial_kws = (
            "left", "right", "above", "below", "front", "behind",
            "closer", "further", "nearer", "farther", "in front", "on top", "underneath",
        )
        is_spatial_binary = False
        if is_binary_ab and not is_counting:
            opt_pairs = re.findall(r"\b([AB])\s*[\.\:\)]\s*([^\n\t]{1,15})", combined_text)
            if len(opt_pairs) == 2:
                vals = " ".join(v.lower().strip() for _, v in opt_pairs)
                is_spatial_binary = any(kw in vals for kw in spatial_kws)

        # Reuse the validated visual-side routing: counting and A/B binary
        # questions are evaluated without GNN reweighting, while the textual
        # branch remains active on the resulting visual tokens.
        use_visual_reweight = not (is_counting or is_binary_ab)

        with torch.inference_mode():
            inputs_embeds, attn = self._textual_inputs(
                inputs,
                use_visual_reweight=use_visual_reweight,
            )
            out = self.model.llava.language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attn,
                use_cache=False,
            )
            logits = out.logits[0, -1, :]

        if is_spatial_binary:
            tok = self.processor.tokenizer
            txt_prompt = "USER: " + combined_text + " ASSISTANT:"
            txt_enc = tok(txt_prompt, return_tensors="pt").to(self._device)
            with torch.inference_mode():
                txt_emb = self.model.llava.get_input_embeddings()(txt_enc["input_ids"])
                txt_out = self.model.llava.language_model(
                    inputs_embeds=txt_emb,
                    attention_mask=txt_enc["attention_mask"],
                )
            scores = {
                l: logits[self._option_ids[l]].item() - txt_out.logits[0, -1, self._option_ids[l]].item()
                for l in present if l in self._option_ids
            }
        elif is_binary_ab and not is_counting:
            scores = {l: logits[self._option_ids[l]].item() for l in present if l in self._option_ids}
        else:
            scores = {
                l: logits[self._option_ids[l]].item() - self._bold_prior.get(l, 0.0)
                for l in present if l in self._option_ids
            }
        return max(scores, key=scores.get) if scores else "A"

    def generate_inner(self, message, dataset=None):
        image = None
        text_parts = []
        for item in message:
            if item["type"] == "image":
                val = item["value"]
                image = val if isinstance(val, Image.Image) else Image.open(val).convert("RGB")
            elif item["type"] == "text":
                text_parts.append(item["value"])

        combined_text = " ".join(text_parts)
        if self._is_mcq(combined_text):
            combined_text += "\nAnswer with the option's letter from the given choices directly."

        prompt = "USER: "
        if image is not None:
            prompt += "<image>\n"
        prompt += combined_text + " ASSISTANT:"

        inputs = self.processor(text=prompt, images=image, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items() if k != "token_type_ids"}

        if self._is_mcq(combined_text):
            return self._score_mcq(combined_text, inputs)

        with torch.inference_mode():
            inputs_embeds, attn = self._textual_inputs(inputs)
            output_ids = self.model.llava.language_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attn,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        return self.processor.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def dataset_judge_kwargs(dataset_name, dataset, args):
    kwargs = {
        "nproc": args.api_nproc,
        "verbose": args.verbose,
        "retry": args.retry,
    }
    if args.judge:
        kwargs["model"] = args.judge
    elif dataset.TYPE in ["MCQ", "Y/N", "MCQ_MMMU_Pro"] or listinstr(
        ["moviechat1k", "mme-reasoning"], dataset_name.lower()
    ):
        kwargs["model"] = "exact_matching"
    else:
        kwargs["model"] = args.default_judge
    return kwargs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--textual-ckpt", default="work_dirs/textual/13b_v16_textual_run1/textual_epoch_2.pth")
    parser.add_argument("--visual-ckpt", default=None, help="Required for default combined visual+textual eval.")
    parser.add_argument("--textual-only", action="store_true", help="Disable the visual GNN branch for textual ablation.")
    parser.add_argument("--visual-reweight-alpha", type=float, default=2.0)
    parser.add_argument("--work-dir", default="work_dirs/eval_visual_textual")
    parser.add_argument("--model-name", default="VisualTextualTokenLLaVA")
    parser.add_argument("--mode", choices=["all", "infer", "eval"], default="all")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--ignore", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--load-4bit", action="store_true", default=True)
    parser.add_argument("--no-auto-finite", action="store_true")
    parser.add_argument("--gnn-text-dim", type=int, default=5120)
    parser.add_argument("--textual-hidden-dim", type=int, default=1024)
    parser.add_argument("--textual-num-prototypes", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--api-nproc", type=int, default=4)
    parser.add_argument("--retry", type=int, default=3)
    parser.add_argument("--judge", default=None)
    parser.add_argument("--default-judge", default="gpt-4o-mini")
    args = parser.parse_args()

    os.environ.setdefault("LMUData", "/hy-tmp/LMUData")
    os.environ.setdefault("VLMEVAL_ROOT", args.work_dir)

    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            timeout=datetime.timedelta(seconds=int(os.environ.get("DIST_TIMEOUT", 3600))),
        )

    model_path = args.model_path or resolve_pretrained_model_path(
        cfg=type("Cfg", (), {
            "model_local_dir": "llava-1.5-13b-hf",
            "model_hub_id": "llava-hf/llava-1.5-13b-hf",
        })()
    )

    if rank == 0:
        os.makedirs(args.work_dir, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    logger = setup_logger(
        log_file=osp.join(args.work_dir, "logs", f"textual_eval_{timestr()}.log")
    )
    eval_id = f"T{timestr('day')}_G{githash(digits=8)}"
    pred_root = osp.join(args.work_dir, args.model_name, eval_id)
    pred_root_meta = osp.join(args.work_dir, args.model_name)
    if rank == 0:
        os.makedirs(pred_root, exist_ok=True)
        os.makedirs(pred_root_meta, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    prev_pred_roots = ls(pred_root_meta, mode="dir")
    if prev_pred_roots and args.reuse:
        prev_pred_roots.sort()

    model = None
    for dataset_name in args.data:
        logger.info(f"----------- {dataset_name} -----------")
        if world_size > 1:
            dist.barrier()
        dataset = build_dataset(dataset_name)
        if dataset is None:
            logger.error(f"Dataset {dataset_name} is not valid, skipped.")
            continue
        if dataset.MODALITY == "VIDEO" or dataset.TYPE == "MT":
            logger.warning(f"Dataset {dataset_name} is not image single-turn; skipped by textual script.")
            continue

        result_file_base = f"{args.model_name}_{dataset_name}.{get_pred_file_format()}"
        result_file = osp.join(pred_root, result_file_base)

        if rank == 0 and prev_pred_roots:
            prepare_reuse_files(
                pred_root_meta=pred_root_meta,
                eval_id=eval_id,
                model_name=args.model_name,
                dataset_name=dataset_name,
                reuse=args.reuse,
                reuse_aux=True,
            )
        if world_size > 1:
            dist.barrier()

        if model is None:
            model = TextualTokenLLaVAEval(
                model_path=model_path,
                textual_ckpt=args.textual_ckpt,
                visual_ckpt=args.visual_ckpt,
                load_4bit=args.load_4bit,
                gnn_text_dim=args.gnn_text_dim,
                textual_hidden_dim=args.textual_hidden_dim,
                textual_num_prototypes=args.textual_num_prototypes,
                max_new_tokens=args.max_new_tokens,
                auto_finite=not args.no_auto_finite,
                use_visual_branch=not args.textual_only,
                visual_reweight_alpha=args.visual_reweight_alpha,
            )

        if args.mode != "eval":
            model = infer_data_job(
                model=model,
                work_dir=pred_root,
                model_name=args.model_name,
                dataset=dataset,
                verbose=args.verbose,
                api_nproc=args.api_nproc,
                ignore_failed=args.ignore,
            )

        if args.mode == "infer":
            continue
        if rank == 0:
            if not osp.exists(result_file):
                result_file = get_pred_file_path(pred_root, args.model_name, dataset_name, use_env_format=True)
            judge_kwargs = dataset_judge_kwargs(dataset_name, dataset, args)
            logger.info(judge_kwargs)
            try:
                score = dataset.evaluate(result_file, **judge_kwargs)
                score_file = osp.splitext(result_file)[0] + "_score.json"
                dump(score, score_file)
                logger.info(f"score saved: {score_file}")
                logger.info(score)
            except Exception as exc:
                logger.exception(f"Evaluation failed for {dataset_name}: {type(exc)} {exc}")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
