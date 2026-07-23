#!/usr/bin/env python3
"""Shared utilities for GraphLLaVA visual-side experiments.

These scripts are intended to run from the GraphLLaVA project root on the
target server, e.g. /hy-tmp/graphllava. They reuse the existing GNNLLaVA code
without modifying training or evaluation files.
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path.cwd() if (Path.cwd() / "src").is_dir() else SCRIPT_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def restrict_visible_gpu(gpu: str | int | None) -> None:
    """Restrict this process to a physical GPU before loading the model.

    With CUDA_VISIBLE_DEVICES=4, libraries see that physical card as cuda:0.
    This matches GNNLLaVA.from_pretrained(... device_map='auto').
    """
    if gpu is None:
        return
    gpu_s = str(gpu).strip()
    if not gpu_s:
        return
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_s
    print(f"[gpu] CUDA_VISIBLE_DEVICES={gpu_s}", flush=True)


@dataclass
class VQASample:
    idx: int
    dataset: str
    question: str
    image: Image.Image
    options: dict[str, str]
    answer: str
    split: str = ""
    raw: dict[str, Any] | None = None


def clean_text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and np.isnan(x):
        return ""
    return str(x).strip()


def decode_image(value: Any, base_dir: Path) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    s = clean_text(value).strip().strip('"').strip("'")
    if not s:
        raise ValueError("empty image field")
    if s.startswith("file://"):
        s = s[7:]
    if s.startswith("data:image") and "," in s:
        s = s.split(",", 1)[1]

    def try_base64(text: str) -> Image.Image | None:
        compact = "".join(text.split())
        if not compact:
            return None
        compact += "=" * (-len(compact) % 4)
        for candidate in (compact, text):
            for decoder in (base64.b64decode, base64.decodebytes):
                try:
                    raw = decoder(candidate.encode())
                    return Image.open(io.BytesIO(raw)).convert("RGB")
                except Exception:
                    pass
        return None

    if len(s) > 512 or s.startswith(("/9j/", "iVBOR", "R0lG", "UklGR")):
        img = try_base64(s)
        if img is not None:
            return img

    p = Path(s).expanduser()
    candidates: list[Path] = []
    if p.is_absolute():
        candidates.append(p)
    else:
        name = p.name
        candidates.extend([
            base_dir / s,
            Path.cwd() / s,
            base_dir / "images" / s,
            base_dir / "RealWorldQA" / s,
            base_dir / "RealWorldQA" / "images" / s,
            base_dir / "images" / "RealWorldQA" / s,
            base_dir / name,
            base_dir / "images" / name,
            base_dir / "RealWorldQA" / name,
            base_dir / "RealWorldQA" / "images" / name,
            base_dir / "images" / "RealWorldQA" / name,
        ])
    for c in candidates:
        try:
            if c.is_file():
                return Image.open(c).convert("RGB")
        except OSError:
            continue

    img = try_base64(s)
    if img is not None:
        return img
    raise ValueError(f"could not decode image: {s[:100]}")


def find_lmu_tsv(dataset: str, explicit: str | None = None, lmu_root: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    roots = []
    if lmu_root:
        roots.append(Path(lmu_root))
    if os.environ.get("LMUData"):
        roots.append(Path(os.environ["LMUData"]))
    roots.extend([Path.home() / "LMUData", Path("/hy-tmp/LMUData"), ROOT])
    names = [f"{dataset}.tsv", dataset, f"{dataset}.csv"]
    for root in roots:
        for name in names:
            p = root / name
            if p.is_file():
                return p
    raise FileNotFoundError(f"Could not find {dataset}.tsv. Set LMUData or pass --tsv.")


def load_samples(
    dataset: str,
    tsv: str | None = None,
    limit: int | None = None,
    lmu_root: str | None = None,
) -> list[VQASample]:
    path = find_lmu_tsv(dataset, tsv, lmu_root)
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    df = pd.read_csv(path, sep=sep)
    base_dir = path.parent
    question_cols = [c for c in ("question", "Question", "prompt", "Prompt", "text", "Text", "query", "Query") if c in df.columns]
    image_cols = [c for c in ("image", "Image", "img", "IMG", "image_path", "img_path", "filename", "file") if c in df.columns]
    if not question_cols:
        raise ValueError(f"No question column in {path}. Columns: {list(df.columns)}")
    if not image_cols:
        raise ValueError(f"No image column in {path}. Columns: {list(df.columns)}")
    option_cols = [c for c in "ABCDEF" if c in df.columns]

    samples: list[VQASample] = []
    stats = {"rows": len(df), "decoded": 0, "decode_failed": 0, "empty_question": 0}
    failures = []
    for row_i, row in df.iterrows():
        q = ""
        for col in question_cols:
            q = clean_text(row.get(col, ""))
            if q:
                break
        if not q:
            stats["empty_question"] += 1
            continue
        try:
            image = decode_image(row[image_cols[0]], base_dir)
            stats["decoded"] += 1
        except Exception as e:
            stats["decode_failed"] += 1
            if len(failures) < 3:
                failures.append({"row": int(row_i), "error": str(e)})
            continue
        opts = {c: clean_text(row.get(c, "")) for c in option_cols}
        opts = {k: v for k, v in opts.items() if v}
        ans = clean_text(row.get("answer", row.get("gt", row.get("label", "")))).upper()
        if ans and ans[0] in "ABCDEF":
            ans = ans[0]
        split = clean_text(row.get("split", row.get("category", row.get("subset", ""))))
        try:
            idx = int(row.get("index", row_i))
        except Exception:
            idx = int(row_i)
        samples.append(VQASample(
            idx=idx,
            dataset=dataset,
            question=q,
            image=image,
            options=opts,
            answer=ans,
            split=split,
            raw={k: clean_text(v) for k, v in row.to_dict().items()},
        ))
        if limit is not None and len(samples) >= limit:
            break
    print(f"[data] {dataset} path={path} loaded={len(samples)} stats={stats}", flush=True)
    if failures:
        print(f"[data] decode failures examples={failures}", flush=True)
    return samples


def build_prompt(sample: VQASample, force_mcq: bool = True) -> str:
    parts = [sample.question]
    if sample.options:
        for k, v in sample.options.items():
            parts.append(f"{k}. {v}")
        if force_mcq:
            parts.append("Answer with the option's letter from the given choices directly.")
    return "USER: <image>\n" + "\n".join(parts) + " ASSISTANT:"


def load_gnn_llava(
    model_path: str,
    ckpt: str,
    gnn_text_dim: int = 5120,
    load_4bit: bool = True,
    reweight_alpha: float = 2.0,
):
    from src.models.gnn_llava import GNNLLaVA

    model = GNNLLaVA.from_pretrained(
        model_path=model_path,
        load_4bit=load_4bit,
        gnn_text_dim=gnn_text_dim,
        use_adaptive_norm=False,
        norm_vision_tokens=True,
        vision_token_target_norm=13.0,
        reweight_alpha=reweight_alpha,
    )
    if ckpt:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_modules(state, strict=False)
    model.eval()
    return model


def option_token_ids(tokenizer) -> dict[str, int]:
    return {c: tokenizer.encode(c, add_special_tokens=False)[0] for c in "ABCDEF"}


def yesno_token_ids(tokenizer) -> dict[str, int]:
    ids = {}
    for word in ("yes", "no", "Yes", "No"):
        toks = tokenizer.encode(word, add_special_tokens=False)
        if toks:
            ids[word.lower()] = toks[0]
    return {"yes": ids.get("yes", ids.get("yes")), "no": ids.get("no", ids.get("no"))}


def forward_visual(
    model,
    processor,
    sample: VQASample,
    device: str,
    alpha: float = 2.0,
    output_attentions: bool = False,
) -> dict[str, Any]:
    old_alpha = float(model._reweight_alpha)
    old_cache = getattr(model.llava.config, "use_cache", None)
    model._reweight_alpha = float(alpha)
    if old_cache is not None and output_attentions:
        model.llava.config.use_cache = False
    prompt = build_prompt(sample)
    inputs = processor(text=prompt, images=sample.image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    try:
        model._question_embeds = model._extract_question_embeds(inputs["input_ids"])
        with torch.inference_mode():
            out = model.llava(
                input_ids=inputs["input_ids"],
                pixel_values=inputs.get("pixel_values"),
                attention_mask=inputs.get("attention_mask"),
                output_attentions=output_attentions,
                use_cache=False if output_attentions else None,
                return_dict=True,
            )
        score_map = None
        if getattr(model, "_last_score_map", None) is not None:
            score_map = model._last_score_map[0, :, 0].detach().float().cpu().numpy()
        return {"out": out, "inputs": inputs, "score_map": score_map}
    finally:
        model._question_embeds = None
        model._reweight_alpha = old_alpha
        if old_cache is not None:
            model.llava.config.use_cache = old_cache


def get_attentions(out: Any):
    attn = getattr(out, "attentions", None)
    if attn is not None:
        return attn
    lm = getattr(out, "language_model_outputs", None)
    if lm is not None and getattr(lm, "attentions", None) is not None:
        return lm.attentions
    if isinstance(out, dict):
        if out.get("attentions") is not None:
            return out["attentions"]
        lm = out.get("language_model_outputs")
        if lm is not None and getattr(lm, "attentions", None) is not None:
            return lm.attentions
    return None


def answer_attention_map(model, forward_result: dict[str, Any], last_layers: int = 4) -> np.ndarray | None:
    attn = get_attentions(forward_result["out"])
    if not attn:
        return None
    ids = forward_result["inputs"]["input_ids"][0]
    image_token_id = model.llava.config.image_token_index
    pos = (ids == image_token_id).nonzero(as_tuple=True)[0]
    if pos.numel() == 0:
        return None
    start = int(pos[0].item())
    end = start + 576
    maps = []
    for layer_attn in attn[-max(1, last_layers):]:
        if layer_attn is None:
            continue
        a = layer_attn.detach().float()
        if a.ndim != 4:
            continue
        q = a.shape[-2] - 1
        e = min(end, a.shape[-1])
        v = a[0, :, q, start:e].mean(0)
        if v.numel() < 576:
            pad = torch.zeros(576, device=v.device, dtype=v.dtype)
            pad[:v.numel()] = v
            v = pad
        maps.append(v[:576])
    if not maps:
        return None
    return torch.stack(maps).mean(0).clamp(min=0).cpu().numpy()


def mcq_scores(logits: torch.Tensor, sample: VQASample, opt_ids: dict[str, int]) -> dict[str, float]:
    scores = {}
    for k in sample.options:
        if k in opt_ids:
            scores[k] = float(logits[opt_ids[k]].item())
    return scores


def normalize_heat(x: np.ndarray) -> np.ndarray:
    h = x.reshape(24, 24).astype(np.float32)
    return (h - h.min()) / (h.max() - h.min() + 1e-6)


def heat_overlay(image: Image.Image, heat: np.ndarray, alpha: float = 0.55) -> Image.Image:
    base = image.convert("RGB")
    w, h = base.size
    sm = normalize_heat(heat)
    rgba = np.zeros((24, 24, 4), dtype=np.uint8)
    rgba[..., 0] = 255
    rgba[..., 1] = (70 + 185 * sm).astype(np.uint8)
    rgba[..., 2] = (30 * (1.0 - sm)).astype(np.uint8)
    rgba[..., 3] = (255 * alpha * sm).astype(np.uint8)
    heat_img = Image.fromarray(rgba, "RGBA").resize((w, h), Image.Resampling.BICUBIC)
    mask = Image.fromarray((60 + 195 * sm).astype(np.uint8), "L").resize((w, h), Image.Resampling.BICUBIC)
    faded = Image.blend(Image.new("RGB", base.size, (245, 245, 245)), base, 0.35)
    weighted = Image.composite(base, faded, mask)
    return Image.alpha_composite(weighted.convert("RGBA"), heat_img).convert("RGB")


def resize_keep(image: Image.Image, width: int) -> Image.Image:
    w, h = image.size
    return image.resize((width, max(1, int(h * width / w))), Image.Resampling.LANCZOS)


def draw_text_lines(draw: ImageDraw.ImageDraw, lines: list[str], x: int, y: int, font) -> int:
    for line in lines:
        draw.text((x, y), line, fill=(20, 20, 20), font=font)
        y += 16
    return y


def wrap_text(text: str, width_px: int, font) -> list[str]:
    words = text.split()
    lines, cur = [], ""
    dummy = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(dummy)
    for w in words:
        cand = w if not cur else f"{cur} {w}"
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= width_px or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
