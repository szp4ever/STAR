#!/usr/bin/env python3
"""M4 visual-side motivation diagnostics.

Implements the visual-only parts of Block 4:
- Query-aware heatmaps: same image, different questions, different token maps.
- Diversity/completeness diagnostics from visual token weights.

This is not an ablation or hyperparameter sweep. It analyzes the existing full
visual branch from the current checkpoint.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from visual_common import (
    VQASample,
    answer_attention_map,
    forward_visual,
    heat_overlay,
    load_gnn_llava,
    load_samples,
    restrict_visible_gpu,
    resize_keep,
    save_json,
    wrap_text,
)


def weight_distribution_metrics(score_map: np.ndarray) -> dict[str, float]:
    s = score_map.astype(np.float32).reshape(-1)
    s_pos = s - float(s.min())
    p = s_pos / (float(s_pos.sum()) + 1e-6)
    entropy = float(-(p * np.log(p + 1e-9)).sum() / np.log(len(p)))
    topk = max(1, int(0.10 * len(p)))
    top_idx = np.argsort(p)[-topk:]
    rows = top_idx // 24
    cols = top_idx % 24
    bbox_area = float(((rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1)) / (24 * 24))
    coords = np.stack([np.arange(576) // 24, np.arange(576) % 24], axis=1).astype(np.float32)
    centroid = (coords * p[:, None]).sum(0)
    spread = float(((coords - centroid[None]) ** 2).sum(1).dot(p) / (24 * 24))
    if len(top_idx) > 1:
        top_coords = coords[top_idx]
        diff = top_coords[:, None, :] - top_coords[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1))
        pairwise_spatial_distance = float(dist[np.triu_indices_from(dist, k=1)].mean() / np.sqrt(2 * 23 * 23))
    else:
        pairwise_spatial_distance = 0.0
    return {
        "weight_entropy_norm": entropy,
        "top10_bbox_area_norm": bbox_area,
        "weighted_spatial_spread": spread,
        "top10_pairwise_spatial_distance": pairwise_spatial_distance,
        "top10_mass": float(p[top_idx].sum()),
        "score_std": float(s.std()),
    }


def sample_key(sample: VQASample) -> str:
    raw = sample.raw or {}
    for k in ("image", "Image", "img", "image_path", "filename"):
        if raw.get(k):
            return raw[k]
    return f"idx:{sample.idx}"


def draw_pair_figure(
    path: Path,
    sample_a: VQASample,
    heat_a: np.ndarray,
    sample_b: VQASample,
    heat_b: np.ndarray,
    label: str,
) -> None:
    width = 1300
    pad = 24
    panel_w = 390
    font = ImageFont.load_default()
    original = resize_keep(sample_a.image, panel_w)
    over_a = resize_keep(heat_overlay(sample_a.image, heat_a), panel_w)
    over_b = resize_keep(heat_overlay(sample_b.image, heat_b), panel_w)
    diff = np.abs((heat_a.reshape(-1) - heat_b.reshape(-1))).reshape(24, 24)
    diff_overlay = resize_keep(heat_overlay(sample_a.image, diff), panel_w)

    q_lines = wrap_text(f"Q1: {sample_a.question}", width - 2 * pad, font)
    q_lines += wrap_text(f"Q2: {sample_b.question}", width - 2 * pad, font)
    title_h = pad + 16 * len(q_lines) + 12
    label_h = 22
    image_h = max(original.height, over_a.height, over_b.height, diff_overlay.height)
    canvas = Image.new("RGB", (width, title_h + label_h + image_h + pad), "white")
    draw = ImageDraw.Draw(canvas)
    y = pad // 2
    for line in q_lines:
        draw.text((pad, y), line, fill=(20, 20, 20), font=font)
        y += 16
    y += 8
    xs = [pad, pad + panel_w + 18, pad + 2 * (panel_w + 18)]
    labels = ["Original", f"{label}: Q1", f"{label}: Q2"]
    for x, t in zip(xs, labels):
        draw.text((x, y), t, fill=(30, 30, 30), font=font)
    y += label_h
    canvas.paste(original, (xs[0], y))
    canvas.paste(over_a, (xs[1], y))
    canvas.paste(over_b, (xs[2], y))
    diff_y = y + image_h + 8
    if diff_y + diff_overlay.height + 20 < canvas.height:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=["RealWorldQA", "CV-Bench-2D", "VStarBench"])
    parser.add_argument("--tsv", default=None, help="Optional TSV path for single-dataset runs.")
    parser.add_argument("--lmu-root", default=None)
    parser.add_argument("--model-path", default="/hy-tmp/models/llava-1.5-13b-hf")
    parser.add_argument("--ckpt", default="work_dirs/run_final/13b_v16/run1/best.pth")
    parser.add_argument("--gnn-text-dim", type=int, default=5120)
    parser.add_argument("--limit-per-dataset", type=int, default=200)
    parser.add_argument("--num-pairs", type=int, default=8)
    parser.add_argument("--out-dir", default="work_dirs/visual_experiments/diagnostics")
    parser.add_argument("--use-attention", action="store_true",
                        help="Use answer-token LLM attention for heatmaps when available; otherwise use score_map.")
    parser.add_argument("--attention-layers", type=int, default=4)
    parser.add_argument("--gpu", default=None, help="Physical GPU id, e.g. 5. Sets CUDA_VISIBLE_DEVICES.")
    args = parser.parse_args()
    restrict_visible_gpu(args.gpu)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_gnn_llava(args.model_path, args.ckpt, gnn_text_dim=args.gnn_text_dim)
    processor = model.processor
    device = str(next(model.gnn_selector.parameters()).device)

    rows = []
    heat_cache: dict[tuple[str, int], np.ndarray] = {}
    samples_all: list[VQASample] = []
    for dataset in args.datasets:
        samples = load_samples(dataset, args.tsv if len(args.datasets) == 1 else None,
                               limit=args.limit_per_dataset, lmu_root=args.lmu_root)
        samples_all.extend(samples)
        for i, sample in enumerate(samples, 1):
            result = forward_visual(model, processor, sample, device, alpha=2.0,
                                    output_attentions=args.use_attention)
            sm = result["score_map"]
            if sm is None:
                continue
            heat = sm
            heat_type = "score_map"
            if args.use_attention:
                attn = answer_attention_map(model, result, last_layers=args.attention_layers)
                if attn is not None:
                    heat = attn
                    heat_type = "answer_attention"
            heat_cache[(dataset, sample.idx)] = heat
            metrics = weight_distribution_metrics(sm)
            row = {
                "dataset": dataset,
                "index": sample.idx,
                "question": sample.question,
                "answer": sample.answer,
                "split": sample.split,
                "heat_type": heat_type,
                **metrics,
            }
            rows.append(row)
            if i % 50 == 0:
                print(f"[diag] {dataset} {i}/{len(samples)}", flush=True)

    metrics_csv = out_dir / "visual_weight_diagnostics.csv"
    with open(metrics_csv, "w", newline="", encoding="utf-8") as f:
        fields = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    groups = defaultdict(list)
    for s in samples_all:
        groups[(s.dataset, sample_key(s))].append(s)
    pairs = []
    for (_, _), group in groups.items():
        if len(group) < 2:
            continue
        for i in range(len(group) - 1):
            a, b = group[i], group[i + 1]
            ha = heat_cache.get((a.dataset, a.idx))
            hb = heat_cache.get((b.dataset, b.idx))
            if ha is None or hb is None:
                continue
            diff = float(np.abs(ha.reshape(-1) - hb.reshape(-1)).mean())
            pairs.append((diff, a, ha, b, hb))
    pairs.sort(key=lambda x: x[0], reverse=True)
    selected_pairs = pairs[:args.num_pairs]
    for rank, (diff, a, ha, b, hb) in enumerate(selected_pairs, 1):
        path = out_dir / "query_heatmaps" / f"pair_{rank:02d}_{a.dataset}_idx{a.idx}_{b.idx}.png"
        draw_pair_figure(path, a, ha, b, hb, "Visual heatmap")
        print(f"[save] {path} diff={diff:.6f}", flush=True)

    summary = {
        "n_metric_rows": len(rows),
        "metrics_csv": str(metrics_csv),
        "n_query_pairs_found": len(pairs),
        "n_query_pair_figures": len(selected_pairs),
        "note": "If n_query_pairs_found is 0, the chosen TSVs do not contain repeated images with different questions.",
    }
    save_json(out_dir / "diagnostics_summary.json", summary)
    print(f"[done] {summary}", flush=True)


if __name__ == "__main__":
    main()
