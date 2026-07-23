#!/usr/bin/env python3
"""M0 visual-side sanity check.

Checks that the existing GNNLLaVA visual branch produces non-degenerate visual
weights on a small benchmark subset. This corresponds to the visual part of
R001/M0 in EXPERIMENT_PLAN.md.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from visual_common import (
    answer_attention_map,
    forward_visual,
    load_gnn_llava,
    load_samples,
    restrict_visible_gpu,
    save_json,
)


def binary_entropy(x: np.ndarray) -> float:
    p = np.clip(x.astype(np.float32), 1e-6, 1 - 1e-6)
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)).mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="RealWorldQA")
    parser.add_argument("--tsv", default=None)
    parser.add_argument("--lmu-root", default=None)
    parser.add_argument("--model-path", default="/hy-tmp/models/llava-1.5-13b-hf")
    parser.add_argument("--ckpt", default="work_dirs/run_final/13b_v16/run1/best.pth")
    parser.add_argument("--gnn-text-dim", type=int, default=5120)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--out-dir", default="work_dirs/visual_experiments/sanity")
    parser.add_argument("--attention-layers", type=int, default=4)
    parser.add_argument("--gpu", default=None, help="Physical GPU id, e.g. 4. Sets CUDA_VISIBLE_DEVICES.")
    args = parser.parse_args()
    restrict_visible_gpu(args.gpu)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_gnn_llava(args.model_path, args.ckpt, gnn_text_dim=args.gnn_text_dim)
    processor = model.processor
    device = str(next(model.gnn_selector.parameters()).device)
    samples = load_samples(args.dataset, args.tsv, limit=args.limit, lmu_root=args.lmu_root)

    rows = []
    attention_ok = 0
    for i, sample in enumerate(samples, 1):
        result = forward_visual(model, processor, sample, device, alpha=2.0, output_attentions=(i <= 5))
        sm = result["score_map"]
        if sm is None:
            row = {"index": sample.idx, "valid": False, "reason": "score_map_none"}
        else:
            sm = sm.astype(np.float32)
            sm_pos = sm - sm.min()
            denom = float(sm_pos.sum()) + 1e-6
            k = max(1, int(0.10 * sm.size))
            row = {
                "index": sample.idx,
                "valid": bool(np.isfinite(sm).all()),
                "score_min": float(sm.min()),
                "score_max": float(sm.max()),
                "score_mean": float(sm.mean()),
                "score_std": float(sm.std()),
                "binary_entropy": binary_entropy(sm),
                "top10_score_ratio": float(np.sort(sm_pos)[-k:].sum() / denom),
            }
        if i <= 5:
            attn = answer_attention_map(model, result, last_layers=args.attention_layers)
            row["attention_available"] = attn is not None
            attention_ok += int(attn is not None)
        rows.append(row)
        if i % 20 == 0:
            print(f"[sanity] {i}/{len(samples)}", flush=True)

    csv_path = out_dir / "visual_sanity.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fields = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    valid = [r for r in rows if r.get("valid")]
    summary = {
        "dataset": args.dataset,
        "n_samples": len(samples),
        "n_valid_score_maps": len(valid),
        "attention_available_in_first5": attention_ok,
        "mean_score_std": float(np.mean([r["score_std"] for r in valid])) if valid else None,
        "mean_entropy": float(np.mean([r["binary_entropy"] for r in valid])) if valid else None,
        "mean_top10_score_ratio": float(np.mean([r["top10_score_ratio"] for r in valid])) if valid else None,
        "passed": bool(valid and np.isfinite([r["score_std"] for r in valid]).all()),
        "csv": str(csv_path),
    }
    save_json(out_dir / "visual_sanity_summary.json", summary)
    print(f"[done] {summary}", flush=True)


if __name__ == "__main__":
    main()
