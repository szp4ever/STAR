#!/usr/bin/env python3
"""Visual-branch efficiency and overhead statistics.

Reports parameter counts and inference latency for the current visual
reweighting branch. This supports the efficiency/overhead part of the plan
without doing a hyperparameter sweep.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from visual_common import forward_visual, load_gnn_llava, load_samples, restrict_visible_gpu, save_json


def count_params(module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def count_trainable(module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="RealWorldQA")
    parser.add_argument("--tsv", default=None)
    parser.add_argument("--lmu-root", default=None)
    parser.add_argument("--model-path", default="/hy-tmp/models/llava-1.5-13b-hf")
    parser.add_argument("--ckpt", default="work_dirs/run_final/13b_v16/run1/best.pth")
    parser.add_argument("--gnn-text-dim", type=int, default=5120)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--out-dir", default="work_dirs/visual_experiments/efficiency")
    parser.add_argument("--gpu", default=None, help="Physical GPU id, e.g. 7. Sets CUDA_VISIBLE_DEVICES.")
    args = parser.parse_args()
    restrict_visible_gpu(args.gpu)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_gnn_llava(args.model_path, args.ckpt, gnn_text_dim=args.gnn_text_dim, reweight_alpha=2.0)
    processor = model.processor
    device = str(next(model.gnn_selector.parameters()).device)
    samples = load_samples(args.dataset, args.tsv, limit=args.limit, lmu_root=args.lmu_root)

    params = {
        "total_params_loaded": count_params(model),
        "trainable_params": count_trainable(model),
        "gnn_selector_params": count_params(model.gnn_selector),
        "adaptive_norm_params": count_params(model.adaptive_norm) if getattr(model, "adaptive_norm", None) is not None else 0,
        "visual_tokens": 576,
    }

    times = []
    for i, sample in enumerate(samples):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = forward_visual(model, processor, sample, device, alpha=2.0, output_attentions=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if i >= args.warmup:
            times.append(dt)
        if (i + 1) % 20 == 0:
            print(f"[latency] {i+1}/{len(samples)}", flush=True)

    latency = {
        "n_timed": len(times),
        "mean_sec_per_sample": float(np.mean(times)) if times else None,
        "median_sec_per_sample": float(np.median(times)) if times else None,
        "p90_sec_per_sample": float(np.percentile(times, 90)) if times else None,
        "min_sec_per_sample": float(np.min(times)) if times else None,
        "max_sec_per_sample": float(np.max(times)) if times else None,
    }
    summary = {"params": params, "latency": latency}
    save_json(out_dir / "visual_efficiency_summary.json", summary)
    print(f"[done] {summary}", flush=True)


if __name__ == "__main__":
    main()
