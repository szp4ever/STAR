#!/usr/bin/env python3
"""M1/M2 visual-side benchmark runner.

This script intentionally reuses the existing GraphLLaVA `eval_vqa.py` entry
point rather than duplicating VLMEvalKit logic. It records commands and metrics
in a stable directory for main-table visual-branch runs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


DEFAULT_BENCHMARKS = [
    "POPE",
    "MME",
    "MMBench_DEV_EN",
    "ScienceQA_VAL",
    "RealWorldQA",
    "VStarBench",
    "CV-Bench-2D",
    "CV-Bench-3D",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-script", default="eval_vqa.py")
    parser.add_argument("--model-path", default="/hy-tmp/models/llava-1.5-13b-hf")
    parser.add_argument("--ckpt", default="work_dirs/run_final/13b_v16/run1/best.pth")
    parser.add_argument("--benchmarks", nargs="*", default=DEFAULT_BENCHMARKS)
    parser.add_argument("--out-dir", default="work_dirs/visual_experiments/main_benchmark")
    parser.add_argument("--inline", action="store_true")
    parser.add_argument("--ablation", default="full",
                        help="Passed through to eval_vqa.py. Keep 'full' for non-ablation main result.")
    parser.add_argument("--gpu", default=None, help="Physical GPU id, e.g. 4. Sets CUDA_VISIBLE_DEVICES for eval_vqa.py.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    log_path = out_dir / "run.log"
    eval_work_dir = out_dir / "vlmeval"

    cmd = [
        sys.executable,
        args.eval_script,
        "--ckpt", args.ckpt,
        "--model_path", args.model_path,
        "--work_dir", str(eval_work_dir),
        "--output", str(metrics_path),
        "--benchmarks", *args.benchmarks,
        "--ablation", args.ablation,
    ]
    if args.inline:
        cmd.append("--inline")

    manifest = {
        "purpose": "M1/M2 main benchmark visual-side runner",
        "cmd": cmd,
        "model_path": args.model_path,
        "ckpt": args.ckpt,
        "benchmarks": args.benchmarks,
        "gpu": args.gpu,
        "metrics_path": str(metrics_path),
        "eval_work_dir": str(eval_work_dir),
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[run]", " ".join(cmd), flush=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if args.gpu is not None and str(args.gpu).strip():
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu).strip()
        print(f"[gpu] CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}", flush=True)
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)

    if proc.returncode != 0:
        raise SystemExit(f"eval_vqa.py failed with code {proc.returncode}; see {log_path}")
    if metrics_path.exists():
        print(metrics_path.read_text(encoding="utf-8"), flush=True)
    print(f"[done] metrics={metrics_path} log={log_path}", flush=True)


if __name__ == "__main__":
    main()
