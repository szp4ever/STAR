#!/usr/bin/env python3
"""M4 POPE hallucination subset analysis for the visual branch.

This script evaluates the current full visual method on POPE-style yes/no
questions and reports absent-object false positive rate. It is a diagnostic
analysis, not a module ablation.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from visual_common import load_gnn_llava, load_samples, restrict_visible_gpu, save_json


def yes_no_ids(tokenizer) -> dict[str, int]:
    ids = {}
    for label, variants in {
        "yes": ["yes", "Yes", " yes", " Yes"],
        "no": ["no", "No", " no", " No"],
    }.items():
        for v in variants:
            toks = tokenizer.encode(v, add_special_tokens=False)
            if toks:
                ids[label] = toks[-1] if len(toks) > 1 else toks[0]
                break
    if "yes" not in ids or "no" not in ids:
        raise RuntimeError(f"Could not get yes/no token ids: {ids}")
    return ids


def normalize_answer(ans: str) -> str:
    a = ans.strip().lower()
    if a.startswith("y") or a in {"1", "true"}:
        return "yes"
    if a.startswith("n") or a in {"0", "false"}:
        return "no"
    return ""


def build_yesno_prompt(question: str) -> str:
    return f"USER: <image>\n{question}\nAnswer yes or no. ASSISTANT:"


def predict_yesno(model, processor, sample, ids: dict[str, int], device: str) -> dict:
    prompt = build_yesno_prompt(sample.question)
    inputs = processor(text=prompt, images=sample.image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    try:
        model._question_embeds = model._extract_question_embeds(inputs["input_ids"])
        with torch.inference_mode():
            out = model.llava(
                input_ids=inputs["input_ids"],
                pixel_values=inputs.get("pixel_values"),
                attention_mask=inputs.get("attention_mask"),
            )
        logits = out.logits[0, -1, :]
        scores = {"yes": float(logits[ids["yes"]].item()), "no": float(logits[ids["no"]].item())}
        pred = "yes" if scores["yes"] >= scores["no"] else "no"
        score_map = None
        if getattr(model, "_last_score_map", None) is not None:
            score_map = model._last_score_map[0, :, 0].detach().float().cpu().numpy()
        return {
            "pred": pred,
            "yes_score": scores["yes"],
            "no_score": scores["no"],
            "yes_minus_no": scores["yes"] - scores["no"],
            "score_std": float(np.std(score_map)) if score_map is not None else float("nan"),
        }
    finally:
        model._question_embeds = None


def compute_metrics(rows: list[dict]) -> dict:
    usable = [r for r in rows if r["answer"] in {"yes", "no"}]
    tp = sum(1 for r in usable if r["answer"] == "yes" and r["pred"] == "yes")
    fp = sum(1 for r in usable if r["answer"] == "no" and r["pred"] == "yes")
    tn = sum(1 for r in usable if r["answer"] == "no" and r["pred"] == "no")
    fn = sum(1 for r in usable if r["answer"] == "yes" and r["pred"] == "no")
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "n": len(usable),
        "accuracy": (tp + tn) / max(1, len(usable)),
        "precision_yes": precision,
        "recall_yes": recall,
        "f1_yes": f1,
        "false_positive_rate_absent": fp / max(1, fp + tn),
        "false_negative_rate_present": fn / max(1, tp + fn),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="POPE")
    parser.add_argument("--tsv", default=None)
    parser.add_argument("--lmu-root", default=None)
    parser.add_argument("--model-path", default="/hy-tmp/models/llava-1.5-13b-hf")
    parser.add_argument("--ckpt", default="work_dirs/run_final/13b_v16/run1/best.pth")
    parser.add_argument("--gnn-text-dim", type=int, default=5120)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--out-dir", default="work_dirs/visual_experiments/pope_hallucination")
    parser.add_argument("--gpu", default=None, help="Physical GPU id, e.g. 6. Sets CUDA_VISIBLE_DEVICES.")
    args = parser.parse_args()
    restrict_visible_gpu(args.gpu)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_gnn_llava(args.model_path, args.ckpt, gnn_text_dim=args.gnn_text_dim, reweight_alpha=2.0)
    processor = model.processor
    device = str(next(model.gnn_selector.parameters()).device)
    ids = yes_no_ids(processor.tokenizer)
    samples = load_samples(args.dataset, args.tsv, limit=args.limit, lmu_root=args.lmu_root)

    rows = []
    for i, sample in enumerate(samples, 1):
        ans = normalize_answer(sample.answer)
        if not ans:
            continue
        pred = predict_yesno(model, processor, sample, ids, device)
        row = {
            "index": sample.idx,
            "question": sample.question,
            "answer": ans,
            "split": sample.split,
            **pred,
            "correct": pred["pred"] == ans,
        }
        rows.append(row)
        if i % 100 == 0:
            print(f"[pope] {i}/{len(samples)}", flush=True)

    csv_path = out_dir / "pope_predictions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fields = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    summary = compute_metrics(rows)
    by_split = {}
    for split in sorted({r.get("split", "") for r in rows}):
        sub = [r for r in rows if r.get("split", "") == split]
        by_split[split or "unknown"] = compute_metrics(sub)
    out = {"overall": summary, "by_split": by_split, "csv": str(csv_path)}
    save_json(out_dir / "pope_hallucination_summary.json", out)
    print(f"[done] {out}", flush=True)


if __name__ == "__main__":
    main()
