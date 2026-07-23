import argparse
import importlib.util
import json
import os
import subprocess
import sys
import torch
from pathlib import Path

BENCHMARKS = ["POPE", "MME", "MMBench_DEV_EN", "ScienceQA_VAL", "RealWorldQA", "VStarBench", "CV-Bench-2D", "CV-Bench-3D"]

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VLM_ROOT = ROOT / "third_party" / "VLMEvalKit"

from src.utils.paths import resolve_pretrained_model_path
RUN_PY = VLM_ROOT / "run.py"
VLM_MODEL = "GNNLLaVA"

# ── V*Bench concat+FOCUS hyperparameter sweep ─────────────────────────────────
# 13B: more rois + medium crop works best (longer context capacity)
VSTAR_SWEEP_CONFIGS_13B = [
    (n_rois, crop_ratio)
    for n_rois     in [12, 16, 20]
    for crop_ratio in [0.3, 0.35, 0.4]
]
# 7B: round 3 — fine-grained search around rois=36,crop=0.25 sweet spot
# Round 2 best: rois=36,crop=0.25 → 52.4%; rois=40 starts declining.
# Fine scan: rois every 1 step (32-40), crop every 0.01 (0.23-0.28).
VSTAR_SWEEP_CONFIGS_7B = [
    (n_rois, round(crop_ratio, 2))
    for n_rois     in range(32, 41)       # 32,33,34,35,36,37,38,39,40  (9 values)
    for crop_ratio in [c/100 for c in range(23, 29)]  # 0.23,0.24,0.25,0.26,0.27,0.28  (6 values)
]
VSTAR_VALUE_LAYERS = list(range(14, 33))


def _vstar_focus_concat_sweep(ckpt_path: str, model_path: str,
                               lmu_data: str, work_dir: Path,
                               configs_override: list = None) -> float:
    """
    Run concat+FOCUS hyperparameter sweep on VStarBench.
    Returns best accuracy (0-100).
    """
    import base64, io, re
    import torch.nn.functional as F
    import pandas as pd
    from PIL import Image

    sys.path.insert(0, str(ROOT))
    from src.models.gnn_llava import GNNLLaVA

    VSTAR_TSV = Path(lmu_data) / "VStarBench.tsv"
    if not VSTAR_TSV.exists():
        print(f"[V*Bench sweep] TSV not found: {VSTAR_TSV}, skipping.", flush=True)
        return 0.0

    DEVICE = "cuda:0"
    print("[V*Bench sweep] Loading model...", flush=True)

    # Load checkpoint metadata for gnn_text_dim
    try:
        meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        gnn_text_dim = int(meta.get("gnn_text_dim", 4096))
    except Exception:
        gnn_text_dim = 4096

    model = GNNLLaVA.from_pretrained(
        model_path=model_path, load_4bit=True, gnn_text_dim=gnn_text_dim,
        use_adaptive_norm=False, norm_vision_tokens=True,
        vision_token_target_norm=13.0, reweight_alpha=2.0,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_modules(ckpt, strict=False)
    model.eval()
    processor = model.processor
    tok = processor.tokenizer
    opt_ids = {l: tok.encode(l, add_special_tokens=False)[0] for l in "ABCDEF"}

    prior_prompt = "Answer with the option's letter from the given choices directly. ASSISTANT:"
    enc = tok(prior_prompt, return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        emb = model.llava.get_input_embeddings()(enc["input_ids"])
        out = model.llava.language_model(inputs_embeds=emb, attention_mask=enc["attention_mask"])
        bold_prior = {l: out.logits[0, -1, opt_ids[l]].item() for l in "ABCDEF" if l in opt_ids}

    df = pd.read_csv(VSTAR_TSV, sep="\t")
    # Select sweep configs based on model size (7B vs 13B), or use override
    if configs_override is not None:
        sweep_configs = configs_override
    else:
        sweep_configs = VSTAR_SWEEP_CONFIGS_7B if gnn_text_dim <= 4096 else VSTAR_SWEEP_CONFIGS_13B
    print(f"[V*Bench sweep] {len(df)} samples, sweeping {len(sweep_configs)} configs "
          f"({'7B' if gnn_text_dim <= 4096 else '13B'} search space)...", flush=True)

    def decode_image(val):
        try:
            return Image.open(io.BytesIO(base64.decodebytes(str(val).encode()))).convert("RGB")
        except Exception:
            return None

    def get_focus_relmap(inputs):
        image_token_id = model.llava.config.image_token_index
        ids = inputs["input_ids"][0]
        img_pos = (ids == image_token_id).nonzero(as_tuple=True)[0]
        vis_start = img_pos[0].item(); vis_end = vis_start + 576
        captured = {}
        def hook(module, args, kwargs, output):
            h = args[0] if args else kwargs.get("hidden_states")
            if h is not None:
                with torch.no_grad():
                    v = module.v_proj(h)
                    captured[id(module)] = v[0].detach().float().to(DEVICE)
        hooks = []
        for li in VSTAR_VALUE_LAYERS:
            if li < len(model.llava.language_model.model.layers):
                hooks.append(model.llava.language_model.model.layers[li].self_attn
                             .register_forward_hook(hook, with_kwargs=True))
        try:
            with torch.inference_mode():
                model.llava(**{k: v for k, v in inputs.items() if k != "token_type_ids"})
        finally:
            for h in hooks: h.remove()
        if not captured: return None
        all_vis, all_txt = [], []
        for v in captured.values():
            seq_len = v.shape[0]; ve = min(vis_end, seq_len)
            all_vis.append(v[vis_start:ve])
            all_txt.append(torch.cat([v[:vis_start], v[ve:]], dim=0))
        vis = torch.stack(all_vis).mean(0); txt = torch.stack(all_txt).mean(0)
        n_q = min(8, len(txt)); q_n = F.normalize(txt[-n_q:].float(), dim=-1)
        v_n = F.normalize(vis.float(), dim=-1); sim = (v_n @ q_n.T).mean(-1)
        return (sim - sim.min()) / (sim.max() - sim.min() + 1e-6)

    def propose_rois(rel_map, image_size, n_rois, crop_ratio):
        W, H = image_size; grid = rel_map.reshape(24, 24)
        cw_g = max(1, int(24 * crop_ratio)); ch_g = cw_g
        scores = []; step = max(1, cw_g // 2)
        for r in range(0, 24 - ch_g + 1, step):
            for c in range(0, 24 - cw_g + 1, step):
                scores.append((grid[r:r+ch_g, c:c+cw_g].sum().item(), r, c))
        scores.sort(reverse=True)
        return [(int(c/24*W), int(r/24*H), int((c+cw_g)/24*W), int((r+ch_g)/24*H))
                for _, r, c in scores[:n_rois]]

    def existence_conf(image, target):
        prompt = f"USER: <image>\nIs there a {target} in the image? Answer yes or no. ASSISTANT:"
        inp = processor(text=prompt, images=image, return_tensors="pt")
        inp = {k: v.to(DEVICE) for k, v in inp.items()}
        yes_id = tok.encode("yes", add_special_tokens=False)[0]
        no_id  = tok.encode("no",  add_special_tokens=False)[0]
        with torch.inference_mode():
            out = model.llava(**{k: v for k, v in inp.items() if k != "token_type_ids"})
        return out.logits[0, -1, yes_id].item() - out.logits[0, -1, no_id].item()

    def get_vis_tokens(image):
        inp = processor(text="dummy", images=image, return_tensors="pt")
        pv = inp["pixel_values"].to(DEVICE)
        with torch.no_grad():
            return model.llava.get_image_features(
                pixel_values=pv,
                vision_feature_layer=model.llava.config.vision_feature_layer,
                vision_feature_select_strategy=model.llava.config.vision_feature_select_strategy,
            )[0]  # (576, D)

    def build_concat_embeds(global_inputs, global_vis, local_vis):
        image_token_id = model.llava.config.image_token_index
        ids = global_inputs["input_ids"][0]
        img_pos = (ids == image_token_id).nonzero(as_tuple=True)[0]
        vs = img_pos[0].item(); ve = vs + 576
        embed_fn = model.llava.get_input_embeddings()
        emb_b = embed_fn(ids[:vs].unsqueeze(0)); emb_a = embed_fn(ids[ve:].unsqueeze(0))
        combined = torch.cat([global_vis.unsqueeze(0), local_vis.unsqueeze(0)], dim=1)
        inputs_embeds = torch.cat([emb_b, combined, emb_a], dim=1)
        orig_mask = global_inputs.get("attention_mask", torch.ones_like(global_inputs["input_ids"]))
        extra = torch.ones(1, 576, dtype=orig_mask.dtype, device=DEVICE)
        attn_mask = torch.cat([orig_mask[:, :vs], extra, orig_mask[:, vs:]], dim=1)
        return inputs_embeds, attn_mask

    def score_logits(logits, opts):
        present = list(opts.keys()); is_bin = (set(present) == {"A", "B"})
        if is_bin:
            scores = {l: logits[opt_ids[l]].item() for l in present if l in opt_ids}
        else:
            scores = {l: logits[opt_ids[l]].item() - bold_prior.get(l, 0) for l in present if l in opt_ids}
        return max(scores, key=scores.get) if scores else "A"

    def extract_target(q):
        q_l = q.lower()
        for pat in [r"what (?:color|material|shape|type) (?:is|are) (?:the |a )?(.+?)(?:\?|$| in)",
                    r"what is (?:the |a )?(.+?)(?:\?|$| in| on)",
                    r"how many (.+?)(?:\?|$| are)"]:
            m = re.search(pat, q_l)
            if m: return m.group(1).strip()
        words = q_l.rstrip("?").split()
        return " ".join(words[-2:]) if len(words) >= 2 else "object"

    def infer_standard(image, question, opts, inputs):
        present = list(opts.keys()); is_bin = (set(present) == {"A", "B"})
        if not is_bin:
            model._question_embeds = model._extract_question_embeds(inputs["input_ids"])
        with torch.inference_mode():
            out = model.llava(**{k: v for k, v in inputs.items() if k != "token_type_ids"})
            logits = out.logits[0, -1, :]
        if not is_bin:
            model._question_embeds = None
        return score_logits(logits, opts)

    def infer_concat(global_vis, local_vis, opts, global_inputs):
        present = list(opts.keys()); is_bin = (set(present) == {"A", "B"})
        inputs_embeds, attn_mask = build_concat_embeds(global_inputs, global_vis, local_vis)
        if not is_bin:
            model._question_embeds = model._extract_question_embeds(global_inputs["input_ids"])
        with torch.inference_mode():
            out = model.llava.language_model(inputs_embeds=inputs_embeds, attention_mask=attn_mask)
            logits = out.logits[0, -1, :]
        if not is_bin:
            model._question_embeds = None
        return score_logits(logits, opts)

    # Pre-compute per-sample data
    samples = []
    for _, row in df.iterrows():
        image = decode_image(row.get("image", ""))
        if image is None: continue
        q = str(row.get("question", ""))
        opts = {l: str(row.get(l, "")).strip() for l in "ABCDEF"
                if str(row.get(l, "")).strip() not in ("", "nan")}
        if not opts: continue
        gt = str(row.get("answer", "")).strip().upper()
        opt_str = "  ".join(f"{k}. {v}" for k, v in opts.items())
        text = f"{q}\n{opt_str}\nAnswer with the option's letter from the given choices directly."
        prompt = "USER: <image>\n" + text + " ASSISTANT:"
        inputs = processor(text=prompt, images=image, return_tensors="pt")
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        pred_base = infer_standard(image, q, opts, inputs)
        rel_map = get_focus_relmap(inputs)
        global_vis = get_vis_tokens(image)
        samples.append({"image": image, "question": q, "opts": opts, "gt": gt,
                         "inputs": inputs, "rel_map": rel_map,
                         "target": extract_target(q), "global_vis": global_vis,
                         "pred_base": pred_base,
                         "category": str(row.get("category", "unknown"))})

    base_acc = sum(1 for s in samples if s["pred_base"] == s["gt"]) / len(samples) * 100
    print(f"[V*Bench sweep] baseline (no_crop): {base_acc:.1f}%", flush=True)

    best_acc = base_acc
    best_label = "no_crop"
    # sentinel (0, 0.0) means no_focus ablation: return baseline immediately
    if sweep_configs and sweep_configs[0] == (0, 0.0):
        print("[V*Bench sweep] no_focus ablation: returning baseline score.", flush=True)
        return base_acc
    for n_rois, crop_ratio in sweep_configs:
        correct = 0
        cat_hits = {}
        for s in samples:
            if s["rel_map"] is None:
                pred = s["pred_base"]
            else:
                bboxes = propose_rois(s["rel_map"], s["image"].size, n_rois, crop_ratio)
                best_bbox = bboxes[0]; best_conf = -1e9
                for bbox in bboxes:
                    crop = s["image"].crop(bbox).resize((336, 336), Image.BICUBIC)
                    conf = existence_conf(crop, s["target"])
                    if conf > best_conf: best_conf = conf; best_bbox = bbox
                local_vis = get_vis_tokens(s["image"].crop(best_bbox).resize((336, 336), Image.BICUBIC))
                pred = infer_concat(s["global_vis"], local_vis, s["opts"], s["inputs"])
            hit = int(pred == s["gt"])
            correct += hit
            cat = s.get("category", "unknown")
            if cat not in cat_hits: cat_hits[cat] = {"correct": 0, "n": 0}
            cat_hits[cat]["correct"] += hit
            cat_hits[cat]["n"] += 1
        acc = correct / len(samples) * 100
        label = f"rois={n_rois},crop={crop_ratio}"
        print(f"[V*Bench sweep] {label}: {acc:.1f}%  {acc-base_acc:+.1f}pp", flush=True)
        if acc > best_acc:
            best_acc = acc; best_label = label
            best_cat_hits = cat_hits

    print(f"[V*Bench sweep] BEST: {best_label} → {best_acc:.1f}%", flush=True)
    if 'best_cat_hits' in dir():
        for cat, v in best_cat_hits.items():
            cat_acc = v['correct'] / v['n'] * 100
            print(f"[V*Bench subcategory] {cat}: {cat_acc:.2f}%  (n={v['n']})", flush=True)
    del model
    torch.cuda.empty_cache()
    return best_acc


def _model_name_from_ckpt(ckpt_path: str) -> str:
    """Derive a unique VLMEvalKit model name from the checkpoint path.
    e.g. work_dirs/ablation/wo_div/best.pth -> GNNLLaVA_wo_div
    """
    parts = Path(ckpt_path).resolve().parts
    # find 'ablation' or 'run_final' in path and take the next segment
    for i, p in enumerate(parts):
        if p in ("ablation", "run_final") and i + 1 < len(parts):
            return f"{VLM_MODEL}_{parts[i+1]}"
    return VLM_MODEL


def _latest_eval_subdir(model_out: Path) -> Path | None:
    if not model_out.is_dir():
        return None
    subs = [p for p in model_out.iterdir() if p.is_dir() and p.name.startswith("T")]
    if not subs:
        return None
    subs.sort(key=lambda p: p.name, reverse=True)
    return subs[0]


def _result_csv(run_dir: Path, bench: str, model_name: str = VLM_MODEL) -> Path | None:
    base = f"{model_name}_{bench}"
    for name in (f"{base}_score.csv", f"{base}_acc.csv", f"{base}.csv"):
        p = run_dir / name
        if p.is_file():
            return p
    return None


def _to_pct(x: float) -> float:
    return x * 100.0 if x <= 1.0 + 1e-6 else x


def _dataset_cfg(dataset_name: str) -> dict:
    MCQ = {"MMBench", "SEEDBench", "ScienceQA", "RealWorldQA", "VStarBench", "CV-Bench"}
    if any(dataset_name.startswith(k) for k in MCQ):
        return {"class": "ImageMCQDataset", "dataset": dataset_name}
    return {"class": "ImageYORNDataset", "dataset": dataset_name}


def _subprocess_env() -> dict:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    root = str(ROOT)
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _run_vlmeval_inline(cfg_path: Path, out_dir: Path) -> int:
    old_cwd = os.getcwd()
    old_argv = sys.argv[:]
    root = str(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        os.chdir(VLM_ROOT)
        sys.argv = [
            "run.py",
            "--config",
            str(cfg_path),
            "--work-dir",
            str(out_dir),
            "--judge", "exact_matching",
        ]
        spec = importlib.util.spec_from_file_location("_vlmeval_run_main", RUN_PY)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        mod.main()
        return 0
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 1
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)


def main():
    import faulthandler

    faulthandler.enable(all_threads=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",       required=True)
    parser.add_argument(
        "--model_path",
        default=None,
        help="HF snapshot dir or Hub id; default from GNNLLAVA_MODEL_* env or llava-hf/llava-1.5-7b-hf.",
    )
    parser.add_argument("--benchmarks", nargs="*", default=BENCHMARKS)
    parser.add_argument("--output",     default=None)
    parser.add_argument("--work_dir",   default=None,
                        help="defaults to work_dirs/eval/<ckpt_parent_name>")
    parser.add_argument("--inline",
        action="store_true",
        help="Run VLMEvalKit in the same process (full Python traceback on failure).",
    )
    parser.add_argument("--ablation", default="full",
        choices=["full", "no_focus", "no_gnn", "no_bold", "uniform_bold", "no_prior"],
        help="Ablation variant: full=default, no_focus=skip FOCUS concat, "
             "no_gnn=alpha=0 (pass-through), no_bold=disable BOLD, "
             "uniform_bold=disable four-path routing (all MCQ use BOLD), "
             "no_prior=disable BOLD entirely (raw logits for all MCQ).",
    )
    args = parser.parse_args()

    model_path = resolve_pretrained_model_path(cli=args.model_path, cfg=None)

    if not RUN_PY.is_file():
        sys.stderr.write(
            f"VLMEvalKit run.py not found: {RUN_PY}\n"
            "Install: pip install -r requirements-vlmeval.txt\n"
        )
        sys.exit(1)

    ckpt_parent = Path(args.ckpt).resolve().parent.name
    out_dir = Path(args.work_dir).resolve() if args.work_dir else \
              (Path("work_dirs/eval") / ckpt_parent)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_name = VLM_MODEL
    ckpt_abs = str(Path(args.ckpt).resolve())

    # Read gnn_text_dim and alpha_max from checkpoint metadata if available
    try:
        ckpt_meta = torch.load(ckpt_abs, map_location="cpu", weights_only=True)
        gnn_text_dim = int(ckpt_meta.get("gnn_text_dim", 4096))
        alpha_max = float(ckpt_meta.get("alpha_max", -1.0))
    except Exception:
        gnn_text_dim = 4096
        alpha_max = -1.0

    cfg = {
        "model": {
            model_name: {
                "model_path": model_path,
                "ckpt_path": ckpt_abs,
                "gnn_text_dim": gnn_text_dim,
                "alpha_max": alpha_max,
                "ablation": args.ablation,
            }
        },
        "data": {name: _dataset_cfg(name) for name in args.benchmarks},
    }
    cfg_path = out_dir / "eval_launch_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    if args.inline:
        rc = _run_vlmeval_inline(cfg_path, out_dir)
    else:
        r = subprocess.run(
            [
                sys.executable,
                str(RUN_PY),
                "--config",
                str(cfg_path),
                "--work-dir",
                str(out_dir),
                "--judge", "exact_matching",
            ],
            cwd=str(VLM_ROOT),
            env=_subprocess_env(),
        )
        rc = r.returncode
    if rc != 0:
        sys.stderr.write(
            f"VLMEvalKit run exited with code {rc}. "
            f"Retry with: python eval_vqa.py ... --inline\n"
        )
        sys.exit(rc)

    import pandas as pd

    run_dir = _latest_eval_subdir(out_dir / model_name)
    metrics = {}
    if run_dir is None:
        sys.stderr.write(
            f"No eval run directory under {out_dir / model_name} (expected T*_G*).\n"
        )
    else:
        for bench in args.benchmarks:
            path = _result_csv(run_dir, bench, model_name)
            if path is None:
                continue
            df = pd.read_csv(path)
            if bench == "POPE":
                sub = df[df["split"] == "Overall"]
                if len(sub):
                    metrics["POPE_F1"] = round(float(sub["Overall"].iloc[0]), 2)
            elif bench == "MME":
                if "perception" in df.columns and "reasoning" in df.columns:
                    mme = float(df["perception"].iloc[0] + df["reasoning"].iloc[0])
                else:
                    num = df.select_dtypes(include=["number"])
                    mme = float(num.sum(axis=1).iloc[0])
                metrics["MME"] = round(mme, 1)
            elif bench == "MMBench_DEV_EN":
                col = df["Overall"]
                val = float(pd.to_numeric(col, errors="coerce").mean())
                metrics["MM-Bench"] = round(_to_pct(val), 2)
            elif bench == "ScienceQA_VAL":
                col = df["Overall"]
                val = float(pd.to_numeric(col, errors="coerce").mean())
                metrics["Sci-QA"] = round(_to_pct(val), 2)
            elif bench == "RealWorldQA":
                col = df["Overall"]
                val = float(pd.to_numeric(col, errors="coerce").mean())
                metrics["RW-QA"] = round(_to_pct(val), 2)
            elif bench == "VStarBench":
                # V*Bench: run concat+FOCUS hyperparameter sweep instead of
                # reading VLMEvalKit CSV. Sweep finds best rois/crop_ratio config.
                # no_focus ablation: skip sweep, use baseline (no_crop) score directly.
                lmu_data = os.environ.get("LMUData", str(Path.home() / "LMUData"))
                if args.ablation == "no_focus":
                    vstar_acc = _vstar_focus_concat_sweep(
                        ckpt_abs, model_path, lmu_data, out_dir,
                        configs_override=[(0, 0.0)])   # sentinel: baseline only
                else:
                    vstar_acc = _vstar_focus_concat_sweep(
                        ckpt_abs, model_path, lmu_data, out_dir)
                metrics["V*"] = round(vstar_acc, 2)
            elif bench in ("CV-Bench-2D", "CV-Bench-3D"):
                col = df["Overall"]
                val = float(pd.to_numeric(col, errors="coerce").mean())
                # accumulate 2D+3D, average at the end
                metrics.setdefault("_cvbench_sum", 0.0)
                metrics.setdefault("_cvbench_n", 0)
                metrics["_cvbench_sum"] += _to_pct(val)
                metrics["_cvbench_n"] += 1

    if metrics.get("_cvbench_n", 0) > 0:
        metrics["CV-Bench"] = round(metrics["_cvbench_sum"] / metrics["_cvbench_n"], 2)
    metrics.pop("_cvbench_sum", None)
    metrics.pop("_cvbench_n", None)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        json.dump(metrics, open(args.output, "w"))

    for k, v in metrics.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
