"""
train_vqa.py — Train GNN Token Selector on LLaVA-1.5 (v13).

Only GNN selector is trained (~3M params).
LLaVA LLM + CLIP encoder + MLP projector are all frozen (4-bit NF4).
KG module and FiLM modulation_alpha removed in v13.

Usage (single GPU):
    python train_vqa.py --config configs/vqa_llava15.py --work_dir work_dirs/vqa --run_name run1

Usage (multi-GPU, torchrun):
    torchrun --nproc_per_node=8 train_vqa.py --config configs/vqa_llava15.py \
        --work_dir work_dirs/vqa --run_name run1

Multi-GPU strategy: each rank loads a full 4-bit model independently (no model
sharding). Only the ~3M trainable GNN parameters are gradient-synced via
all_reduce after each backward pass. The 4-bit quantised LLaVA weights are
never communicated across GPUs, avoiding bitsandbytes DDP incompatibility.
Effective batch size = batch_size * grad_accum * world_size.

Data format (LLaVA-Instruct-150K subset):
    JSON list of:
    {
        "id": "...",
        "image": "filename.jpg",          # relative to image_root
        "conversations": [
            {"from": "human", "value": "<image>\nQuestion text"},
            {"from": "gpt",   "value": "Answer text"}
        ]
    }
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

import time
import torch
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.amp import GradScaler, autocast

sys.path.insert(0, str(Path(__file__).parent))
from src.models.gnn_llava import GNNLLaVA
from src.utils.logger import ExpLogger
from src.utils.paths import resolve_training_paths

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

IGNORE_INDEX = -100


# ─────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────

class LLaVAInstructDataset(torch.utils.data.Dataset):
    """LLaVA-Instruct-150K format dataset for HF-native LLaVA-1.5.

    Returns tokenized prompt+answer with image tensor.
    Prompt positions in labels are masked with IGNORE_INDEX.
    """

    def __init__(self, data_path: str, image_root: str, processor,
                 max_length: int = 1024):
        self.data = json.load(open(data_path, encoding="utf-8"))
        self.image_root = Path(image_root)
        self.processor = processor
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        from PIL import Image

        item = self.data[idx]
        img_path = self.image_root / item["image"]
        image = Image.open(img_path).convert("RGB")

        convs = item["conversations"]
        human_text = convs[0]["value"].replace("<image>", "").strip()
        gpt_text = convs[1]["value"].strip()

        prompt = f"USER: <image>\n{human_text}\nASSISTANT: {gpt_text}"
        prompt_only = f"USER: <image>\n{human_text}\nASSISTANT:"

        enc = self.processor(
            text=prompt,
            images=image,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
        )
        input_ids = enc["input_ids"][0]
        pixel_values = enc["pixel_values"][0]
        attention_mask = enc["attention_mask"][0]

        prompt_enc = self.processor(
            text=prompt_only,
            images=image,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
        )
        prompt_len = prompt_enc["input_ids"].shape[1]

        labels = input_ids.clone()
        labels[:prompt_len] = IGNORE_INDEX

        return {
            "input_ids": input_ids,
            "labels": labels,
            "pixel_values": pixel_values,
            "attention_mask": attention_mask,
            "question": human_text,
        }


def collate_fn(batch):
    from torch.nn.utils.rnn import pad_sequence
    input_ids = pad_sequence(
        [b["input_ids"] for b in batch], batch_first=True, padding_value=0
    )
    labels = pad_sequence(
        [b["labels"] for b in batch], batch_first=True, padding_value=IGNORE_INDEX
    )
    attention_mask = pad_sequence(
        [b["attention_mask"] for b in batch], batch_first=True, padding_value=0
    )
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    return {
        "input_ids": input_ids,
        "labels": labels,
        "pixel_values": pixel_values,
        "attention_mask": attention_mask,
        "questions": [b["question"] for b in batch],
    }


# ─────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────

def _gnn_state(model) -> dict:
    """Collect all trainable module state dicts for checkpointing."""
    d = {"gnn_selector": model.gnn_selector.state_dict()}
    if getattr(model, "adaptive_norm", None) is not None:
        d["adaptive_norm"] = model.adaptive_norm.state_dict()
    return d


def train(cfg, work_dir: str, seed: int = 42, run_name: str = "run",
          path_cli=None, max_steps: int = None, resume_from: str = None,
          rank: int = 0, world_size: int = 1):
    resolve_training_paths(cfg, path_cli)
    torch.manual_seed(seed + rank)
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    is_main = (rank == 0)

    run_dir = Path(work_dir) / run_name
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier(device_ids=[rank])  # wait for rank 0 to create run_dir

    exp_logger = ExpLogger(str(run_dir), run_name) if is_main else None
    if is_main:
        logger.info(f"Run dir: {run_dir}")

    # ── model ──
    # Each rank loads a full 4-bit model independently (no model sharding).
    # Only the ~3M trainable GNN parameters are gradient-synced via all_reduce.
    # The 4-bit quantised LLaVA weights are never communicated across GPUs,
    # avoiding bitsandbytes DDP incompatibility.
    model = GNNLLaVA.from_pretrained(
        model_path=cfg.model_path,
        gnn_hidden_dim=cfg.gnn_hidden_dim,
        gnn_text_dim=cfg.gnn_text_dim,
        lambda_div=cfg.lambda_div,
        lambda_distill=cfg.lambda_distill,
        lambda_t_start=cfg.lambda_t_start,
        lambda_t_end=cfg.lambda_t_end,
        lambda_t_warmup_steps=cfg.lambda_t_warmup_steps,
        load_4bit=cfg.load_4bit,
        device_map={"": rank},
        use_adaptive_norm=getattr(cfg, "use_adaptive_norm", False),
        adaptive_norm_text_target=getattr(cfg, "adaptive_norm_text_target", 0.79),
        reweight_alpha=getattr(cfg, "reweight_alpha", 2.0),
        norm_vision_tokens=getattr(cfg, "norm_vision_tokens", False),
        vision_token_target_norm=getattr(cfg, "vision_token_target_norm", 13.0),
    )
    if getattr(cfg, "gradient_checkpointing", False):
        if hasattr(model.llava, "gradient_checkpointing_enable"):
            model.llava.gradient_checkpointing_enable()
            if is_main:
                logger.info("Gradient checkpointing: ON")
    else:
        if is_main:
            logger.info("Gradient checkpointing: OFF (VRAM sufficient)")

    model.train()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if is_main:
        logger.info(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.3f}%)")

    # ── data ──
    dataset = LLaVAInstructDataset(
        data_path=cfg.data_path,
        image_root=cfg.image_root,
        processor=model.processor,
        max_length=getattr(cfg, "max_length", 1024),
    )
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True
    ) if world_size > 1 else None
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=getattr(cfg, "batch_size", 1),
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=getattr(cfg, "num_workers", 0),
        collate_fn=collate_fn,
        pin_memory=False,
    )
    if is_main:
        logger.info(f"Dataset: {len(dataset)} samples, {len(loader)} steps/epoch")

    # ── optimizer + scheduler ──
    grad_accum = getattr(cfg, "grad_accum", 1)
    trainable_params = list(model.gnn_selector.parameters())
    if model.adaptive_norm is not None:
        trainable_params += list(model.adaptive_norm.parameters())
    for p in model.llava.parameters():
        p.requires_grad_(False)
    optimizer = AdamW(trainable_params, lr=getattr(cfg, "lr", 2e-4),
                      weight_decay=getattr(cfg, "weight_decay", 1e-4))

    total_epochs = getattr(cfg, "epochs", 1)
    total_opt_steps = (len(loader) // grad_accum) * total_epochs
    warmup_steps = int(total_opt_steps * 0.03)
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                      total_iters=max(1, warmup_steps))
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_opt_steps - warmup_steps))
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_steps])
    scaler = GradScaler("cuda")

    # ── resume ──
    start_epoch = 1
    resume_global_step = 0
    if resume_from is not None:
        if is_main:
            logger.info(f"Resuming from: {resume_from}")
        resume_ckpt = torch.load(resume_from, map_location="cpu", weights_only=False)
        model.gnn_selector.load_state_dict(resume_ckpt["gnn_selector"])
        if "optimizer" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
        if "scheduler" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler"])
        if "scaler" in resume_ckpt:
            scaler.load_state_dict(resume_ckpt["scaler"])
        start_epoch = resume_ckpt.get("epoch", 1)
        resume_global_step = resume_ckpt.get("global_step", 0)
        if is_main:
            logger.info(f"  Resumed: epoch={start_epoch}, global_step={resume_global_step}")

    eff_batch = getattr(cfg, "batch_size", 1) * grad_accum * world_size
    if is_main:
        logger.info(f"grad_accum={grad_accum}  effective_batch={eff_batch}  "
                    f"world_size={world_size}  opt_steps/epoch={len(loader)//grad_accum}")
    total_steps = (len(loader) // grad_accum) * total_epochs

    dry_run = getattr(cfg, "dry_run", False)
    dry_run_steps = 5
    if dry_run and is_main:
        logger.info("=== DRY RUN MODE: will stop after %d opt-steps ===", dry_run_steps)

    best_loss = float("inf")
    global_step = resume_global_step
    t_start = time.time()
    micro_step = resume_global_step * grad_accum

    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch_loss = 0.0
        optimizer.zero_grad()

        from tqdm import tqdm
        pbar = tqdm(loader, desc=f"Epoch {epoch}", dynamic_ncols=True,
                    disable=(not is_main))
        steps_to_skip = (resume_global_step * grad_accum) if epoch == start_epoch else 0
        if steps_to_skip > 0 and is_main:
            logger.info(f"  Skipping {steps_to_skip} micro-steps (already trained)")

        score_std_buf = []   # rolling buffer for score_std smoothing
        score_ent_buf = []   # rolling buffer for binary entropy smoothing

        for batch_idx, batch in enumerate(pbar):
            if batch_idx < steps_to_skip:
                continue
            input_ids    = batch["input_ids"].to(device)
            labels       = batch["labels"].to(device)
            pixel_values = batch["pixel_values"].to(device, dtype=torch.float16)
            attention_mask = batch["attention_mask"].to(device)
            # Update model's λ_t so gnn_llava.py can use it for distill weight compensation
            t_frac_cur = min(1.0, global_step / max(1, cfg.lambda_t_warmup_steps))
            lambda_t_cur = (cfg.lambda_t_start
                            + (cfg.lambda_t_end - cfg.lambda_t_start) * t_frac_cur)
            model._lambda_t = lambda_t_cur

            with autocast("cuda"):
                outputs = model(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss / grad_accum

            if not loss.requires_grad:
                logger.warning(
                    f"[rank{rank}] loss.requires_grad=False at "
                    f"micro_step={micro_step} global_step={global_step} "
                    f"loss={loss.item():.6f} "
                    f"div_loss_rg={getattr(model._div_loss, 'requires_grad', None)} "
                    f"score_map_rg={getattr(model._last_score_map, 'requires_grad', None)}"
                )
            scaler.scale(loss).backward()
            epoch_loss += loss.item() * grad_accum
            micro_step += 1

            if micro_step % grad_accum == 0:
                if world_size > 1:
                    # Sync scaled gradients across ranks before unscaling.
                    for p in trainable_params:
                        if p.grad is not None:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                    scaler.unscale_(optimizer)
                else:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                # Keep scaler scale in sync across ranks to avoid gradient
                # magnitude mismatch in the next accumulation window.
                if world_size > 1:
                    scale_tensor = torch.tensor(scaler.get_scale(), device=device)
                    dist.broadcast(scale_tensor, src=0)
                    if rank != 0:
                        scaler._scale.fill_(scale_tensor.item())
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                model.step()   # advance model's internal phase counter

                if is_main:
                    if model._last_score_map is not None:
                        sm = model._last_score_map.squeeze().float()
                        score_std_buf.append(sm.std().item())
                        # binary entropy: H(p) = -p*log(p) - (1-p)*log(1-p)
                        p = sm.clamp(1e-6, 1 - 1e-6)
                        bin_ent = -(p * p.log() + (1 - p) * (1 - p).log()).mean().item()
                        score_ent_buf.append(bin_ent)
                        if len(score_std_buf) > 50:
                            score_std_buf.pop(0)
                        if len(score_ent_buf) > 50:
                            score_ent_buf.pop(0)

                    if global_step % 50 == 0 or global_step == 1 or dry_run:
                        real_loss = loss.item() * grad_accum
                        exp_logger.log_step(global_step, real_loss)
                        elapsed = time.time() - t_start
                        sps = elapsed / global_step
                        remaining = (total_steps - global_step) * sps
                        eta = f"{int(remaining//3600)}h{int(remaining%3600//60)}m"
                        t_frac   = min(1.0, global_step / max(1, cfg.lambda_t_warmup_steps))
                        lambda_t = (cfg.lambda_t_start
                                    + (cfg.lambda_t_end - cfg.lambda_t_start) * t_frac)
                        logger.info(f"  step={global_step}/{total_steps}  loss={real_loss:.4f}"
                                    f"  lr={scheduler.get_last_lr()[0]:.2e}"
                                    f"  λ_t={lambda_t:.2f}  eta={eta}"
                                    + (f"  score_std={sum(score_std_buf)/len(score_std_buf):.4f}"
                                       f"  bin_ent={sum(score_ent_buf)/len(score_ent_buf):.4f}"
                                       f"(avg{len(score_std_buf)})"
                                       if score_std_buf else "")
                                    + (f"  gain={model.adaptive_norm.gain.abs().mean().item():.6f}"
                                       if model.adaptive_norm is not None else ""))
                        pbar.set_postfix(loss=f"{real_loss:.4f}", step=global_step)

                    if dry_run and global_step >= dry_run_steps:
                        ckpt = run_dir / "dry_run_ckpt.pth"
                        torch.save({
                            "step": global_step,
                            "gnn_hidden_dim": cfg.gnn_hidden_dim,
                            **_gnn_state(model),
                        }, ckpt)
                        logger.info(f"[DRY RUN] checkpoint saved → {ckpt}")
                        logger.info("[DRY RUN] ALL CHECKS PASSED — safe to run full training")
                        return loss.item() * grad_accum

                    save_interval = getattr(cfg, "save_steps", 1000)
                    if save_interval > 0 and global_step % save_interval == 0:
                        mid_ckpt = {
                            "epoch": epoch, "global_step": global_step,
                            "gnn_hidden_dim": cfg.gnn_hidden_dim,
                            "gnn_text_dim": cfg.gnn_text_dim,
                            **_gnn_state(model),
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                            "scaler": scaler.state_dict(),
                        }
                        torch.save(mid_ckpt, run_dir / f"step_{global_step}.pth")
                        logger.info(f"  → checkpoint saved (step={global_step})")

                if max_steps is not None and global_step >= max_steps:
                    if is_main:
                        logger.info(f"[MAX_STEPS] reached {max_steps} steps, stopping early")
                    return loss.item() * grad_accum

        avg_loss = epoch_loss / len(loader)
        # Multi-GPU: average loss across all ranks before logging.
        if world_size > 1:
            loss_tensor = torch.tensor(avg_loss, device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
            avg_loss = loss_tensor.item()

        if is_main:
            logger.info(f"epoch={epoch}/{total_epochs}  loss={avg_loss:.4f}  "
                        f"lr={scheduler.get_last_lr()[0]:.2e}")
            exp_logger.log_epoch(epoch, avg_loss)

            ckpt = {
                "epoch": epoch,
                "global_step": global_step,
                "gnn_hidden_dim": cfg.gnn_hidden_dim,
                "gnn_text_dim": cfg.gnn_text_dim,
                **_gnn_state(model),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
            }
            torch.save(ckpt, run_dir / f"epoch_{epoch}.pth")

            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save({
                    "epoch": epoch,
                    "global_step": global_step,
                    "gnn_hidden_dim": cfg.gnn_hidden_dim,
                    "gnn_text_dim": cfg.gnn_text_dim,
                    **_gnn_state(model),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                }, run_dir / "best.pth")
                logger.info(f"  → best checkpoint (loss={best_loss:.4f})")

    if is_main:
        logger.info(f"Done. Best loss: {best_loss:.4f}")

    import gc
    del model, optimizer, scaler, loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_loss


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--work_dir", default="work_dirs/vqa")
    parser.add_argument("--run_name", default="run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true",
                        help="Run 5 opt-steps only; verify checkpoint/log paths then exit.")
    parser.add_argument("--max_steps", type=int, default=None,
                        help="Stop training after this many optimizer steps (for smoke tests).")
    parser.add_argument("--resume", default=None, dest="resume_from",
                        help="Path to checkpoint to resume from (e.g. epoch_1.pth or step_5000.pth).")
    parser.add_argument("--model-path", default=None, dest="model_path_cli",
                        help="Override model snapshot dir or Hub id (overrides env).")
    parser.add_argument("--data-root", default=None, dest="data_root_cli",
                        help="Dataset root; joins data_relpath / image_relpath from config.")
    parser.add_argument("--data-path", default=None, dest="data_path_cli",
                        help="Full path to LLaVA-Instruct JSON.")
    parser.add_argument("--image-root", default=None, dest="image_root_cli",
                        help="Full path to COCO train2017 (or image folder).")
    args = parser.parse_args()

    from mmengine.config import Config
    cfg = Config.fromfile(args.config)
    if args.dry_run:
        cfg.dry_run = True
    path_cli = {}
    if args.model_path_cli:
        path_cli["model_path"] = args.model_path_cli
    if args.data_root_cli:
        path_cli["data_root"] = args.data_root_cli
    if args.data_path_cli:
        path_cli["data_path"] = args.data_path_cli
    if args.image_root_cli:
        path_cli["image_root"] = args.image_root_cli

    # torchrun sets LOCAL_RANK / WORLD_SIZE / RANK env vars automatically.
    # Falls back to single-GPU mode when these are absent.
    local_rank  = int(os.environ.get("LOCAL_RANK", 0))
    world_size  = int(os.environ.get("WORLD_SIZE", 1))

    if world_size > 1:
        torch.cuda.set_device(local_rank)   # must be before init_process_group
        dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
        if local_rank == 0:
            logger.info(f"Multi-GPU mode: world_size={world_size}")

    try:
        train(cfg, args.work_dir, args.seed, args.run_name,
              path_cli=path_cli if path_cli else None,
              max_steps=args.max_steps,
              resume_from=args.resume_from,
              rank=local_rank,
              world_size=world_size)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
