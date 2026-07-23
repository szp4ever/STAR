"""
Train the knowledge-gap textual token branch on the same LLaVA-Instruct data.

This script is intentionally separate from train_vqa.py. It loads the existing
visual branch, optionally restores a visual checkpoint, freezes it, and trains
only KnowledgeGapTextTokenModule.
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, str(Path(__file__).parent))
from train_vqa import IGNORE_INDEX, LLaVAInstructDataset, collate_fn
from src.models.gnn_llava import GNNLLaVA
from src.models.textual_token import (
    KnowledgeGapTextTokenModule,
    sequence_confidence_from_logits,
)
from src.utils.logger import ExpLogger
from src.utils.paths import resolve_training_paths


logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def _first_answer_pos(labels: torch.Tensor) -> torch.Tensor:
    valid = labels.ne(IGNORE_INDEX)
    out = torch.full((labels.shape[0],), labels.shape[1],
                     dtype=torch.long, device=labels.device)
    for b in range(labels.shape[0]):
        idx = valid[b].nonzero(as_tuple=True)[0]
        if idx.numel() > 0:
            out[b] = idx[0]
    return out


def _pad_1d(items, pad_value: int):
    max_len = max(x.numel() for x in items)
    out = items[0].new_full((len(items), max_len), pad_value)
    for i, x in enumerate(items):
        out[i, :x.numel()] = x
    return out


def _pad_3d(items):
    max_len = max(x.shape[0] for x in items)
    dim = items[0].shape[-1]
    out = items[0].new_zeros(len(items), max_len, dim)
    for i, x in enumerate(items):
        out[i, :x.shape[0]] = x
    return out


def _question_embeds_from_prompt(model, input_ids, attention_mask, labels):
    embed = model.llava.get_input_embeddings()
    image_token_id = model.llava.config.image_token_index
    answer_pos = _first_answer_pos(labels)

    q_embeds = []
    q_masks = []
    with torch.no_grad():
        for b in range(input_ids.shape[0]):
            end = int(answer_pos[b].item())
            ids = input_ids[b, :end]
            mask = attention_mask[b, :end].bool()
            mask = mask & ids.ne(image_token_id)
            safe_ids = ids.clamp(min=0)
            emb = embed(safe_ids.unsqueeze(0)).squeeze(0).float()
            if mask.any():
                emb = emb[mask]
                q_mask = torch.ones(emb.shape[0], dtype=torch.bool, device=emb.device)
            else:
                emb = emb[:1]
                q_mask = torch.ones(1, dtype=torch.bool, device=emb.device)
            q_embeds.append(emb)
            q_masks.append(q_mask)

    return _pad_3d(q_embeds), _pad_1d(q_masks, 0).bool(), answer_pos


def _visual_branch(model, pixel_values, input_ids):
    llava = model.llava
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

        q_all = model._extract_question_embeds(input_ids).float()
        score_map, _, _, _ = model.gnn_selector(
            selected,
            q_all,
            pseudo_label=None,
            lambda_t=1.0,
        )
        reweighted = model._soft_reweight(
            selected,
            score_map,
            alpha=getattr(model, "_reweight_alpha", 2.0),
        )
        projected = llava.multi_modal_projector(reweighted.half())
        if getattr(model, "_norm_vision_tokens", False):
            target = getattr(model, "_vision_token_target_norm", 13.0)
            cur_norm = projected.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
            projected = (projected.float() / cur_norm * target).to(projected.dtype)

    return reweighted.detach(), projected.detach()


def _build_language_inputs(
    model,
    input_ids,
    attention_mask,
    labels,
    projected_visual,
    insert_tokens=None,
    insert_positions=None,
):
    embed = model.llava.get_input_embeddings()
    image_token_id = model.llava.config.image_token_index
    B = input_ids.shape[0]
    vis_len = projected_visual.shape[1]

    embeds_out = []
    masks_out = []
    labels_out = []
    for b in range(B):
        ids = input_ids[b]
        img_pos = ids.eq(image_token_id).nonzero(as_tuple=True)[0]
        if img_pos.numel() == 0:
            raise RuntimeError("No image token found in input_ids.")
        vis_start = int(img_pos[0].item())
        old_img_len = int(img_pos.numel())
        vis_end_old = vis_start + old_img_len

        before = embed(ids[:vis_start].clamp(min=0).unsqueeze(0)).squeeze(0)
        after = embed(ids[vis_end_old:].clamp(min=0).unsqueeze(0)).squeeze(0)
        emb = torch.cat([before, projected_visual[b], after], dim=0)

        mask = torch.cat([
            attention_mask[b, :vis_start],
            attention_mask.new_ones(vis_len),
            attention_mask[b, vis_end_old:],
        ], dim=0)
        lab = torch.cat([
            labels[b, :vis_start],
            labels.new_full((vis_len,), IGNORE_INDEX),
            labels[b, vis_end_old:],
        ], dim=0)

        if insert_tokens is not None and insert_positions is not None:
            pos_old = int(insert_positions[b].item())
            pos = pos_old
            if pos_old > vis_start:
                pos = pos_old - old_img_len + vis_len
            pos = max(0, min(pos, emb.shape[0]))
            ins = insert_tokens[b].to(dtype=emb.dtype, device=emb.device)
            emb = torch.cat([emb[:pos], ins, emb[pos:]], dim=0)
            mask = torch.cat([
                mask[:pos],
                mask.new_ones(ins.shape[0]),
                mask[pos:],
            ], dim=0)
            lab = torch.cat([
                lab[:pos],
                lab.new_full((ins.shape[0],), IGNORE_INDEX),
                lab[pos:],
            ], dim=0)

        embeds_out.append(emb)
        masks_out.append(mask)
        labels_out.append(lab)

    return _pad_3d(embeds_out), _pad_1d(masks_out, 0), _pad_1d(labels_out, IGNORE_INDEX)


def _textual_state(textual):
    return {"textual_token": textual.state_dict()}


def train(cfg, work_dir, run_name, seed=42, max_steps=None, resume_from=None,
          visual_ckpt=None, path_cli=None, rank=0, world_size=1):
    resolve_training_paths(cfg, path_cli)
    torch.manual_seed(seed + rank)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0

    run_dir = Path(work_dir) / run_name
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier(device_ids=[rank])

    exp_logger = ExpLogger(str(run_dir), run_name) if is_main else None
    if is_main:
        logger.info(f"Run dir: {run_dir}")
        logger.info(f"Model path: {cfg.model_path}")
        logger.info(f"Data path: {cfg.data_path}")

    model = GNNLLaVA.from_pretrained(
        model_path=cfg.model_path,
        gnn_hidden_dim=cfg.gnn_hidden_dim,
        gnn_text_dim=cfg.gnn_text_dim,
        lambda_div=getattr(cfg, "lambda_div", 0.02),
        lambda_distill=getattr(cfg, "lambda_distill", 0.3),
        lambda_t_start=getattr(cfg, "lambda_t_start", 0.5),
        lambda_t_end=getattr(cfg, "lambda_t_end", 5.0),
        lambda_t_warmup_steps=getattr(cfg, "lambda_t_warmup_steps", 9375),
        reweight_alpha=getattr(cfg, "reweight_alpha", 2.0),
        norm_vision_tokens=getattr(cfg, "norm_vision_tokens", False),
        vision_token_target_norm=getattr(cfg, "vision_token_target_norm", 13.0),
        load_4bit=cfg.load_4bit,
        device_map={"": rank},
        use_adaptive_norm=getattr(cfg, "use_adaptive_norm", False),
        adaptive_norm_text_target=getattr(cfg, "adaptive_norm_text_target", 0.79),
    )
    if visual_ckpt:
        ckpt = torch.load(visual_ckpt, map_location="cpu", weights_only=False)
        model.load_modules(ckpt, strict=False)
        if is_main:
            logger.info(f"Loaded frozen visual checkpoint: {visual_ckpt}")

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    textual = KnowledgeGapTextTokenModule(
        visual_dim=1024,
        text_dim=cfg.gnn_text_dim,
        hidden_dim=getattr(cfg, "textual_hidden_dim", 1024),
        num_prototypes=getattr(cfg, "textual_num_prototypes", 8),
        num_heads=getattr(cfg, "textual_num_heads", 8),
        dropout=getattr(cfg, "textual_dropout", 0.0),
        prototype_temperature=getattr(cfg, "prototype_temperature", 0.07),
        recruitment_threshold=getattr(cfg, "recruitment_threshold", 0.5),
        recruitment_temperature=getattr(cfg, "recruitment_temperature", 0.1),
        lambda_tok=getattr(cfg, "lambda_tok", 0.01),
        gate_by_gap=getattr(cfg, "textual_gate_by_gap", False),
    ).to(device)
    textual.train()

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
        trainable = sum(p.numel() for p in textual.parameters() if p.requires_grad)
        logger.info(f"Textual trainable params: {trainable:,}")
        logger.info(f"Dataset: {len(dataset)} samples, {len(loader)} steps/epoch")

    grad_accum = getattr(cfg, "grad_accum", 1)
    params = list(textual.parameters())
    optimizer = AdamW(
        params,
        lr=getattr(cfg, "textual_lr", getattr(cfg, "lr", 2e-4)),
        weight_decay=getattr(cfg, "textual_weight_decay", getattr(cfg, "weight_decay", 1e-4)),
    )
    total_epochs = getattr(cfg, "textual_epochs", getattr(cfg, "epochs", 1))
    total_opt_steps = max(1, (len(loader) // grad_accum) * total_epochs)
    warmup_steps = max(1, int(total_opt_steps * 0.03))
    scheduler = SequentialLR(
        optimizer,
        [
            LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                     total_iters=warmup_steps),
            CosineAnnealingLR(optimizer, T_max=max(1, total_opt_steps - warmup_steps)),
        ],
        milestones=[warmup_steps],
    )
    scaler = GradScaler("cuda")

    start_epoch = 1
    global_step = 0
    if resume_from:
        ckpt = torch.load(resume_from, map_location="cpu", weights_only=False)
        textual.load_state_dict(ckpt["textual_token"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt.get("epoch", 1)
        global_step = ckpt.get("global_step", 0)
        if is_main:
            logger.info(f"Resumed textual checkpoint: {resume_from}")

    lambda_gap = getattr(cfg, "lambda_text_gap", 1.0)
    save_steps = getattr(cfg, "textual_save_steps", getattr(cfg, "save_steps", 1000))
    dry_run = getattr(cfg, "dry_run", False)
    dry_run_steps = 5
    t0 = time.time()
    micro_step = global_step * grad_accum

    for epoch in range(start_epoch, total_epochs + 1):
        textual.train()
        if sampler is not None:
            sampler.set_epoch(epoch)

        from tqdm import tqdm
        pbar = tqdm(loader, desc=f"Textual Epoch {epoch}", dynamic_ncols=True,
                    disable=not is_main)
        optimizer.zero_grad(set_to_none=True)

        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            pixel_values = batch["pixel_values"].to(device, dtype=torch.float16)
            attention_mask = batch["attention_mask"].to(device)

            with torch.no_grad():
                reweighted_visual, projected_visual = _visual_branch(
                    model, pixel_values, input_ids,
                )
                question_embeds, question_mask, insert_pos = _question_embeds_from_prompt(
                    model, input_ids, attention_mask, labels,
                )
                base_embeds, base_mask, base_labels = _build_language_inputs(
                    model, input_ids, attention_mask, labels, projected_visual,
                )
                base_out = model.llava.language_model(
                    inputs_embeds=base_embeds,
                    attention_mask=base_mask,
                    labels=base_labels,
                    use_cache=False,
                )
                base_conf = sequence_confidence_from_logits(base_out.logits, base_labels)

            with autocast("cuda"):
                text_out = textual(
                    reweighted_visual,
                    question_embeds,
                    visual_mask=None,
                    question_mask=question_mask,
                    base_confidence=base_conf,
                )
                insert_tokens = torch.cat([
                    text_out.gap_token.unsqueeze(1),
                    text_out.knowledge_tokens,
                ], dim=1)
                inputs_embeds, new_mask, new_labels = _build_language_inputs(
                    model,
                    input_ids,
                    attention_mask,
                    labels,
                    projected_visual,
                    insert_tokens=insert_tokens,
                    insert_positions=insert_pos,
                )
                out = model.llava.language_model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=new_mask,
                    labels=new_labels,
                    use_cache=False,
                )
                loss = (
                    out.loss.float()
                    + lambda_gap * text_out.gap_loss.float()
                    + text_out.token_sparsity_loss.float()
                ) / grad_accum

            scaler.scale(loss).backward()
            micro_step += 1

            if micro_step % grad_accum == 0:
                if world_size > 1:
                    for p in params:
                        if p.grad is not None:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if is_main:
                    real_loss = loss.item() * grad_accum
                    exp_logger.log_step(global_step, real_loss)
                    if global_step % 10 == 0 or global_step == 1 or dry_run:
                        elapsed = max(1e-6, time.time() - t0)
                        eta_s = (total_opt_steps - global_step) * (elapsed / max(global_step, 1))
                        logger.info(
                            f"step={global_step}/{total_opt_steps} "
                            f"loss={real_loss:.4f} "
                            f"lm={out.loss.item():.4f} "
                            f"gap={text_out.gap_loss.item():.4f} "
                            f"tok={text_out.token_sparsity_loss.item():.4f} "
                            f"base_conf={base_conf.mean().item():.4f} "
                            f"gap_score={text_out.gap_score.mean().item():.4f} "
                            f"lr={scheduler.get_last_lr()[0]:.2e} "
                            f"eta={int(eta_s//3600)}h{int((eta_s%3600)//60)}m"
                        )
                        pbar.set_postfix(loss=f"{real_loss:.4f}", step=global_step)

                    if dry_run and global_step >= dry_run_steps:
                        ckpt_path = run_dir / "dry_run_textual.pth"
                        torch.save({
                            "epoch": epoch,
                            "global_step": global_step,
                            **_textual_state(textual),
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                            "scaler": scaler.state_dict(),
                        }, ckpt_path)
                        logger.info(f"[DRY RUN] saved {ckpt_path}")
                        return real_loss

                    if save_steps > 0 and global_step % save_steps == 0:
                        ckpt_path = run_dir / f"textual_step_{global_step}.pth"
                        torch.save({
                            "epoch": epoch,
                            "global_step": global_step,
                            **_textual_state(textual),
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                            "scaler": scaler.state_dict(),
                        }, ckpt_path)
                        logger.info(f"checkpoint saved: {ckpt_path}")

                if max_steps is not None and global_step >= max_steps:
                    return loss.item() * grad_accum

        if is_main:
            ckpt_path = run_dir / f"textual_epoch_{epoch}.pth"
            torch.save({
                "epoch": epoch,
                "global_step": global_step,
                **_textual_state(textual),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
            }, ckpt_path)
            logger.info(f"epoch checkpoint saved: {ckpt_path}")

    return 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--work_dir", default="work_dirs/textual")
    parser.add_argument("--run_name", default="run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--resume", default=None, dest="resume_from")
    parser.add_argument("--visual-ckpt", default=None)
    parser.add_argument("--model-path", default=None, dest="model_path_cli")
    parser.add_argument("--data-root", default=None, dest="data_root_cli")
    parser.add_argument("--data-path", default=None, dest="data_path_cli")
    parser.add_argument("--image-root", default=None, dest="image_root_cli")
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

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{local_rank}"),
        )
        if local_rank == 0:
            logger.info(f"Multi-GPU mode: world_size={world_size}")

    try:
        train(
            cfg,
            args.work_dir,
            args.run_name,
            seed=args.seed,
            max_steps=args.max_steps,
            resume_from=args.resume_from,
            visual_ckpt=args.visual_ckpt,
            path_cli=path_cli if path_cli else None,
            rank=local_rank,
            world_size=world_size,
        )
    finally:
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
