"""Fast Standalone Trainer for Text-Free DINOv2 -> Frozen SD-Turbo Visual Projector.

Trains only `DINOv2VisualProjector` (~6-8M params) while keeping SD-Turbo UNet, VAE,
and DINOv2 completely frozen in FP16. Typically takes 1-2 epochs (~10-20 min on a T4).

At the end of each epoch, automatically calibrates and stores the empirical fidelity
steering direction `fidelity_delta = E[proj(clean) - proj(degraded)]` inside the
saved checkpoint (`checkpoints/visual_projector/visual_projector_best.pt`).
"""

import argparse
import os
from pathlib import Path
import random
import sys
import time

if "/kaggle/working/Controllable_Image_Restoration" not in sys.path:
    sys.path.insert(0, "/kaggle/working/Controllable_Image_Restoration")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from config import Config, DebugConfig
from data.selective_dataset import create_controllable_dataset, dataloader_worker_init_fn
from models.controllable_restorer import ControllableRestorer, _spatial_action_context
from models.lora_layers import generator_lora_context, infer_module_dtype
from models.visual_projector import DINOv2VisualProjector
from train import cast_frozen_base_to_fp16, set_seed


def _save_projector(projector: DINOv2VisualProjector, optimizer, epoch: int, best_loss: float, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "best_loss": best_loss,
        "projector_config": projector.get_config_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in projector.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
    }
    torch.save(payload, str(path))
    print(f"Saved visual projector checkpoint -> {path}", flush=True)


@torch.no_grad()
def calibrate_fidelity_delta(
    projector: DINOv2VisualProjector,
    restorer: ControllableRestorer,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
    max_batches: int = 32,
) -> float:
    """Estimate `E[proj(clean) - proj(degraded)]` across paired clean/degraded samples."""
    projector.eval()
    delta_sum = None
    total_n = 0
    for b_idx, batch in enumerate(loader):
        if b_idx >= max_batches:
            break
        clean = batch["clean"].to(device, non_blocking=True)
        src = batch["source"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            sem_c = restorer.semantic_encoder(clean)
            sem_d = restorer.semantic_encoder(src)
            emb_c = projector(sem_c["tokens"], sem_c["global"], steer_alpha=0.0).float()
            emb_d = projector(sem_d["tokens"], sem_d["global"], steer_alpha=0.0).float()
        diff = (emb_c - emb_d).sum(dim=0, keepdim=True)
        delta_sum = diff if delta_sum is None else (delta_sum + diff)
        total_n += int(clean.shape[0])

    if delta_sum is not None and total_n > 0:
        mean_delta = delta_sum / float(total_n)
        projector.set_fidelity_delta(mean_delta)
        norm_val = float(mean_delta.norm().item())
        print(
            f"[Calibration] Computed fidelity_delta from {total_n} pairs (L2 norm = {norm_val:.4f})",
            flush=True,
        )
        return norm_val
    return 0.0


def _compute_diffusion_target(
    pred_type: str,
    eps: torch.Tensor,
    z_0: torch.Tensor,
    sqrt_ab: torch.Tensor,
    sqrt_om: torch.Tensor,
) -> torch.Tensor:
    if pred_type == "v_prediction":
        return sqrt_ab * eps - sqrt_om * z_0
    if pred_type == "sample":
        return z_0
    return eps


def train_projector(args) -> None:
    cfg = DebugConfig() if args.debug else Config()
    cfg.GRADIENT_CHECKPOINTING = False  # UNet is completely frozen; skip ckpt overhead
    if args.mock:
        cfg.GENERATOR_BACKBONE = "mock_tiny"
        cfg.SEMANTIC_ENCODER_TYPE = "mock_tiny"
    if args.data_root:
        cfg.DATASET_PATH = args.data_root
    if args.train_root:
        cfg.TRAIN_DATASET_PATH = args.train_root
    if args.val_root:
        cfg.VAL_DATASET_PATH = args.val_root
    if args.paired_motion_root:
        cfg.PAIRED_MOTION_DATASET_PATH = args.paired_motion_root
    if args.patch_size:
        cfg.PATCH_SIZE = max(64, (int(args.patch_size) // 8) * 8)

    set_seed(cfg.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and bool(cfg.USE_AMP)

    train_ds = create_controllable_dataset(cfg, is_train=True, align_only=True, verbose=True)
    nw = 0 if args.debug else min(4, int(args.num_workers))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=nw,
        pin_memory=(device.type == "cuda"),
        drop_last=len(train_ds) >= int(args.batch_size),
        worker_init_fn=dataloader_worker_init_fn if nw > 0 else None,
    )

    print("[VisualProjector] Loading frozen ControllableRestorer backbones (DINOv2 + SD-Turbo)...", flush=True)
    restorer = ControllableRestorer(cfg).to(device)
    for p in restorer.parameters():
        p.requires_grad = False
    if use_amp:
        cast_frozen_base_to_fp16(restorer, force_unet_fp16=True)
    restorer.eval()

    projector = DINOv2VisualProjector(
        sem_spatial_dim=restorer.semantic_encoder.spatial_dim,
        sem_global_dim=restorer.semantic_encoder.global_dim,
        cross_attn_dim=restorer.cross_attn_dim,
        prompt_seq_len=restorer.prompt_seq_len,
        hidden_dim=int(args.hidden_dim),
        num_layers=int(args.num_layers),
        num_heads=int(args.num_heads),
        base_prompt_embeds=restorer.pos_prompt_embeds,
    ).to(device)

    start_epoch = 1
    best_loss = float("inf")
    optimizer = optim.AdamW(projector.parameters(), lr=float(args.lr), weight_decay=1e-4)

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        projector.load_state_dict(ckpt["state_dict"], strict=False)
        if ckpt.get("optimizer_state_dict"):
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_loss = float(ckpt.get("best_loss", float("inf")))
        print(f"Resumed visual projector from {args.resume} (epoch {start_epoch - 1})", flush=True)

    total_epochs = start_epoch + int(args.epochs) - 1 if args.resume else int(args.epochs)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_epochs - start_epoch + 1), eta_min=float(args.lr) * 0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    n_params = sum(p.numel() for p in projector.parameters() if p.requires_grad)
    print(
        f"[VisualProjector] Trainable params: {n_params:,} | Epochs: {start_epoch}..{total_epochs} | "
        f"Steps/ep: {args.steps_per_epoch} | Patch: {cfg.PATCH_SIZE} | Batch: {args.batch_size}",
        flush=True,
    )

    abar_table = restorer.alphas_cumprod.to(device)
    num_sched = int(abar_table.numel())
    pred_type = getattr(restorer, "prediction_type", "epsilon")
    unet_dtype = infer_module_dtype(restorer.unet, fallback=torch.float32)
    ckpt_dir = Path(args.checkpoint_dir)

    for epoch in range(start_epoch, total_epochs + 1):
        projector.train()
        running_diff = 0.0
        running_align = 0.0
        steps_done = 0
        t_ep = time.perf_counter()

        loader_iter = iter(train_loader)
        max_steps = int(args.steps_per_epoch) if int(args.steps_per_epoch) > 0 else len(train_loader)

        for step in range(1, max_steps + 1):
            try:
                batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                batch = next(loader_iter)

            clean = batch["clean"].to(device, non_blocking=True)
            src = batch["source"].to(device, non_blocking=True)
            bsz = clean.shape[0]

            use_deg = random.random() < float(args.degraded_prob)
            vis_in = src if use_deg else clean

            with torch.no_grad(), generator_lora_context(
                lambda_pix=0.0, lambda_sem=0.0, device=device, spatial_action_map=None
            ):
                z_0 = restorer.skip_vae.encode_target_latents(clean).float()
                sem_in = restorer.semantic_encoder(vis_in)
                sem_clean = restorer.semantic_encoder(clean) if use_deg else None

            t_idx = torch.randint(50, max(51, min(950, num_sched - 1)), (bsz,), device=device, dtype=torch.long)
            abar = abar_table.index_select(0, t_idx).view(-1, 1, 1, 1).float()
            sqrt_ab = torch.sqrt(abar.clamp(min=1e-6))
            sqrt_om = torch.sqrt((1.0 - abar).clamp(min=0.0))
            eps = torch.randn_like(z_0)
            z_t = sqrt_ab * z_0 + sqrt_om * eps
            target = _compute_diffusion_target(pred_type, eps, z_0, sqrt_ab, sqrt_om)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                vis_emb = projector(sem_in["tokens"], sem_in["global"], steer_alpha=0.0)
                with generator_lora_context(
                    lambda_pix=0.0, lambda_sem=0.0, device=device, spatial_action_map=None
                ), _spatial_action_context(None, device=device):
                    pred = restorer.unet(
                        z_t.to(unet_dtype),
                        t_idx,
                        encoder_hidden_states=vis_emb.to(unet_dtype),
                    ).sample.float()

                loss_diff = F.mse_loss(pred, target)
                loss_align = pred.new_zeros(())
                if use_deg and sem_clean is not None and float(args.align_weight) > 0.0:
                    with torch.no_grad():
                        emb_clean = projector(sem_clean["tokens"], sem_clean["global"], steer_alpha=0.0).detach()
                    loss_align = F.mse_loss(vis_emb.float(), emb_clean.float())

                loss = loss_diff + float(args.align_weight) * loss_align

            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
                optimizer.step()

            running_diff += float(loss_diff.detach().item())
            running_align += float(loss_align.detach().item())
            steps_done += 1

            if step == 1 or step % int(args.log_interval) == 0 or step == max_steps:
                dt = time.perf_counter() - t_ep
                print(
                    f"[Epoch {epoch:02d}/{total_epochs:02d}] {step:04d}/{max_steps:04d} | "
                    f"diff={running_diff / steps_done:.4f} align={running_align / steps_done:.4f} | "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} | {dt / steps_done:.2f}s/step",
                    flush=True,
                )

        scheduler.step()
        ep_loss = running_diff / max(1, steps_done)
        calibrate_fidelity_delta(
            projector,
            restorer,
            train_loader,
            device=device,
            use_amp=use_amp,
            max_batches=int(args.calib_batches),
        )
        _save_projector(projector, optimizer, epoch, best_loss, ckpt_dir / "visual_projector_latest.pt")
        if ep_loss < best_loss:
            best_loss = ep_loss
            _save_projector(projector, optimizer, epoch, best_loss, ckpt_dir / "visual_projector_best.pt")


def main():
    parser = argparse.ArgumentParser(description="Train DINOv2 -> Frozen SD-Turbo Visual Projector")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--train-root", type=str, default=None)
    parser.add_argument("--val-root", type=str, default=None)
    parser.add_argument("--paired-motion-root", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints/visual_projector")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--steps-per-epoch", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=320)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--degraded-prob", type=float, default=0.50)
    parser.add_argument("--align-weight", type=float, default=0.05)
    parser.add_argument("--calib-batches", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    train_projector(args)


if __name__ == "__main__":
    main()
