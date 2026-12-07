"""Fast Multi-GPU (DDP) Trainer for Targeted In-Space SD-Turbo Feature Corrector (`up_1` + `up_2`).

Trains only `UNetFeatureCorrector` (~3.4M params) while keeping SD-Turbo UNet, VAE,
and your Stage-1 ControllableRestorer completely frozen in FP16.
Automatically launches 2-GPU DDP on Kaggle 2x T4 (pass `--no-ddp` to force 1 GPU).

Objective (sharpness-first, no heavy pixel L1):
  1. Direct internal feature alignment on `up_1` & `up_2`: L1(h_corr, h_clean)
  2. Low-pass RGB Charbonnier anchor (preserves colors/layout without blurring texture)
  3. Real VGG-LPIPS perceptual loss (loaded directly without unused VGG19)
  4. Full-res UNet Pixel Discriminator GAN loss (after short 200-step D warmup)
"""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Dict

if "/kaggle/working/Controllable_Image_Restoration" not in sys.path:
    sys.path.insert(0, "/kaggle/working/Controllable_Image_Restoration")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from config import Config, DebugConfig
from data.selective_dataset import create_controllable_dataset, dataloader_worker_init_fn
from losses.controllable_losses import UNetPixelDiscriminatorSN
from models.controllable_restorer import ControllableRestorer, _spatial_action_context
from models.feature_corrector import UNetFeatureCorrector, probe_unet_up_channels
from models.lora_layers import generator_lora_context, infer_module_dtype
from train import _detect_visible_gpu_count, cast_frozen_base_to_fp16, set_seed
from utils.semantic_mask import parse_action_spec

cv2.setNumThreads(0)


def _launch_ddp(num_gpus: int) -> None:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc_per_node={num_gpus}",
        os.path.abspath(__file__),
        *sys.argv[1:],
    ]
    print(f"✓ Launching {num_gpus}-GPU DistributedDataParallel (DDP) feature corrector training...", flush=True)
    proc = subprocess.Popen(cmd, env=env)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"DDP feature corrector training exited with code {rc}")


def _save_corrector(
    corrector: UNetFeatureCorrector,
    optimizer,
    disc,
    disc_opt,
    epoch: int,
    best_lpips: float,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "best_lpips": best_lpips,
        "corrector_config": corrector.get_config_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in corrector.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "disc_state_dict": {k: v.detach().cpu() for k, v in disc.state_dict().items()} if disc is not None else None,
        "disc_optimizer_state_dict": disc_opt.state_dict() if disc_opt is not None else None,
    }
    torch.save(payload, str(path))
    print(f"Saved feature corrector checkpoint -> {path}", flush=True)


def _predict_x0(pred_type: str, raw_pred: torch.Tensor, z_t: torch.Tensor, sqrt_ab: torch.Tensor, sqrt_om: torch.Tensor) -> torch.Tensor:
    if pred_type == "v_prediction":
        return sqrt_ab * z_t.float() - sqrt_om * raw_pred.float()
    if pred_type == "sample":
        return raw_pred.float()
    return (z_t.float() - sqrt_om * raw_pred.float()) / sqrt_ab


def _lowpass_charbonnier(pred_01: torch.Tensor, target_01: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    p = F.avg_pool2d(pred_01.float(), kernel_size=2, stride=2)
    t = F.avg_pool2d(target_01.float(), kernel_size=2, stride=2)
    return torch.sqrt((p - t) ** 2 + eps * eps).mean()


def _to_u8(t_chw: torch.Tensor) -> np.ndarray:
    return np.clip(np.round(t_chw.detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)


def _save_preview_strip(
    deg_01: torch.Tensor,
    rest_01: torch.Tensor,
    corr_01: torch.Tensor,
    clean_01: torch.Tensor,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = min(4, deg_01.shape[0])
    rows = [
        np.concatenate([_to_u8(deg_01[i]), _to_u8(rest_01[i]), _to_u8(corr_01[i]), _to_u8(clean_01[i])], axis=1)
        for i in range(n)
    ]
    grid = np.concatenate(rows, axis=0)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"Saved preview strip (deg | restorer | +corrector | clean) -> {out_path}", flush=True)


def train_corrector(args) -> None:
    is_ddp = "LOCAL_RANK" in os.environ and "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = rank == 0

    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))

    try:
        cfg = DebugConfig() if args.debug else Config()
        cfg.GRADIENT_CHECKPOINTING = False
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

        set_seed(cfg.SEED + rank * 1009)
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        use_amp = (device.type == "cuda") and bool(cfg.USE_AMP)
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        ckpt_state = None
        if args.model and os.path.isfile(args.model):
            try:
                ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
            except TypeError:
                ckpt = torch.load(args.model, map_location="cpu")
            if isinstance(ckpt.get("model_config"), dict):
                for k, v in ckpt["model_config"].items():
                    setattr(cfg, k, v)
                cfg.NUM_ACTIONS = len(cfg.DEGRADATION_TYPES)
            ckpt_state = ckpt.get("trainable_state_dict") or ckpt.get("model_state_dict")
            if is_main:
                print(f"[FeatureCorrector] Loaded Stage-1 restorer from {args.model} (epoch={ckpt.get('epoch')})", flush=True)

        train_ds = create_controllable_dataset(cfg, is_train=True, align_only=True, verbose=is_main)
        per_gpu_bs = max(1, int(args.batch_size) // world_size)
        nw = 0 if args.debug else min(4, int(args.num_workers))
        sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if is_ddp else None
        train_loader = DataLoader(
            train_ds,
            batch_size=per_gpu_bs,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=nw,
            pin_memory=(device.type == "cuda"),
            drop_last=len(train_ds) >= per_gpu_bs * world_size,
            worker_init_fn=dataloader_worker_init_fn if nw > 0 else None,
            persistent_workers=(nw > 0),
        )

        # Load frozen backbones sequentially on rank 0 first to avoid parallel HF download contention
        if is_ddp:
            if is_main:
                restorer = ControllableRestorer(cfg).to(device)
            dist.barrier()
            if not is_main:
                restorer = ControllableRestorer(cfg).to(device)
            dist.barrier()
        else:
            restorer = ControllableRestorer(cfg).to(device)

        if ckpt_state is not None:
            restorer.load_trainable_state_dict(ckpt_state)
        for p in restorer.parameters():
            p.requires_grad = False
        if use_amp:
            cast_frozen_base_to_fp16(restorer, force_unet_fp16=True)
        restorer.eval()

        target_indices = [int(i.strip()) for i in str(args.target_up_blocks).split(",") if i.strip()]
        in_ch = int(getattr(restorer.unet.config, "in_channels", 4))
        layer_channels = probe_unet_up_channels(
            restorer.unet,
            target_indices=target_indices,
            in_channels=in_ch,
            cross_attn_dim=restorer.cross_attn_dim,
            prompt_seq_len=restorer.prompt_seq_len,
        )
        if not layer_channels:
            raise RuntimeError(f"Could not probe target up_blocks {target_indices} on UNet.")

        raw_corrector = UNetFeatureCorrector(layer_channels=layer_channels, hidden_dim=int(args.hidden_dim)).to(device)

        # Lightweight LPIPS only (no unused VGG19!)
        lpips_net = None
        if not args.mock:
            try:
                import lpips

                if is_ddp:
                    if is_main:
                        lpips_net = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device).eval()
                    dist.barrier()
                    if not is_main:
                        lpips_net = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device).eval()
                    dist.barrier()
                else:
                    lpips_net = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device).eval()
                for p in lpips_net.parameters():
                    p.requires_grad = False
            except Exception as exc:
                if is_main:
                    print(f"[Note] LPIPS unavailable ({exc}); using low-pass + feature loss only.", flush=True)

        use_gan = float(args.gan_weight) > 0.0
        raw_disc = UNetPixelDiscriminatorSN(num_feat=int(getattr(cfg, "DISC_NUM_FEAT", 64))).to(device) if use_gan else None
        disc_opt = (
            optim.AdamW(raw_disc.parameters(), lr=float(args.disc_lr), betas=(0.9, 0.99), weight_decay=0.0)
            if raw_disc is not None
            else None
        )

        optimizer = optim.AdamW(raw_corrector.parameters(), lr=float(args.lr), weight_decay=1e-4)
        start_epoch = 1
        best_lpips = float("inf")
        global_opt_steps = 0

        if args.resume and os.path.exists(args.resume):
            ck = torch.load(args.resume, map_location=device, weights_only=False)
            raw_corrector.load_state_dict(ck["state_dict"], strict=True)
            if ck.get("optimizer_state_dict"):
                optimizer.load_state_dict(ck["optimizer_state_dict"])
            if raw_disc is not None and ck.get("disc_state_dict"):
                raw_disc.load_state_dict(ck["disc_state_dict"])
            if disc_opt is not None and ck.get("disc_optimizer_state_dict"):
                disc_opt.load_state_dict(ck["disc_optimizer_state_dict"])
                global_opt_steps = int(args.gan_warmup) + 50
            start_epoch = int(ck.get("epoch", 0)) + 1
            best_lpips = float(ck.get("best_lpips", float("inf")))
            if is_main:
                print(f"Resumed feature corrector from {args.resume} (epoch {start_epoch - 1})", flush=True)

        if is_ddp:
            corrector = torch.nn.parallel.DistributedDataParallel(
                raw_corrector, device_ids=[local_rank], output_device=local_rank
            )
            disc = (
                torch.nn.parallel.DistributedDataParallel(
                    raw_disc, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False
                )
                if raw_disc is not None
                else None
            )
        else:
            corrector = raw_corrector
            disc = raw_disc

        total_epochs = start_epoch + int(args.epochs) - 1 if args.resume else int(args.epochs)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_epochs - start_epoch + 1), eta_min=float(args.lr) * 0.1
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

        n_params = sum(p.numel() for p in raw_corrector.parameters() if p.requires_grad)
        grad_accum = max(1, int(args.grad_accum))
        if is_main:
            print(
                f"[FeatureCorrector] Target blocks: {layer_channels} | Trainable params: {n_params:,} | "
                f"GPUs: {world_size} (bs/gpu={per_gpu_bs}, accum={grad_accum}, eff_bs={per_gpu_bs * world_size * grad_accum}) | "
                f"Epochs: {start_epoch}..{total_epochs} | Opt steps/ep: {args.steps_per_epoch} | "
                f"GAN w={args.gan_weight} (warmup={args.gan_warmup})",
                flush=True,
            )

        abar_table = restorer.alphas_cumprod.to(device)
        num_sched = int(abar_table.numel())
        pred_type = getattr(restorer, "prediction_type", "epsilon")
        unet_dtype = infer_module_dtype(restorer.unet, fallback=torch.float32)
        pos_emb_1 = restorer.pos_prompt_embeds.to(device=device, dtype=unet_dtype)
        target_up_idxs = raw_corrector.target_up_indices()
        t_choices = [max(1, min(num_sched - 1, int(t.strip()))) for t in str(args.timesteps).split(",") if t.strip()]

        signed_types = getattr(cfg, "SIGNED_ACTION_TYPES", ["exposure", "warmth"])
        all_vec = parse_action_spec("all", cfg.DEGRADATION_TYPES, signed_types=signed_types)
        all_act_1 = torch.from_numpy(all_vec).unsqueeze(0).to(device=device, dtype=torch.float32)

        ckpt_dir = Path(args.checkpoint_dir)
        preview_dir = Path(args.preview_dir)

        for epoch in range(start_epoch, total_epochs + 1):
            if sampler is not None:
                sampler.set_epoch(epoch)
            corrector.train()
            running = {"feat": 0.0, "lp": 0.0, "lpips": 0.0, "g_gan": 0.0, "d_loss": 0.0, "total": 0.0}
            opt_steps_done = 0
            t_ep = time.perf_counter()

            loader_iter = iter(train_loader)
            max_opt_steps = int(args.steps_per_epoch) if int(args.steps_per_epoch) > 0 else max(1, len(train_loader) // grad_accum)
            last_preview = None

            for opt_step in range(1, max_opt_steps + 1):
                optimizer.zero_grad(set_to_none=True)
                if disc_opt is not None:
                    disc_opt.zero_grad(set_to_none=True)

                eff_gan_w = 0.0
                if use_gan and global_opt_steps >= int(args.gan_warmup):
                    eff_gan_w = float(args.gan_weight) * min(1.0, float(global_opt_steps - int(args.gan_warmup) + 1) / 100.0)

                step_preds_det = []
                step_cleans = []

                for micro_i in range(grad_accum):
                    is_sync = micro_i == (grad_accum - 1)
                    try:
                        batch = next(loader_iter)
                    except StopIteration:
                        loader_iter = iter(train_loader)
                        batch = next(loader_iter)

                    clean = batch["clean"].to(device, non_blocking=True)
                    deg = batch["source"].to(device, non_blocking=True)
                    bsz = clean.shape[0]
                    pos_emb = pos_emb_1.expand(bsz, -1, -1)

                    use_rest = (ckpt_state is not None) and (random.random() < float(args.restorer_prob))
                    with torch.no_grad():
                        if use_rest:
                            with torch.amp.autocast("cuda", enabled=use_amp):
                                rest = restorer.sample(
                                    src_01=deg,
                                    action_input=all_act_1.expand(bsz, -1),
                                    steps=1,
                                    fidelity_scale=1.0,
                                    detail_scale=float(args.detail_scale),
                                ).float()
                        else:
                            rest = deg

                        with generator_lora_context(
                            lambda_pix=0.0, lambda_sem=0.0, device=device, spatial_action_map=None
                        ), _spatial_action_context(None, device=device), torch.amp.autocast(
                            "cuda", enabled=use_amp
                        ):
                            z_clean = restorer.skip_vae.encode_target_latents(clean).float()
                            z_rest = restorer.skip_vae.encode_target_latents(rest).float()

                            t_val = t_choices[random.randrange(len(t_choices))]
                            t_idx = torch.full((bsz,), t_val, device=device, dtype=torch.long)
                            abar = abar_table.index_select(0, t_idx).view(-1, 1, 1, 1).float()
                            sqrt_ab = torch.sqrt(abar.clamp(min=1e-6))
                            sqrt_om = torch.sqrt((1.0 - abar).clamp(min=0.0))

                            eps = torch.randn_like(z_clean)
                            z_t_clean = sqrt_ab * z_clean + sqrt_om * eps
                            z_t_rest = sqrt_ab * z_rest + sqrt_om * eps

                            # Pass 1: Capture clean target features on `up_1`, `up_2`
                            h_clean: Dict[str, torch.Tensor] = {}
                            c_handles = []
                            for uidx in target_up_idxs:
                                k = f"up_{uidx}"

                                def _mk_cap(store, key):
                                    def _hk(_m, _i, out):
                                        t_o = out[0] if isinstance(out, (tuple, list)) else out
                                        if isinstance(t_o, torch.Tensor):
                                            store[key] = t_o.detach()
                                    return _hk

                                c_handles.append(restorer.unet.up_blocks[uidx].register_forward_hook(_mk_cap(h_clean, k)))
                            try:
                                _ = restorer.unet(z_t_clean.to(unet_dtype), t_idx, encoder_hidden_states=pos_emb)
                            finally:
                                for hc in c_handles:
                                    hc.remove()

                    # Pass 2: Single corrected UNet pass (eliminates redundant un-corrected ref pass!)
                    h_corr: Dict[str, torch.Tensor] = {}
                    inj_handles = []
                    sync_ctx = corrector.no_sync() if (is_ddp and not is_sync) else nullcontext()
                    with sync_ctx:
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            for uidx in target_up_idxs:
                                k = f"up_{uidx}"

                                def _mk_inj(key):
                                    def _hk(_m, _i, out):
                                        if isinstance(out, torch.Tensor):
                                            corr_t = raw_corrector.forward_layer(key, out, out.detach(), t_idx, strength=1.0)
                                            h_corr[key] = corr_t
                                            return corr_t
                                        return out
                                    return _hk

                                inj_handles.append(restorer.unet.up_blocks[uidx].register_forward_hook(_mk_inj(k)))

                            try:
                                with generator_lora_context(
                                    lambda_pix=0.0, lambda_sem=0.0, device=device, spatial_action_map=None
                                ), _spatial_action_context(None, device=device):
                                    raw_pred = restorer.unet(
                                        z_t_rest.to(unet_dtype), t_idx, encoder_hidden_states=pos_emb
                                    ).sample.float()
                                    hat_z_0 = _predict_x0(pred_type, raw_pred, z_t_rest, sqrt_ab, sqrt_om)
                                    pred_01 = restorer.skip_vae.decode_latents(hat_z_0)
                            finally:
                                for hi in inj_handles:
                                    hi.remove()

                            # 1. Direct internal feature alignment on `up_1` & `up_2`
                            loss_feat = pred_01.new_zeros(())
                            for k in h_corr:
                                if k in h_clean:
                                    loss_feat = loss_feat + F.l1_loss(h_corr[k].float(), h_clean[k].float())
                            if h_corr:
                                loss_feat = loss_feat / float(len(h_corr))

                            # 2. Low-pass RGB anchor
                            loss_lp = _lowpass_charbonnier(pred_01, clean)

                            # 3. Real VGG-LPIPS perceptual sharpness
                            if lpips_net is not None:
                                with torch.amp.autocast(device_type=device.type, enabled=False):
                                    loss_lpips = lpips_net(
                                        pred_01.float() * 2.0 - 1.0, clean.detach().float() * 2.0 - 1.0
                                    ).mean()
                            else:
                                loss_lpips = pred_01.new_zeros(())

                            # 4. Full-res Pixel Discriminator GAN loss
                            loss_g_gan = pred_01.new_zeros(())
                            if raw_disc is not None and eff_gan_w > 0.0:
                                for dp in raw_disc.parameters():
                                    dp.requires_grad = False
                                loss_g_gan = raw_disc.compute_g_loss(pred_01)

                            total = (
                                float(args.feat_weight) * loss_feat
                                + float(args.lp_weight) * loss_lp
                                + float(args.lpips_weight) * loss_lpips
                                + eff_gan_w * loss_g_gan
                            )

                        scaled = total / float(grad_accum)
                        if scaler is not None and use_amp:
                            scaler.scale(scaled).backward()
                        else:
                            scaled.backward()

                    step_preds_det.append(pred_01.detach())
                    step_cleans.append(clean.detach())
                    running["feat"] += float(loss_feat.detach().item()) / float(grad_accum)
                    running["lp"] += float(loss_lp.detach().item()) / float(grad_accum)
                    running["lpips"] += float(loss_lpips.detach().item()) / float(grad_accum)
                    running["g_gan"] += float(loss_g_gan.detach().item()) / float(grad_accum)
                    running["total"] += float(total.detach().item()) / float(grad_accum)

                    if is_main and opt_step == max_opt_steps and is_sync:
                        last_preview = (deg.detach(), rest.detach(), pred_01.detach(), clean.detach())

                # Manual DDP all-reduce on raw_corrector grads (since forward_layer was called via hook)
                if is_ddp:
                    for p in raw_corrector.parameters():
                        if p.grad is not None:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

                if scaler is not None and use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(raw_corrector.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(raw_corrector.parameters(), 1.0)
                    optimizer.step()

                # Discriminator step (1:1 with G)
                if raw_disc is not None and disc is not None and disc_opt is not None:
                    for dp in raw_disc.parameters():
                        dp.requires_grad = True
                    disc.train()
                    d_loss_val = 0.0
                    for mi, (p_det, c_gt) in enumerate(zip(step_preds_det, step_cleans)):
                        d_ctx = disc.no_sync() if (is_ddp and mi < len(step_preds_det) - 1) else nullcontext()
                        with d_ctx:
                            with torch.amp.autocast("cuda", enabled=use_amp):
                                loss_d, _, _ = UNetPixelDiscriminatorSN.compute_d_loss_with_module(disc, c_gt, p_det)
                            (loss_d / float(grad_accum)).backward()
                        d_loss_val += float(loss_d.detach().item()) / float(grad_accum)
                    torch.nn.utils.clip_grad_norm_(raw_disc.parameters(), 1.0)
                    disc_opt.step()
                    running["d_loss"] += d_loss_val

                global_opt_steps += 1
                opt_steps_done += 1

                if is_main and (opt_step == 1 or opt_step % int(args.log_interval) == 0 or opt_step == max_opt_steps):
                    dt = time.perf_counter() - t_ep
                    print(
                        f"[Epoch {epoch:02d}/{total_epochs:02d}] {opt_step:04d}/{max_opt_steps:04d} | "
                        f"tot={running['total'] / opt_steps_done:.4f} feat={running['feat'] / opt_steps_done:.4f} "
                        f"lp={running['lp'] / opt_steps_done:.4f} lpips={running['lpips'] / opt_steps_done:.4f} "
                        f"g_gan={running['g_gan'] / opt_steps_done:.3f} d={running['d_loss'] / opt_steps_done:.3f} | "
                        f"lr={optimizer.param_groups[0]['lr']:.2e} | {dt / opt_steps_done:.2f}s/step",
                        flush=True,
                    )

            scheduler.step()
            if is_main:
                ep_lpips = running["lpips"] / max(1, opt_steps_done)
                if last_preview is not None:
                    _save_preview_strip(*last_preview, preview_dir / f"epoch_{epoch:02d}_preview.png")

                _save_corrector(
                    raw_corrector, optimizer, raw_disc, disc_opt, epoch, best_lpips, ckpt_dir / "feature_corrector_latest.pt"
                )
                if ep_lpips < best_lpips:
                    best_lpips = ep_lpips
                    _save_corrector(
                        raw_corrector, optimizer, raw_disc, disc_opt, epoch, best_lpips, ckpt_dir / "feature_corrector_best.pt"
                    )
            if is_ddp:
                dist.barrier()
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Train Targeted up_1+up_2 In-Space SD-Turbo Feature Corrector")
    parser.add_argument("--model", type=str, default=None, help="Path to Stage-1 model_best.pt (recommended)")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--train-root", type=str, default=None)
    parser.add_argument("--val-root", type=str, default=None)
    parser.add_argument("--paired-motion-root", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints/feature_corrector")
    parser.add_argument("--preview-dir", type=str, default="./outputs/feature_corrector_previews")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--target-up-blocks", type=str, default="1,2", help="Comma-separated UNet up_block indices")
    parser.add_argument("--timesteps", type=str, default="499,749", help="Native SD-Turbo timesteps to train on")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--steps-per-epoch", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=4, help="Global micro-batch size across all GPUs")
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=320)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--disc-lr", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--restorer-prob", type=float, default=0.70)
    parser.add_argument("--detail-scale", type=float, default=0.50)
    parser.add_argument("--feat-weight", type=float, default=0.50)
    parser.add_argument("--lp-weight", type=float, default=0.25)
    parser.add_argument("--lpips-weight", type=float, default=1.0)
    parser.add_argument("--gan-weight", type=float, default=0.20)
    parser.add_argument("--gan-warmup", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--no-ddp", action="store_true", help="Disable automatic multi-GPU DDP launch")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    in_ddp_worker = "LOCAL_RANK" in os.environ and "RANK" in os.environ
    if not in_ddp_worker and not args.no_ddp and torch.cuda.is_available():
        n_gpus = _detect_visible_gpu_count()
        if n_gpus > 1:
            _launch_ddp(n_gpus)
            return

    train_corrector(args)


if __name__ == "__main__":
    main()
