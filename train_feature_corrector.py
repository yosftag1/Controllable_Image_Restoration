"""Fast Multi-GPU (DDP) Trainer for Targeted In-Space SD-Turbo Feature Corrector (`up_1` + `up_2`).

Trains only `UNetFeatureCorrector` (~2.8M params) while keeping SD-Turbo UNet, VAE,
and your Stage-1 ControllableRestorer completely frozen in FP16.
Automatically launches 2-GPU DDP on Kaggle 2x T4 (pass `--no-ddp` to force 1 GPU).

Key design (verified against `probe_unet_space.py`):
  - Grounded timesteps `t in {199, 299, 399}` (abar = 0.76, 0.59, 0.43) so SD-Turbo
    adds crisp micro-texture without hallucinating unrelated objects.
  - Conditions `up_1` & `up_2` directly on un-noised `z_rest` (zero extra UNet pass).
  - Focuses training on detail-starved tasks (`super_resolution`, `deblur_motion`, `deartifact`).
  - Sharpness-first loss: Real VGG-LPIPS (1.0) + low-pass RGB anchor (0.35) +
    full-res Pixel GAN (0.20 after 200-step warmup) + light cosine feature regularizer (0.05).
  - Logs `lpips` side-by-side against `rest_lpips` (Stage-1 baseline) on every log line.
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
from train import _detect_visible_gpu_count, resolve_amp_dtype, set_seed
from utils.semantic_mask import parse_action_spec
from utils.xla_utils import (
    amp_autocast,
    amp_autocast_disabled,
    get_xla_device,
    has_torch_xla,
    init_xla_cache,
    is_tpu_available,
    move_state_to_cpu,
    wrap_xla_loader,
    xla_broadcast_master_param,
    xla_launch,
    xla_ordinal,
    xla_reduce_gradients,
    xla_rendezvous,
    xla_sync,
    xla_world_size,
)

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


def _launch_tpu_corrector() -> None:
    env = os.environ.copy()
    env["AGY_TPU_CHILD"] = "1"
    env.setdefault("PJRT_DEVICE", "TPU")
    env.setdefault("XLA_PERSISTENT_CACHE_PATH", "/tmp/xla_cache")
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TOKENIZERS_PARALLELISM"] = "false"
    cmd = [sys.executable, os.path.abspath(__file__), *sys.argv[1:]]
    print("✓ Launching PyTorch/XLA (PJRT) multi-chip TPU feature corrector training...", flush=True)
    proc = subprocess.Popen(cmd, env=env)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"TPU feature corrector training exited with code {rc}")


def _tpu_corrector_entry(index: int, args) -> None:
    del index
    init_xla_cache(os.environ.get("XLA_PERSISTENT_CACHE_PATH", "/tmp/xla_cache"))
    train_corrector(args, is_tpu_worker=True)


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
        "optimizer_state_dict": move_state_to_cpu(optimizer.state_dict()) if optimizer is not None else None,
        "disc_state_dict": {k: v.detach().cpu() for k, v in disc.state_dict().items()} if disc is not None else None,
        "disc_optimizer_state_dict": move_state_to_cpu(disc_opt.state_dict()) if disc_opt is not None else None,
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


@torch.no_grad()
def _render_and_save_preview(
    deg_01: torch.Tensor,
    clean_01: torch.Tensor,
    restorer: ControllableRestorer,
    corrector: UNetFeatureCorrector,
    all_act_1: torch.Tensor,
    abar_table: torch.Tensor,
    pos_emb_1: torch.Tensor,
    pred_type: str,
    unet_dtype: torch.dtype,
    use_amp: bool,
    has_stage1_ckpt: bool,
    detail_scale: float,
    preview_t: int,
    out_path: Path,
) -> None:
    """Render clean apple-to-apples strip: degraded | Stage-1 restorer | +corrector (@t=preview_t) | clean."""
    device = deg_01.device
    bsz = deg_01.shape[0]
    corrector.eval()

    amp_dtype = torch.bfloat16 if device.type == "xla" else torch.float16
    if has_stage1_ckpt:
        with amp_autocast(device, enabled=use_amp, dtype=amp_dtype):
            rest_01 = restorer.sample(
                src_01=deg_01,
                action_input=all_act_1.expand(bsz, -1),
                steps=1,
                fidelity_scale=1.0,
                detail_scale=float(detail_scale),
            ).float()
    else:
        rest_01 = deg_01

    num_sched = int(abar_table.numel())
    t_val = max(1, min(num_sched - 1, int(preview_t)))
    t_idx = torch.full((bsz,), t_val, device=device, dtype=torch.long)
    abar = abar_table.index_select(0, t_idx).view(-1, 1, 1, 1).float()
    sqrt_ab = torch.sqrt(abar.clamp(min=1e-6))
    sqrt_om = torch.sqrt((1.0 - abar).clamp(min=0.0))
    pos_emb = pos_emb_1.expand(bsz, -1, -1)

    with generator_lora_context(
        lambda_pix=0.0, lambda_sem=0.0, device=device, spatial_action_map=None
    ), _spatial_action_context(None, device=device), amp_autocast(device, enabled=use_amp, dtype=amp_dtype):
        z_rest = restorer.skip_vae.encode_target_latents(rest_01).float()
        gen = torch.Generator(device="cpu").manual_seed(42)
        eps = torch.randn(z_rest.shape, generator=gen, dtype=torch.float32).to(device)
        z_t_rest = sqrt_ab * z_rest + sqrt_om * eps

        inj_handles = []
        for uidx in corrector.target_up_indices():
            k = f"up_{uidx}"

            def _mk(key):
                def _hk(_m, _i, out):
                    if isinstance(out, torch.Tensor):
                        return corrector.forward_layer(key, out, z_rest, t_idx, strength=1.0)
                    return out
                return _hk

            inj_handles.append(restorer.unet.up_blocks[uidx].register_forward_hook(_mk(k)))
        try:
            raw_pred = restorer.unet(z_t_rest.to(unet_dtype), t_idx, encoder_hidden_states=pos_emb).sample.float()
            hat_z_0 = _predict_x0(pred_type, raw_pred, z_t_rest, sqrt_ab, sqrt_om)
            corr_01 = restorer.skip_vae.decode_latents(hat_z_0)
        finally:
            for h in inj_handles:
                h.remove()
    if device.type == "xla":
        xla_sync()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = min(4, bsz)
    rows = [
        np.concatenate([_to_u8(deg_01[i]), _to_u8(rest_01[i]), _to_u8(corr_01[i]), _to_u8(clean_01[i])], axis=1)
        for i in range(n)
    ]
    grid = np.concatenate(rows, axis=0)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"Saved preview strip @ t={t_val} (deg | restorer | +corrector | clean) -> {out_path}", flush=True)
    corrector.train()


def train_corrector(args, is_tpu_worker: bool = False) -> None:
    is_tpu = bool(is_tpu_worker or getattr(args, "tpu", False))
    is_ddp = (not is_tpu) and ("LOCAL_RANK" in os.environ and "RANK" in os.environ)
    if is_tpu:
        device = get_xla_device()
        rank = xla_ordinal()
        local_rank = rank
        world_size = xla_world_size()
        is_main = rank == 0
        os.environ["RANK"] = str(rank)
        if not is_main:
            os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    else:
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        is_main = rank == 0
        if is_ddp:
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    try:
        cfg = DebugConfig() if args.debug else Config()
        cfg.GRADIENT_CHECKPOINTING = False
        if is_tpu:
            cfg.DEVICE = "xla"
            cfg.AMP_DTYPE = "bf16"
            cfg.MULTI_ASPECT_PROB = 0.0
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
        use_amp = (device.type in ("cuda", "xla")) and bool(cfg.USE_AMP)
        amp_dtype = resolve_amp_dtype(cfg, device)
        use_grad_scaler = use_amp and (device.type == "cuda") and (amp_dtype == torch.float16)
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = False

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
        # Focus training heavily on detail-starved tasks (SR 42%, Motion Deblur 40%, Deartifact 10%)
        train_ds.set_detail_stage_focus(True)
        if is_main:
            print("[FeatureCorrector] Enabled detail_stage_focus=True (SR 42% / Motion 40% / Deartifact 10%).", flush=True)

        per_gpu_bs = max(1, int(args.batch_size) // world_size)
        nw = 0 if args.debug else min(4, int(args.num_workers))
        sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if (is_ddp or (is_tpu and world_size > 1)) else None
        train_loader = DataLoader(
            train_ds,
            batch_size=per_gpu_bs,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=nw,
            pin_memory=(device.type == "cuda"),
            drop_last=(is_tpu or len(train_ds) >= per_gpu_bs * world_size),
            worker_init_fn=dataloader_worker_init_fn if nw > 0 else None,
            persistent_workers=(nw > 0),
        )

        if is_tpu:
            if is_main:
                restorer = ControllableRestorer(cfg).to(device)
            xla_rendezvous("tpu_fc_restorer")
            if not is_main:
                restorer = ControllableRestorer(cfg).to(device)
            xla_rendezvous("tpu_fc_restorer_ready")
        elif is_ddp:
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
            restorer.optimize_for_cuda(cfg)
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

        raw_corrector = UNetFeatureCorrector(
            layer_channels=layer_channels,
            ref_channels=in_ch,
            hidden_dim=int(args.hidden_dim),
        ).to(device)

        lpips_net = None
        if not args.mock:
            try:
                import lpips

                if is_tpu:
                    if is_main:
                        lpips_net = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device).eval()
                    xla_rendezvous("tpu_fc_lpips")
                    if not is_main:
                        lpips_net = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device).eval()
                    xla_rendezvous("tpu_fc_lpips_ready")
                elif is_ddp:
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
            ck = torch.load(args.resume, map_location="cpu" if is_tpu else device, weights_only=False)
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

        if is_tpu:
            xla_broadcast_master_param(raw_corrector)
            if raw_disc is not None:
                xla_broadcast_master_param(raw_disc)
            xla_sync()

        if is_ddp and raw_disc is not None:
            disc = torch.nn.parallel.DistributedDataParallel(
                raw_disc, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False
            )
        else:
            disc = raw_disc

        total_epochs = start_epoch + int(args.epochs) - 1 if args.resume else int(args.epochs)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_epochs - start_epoch + 1), eta_min=float(args.lr) * 0.1
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler) if device.type == "cuda" else None

        n_params = sum(p.numel() for p in raw_corrector.parameters() if p.requires_grad)
        grad_accum = max(1, int(args.grad_accum))
        abar_table = restorer.alphas_cumprod.to(device)
        num_sched = int(abar_table.numel())
        pred_type = getattr(restorer, "prediction_type", "epsilon")
        unet_dtype = infer_module_dtype(restorer.unet, fallback=torch.float32)
        pos_emb_1 = restorer.pos_prompt_embeds.to(device=device, dtype=unet_dtype)
        target_up_idxs = raw_corrector.target_up_indices()
        t_choices = [max(1, min(num_sched - 1, int(t.strip()))) for t in str(args.timesteps).split(",") if t.strip()]

        if is_main:
            print(
                f"[FeatureCorrector] Target blocks: {layer_channels} (z_ref={in_ch}ch) | Trainable params: {n_params:,} | "
                f"Timesteps: {t_choices} | GPUs: {world_size} (bs/gpu={per_gpu_bs}, accum={grad_accum}, "
                f"eff_bs={per_gpu_bs * world_size * grad_accum}) | Epochs: {start_epoch}..{total_epochs} | "
                f"Weights: lpips={args.lpips_weight}, lp={args.lp_weight}, feat_cos={args.feat_weight}, "
                f"gan={args.gan_weight} (warmup={args.gan_warmup})",
                flush=True,
            )

        signed_types = getattr(cfg, "SIGNED_ACTION_TYPES", ["exposure", "warmth"])
        all_vec = parse_action_spec("all", cfg.DEGRADATION_TYPES, signed_types=signed_types)
        all_act_1 = torch.from_numpy(all_vec).unsqueeze(0).to(device=device, dtype=torch.float32)

        ckpt_dir = Path(args.checkpoint_dir)
        preview_dir = Path(args.preview_dir)

        for epoch in range(start_epoch, total_epochs + 1):
            if sampler is not None:
                sampler.set_epoch(epoch)
            raw_corrector.train()
            running = {"feat": 0.0, "lp": 0.0, "lpips": 0.0, "rest_lpips": 0.0, "g_gan": 0.0, "d_loss": 0.0, "total": 0.0}
            opt_steps_done = 0
            t_ep = time.perf_counter()

            active_loader = wrap_xla_loader(train_loader, device) if is_tpu else train_loader
            loader_iter = iter(active_loader)
            max_opt_steps = int(args.steps_per_epoch) if int(args.steps_per_epoch) > 0 else max(1, len(train_loader) // grad_accum)
            preview_pair = None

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
                    try:
                        batch = next(loader_iter)
                    except StopIteration:
                        loader_iter = iter(active_loader)
                        batch = next(loader_iter)

                    clean = batch["clean"] if is_tpu else batch["clean"].to(device, non_blocking=True)
                    deg = batch["source"] if is_tpu else batch["source"].to(device, non_blocking=True)
                    bsz = clean.shape[0]
                    pos_emb = pos_emb_1.expand(bsz, -1, -1)

                    if is_main and preview_pair is None:
                        preview_pair = (deg.detach().clone(), clean.detach().clone())

                    use_rest = (ckpt_state is not None) and (random.random() < float(args.restorer_prob))
                    with torch.no_grad():
                        if use_rest:
                            with amp_autocast(device, enabled=use_amp, dtype=amp_dtype):
                                rest = restorer.sample(
                                    src_01=deg,
                                    action_input=all_act_1.expand(bsz, -1),
                                    steps=1,
                                    fidelity_scale=1.0,
                                    detail_scale=float(args.detail_scale),
                                ).float()
                        else:
                            rest = deg

                        # Stage-1 baseline LPIPS on the exact same batch for immediate sanity tracking
                        if lpips_net is not None:
                            rest_lpips_t = lpips_net(rest.float() * 2.0 - 1.0, clean.float() * 2.0 - 1.0).mean().detach()
                            rest_lpips_val = rest_lpips_t if is_tpu else float(rest_lpips_t.item())
                        else:
                            rest_lpips_val = 0.0

                        with generator_lora_context(
                            lambda_pix=0.0, lambda_sem=0.0, device=device, spatial_action_map=None
                        ), _spatial_action_context(None, device=device), amp_autocast(
                            device, enabled=use_amp, dtype=amp_dtype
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

                            # Pass 1: Capture clean target features on `up_1`, `up_2` (only if feat_weight > 0)
                            h_clean: Dict[str, torch.Tensor] = {}
                            if float(args.feat_weight) > 0.0:
                                c_handles = []
                                for uidx in target_up_idxs:
                                    k = f"up_{uidx}"

                                    def _mk_cap(store, key):
                                        def _hk(_m, _i, out):
                                            t_o = out[0] if isinstance(out, (tuple, list)) else out
                                            if isinstance(t_o, torch.Tensor):
                                                store[key] = t_o.detach()
                                        return _hk

                                    c_handles.append(
                                        restorer.unet.up_blocks[uidx].register_forward_hook(_mk_cap(h_clean, k))
                                    )
                                try:
                                    _ = restorer.unet(z_t_clean.to(unet_dtype), t_idx, encoder_hidden_states=pos_emb)
                                finally:
                                    for hc in c_handles:
                                        hc.remove()

                    # Pass 2: Corrected UNet pass conditioned on un-noised `z_rest`
                    h_corr: Dict[str, torch.Tensor] = {}
                    inj_handles = []
                    with amp_autocast(device, enabled=use_amp, dtype=amp_dtype):
                        for uidx in target_up_idxs:
                            k = f"up_{uidx}"

                            def _mk_inj(key):
                                def _hk(_m, _i, out):
                                    if isinstance(out, torch.Tensor):
                                        corr_t = raw_corrector.forward_layer(key, out, z_rest, t_idx, strength=1.0)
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

                        # 1. Light bounded cosine feature regularizer on `up_1` & `up_2` (never drowns out pixels!)
                        loss_feat = pred_01.new_zeros(())
                        if float(args.feat_weight) > 0.0 and h_corr:
                            n_f = 0
                            for k in h_corr:
                                if k in h_clean:
                                    cos_m = F.cosine_similarity(h_corr[k].float(), h_clean[k].float(), dim=1).mean()
                                    loss_feat = loss_feat + (1.0 - cos_m)
                                    n_f += 1
                            if n_f > 0:
                                loss_feat = loss_feat / float(n_f)

                        # 2. Low-pass RGB anchor
                        loss_lp = _lowpass_charbonnier(pred_01, clean)

                        # 3. Real VGG-LPIPS perceptual sharpness
                        if lpips_net is not None:
                            with amp_autocast_disabled(device):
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

                        gan_w_mul = torch.tensor(eff_gan_w, device=device, dtype=torch.float32) if is_tpu else eff_gan_w
                        total = (
                            float(args.feat_weight) * loss_feat
                            + float(args.lp_weight) * loss_lp
                            + float(args.lpips_weight) * loss_lpips
                            + gan_w_mul * loss_g_gan
                        )

                    scaled = total / float(grad_accum)
                    if scaler is not None and use_grad_scaler:
                        scaler.scale(scaled).backward()
                    else:
                        scaled.backward()

                    step_preds_det.append(pred_01.detach())
                    step_cleans.append(clean.detach())
                    if is_tpu:
                        running["feat"] = running["feat"] + loss_feat.detach().float() / float(grad_accum)
                        running["lp"] = running["lp"] + loss_lp.detach().float() / float(grad_accum)
                        running["lpips"] = running["lpips"] + loss_lpips.detach().float() / float(grad_accum)
                        running["rest_lpips"] = running["rest_lpips"] + (rest_lpips_val / float(grad_accum))
                        running["g_gan"] = running["g_gan"] + loss_g_gan.detach().float() / float(grad_accum)
                        running["total"] = running["total"] + total.detach().float() / float(grad_accum)
                    else:
                        running["feat"] += float(loss_feat.detach().item()) / float(grad_accum)
                        running["lp"] += float(loss_lp.detach().item()) / float(grad_accum)
                        running["lpips"] += float(loss_lpips.detach().item()) / float(grad_accum)
                        running["rest_lpips"] += float(rest_lpips_val) / float(grad_accum)
                        running["g_gan"] += float(loss_g_gan.detach().item()) / float(grad_accum)
                        running["total"] += float(total.detach().item()) / float(grad_accum)

                # Sync gradients across DDP / TPU ranks
                if is_tpu:
                    xla_reduce_gradients(optimizer)
                elif is_ddp:
                    for p in raw_corrector.parameters():
                        if p.grad is not None:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

                if scaler is not None and use_grad_scaler:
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
                            with amp_autocast(device, enabled=use_amp, dtype=amp_dtype):
                                loss_d, _, _ = UNetPixelDiscriminatorSN.compute_d_loss_with_module(disc, c_gt, p_det)
                            (loss_d / float(grad_accum)).backward()
                        if is_tpu:
                            d_loss_val = d_loss_val + loss_d.detach().float() / float(grad_accum)
                        else:
                            d_loss_val += float(loss_d.detach().item()) / float(grad_accum)
                    if is_tpu:
                        xla_reduce_gradients(disc_opt)
                    torch.nn.utils.clip_grad_norm_(raw_disc.parameters(), 1.0)
                    disc_opt.step()
                    running["d_loss"] = running["d_loss"] + d_loss_val

                if is_tpu:
                    xla_sync()
                global_opt_steps += 1
                opt_steps_done += 1

                if is_main and (opt_step == 1 or opt_step % int(args.log_interval) == 0 or opt_step == max_opt_steps):
                    dt = time.perf_counter() - t_ep
                    _rv = lambda k: float(running[k].item()) if isinstance(running[k], torch.Tensor) else float(running[k])
                    print(
                        f"[Epoch {epoch:02d}/{total_epochs:02d}] {opt_step:04d}/{max_opt_steps:04d} | "
                        f"tot={_rv('total') / opt_steps_done:.4f} "
                        f"lpips={_rv('lpips') / opt_steps_done:.4f} (rest={_rv('rest_lpips') / opt_steps_done:.4f}) "
                        f"lp={_rv('lp') / opt_steps_done:.4f} fcos={_rv('feat') / opt_steps_done:.4f} "
                        f"g_gan={_rv('g_gan') / opt_steps_done:.3f} d={_rv('d_loss') / opt_steps_done:.3f} | "
                        f"lr={optimizer.param_groups[0]['lr']:.2e} | {dt / opt_steps_done:.2f}s/step",
                        flush=True,
                    )

            scheduler.step()
            if is_tpu:
                xla_sync()
                xla_rendezvous(f"fc_epoch_val_{epoch}")
            if is_main:
                ep_lpips_raw = running["lpips"]
                ep_lpips = (float(ep_lpips_raw.item()) if isinstance(ep_lpips_raw, torch.Tensor) else float(ep_lpips_raw)) / max(1, opt_steps_done)
                if preview_pair is not None:
                    mid_t = t_choices[len(t_choices) // 2]
                    _render_and_save_preview(
                        deg_01=preview_pair[0],
                        clean_01=preview_pair[1],
                        restorer=restorer,
                        corrector=raw_corrector,
                        all_act_1=all_act_1,
                        abar_table=abar_table,
                        pos_emb_1=pos_emb_1,
                        pred_type=pred_type,
                        unet_dtype=unet_dtype,
                        use_amp=use_amp,
                        has_stage1_ckpt=(ckpt_state is not None),
                        detail_scale=float(args.detail_scale),
                        preview_t=mid_t,
                        out_path=preview_dir / f"epoch_{epoch:02d}_preview.png",
                    )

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
            elif is_tpu:
                xla_rendezvous(f"fc_epoch_end_{epoch}")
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
    parser.add_argument("--timesteps", type=str, default="199,299,399", help="Grounded SD-Turbo timesteps to train on")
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
    parser.add_argument("--feat-weight", type=float, default=0.05)
    parser.add_argument("--lp-weight", type=float, default=0.35)
    parser.add_argument("--lpips-weight", type=float, default=1.0)
    parser.add_argument("--gan-weight", type=float, default=0.20)
    parser.add_argument("--gan-warmup", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--no-ddp", action="store_true", help="Disable automatic multi-GPU DDP launch")
    parser.add_argument("--tpu", action="store_true", help="Enable multi-chip PyTorch/XLA TPU training")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    use_tpu_mode = bool(args.tpu or (not torch.cuda.is_available() and is_tpu_available()))
    if use_tpu_mode:
        if not has_torch_xla():
            raise RuntimeError("--tpu requested but `torch_xla` is not installed.")
        if os.environ.get("AGY_TPU_CHILD") != "1":
            _launch_tpu_corrector()
            return
        xla_launch(_tpu_corrector_entry, args=(args,))
        return

    in_ddp_worker = "LOCAL_RANK" in os.environ and "RANK" in os.environ
    if not in_ddp_worker and not args.no_ddp and torch.cuda.is_available():
        n_gpus = _detect_visible_gpu_count()
        if n_gpus > 1:
            _launch_ddp(n_gpus)
            return

    train_corrector(args)


if __name__ == "__main__":
    main()
