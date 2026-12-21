"""Diagnostic Probe: Where Clean, Degraded, and Restored Images Sit Inside Frozen SD-Turbo.

Hooks VAE latents (`z`), UNet `down_blocks`, `mid_block` (`h-space`), and `up_blocks`
across native SD-Turbo timesteps (e.g. t = 249, 499, 749) using shared noise so
differences reflect pure signal/texture gaps rather than random noise variance.

Reports per-layer:
  - `cos_rc` / `cos_dc`: Cosine similarity of restored/degraded features vs clean
  - `rel_l2_rc`: Relative L2 distance ||h_rest - h_clean|| / ||h_clean||
  - `hf_ratio`: Spatial high-frequency energy ratio HF(h_rest) / HF(h_clean) (<1 = missing texture)
  - `std_ratio`: Spatial std ratio std(h_rest) / std(h_clean)
  - `dir_cons`: Cosine consistency of channel-mean shifts (h_clean - h_rest) across images
                (high = consistent global Asyrp direction; low = spatially local texture gap)
"""

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Dict, List

if "/kaggle/working/Controllable_Image_Restoration" not in sys.path:
    sys.path.insert(0, "/kaggle/working/Controllable_Image_Restoration")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import Config, DebugConfig
from data.selective_dataset import create_controllable_dataset
from models.controllable_restorer import ControllableRestorer, _spatial_action_context
from models.lora_layers import generator_lora_context, infer_module_dtype
from train import resolve_amp_dtype, set_seed
from utils.semantic_mask import parse_action_spec
from utils.xla_utils import amp_autocast, resolve_accelerator_device, xla_sync


def _hf_energy(feat: torch.Tensor) -> float:
    f = feat.float()
    if f.shape[-2] < 2 or f.shape[-1] < 2:
        return 0.0
    dy = (f[:, :, 1:, :] - f[:, :, :-1, :]).abs().mean()
    dx = (f[:, :, :, 1:] - f[:, :, :, :-1]).abs().mean()
    return float((dx + dy).item())


def _spatial_std(feat: torch.Tensor) -> float:
    f = feat.float()
    if f.shape[-2] * f.shape[-1] < 2:
        return 0.0
    return float(f.std(dim=(2, 3)).mean().item())


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten(1)
    bf = b.float().flatten(1)
    return float(F.cosine_similarity(af, bf, dim=1).mean().item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten(1)
    bf = b.float().flatten(1)
    num = (af - bf).norm(dim=1)
    den = bf.norm(dim=1).clamp(min=1e-6)
    return float((num / den).mean().item())


def _attach_probe_hooks(unet: torch.nn.Module, store: Dict[str, torch.Tensor]) -> List:
    handles = []

    def _make_hook(name: str):
        def _hook(_mod, _inp, output):
            t = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(t, torch.Tensor):
                store[name] = t.detach().float()
        return _hook

    if hasattr(unet, "down_blocks"):
        for idx, blk in enumerate(unet.down_blocks):
            handles.append(blk.register_forward_hook(_make_hook(f"down_{idx}")))
    if hasattr(unet, "mid_block") and unet.mid_block is not None:
        handles.append(unet.mid_block.register_forward_hook(_make_hook("mid_hspace")))
    if hasattr(unet, "up_blocks"):
        for idx, blk in enumerate(unet.up_blocks):
            handles.append(blk.register_forward_hook(_make_hook(f"up_{idx}")))
    return handles


@torch.no_grad()
def run_probe(args) -> dict:
    cfg = DebugConfig() if args.debug else Config()
    cfg.GRADIENT_CHECKPOINTING = False
    if args.mock:
        cfg.GENERATOR_BACKBONE = "mock_tiny"
        cfg.SEMANTIC_ENCODER_TYPE = "mock_tiny"
    if args.data_root:
        cfg.DATASET_PATH = args.data_root
    if args.val_root:
        cfg.VAL_DATASET_PATH = args.val_root
    if args.patch_size:
        cfg.PATCH_SIZE = max(64, (int(args.patch_size) // 8) * 8)

    set_seed(cfg.SEED)
    device = resolve_accelerator_device(getattr(args, "device", "auto"))
    use_amp = (device.type in ("cuda", "xla")) and bool(cfg.USE_AMP)
    amp_dtype = resolve_amp_dtype(cfg, device)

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
        print(f"[Probe] Loaded checkpoint metadata from {args.model} (epoch={ckpt.get('epoch')})", flush=True)

    model = ControllableRestorer(cfg).to(device)
    if ckpt_state is not None:
        model.load_trainable_state_dict(ckpt_state)
    if use_amp:
        model.optimize_for_cuda(cfg)
    model.eval()

    ds = create_controllable_dataset(cfg, is_train=False, align_only=True, verbose=True)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    timesteps = [int(t.strip()) for t in str(args.timesteps).split(",") if t.strip()]
    num_sched = int(model.alphas_cumprod.numel())
    timesteps = [max(1, min(num_sched - 1, t)) for t in timesteps]
    abar_table = model.alphas_cumprod.to(device)
    unet_dtype = infer_module_dtype(model.unet, fallback=torch.float32)
    pos_emb = model.pos_prompt_embeds.to(device=device, dtype=unet_dtype)

    signed_types = getattr(cfg, "SIGNED_ACTION_TYPES", ["exposure", "warmth"])
    all_vec = parse_action_spec("all", cfg.DEGRADATION_TYPES, signed_types=signed_types)
    all_act = torch.from_numpy(all_vec).unsqueeze(0).to(device=device, dtype=torch.float32)

    # Accumulators: stats[t][layer_name] -> dict of lists
    stats: Dict[int, Dict[str, dict]] = {t: {} for t in timesteps}
    n_target = min(int(args.num_samples), len(ds))
    print(f"[Probe] Probing {n_target} samples across timesteps {timesteps} (patch={cfg.PATCH_SIZE})...", flush=True)

    for s_idx, batch in enumerate(loader):
        if s_idx >= n_target:
            break
        clean = batch["clean"].to(device)
        deg = batch["source"].to(device)

        if ckpt_state is not None:
            with amp_autocast(device, enabled=use_amp, dtype=amp_dtype):
                rest = model.sample(
                    src_01=deg,
                    action_input=all_act,
                    steps=1,
                    fidelity_scale=1.0,
                    detail_scale=float(args.detail_scale),
                )
            if device.type == "xla":
                xla_sync()
        else:
            rest = deg

        with generator_lora_context(
            lambda_pix=0.0, lambda_sem=0.0, device=device, spatial_action_map=None
        ), _spatial_action_context(None, device=device):
            z_clean = model.skip_vae.encode_target_latents(clean).float()
            z_deg = model.skip_vae.encode_target_latents(deg).float()
            z_rest = model.skip_vae.encode_target_latents(rest).float()

            for t_val in timesteps:
                t_tensor = torch.full((1,), t_val, device=device, dtype=torch.long)
                abar = abar_table[t_val].float()
                sqrt_ab = torch.sqrt(abar.clamp(min=1e-6))
                sqrt_om = torch.sqrt((1.0 - abar).clamp(min=0.0))

                gen = torch.Generator(device="cpu").manual_seed(cfg.SEED + s_idx * 97 + t_val)
                eps = torch.randn(z_clean.shape, generator=gen, dtype=torch.float32).to(device)

                feats: Dict[str, Dict[str, torch.Tensor]] = {}
                for tag, z0 in (("clean", z_clean), ("deg", z_deg), ("rest", z_rest)):
                    store: Dict[str, torch.Tensor] = {"z_latent": z0.detach().float()}
                    handles = _attach_probe_hooks(model.unet, store)
                    try:
                        z_t = (sqrt_ab * z0 + sqrt_om * eps).to(unet_dtype)
                        _ = model.unet(z_t, t_tensor, encoder_hidden_states=pos_emb)
                    finally:
                        for h in handles:
                            h.remove()
                    feats[tag] = store

                for lname in feats["clean"]:
                    fc = feats["clean"][lname]
                    fd = feats["deg"][lname]
                    fr = feats["rest"][lname]
                    rec = stats[t_val].setdefault(
                        lname,
                        {
                            "cos_rc": [],
                            "cos_dc": [],
                            "rel_l2_rc": [],
                            "rel_l2_dc": [],
                            "hf_ratio": [],
                            "std_ratio": [],
                            "ch_deltas": [],
                        },
                    )
                    rec["cos_rc"].append(_cos_sim(fr, fc))
                    rec["cos_dc"].append(_cos_sim(fd, fc))
                    rec["rel_l2_rc"].append(_rel_l2(fr, fc))
                    rec["rel_l2_dc"].append(_rel_l2(fd, fc))
                    hf_c = max(1e-6, _hf_energy(fc))
                    rec["hf_ratio"].append(_hf_energy(fr) / hf_c)
                    std_c = max(1e-6, _spatial_std(fc))
                    rec["std_ratio"].append(_spatial_std(fr) / std_c)
                    # Per-channel mean shift vector (C,) for Asyrp direction consistency check
                    ch_shift = (fc - fr).mean(dim=(0, 2, 3)).cpu()
                    rec["ch_deltas"].append(ch_shift)

        if (s_idx + 1) % max(1, n_target // 4) == 0 or (s_idx + 1) == n_target:
            print(f"  probed {s_idx + 1}/{n_target} samples...", flush=True)

    summary: Dict[str, Dict[str, dict]] = {}
    for t_val in timesteps:
        print(f"\n=== Frozen SD-Turbo Internal Space Probe @ t={t_val} ({n_target} samples) ===", flush=True)
        print(
            f"{'Layer':<12} | {'cos(R,C)':>8} | {'cos(D,C)':>8} | {'relL2(R,C)':>10} | "
            f"{'HF(R/C)':>8} | {'Std(R/C)':>8} | {'DirCons':>8}",
            flush=True,
        )
        print("-" * 78, flush=True)
        t_key = f"t={t_val}"
        summary[t_key] = {}
        for lname, rec in stats[t_val].items():
            deltas = torch.stack(rec["ch_deltas"], dim=0)  # [N, C]
            mean_dir = deltas.mean(dim=0, keepdim=True)
            dir_cons = float(F.cosine_similarity(deltas, mean_dir.expand_as(deltas), dim=1).mean().item())
            row = {
                "cos_rc": float(sum(rec["cos_rc"]) / len(rec["cos_rc"])),
                "cos_dc": float(sum(rec["cos_dc"]) / len(rec["cos_dc"])),
                "rel_l2_rc": float(sum(rec["rel_l2_rc"]) / len(rec["rel_l2_rc"])),
                "rel_l2_dc": float(sum(rec["rel_l2_dc"]) / len(rec["rel_l2_dc"])),
                "hf_ratio": float(sum(rec["hf_ratio"]) / len(rec["hf_ratio"])),
                "std_ratio": float(sum(rec["std_ratio"]) / len(rec["std_ratio"])),
                "dir_consistency": dir_cons,
            }
            summary[t_key][lname] = row
            print(
                f"{lname:<12} | {row['cos_rc']:8.4f} | {row['cos_dc']:8.4f} | {row['rel_l2_rc']:10.4f} | "
                f"{row['hf_ratio']:8.3f} | {row['std_ratio']:8.3f} | {row['dir_consistency']:8.3f}",
                flush=True,
            )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved probe report -> {out_path}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Probe clean/degraded/restored features inside frozen SD-Turbo UNet")
    parser.add_argument("--model", type=str, default=None, help="Path to trained model_best.pt checkpoint")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--val-root", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--patch-size", type=int, default=320)
    parser.add_argument("--timesteps", type=str, default="249,499,749")
    parser.add_argument("--detail-scale", type=float, default=0.5)
    parser.add_argument("--output", type=str, default="./outputs/unet_space_probe.json")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, tpu, xla, or cpu")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    run_probe(args)


if __name__ == "__main__":
    main()
