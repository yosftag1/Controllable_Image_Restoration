"""Controllable Inference CLI (6 Orthogonal Controls, Generative Detail Dial, 1-Click Object Masks)."""

import argparse
import gc
import os
from pathlib import Path
import sys
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

if "/kaggle/working/Controllable_Image_Restoration" not in sys.path:
    sys.path.insert(0, "/kaggle/working/Controllable_Image_Restoration")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import Config
from data.selective_dataset import SelectiveDegradationPipeline
from models.controllable_restorer import ControllableRestorer
from models.generative_refiner import GenerativeDetailRefiner
from utils.image_benchmark import run_single_image_benchmark
from utils.semantic_mask import (
    build_spatial_action_overlay,
    extract_one_click_semantic_mask,
    load_grayscale_mask,
    parse_action_spec,
    render_mask_overlay_preview,
)
from utils.xla_utils import amp_autocast, empty_device_cache, resolve_accelerator_device, xla_sync


def _resolve_inference_amp_dtype(config: Config, device: torch.device) -> torch.dtype:
    """Resolve BF16 on TPU/Ada L4/Blackwell G4 (`sm_80+`) or FP16 on older CUDA GPUs."""
    if device.type == "xla":
        return torch.bfloat16
    if device.type != "cuda":
        return torch.float32
    raw = str(getattr(config, "AMP_DTYPE", "auto") or "auto").strip().lower()
    if raw in ("bf16", "bfloat16"):
        return torch.bfloat16
    if raw in ("fp16", "float16"):
        return torch.float16
    try:
        cc_major, _ = torch.cuda.get_device_capability(device)
        if cc_major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
    except Exception:
        pass
    return torch.float16


def _apply_clamped_unsharp(
    rgb_u8: np.ndarray,
    amount: float,
    mask_2d: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Subtle halo-clamped pixel-space unsharp polish (non-generative edge tightening)."""
    amt = float(amount or 0.0)
    if amt <= 1e-4:
        return rgb_u8
    f = rgb_u8.astype(np.float32)
    blur = cv2.GaussianBlur(f, (0, 0), sigmaX=1.0, sigmaY=1.0)
    detail = np.clip(f - blur, -35.0, 35.0)
    sharp = np.clip(f + amt * detail, 0.0, 255.0)
    if mask_2d is not None:
        m = np.clip(mask_2d.astype(np.float32), 0.0, 1.0)
        if m.shape[:2] != rgb_u8.shape[:2]:
            m = cv2.resize(m, (rgb_u8.shape[1], rgb_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
        sharp = f * (1.0 - m[:, :, None]) + sharp * m[:, :, None]
    return np.clip(np.round(sharp), 0.0, 255.0).astype(np.uint8)


class ControllableInferencer:
    """High-level wrapper for V4 controllable global, directional & localized image restoration."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        config: Optional[Config] = None,
        device: str = "cuda",
        feature_corrector_path: Optional[str] = None,
    ):
        sys.last_traceback = None
        sys.last_value = None
        gc.collect()
        is_zerogpu = bool(os.environ.get("SPACES_ZERO_GPU"))
        req_dev = str(device or "auto").lower()
        if req_dev == "cpu" or is_zerogpu:
            self.device = torch.device("cpu")
        else:
            self.device = resolve_accelerator_device(req_dev)
            empty_device_cache(self.device)
        self.config = config or Config()

        self.checkpoint_path: Optional[str] = None
        self.ckpt_stage: Optional[str] = None
        self.ckpt_epoch: Optional[int] = None
        self.ckpt_best_psnr: Optional[float] = None
        self._loaded_model_config: dict = {}

        adapter_state = None
        if checkpoint_path:
            ckpt = self._read_checkpoint_cpu(checkpoint_path)
            self.checkpoint_path = str(checkpoint_path)
            self.ckpt_stage = ckpt.get("stage")
            self.ckpt_epoch = ckpt.get("epoch")
            self.ckpt_best_psnr = ckpt.get("best_psnr")
            if "model_config" in ckpt and isinstance(ckpt["model_config"], dict):
                self._loaded_model_config = dict(ckpt["model_config"])
                self._sync_config_from_dict(self._loaded_model_config)
            adapter_state = ckpt.get("trainable_state_dict") or ckpt.get("model_state_dict")
            del ckpt
            gc.collect()

        self.model = ControllableRestorer(self.config).to(self.device)
        if adapter_state is not None:
            self._apply_adapter_state(adapter_state)
            del adapter_state
            gc.collect()

        self._optimize_cuda()

        self.model.eval()
        self.refiner = GenerativeDetailRefiner(self.model)
        if feature_corrector_path and os.path.isfile(feature_corrector_path):
            self.load_feature_corrector(feature_corrector_path)

    def _optimize_cuda(self) -> None:
        """Cast frozen UNet/VAE/DINOv2 weights to active AMP dtype (BF16 on TPU/A100/L4/G4, FP16 on T4)."""
        if self.device.type not in ("cuda", "xla"):
            return
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = bool(getattr(self.config, "CUDNN_BENCHMARK", True))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if self.config.USE_AMP:
            tag = self.model.optimize_for_cuda(self.config)
            lbl = "TPU/XLA" if self.device.type == "xla" else "CUDA"
            print(f"[Inference] {lbl} optimizations: {tag}", flush=True)

    def ensure_device(self, target_device: str = "cuda") -> torch.device:
        """Move model and optional feature corrector onto `target_device` (CUDA, XLA TPU, or CPU)."""
        req = resolve_accelerator_device(target_device)
        if self.device != req:
            self.device = req
            self.model = self.model.to(self.device)
            if hasattr(self, "refiner"):
                self.refiner.restorer = self.model
                if self.refiner.feature_corrector is not None:
                    self.refiner.feature_corrector = self.refiner.feature_corrector.to(self.device)
        return self.device

    def load_feature_corrector(self, ckpt_path: str) -> str:
        """Load a trained UNetFeatureCorrector checkpoint (up_1 + up_2 in-space corrector)."""
        self.refiner.load_feature_corrector(ckpt_path, device=self.device)
        print(f"[FeatureCorrector] Loaded {ckpt_path}", flush=True)
        return str(ckpt_path)

    def _sync_config_from_dict(self, cfg_dict: dict) -> None:
        for key, val in cfg_dict.items():
            setattr(self.config, key, val)
        # Backward compatibility: checkpoints saved before V8 default cleanly to legacy V7 architecture
        if cfg_dict:
            if "SKIP_BRIDGE_MODE" not in cfg_dict:
                self.config.SKIP_BRIDGE_MODE = "legacy_3scale"
            if "SKIP_FADE_MODE" not in cfg_dict:
                self.config.SKIP_FADE_MODE = "fixed"
            if "VAE_DEC_PIX_LORA_RANK" not in cfg_dict:
                self.config.VAE_DEC_PIX_LORA_RANK = 0
            if "VAE_ENC_LORA_RANK" not in cfg_dict:
                self.config.VAE_ENC_LORA_RANK = 0
            if "USE_DINO_SPATIAL_ADAPTERS" not in cfg_dict:
                self.config.USE_DINO_SPATIAL_ADAPTERS = False
            if "DINO_CROSS_TOKENS" not in cfg_dict:
                self.config.DINO_CROSS_TOKENS = 16
            if "SPATIAL_MOD_KERNEL_SIZE" not in cfg_dict:
                self.config.SPATIAL_MOD_KERNEL_SIZE = 1
            if "RESIDUAL_LATENT_PRED" not in cfg_dict:
                self.config.RESIDUAL_LATENT_PRED = False
            if "SIGNAL_MATCH_LATENT_INPUT" not in cfg_dict:
                self.config.SIGNAL_MATCH_LATENT_INPUT = False
            if "LORA_MULTI_EXPERT_NORM" not in cfg_dict:
                self.config.LORA_MULTI_EXPERT_NORM = False
            if "RADIOMETRIC_STRUCT_RAMP" not in cfg_dict:
                self.config.RADIOMETRIC_STRUCT_RAMP = 0.08
                self.config.RADIOMETRIC_SMOOTH_HERMITE = False
            if "PAD_MULTIPLE" not in cfg_dict:
                self.config.PAD_MULTIPLE = 8
        if hasattr(self.config, "DEGRADATION_TYPES"):
            self.config.NUM_ACTIONS = len(self.config.DEGRADATION_TYPES)

    @staticmethod
    def _read_checkpoint_cpu(checkpoint_path: str) -> dict:
        try:
            return torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(checkpoint_path, map_location="cpu")

    def _apply_adapter_state(self, adapter_state: dict) -> Tuple[list, list]:
        missing_k, unexp_k = self.model.load_trainable_state_dict(adapter_state)
        if missing_k or unexp_k:
            print(
                f"[Warning] Checkpoint had {len(missing_k)} missing / {len(unexp_k)} legacy adapter keys. "
                f"Make sure you are loading a compatible V5 checkpoint!"
            )
        return missing_k, unexp_k

    def switch_checkpoint(self, checkpoint_path: str) -> dict:
        """Hot-swap adapter weights in-place (~0.2s) without reloading frozen backbones when compatible."""
        ckpt = self._read_checkpoint_cpu(checkpoint_path)
        new_cfg = ckpt.get("model_config") if isinstance(ckpt.get("model_config"), dict) else {}
        needs_rebuild = bool(self._loaded_model_config and new_cfg and new_cfg != self._loaded_model_config)

        self.checkpoint_path = str(checkpoint_path)
        self.ckpt_stage = ckpt.get("stage")
        self.ckpt_epoch = ckpt.get("epoch")
        self.ckpt_best_psnr = ckpt.get("best_psnr")
        adapter_state = ckpt.get("trainable_state_dict") or ckpt.get("model_state_dict")
        del ckpt
        gc.collect()

        if needs_rebuild:
            self._sync_config_from_dict(new_cfg)
            self._loaded_model_config = dict(new_cfg)
            del self.model
            gc.collect()
            if self.device.type == "cuda" and not os.environ.get("SPACES_ZERO_GPU") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.model = ControllableRestorer(self.config).to(self.device)
            self._optimize_cuda()

        if adapter_state is not None:
            self._apply_adapter_state(adapter_state)
            del adapter_state
            gc.collect()

        prev_corr = self.refiner.feature_corrector if hasattr(self, "refiner") else None
        prev_corr_path = self.refiner.feature_corrector_path if hasattr(self, "refiner") else None
        self.model.eval()
        self.refiner = GenerativeDetailRefiner(
            self.model, feature_corrector=prev_corr
        )
        self.refiner.feature_corrector_path = prev_corr_path
        return {
            "path": self.checkpoint_path,
            "epoch": self.ckpt_epoch,
            "stage": self.ckpt_stage,
            "best_psnr": self.ckpt_best_psnr,
        }

    @staticmethod
    def _parse_point(point_str: str) -> Tuple[float, float]:
        parts = [p.strip() for p in point_str.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Expected '--point-mask x,y' (e.g. '140,120' or '0.5,0.5'), got '{point_str}'")
        return float(parts[0]), float(parts[1])

    @torch.no_grad()
    def restore(
        self,
        image_rgb_u8: np.ndarray,
        action: str = "all",
        bg_action: str = "none",
        point_mask: Optional[Tuple[float, float]] = None,
        mask_path: Optional[str] = None,
        mask_2d: Optional[np.ndarray] = None,
        mask_threshold: Optional[float] = None,
        feather_sigma: float = 6.0,
        steps: int = 1,
        fidelity_scale: Optional[float] = None,
        detail_scale: Optional[float] = None,
        return_trajectory: bool = False,
        tile_size: Optional[int] = None,
        tile_overlap: Optional[int] = None,
        lens_distortion_k1: float = 0.0,
        upscale: int = 1,
        gen_refine_strength: float = 0.0,
        gen_prompt: str = "",
        gen_structure_lock: float = 0.75,
        gen_refine_steps: int = 1,
        gen_seed: int = 42,
        bypass_trained: bool = False,
        gen_guidance_scale: float = 0.25,
        gen_adaptive_strength: bool = True,
        gen_pnp_lock: float = 0.0,
        gen_corrector_strength: float = 0.85,
        step_mode: str = "legacy",
        skip_preserve: float = 0.0,
        supersample_2x: bool = False,
        unsharp_amount: float = 0.0,
        supersample_scale: float = 1.0,
        pre_denoise_1x: bool = False,
        gen_corrector_up1_scale: float = 1.0,
        gen_corrector_up2_scale: float = 1.0,
        gen_corrector_schedule: str = "constant",
        gen_sampler: str = "ancestral",
        gen_skip_vae_strength: float = 0.0,
        gen_skip_vae_edge_mask: bool = True,
    ):
        """Restore an RGB uint8 image with 7 orthogonal controls, optional 2x/4x SR upscale & 1-click masks."""
        if abs(float(lens_distortion_k1)) > 1e-4:
            image_rgb_u8 = SelectiveDegradationPipeline.render_lens_distortion(
                image_rgb_u8, k1=float(lens_distortion_k1)
            )

        up_factor = max(1, int(upscale or 1))
        is_identity_req = (action or "").strip().lower() in ("none", "preserve", "zero", "identity")

        # Progressive cascaded 2x -> 2x SR for 4x upscale keeps both passes inside the model's ~2x sweet spot
        if up_factor == 4 and (not bypass_trained) and (not is_identity_req):
            mid_2x_u8, mid_mask, _ = self.restore(
                image_rgb_u8=image_rgb_u8,
                action=action,
                bg_action=bg_action,
                point_mask=point_mask,
                mask_path=mask_path,
                mask_2d=mask_2d,
                mask_threshold=mask_threshold,
                feather_sigma=feather_sigma,
                steps=steps,
                fidelity_scale=fidelity_scale,
                detail_scale=detail_scale,
                return_trajectory=False,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
                lens_distortion_k1=0.0,
                upscale=2,
                gen_refine_strength=0.0,
                bypass_trained=False,
                step_mode=step_mode,
                skip_preserve=skip_preserve,
                supersample_2x=False,
                unsharp_amount=0.0,
                supersample_scale=1.0,
                pre_denoise_1x=False,
            )
            bg_is_none = (bg_action or "none").strip().lower() in ("none", "preserve", "zero", "identity")
            pass2_bg = "none" if bg_is_none else "super_resolution=0.5"
            return self.restore(
                image_rgb_u8=mid_2x_u8,
                action="super_resolution=1.0,deartifact=0.25",
                bg_action=pass2_bg,
                point_mask=None,
                mask_path=None,
                mask_2d=mid_mask,
                mask_threshold=mask_threshold,
                feather_sigma=feather_sigma,
                steps=1,
                fidelity_scale=fidelity_scale,
                detail_scale=detail_scale,
                return_trajectory=return_trajectory,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
                lens_distortion_k1=0.0,
                upscale=2,
                gen_refine_strength=gen_refine_strength,
                gen_prompt=gen_prompt,
                gen_structure_lock=gen_structure_lock,
                gen_refine_steps=gen_refine_steps,
                gen_seed=gen_seed,
                bypass_trained=False,
                gen_guidance_scale=gen_guidance_scale,
                gen_adaptive_strength=gen_adaptive_strength,
                gen_pnp_lock=gen_pnp_lock,
                gen_corrector_strength=gen_corrector_strength,
                step_mode="legacy",
                skip_preserve=skip_preserve,
                supersample_2x=False,
                unsharp_amount=unsharp_amount,
                supersample_scale=1.0,
                pre_denoise_1x=False,
                gen_corrector_up1_scale=gen_corrector_up1_scale,
                gen_corrector_up2_scale=gen_corrector_up2_scale,
                gen_corrector_schedule=gen_corrector_schedule,
                gen_sampler=gen_sampler,
                gen_skip_vae_strength=gen_skip_vae_strength,
                gen_skip_vae_edge_mask=gen_skip_vae_edge_mask,
            )

        if up_factor > 1:
            h0, w0 = image_rgb_u8.shape[:2]
            image_rgb_u8 = cv2.resize(
                image_rgb_u8, (w0 * up_factor, h0 * up_factor), interpolation=cv2.INTER_CUBIC
            )
            if point_mask is not None:
                px, py = float(point_mask[0]), float(point_mask[1])
                if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0 and (px < 1.0 or py < 1.0)):
                    point_mask = (px * up_factor, py * up_factor)

        signed_types = getattr(self.config, "SIGNED_ACTION_TYPES", ["exposure", "warmth"])
        fg_vec = parse_action_spec(action, self.config.DEGRADATION_TYPES, signed_types=signed_types)
        bg_vec = parse_action_spec(bg_action, self.config.DEGRADATION_TYPES, signed_types=signed_types)

        # When 2x/4x Super-Resolution Upscale is requested and action is not explicit 'none', engage SR slider!
        if up_factor > 1 and (not is_identity_req):
            sr_key = "super_resolution" if "super_resolution" in self.config.DEGRADATION_TYPES else "sharpen_focus"
            if sr_key in self.config.DEGRADATION_TYPES:
                sr_idx = self.config.DEGRADATION_TYPES.index(sr_key)
                if fg_vec[sr_idx] < 1e-4:
                    fg_vec[sr_idx] = 1.0

        eff_tile = (
            int(getattr(self.config, "INFERENCE_TILE_SIZE", 512) or 0)
            if tile_size is None
            else int(tile_size)
        )
        eff_overlap = (
            int(getattr(self.config, "INFERENCE_TILE_OVERLAP", 96) or 0)
            if tile_overlap is None
            else int(tile_overlap)
        )
        if (
            tile_size is None
            and up_factor >= 2
            and self.device.type == "cuda"
            and eff_tile > 0
            and not bool(getattr(self.config, "LOCK_TILE_SIZE_ON_UPSCALE", True))
        ):
            eff_tile = max(eff_tile, 768)
            eff_overlap = max(eff_overlap, 128)
        use_amp = (self.device.type in ("cuda", "xla")) and self.config.USE_AMP
        amp_dtype = _resolve_inference_amp_dtype(self.config, self.device)

        target_h, target_w = image_rgb_u8.shape[:2]
        ss_factor = float(supersample_scale or 1.0)
        if bool(supersample_2x) and ss_factor <= 1.0 + 1e-4:
            ss_factor = 2.0
        use_ss = ss_factor > 1.0 + 1e-4

        # Native 1x pre-denoise prevents bicubic supersampling from stretching 1px ISO noise into 2x2 blobs.
        if (
            bool(pre_denoise_1x)
            and use_ss
            and (not bypass_trained)
            and "denoise" in self.config.DEGRADATION_TYPES
        ):
            dn_idx = self.config.DEGRADATION_TYPES.index("denoise")
            dn_val = float(fg_vec[dn_idx])
            has_other = any(abs(float(v)) > 1e-4 for i, v in enumerate(fg_vec) if i != dn_idx)
            if dn_val >= 0.25 and not has_other:
                use_ss = False
                ss_factor = 1.0
            elif dn_val >= 0.25 and has_other:
                pre_src_t = (
                    torch.from_numpy(image_rgb_u8.astype(np.float32) / 255.0)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(self.device)
                )
                pre_fg = np.zeros_like(fg_vec)
                pre_fg[dn_idx] = dn_val
                pre_bg = np.zeros_like(bg_vec)
                pre_bg[dn_idx] = float(bg_vec[dn_idx])
                pre_mask = None
                if point_mask is not None:
                    pre_mask = extract_one_click_semantic_mask(
                        self.model.semantic_encoder,
                        pre_src_t,
                        point_xy=point_mask,
                        threshold=mask_threshold,
                        feather_sigma=feather_sigma,
                    )
                elif mask_path is not None:
                    pre_mask = load_grayscale_mask(
                        mask_path, height=target_h, width=target_w, feather_sigma=feather_sigma
                    )
                elif mask_2d is not None:
                    pre_mask = np.clip(mask_2d.astype(np.float32), 0.0, 1.0)
                    if pre_mask.shape[:2] != (target_h, target_w):
                        pre_mask = cv2.resize(pre_mask, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

                if pre_mask is None:
                    pre_overlay = torch.from_numpy(pre_fg).unsqueeze(0).to(device=self.device, dtype=torch.float32)
                else:
                    pre_overlay = build_spatial_action_overlay(
                        height=target_h,
                        width=target_w,
                        fg_action=pre_fg,
                        bg_action=pre_bg,
                        mask_2d=pre_mask,
                        device=self.device,
                    )
                with amp_autocast(self.device, enabled=use_amp, dtype=amp_dtype):
                    pre_out_t = self.model.sample(
                        src_01=pre_src_t,
                        action_input=pre_overlay,
                        steps=1,
                        fidelity_scale=1.0,
                        detail_scale=0.0,
                        return_trajectory=False,
                        tile_size=eff_tile,
                        tile_overlap=eff_overlap,
                        step_mode="legacy",
                        skip_preserve=0.0,
                    )
                if self.device.type == "xla":
                    xla_sync()
                image_rgb_u8 = np.clip(
                    np.round(pre_out_t[0].permute(1, 2, 0).cpu().numpy() * 255.0), 0.0, 255.0
                ).astype(np.uint8)
                fg_vec[dn_idx] = min(dn_val, 0.20)
                bg_vec[dn_idx] = min(float(bg_vec[dn_idx]), 0.20)

        if use_ss:
            if abs(ss_factor - 2.0) < 1e-4:
                ss_w, ss_h = target_w * 2, target_h * 2
            else:
                ss_w = max(8, int(round(target_w * ss_factor / 8.0)) * 8)
                ss_h = max(8, int(round(target_h * ss_factor / 8.0)) * 8)
            image_rgb_u8 = cv2.resize(
                image_rgb_u8, (ss_w, ss_h), interpolation=cv2.INTER_CUBIC
            )
            if point_mask is not None:
                px, py = float(point_mask[0]), float(point_mask[1])
                if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0 and (px < 1.0 or py < 1.0)):
                    point_mask = (px * (ss_w / float(target_w)), py * (ss_h / float(target_h)))

        h, w = image_rgb_u8.shape[:2]
        src_t = (
            torch.from_numpy(image_rgb_u8.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )

        resolved_mask = None
        if point_mask is not None:
            resolved_mask = extract_one_click_semantic_mask(
                self.model.semantic_encoder,
                src_t,
                point_xy=point_mask,
                threshold=mask_threshold,
                feather_sigma=feather_sigma,
            )
        elif mask_path is not None:
            resolved_mask = load_grayscale_mask(mask_path, height=h, width=w, feather_sigma=feather_sigma)
        elif mask_2d is not None:
            resolved_mask = np.clip(mask_2d.astype(np.float32), 0.0, 1.0)
            if resolved_mask.shape[:2] != (h, w):
                resolved_mask = cv2.resize(resolved_mask, (w, h), interpolation=cv2.INTER_LINEAR)

        if resolved_mask is None:
            overlay = torch.from_numpy(fg_vec).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        else:
            overlay = build_spatial_action_overlay(
                height=h,
                width=w,
                fg_action=fg_vec,
                bg_action=bg_vec,
                mask_2d=resolved_mask,
                device=self.device,
            )

        effective_detail_scale = detail_scale
        if effective_detail_scale is None and self.ckpt_stage in ("pixel_stage", "fidelity_stage"):
            effective_detail_scale = 0.0

        if eff_tile > 0 and (h > eff_tile or w > eff_tile):
            print(
                f"Restoring {w}x{h} image via seamless {eff_tile}x{eff_tile} tiles "
                f"(overlap={eff_overlap}px)..."
            )
        if bypass_trained:
            pred_t = src_t
            traj_tensors = [src_t] if return_trajectory else None
        else:
            with amp_autocast(self.device, enabled=use_amp, dtype=amp_dtype):
                out = self.model.sample(
                    src_01=src_t,
                    action_input=overlay,
                    steps=steps,
                    fidelity_scale=fidelity_scale,
                    detail_scale=effective_detail_scale,
                    return_trajectory=return_trajectory,
                    tile_size=eff_tile,
                    tile_overlap=eff_overlap,
                    step_mode=step_mode,
                    skip_preserve=float(skip_preserve),
                )

            if return_trajectory:
                pred_t, traj_tensors = out
            else:
                pred_t = out
                traj_tensors = None

        eff_gen_strength = float(gen_refine_strength or 0.0)
        if eff_gen_strength > 1e-4:
            if bypass_trained:
                gated_gen_strength = eff_gen_strength
            else:
                act_map_4d = self.model.action_overlay.ensure_spatial_map(overlay, h, w)
                gated_gen_strength = self.model._compute_inference_detail_scale(act_map_4d, eff_gen_strength)
            if gated_gen_strength > 1e-4:
                mask_t = (
                    torch.from_numpy(resolved_mask).to(device=self.device, dtype=torch.float32)
                    if resolved_mask is not None
                    else None
                )
                with amp_autocast(self.device, enabled=use_amp, dtype=amp_dtype):
                    pred_t = self.refiner.refine(
                        restored_01=pred_t,
                        strength=gated_gen_strength,
                        prompt=gen_prompt,
                        structure_lock=float(gen_structure_lock),
                        steps=int(gen_refine_steps),
                        seed=int(gen_seed),
                        tile_size=eff_tile,
                        tile_overlap=eff_overlap,
                        mask_2d=mask_t,
                        guidance_scale=float(gen_guidance_scale),
                        src_01=(None if bypass_trained else src_t),
                        adaptive_strength=(bool(gen_adaptive_strength) and not bypass_trained),
                        pnp_lock=float(gen_pnp_lock),
                        corrector_strength=float(gen_corrector_strength),
                        corrector_up1_scale=float(gen_corrector_up1_scale),
                        corrector_up2_scale=float(gen_corrector_up2_scale),
                        corrector_schedule=str(gen_corrector_schedule),
                        sampler=str(gen_sampler),
                        skip_vae_strength=float(gen_skip_vae_strength),
                        skip_vae_edge_mask=bool(gen_skip_vae_edge_mask),
                    )
                if return_trajectory and traj_tensors is not None:
                    traj_tensors = list(traj_tensors) + [pred_t]

        if self.device.type == "xla":
            xla_sync()
        if return_trajectory and traj_tensors is not None:
            traj_u8 = [
                np.clip(np.round(frame[0].permute(1, 2, 0).cpu().numpy() * 255.0), 0.0, 255.0).astype(np.uint8)
                for frame in traj_tensors
            ]
        else:
            traj_u8 = None

        pred_u8 = np.clip(
            np.round(pred_t[0].permute(1, 2, 0).cpu().numpy() * 255.0), 0.0, 255.0
        ).astype(np.uint8)

        if use_ss and pred_u8.shape[:2] != (target_h, target_w):
            pred_u8 = cv2.resize(pred_u8, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            if resolved_mask is not None:
                resolved_mask = cv2.resize(
                    resolved_mask.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_AREA
                )
            if traj_u8 is not None:
                traj_u8 = [
                    cv2.resize(f, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4) for f in traj_u8
                ]

        is_identity_act = (action or "").strip().lower() in ("none", "preserve", "zero", "identity")
        if float(unsharp_amount) > 1e-4 and (not is_identity_act) and float(np.abs(fg_vec).max()) > 1e-5:
            pred_u8 = _apply_clamped_unsharp(pred_u8, float(unsharp_amount), mask_2d=resolved_mask)

        return pred_u8, resolved_mask, traj_u8

    def benchmark(
        self,
        image_rgb_u8: np.ndarray,
        output_dir: str = "./restored",
        image_stem: str = "image",
        user_action: str = "all",
        point_mask: Optional[Tuple[float, float]] = None,
        steps: int = 1,
        benchmark_size: int = 512,
        seed: int = 1234,
        tile_size: Optional[int] = None,
        tile_overlap: Optional[int] = None,
    ):
        """Run Raw As-Is + 4-Scenario Synthetic Artifact Benchmark Suite on `image_rgb_u8`."""

        def _restore_cb(
            image_rgb_u8: np.ndarray,
            action: str = "all",
            bg_action: str = "none",
            point_mask: Optional[Tuple[float, float]] = None,
            mask_2d: Optional[np.ndarray] = None,
            steps: int = 1,
            fidelity_scale: Optional[float] = None,
            detail_scale: Optional[float] = None,
        ):
            return self.restore(
                image_rgb_u8=image_rgb_u8,
                action=action,
                bg_action=bg_action,
                point_mask=point_mask,
                mask_2d=mask_2d,
                steps=steps,
                fidelity_scale=fidelity_scale,
                detail_scale=detail_scale,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
            )

        return run_single_image_benchmark(
            image_rgb_u8=image_rgb_u8,
            config=self.config,
            restore_fn=_restore_cb,
            output_dir=output_dir,
            image_stem=image_stem,
            user_action=user_action,
            point_xy=point_mask,
            steps=steps,
            benchmark_size=benchmark_size,
            seed=seed,
            ckpt_stage=self.ckpt_stage,
        )


def main():
    parser = argparse.ArgumentParser(description="Controllable Pretrained Image Restoration CLI (V5)")
    parser.add_argument("--model", type=str, required=False, default=None, help="Path to model_best.pt / model_latest.pt")
    parser.add_argument(
        "--backbone",
        type=str,
        choices=["sd-2.1-base", "sd-turbo", "sd-1.5", "bk-sdm-small", "tiny-sd", "bk-sdm-tiny", "mock_tiny"],
        default=None,
        help="Optional generator backbone override when running without a checkpoint",
    )
    parser.add_argument(
        "--vision-encoder",
        type=str,
        choices=["dinov2_reg", "mock_tiny"],
        default=None,
        help="Optional vision semantic encoder override when running without a checkpoint",
    )
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--output-dir", type=str, default="./restored", help="Directory to save restored result")
    parser.add_argument(
        "--action",
        type=str,
        default="all",
        help="Control spec, e.g. 'denoise=1.0,motion=0.0,exposure=0.6,warmth=-0.4' or 'all'",
    )
    parser.add_argument(
        "--bg-action",
        type=str,
        default="none",
        help="Background control outside localized mask (default: 'none' = 100%% preserve)",
    )
    parser.add_argument(
        "--point-mask",
        type=str,
        default=None,
        help="1-click semantic object selection 'x,y' (pixels e.g. '128,140' or normalized '0.5,0.5')",
    )
    parser.add_argument("--mask-path", type=str, default=None, help="Optional grayscale mask PNG path")
    parser.add_argument("--mask-threshold", type=float, default=None, help="Optional cosine threshold for --point-mask")
    parser.add_argument("--feather-sigma", type=float, default=6.0, help="Mask edge feathering sigma in pixels")
    parser.add_argument(
        "--detail-scale",
        type=float,
        default=None,
        help="Generative Texture Detail dial in [0.0, 1.0] (0.0=pixel-faithful PSNR, 0.65-1.0=crisp texture)",
    )
    parser.add_argument(
        "--gen-refine",
        type=float,
        default=0.0,
        help="SD-Turbo Generative Refine pass strength in [0.0, 1.0] (0=off, 0.4-0.8=rich generative detail)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="",
        help="Optional scene/subject prompt for --gen-refine (e.g. 'marching band, brass saxophones, crisp faces')",
    )
    parser.add_argument(
        "--structure-lock",
        type=float,
        default=0.75,
        help="Low-frequency color & layout lock for --gen-refine in [0.0, 1.0] (default: 0.75)",
    )
    parser.add_argument(
        "--gen-steps",
        type=int,
        default=1,
        help="Number of SD-Turbo refine denoising steps (1-4, default: 1)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for --gen-refine noise")
    parser.add_argument(
        "--bypass-trained",
        action="store_true",
        help="Ablation: skip trained restoration adapters and run raw pretrained SD-Turbo img2img only",
    )
    parser.add_argument(
        "--gen-guidance",
        type=float,
        default=0.25,
        help="Fidelity score steering weight w in [0.0, 1.0] for --gen-refine (default: 0.25)",
    )
    parser.add_argument(
        "--no-adaptive-refine",
        action="store_true",
        help="Disable adaptive spatial strength masking during --gen-refine",
    )
    parser.add_argument(
        "--pnp-lock",
        type=float,
        default=0.0,
        help="Plug-and-Play (PnP) UNet self-attention Q/K & spatial feature injection strength in [0.0, 1.0] (default: 0.0)",
    )
    parser.add_argument(
        "--feature-corrector",
        type=str,
        default=None,
        help="Optional trained UNetFeatureCorrector .pt checkpoint (up_1 + up_2 in-space texture corrector)",
    )
    parser.add_argument(
        "--corrector-strength",
        type=float,
        default=0.85,
        help="Scale multiplier for UNetFeatureCorrector residual injection (default: 0.85)",
    )
    parser.add_argument("--fidelity-scale", type=float, default=None, help="Internal base adapter scale (default: 1.0)")
    parser.add_argument("--steps", type=int, default=1, help="Number of Stage-1 passes/substeps (default: 1)")
    parser.add_argument(
        "--step-mode",
        type=str,
        choices=["legacy", "latent_two_step", "latent_fractional", "latent_damped", "rgb_fractional", "rgb_progressive"],
        default="legacy",
        help="Multi-step integration mode when --steps > 1 (e.g. latent_two_step for 499->249 motion unroll)",
    )
    parser.add_argument(
        "--skip-preserve",
        type=float,
        default=0.0,
        help="Preserve SkipVAE encoder strokes on destructive tasks in [0.0, 1.0] (0=default shutdown, 0.5=text-safe)",
    )
    parser.add_argument(
        "--supersample-2x",
        action="store_true",
        help="Internal 2x supersampling (restore at 2x then Lanczos-downscale to 1x) for small text fidelity",
    )
    parser.add_argument(
        "--unsharp",
        type=float,
        default=0.0,
        help="Optional halo-clamped pixel unsharp polish in [0.0, 1.5] (best paired with --detail-scale 0.0)",
    )
    parser.add_argument("--tile-size", type=int, default=None, help="Seamless tile size for 2K/4K photos (default: 512)")
    parser.add_argument("--tile-overlap", type=int, default=None, help="Overlap margin between tiles (default: 96)")
    parser.add_argument(
        "--upscale",
        type=int,
        choices=[1, 2, 4],
        default=1,
        help="Optional Super-Resolution output upscale factor (1=same size, 2=2x SR, 4=4x SR)",
    )
    parser.add_argument(
        "--lens-k1",
        type=float,
        default=0.0,
        help="Optional full-frame Brown-Conrady radial lens distortion correction k1 (-0.35..+0.35)",
    )
    parser.add_argument("--benchmark", action="store_true", help="Run full Raw 'As-Is' + 4-Scenario Synthetic benchmark")
    parser.add_argument("--benchmark-size", type=int, default=512, help="Max side in px for benchmark panels (default: 512)")
    parser.add_argument("--benchmark-seed", type=int, default=1234, help="Deterministic seed for synthetic benchmark")
    parser.add_argument("--save-trajectory", action="store_true", help="Save intermediate frames")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, tpu, xla, or cpu")
    parser.add_argument("--mock", action="store_true", help="Run with offline mock_tiny backbones")
    args = parser.parse_args()

    cfg = Config()
    if args.backbone:
        cfg.GENERATOR_BACKBONE = args.backbone
    if args.vision_encoder:
        cfg.SEMANTIC_ENCODER_TYPE = args.vision_encoder
    if args.mock:
        cfg.GENERATOR_BACKBONE = "mock_tiny"
        cfg.SEMANTIC_ENCODER_TYPE = "mock_tiny"

    inferencer = ControllableInferencer(
        checkpoint_path=args.model,
        config=cfg,
        device=args.device,
        feature_corrector_path=args.feature_corrector,
    )

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise FileNotFoundError(f"Could not load image: {args.image}")
    rgb_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    pt = inferencer._parse_point(args.point_mask) if args.point_mask else None
    stem = Path(args.image).stem

    if args.benchmark:
        inferencer.benchmark(
            image_rgb_u8=rgb_u8,
            output_dir=args.output_dir,
            image_stem=stem,
            user_action=args.action,
            point_mask=pt,
            steps=args.steps,
            benchmark_size=args.benchmark_size,
            seed=args.benchmark_seed,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
        )
        return

    restored_u8, mask_2d, traj_u8 = inferencer.restore(
        image_rgb_u8=rgb_u8,
        action=args.action,
        bg_action=args.bg_action,
        point_mask=pt,
        mask_path=args.mask_path,
        mask_threshold=args.mask_threshold,
        feather_sigma=args.feather_sigma,
        steps=args.steps,
        fidelity_scale=args.fidelity_scale,
        detail_scale=args.detail_scale,
        return_trajectory=args.save_trajectory,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        lens_distortion_k1=args.lens_k1,
        upscale=args.upscale,
        gen_refine_strength=args.gen_refine,
        gen_prompt=args.prompt,
        gen_structure_lock=args.structure_lock,
        gen_refine_steps=args.gen_steps,
        gen_seed=args.seed,
        bypass_trained=args.bypass_trained,
        gen_guidance_scale=args.gen_guidance,
        gen_adaptive_strength=(not args.no_adaptive_refine),
        gen_pnp_lock=args.pnp_lock,
        gen_corrector_strength=args.corrector_strength,
        step_mode=args.step_mode,
        skip_preserve=args.skip_preserve,
        supersample_2x=args.supersample_2x,
        unsharp_amount=args.unsharp,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem}_restored.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(restored_u8, cv2.COLOR_RGB2BGR))
    print(f"Saved restored image -> {out_path}")

    if mask_2d is not None:
        preview_u8 = render_mask_overlay_preview(rgb_u8, mask_2d, point_xy=pt)
        mask_out = out_dir / f"{stem}_mask_preview.png"
        cv2.imwrite(str(mask_out), cv2.cvtColor(preview_u8, cv2.COLOR_RGB2BGR))
        print(f"Saved localized mask preview -> {mask_out}")

    if traj_u8 is not None:
        traj_dir = out_dir / f"{stem}_trajectory"
        traj_dir.mkdir(parents=True, exist_ok=True)
        for idx, frame_u8 in enumerate(traj_u8):
            cv2.imwrite(str(traj_dir / f"step_{idx:02d}.png"), cv2.cvtColor(frame_u8, cv2.COLOR_RGB2BGR))
        print(f"Saved {len(traj_u8)} trajectory frames -> {traj_dir}")


if __name__ == "__main__":
    main()
