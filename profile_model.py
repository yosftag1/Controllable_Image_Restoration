"""Comprehensive Speed, VRAM, System RAM, Parameter & Disk Storage Profiler (V7).

Measures and reports all practical deployment & paper-table resource metrics for
`ControllableRestorer` (+ optional Stage-2 `UNetFeatureCorrector`):
  1. Exact parameter & weight-memory breakdown (frozen backbones vs trainable adapters)
  2. Exact disk storage breakdown (trained checkpoints, projected FP16 adapter delta, HF cache)
  3. Steady-state & peak GPU VRAM + host system RAM (process RSS / HWM)
  4. Multi-resolution Stage-1 latency & throughput sweep (256px -> 1080p tiled)
  5. Mode comparison at 512px (Identity lock, Stage-1 d=0/0.65/1.0, 1-click DINOv2 mask,
     2x SR, Stage-2 Vanilla, Stage-2 +FeatureCorrector w/ and w/o PnP)
  6. Stage-1 internal sub-module latency breakdown (DINOv2-Reg, ActionOverlay, VAE Encode,
     1-Step SD-Turbo UNet, SkipVAE Decode, Radiometric Tone Head)

Outputs:
  - `<output_dir>/PROFILE_REPORT.md`   (publication-ready Markdown tables)
  - `<output_dir>/profile_summary.json` (structured metrics for web/paper charts)
  - `<output_dir>/profile_charts.png`   (2-panel visual summary chart)
"""

import argparse
import gc
import json
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

if "/kaggle/working/Controllable_Image_Restoration" not in sys.path:
    sys.path.insert(0, "/kaggle/working/Controllable_Image_Restoration")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np

from config import Config


# -----------------------------------------------------------------------------
# 1. Pure-Python / System Utilities (No Top-Level PyTorch Import)
# -----------------------------------------------------------------------------


def get_process_ram_mb() -> Dict[str, float]:
    """Return current process RSS and peak RSS (HWM) in MiB."""
    rss_mb = 0.0
    peak_mb = 0.0
    status_p = Path("/proc/self/status")
    if status_p.is_file():
        try:
            for line in status_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        rss_mb = float(parts[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        peak_mb = float(parts[1]) / 1024.0
        except OSError:
            pass
    if peak_mb <= 0.0:
        ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports KiB, macOS reports bytes
        peak_mb = (ru / (1024.0 * 1024.0)) if sys.platform == "darwin" else (ru / 1024.0)
    if rss_mb <= 0.0:
        rss_mb = peak_mb
    return {"rss_mb": round(rss_mb, 2), "peak_rss_mb": round(peak_mb, 2)}


def get_system_hardware_info(device_str: str = "cuda") -> Dict[str, Any]:
    """Collect CPU, Host RAM, Disk, Python, and (when available) PyTorch/CUDA hardware specs."""
    cpu_model = platform.processor() or platform.machine()
    cpuinfo_p = Path("/proc/cpuinfo")
    if cpuinfo_p.is_file():
        try:
            for line in cpuinfo_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass

    total_ram_gb = 0.0
    meminfo_p = Path("/proc/meminfo")
    if meminfo_p.is_file():
        try:
            for line in meminfo_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    total_ram_gb = float(line.split()[1]) / (1024.0 * 1024.0)
                    break
        except OSError:
            pass

    disk = shutil.disk_usage(PROJECT_ROOT)
    info: Dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu_model": cpu_model,
        "cpu_cores": int(os.cpu_count() or 1),
        "host_ram_total_gb": round(total_ram_gb, 2),
        "disk_free_gb": round(disk.free / (1024.0 ** 3), 2),
        "requested_device": str(device_str),
        "active_device": "cpu",
        "pytorch": "not installed",
        "cuda": None,
        "gpu_name": None,
        "gpu_vram_total_gb": None,
    }

    try:
        import torch

        info["pytorch"] = str(torch.__version__)
        info["cuda"] = str(torch.version.cuda) if torch.version.cuda else None
        if str(device_str).startswith("cuda") and torch.cuda.is_available():
            dev = torch.device(device_str)
            props = torch.cuda.get_device_properties(dev)
            info["active_device"] = str(dev)
            info["gpu_name"] = str(props.name)
            info["gpu_vram_total_gb"] = round(float(props.total_memory) / (1024.0 ** 3), 2)
        elif str(device_str).startswith("xla") or str(device_str).lower() == "tpu":
            info["active_device"] = str(device_str)
            info["gpu_name"] = "Google Cloud / Kaggle TPU (PyTorch/XLA BF16)"
    except ImportError:
        pass
    return info


def parse_resolutions(spec: str) -> List[Tuple[int, int]]:
    """Parse '256,512,1920x1080' into list of (width, height) tuples."""
    out: List[Tuple[int, int]] = []
    for tok in str(spec).split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if "x" in tok:
            w_s, h_s = tok.split("x", 1)
            w, h = int(w_s.strip()), int(h_s.strip())
        else:
            w = h = int(tok)
        if w > 0 and h > 0:
            out.append((w, h))
    return out


def _dir_unique_size_mb(root: Path) -> float:
    """Sum file sizes under `root` resolving symlinks without double-counting shared inodes."""
    if not root.exists():
        return 0.0
    seen_inodes = set()
    total_bytes = 0
    for p in root.rglob("*"):
        try:
            if not p.is_file():
                continue
            st = p.resolve().stat()
            inode_key = (st.st_dev, st.st_ino)
            if inode_key in seen_inodes:
                continue
            seen_inodes.add(inode_key)
            total_bytes += int(st.st_size)
        except OSError:
            continue
    return total_bytes / (1024.0 * 1024.0)


def _find_hf_hub_cache_root() -> Optional[Path]:
    candidates: List[Path] = []
    if os.environ.get("HUGGINGFACE_HUB_CACHE"):
        candidates.append(Path(os.environ["HUGGINGFACE_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        candidates.append(Path(os.environ["HF_HOME"]) / "hub")
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")
    for c in candidates:
        if c.is_dir():
            return c
    return None


def measure_file_and_cache_storage(
    model_path: Optional[str] = None,
    corrector_path: Optional[str] = None,
    backbone_repo_id: str = "stabilityai/sd-turbo",
    dinov2_repo_id: str = "facebook/dinov2-with-registers-base",
) -> Dict[str, Any]:
    """Measure checkpoint sizes on disk, internal tensor footprint, and HF Hub cache sizes."""
    storage: Dict[str, Any] = {
        "stage1_checkpoint_path": model_path,
        "stage1_checkpoint_mb": None,
        "stage1_tensors_fp32_mb": None,
        "stage1_tensors_fp16_mb": None,
        "stage1_has_optimizer_state": None,
        "corrector_checkpoint_path": corrector_path,
        "corrector_checkpoint_mb": None,
        "corrector_tensors_fp16_mb": None,
        "hf_cache_root": None,
        "hf_cache_entries_mb": {},
        "total_checkpoints_mb": 0.0,
        "total_hf_cache_mb": 0.0,
        "total_disk_footprint_gb": 0.0,
    }

    if model_path and os.path.isfile(model_path):
        sz_mb = os.path.getsize(model_path) / (1024.0 * 1024.0)
        storage["stage1_checkpoint_mb"] = round(sz_mb, 2)
        storage["total_checkpoints_mb"] += sz_mb
        try:
            import torch

            try:
                ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
            except TypeError:
                ckpt = torch.load(model_path, map_location="cpu")
            if isinstance(ckpt, dict):
                storage["stage1_has_optimizer_state"] = any(
                    k in ckpt for k in ("optimizer_state_dict", "scaler_state_dict", "disc_state_dict")
                )
                sd = ckpt.get("trainable_state_dict") or ckpt.get("model_state_dict") or {}
                if isinstance(sd, dict):
                    n_elems = sum(int(t.numel()) for t in sd.values() if isinstance(t, torch.Tensor))
                    n_bytes = sum(int(t.numel() * t.element_size()) for t in sd.values() if isinstance(t, torch.Tensor))
                    storage["stage1_tensors_fp32_mb"] = round(n_bytes / (1024.0 * 1024.0), 2)
                    storage["stage1_tensors_fp16_mb"] = round((n_elems * 2) / (1024.0 * 1024.0), 2)
            del ckpt
            gc.collect()
        except Exception:
            pass

    if corrector_path and os.path.isfile(corrector_path):
        sz_mb = os.path.getsize(corrector_path) / (1024.0 * 1024.0)
        storage["corrector_checkpoint_mb"] = round(sz_mb, 2)
        storage["total_checkpoints_mb"] += sz_mb
        try:
            import torch

            try:
                ckpt = torch.load(corrector_path, map_location="cpu", weights_only=False)
            except TypeError:
                ckpt = torch.load(corrector_path, map_location="cpu")
            if isinstance(ckpt, dict):
                sd = ckpt.get("state_dict") or ckpt
                if isinstance(sd, dict):
                    n_elems = sum(int(t.numel()) for t in sd.values() if isinstance(t, torch.Tensor))
                    storage["corrector_tensors_fp16_mb"] = round((n_elems * 2) / (1024.0 * 1024.0), 2)
            del ckpt
            gc.collect()
        except Exception:
            pass

    cache_root = _find_hf_hub_cache_root()
    if cache_root is not None:
        storage["hf_cache_root"] = str(cache_root)
        for repo_id in (backbone_repo_id, dinov2_repo_id):
            if not repo_id:
                continue
            folder_name = "models--" + repo_id.replace("/", "--")
            repo_dir = cache_root / folder_name
            if repo_dir.is_dir():
                mb = _dir_unique_size_mb(repo_dir)
                storage["hf_cache_entries_mb"][repo_id] = round(mb, 1)
                storage["total_hf_cache_mb"] += mb

    storage["total_checkpoints_mb"] = round(storage["total_checkpoints_mb"], 2)
    storage["total_hf_cache_mb"] = round(storage["total_hf_cache_mb"], 1)
    storage["total_disk_footprint_gb"] = round(
        (storage["total_checkpoints_mb"] + storage["total_hf_cache_mb"]) / 1024.0, 2
    )
    return storage


# -----------------------------------------------------------------------------
# 2. PyTorch Parameter, Memory, Latency & Sub-Module Breakdown Profilers
# -----------------------------------------------------------------------------


def _count_param_list(params: Sequence[Any], seen_ids: set) -> Tuple[int, float, str]:
    total_n = 0
    total_bytes = 0
    dtypes = set()
    for p in params:
        pid = id(p)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        total_n += int(p.numel())
        total_bytes += int(p.numel() * p.element_size())
        dtypes.add(str(p.dtype).replace("torch.", ""))
    dtype_str = "/".join(sorted(dtypes)) if dtypes else "—"
    return total_n, total_bytes / (1024.0 * 1024.0), dtype_str


def profile_parameters_and_weights(inferencer: Any) -> Dict[str, Any]:
    """Compute exact non-overlapping parameter counts & active weight memory per component."""
    model = inferencer.model
    groups = model.get_stage_parameter_groups()
    trainable_ids = {id(p) for grp in groups.values() for p in grp}

    components: List[Dict[str, Any]] = []
    seen_trainable = set()

    # 1. Trainable Stage-1 adapters (exact non-overlapping buckets)
    stage1_buckets = [
        ("UNet Pixel + Specialist LoRA-MoE", list(model.unet_pix_lora_params), "trainable_stage1"),
        ("UNet Stage-2 Detail LoRA (sem_branch)", list(model.unet_sem_lora_params), "trainable_stage1"),
        (
            "Action-Gated SkipVAE Bridges + Learned Fade",
            list(model.skip_vae.skip_bridge_parameters()) + list(model.skip_vae.skip_fade_parameters()),
            "trainable_stage1",
        ),
        (
            "VAE Decoder LoRA (dec_fid + sem_branch)",
            list(getattr(model.skip_vae, "vae_dec_pix_lora_params", [])) + list(model.skip_vae.vae_sem_lora_params),
            "trainable_stage1",
        ),
        (
            "Action Overlay + Spatial & DINOv2 Modulators",
            list(model.action_overlay.parameters()) + list(model.spatial_mod_params),
            "trainable_stage1",
        ),
        (
            "Radiometric Tone Head + Signal/Velocity Scales",
            list(model.pixel_refiner.pixel_stage_parameters())
            + [model.velocity_scale]
            + [
                p
                for p in (
                    getattr(model, "latent_in_log_scale", None),
                    getattr(model, "latent_in_bias", None),
                )
                if p is not None
            ],
            "trainable_stage1",
        ),
    ]
    # Include any leftover VAE pixel LoRA params if non-zero
    if getattr(model.skip_vae, "vae_pix_lora_params", None):
        stage1_buckets.append(("VAE Pixel LoRA", list(model.skip_vae.vae_pix_lora_params), "trainable_stage1"))

    trainable_stage1_params = 0
    trainable_stage1_mb = 0.0
    for name, plist, kind in stage1_buckets:
        n_p, mb, dt = _count_param_list(plist, seen_trainable)
        if n_p > 0:
            trainable_stage1_params += n_p
            trainable_stage1_mb += mb
            components.append({"name": name, "kind": kind, "params": n_p, "mem_mb": round(mb, 2), "dtype": dt})

    # 2. Frozen backbones (excluding trainable IDs)
    seen_frozen = set(trainable_ids)
    frozen_buckets = [
        ("SD-Turbo UNet (frozen base)", list(model.unet.parameters()), "frozen_backbone"),
        ("SD-Turbo VAE (frozen base)", list(model.skip_vae.parameters()), "frozen_backbone"),
        ("DINOv2-Reg Semantic Encoder (frozen)", list(model.semantic_encoder.parameters()), "frozen_backbone"),
    ]
    frozen_params = 0
    frozen_mb = 0.0
    for name, plist, kind in frozen_buckets:
        n_p, mb, dt = _count_param_list(plist, seen_frozen)
        if n_p > 0:
            frozen_params += n_p
            frozen_mb += mb
            components.append({"name": name, "kind": kind, "params": n_p, "mem_mb": round(mb, 2), "dtype": dt})

    # 3. Optional Stage-2 UNetFeatureCorrector
    trainable_corr_params = 0
    trainable_corr_mb = 0.0
    corr = getattr(inferencer.refiner, "feature_corrector", None)
    if corr is not None:
        seen_corr = set()
        n_c, mb_c, dt_c = _count_param_list(list(corr.parameters()), seen_corr)
        trainable_corr_params = n_c
        trainable_corr_mb = mb_c
        components.append(
            {
                "name": "Stage-2 UNetFeatureCorrector (up_1 + up_2)",
                "kind": "trainable_stage2_corrector",
                "params": n_c,
                "mem_mb": round(mb_c, 2),
                "dtype": dt_c,
            }
        )

    total_params = frozen_params + trainable_stage1_params + trainable_corr_params
    total_trainable = trainable_stage1_params + trainable_corr_params
    active_weight_mem_mb = frozen_mb + trainable_stage1_mb + trainable_corr_mb
    deploy_fp16_adapters_mb = (total_trainable * 2) / (1024.0 * 1024.0)

    return {
        "components": components,
        "total_params": int(total_params),
        "frozen_params": int(frozen_params),
        "trainable_stage1_params": int(trainable_stage1_params),
        "trainable_corrector_params": int(trainable_corr_params),
        "trainable_total_params": int(total_trainable),
        "trainable_pct": round(100.0 * total_trainable / max(1, total_params), 2),
        "active_weight_mem_mb": round(active_weight_mem_mb, 2),
        "deploy_fp16_adapters_mb": round(deploy_fp16_adapters_mb, 2),
    }


def _sync_device(device_type: str) -> None:
    if device_type == "cuda":
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    elif device_type == "xla":
        from utils.xla_utils import xla_sync

        xla_sync()


def _measure_call(
    fn: Callable[[], Any],
    warmup: int,
    repeats: int,
    device_type: str,
) -> Dict[str, float]:
    """Run warmup + timed repeats, capturing latency stats, peak VRAM, and process RAM."""
    import torch

    is_cuda = device_type == "cuda" and torch.cuda.is_available()

    for _ in range(max(0, int(warmup))):
        fn()
        _sync_device(device_type)

    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        vram_base_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    else:
        vram_base_mb = 0.0

    times_ms: List[float] = []
    for _ in range(max(1, int(repeats))):
        _sync_device(device_type)
        t0 = time.perf_counter()
        fn()
        _sync_device(device_type)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    ram = get_process_ram_mb()

    if is_cuda:
        peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        peak_res_mb = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
    else:
        peak_alloc_mb = 0.0
        peak_res_mb = 0.0

    return {
        "mean_ms": round(mean_ms, 2),
        "median_ms": round(float(np.median(arr)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "std_ms": round(float(np.std(arr)), 2),
        "fps": round(1000.0 / max(1e-3, mean_ms), 2),
        "vram_base_mb": round(vram_base_mb, 1),
        "vram_peak_alloc_mb": round(peak_alloc_mb, 1),
        "vram_peak_reserved_mb": round(peak_res_mb, 1),
        "vram_activation_mb": round(max(0.0, peak_alloc_mb - vram_base_mb), 1),
        "ram_rss_mb": ram["rss_mb"],
        "ram_peak_rss_mb": ram["peak_rss_mb"],
    }


def _make_dummy_rgb(w: int, h: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(20, 235, size=(int(h), int(w), 3), dtype=np.uint8)


def profile_resolution_sweep(
    inferencer: Any,
    resolutions: Sequence[Tuple[int, int]],
    tile_size: int,
    tile_overlap: int,
    warmup: int,
    repeats: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    dev_type = inferencer.device.type
    for w, h in resolutions:
        img = _make_dummy_rgb(w, h)
        tiled = bool(tile_size > 0 and (w > tile_size or h > tile_size))
        stats = _measure_call(
            lambda im=img: inferencer.restore(
                image_rgb_u8=im,
                action="all",
                detail_scale=0.65,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
            ),
            warmup=warmup,
            repeats=repeats,
            device_type=dev_type,
        )
        mp = (w * h) / 1e6
        rows.append(
            {
                "resolution": f"{w}x{h}",
                "width": int(w),
                "height": int(h),
                "megapixels": round(mp, 3),
                "tiled": tiled,
                "mp_per_sec": round(mp / max(1e-6, stats["mean_ms"] / 1000.0), 3),
                **stats,
            }
        )
        print(
            f"  [Res {w}x{h}] {stats['mean_ms']:.1f} ms ({stats['fps']:.2f} FPS) | "
            f"Peak VRAM: {stats['vram_peak_alloc_mb']:.0f} MB | RSS: {stats['ram_rss_mb']:.0f} MB",
            flush=True,
        )
    return rows


def profile_mode_comparison(
    inferencer: Any,
    ref_size: int,
    tile_size: int,
    tile_overlap: int,
    warmup: int,
    repeats: int,
) -> List[Dict[str, Any]]:
    import torch
    from utils.semantic_mask import extract_one_click_semantic_mask

    img = _make_dummy_rgb(ref_size, ref_size)
    half_sz = max(64, (ref_size // 2 // 8) * 8)
    img_half = _make_dummy_rgb(half_sz, half_sz)
    dev_type = inferencer.device.type
    has_corr = inferencer.refiner.feature_corrector is not None

    src_t = (
        torch.from_numpy(img.astype(np.float32) / 255.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(inferencer.device)
    )

    modes: List[Tuple[str, str, Callable[[], Any]]] = [
        (
            "Identity Lock (`action='none'`)",
            "Short-circuit zero-action bypass",
            lambda: inferencer.restore(img, action="none", detail_scale=0.65, tile_size=tile_size, tile_overlap=tile_overlap),
        ),
        (
            "Stage-1 Fidelity (`d=0.0`)",
            "1-step SD-Turbo pixel branch only",
            lambda: inferencer.restore(img, action="all", detail_scale=0.0, tile_size=tile_size, tile_overlap=tile_overlap),
        ),
        (
            "Stage-1 Balanced (`d=0.65`, default)",
            "1-step SD-Turbo + Detail LoRA (optimal Pareto)",
            lambda: inferencer.restore(img, action="all", detail_scale=0.65, tile_size=tile_size, tile_overlap=tile_overlap),
        ),
        (
            "Stage-1 Max Detail (`d=1.0`)",
            "1-step SD-Turbo + full Detail LoRA",
            lambda: inferencer.restore(img, action="all", detail_scale=1.0, tile_size=tile_size, tile_overlap=tile_overlap),
        ),
        (
            "1-Click DINOv2 Mask Extraction Only",
            "Cosine similarity + Otsu segmentation",
            lambda: extract_one_click_semantic_mask(
                inferencer.model.semantic_encoder, src_t, point_xy=(ref_size // 2, ref_size // 2)
            ),
        ),
        (
            "Stage-1 + 1-Click Mask Localized Restore",
            "Mask extraction + localized Stage-1 restore",
            lambda: inferencer.restore(
                img,
                action="all",
                bg_action="none",
                point_mask=(ref_size // 2, ref_size // 2),
                detail_scale=0.65,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
            ),
        ),
        (
            f"Stage-1 2x Super-Res ({half_sz} -> {half_sz * 2})",
            "Bicubic pre-upscale + Stage-1 SR",
            lambda: inferencer.restore(
                img_half,
                action="super_resolution=1.0",
                detail_scale=0.65,
                upscale=2,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
            ),
        ),
        (
            "Stage-2 Vanilla (2-step, `pnp=0.0`)",
            "Stage-1 + frozen SD-Turbo 2-step refine",
            lambda: inferencer.restore(
                img,
                action="all",
                detail_scale=0.65,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
                gen_refine_strength=0.50,
                gen_refine_steps=2,
                gen_structure_lock=0.55,
                gen_pnp_lock=0.0,
                gen_corrector_strength=0.0,
            ),
        ),
    ]

    if has_corr:
        modes.extend(
            [
                (
                    "Stage-2 +FeatureCorrector (1-step, `pnp=0.0`)",
                    "Stage-1 + 1-step corrector (fastest S2)",
                    lambda: inferencer.restore(
                        img,
                        action="all",
                        detail_scale=0.65,
                        tile_size=tile_size,
                        tile_overlap=tile_overlap,
                        gen_refine_strength=0.40,
                        gen_refine_steps=1,
                        gen_structure_lock=0.55,
                        gen_pnp_lock=0.0,
                        gen_guidance_scale=0.0,
                        gen_corrector_strength=1.0,
                    ),
                ),
                (
                    "Stage-2 +FeatureCorrector (2-step, `pnp=0.0`, optimal)",
                    "Stage-1 + 2-step corrector (recommended S2)",
                    lambda: inferencer.restore(
                        img,
                        action="all",
                        detail_scale=0.65,
                        tile_size=tile_size,
                        tile_overlap=tile_overlap,
                        gen_refine_strength=0.50,
                        gen_refine_steps=2,
                        gen_structure_lock=0.55,
                        gen_pnp_lock=0.0,
                        gen_guidance_scale=0.35,
                        gen_corrector_strength=1.0,
                    ),
                ),
                (
                    "Stage-2 +FeatureCorrector (2-step, `pnp=0.50`, PnP ablation)",
                    "Shows extra latency cost of redundant PnP pass",
                    lambda: inferencer.restore(
                        img,
                        action="all",
                        detail_scale=0.65,
                        tile_size=tile_size,
                        tile_overlap=tile_overlap,
                        gen_refine_strength=0.50,
                        gen_refine_steps=2,
                        gen_structure_lock=0.55,
                        gen_pnp_lock=0.50,
                        gen_guidance_scale=0.35,
                        gen_corrector_strength=1.0,
                    ),
                ),
            ]
        )

    rows: List[Dict[str, Any]] = []
    for name, note, fn in modes:
        stats = _measure_call(fn, warmup=warmup, repeats=repeats, device_type=dev_type)
        rows.append({"mode": name, "notes": note, "ref_size": int(ref_size), **stats})
        print(
            f"  [Mode] {name:52s} | {stats['mean_ms']:7.1f} ms | Peak VRAM: {stats['vram_peak_alloc_mb']:.0f} MB",
            flush=True,
        )
    return rows


def profile_stage1_submodule_breakdown(
    inferencer: Any,
    ref_size: int,
    warmup: int,
    repeats: int,
) -> Dict[str, Any]:
    """Time each internal Stage-1 sub-module during an actual `inferencer.restore()` call."""
    model = inferencer.model
    dev_type = inferencer.device.type
    img = _make_dummy_rgb(ref_size, ref_size)

    stage_keys = [
        "DINOv2-Reg Semantic Encoder",
        "Action Overlay Conditioning",
        "VAE Encode (+ Skip Capture)",
        "SD-Turbo UNet (1-Step + LoRA-MoE)",
        "SkipVAE Decode (+ Detail LoRA)",
        "Radiometric Tone Head",
    ]
    accum: Dict[str, List[float]] = {k: [] for k in stage_keys}
    active_recording = {"on": False}

    def _wrap_callable(fn, key: str):
        def _wrapped(*args, **kwargs):
            if not active_recording["on"]:
                return fn(*args, **kwargs)
            _sync_device(dev_type)
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            _sync_device(dev_type)
            accum[key].append((time.perf_counter() - t0) * 1000.0)
            return out

        return _wrapped

    orig_sem = model.semantic_encoder.forward
    orig_act = model.action_overlay.forward
    orig_enc = model.skip_vae.encode_with_skips
    orig_unet = model.unet.forward
    orig_dec = model.skip_vae.decode_with_skips
    orig_tone = model.pixel_refiner.forward

    total_ms_runs: List[float] = []
    try:
        model.semantic_encoder.forward = _wrap_callable(orig_sem, stage_keys[0])
        model.action_overlay.forward = _wrap_callable(orig_act, stage_keys[1])
        model.skip_vae.encode_with_skips = _wrap_callable(orig_enc, stage_keys[2])
        model.unet.forward = _wrap_callable(orig_unet, stage_keys[3])
        model.skip_vae.decode_with_skips = _wrap_callable(orig_dec, stage_keys[4])
        model.pixel_refiner.forward = _wrap_callable(orig_tone, stage_keys[5])

        for _ in range(max(0, int(warmup))):
            inferencer.restore(img, action="all", detail_scale=0.65, tile_size=0)
            _sync_device(dev_type)

        active_recording["on"] = True
        for _ in range(max(1, int(repeats))):
            _sync_device(dev_type)
            t0 = time.perf_counter()
            inferencer.restore(img, action="all", detail_scale=0.65, tile_size=0)
            _sync_device(dev_type)
            total_ms_runs.append((time.perf_counter() - t0) * 1000.0)
    finally:
        active_recording["on"] = False
        model.semantic_encoder.forward = orig_sem
        model.action_overlay.forward = orig_act
        model.skip_vae.encode_with_skips = orig_enc
        model.unet.forward = orig_unet
        model.skip_vae.decode_with_skips = orig_dec
        model.pixel_refiner.forward = orig_tone

    total_mean = float(np.mean(total_ms_runs)) if total_ms_runs else 0.0
    stages: List[Dict[str, Any]] = []
    sum_measured = 0.0
    for k in stage_keys:
        vals = accum[k]
        m = float(np.mean(vals)) if vals else 0.0
        sum_measured += m
        stages.append(
            {
                "stage": k,
                "mean_ms": round(m, 2),
                "pct": round(100.0 * m / max(1e-3, total_mean), 1),
            }
        )
    overhead = max(0.0, total_mean - sum_measured)
    stages.append(
        {
            "stage": "Other / Host-Device Transfer & Glue",
            "mean_ms": round(overhead, 2),
            "pct": round(100.0 * overhead / max(1e-3, total_mean), 1),
        }
    )
    return {
        "ref_size": int(ref_size),
        "total_mean_ms": round(total_mean, 2),
        "stages": stages,
    }


# -----------------------------------------------------------------------------
# 3. Hardware Recommendations, Report & Summary Chart
# -----------------------------------------------------------------------------


def derive_hardware_recommendations(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Translate measured VRAM, RAM, disk, and speed into practical deployment tiers."""
    res_rows = summary.get("resolution_sweep") or []
    mode_rows = summary.get("mode_comparison") or []
    storage = summary.get("storage") or {}
    params = summary.get("parameters") or {}

    all_vram_peaks = [
        float(r.get("vram_peak_reserved_mb") or r.get("vram_peak_alloc_mb") or 0.0)
        for r in (res_rows + mode_rows)
    ]
    max_vram_gb = max(all_vram_peaks, default=0.0) / 1024.0
    vram_512_mb = next(
        (float(r.get("vram_peak_reserved_mb") or r.get("vram_peak_alloc_mb") or 0.0) for r in res_rows if r.get("width") == 512),
        max(all_vram_peaks, default=0.0),
    )
    vram_512_gb = vram_512_mb / 1024.0

    def _round_gpu_tier(gb: float) -> str:
        if gb <= 0.0:
            return "4 GB+ VRAM (estimated)"
        for tier in (4, 6, 8, 12, 16, 24):
            if gb * 1.25 <= tier:
                return f"{tier} GB VRAM"
        return f"{int(math.ceil(gb * 1.25))} GB VRAM"

    peak_ram_mb = max(
        [float(r.get("ram_peak_rss_mb") or r.get("ram_rss_mb") or 0.0) for r in (res_rows + mode_rows)]
        + [float((summary.get("steady_state") or {}).get("ram_peak_rss_mb") or 0.0)],
        default=0.0,
    )
    peak_ram_gb = peak_ram_mb / 1024.0
    rec_ram_gb = max(4, int(math.ceil(peak_ram_gb * 1.5))) if peak_ram_gb > 0 else 8

    disk_gb = float(storage.get("total_disk_footprint_gb") or 0.0)
    # Typical SD-Turbo (~3.5 GB) + DINOv2-Reg-Base (~0.35 GB) + checkpoints (~0.2 GB)
    est_cold_disk_gb = max(disk_gb, 4.5)

    return {
        "measured_peak_vram_512_gb": round(vram_512_gb, 2),
        "measured_peak_vram_max_gb": round(max_vram_gb, 2),
        "min_gpu_vram_512": _round_gpu_tier(vram_512_gb),
        "recommended_gpu_vram_full_hd_tiled": _round_gpu_tier(max_vram_gb),
        "measured_peak_host_ram_gb": round(peak_ram_gb, 2),
        "recommended_host_ram_gb": f"{rec_ram_gb} GB RAM",
        "checkpoint_upload_size_mb": round(float(storage.get("total_checkpoints_mb") or 0.0), 1),
        "deploy_fp16_adapters_mb": round(float(params.get("deploy_fp16_adapters_mb") or 0.0), 1),
        "estimated_cold_start_disk_gb": round(est_cold_disk_gb, 2),
    }


def _fmt_params(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K"
    return str(n)


def write_profile_report(report_path: Path, summary: Dict[str, Any]) -> Path:
    hw = summary.get("hardware") or {}
    params = summary.get("parameters") or {}
    storage = summary.get("storage") or {}
    steady = summary.get("steady_state") or {}
    res_rows = summary.get("resolution_sweep") or []
    mode_rows = summary.get("mode_comparison") or []
    breakdown = summary.get("stage1_breakdown") or {}
    recs = summary.get("recommendations") or {}

    lines: List[str] = [
        "# Controllable Image Restoration (V7) — Speed, VRAM, RAM & Storage Profile\n",
        "## 1. Hardware & Runtime Environment\n",
        f"- **Device:** `{hw.get('gpu_name') or hw.get('active_device', 'cpu')}`"
        + (f" (`{hw['gpu_vram_total_gb']} GB VRAM`)" if hw.get("gpu_vram_total_gb") else ""),
        f"- **CPU:** `{hw.get('cpu_model', 'unknown')}` (`{hw.get('cpu_cores', 1)}` cores) | **Host RAM:** `{hw.get('host_ram_total_gb', 0)} GB`",
        f"- **Software:** Python `{hw.get('python')}` | PyTorch `{hw.get('pytorch')}` | CUDA `{hw.get('cuda') or 'N/A'}`",
        f"- **Steady-State After Load:** GPU VRAM Alloc `{steady.get('vram_alloc_mb', 0):.1f} MB` (Reserved `{steady.get('vram_reserved_mb', 0):.1f} MB`) | Host Process RSS `{steady.get('ram_rss_mb', 0):.1f} MB` (Peak `{steady.get('ram_peak_rss_mb', 0):.1f} MB`)\n",
        "## 2. Practical Hardware & Storage Requirements Summary\n",
        "| Resource | Measured | Recommended Deployment Tier |",
        "| :--- | :---: | :---: |",
        f"| **GPU VRAM (512×512)** | `{recs.get('measured_peak_vram_512_gb', 0):.2f} GB` | **{recs.get('min_gpu_vram_512', 'N/A')}** |",
        f"| **GPU VRAM (Up to 1080p Tiled)** | `{recs.get('measured_peak_vram_max_gb', 0):.2f} GB` | **{recs.get('recommended_gpu_vram_full_hd_tiled', 'N/A')}** |",
        f"| **Host System RAM (RSS Peak)** | `{recs.get('measured_peak_host_ram_gb', 0):.2f} GB` | **{recs.get('recommended_host_ram_gb', '8 GB RAM')}** |",
        f"| **Your Trained Checkpoints (Upload)** | `{recs.get('checkpoint_upload_size_mb', 0):.1f} MB` (`FP16 delta ~{recs.get('deploy_fp16_adapters_mb', 0):.1f} MB`) | Free HF Model Repo / Git LFS |",
        f"| **Total Disk (Pretrained Cache + Ckpts)** | `{storage.get('total_disk_footprint_gb', 0):.2f} GB` measured | **~{recs.get('estimated_cold_start_disk_gb', 4.5):.1f} GB** cold-start disk |\n",
    ]

    if params.get("components"):
        lines.append("## 3. Parameter & Active Weight Memory Breakdown\n")
        lines.append(
            f"- **Total Parameters:** `{_fmt_params(params.get('total_params', 0))}` "
            f"(Frozen: `{_fmt_params(params.get('frozen_params', 0))}` | "
            f"Trainable Stage-1: `{_fmt_params(params.get('trainable_stage1_params', 0))}` | "
            f"Stage-2 Corrector: `{_fmt_params(params.get('trainable_corrector_params', 0))}` -> "
            f"**{params.get('trainable_pct', 0):.2f}% trainable**)"
        )
        lines.append(
            f"- **Active Weight Memory in RAM/VRAM:** `{params.get('active_weight_mem_mb', 0):.1f} MB` "
            f"(CLIP Text Encoder precomputed on CPU & freed -> **0 MB GPU VRAM**)\n"
        )
        lines.append("| Component | Role | Parameters | Weight Memory | Dtype |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for comp in params["components"]:
            lines.append(
                f"| {comp['name']} | `{comp['kind']}` | `{_fmt_params(comp['params'])}` | `{comp['mem_mb']:.1f} MB` | `{comp['dtype']}` |"
            )
        lines.append("")

    lines.append("## 4. Disk Storage Footprint\n")
    lines.append("| Artifact / Cache | Size on Disk | Notes |")
    lines.append("| :--- | :---: | :--- |")
    if storage.get("stage1_checkpoint_mb") is not None:
        opt_note = "contains optimizer state" if storage.get("stage1_has_optimizer_state") else "weights-only"
        fp16_note = f" (FP16 adapter delta: ~{storage['stage1_tensors_fp16_mb']:.1f} MB)" if storage.get("stage1_tensors_fp16_mb") else ""
        lines.append(f"| Stage-1 Checkpoint (`model_best.pt`) | `{storage['stage1_checkpoint_mb']:.1f} MB` | {opt_note}{fp16_note} |")
    if storage.get("corrector_checkpoint_mb") is not None:
        fp16_c = f" (FP16 delta: ~{storage['corrector_tensors_fp16_mb']:.1f} MB)" if storage.get("corrector_tensors_fp16_mb") else ""
        lines.append(f"| Stage-2 Feature Corrector (`feature_corrector_best.pt`) | `{storage['corrector_checkpoint_mb']:.1f} MB` | `up_1 + up_2`{fp16_c} |")
    for repo_id, mb in (storage.get("hf_cache_entries_mb") or {}).items():
        lines.append(f"| Pretrained HF Cache (`{repo_id}`) | `{mb:.1f} MB` | Cached once in HF Hub cache |")
    lines.append(f"| **Total Measured Disk Footprint** | **`{storage.get('total_disk_footprint_gb', 0):.2f} GB`** | Checkpoints + detected HF cache |\n")

    if res_rows:
        lines.append("## 5. Resolution Scaling (Stage-1 Balanced `detail_scale=0.65`)\n")
        lines.append("| Resolution | MP | Tiled? | Mean Latency | P95 Latency | Throughput | Peak VRAM (Alloc / Res) | Activation VRAM | Host RSS |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in res_rows:
            lines.append(
                f"| `{r['resolution']}` | `{r['megapixels']:.2f}` | `{'Yes' if r['tiled'] else 'No'}` | "
                f"**`{r['mean_ms']:.1f} ms`** | `{r['p95_ms']:.1f} ms` | `{r['fps']:.2f} FPS` (`{r['mp_per_sec']:.2f} MP/s`) | "
                f"`{r['vram_peak_alloc_mb']:.0f} / {r['vram_peak_reserved_mb']:.0f} MB` | "
                f"`+{r['vram_activation_mb']:.0f} MB` | `{r['ram_rss_mb']:.0f} MB` |"
            )
        lines.append("")

    if mode_rows:
        ref_sz = mode_rows[0].get("ref_size", 512)
        lines.append(f"## 6. Inference Mode Comparison ({ref_sz}×{ref_sz})\n")
        lines.append("| Mode | Mean Latency | P95 | FPS | Peak VRAM (Alloc) | Notes |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :--- |")
        for r in mode_rows:
            lines.append(
                f"| {r['mode']} | **`{r['mean_ms']:.1f} ms`** | `{r['p95_ms']:.1f} ms` | `{r['fps']:.2f}` | "
                f"`{r['vram_peak_alloc_mb']:.0f} MB` | {r['notes']} |"
            )
        lines.append("")

    if breakdown.get("stages"):
        lines.append(f"## 7. Stage-1 Internal Sub-Module Breakdown ({breakdown.get('ref_size', 512)}×{breakdown.get('ref_size', 512)}, Total `{breakdown.get('total_mean_ms', 0):.1f} ms`)\n")
        lines.append("| Sub-Module | Mean Time (ms) | Share of Stage-1 (%) |")
        lines.append("| :--- | :---: | :---: |")
        for st in breakdown["stages"]:
            lines.append(f"| {st['stage']} | `{st['mean_ms']:.2f} ms` | `{st['pct']:.1f}%` |")
        lines.append("")

    if summary.get("cpu_probe"):
        cp = summary["cpu_probe"]
        lines.append("## 8. Optional CPU Fallback Latency\n")
        lines.append(
            f"- **Stage-1 ({cp.get('resolution')}, CPU):** `{cp.get('mean_ms', 0):.1f} ms` "
            f"(`{cp.get('mean_ms', 0) / 1000.0:.2f} s/img`) | Host RSS `{cp.get('ram_rss_mb', 0):.0f} MB`\n"
        )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def plot_profile_charts(summary: Dict[str, Any], out_path: Path) -> Optional[Path]:
    """Render a clean 2-panel summary figure (Resolution Scaling + Stage-1 Sub-Module Breakdown)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    res_rows = summary.get("resolution_sweep") or []
    stages = (summary.get("stage1_breakdown") or {}).get("stages") or []
    if not res_rows and not stages:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: Latency & Peak VRAM vs Resolution
    ax1 = axes[0]
    if res_rows:
        labels = [r["resolution"] for r in res_rows]
        x = np.arange(len(labels))
        lat_ms = [float(r["mean_ms"]) for r in res_rows]
        vram_gb = [float(r.get("vram_peak_alloc_mb", 0.0)) / 1024.0 for r in res_rows]

        bars = ax1.bar(x, lat_ms, width=0.55, color="#2563eb", alpha=0.88, label="Latency (ms)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
        ax1.set_ylabel("Latency (ms)", color="#1d4ed8", fontsize=10)
        ax1.set_title("Stage-1 Resolution Scaling (Latency & Peak VRAM)", fontsize=11, fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        for b, val in zip(bars, lat_ms):
            ax1.text(b.get_x() + b.get_width() / 2.0, val, f"{val:.0f}ms", ha="center", va="bottom", fontsize=8)

        if any(v > 0.01 for v in vram_gb):
            ax1b = ax1.twinx()
            ax1b.plot(x, vram_gb, color="#dc2626", marker="o", linewidth=2.2, label="Peak VRAM (GB)")
            ax1b.set_ylabel("Peak VRAM Alloc (GB)", color="#dc2626", fontsize=10)
            ax1b.set_ylim(0, max(vram_gb) * 1.28)
    else:
        ax1.axis("off")

    # Panel 2: Stage-1 Sub-Module Breakdown
    ax2 = axes[1]
    if stages:
        st_labels = [s["stage"] for s in stages][::-1]
        st_ms = [float(s["mean_ms"]) for s in stages][::-1]
        st_pct = [float(s["pct"]) for s in stages][::-1]
        y = np.arange(len(st_labels))
        colors = ["#0ea5e9", "#6366f1", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#64748b"]
        bar_cols = [colors[i % len(colors)] for i in range(len(st_labels))]
        bars2 = ax2.barh(y, st_ms, color=bar_cols, alpha=0.88)
        ax2.set_yticks(y)
        ax2.set_yticklabels(st_labels, fontsize=8.5)
        ax2.set_xlabel("Mean Time (ms)", fontsize=10)
        ax2.set_title("Stage-1 Internal Latency Breakdown", fontsize=11, fontweight="bold")
        ax2.grid(axis="x", linestyle="--", alpha=0.35)
        max_ms = max(st_ms) if st_ms else 1.0
        ax2.set_xlim(0, max_ms * 1.32)
        for b, ms_v, pct_v in zip(bars2, st_ms, st_pct):
            ax2.text(ms_v + max_ms * 0.02, b.get_y() + b.get_height() / 2.0, f"{ms_v:.1f}ms ({pct_v:.0f}%)", va="center", fontsize=8)
    else:
        ax2.axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


# -----------------------------------------------------------------------------
# 4. Main Orchestrator & CLI
# -----------------------------------------------------------------------------


def run_profile(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = Config()
    if args.backbone:
        cfg.GENERATOR_BACKBONE = args.backbone
    if args.vision_encoder:
        cfg.SEMANTIC_ENCODER_TYPE = args.vision_encoder
    if args.mock:
        cfg.GENERATOR_BACKBONE = "mock_tiny"
        cfg.SEMANTIC_ENCODER_TYPE = "mock_tiny"

    hw_info = get_system_hardware_info(args.device)
    backbone_repo = cfg.GENERATOR_REPO_MAP.get(cfg.GENERATOR_BACKBONE, "stabilityai/sd-turbo")
    dinov2_repo = cfg.DINOV2_REG_MODEL_ID

    import torch
    from inference import ControllableInferencer

    ram_before = get_process_ram_mb()
    t_load0 = time.perf_counter()
    inferencer = ControllableInferencer(
        checkpoint_path=args.model,
        config=cfg,
        device=args.device,
        feature_corrector_path=args.feature_corrector,
    )
    load_sec = time.perf_counter() - t_load0
    cfg = inferencer.config

    is_cuda = inferencer.device.type == "cuda" and torch.cuda.is_available()
    ram_after = get_process_ram_mb()
    steady_state = {
        "model_load_sec": round(load_sec, 2),
        "ram_before_load_mb": ram_before["rss_mb"],
        "ram_rss_mb": ram_after["rss_mb"],
        "ram_peak_rss_mb": ram_after["peak_rss_mb"],
        "vram_alloc_mb": round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 1) if is_cuda else 0.0,
        "vram_reserved_mb": round(torch.cuda.memory_reserved() / (1024.0 * 1024.0), 1) if is_cuda else 0.0,
    }

    print(
        f"\n[Profile] Loaded on {inferencer.device} in {load_sec:.1f}s | "
        f"VRAM Alloc: {steady_state['vram_alloc_mb']:.0f} MB | Host RSS: {steady_state['ram_rss_mb']:.0f} MB",
        flush=True,
    )

    params_info = profile_parameters_and_weights(inferencer)
    storage_info = measure_file_and_cache_storage(
        model_path=args.model,
        corrector_path=args.feature_corrector,
        backbone_repo_id=backbone_repo,
        dinov2_repo_id=dinov2_repo,
    )

    warmup = 1 if args.debug else int(args.warmup)
    repeats = 2 if args.debug else int(args.repeats)
    ref_size = 128 if args.debug else int(args.ref_size)
    resolutions = [(128, 128), (256, 256)] if args.debug else parse_resolutions(args.resolutions)

    print("\n[1/3] Running Resolution Scaling Sweep...", flush=True)
    res_rows = profile_resolution_sweep(
        inferencer, resolutions, args.tile_size, args.tile_overlap, warmup=warmup, repeats=repeats
    )

    print(f"\n[2/3] Running Mode Comparison at {ref_size}x{ref_size}...", flush=True)
    mode_rows = profile_mode_comparison(
        inferencer, ref_size, args.tile_size, args.tile_overlap, warmup=warmup, repeats=repeats
    )

    print(f"\n[3/3] Running Stage-1 Sub-Module Breakdown at {ref_size}x{ref_size}...", flush=True)
    breakdown = profile_stage1_submodule_breakdown(inferencer, ref_size, warmup=warmup, repeats=repeats)

    cpu_probe = None
    if args.profile_cpu and inferencer.device.type != "cpu":
        print(f"\n[Optional] Running CPU Fallback Probe at {ref_size}x{ref_size}...", flush=True)
        cpu_inf = ControllableInferencer(
            checkpoint_path=args.model,
            config=cfg,
            device="cpu",
            feature_corrector_path=None,
        )
        cpu_img = _make_dummy_rgb(ref_size, ref_size)
        cpu_stats = _measure_call(
            lambda: cpu_inf.restore(cpu_img, action="all", detail_scale=0.65, tile_size=args.tile_size),
            warmup=1,
            repeats=2,
            device_type="cpu",
        )
        cpu_probe = {"resolution": f"{ref_size}x{ref_size}", **cpu_stats}
        del cpu_inf
        gc.collect()

    summary: Dict[str, Any] = {
        "hardware": hw_info,
        "steady_state": steady_state,
        "parameters": params_info,
        "storage": storage_info,
        "resolution_sweep": res_rows,
        "mode_comparison": mode_rows,
        "stage1_breakdown": breakdown,
        "cpu_probe": cpu_probe,
    }
    summary["recommendations"] = derive_hardware_recommendations(summary)

    json_path = out_dir / "profile_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_path = write_profile_report(out_dir / "PROFILE_REPORT.md", summary)
    chart_path = None if args.no_plots else plot_profile_charts(summary, out_dir / "profile_charts.png")

    print(f"\n{'=' * 72}", flush=True)
    print("✓ Model Profiling Complete!", flush=True)
    print(f"  - Report : {report_path}", flush=True)
    print(f"  - JSON   : {json_path}", flush=True)
    if chart_path:
        print(f"  - Chart  : {chart_path}", flush=True)
    print(f"{'=' * 72}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Profile Speed, Peak GPU VRAM, System RAM, Parameters & Disk Storage (V7)"
    )
    parser.add_argument("--model", type=str, default=None, help="Path to Stage-1 model_best.pt")
    parser.add_argument("--feature-corrector", type=str, default=None, help="Optional UNetFeatureCorrector .pt")
    parser.add_argument("--backbone", type=str, default=None, help="Optional generator backbone override")
    parser.add_argument("--vision-encoder", type=str, default=None, help="Optional vision encoder override")

    parser.add_argument(
        "--resolutions",
        type=str,
        default="256,512,768,1024,1920x1080",
        help="Comma-separated resolutions (e.g. '256,512,768,1024,1920x1080')",
    )
    parser.add_argument("--ref-size", type=int, default=512, help="Reference square size for mode & breakdown sweeps (default: 512)")
    parser.add_argument("--tile-size", type=int, default=512, help="Seamless tile size (default: 512)")
    parser.add_argument("--tile-overlap", type=int, default=96, help="Tile overlap in px (default: 96)")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations per benchmark cell (default: 2)")
    parser.add_argument("--repeats", type=int, default=5, help="Timed repeats per benchmark cell (default: 5)")
    parser.add_argument("--device", type=str, default="cuda", help="Device ('cuda' or 'cpu', default: 'cuda')")
    parser.add_argument("--profile-cpu", action="store_true", help="Also run a slow CPU fallback timing probe")
    parser.add_argument("--no-plots", action="store_true", help="Skip saving profile_charts.png")
    parser.add_argument("--output-dir", type=str, default="./outputs/profile", help="Output directory")
    parser.add_argument("--debug", action="store_true", help="Fast tiny run (128/256px, 2 repeats)")
    parser.add_argument("--mock", action="store_true", help="Use offline mock_tiny backbones")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_profile(args)


if __name__ == "__main__":
    main()
