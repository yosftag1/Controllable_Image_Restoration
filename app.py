"""Interactive Gradio Web UI for Controllable Pretrained Image Restoration (SD-Turbo).

Run locally, on Hugging Face Spaces (ZeroGPU / GPU / CPU), or in Kaggle / Colab:
    !pip install -q gradio
    %run app.py --model ./checkpoints/model_best.pt
"""

import argparse
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import List, Optional, Tuple

# ZeroGPU Golden Rule: `import spaces` MUST run before `import torch` or any CUDA module.
try:
    import spaces
except ImportError:
    spaces = None

if "/kaggle/working/Controllable_Image_Restoration" not in sys.path:
    sys.path.insert(0, "/kaggle/working/Controllable_Image_Restoration")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np

try:
    import gradio as gr
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Gradio is required for app.py. Install it with:\n"
        "    pip install -q gradio\n"
        "and then re-run app.py."
    ) from exc

import torch

from config import Config
from data.selective_dataset import SelectiveDegradationPipeline
from inference import ControllableInferencer
from utils.calibration_profiles import (
    SEVERITY_CHOICES,
    get_case_choices,
    get_default_detail_pct,
    get_problem_choices,
    resolve_simple_controls,
)
from utils.image_benchmark import compute_psnr_u8, compute_ssim_u8

_INFER_LOCK = threading.Lock()

# (key, label, plain-English description, min_val, max_val, default_val)
SLIDER_SPECS: List[Tuple[str, str, str, float, float, float]] = [
    (
        "denoise",
        "Noise & Grain Removal",
        "0.0 = keep natural film/ISO grain  |  1.0 = remove sensor noise & color speckles",
        0.0,
        1.0,
        1.0,
    ),
    (
        "deartifact",
        "JPEG & Banding Cleanup",
        "0.0 = leave untouched  |  1.0 = remove blocky compression, halo ringing & sky banding",
        0.0,
        1.0,
        1.0,
    ),
    (
        "deblur_motion",
        "Motion Blur Removal",
        "0.0 = keep intentional motion blur  |  1.0 = sharpen camera shake & movement streaks",
        0.0,
        1.0,
        1.0,
    ),
    (
        "super_resolution",
        "Sharpness & Super-Resolution",
        "0.0 = keep original softness  |  1.0 = recover fine detail from blurry or low-res photos",
        0.0,
        1.0,
        1.0,
    ),
    (
        "dehaze",
        "Haze & Fog Removal",
        "0.0 = preserve atmospheric mist  |  1.0 = clear haze and restore depth & contrast",
        0.0,
        1.0,
        1.0,
    ),
    (
        "exposure",
        "Exposure (Darken  ↔  Keep  ↔  Brighten)",
        "-1.0 = darken bright highlights  |  0.0 = keep original lighting  |  +1.0 = brighten dark shadows",
        -1.0,
        1.0,
        0.0,
    ),
    (
        "warmth",
        "White Balance (Cooler  ↔  Keep  ↔  Warmer)",
        "-1.0 = remove yellow/amber cast  |  0.0 = keep original color  |  +1.0 = remove cold blue cast",
        -1.0,
        1.0,
        0.0,
    ),
]

# Order matches SLIDER_SPECS: [denoise, deartifact, deblur_motion, super_resolution, dehaze, exposure, warmth]
RESTORE_PRESETS = {
    "Clean All Artifacts (Keep Original Lighting & Color)": [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
    "No Changes (Identity Lock Test)": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "Sharpen & Super-Resolution Only": [0.0, 0.3, 0.0, 1.0, 0.0, 0.0, 0.0],
    "Noisy Motion Blur Fix (Denoise + Deblur)": [1.0, 0.3, 1.0, 0.0, 0.0, 0.0, 0.0],
    "Night Action Shot (Denoise + Brighten, Keep Motion Blur)": [1.0, 0.4, 0.0, 0.0, 0.0, 0.65, 0.0],
    "Compressed Web Photo (DeJPEG + Sharpen)": [0.4, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    "Hazy & Washed-Out Photo (Dehaze + Darken + Sharpen)": [0.2, 0.6, 0.0, 1.0, 1.0, -0.55, 0.0],
    "Text & Signage Safe (Gentle Cleanup)": [0.4, 0.5, 0.0, 0.4, 0.0, 0.0, 0.0],
    "Warm Golden-Hour Color Grade Only": [0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.50],
}

SYNTH_RECIPES = {
    "Custom Sliders": None,
    "Dark Noisy Motion Blur (Dark -0.65 + Noise + Camera Shake)": {
        "denoise": 0.75,
        "deartifact": 0.0,
        "deblur_motion": 0.72,
        "super_resolution": 0.0,
        "dehaze": 0.0,
        "exposure": -0.65,
        "warmth": 0.0,
    },
    "Low-Res & Compressed (Softness + Heavy JPEG)": {
        "denoise": 0.0,
        "deartifact": 0.70,
        "deblur_motion": 0.0,
        "super_resolution": 0.80,
        "dehaze": 0.0,
        "exposure": 0.0,
        "warmth": 0.0,
    },
    "Hazy, Banded & Warm Cast": {
        "denoise": 0.0,
        "deartifact": 0.60,
        "deblur_motion": 0.0,
        "super_resolution": 0.55,
        "dehaze": 0.65,
        "exposure": 0.0,
        "warmth": 0.55,
    },
    "Compressed Noisy Web Photo (Low-Res + JPEG + Noise + Cool Cast)": {
        "denoise": 0.45,
        "deartifact": 0.80,
        "deblur_motion": 0.0,
        "super_resolution": 0.75,
        "dehaze": 0.0,
        "exposure": 0.0,
        "warmth": -0.45,
    },
}

# Curated demo examples in `assets/examples/`
CURATED_EXAMPLE_CONFIGS = {
    "01_tiger_web_torture.png": (
        "Tiger · Heavy Web Compression",
        [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.45],
    ),
    "02_cathedral_hazy_lowres.png": (
        "Cathedral · Hazy + Low-Res",
        [0.0, 0.6, 0.0, 1.0, 1.0, 0.0, -0.55],
    ),
    "03_building_night_handheld.png": (
        "Night Building · Dark + Noise + Shake",
        [1.0, 0.3, 1.0, 0.0, 0.0, 0.65, 0.0],
    ),
    "04_hide_real_people_blur.png": (
        "Street · Real Camera Motion Blur",
        [0.2, 0.2, 1.0, 0.5, 0.0, 0.0, 0.0],
    ),
    "05_realblur_lowlight_storefront.png": (
        "Storefront · Low-Light Signage",
        [0.3, 0.2, 1.0, 0.4, 0.0, 0.0, 0.0],
    ),
    "06_fox_lowres_sr.png": (
        "Fox Fur · Low-Res Super-Resolution",
        [0.0, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0],
    ),
    "07_sky_jpeg_banding.png": (
        "Sky · Heavy JPEG & Banding",
        [0.0, 1.0, 0.0, 0.4, 0.0, 0.0, 0.0],
    ),
}

SIMPLE_EXAMPLE_CONFIGS = {
    "01_tiger_web_torture.png": ("Tiger · Heavy Web Compression", "wildlife_fur", "auto_clean", "heavy", 0.0, 0.45),
    "02_cathedral_hazy_lowres.png": ("Cathedral · Hazy + Low-Res", "nature_landscape", "dehaze_clear", "medium", 0.0, -0.55),
    "03_building_night_handheld.png": ("Night Building · Dark + Shake", "night_lowlight", "motion_deblur", "heavy", 0.65, 0.0),
    "04_hide_real_people_blur.png": ("Street · Real Motion Blur", "portraits", "motion_deblur", "medium", 0.0, 0.0),
    "05_realblur_lowlight_storefront.png": ("Storefront · Low-Light Signage", "text_signage", "motion_deblur", "medium", 0.0, 0.0),
    "06_fox_lowres_sr.png": ("Fox Fur · Super-Resolution", "wildlife_fur", "auto_clean", "medium", 0.0, 0.0),
    "07_sky_jpeg_banding.png": ("Sky · Heavy JPEG & Banding", "nature_landscape", "auto_clean", "medium", 0.0, 0.0),
}

QUICK_GUIDE_MD = """
### Which Tab Should I Use?
- **1. Quick Restore (Guided):** Start here. Pick your **Scene Type**, **Problem**, and **Severity** — the app automatically applies human-calibrated safety caps so text stays readable and faces stay natural.
- **2. Custom Sliders (Full Control):** Directly control each individual fix (`0.0` = keep untouched, `1.0` = full removal), adjust exposure & warmth, or upscale **2× / 4×**.
- **3. Test Lab (Degrade & Recover):** Upload any clean photo, add synthetic noise/blur/JPEG/lighting shifts, and verify exact **PSNR / SSIM** recovery live.

### What Do the Main Controls Do?
- **5 Restoration Sliders (`0.0 → 1.0`):** Independent switches for Noise, Compression/Banding, Motion Blur, Sharpness/Super-Res, and Haze. Setting a slider to `0.0` leaves that aspect untouched (e.g. remove noise at `1.0` while keeping artistic motion blur at `0.0`).
- **Exposure & White Balance (`-1.0 ↔ +1.0`):** Bidirectional tone controls. `0.0` preserves original lighting and color; negative values darken or cool down; positive values brighten or warm up.
- **Detail Level (`detail_scale`, `0.0 → 1.0`):** Balances strict pixel faithfulness (`0.0`, safest for tiny text/faces) against crisp reconstructed texture (`0.65–1.0`).
- **Internal Supersampling (`1.5×` / `2.0×`):** Temporarily processes the photo at higher resolution and downscales back to original size, giving small letters, eyes, and fur more pixels so fine details stay sharp (slightly slower).
- **4× Change Heatmap:** Highlights exactly where pixels changed — **black = untouched**, **bright = edited**.
"""


def _in_ipython_kernel() -> bool:
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is None:
            return False
        return "IPKernelApp" in getattr(ip, "config", {}) or ip.__class__.__name__ == "ZMQInteractiveShell"
    except Exception:
        return False


def _is_cloud_notebook() -> bool:
    return (
        os.path.exists("/kaggle")
        or "KAGGLE_KERNEL_RUN_TYPE" in os.environ
        or "COLAB_GPU" in os.environ
        or "COLAB_RELEASE_TAG" in os.environ
    )


def _is_hf_space() -> bool:
    return bool(os.environ.get("SPACE_ID"))


def _is_zerogpu() -> bool:
    return bool(spaces is not None and os.environ.get("SPACES_ZERO_GPU"))


def _gpu_decorator(duration: int = 60):
    """Apply `@spaces.GPU(duration=...)` on Hugging Face ZeroGPU, or pass through elsewhere."""
    if _is_zerogpu():
        return spaces.GPU(duration=duration)
    return lambda fn: fn


def resolve_hub_checkpoints(
    checkpoint_path: Optional[str] = None,
    feature_corrector_path: Optional[str] = None,
    hf_repo_id: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve Stage-1 & optional FeatureCorrector checkpoints from args, env vars, or HF Hub."""
    resolved_ckpt = checkpoint_path or os.environ.get("MODEL_PATH") or None
    resolved_corr = feature_corrector_path or os.environ.get("FEATURE_CORRECTOR_PATH") or None
    repo_id = (hf_repo_id or os.environ.get("HF_REPO_ID") or "").strip()

    if repo_id and (not resolved_ckpt or not resolved_corr):
        try:
            from huggingface_hub import hf_hub_download

            token = os.environ.get("HF_TOKEN") or None
            if not resolved_ckpt:
                model_fname = os.environ.get("HF_MODEL_FILENAME", "model_best.pt").strip()
                print(f"[HF Hub] Downloading Stage-1 checkpoint '{model_fname}' from '{repo_id}'...", flush=True)
                resolved_ckpt = hf_hub_download(repo_id=repo_id, filename=model_fname, token=token)
            if not resolved_corr:
                corr_fname = os.environ.get("HF_CORRECTOR_FILENAME", "feature_corrector_best.pt").strip()
                if corr_fname:
                    try:
                        print(
                            f"[HF Hub] Downloading optional FeatureCorrector '{corr_fname}' from '{repo_id}'...",
                            flush=True,
                        )
                        resolved_corr = hf_hub_download(repo_id=repo_id, filename=corr_fname, token=token)
                    except Exception as exc:
                        print(f"[HF Hub] Optional FeatureCorrector '{corr_fname}' not found ({exc}); skipping.", flush=True)
        except Exception as exc:
            print(f"[HF Hub] Checkpoint download from '{repo_id}' failed ({exc}); falling back to local discovery.", flush=True)

    return resolved_ckpt, resolved_corr


def _discover_example_images() -> List[str]:
    """Find curated clickable demo images in `assets/examples/` or `examples/`."""
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    found: List[str] = []
    for rel in (Path(PROJECT_ROOT) / "assets" / "examples", Path(PROJECT_ROOT) / "examples"):
        if rel.is_dir():
            for p in sorted(rel.iterdir()):
                if p.is_file() and p.suffix.lower() in exts:
                    found.append(str(p))
    return found


def discover_checkpoints(explicit_path: Optional[str] = None) -> List[str]:
    """Locate `.pt` checkpoints across local folders, `/kaggle/working`, and `/kaggle/input`."""
    candidates: List[Path] = []
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            candidates.append(p.resolve())

    search_roots = [
        Path(PROJECT_ROOT) / "checkpoints",
        Path.cwd() / "checkpoints",
        Path("/kaggle/working/checkpoints"),
        Path("/kaggle/working/Controllable_Image_Restoration/checkpoints"),
    ]
    for root in search_roots:
        if root.is_dir():
            candidates.extend(sorted(root.glob("*.pt")))

    for extra_root in (Path("/kaggle/working"), Path("/kaggle/input")):
        if extra_root.is_dir():
            try:
                for pt in extra_root.rglob("*.pt"):
                    candidates.append(pt.resolve())
            except OSError:
                pass

    seen = set()
    unique: List[Path] = []
    for p in candidates:
        key = str(p)
        if key not in seen and p.is_file():
            seen.add(key)
            unique.append(p)

    priority = {
        "model_best.pt": 0,
        "model_best_pixel.pt": 1,
        "model_latest.pt": 2,
    }
    unique.sort(key=lambda p: (priority.get(p.name, 10), p.name))
    return [str(p) for p in unique]


def _format_sliders_to_action_spec(slider_vals: List[float]) -> str:
    parts = []
    for (deg_key, _, _, _, _, _), val in zip(SLIDER_SPECS, slider_vals):
        parts.append(f"{deg_key}={float(val):.3f}")
    return ",".join(parts)


def _ensure_rgb_u8(img: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if img is None:
        return None
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _make_side_by_side(before_u8: np.ndarray, after_u8: np.ndarray) -> np.ndarray:
    h, w = before_u8.shape[:2]
    sep = np.full((h, 4, 3), 240, dtype=np.uint8)
    canvas = np.concatenate([before_u8, sep, after_u8], axis=1)
    cv2.putText(canvas, "Input", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 220, 120), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Restored", (w + 16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (120, 255, 160), 2, cv2.LINE_AA)
    return canvas


def _make_diff_heatmap(before_u8: np.ndarray, after_u8: np.ndarray, amp: float = 4.0) -> np.ndarray:
    diff = np.abs(after_u8.astype(np.float32) - before_u8.astype(np.float32)).mean(axis=2)
    scaled = np.clip(np.round(diff * amp), 0.0, 255.0).astype(np.uint8)
    bgr_heat = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr_heat, cv2.COLOR_BGR2RGB)


def _save_temp_png(rgb_u8: np.ndarray, prefix: str = "restored") -> str:
    out_dir = Path(tempfile.gettempdir()) / "controllable_restoration_gradio"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time() * 1000)
    out_path = out_dir / f"{prefix}_{ts}.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))
    return str(out_path)


def _build_res_aware_noise_unit(h: int, w: int, seed: int) -> np.ndarray:
    """Resolution-aware ISP sensor grain (1x-2x correlated) that stays visible on high-res photos
    while remaining inside the denoiser's trained Bayer-ISP grain scale."""
    rng = np.random.default_rng(int(seed))
    fine_rgb = rng.standard_normal((h, w, 3)).astype(np.float32)
    fine_luma = rng.standard_normal((h, w, 1)).astype(np.float32)
    fine = np.float32(0.82) * fine_rgb + np.float32(0.35) * fine_luma
    fine /= np.float32(max(1e-4, float(fine.std())))
    max_side = max(h, w)
    if max_side <= 640:
        return fine
    # Cap correlation scale at 2.0x to match the model's trained Bayer-ISP grain distribution
    g_scale = min(2.0, float(max_side) / 640.0)
    ch = max(8, int(round(h / g_scale)))
    cw = max(8, int(round(w / g_scale)))
    c_rgb = rng.standard_normal((ch, cw, 3)).astype(np.float32)
    c_luma = rng.standard_normal((ch, cw, 1)).astype(np.float32)
    coarse = cv2.resize(
        np.float32(0.75) * c_rgb + np.float32(0.45) * c_luma,
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    coarse /= np.float32(max(1e-4, float(coarse.std())))
    comb = np.float32(0.78) * coarse + np.float32(0.28) * fine
    comb /= np.float32(max(1e-4, float(comb.std())))
    return comb


def _apply_space_size_cap(rgb: np.ndarray, up_factor: int, ss_scale: float) -> Tuple[np.ndarray, int, str]:
    """Keep ZeroGPU outputs within HF Space memory/latency bounds while preserving native resolution."""
    note = ""
    if not _is_hf_space():
        return rgb, up_factor, note
    max_out_side = int(os.environ.get("HF_SPACE_MAX_OUTPUT_SIDE", "2560") or 2560)
    cur_max = max(rgb.shape[:2])
    eff_scale = float(up_factor) * float(ss_scale)
    if max_out_side > 0 and up_factor == 4 and cur_max * 4 > max_out_side and cur_max * 2 <= max_out_side:
        up_factor = 2
        eff_scale = float(up_factor) * float(ss_scale)
        note = f" *(capped to 2× to stay within Space {max_out_side}px limit)*"
    if max_out_side > 0 and cur_max * eff_scale > max_out_side:
        max_in_side = max(256, int(max_out_side / max(1.0, eff_scale)))
        scale = float(max_in_side) / float(cur_max)
        nw = max(64, int(round(rgb.shape[1] * scale)))
        nh = max(64, int(round(rgb.shape[0] * scale)))
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        note += f" *(input resized to {nw}×{nh} for Space {max_out_side}px limit)*"
    return rgb, up_factor, note


def _format_ckpt_banner(inferencer: ControllableInferencer) -> str:
    ckpt_name = Path(inferencer.checkpoint_path).name if inferencer.checkpoint_path else "Untrained Base Weights"
    stage = inferencer.ckpt_stage or "N/A"
    ep = f"Epoch {inferencer.ckpt_epoch}" if inferencer.ckpt_epoch is not None else "Epoch N/A"
    psnr = (
        f"{float(inferencer.ckpt_best_psnr):.2f} dB"
        if isinstance(inferencer.ckpt_best_psnr, (int, float)) and inferencer.ckpt_best_psnr > 0
        else "N/A"
    )
    dev_str = str(inferencer.device)
    if _is_zerogpu():
        dev_str = "Hugging Face ZeroGPU"
    elif inferencer.device.type == "cuda" and torch.cuda.is_available():
        dev_str = f"{torch.cuda.get_device_name(inferencer.device)} ({inferencer.device})"
    corr_str = (
        "Loaded"
        if getattr(inferencer, "refiner", None) is not None and inferencer.refiner.feature_corrector is not None
        else "Not loaded"
    )
    banner = (
        f"**Model:** `{ckpt_name}` (`{stage}`, {ep}, Val PSNR `{psnr}`) &nbsp;|&nbsp; "
        f"**Stage-2 Corrector:** `{corr_str}` &nbsp;|&nbsp; "
        f"**Device:** `{dev_str}`"
    )
    if _is_hf_space() and not inferencer.checkpoint_path:
        banner += (
            "\n\n> **Space Setup Notice:** No trained checkpoint is loaded yet. "
            "Set `HF_REPO_ID=<your-username>/<model-repo>` in **Space Settings → Variables** to auto-load `model_best.pt`."
        )
    return banner


def build_gradio_app(
    inferencer: ControllableInferencer,
    discovered_ckpts: List[str],
):
    has_image_slider = hasattr(gr, "ImageSlider")
    is_hf_space = _is_hf_space()
    example_imgs = _discover_example_images()
    synth_pipeline = SelectiveDegradationPipeline(inferencer.config)

    dropdown_kwargs = {
        "choices": discovered_ckpts,
        "value": inferencer.checkpoint_path
        if inferencer.checkpoint_path in discovered_ckpts
        else (discovered_ckpts[0] if discovered_ckpts else None),
        "label": "Checkpoint (.pt path)",
        "scale": 4,
    }
    try:
        ckpt_probe = gr.Dropdown(allow_custom_value=True, **dropdown_kwargs)
        del ckpt_probe
        dropdown_kwargs["allow_custom_value"] = True
    except TypeError:
        pass

    default_tile_px = int(getattr(inferencer.config, "INFERENCE_TILE_SIZE", 512) or 512)
    if _is_zerogpu():
        default_tile_px = max(default_tile_px, 768)
    elif inferencer.device.type == "cuda" and torch.cuda.is_available():
        try:
            if torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) >= 12.0:
                default_tile_px = max(default_tile_px, 768)
        except Exception:
            pass

    default_det = (
        0.0
        if inferencer.ckpt_stage in ("pixel_stage", "fidelity_stage")
        else float(inferencer.config.DEFAULT_DETAIL_SCALE)
    )

    with gr.Blocks(title="Controllable Image Restoration Studio") as demo:
        gr.Markdown(
            "## Controllable Image Restoration Studio\n"
            "Selectively fix **noise, JPEG artifacts, motion blur, softness, and haze**, adjust **exposure & white balance**, "
            "or upscale **2× / 4×** with calibrated, grounded 1-step diffusion restoration.\n\n"
            "[Interactive Project Page & Benchmarks](https://yosftag1.github.io/Controllable_Image_Restoration/) &nbsp;·&nbsp; "
            "[GitHub Repository](https://github.com/yosftag1/Controllable_Image_Restoration)"
        )

        status_md = gr.Markdown(_format_ckpt_banner(inferencer))

        with gr.Accordion("Guide: How This App Works & What Every Control Does", open=False):
            gr.Markdown(QUICK_GUIDE_MD)

        with gr.Accordion(
            "Local Only: Switch Checkpoint (.pt)",
            open=not bool(inferencer.checkpoint_path),
            visible=not is_hf_space,
        ):
            with gr.Row():
                ckpt_dropdown = gr.Dropdown(**dropdown_kwargs)
                refresh_btn = gr.Button("Scan", scale=1)
                load_ckpt_btn = gr.Button("Load", variant="secondary", scale=1)

        clean_ref_state = gr.State(value=None)

        with gr.Tabs() as main_tabs:
            # =========================================================================
            # TAB 1: Quick Restore (Guided)
            # =========================================================================
            with gr.TabItem("1. Quick Restore (Guided)", id="tab_simple"):
                with gr.Row():
                    with gr.Column(scale=5):
                        simple_input = gr.Image(
                            type="numpy",
                            label="1. Upload Photo",
                        )
                        simple_examples_slot = gr.Column()

                        gr.Markdown("#### 2. Describe Your Photo")
                        with gr.Row():
                            simple_case_dd = gr.Dropdown(
                                choices=get_case_choices(),
                                value="general",
                                label="Scene Type",
                                info="Chooses safe sharpness limits (e.g. protects tiny letters on Text, keeps natural skin on Portraits)",
                                scale=3,
                            )
                            simple_problem_dd = gr.Dropdown(
                                choices=get_problem_choices(),
                                value="auto_clean",
                                label="Main Problem to Fix",
                                info="Selects which restoration sliders to activate",
                                scale=3,
                            )

                        simple_severity_radio = gr.Radio(
                            choices=SEVERITY_CHOICES,
                            value="medium",
                            label="Damage Severity",
                            info="Mild = gentle touch-up | Moderate = everyday fix | Heavy = stronger recovery",
                        )

                        gr.Markdown("#### 3. Tune Finish")
                        with gr.Row():
                            simple_detail_slider = gr.Slider(
                                minimum=0,
                                maximum=100,
                                value=get_default_detail_pct("general", "auto_clean", "medium"),
                                step=5,
                                label="Crispness / Detail (% of safe limit)",
                                info="0% = safest & smoothest | 100% = maximum safe crispness for this scene",
                                scale=3,
                            )
                            simple_strength_slider = gr.Slider(
                                minimum=0,
                                maximum=100,
                                value=100,
                                step=5,
                                label="Overall Cleanup Strength (%)",
                                info="100% = full cleanup | lower values blend gently with the original",
                                scale=2,
                            )

                        with gr.Accordion("Optional: Lighting, Warmth & Fast Preview Mode", open=False):
                            with gr.Row():
                                simple_exp_slider = gr.Slider(
                                    minimum=-1.0,
                                    maximum=1.0,
                                    value=0.0,
                                    step=0.05,
                                    label="Exposure (Darken ↔ Brighten)",
                                    info="-1.0 = darker | 0.0 = keep original | +1.0 = brighter",
                                )
                                simple_warm_slider = gr.Slider(
                                    minimum=-1.0,
                                    maximum=1.0,
                                    value=0.0,
                                    step=0.05,
                                    label="White Balance (Cooler ↔ Warmer)",
                                    info="-1.0 = cooler | 0.0 = keep original | +1.0 = warmer",
                                )
                            simple_fast_chk = gr.Checkbox(
                                value=False,
                                label="Fast Preview Mode (~0.7s, skips high-res internal supersampling)",
                                info="Great for quick checks; turn off for best fine-detail quality",
                            )

                        init_simple_cfg = resolve_simple_controls(
                            "general",
                            "auto_clean",
                            "medium",
                            detail_pct=get_default_detail_pct("general", "auto_clean", "medium"),
                            strength_pct=100.0,
                            exposure=0.0,
                            warmth=0.0,
                            fast_mode=False,
                            has_feature_corrector=(inferencer.refiner.feature_corrector is not None),
                        )
                        simple_profile_md = gr.Markdown(init_simple_cfg["summary_md"])

                        with gr.Row():
                            simple_restore_btn = gr.Button("Restore Image", variant="primary", scale=3)
                            send_to_expert_btn = gr.Button("Fine-Tune in Custom Sliders →", variant="secondary", scale=2)

                        if example_imgs:
                            s_rows = []
                            s_labels = []
                            for p in example_imgs:
                                fname = Path(p).name
                                lbl, ck, pk, sev, ex_v, wm_v = SIMPLE_EXAMPLE_CONFIGS.get(
                                    fname,
                                    (Path(p).stem.replace("_", " ").title(), "general", "auto_clean", "medium", 0.0, 0.0),
                                )
                                s_rows.append([p, ck, pk, sev, ex_v, wm_v])
                                s_labels.append(lbl)
                            with simple_examples_slot:
                                try:
                                    gr.Examples(
                                        examples=s_rows,
                                        inputs=[
                                            simple_input,
                                            simple_case_dd,
                                            simple_problem_dd,
                                            simple_severity_radio,
                                            simple_exp_slider,
                                            simple_warm_slider,
                                        ],
                                        example_labels=s_labels,
                                        cache_examples=False,
                                        label="Try a Sample Photo (Auto-Fills Recommended Settings)",
                                    )
                                except TypeError:
                                    gr.Examples(
                                        examples=s_rows,
                                        inputs=[
                                            simple_input,
                                            simple_case_dd,
                                            simple_problem_dd,
                                            simple_severity_radio,
                                            simple_exp_slider,
                                            simple_warm_slider,
                                        ],
                                        cache_examples=False,
                                        label="Try a Sample Photo (Auto-Fills Recommended Settings)",
                                    )

                    with gr.Column(scale=6):
                        if has_image_slider:
                            simple_compare_view = gr.ImageSlider(
                                type="numpy",
                                label="Before / After Comparison (Drag the divider)",
                            )
                        else:
                            simple_compare_view = gr.Image(
                                type="numpy",
                                label="Before | After Comparison",
                                interactive=False,
                            )
                        simple_metrics_md = gr.Markdown("*Upload a photo (or pick a sample) and click **Restore Image**.*")
                        with gr.Tabs():
                            with gr.TabItem("Restored Image"):
                                simple_restored_out = gr.Image(
                                    type="numpy",
                                    label="Restored Output",
                                    interactive=False,
                                )
                            with gr.TabItem("Change Map (4× Heatmap)"):
                                simple_heatmap_out = gr.Image(
                                    type="numpy",
                                    label="Where Pixels Changed (Black = untouched, Bright = restored)",
                                    interactive=False,
                                )
                        simple_download_png = gr.File(label="Download Full-Resolution PNG")

            # =========================================================================
            # TAB 2: Custom Sliders (Full Control)
            # =========================================================================
            with gr.TabItem("2. Custom Sliders (Full Control)", id="tab_restore"):
                with gr.Row():
                    with gr.Column(scale=5):
                        input_image = gr.Image(
                            type="numpy",
                            label="Input Photo",
                        )
                        examples_slot = gr.Column()

                        with gr.Row():
                            preset_dropdown = gr.Dropdown(
                                choices=list(RESTORE_PRESETS.keys()),
                                value="Clean All Artifacts (Keep Original Lighting & Color)",
                                label="Starting Preset",
                                info="Quickly loads a common slider combination",
                                scale=3,
                            )
                            restore_btn = gr.Button("Restore Image", variant="primary", scale=2)

                        gr.Markdown("#### 1. Artifact Cleanup (`0.0` = Leave Untouched · `1.0` = Full Fix)")
                        slider_controls = []
                        for row_slice in ((0, 2), (2, 4), (4, 5)):
                            with gr.Row():
                                for _, label_txt, info_txt, lo_v, hi_v, def_v in SLIDER_SPECS[row_slice[0] : row_slice[1]]:
                                    slider_controls.append(
                                        gr.Slider(
                                            minimum=lo_v,
                                            maximum=hi_v,
                                            value=def_v,
                                            step=0.05,
                                            label=label_txt,
                                            info=info_txt,
                                        )
                                    )

                        gr.Markdown("#### 2. Lighting & White Balance (`0.0` = Keep Original)")
                        with gr.Row():
                            for _, label_txt, info_txt, lo_v, hi_v, def_v in SLIDER_SPECS[5:7]:
                                slider_controls.append(
                                    gr.Slider(
                                        minimum=lo_v,
                                        maximum=hi_v,
                                        value=def_v,
                                        step=0.05,
                                        label=label_txt,
                                        info=info_txt,
                                    )
                                )

                        examples_comp = None
                        if example_imgs:
                            ex_rows = []
                            ex_labels = []
                            for p in example_imgs:
                                fname = Path(p).name
                                lbl, vals = CURATED_EXAMPLE_CONFIGS.get(
                                    fname,
                                    (Path(p).stem.replace("_", " ").title(), [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]),
                                )
                                ex_rows.append([p, *vals])
                                ex_labels.append(lbl)
                            with examples_slot:
                                try:
                                    examples_comp = gr.Examples(
                                        examples=ex_rows,
                                        inputs=[input_image, *slider_controls],
                                        example_labels=ex_labels,
                                        cache_examples=False,
                                        label="Try a Sample Photo (Auto-Fills Recommended Sliders)",
                                    )
                                except TypeError:
                                    examples_comp = gr.Examples(
                                        examples=ex_rows,
                                        inputs=[input_image, *slider_controls],
                                        cache_examples=False,
                                        label="Try a Sample Photo (Auto-Fills Recommended Sliders)",
                                    )

                        gr.Markdown("#### 3. Detail & Output Size")
                        with gr.Row():
                            detail_slider = gr.Slider(
                                minimum=0.0,
                                maximum=1.0,
                                value=default_det,
                                step=0.05,
                                label="Detail Level (detail_scale)",
                                info="0.0 = strictly faithful (safest for tiny text) | 0.65 = natural crispness | 1.0 = max detail",
                                scale=3,
                            )
                            upscale_radio = gr.Radio(
                                choices=[("1× (Same Size)", 1), ("2× Upscale", 2), ("4× Upscale", 4)],
                                value=1,
                                label="Output Size",
                                info="2× / 4× super-resolves into a larger output image",
                                scale=2,
                            )

                        with gr.Accordion("Quality, Text-Safety & Large-Image Options", open=False):
                            with gr.Row():
                                supersample_scale_radio = gr.Radio(
                                    choices=[("1.0× (Native / Fast)", 1.0), ("1.5× (Crisp)", 1.5), ("2.0× (Text & Faces)", 2.0)],
                                    value=1.0,
                                    label="Internal Supersampling",
                                    info="Processes at higher resolution then downscales back — keeps small text & eyes sharp (~2–4× slower)",
                                    scale=3,
                                )
                                pre_denoise_1x_chk = gr.Checkbox(
                                    value=False,
                                    label="Pre-Denoise at 1× First",
                                    info="Removes 1px ISO grain before supersampling so noise isn't magnified",
                                    scale=2,
                                )
                            with gr.Row():
                                skip_preserve_slider = gr.Slider(
                                    minimum=0.0,
                                    maximum=1.0,
                                    value=0.0,
                                    step=0.05,
                                    label="Text Stroke Anchor (Skip Preservation)",
                                    info="0.0 = default | 0.4–0.6 = preserves original crisp strokes on tiny text",
                                )
                                unsharp_slider = gr.Slider(
                                    minimum=0.0,
                                    maximum=1.0,
                                    value=0.0,
                                    step=0.05,
                                    label="Subtle Edge Polish (Unsharp)",
                                    info="Light halo-safe sharpening without inventing texture (pairs well with Detail = 0.0)",
                                )
                            tile_slider = gr.Slider(
                                minimum=0,
                                maximum=1024,
                                value=default_tile_px,
                                step=64,
                                label="Tiling Size for Large Photos (px)",
                                info="Splits high-res images into overlapping tiles to save GPU memory (768 recommended; 0 = disable tiling)",
                            )

                        with gr.Accordion("Optional: Generative Texture Refinement (Stage-2)", open=False):
                            gr.Markdown(
                                "Runs a second lightweight diffusion pass to add organic micro-texture (**best for wildlife fur & foliage**). "
                                "Leave **OFF** for text, architecture, portraits, and fastest speed."
                            )
                            gen_refine_chk = gr.Checkbox(
                                value=False,
                                label="Enable Generative Texture Refinement",
                            )
                            with gr.Group(visible=False) as gen_refine_group:
                                with gr.Row():
                                    gen_strength_slider = gr.Slider(
                                        minimum=0.05,
                                        maximum=0.65,
                                        value=0.20,
                                        step=0.05,
                                        label="Refinement Strength",
                                        info="0.15–0.25 = subtle natural texture | 0.35+ = stronger re-texturing",
                                        scale=3,
                                    )
                                    gen_lock_slider = gr.Slider(
                                        minimum=0.0,
                                        maximum=1.0,
                                        value=float(getattr(inferencer.config, "DEFAULT_GEN_STRUCTURE_LOCK", 0.80)),
                                        step=0.05,
                                        label="Structure & Color Lock",
                                        info="Higher values keep colors and shapes strictly anchored to Stage-1",
                                        scale=3,
                                    )
                                    gen_seed_num = gr.Number(
                                        value=42,
                                        precision=0,
                                        label="Seed",
                                        scale=1,
                                    )
                                gen_prompt_box = gr.Textbox(
                                    value="",
                                    label="Optional Subject Hint",
                                    placeholder="Leave blank for automatic quality prompt, or describe texture (e.g. sharp tiger fur)",
                                )

                    with gr.Column(scale=6):
                        if has_image_slider:
                            compare_view = gr.ImageSlider(
                                type="numpy",
                                label="Before / After Comparison (Drag the divider)",
                            )
                        else:
                            compare_view = gr.Image(
                                type="numpy",
                                label="Before | After Comparison",
                                interactive=False,
                            )

                        metrics_md = gr.Markdown("*Upload a photo (or pick a sample) and click **Restore Image**.*")

                        with gr.Tabs():
                            with gr.TabItem("Restored Image"):
                                restored_out = gr.Image(
                                    type="numpy",
                                    label="Restored Output",
                                    interactive=False,
                                )
                            with gr.TabItem("Change Map (4× Heatmap)"):
                                diff_heatmap_out = gr.Image(
                                    type="numpy",
                                    label="Where Pixels Changed (Black = untouched, Bright = restored)",
                                    interactive=False,
                                )

                        download_png = gr.File(label="Download Full-Resolution PNG")

            # =========================================================================
            # TAB 3: Test Lab (Synthesize Degradations & Measure PSNR / SSIM)
            # =========================================================================
            with gr.TabItem("3. Test Lab (Degrade & Recover)", id="tab_synth"):
                gr.Markdown(
                    "Test controllability objectively: upload any **clean, sharp photo**, inject controlled degradations, "
                    "and send it to **Tab 2 (Custom Sliders)** with the exact inverse recovery sliders pre-filled to measure live **PSNR & SSIM** gains."
                )
                with gr.Row():
                    with gr.Column(scale=5):
                        clean_upload = gr.Image(type="numpy", label="Clean Reference Photo")
                        with gr.Row():
                            synth_recipe_dd = gr.Dropdown(
                                choices=list(SYNTH_RECIPES.keys()),
                                value="Dark Noisy Motion Blur (Dark -0.65 + Noise + Camera Shake)",
                                label="Degradation Recipe",
                                scale=3,
                            )
                            synth_max_side_dd = gr.Dropdown(
                                choices=[
                                    ("512 px", 512),
                                    ("768 px", 768),
                                    ("1024 px (Default)", 1024),
                                    ("1536 px", 1536),
                                    ("Original", 0),
                                ],
                                value=1024,
                                label="Test Resolution",
                                scale=2,
                            )
                            synth_seed_num = gr.Number(value=42, precision=0, label="Seed", scale=1)

                        synth_sliders = []
                        default_recipe = SYNTH_RECIPES["Dark Noisy Motion Blur (Dark -0.65 + Noise + Camera Shake)"]
                        for row_slice in ((0, 2), (2, 4), (4, 5), (5, 7)):
                            with gr.Row():
                                for deg_key, label_txt, _, lo_v, hi_v, _ in SLIDER_SPECS[row_slice[0] : row_slice[1]]:
                                    synth_sliders.append(
                                        gr.Slider(
                                            minimum=lo_v,
                                            maximum=hi_v,
                                            value=float(default_recipe.get(deg_key, 0.0)),
                                            step=0.05,
                                            label=f"Add {label_txt}",
                                        )
                                    )

                        with gr.Row():
                            synth_btn = gr.Button("1. Generate Degraded Photo", variant="secondary")
                            send_to_restore_btn = gr.Button(
                                "2. Send to Custom Sliders (Pre-Fill Exact Fix)", variant="primary"
                            )

                    with gr.Column(scale=6):
                        synth_preview = gr.Image(
                            type="numpy", label="Degraded Test Photo", interactive=False
                        )
                        synth_info_md = gr.Markdown("*Upload a clean photo and click **1. Generate Degraded Photo**.*")

        # -------------------------------------------------------------------------
        # Event Callbacks
        # -------------------------------------------------------------------------
        def _on_refresh_checkpoints():
            found = discover_checkpoints()
            val = inferencer.checkpoint_path if inferencer.checkpoint_path in found else (found[0] if found else None)
            return gr.update(choices=found, value=val)

        def _on_load_checkpoint(ckpt_path: str):
            if not ckpt_path or not str(ckpt_path).strip():
                raise gr.Error("Please select or enter a valid .pt checkpoint path.")
            ckpt_path = str(ckpt_path).strip()
            if not os.path.isfile(ckpt_path):
                raise gr.Error(f"Checkpoint file not found: {ckpt_path}")
            with _INFER_LOCK:
                info = inferencer.switch_checkpoint(ckpt_path)
            new_det = (
                0.0
                if info.get("stage") in ("pixel_stage", "fidelity_stage")
                else float(inferencer.config.DEFAULT_DETAIL_SCALE)
            )
            return _format_ckpt_banner(inferencer), gr.update(value=new_det)

        refresh_btn.click(_on_refresh_checkpoints, outputs=[ckpt_dropdown])
        load_ckpt_btn.click(_on_load_checkpoint, inputs=[ckpt_dropdown], outputs=[status_md, detail_slider])

        gen_refine_chk.change(
            lambda on: gr.update(visible=bool(on)),
            inputs=[gen_refine_chk],
            outputs=[gen_refine_group],
        )

        def _on_preset_change(preset_name: str):
            vals = RESTORE_PRESETS.get(preset_name)
            if vals is None:
                return [gr.update() for _ in SLIDER_SPECS]
            return [gr.update(value=v) for v in vals]

        preset_dropdown.change(_on_preset_change, inputs=[preset_dropdown], outputs=slider_controls)

        def _on_new_user_upload(_img_np):
            return None

        input_image.upload(_on_new_user_upload, inputs=[input_image], outputs=[clean_ref_state])
        input_image.clear(_on_new_user_upload, inputs=[input_image], outputs=[clean_ref_state])
        if examples_comp is not None and hasattr(examples_comp, "dataset"):
            examples_comp.dataset.click(lambda: None, outputs=[clean_ref_state])

        @_gpu_decorator(duration=60)
        def _run_restore(
            img_np: Optional[np.ndarray],
            clean_gt_np: Optional[np.ndarray],
            d_scale: float,
            up_val: int,
            supersample_scale_val: float,
            pre_denoise_1x_on: bool,
            skip_preserve_val: float,
            unsharp_val: float,
            gen_refine_on: bool,
            gen_strength_val: float,
            gen_lock_val: float,
            gen_seed_val: float,
            gen_prompt_txt: str,
            tile_val: int,
            *slider_vals,
        ):
            rgb = _ensure_rgb_u8(img_np)
            if rgb is None:
                raise gr.Error("Please upload an input photo first!")

            if _is_zerogpu():
                with _INFER_LOCK:
                    inferencer.ensure_device("cuda")

            up_factor = max(1, int(up_val or 1))
            ss_scale = float(supersample_scale_val or 1.0)
            rgb, up_factor, space_cap_note = _apply_space_size_cap(rgb, up_factor, ss_scale)

            fg_spec = _format_sliders_to_action_spec(list(slider_vals))
            gen_str = float(gen_strength_val) if bool(gen_refine_on) else 0.0
            eff_corr = 0.85 if (gen_str > 1e-4 and inferencer.refiner.feature_corrector is not None) else 0.0
            t0 = time.perf_counter()
            with _INFER_LOCK:
                restored_u8, _, _ = inferencer.restore(
                    image_rgb_u8=rgb,
                    action=fg_spec,
                    steps=1,
                    fidelity_scale=1.0,
                    detail_scale=float(d_scale),
                    tile_size=int(tile_val),
                    upscale=up_factor,
                    gen_refine_strength=gen_str,
                    gen_prompt=str(gen_prompt_txt or ""),
                    gen_structure_lock=float(gen_lock_val),
                    gen_refine_steps=1,
                    gen_seed=int(gen_seed_val or 42),
                    gen_guidance_scale=0.25,
                    gen_adaptive_strength=True,
                    gen_pnp_lock=0.0,
                    gen_corrector_strength=eff_corr,
                    gen_corrector_schedule="constant",
                    gen_sampler="ddim",
                    gen_skip_vae_strength=0.35 if gen_str > 1e-4 else 0.0,
                    gen_skip_vae_edge_mask=True,
                    step_mode="legacy",
                    skip_preserve=float(skip_preserve_val or 0.0),
                    supersample_2x=bool(ss_scale >= 1.99),
                    unsharp_amount=float(unsharp_val or 0.0),
                    supersample_scale=ss_scale,
                    pre_denoise_1x=bool(pre_denoise_1x_on),
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            ref_rgb = (
                cv2.resize(rgb, (restored_u8.shape[1], restored_u8.shape[0]), interpolation=cv2.INTER_CUBIC)
                if restored_u8.shape[:2] != rgb.shape[:2]
                else rgb
            )
            diff_abs = np.abs(restored_u8.astype(np.float32) - ref_rgb.astype(np.float32))
            heatmap_u8 = _make_diff_heatmap(ref_rgb, restored_u8, amp=4.0)
            png_path = _save_temp_png(restored_u8, prefix="restored")

            h, w = restored_u8.shape[:2]
            extras = []
            if ss_scale > 1.01:
                extras.append(f"{ss_scale:.1f}× supersample")
            if bool(pre_denoise_1x_on) and ss_scale > 1.01:
                extras.append("1× pre-denoise")
            if float(skip_preserve_val or 0.0) > 1e-4:
                extras.append(f"text anchor={float(skip_preserve_val):.2f}")
            if float(unsharp_val or 0.0) > 1e-4:
                extras.append(f"unsharp={float(unsharp_val):.2f}")
            if gen_str > 1e-4:
                extras.append(f"Stage-2={gen_str:.2f}")

            summary_parts = [
                f"**Size:** `{w}×{h}`" + (f" (`{up_factor}×`)" if up_factor > 1 else "") + space_cap_note,
                f"**Time:** `{elapsed_ms:.0f} ms`",
                f"**Detail:** `{float(d_scale):.2f}`",
                *(["**Options:** `" + ", ".join(extras) + "`"] if extras else []),
                f"**Avg Change:** `{float(diff_abs.mean()):.2f} / 255`",
            ]
            if clean_gt_np is not None and clean_gt_np.shape == restored_u8.shape:
                in_psnr = compute_psnr_u8(ref_rgb, clean_gt_np)
                out_psnr = compute_psnr_u8(restored_u8, clean_gt_np)
                in_ssim = compute_ssim_u8(ref_rgb, clean_gt_np)
                out_ssim = compute_ssim_u8(restored_u8, clean_gt_np)
                summary_parts.append(
                    f"**vs Clean Reference:** PSNR `{in_psnr:.2f} → {out_psnr:.2f} dB ({out_psnr - in_psnr:+.2f} dB)` · "
                    f"SSIM `{in_ssim:.3f} → {out_ssim:.3f}`"
                )

            comp_payload = (ref_rgb, restored_u8) if has_image_slider else _make_side_by_side(ref_rgb, restored_u8)
            return (
                comp_payload,
                restored_u8,
                heatmap_u8,
                png_path,
                " &nbsp;|&nbsp; ".join(summary_parts),
            )

        restore_btn.click(
            _run_restore,
            inputs=[
                input_image,
                clean_ref_state,
                detail_slider,
                upscale_radio,
                supersample_scale_radio,
                pre_denoise_1x_chk,
                skip_preserve_slider,
                unsharp_slider,
                gen_refine_chk,
                gen_strength_slider,
                gen_lock_slider,
                gen_seed_num,
                gen_prompt_box,
                tile_slider,
                *slider_controls,
            ],
            outputs=[
                compare_view,
                restored_out,
                diff_heatmap_out,
                download_png,
                metrics_md,
            ],
        )

        # ── Tab 1 Callbacks: Quick Restore (Guided) ──
        def _on_simple_case_or_sev_change(case_k, prob_k, sev_k, str_pct, exp_v, warm_v, fast_on):
            def_pct = get_default_detail_pct(case_k, prob_k, sev_k)
            cfg_res = resolve_simple_controls(
                case_k,
                prob_k,
                sev_k,
                detail_pct=def_pct,
                strength_pct=str_pct,
                exposure=exp_v,
                warmth=warm_v,
                fast_mode=fast_on,
                has_feature_corrector=(inferencer.refiner.feature_corrector is not None),
            )
            return gr.update(value=def_pct), cfg_res["summary_md"]

        def _on_simple_summary_refresh(case_k, prob_k, sev_k, det_pct, str_pct, exp_v, warm_v, fast_on):
            cfg_res = resolve_simple_controls(
                case_k,
                prob_k,
                sev_k,
                detail_pct=det_pct,
                strength_pct=str_pct,
                exposure=exp_v,
                warmth=warm_v,
                fast_mode=fast_on,
                has_feature_corrector=(inferencer.refiner.feature_corrector is not None),
            )
            return cfg_res["summary_md"]

        for trig in (simple_case_dd, simple_problem_dd, simple_severity_radio):
            trig.change(
                _on_simple_case_or_sev_change,
                inputs=[
                    simple_case_dd,
                    simple_problem_dd,
                    simple_severity_radio,
                    simple_strength_slider,
                    simple_exp_slider,
                    simple_warm_slider,
                    simple_fast_chk,
                ],
                outputs=[simple_detail_slider, simple_profile_md],
            )
        for trig in (simple_detail_slider, simple_strength_slider, simple_exp_slider, simple_warm_slider, simple_fast_chk):
            trig.change(
                _on_simple_summary_refresh,
                inputs=[
                    simple_case_dd,
                    simple_problem_dd,
                    simple_severity_radio,
                    simple_detail_slider,
                    simple_strength_slider,
                    simple_exp_slider,
                    simple_warm_slider,
                    simple_fast_chk,
                ],
                outputs=[simple_profile_md],
            )

        @_gpu_decorator(duration=60)
        def _run_simple_restore(
            img_np: Optional[np.ndarray],
            case_k: str,
            prob_k: str,
            sev_k: str,
            det_pct: float,
            str_pct: float,
            exp_v: float,
            warm_v: float,
            fast_on: bool,
        ):
            rgb = _ensure_rgb_u8(img_np)
            if rgb is None:
                raise gr.Error("Please upload an input photo first!")
            if _is_zerogpu():
                with _INFER_LOCK:
                    inferencer.ensure_device("cuda")

            cfg_res = resolve_simple_controls(
                case_key=case_k,
                problem_key=prob_k,
                severity=sev_k,
                detail_pct=det_pct,
                strength_pct=str_pct,
                exposure=exp_v,
                warmth=warm_v,
                fast_mode=bool(fast_on),
                has_feature_corrector=(inferencer.refiner.feature_corrector is not None),
                input_max_side=max(rgb.shape[:2]),
            )

            up_factor = int(cfg_res["upscale"])
            ss_scale = float(cfg_res["supersample_scale"])
            rgb, up_factor, space_cap_note = _apply_space_size_cap(rgb, up_factor, ss_scale)

            t0 = time.perf_counter()
            with _INFER_LOCK:
                restored_u8, _, _ = inferencer.restore(
                    image_rgb_u8=rgb,
                    action=cfg_res["action_spec"],
                    steps=int(cfg_res["steps"]),
                    fidelity_scale=1.0,
                    detail_scale=float(cfg_res["detail_scale"]),
                    upscale=up_factor,
                    gen_refine_strength=float(cfg_res["gen_refine_strength"]),
                    gen_structure_lock=float(cfg_res["gen_structure_lock"]),
                    gen_refine_steps=int(cfg_res["gen_refine_steps"]),
                    gen_corrector_strength=float(cfg_res["gen_corrector_strength"]),
                    gen_sampler=str(cfg_res.get("gen_sampler", "ddim")),
                    gen_skip_vae_strength=float(cfg_res.get("gen_skip_vae_strength", 0.0)),
                    gen_skip_vae_edge_mask=bool(cfg_res.get("gen_skip_vae_edge_mask", True)),
                    step_mode=str(cfg_res["step_mode"]),
                    skip_preserve=float(cfg_res["skip_preserve"]),
                    supersample_2x=bool(cfg_res["supersample_2x"]),
                    unsharp_amount=float(cfg_res["unsharp_amount"]),
                    supersample_scale=ss_scale,
                    pre_denoise_1x=bool(cfg_res["pre_denoise_1x"]),
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            ref_rgb = (
                cv2.resize(rgb, (restored_u8.shape[1], restored_u8.shape[0]), interpolation=cv2.INTER_CUBIC)
                if restored_u8.shape[:2] != rgb.shape[:2]
                else rgb
            )
            diff_abs = np.abs(restored_u8.astype(np.float32) - ref_rgb.astype(np.float32))
            heatmap_u8 = _make_diff_heatmap(ref_rgb, restored_u8, amp=4.0)
            png_path = _save_temp_png(restored_u8, prefix="restored_guided")
            h, w = restored_u8.shape[:2]
            metrics_txt = (
                f"**Size:** `{w}×{h}`{space_cap_note} &nbsp;|&nbsp; "
                f"**Time:** `{elapsed_ms:.0f} ms` &nbsp;|&nbsp; "
                f"**Avg Change:** `{float(diff_abs.mean()):.2f} / 255`"
            )
            comp_payload = (ref_rgb, restored_u8) if has_image_slider else _make_side_by_side(ref_rgb, restored_u8)
            return (
                comp_payload,
                restored_u8,
                heatmap_u8,
                png_path,
                metrics_txt,
                cfg_res["summary_md"],
            )

        simple_restore_btn.click(
            _run_simple_restore,
            inputs=[
                simple_input,
                simple_case_dd,
                simple_problem_dd,
                simple_severity_radio,
                simple_detail_slider,
                simple_strength_slider,
                simple_exp_slider,
                simple_warm_slider,
                simple_fast_chk,
            ],
            outputs=[
                simple_compare_view,
                simple_restored_out,
                simple_heatmap_out,
                simple_download_png,
                simple_metrics_md,
                simple_profile_md,
            ],
        )

        def _send_simple_to_expert(img_np, case_k, prob_k, sev_k, det_pct, str_pct, exp_v, warm_v, fast_on):
            cfg_res = resolve_simple_controls(
                case_k,
                prob_k,
                sev_k,
                detail_pct=det_pct,
                strength_pct=str_pct,
                exposure=exp_v,
                warmth=warm_v,
                fast_mode=bool(fast_on),
                has_feature_corrector=(inferencer.refiner.feature_corrector is not None),
            )
            s2_on = cfg_res["gen_refine_strength"] > 1e-4
            ss_val = float(cfg_res["supersample_scale"])
            ss_choice = 2.0 if ss_val >= 1.75 else (1.5 if ss_val >= 1.25 else 1.0)
            return (
                img_np,
                gr.update(selected="tab_restore"),
                gr.update(value=cfg_res["detail_scale"]),
                gr.update(value=cfg_res["upscale"]),
                gr.update(value=ss_choice),
                gr.update(value=cfg_res["pre_denoise_1x"]),
                gr.update(value=cfg_res["skip_preserve"]),
                gr.update(value=cfg_res["unsharp_amount"]),
                gr.update(value=s2_on),
                gr.update(value=cfg_res["gen_refine_strength"] if s2_on else 0.20),
                gr.update(value=cfg_res["gen_structure_lock"]),
                *[gr.update(value=v) for v in cfg_res["sliders_7"]],
            )

        send_to_expert_btn.click(
            _send_simple_to_expert,
            inputs=[
                simple_input,
                simple_case_dd,
                simple_problem_dd,
                simple_severity_radio,
                simple_detail_slider,
                simple_strength_slider,
                simple_exp_slider,
                simple_warm_slider,
                simple_fast_chk,
            ],
            outputs=[
                input_image,
                main_tabs,
                detail_slider,
                upscale_radio,
                supersample_scale_radio,
                pre_denoise_1x_chk,
                skip_preserve_slider,
                unsharp_slider,
                gen_refine_chk,
                gen_strength_slider,
                gen_lock_slider,
                *slider_controls,
            ],
        )

        # ── Tab 3 Callbacks: Test Lab (Degrade & Recover) ──
        def _on_synth_recipe(recipe_name: str):
            rec = SYNTH_RECIPES.get(recipe_name)
            if rec is None:
                return [gr.update() for _ in SLIDER_SPECS]
            return [gr.update(value=float(rec.get(k, 0.0))) for k, _, _, _, _, _ in SLIDER_SPECS]

        synth_recipe_dd.change(_on_synth_recipe, inputs=[synth_recipe_dd], outputs=synth_sliders)

        def _synthesize_degraded(
            clean_np: Optional[np.ndarray],
            max_side_val: int,
            seed_val: float,
            *sev_vals,
        ):
            clean_rgb = _ensure_rgb_u8(clean_np)
            if clean_rgb is None:
                raise gr.Error("Upload a clean photo first!")
            orig_h, orig_w = clean_rgb.shape[:2]
            max_side = int(max_side_val or 0)
            resize_note = ""
            if max_side > 0 and max(orig_h, orig_w) > max_side:
                sc = float(max_side) / float(max(orig_h, orig_w))
                nw = max(64, int(round(orig_w * sc)))
                nh = max(64, int(round(orig_h * sc)))
                clean_rgb = cv2.resize(clean_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
                resize_note = f" *(resized from {orig_w}×{orig_h} so noise/blur/JPEG scale cleanly)*"
            h, w = clean_rgb.shape[:2]
            rng = np.random.default_rng(int(seed_val or 42))
            params = synth_pipeline.sample_params(h, w, rng=rng)
            # Pre-populate resolution-aware ISP grain so high-res test images look realistically noisy
            params._noise_cache = _build_res_aware_noise_unit(h, w, params.noise_seed)
            state_vec = np.array([float(v) for v in sev_vals], dtype=np.float32)
            deg_u8 = synth_pipeline.render_with_params(clean_rgb, state_vec, params)
            in_psnr = compute_psnr_u8(deg_u8, clean_rgb)
            in_ssim = compute_ssim_u8(deg_u8, clean_rgb)
            info = (
                f"**Degraded Test Photo:** `{w}×{h}`{resize_note} &nbsp;|&nbsp; "
                f"**Degraded PSNR:** `{in_psnr:.2f} dB` &nbsp;|&nbsp; **SSIM:** `{in_ssim:.3f}`\n\n"
                f"Click **2. Send to Custom Sliders** to auto-fill exact recovery sliders and measure restoration gain!"
            )
            return deg_u8, clean_rgb, info

        synth_btn.click(
            _synthesize_degraded,
            inputs=[clean_upload, synth_max_side_dd, synth_seed_num, *synth_sliders],
            outputs=[synth_preview, clean_ref_state, synth_info_md],
        )

        def _send_synth_to_tab2(deg_np: Optional[np.ndarray], clean_ref_np: Optional[np.ndarray], *sev_vals):
            deg_rgb = _ensure_rgb_u8(deg_np)
            if deg_rgb is None:
                raise gr.Error("Click '1. Generate Degraded Photo' first!")
            clean_rgb = _ensure_rgb_u8(clean_ref_np)
            state_vec = np.array([float(v) for v in sev_vals], dtype=np.float32)
            full_act = synth_pipeline.compute_full_restore_action(state_vec)
            suggested = [round(float(x) * 20.0) / 20.0 for x in full_act.tolist()]
            if all(abs(v) < 1e-4 for v in suggested):
                suggested = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
            return (
                deg_rgb,
                clean_rgb,
                gr.update(selected="tab_restore"),
                *[gr.update(value=v) for v in suggested],
            )

        send_to_restore_btn.click(
            _send_synth_to_tab2,
            inputs=[synth_preview, clean_ref_state, *synth_sliders],
            outputs=[
                input_image,
                clean_ref_state,
                main_tabs,
                *slider_controls,
            ],
        )

    return demo


def launch_app(
    checkpoint_path: Optional[str] = None,
    share: Optional[bool] = None,
    port: Optional[int] = None,
    mock: bool = False,
    block: Optional[bool] = None,
    feature_corrector_path: Optional[str] = None,
    hf_repo_id: Optional[str] = None,
):
    """Python-callable launcher for Hugging Face Spaces, local machines, or Kaggle / Colab."""
    try:
        gr.close_all()
    except Exception:
        pass

    resolved_ckpt, resolved_corr = resolve_hub_checkpoints(
        checkpoint_path=checkpoint_path,
        feature_corrector_path=feature_corrector_path,
        hf_repo_id=hf_repo_id,
    )
    discovered = discover_checkpoints(resolved_ckpt)
    if resolved_ckpt is None and discovered:
        resolved_ckpt = discovered[0]
        print(f"[Gradio] Auto-selected checkpoint: {resolved_ckpt}", flush=True)
    elif resolved_ckpt is not None and not os.path.isfile(resolved_ckpt):
        print(f"[Warning] Checkpoint '{resolved_ckpt}' not found; starting with base weights.", flush=True)
        resolved_ckpt = None

    cfg = Config()
    if mock:
        cfg.GENERATOR_BACKBONE = "mock_tiny"
        cfg.SEMANTIC_ENCODER_TYPE = "mock_tiny"

    if resolved_corr is None:
        default_corr = os.path.join(cfg.CHECKPOINT_DIR, "feature_corrector", "feature_corrector_best.pt")
        if os.path.isfile(default_corr):
            resolved_corr = default_corr

    inferencer = ControllableInferencer(
        checkpoint_path=resolved_ckpt,
        config=cfg,
        device=("cpu" if _is_zerogpu() else "cuda"),
        feature_corrector_path=resolved_corr,
    )
    demo = build_gradio_app(inferencer, discovered)

    if _is_hf_space():
        launch_kwargs = {
            "share": False,
            "inline": False,
            "prevent_thread_lock": False,
            "server_name": "0.0.0.0",
        }
        if port is not None:
            launch_kwargs["server_port"] = int(port)
        return demo.launch(**launch_kwargs)

    in_nb = _in_ipython_kernel()
    use_share = (_is_cloud_notebook() or in_nb) if share is None else bool(share)
    prevent_lock = in_nb if block is None else (not bool(block))

    launch_kwargs = {
        "share": use_share,
        "inline": in_nb,
        "prevent_thread_lock": prevent_lock,
    }
    if port is not None:
        launch_kwargs["server_port"] = int(port)
    if _is_cloud_notebook():
        launch_kwargs["server_name"] = "0.0.0.0"

    return demo.launch(**launch_kwargs)


def main():
    parser = argparse.ArgumentParser(description="Launch Gradio Web UI for Controllable Image Restoration")
    parser.add_argument("--model", type=str, default=None, help="Path to checkpoint (auto-discovers model_best.pt)")
    parser.add_argument(
        "--feature-corrector",
        type=str,
        default=None,
        help="Optional trained UNetFeatureCorrector checkpoint (.pt)",
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Optional Hugging Face Model Repo ID (e.g. 'user/repo') to auto-download checkpoints",
    )
    parser.add_argument("--share", action="store_true", default=None, help="Create a public *.gradio.live share URL")
    parser.add_argument("--no-share", action="store_true", help="Disable public *.gradio.live share tunnel")
    parser.add_argument("--port", type=int, default=None, help="Optional local server port (e.g. 7860)")
    parser.add_argument("--block", action="store_true", help="Keep cell blocked even inside IPython (%run)")
    parser.add_argument("--mock", action="store_true", help="Use tiny offline mock backbones for quick UI testing")
    args, _ = parser.parse_known_args()

    share_pref = False if args.no_share else (True if args.share else None)
    launch_app(
        checkpoint_path=args.model,
        share=share_pref,
        port=args.port,
        mock=args.mock,
        block=True if args.block else None,
        feature_corrector_path=args.feature_corrector,
        hf_repo_id=args.hf_repo,
    )


if __name__ == "__main__":
    main()
