"""Interactive Gradio Web UI for Controllable Pretrained Image Restoration (V4 Orthogonal + Directional).

Designed to run effortlessly inside Kaggle / Colab / Jupyter notebooks or locally:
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
        "Gradio is required for app.py. In your notebook cell, run:\n"
        "    !pip install -q gradio\n"
        "and then re-run app.py!"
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
from utils.semantic_mask import (
    extract_one_click_semantic_mask,
    parse_action_spec,
    render_mask_overlay_preview,
)

_INFER_LOCK = threading.Lock()

# (key, label, info, min_val, max_val, default_val)
SLIDER_SPECS: List[Tuple[str, str, str, float, float, float]] = [
    (
        "denoise",
        "Sensor Noise Removal",
        "0.0 = preserve ISO/film grain | 1.0 = full camera ISP luminance & chroma denoise",
        0.0,
        1.0,
        1.0,
    ),
    (
        "deartifact",
        "Compression & Banding Cleanup",
        "0.0 = preserve | 1.0 = remove JPEG 8x8 blocks, ringing & 8-bit sky banding",
        0.0,
        1.0,
        1.0,
    ),
    (
        "deblur_motion",
        "Motion Deblur",
        "0.0 = preserve panning/motion streaks | 1.0 = deconvolve camera shake",
        0.0,
        1.0,
        1.0,
    ),
    (
        "super_resolution",
        "Super-Resolution & Crisp Detail",
        "0.0 = keep original softness | 1.0 = blind SR & crisp high-frequency detail enhancement",
        0.0,
        1.0,
        1.0,
    ),
    (
        "dehaze",
        "Haze & Fog Removal",
        "0.0 = preserve atmospheric mist | 1.0 = clear haze & restore scene contrast",
        0.0,
        1.0,
        1.0,
    ),
    (
        "exposure",
        "Exposure (Darken  ↔  Keep  ↔  Brighten)",
        "-1.0 = darken washed highlights | 0.0 = keep mood lighting | +1.0 = brighten dark shadows",
        -1.0,
        1.0,
        0.0,
    ),
    (
        "warmth",
        "White Balance / Warmth (Cool  ↔  Keep  ↔  Warm)",
        "-1.0 = cool / remove warm yellow cast | 0.0 = keep | +1.0 = warm / remove cold blue cast",
        -1.0,
        1.0,
        0.0,
    ),
]

# Order matches SLIDER_SPECS: [denoise, deartifact, deblur_motion, super_resolution, dehaze, exposure, warmth]
RESTORE_PRESETS = {
    "Restore All Artifacts (Keep Original Tone & WB)": [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
    "Identity / Zero-Action Lock ('none')": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "Crisp Super-Resolution Only (Enhance Details)": [0.0, 0.3, 0.0, 1.0, 0.0, 0.0, 0.0],
    "Noisy Motion Blur Fix (Denoise + Motion Deblur)": [1.0, 0.3, 1.0, 0.0, 0.0, 0.0, 0.0],
    "Night Action Shot (Denoise + Brighten +0.65, KEEP Motion Blur)": [1.0, 0.4, 0.0, 0.0, 0.0, 0.65, 0.0],
    "Old Compressed Web Photo (DeJPEG + Super-Resolution)": [0.4, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    "Washed-Out Hazy Fix (Dehaze + Darken -0.55 + Super-Res)": [0.2, 0.6, 0.0, 1.0, 1.0, -0.55, 0.0],
    "Text / Signage Safe (Gentle Denoise + Deartifact + Light SR)": [0.4, 0.5, 0.0, 0.4, 0.0, 0.0, 0.0],
    "Artistic Golden-Hour Grade Only (Zero Structural Change)": [0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.50],
}

SYNTH_RECIPES = {
    "Custom Sliders": None,
    "Noisy Motion Blur (Dark -0.65 + Heavy ISP Noise + Motion Blur)": {
        "denoise": 0.75,
        "deartifact": 0.0,
        "deblur_motion": 0.72,
        "super_resolution": 0.0,
        "dehaze": 0.0,
        "exposure": -0.65,
        "warmth": 0.0,
    },
    "Low-Res Super-Resolution + Compression (SR 0.80 + JPEG 0.70)": {
        "denoise": 0.0,
        "deartifact": 0.70,
        "deblur_motion": 0.0,
        "super_resolution": 0.80,
        "dehaze": 0.0,
        "exposure": 0.0,
        "warmth": 0.0,
    },
    "Hazy + Banded + Warm Cast (Haze 0.65 + Banding 0.60 + Warm +0.55)": {
        "denoise": 0.0,
        "deartifact": 0.60,
        "deblur_motion": 0.0,
        "super_resolution": 0.55,
        "dehaze": 0.65,
        "exposure": 0.0,
        "warmth": 0.55,
    },
    "Compressed Noisy Web Photo (SR 0.75 + Heavy JPEG + Noise + Cool -0.45)": {
        "denoise": 0.45,
        "deartifact": 0.80,
        "deblur_motion": 0.0,
        "super_resolution": 0.75,
        "dehaze": 0.0,
        "exposure": 0.0,
        "warmth": -0.45,
    },
}


# Curated 1-click demo examples in `assets/examples/`:
# filename -> (display_label, [denoise, deartifact, deblur_motion, super_resolution, dehaze, exposure, warmth])
CURATED_EXAMPLE_CONFIGS = {
    "01_tiger_web_torture.png": (
        "Tiger · Web Torture (All + Warm WB)",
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
        "HIDE · Real Camera Motion Blur",
        [0.2, 0.2, 1.0, 0.5, 0.0, 0.0, 0.0],
    ),
    "05_realblur_lowlight_storefront.png": (
        "RealBlur · Low-Light Signage",
        [0.3, 0.2, 1.0, 0.4, 0.0, 0.0, 0.0],
    ),
    "06_fox_lowres_sr.png": (
        "Fox Fur · Blind Super-Resolution",
        [0.0, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0],
    ),
    "07_sky_jpeg_banding.png": (
        "Sky · Heavy JPEG & Banding",
        [0.0, 1.0, 0.0, 0.4, 0.0, 0.0, 0.0],
    ),
    "08_cathedral_1click_mask.png": (
        "1-Click Mask Demo · Click Cathedral!",
        [1.0, 0.8, 0.8, 1.0, 0.8, 0.0, 0.0],
    ),
}

# Curated 1-click examples for Guided Mode:
# filename -> (label, case_key, problem_key, severity, exposure, warmth)
SIMPLE_EXAMPLE_CONFIGS = {
    "01_tiger_web_torture.png": ("Tiger · Web Torture", "wildlife_fur", "auto_clean", "heavy", 0.0, 0.45),
    "02_cathedral_hazy_lowres.png": ("Cathedral · Hazy + Low-Res", "nature_landscape", "dehaze_clear", "medium", 0.0, -0.55),
    "03_building_night_handheld.png": ("Night Building · Dark + Shake", "night_lowlight", "motion_deblur", "heavy", 0.65, 0.0),
    "04_hide_real_people_blur.png": ("HIDE · Real Motion Blur", "portraits", "motion_deblur", "medium", 0.0, 0.0),
    "05_realblur_lowlight_storefront.png": ("RealBlur · Low-Light Signage", "text_signage", "motion_deblur", "medium", 0.0, 0.0),
    "06_fox_lowres_sr.png": ("Fox Fur · Super-Resolution", "wildlife_fur", "auto_clean", "medium", 0.0, 0.0),
    "07_sky_jpeg_banding.png": ("Sky · Heavy JPEG & Banding", "nature_landscape", "auto_clean", "medium", 0.0, 0.0),
    "08_cathedral_1click_mask.png": ("1-Click Mask · Click Cathedral!", "cities_architecture", "auto_clean", "medium", 0.0, 0.0),
}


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
    """Find optional clickable demo images in `assets/examples/` or `examples/`."""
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


def _format_ckpt_banner(inferencer: ControllableInferencer) -> str:
    ckpt_name = Path(inferencer.checkpoint_path).name if inferencer.checkpoint_path else "Untrained Base Weights (No Checkpoint)"
    stage = inferencer.ckpt_stage or "N/A"
    ep = f"Epoch {inferencer.ckpt_epoch}" if inferencer.ckpt_epoch is not None else "Epoch N/A"
    psnr = (
        f"{float(inferencer.ckpt_best_psnr):.2f} dB"
        if isinstance(inferencer.ckpt_best_psnr, (int, float)) and inferencer.ckpt_best_psnr > 0
        else "N/A"
    )
    dev_str = str(inferencer.device)
    if _is_zerogpu():
        dev_str = "Hugging Face ZeroGPU (On-Demand CUDA)"
    elif inferencer.device.type == "cuda" and torch.cuda.is_available():
        dev_str = f"{torch.cuda.get_device_name(inferencer.device)} ({inferencer.device})"
    elif inferencer.device.type == "xla":
        dev_str = f"XLA TPU BF16 ({inferencer.device})"
    corr_str = (
        f"Loaded ({', '.join(inferencer.refiner.feature_corrector.target_keys)})"
        if getattr(inferencer, "refiner", None) is not None and inferencer.refiner.feature_corrector is not None
        else "Not loaded"
    )
    banner = (
        f"**Active Checkpoint:** `{ckpt_name}` &nbsp;|&nbsp; "
        f"**Stage:** `{stage}` &nbsp;|&nbsp; **{ep}** (Best Val PSNR: `{psnr}`) &nbsp;|&nbsp; "
        f"**Feature Corrector:** `{corr_str}` &nbsp;|&nbsp; "
        f"**Device:** `{dev_str}` &nbsp;|&nbsp; "
        f"**Backbone:** `{inferencer.config.GENERATOR_BACKBONE}` + `{inferencer.config.SEMANTIC_ENCODER_TYPE}`"
    )
    if _is_hf_space() and not inferencer.checkpoint_path:
        banner += (
            "\n\n> **Space Setup Notice:** No trained checkpoint is loaded yet (running untrained base weights). "
            "Set `HF_REPO_ID=<your-username>/<model-repo>` in **Space Settings → Variables** to auto-load "
            "`model_best.pt` and `feature_corrector_best.pt`."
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
        "label": "Checkpoint (.pt path — model_best.pt or model_best_pixel.pt)",
        "scale": 4,
    }
    try:
        ckpt_probe = gr.Dropdown(allow_custom_value=True, **dropdown_kwargs)
        del ckpt_probe
        dropdown_kwargs["allow_custom_value"] = True
    except TypeError:
        pass

    with gr.Blocks(title="Controllable Image Restoration Studio (V7 SD-Turbo)") as demo:
        gr.Markdown(
            "## Controllable Pretrained Image Restoration Studio (V7 SD-Turbo)\n"
            "Fix specific degradations with **5 orthogonal `[0, 1]` restoration & Super-Resolution sliders**, "
            "adjust mood & lighting with **2 directional `[-1, +1]` Exposure & Warmth sliders**, dial "
            "**Crisp Detail (`detail_scale`)**, upscale **2× / 4×**, or **click any object** for localized restoration.\n\n"
            "[Interactive Explainer & Benchmarks](https://yosftag1.github.io/Controllable_Image_Restoration/) &nbsp;·&nbsp; "
            "[GitHub Repository](https://github.com/yosftag1/Controllable_Image_Restoration)"
        )

        status_md = gr.Markdown(_format_ckpt_banner(inferencer))
        with gr.Accordion(
            "Switch / Load Another Checkpoint (.pt)",
            open=not bool(inferencer.checkpoint_path),
            visible=not is_hf_space,
        ):
            with gr.Row():
                ckpt_dropdown = gr.Dropdown(**dropdown_kwargs)
                refresh_btn = gr.Button("Scan Checkpoints", scale=1)
                load_ckpt_btn = gr.Button("Load Checkpoint", variant="secondary", scale=1)

        click_xy_state = gr.State(value=None)
        extracted_mask_state = gr.State(value=None)
        clean_ref_state = gr.State(value=None)
        simple_click_xy_state = gr.State(value=None)
        simple_mask_state = gr.State(value=None)

        with gr.Tabs() as main_tabs:
            # =========================================================================
            # TAB 1: Simplified Guided Restore (Calibrated Case x Severity Caps)
            # =========================================================================
            with gr.TabItem("1. Quick Restore (Guided)", id="tab_simple"):
                with gr.Row():
                    with gr.Column(scale=5):
                        simple_input = gr.Image(
                            type="numpy",
                            label="Input Photo (Upload — or click an object for 1-Click Mask!)",
                        )
                        simple_examples_slot = gr.Column()

                        with gr.Row():
                            simple_case_dd = gr.Dropdown(
                                choices=get_case_choices(),
                                value="general",
                                label="Scene / Case Type",
                                info="Sets calibrated supersampling, pre-denoise & safe detail caps",
                                scale=3,
                            )
                            simple_problem_dd = gr.Dropdown(
                                choices=get_problem_choices(),
                                value="auto_clean",
                                label="What to Fix",
                                scale=3,
                            )

                        simple_severity_radio = gr.Radio(
                            choices=SEVERITY_CHOICES,
                            value="medium",
                            label="Degradation Severity",
                        )

                        with gr.Row():
                            simple_detail_slider = gr.Slider(
                                minimum=0,
                                maximum=100,
                                value=get_default_detail_pct("general", "auto_clean", "medium"),
                                step=5,
                                label="Natural Crispness / Detail (% of safe cap)",
                                info="Automatically capped per Case × Severity to prevent fake textures or warped text",
                                scale=3,
                            )
                            simple_strength_slider = gr.Slider(
                                minimum=0,
                                maximum=100,
                                value=100,
                                step=5,
                                label="Restoration Strength (%)",
                                info="100% = full cleanup (recommended); lower for partial artistic blending",
                                scale=2,
                            )

                        with gr.Accordion("Optional: Lighting, Warmth, Speed & 1-Click Mask", open=False):
                            with gr.Row():
                                simple_exp_slider = gr.Slider(
                                    minimum=-1.0,
                                    maximum=1.0,
                                    value=0.0,
                                    step=0.05,
                                    label="Exposure (Darken ↔ Brighten)",
                                )
                                simple_warm_slider = gr.Slider(
                                    minimum=-1.0,
                                    maximum=1.0,
                                    value=0.0,
                                    step=0.05,
                                    label="Warmth (Cool ↔ Warm)",
                                )
                            simple_fast_chk = gr.Checkbox(
                                value=False,
                                label="Fast Preview Mode (1× native, skip supersampling & Stage-2)",
                                info="Runs in ~0.7s; turn off for calibrated 1.5×/2.0× high-res quality",
                            )
                            with gr.Row():
                                simple_mask_mode = gr.Radio(
                                    choices=["Global (Whole Image)", "1-Click Object Mask (Click Input)"],
                                    value="Global (Whole Image)",
                                    label="Region",
                                    scale=3,
                                )
                                simple_clear_mask_btn = gr.Button("Clear Mask", scale=1)
                            simple_mask_preview = gr.Image(
                                type="numpy",
                                label="Active 1-Click Mask Preview",
                                interactive=False,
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
                            send_to_expert_btn = gr.Button("Open in Expert Studio →", variant="secondary", scale=2)

                        simple_examples_comp = None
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
                                    simple_examples_comp = gr.Examples(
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
                                        label="Click a Sample Photo (Auto-Selects Calibrated Case & Severity)",
                                    )
                                except TypeError:
                                    simple_examples_comp = gr.Examples(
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
                                        label="Click a Sample Photo (Auto-Selects Calibrated Case & Severity)",
                                    )

                    with gr.Column(scale=6):
                        if has_image_slider:
                            simple_compare_view = gr.ImageSlider(
                                type="numpy",
                                label="Interactive Before / After Drag Comparison",
                            )
                        else:
                            simple_compare_view = gr.Image(
                                type="numpy",
                                label="Before | After Side-by-Side Comparison",
                                interactive=False,
                            )
                        simple_metrics_md = gr.Markdown("*Upload an image and click **Restore Image** to run calibrated restoration.*")
                        with gr.Tabs():
                            with gr.TabItem("Restored Full Image"):
                                simple_restored_out = gr.Image(
                                    type="numpy",
                                    label="Restored Output",
                                    interactive=False,
                                )
                            with gr.TabItem("4x Change Heatmap"):
                                simple_heatmap_out = gr.Image(
                                    type="numpy",
                                    label="4x Amplified |Restored - Input| Heatmap",
                                    interactive=False,
                                )
                        simple_download_png = gr.File(label="Download Lossless Full-Resolution PNG")

            # =========================================================================
            # TAB 2: Expert Studio (Full Controls)
            # =========================================================================
            with gr.TabItem("2. Expert Studio (Full Controls)", id="tab_restore"):
                with gr.Row():
                    with gr.Column(scale=5):
                        input_image = gr.Image(
                            type="numpy",
                            label="Input Image (Upload photo — or click an object for 1-Click Localized Control!)",
                        )
                        examples_slot = gr.Column()

                        with gr.Row():
                            preset_dropdown = gr.Dropdown(
                                choices=list(RESTORE_PRESETS.keys()),
                                value="Restore All Artifacts (Keep Original Tone & WB)",
                                label="Quick Control Preset",
                                scale=3,
                            )
                            restore_btn = gr.Button("Restore Image", variant="primary", scale=2)

                        gr.Markdown("#### A. Stage-1 Restoration, Tone & Upscale")
                        slider_controls = []
                        for row_slice in ((0, 2), (2, 4), (4, 5)):
                            with gr.Row():
                                for _, label_txt, info_txt, lo_v, hi_v, def_v in SLIDER_SPECS[row_slice[0] : row_slice[1]]:
                                    s = gr.Slider(
                                        minimum=lo_v,
                                        maximum=hi_v,
                                        value=def_v,
                                        step=0.05,
                                        label=label_txt,
                                        info=info_txt,
                                    )
                                    slider_controls.append(s)

                        with gr.Row():
                            for _, label_txt, info_txt, lo_v, hi_v, def_v in SLIDER_SPECS[5:7]:
                                s = gr.Slider(
                                    minimum=lo_v,
                                    maximum=hi_v,
                                    value=def_v,
                                    step=0.05,
                                    label=label_txt,
                                    info=info_txt,
                                )
                                slider_controls.append(s)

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
                                        label="Click a Sample Photo (Auto-Fills Recommended Sliders)",
                                    )
                                except TypeError:
                                    examples_comp = gr.Examples(
                                        examples=ex_rows,
                                        inputs=[input_image, *slider_controls],
                                        cache_examples=False,
                                        label="Click a Sample Photo (Auto-Fills Recommended Sliders)",
                                    )

                        default_det = (
                            0.0
                            if inferencer.ckpt_stage in ("pixel_stage", "fidelity_stage")
                            else float(inferencer.config.DEFAULT_DETAIL_SCALE)
                        )
                        with gr.Row():
                            detail_slider = gr.Slider(
                                minimum=0.0,
                                maximum=1.0,
                                value=default_det,
                                step=0.05,
                                label="Stage-1 Detail Scale (detail_scale)",
                                info="Controls your trained Stage-1 restorer's detail branch (0.0 = faithful, 1.0 = max Stage-1 detail)",
                                scale=3,
                            )
                            upscale_radio = gr.Radio(
                                choices=[("1x (Same Size)", 1), ("2x Super-Res", 2), ("4x Super-Res", 4)],
                                value=1,
                                label="Output Upscale",
                                info="2× runs tiled SR | 4× cascades 2× → 2× with whole-image DINOv2 context",
                                scale=2,
                            )

                        with gr.Accordion(
                            "Text-Safe & Experimental Multi-Step Controls",
                            open=(not is_hf_space),
                        ):
                            with gr.Row():
                                stage1_steps_slider = gr.Slider(
                                    minimum=1,
                                    maximum=8,
                                    value=1,
                                    step=1,
                                    label="Stage-1 Steps (N)",
                                    info="1 = native 1-step | 2-8 = multi-step experiment",
                                    scale=2,
                                )
                                step_mode_dd = gr.Dropdown(
                                    choices=[
                                        ("Latent 2-Step Unroll (t=499→249 Motion, 1 VAE)", "latent_two_step"),
                                        ("Latent Fractional (N × action/N, 1 VAE)", "latent_fractional"),
                                        ("Latent Damped Euler (z += (ẑ₀-z)/N, 1 VAE)", "latent_damped"),
                                        ("RGB Fractional (N full passes × action/N)", "rgb_fractional"),
                                        ("RGB Progressive (Weak passes → Crisp finish)", "rgb_progressive"),
                                        ("Legacy Decay (Original)", "legacy"),
                                    ],
                                    value="latent_two_step",
                                    label="Multi-Step Mode (when Steps > 1)",
                                    scale=3,
                                )
                            with gr.Row():
                                supersample_2x_chk = gr.Checkbox(
                                    value=False,
                                    label="2× Internal Supersampling (2× → 1×)",
                                    info="Gives small text/faces 4× more VAE latent pixels (~4× slower)",
                                )
                                supersample_scale_radio = gr.Radio(
                                    choices=[("1.0× (Off)", 1.0), ("1.5× (Fast Hi-Res)", 1.5), ("2.0× (Max Hi-Res)", 2.0)],
                                    value=1.0,
                                    label="Supersample Scale",
                                    info="Overrides checkbox when > 1.0×",
                                )
                                pre_denoise_1x_chk = gr.Checkbox(
                                    value=False,
                                    label="1× Pre-Denoise before SS",
                                    info="Strips 1px ISO noise before supersampling",
                                )
                            with gr.Row():
                                skip_preserve_slider = gr.Slider(
                                    minimum=0.0,
                                    maximum=1.0,
                                    value=0.0,
                                    step=0.05,
                                    label="Skip Preservation (Text Stroke Anchor)",
                                    info="0.0 = default shutdown | 0.4-0.7 = preserve crisp strokes",
                                )
                                unsharp_slider = gr.Slider(
                                    minimum=0.0,
                                    maximum=1.0,
                                    value=0.0,
                                    step=0.05,
                                    label="Pixel Unsharp Polish",
                                    info="Halo-clamped non-generative sharpening (pair with detail_scale=0)",
                                )

                        gr.Markdown("#### B. Stage-2 Generative Refine Pass (Optional — SD-Turbo + Feature Corrector)")
                        gen_refine_chk = gr.Checkbox(
                            value=False,
                            label="Enable Generative Refine Pass",
                            info="Optional Stage-2 SD-Turbo detail refinement (off by default — Stage-1 alone is fastest & highest fidelity)",
                        )
                        with gr.Group(visible=False) as gen_refine_group:
                            with gr.Row():
                                gen_strength_slider = gr.Slider(
                                    minimum=0.0,
                                    maximum=1.0,
                                    value=0.25,
                                    step=0.05,
                                    label="Refine Strength",
                                    info="0.15-0.30 = subtle grounded texture (recommended) | 0.35-0.55 = strong detail | 0.65+ = heavy redraw",
                                    scale=3,
                                )
                                gen_steps_slider = gr.Slider(
                                    minimum=1,
                                    maximum=4,
                                    value=int(getattr(inferencer.config, "DEFAULT_GEN_REFINE_STEPS", 1)),
                                    step=1,
                                    label="Steps (1–4)",
                                    scale=2,
                                )
                                gen_seed_num = gr.Number(
                                    value=42,
                                    precision=0,
                                    label="Seed",
                                    scale=1,
                                )
                            gen_sampler_dd = gr.Dropdown(
                                choices=[
                                    ("DDIM Deterministic (Recommended)", "ddim"),
                                    ("DDIM Low-Noise Hybrid (η=0.35)", "ddim_hybrid"),
                                    ("Ancestral Re-Noise (Legacy)", "ancestral"),
                                ],
                                value=str(getattr(inferencer.config, "DEFAULT_GEN_SAMPLER", "ddim")),
                                label="Stage-2 Sampler",
                                info="DDIM prevents fresh noise from erasing thin lines on 2–4 step passes",
                            )
                            gen_prompt_box = gr.Textbox(
                                value="",
                                label="Scene / Subject Prompt (Optional)",
                                placeholder="Leave empty for automatic quality prompt, or describe subject (e.g. marching band, brass saxophones)",
                            )

                            with gr.Row():
                                use_corr_chk = gr.Checkbox(
                                    value=True,
                                    label="Enable In-Space Feature Corrector (up_1 + up_2)",
                                    info="Applies your trained spatial feature corrector inside SD-Turbo",
                                    scale=2,
                                )
                                corr_strength_slider = gr.Slider(
                                    minimum=0.0,
                                    maximum=1.5,
                                    value=float(getattr(inferencer.config, "DEFAULT_CORRECTOR_STRENGTH", 0.85)),
                                    step=0.05,
                                    label="Corrector Strength",
                                    info="0.5-1.0 recommended when loaded",
                                    scale=3,
                                )
                            with gr.Accordion(
                                "Fine-Line & Multi-Step Stage-2 Controls",
                                open=(not is_hf_space),
                            ):
                                with gr.Row():
                                    gen_skip_vae_slider = gr.Slider(
                                        minimum=0.0,
                                        maximum=1.0,
                                        value=float(getattr(inferencer.config, "DEFAULT_GEN_SKIP_VAE_STRENGTH", 0.35)),
                                        step=0.05,
                                        label="Stage-2 Skip-VAE Line Injection",
                                        info="Injects Stage-1 H/2 & H/4 VAE skips to prevent thin-line deletion (0.35–0.50 recommended)",
                                        scale=3,
                                    )
                                    gen_skip_edge_chk = gr.Checkbox(
                                        value=bool(getattr(inferencer.config, "DEFAULT_GEN_SKIP_VAE_EDGE_MASK", True)),
                                        label="Edge-Mask Skip-VAE (Lines Only)",
                                        info="Restricts Skip-VAE injection to thin lines/edges so flat textures stay 100% Stage-2",
                                        scale=2,
                                    )
                                corr_sched_dd = gr.Dropdown(
                                    choices=[
                                        ("Constant (Every Step — Recommended)", "constant"),
                                        ("Decay High → Low (1.0 → 0.25)", "linear_decay"),
                                    ],
                                    value="constant",
                                    label="Corrector Step Schedule (when Steps > 1)",
                                )
                            with gr.Accordion(
                                "Feature Corrector Checkpoint",
                                open=(inferencer.refiner.feature_corrector is None),
                                visible=not is_hf_space,
                            ):
                                corr_status_txt = (
                                    f"Loaded: `{inferencer.refiner.feature_corrector_path}`"
                                    if inferencer.refiner.feature_corrector is not None
                                    else "Not loaded — train with `train_feature_corrector.py` or point to `feature_corrector_best.pt`."
                                )
                                corr_status_md = gr.Markdown(corr_status_txt)
                                with gr.Row():
                                    corr_path_box = gr.Textbox(
                                        value=str(
                                            inferencer.refiner.feature_corrector_path
                                            or "./checkpoints/feature_corrector/feature_corrector_best.pt"
                                        ),
                                        label="Feature Corrector Checkpoint (.pt)",
                                        scale=4,
                                    )
                                    load_corr_btn = gr.Button("Load Corrector", scale=1)

                            with gr.Accordion("Structure & Steering Controls (All Toggleable)", open=False):
                                with gr.Row():
                                    use_lock_chk = gr.Checkbox(
                                        value=True,
                                        label="Structure & Color Lock",
                                        info="Preserves Stage-1 low-frequency colors & layout",
                                        scale=2,
                                    )
                                    gen_lock_slider = gr.Slider(
                                        minimum=0.0,
                                        maximum=1.0,
                                        value=float(getattr(inferencer.config, "DEFAULT_GEN_STRUCTURE_LOCK", 0.75)),
                                        step=0.05,
                                        label="Lock Strength",
                                        scale=3,
                                    )
                                with gr.Row():
                                    use_pnp_chk = gr.Checkbox(
                                        value=False,
                                        label="PnP Attention Lock (UNet Q/K)",
                                        info="Optional extra Q/K layout copy (off by default — Feature Corrector already anchors layout & saves ~200ms)",
                                        scale=2,
                                    )
                                    gen_pnp_slider = gr.Slider(
                                        minimum=0.0,
                                        maximum=1.0,
                                        value=float(getattr(inferencer.config, "DEFAULT_GEN_PNP_LOCK", 0.0)),
                                        step=0.05,
                                        label="PnP Strength",
                                        scale=3,
                                    )
                                with gr.Row():
                                    use_guidance_chk = gr.Checkbox(
                                        value=True,
                                        label="Fidelity Score Guidance (w)",
                                        info="Pushes away from blurry/plastic (off = faster)",
                                        scale=2,
                                    )
                                    gen_guidance_slider = gr.Slider(
                                        minimum=0.0,
                                        maximum=1.0,
                                        value=float(getattr(inferencer.config, "DEFAULT_GEN_GUIDANCE_SCALE", 0.25)),
                                        step=0.05,
                                        label="Guidance (w)",
                                        info="Keep <= 0.6 on SD-Turbo",
                                        scale=3,
                                    )
                                gen_adaptive_chk = gr.Checkbox(
                                    value=bool(getattr(inferencer.config, "DEFAULT_GEN_ADAPTIVE_STRENGTH", True)),
                                    label="Adaptive Spatial Strength",
                                    info="Refines harder where Stage-1 fixed heavy blur, protects already-sharp areas",
                                )

                            with gr.Accordion("Ablation: Raw SD-Turbo Bypass", open=False):
                                bypass_trained_chk = gr.Checkbox(
                                    value=False,
                                    label="Ablation: Raw SD-Turbo Only (Bypass Trained Restorer)",
                                    info="Skips all trained Stage-1 LoRAs/adapters to compare against vanilla SD-Turbo",
                                )

                        with gr.Accordion("Localized Spatial Mask / 1-Click Semantic Object Control", open=False):
                            mask_mode = gr.Radio(
                                choices=[
                                    "Global (Whole Image)",
                                    "1-Click Object Mask (Click on Input Image above)",
                                    "Upload Grayscale Mask",
                                ],
                                value="Global (Whole Image)",
                                label="Spatial Control Mode",
                            )
                            bg_action_box = gr.Textbox(
                                value="none",
                                label="Background Action (outside mask)",
                                info="Examples: 'none' (100% preserve bg), 'denoise=1.0,motion=0.0' (denoise bg, keep bg motion blur)",
                            )
                            with gr.Row():
                                feather_slider = gr.Slider(
                                    minimum=0.0,
                                    maximum=24.0,
                                    value=6.0,
                                    step=1.0,
                                    label="Mask Edge Feathering (px)",
                                )
                                mask_thresh_slider = gr.Slider(
                                    minimum=0.0,
                                    maximum=0.95,
                                    value=0.0,
                                    step=0.05,
                                    label="Cosine Threshold (0 = Auto Otsu)",
                                )
                                clear_mask_btn = gr.Button("Clear Click Mask")
                            custom_mask_upload = gr.Image(
                                type="numpy",
                                label="Custom Grayscale Mask (used when 'Upload Grayscale Mask' is selected)",
                            )
                            mask_preview_img = gr.Image(
                                type="numpy",
                                label="Active Semantic / Spatial Mask Preview",
                                interactive=False,
                            )

                        default_tile_px = int(getattr(inferencer.config, "INFERENCE_TILE_SIZE", 512) or 512)
                        if _is_zerogpu():
                            default_tile_px = max(default_tile_px, 768)
                        elif inferencer.device.type == "cuda" and torch.cuda.is_available():
                            try:
                                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                                if vram_gb >= 12.0:
                                    default_tile_px = max(default_tile_px, 768)
                            except Exception:
                                pass

                        with gr.Accordion("Advanced High-Res Tiling & Full-Frame Lens Distortion", open=False):
                            tile_slider = gr.Slider(
                                minimum=0,
                                maximum=1024,
                                value=default_tile_px,
                                step=64,
                                label="Seamless Tile Size (px)",
                                info="512 = low VRAM | 768 recommended for 2×/4× Super-Res (0 = untiled)",
                            )
                            lens_k1_slider = gr.Slider(
                                minimum=-0.35,
                                maximum=0.35,
                                value=0.0,
                                step=0.01,
                                label="Full-Frame Lens Distortion Correction (k1)",
                                info="- = correct barrel fisheye | 0.0 = none | + = correct pincushion",
                            )

                    with gr.Column(scale=6):
                        if has_image_slider:
                            compare_view = gr.ImageSlider(
                                type="numpy",
                                label="Interactive Before / After Drag Comparison",
                            )
                        else:
                            compare_view = gr.Image(
                                type="numpy",
                                label="Before | After Side-by-Side Comparison",
                                interactive=False,
                            )

                        metrics_md = gr.Markdown("*Upload an image and click **Restore Image** to run inference.*")

                        with gr.Tabs():
                            with gr.TabItem("Restored Full Image"):
                                restored_out = gr.Image(
                                    type="numpy",
                                    label="Restored Output",
                                    interactive=False,
                                )
                            with gr.TabItem("4x Change Heatmap (Zero-Action Check)"):
                                diff_heatmap_out = gr.Image(
                                    type="numpy",
                                    label="4x Amplified |Restored - Input| Heatmap",
                                    interactive=False,
                                )

                        download_png = gr.File(label="Download Lossless Full-Resolution PNG")

            # =========================================================================
            # TAB 3: Synthetic Degradation Test Lab (Quantitative PSNR / SSIM Check)
            # =========================================================================
            with gr.TabItem("3. Synthetic Degradation Lab (PSNR / SSIM)", id="tab_synth"):
                gr.Markdown(
                    "Upload any **clean sharp photo**, inject controlled camera/compression/tone degradations, "
                    "and send it directly to **Tab 1** with **exact inverse recovery sliders pre-filled** "
                    "(e.g. dark `-0.68` exposure → `+0.68` Brighten) to verify live PSNR/SSIM gains!"
                )
                with gr.Row():
                    with gr.Column(scale=5):
                        clean_upload = gr.Image(type="numpy", label="Clean Ground-Truth Photo")
                        with gr.Row():
                            synth_recipe_dd = gr.Dropdown(
                                choices=list(SYNTH_RECIPES.keys()),
                                value="Noisy Motion Blur (Dark -0.65 + Heavy ISP Noise + Motion Blur)",
                                label="Degradation Recipe Preset",
                                scale=3,
                            )
                            synth_seed_num = gr.Number(value=42, precision=0, label="Random Seed", scale=1)

                        synth_sliders = []
                        default_recipe = SYNTH_RECIPES["Noisy Motion Blur (Dark -0.65 + Heavy ISP Noise + Motion Blur)"]
                        for row_slice in ((0, 2), (2, 4), (4, 5), (5, 7)):
                            with gr.Row():
                                for deg_key, label_txt, _, lo_v, hi_v, _ in SLIDER_SPECS[row_slice[0] : row_slice[1]]:
                                    s = gr.Slider(
                                        minimum=lo_v,
                                        maximum=hi_v,
                                        value=float(default_recipe.get(deg_key, 0.0)),
                                        step=0.05,
                                        label=f"Inject {label_txt}",
                                    )
                                    synth_sliders.append(s)

                        with gr.Row():
                            synth_btn = gr.Button("1. Synthesize Degraded Image", variant="secondary")
                            send_to_restore_btn = gr.Button(
                                "2. Send to Tab 1 (Pre-fill Exact Recovery Sliders)", variant="primary"
                            )

                    with gr.Column(scale=6):
                        synth_preview = gr.Image(
                            type="numpy", label="Synthesized Degraded Output", interactive=False
                        )
                        synth_info_md = gr.Markdown("*Upload a clean photo and click **Synthesize Degraded Image**.*")

            # =========================================================================
            # TAB 4: 1-Click Automated Multi-Scenario Benchmark Suite
            # =========================================================================
            with gr.TabItem("4. Benchmark Contact Sheets", id="tab_bench"):
                gr.Markdown(
                    "Runs `ControllableInferencer.benchmark()` on any uploaded photo to generate the complete "
                    "**Raw As-Is Slider Sweep** + **4-Scenario Directional & Selective Stress-Test Sheet** with per-tile PSNR/SSIM."
                )
                with gr.Row():
                    bench_input = gr.Image(type="numpy", label="Benchmark Input Image")
                    with gr.Column():
                        bench_size_slider = gr.Slider(
                            minimum=256,
                            maximum=768,
                            value=512,
                            step=64,
                            label="Benchmark Tile Max Side (px)",
                        )
                        run_bench_btn = gr.Button("Run Full Benchmark Suite", variant="primary")
                        bench_status_md = gr.Markdown("")
                bench_raw_sheet = gr.Image(type="numpy", label="Sheet 1: Raw 'As-Is' Controllable Sweep", interactive=False)
                bench_synth_sheet = gr.Image(type="numpy", label="Sheet 2: 4-Scenario Synthetic Stress Test", interactive=False)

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

        def _on_load_feature_corrector(corr_path: str):
            p_str = (corr_path or "").strip()
            if not p_str or not os.path.isfile(p_str):
                raise gr.Error(f"Feature corrector checkpoint not found: {p_str}")
            with _INFER_LOCK:
                inferencer.load_feature_corrector(p_str)
            keys = inferencer.refiner.feature_corrector.target_keys
            return f"Loaded: `{p_str}` (blocks: `{', '.join(keys)}`)"

        load_corr_btn.click(_on_load_feature_corrector, inputs=[corr_path_box], outputs=[corr_status_md])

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
            return None, None, None, None

        input_image.upload(
            _on_new_user_upload,
            inputs=[input_image],
            outputs=[click_xy_state, extracted_mask_state, clean_ref_state, mask_preview_img],
        )
        input_image.clear(
            _on_new_user_upload,
            inputs=[input_image],
            outputs=[click_xy_state, extracted_mask_state, clean_ref_state, mask_preview_img],
        )
        if examples_comp is not None and hasattr(examples_comp, "dataset"):
            def _on_example_selected():
                return None, None, None, None, gr.update(value="Global (Whole Image)")

            examples_comp.dataset.click(
                _on_example_selected,
                outputs=[click_xy_state, extracted_mask_state, clean_ref_state, mask_preview_img, mask_mode],
            )

        def _extract_click_mask_helper(
            img_np: Optional[np.ndarray],
            xy: Optional[Tuple[float, float]],
            feather_px: float,
            thresh_val: float,
        ):
            rgb = _ensure_rgb_u8(img_np)
            if rgb is None or xy is None:
                return None, None
            src_t = (
                torch.from_numpy(rgb.astype(np.float32) / 255.0)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(inferencer.device)
            )
            eff_thresh = float(thresh_val) if float(thresh_val) > 1e-4 else None
            with _INFER_LOCK:
                mask_2d = extract_one_click_semantic_mask(
                    inferencer.model.semantic_encoder,
                    src_t,
                    point_xy=xy,
                    threshold=eff_thresh,
                    feather_sigma=float(feather_px),
                )
            preview = render_mask_overlay_preview(rgb, mask_2d, point_xy=xy)
            return mask_2d, preview

        @_gpu_decorator(duration=30)
        def _on_image_click(
            img_np: Optional[np.ndarray],
            cur_mask_mode: str,
            feather_px: float,
            thresh_val: float,
            evt: gr.SelectData,
        ):
            if img_np is None or evt is None or evt.index is None:
                return None, None, None, gr.update()
            if _is_zerogpu():
                with _INFER_LOCK:
                    inferencer.ensure_device("cuda")
            xy = (float(evt.index[0]), float(evt.index[1]))
            mask_2d, preview = _extract_click_mask_helper(img_np, xy, feather_px, thresh_val)
            next_mode = (
                "1-Click Object Mask (Click on Input Image above)"
                if cur_mask_mode == "Global (Whole Image)"
                else cur_mask_mode
            )
            return xy, mask_2d, preview, gr.update(value=next_mode)

        input_image.select(
            _on_image_click,
            inputs=[input_image, mask_mode, feather_slider, mask_thresh_slider],
            outputs=[click_xy_state, extracted_mask_state, mask_preview_img, mask_mode],
        )

        def _on_clear_mask():
            return None, None, None, gr.update(value="Global (Whole Image)")

        clear_mask_btn.click(
            _on_clear_mask,
            outputs=[click_xy_state, extracted_mask_state, mask_preview_img, mask_mode],
        )

        @_gpu_decorator(duration=60)
        def _run_restore(
            img_np: Optional[np.ndarray],
            mode_str: str,
            bg_spec: str,
            feather_px: float,
            thresh_val: float,
            custom_mask_np: Optional[np.ndarray],
            click_xy: Optional[Tuple[float, float]],
            cached_mask: Optional[np.ndarray],
            clean_gt_np: Optional[np.ndarray],
            d_scale: float,
            up_val: int,
            stage1_steps_val: int,
            step_mode_val: str,
            supersample_2x_on: bool,
            supersample_scale_val: float,
            pre_denoise_1x_on: bool,
            skip_preserve_val: float,
            unsharp_val: float,
            gen_refine_on: bool,
            gen_strength_val: float,
            bypass_trained_on: bool,
            gen_prompt_txt: str,
            use_lock_on: bool,
            gen_lock_val: float,
            gen_steps_val: int,
            gen_seed_val: float,
            use_pnp_on: bool,
            gen_pnp_val: float,
            use_guidance_on: bool,
            gen_guidance_val: float,
            gen_adaptive_on: bool,
            use_corr_on: bool,
            corr_strength_val: float,
            corr_sched_val: str,
            gen_sampler_val: str,
            gen_skip_vae_val: float,
            gen_skip_edge_on: bool,
            tile_val: int,
            lens_k1_val: float,
            *slider_vals,
        ):
            rgb = _ensure_rgb_u8(img_np)
            if rgb is None:
                raise gr.Error("Please upload an input image first!")

            if _is_zerogpu():
                with _INFER_LOCK:
                    inferencer.ensure_device("cuda")

            up_factor = max(1, int(up_val or 1))
            use_ss2x = bool(supersample_2x_on)
            ss_scale = float(supersample_scale_val or 1.0)
            if use_ss2x and ss_scale <= 1.01:
                ss_scale = 2.0
            eff_scale = float(up_factor) * float(ss_scale)
            space_cap_note = ""
            if _is_hf_space():
                max_out_side = int(os.environ.get("HF_SPACE_MAX_OUTPUT_SIDE", "2560") or 2560)
                cur_max = max(rgb.shape[:2])
                if max_out_side > 0 and up_factor == 4 and cur_max * 4 > max_out_side and cur_max * 2 <= max_out_side:
                    up_factor = 2
                    eff_scale = float(up_factor) * float(ss_scale)
                    space_cap_note = (
                        f" *(capped to 2× to preserve native {rgb.shape[1]}×{rgb.shape[0]} pixels under Space {max_out_side}px limit)*"
                    )
                if max_out_side > 0 and cur_max * eff_scale > max_out_side:
                    max_in_side = max(256, int(max_out_side / max(1.0, eff_scale)))
                    scale = float(max_in_side) / float(cur_max)
                    nw = max(64, int(round(rgb.shape[1] * scale)))
                    nh = max(64, int(round(rgb.shape[0] * scale)))
                    rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
                    space_cap_note += f" *(resized input to {nw}×{nh} for Space {max_out_side}px cap)*"

            fg_spec = _format_sliders_to_action_spec(list(slider_vals))
            bg_clean = (bg_spec or "none").strip()
            signed_types = getattr(inferencer.config, "SIGNED_ACTION_TYPES", ["exposure", "warmth"])
            try:
                parse_action_spec(bg_clean, inferencer.config.DEGRADATION_TYPES, signed_types=signed_types)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc

            active_mask = None
            mask_preview = None
            if mode_str == "1-Click Object Mask (Click on Input Image above)":
                if cached_mask is not None and cached_mask.shape[:2] == rgb.shape[:2]:
                    active_mask = cached_mask
                    mask_preview = render_mask_overlay_preview(rgb, active_mask, point_xy=click_xy)
                elif click_xy is not None:
                    active_mask, mask_preview = _extract_click_mask_helper(rgb, click_xy, feather_px, thresh_val)
                else:
                    raise gr.Error(
                        "1-Click Object Mask mode is selected — click any object on the Input Image first "
                        "(or switch Spatial Control Mode back to 'Global')!"
                    )
            elif mode_str == "Upload Grayscale Mask":
                if custom_mask_np is None:
                    raise gr.Error("Please upload a grayscale mask image or switch Spatial Control Mode to 'Global'.")
                m_arr = np.asarray(custom_mask_np)
                if m_arr.ndim == 3:
                    m_arr = cv2.cvtColor(m_arr, cv2.COLOR_RGB2GRAY)
                if m_arr.shape[:2] != rgb.shape[:2]:
                    m_arr = cv2.resize(m_arr, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
                m_f = np.clip(m_arr.astype(np.float32) / 255.0, 0.0, 1.0)
                if float(feather_px) > 0.0:
                    m_f = cv2.GaussianBlur(m_f, (0, 0), sigmaX=float(feather_px), sigmaY=float(feather_px))
                active_mask = np.clip(m_f, 0.0, 1.0)
                mask_preview = render_mask_overlay_preview(rgb, active_mask)

            gen_str = float(gen_strength_val) if (bool(gen_refine_on) or bool(bypass_trained_on)) else 0.0
            eff_lock = float(gen_lock_val) if bool(use_lock_on) else 0.0
            eff_pnp = float(gen_pnp_val) if bool(use_pnp_on) else 0.0
            eff_guidance = float(gen_guidance_val) if bool(use_guidance_on) else 0.0
            eff_corr = float(corr_strength_val) if bool(use_corr_on) else 0.0
            s1_steps = max(1, int(stage1_steps_val or 1))
            s1_mode = str(step_mode_val or "legacy")
            s1_skip_keep = float(skip_preserve_val or 0.0)
            s1_unsharp = float(unsharp_val or 0.0)
            t0 = time.perf_counter()
            with _INFER_LOCK:
                restored_u8, _, _ = inferencer.restore(
                    image_rgb_u8=rgb,
                    action=fg_spec,
                    bg_action=bg_clean,
                    mask_2d=active_mask,
                    steps=s1_steps,
                    fidelity_scale=1.0,
                    detail_scale=float(d_scale),
                    tile_size=int(tile_val),
                    lens_distortion_k1=float(lens_k1_val),
                    upscale=up_factor,
                    gen_refine_strength=gen_str,
                    gen_prompt=str(gen_prompt_txt or ""),
                    gen_structure_lock=eff_lock,
                    gen_refine_steps=int(gen_steps_val or 1),
                    gen_seed=int(gen_seed_val or 42),
                    bypass_trained=bool(bypass_trained_on),
                    gen_guidance_scale=eff_guidance,
                    gen_adaptive_strength=bool(gen_adaptive_on),
                    gen_pnp_lock=eff_pnp,
                    gen_corrector_strength=eff_corr,
                    gen_corrector_schedule=str(corr_sched_val or "constant"),
                    gen_sampler=str(gen_sampler_val or "ddim"),
                    gen_skip_vae_strength=float(gen_skip_vae_val or 0.0),
                    gen_skip_vae_edge_mask=bool(gen_skip_edge_on),
                    step_mode=s1_mode,
                    skip_preserve=s1_skip_keep,
                    supersample_2x=use_ss2x,
                    unsharp_amount=s1_unsharp,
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
            mean_px_diff = float(diff_abs.mean())
            max_px_diff = float(diff_abs.max())
            heatmap_u8 = _make_diff_heatmap(ref_rgb, restored_u8, amp=4.0)
            png_path = _save_temp_png(restored_u8, prefix="restored")

            h, w = restored_u8.shape[:2]
            if gen_str > 1e-4:
                ref_tags = [f"{int(gen_steps_val or 1)}st"]
                if str(gen_sampler_val or "ddim") != "ancestral":
                    ref_tags.append(str(gen_sampler_val))
                if inferencer.refiner.feature_corrector is not None and eff_corr > 1e-4:
                    ref_tags.append(f"corr={eff_corr:.2f}")
                    if str(corr_sched_val or "constant") != "constant":
                        ref_tags.append(f"sched={corr_sched_val}")
                if float(gen_skip_vae_val or 0.0) > 1e-4:
                    edge_tag = "(edge)" if bool(gen_skip_edge_on) else "(full)"
                    ref_tags.append(f"s2skip={float(gen_skip_vae_val):.2f}{edge_tag}")
                if eff_lock > 1e-4:
                    ref_tags.append(f"lock={eff_lock:.2f}")
                if eff_pnp > 1e-4:
                    ref_tags.append(f"pnp={eff_pnp:.2f}")
                if eff_guidance > 1e-4:
                    ref_tags.append(f"w={eff_guidance:.2f}")
                if gen_adaptive_on:
                    ref_tags.append("adapt")
                refine_summary = f"`{gen_str:.2f}` (`{', '.join(ref_tags)}`)"
            else:
                refine_summary = "`OFF`"
            exp_tags = []
            if s1_steps > 1:
                exp_tags.append(f"{s1_steps}st/{s1_mode}")
            if ss_scale > 1.01:
                exp_tags.append(f"{ss_scale:.1f}xSS")
            if bool(pre_denoise_1x_on) and ss_scale > 1.01:
                exp_tags.append("1xPreDN")
            if s1_skip_keep > 1e-4:
                exp_tags.append(f"skipKeep={s1_skip_keep:.2f}")
            if s1_unsharp > 1e-4:
                exp_tags.append(f"unsharp={s1_unsharp:.2f}")
            summary_parts = [
                f"**Mode:** `RAW SD-TURBO ABLATION`" if bypass_trained_on else f"**Mode:** `Trained Restorer`",
                f"**Resolution:** `{w}×{h}`" + (f" (`{up_factor}x` SR)" if up_factor > 1 else "") + space_cap_note,
                f"**Latency:** `{elapsed_ms:.0f} ms`",
                f"**Stage-1 Detail:** `{float(d_scale):.2f}`",
                *(["**Text/Steps:** `" + ", ".join(exp_tags) + "`"] if exp_tags else []),
                f"**Refine:** {refine_summary}",
                f"**Pixel Δ:** mean `{mean_px_diff:.2f}` / max `{max_px_diff:.1f}` (out of 255)",
            ]
            if clean_gt_np is not None and clean_gt_np.shape == restored_u8.shape:
                in_psnr = compute_psnr_u8(ref_rgb, clean_gt_np)
                out_psnr = compute_psnr_u8(restored_u8, clean_gt_np)
                in_ssim = compute_ssim_u8(ref_rgb, clean_gt_np)
                out_ssim = compute_ssim_u8(restored_u8, clean_gt_np)
                gain = out_psnr - in_psnr
                summary_parts.append(
                    f"**vs. Clean GT:** `{in_psnr:.2f} dB -> {out_psnr:.2f} dB ({gain:+.2f} dB)` | "
                    f"SSIM `{in_ssim:.3f} -> {out_ssim:.3f}`"
                )

            comp_payload = (ref_rgb, restored_u8) if has_image_slider else _make_side_by_side(ref_rgb, restored_u8)
            return (
                comp_payload,
                restored_u8,
                heatmap_u8,
                png_path,
                " &nbsp;|&nbsp; ".join(summary_parts),
                mask_preview if mask_preview is not None else gr.update(),
            )

        restore_btn.click(
            _run_restore,
            inputs=[
                input_image,
                mask_mode,
                bg_action_box,
                feather_slider,
                mask_thresh_slider,
                custom_mask_upload,
                click_xy_state,
                extracted_mask_state,
                clean_ref_state,
                detail_slider,
                upscale_radio,
                stage1_steps_slider,
                step_mode_dd,
                supersample_2x_chk,
                supersample_scale_radio,
                pre_denoise_1x_chk,
                skip_preserve_slider,
                unsharp_slider,
                gen_refine_chk,
                gen_strength_slider,
                bypass_trained_chk,
                gen_prompt_box,
                use_lock_chk,
                gen_lock_slider,
                gen_steps_slider,
                gen_seed_num,
                use_pnp_chk,
                gen_pnp_slider,
                use_guidance_chk,
                gen_guidance_slider,
                gen_adaptive_chk,
                use_corr_chk,
                corr_strength_slider,
                corr_sched_dd,
                gen_sampler_dd,
                gen_skip_vae_slider,
                gen_skip_edge_chk,
                tile_slider,
                lens_k1_slider,
                *slider_controls,
            ],
            outputs=[
                compare_view,
                restored_out,
                diff_heatmap_out,
                download_png,
                metrics_md,
                mask_preview_img,
            ],
        )

        # ── Tab 1 Callbacks: Guided Quick Restore ──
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

        def _on_simple_upload_reset(_img_np):
            return None, None, None, gr.update(value="Global (Whole Image)")

        simple_input.upload(
            _on_simple_upload_reset,
            inputs=[simple_input],
            outputs=[simple_click_xy_state, simple_mask_state, simple_mask_preview, simple_mask_mode],
        )
        simple_input.clear(
            _on_simple_upload_reset,
            inputs=[simple_input],
            outputs=[simple_click_xy_state, simple_mask_state, simple_mask_preview, simple_mask_mode],
        )
        simple_clear_mask_btn.click(
            lambda: (None, None, None, gr.update(value="Global (Whole Image)")),
            outputs=[simple_click_xy_state, simple_mask_state, simple_mask_preview, simple_mask_mode],
        )

        @_gpu_decorator(duration=30)
        def _on_simple_image_click(img_np: Optional[np.ndarray], evt: gr.SelectData):
            if img_np is None or evt is None or evt.index is None:
                return None, None, None, gr.update()
            if _is_zerogpu():
                with _INFER_LOCK:
                    inferencer.ensure_device("cuda")
            xy = (float(evt.index[0]), float(evt.index[1]))
            mask_2d, preview = _extract_click_mask_helper(img_np, xy, feather_px=6.0, thresh_val=0.0)
            return xy, mask_2d, preview, gr.update(value="1-Click Object Mask (Click Input)")

        simple_input.select(
            _on_simple_image_click,
            inputs=[simple_input],
            outputs=[simple_click_xy_state, simple_mask_state, simple_mask_preview, simple_mask_mode],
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
            s_mask_mode: str,
            s_click_xy: Optional[Tuple[float, float]],
            s_cached_mask: Optional[np.ndarray],
        ):
            rgb = _ensure_rgb_u8(img_np)
            if rgb is None:
                raise gr.Error("Please upload an input image first!")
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
            eff_scale = float(up_factor) * float(ss_scale)
            space_cap_note = ""
            if _is_hf_space():
                max_out_side = int(os.environ.get("HF_SPACE_MAX_OUTPUT_SIDE", "2560") or 2560)
                cur_max = max(rgb.shape[:2])
                if max_out_side > 0 and up_factor == 4 and cur_max * 4 > max_out_side and cur_max * 2 <= max_out_side:
                    up_factor = 2
                    eff_scale = float(up_factor) * float(ss_scale)
                    space_cap_note = (
                        f" *(capped to 2× to preserve native {rgb.shape[1]}×{rgb.shape[0]} pixels under Space {max_out_side}px limit)*"
                    )
                if max_out_side > 0 and cur_max * eff_scale > max_out_side:
                    max_in_side = max(256, int(max_out_side / max(1.0, eff_scale)))
                    scale = float(max_in_side) / float(cur_max)
                    nw = max(64, int(round(rgb.shape[1] * scale)))
                    nh = max(64, int(round(rgb.shape[0] * scale)))
                    rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
                    space_cap_note += f" *(resized input to {nw}×{nh} for Space {max_out_side}px cap)*"

            active_mask = None
            mask_preview = None
            if s_mask_mode == "1-Click Object Mask (Click Input)":
                if s_cached_mask is not None and s_cached_mask.shape[:2] == rgb.shape[:2]:
                    active_mask = s_cached_mask
                    mask_preview = render_mask_overlay_preview(rgb, active_mask, point_xy=s_click_xy)
                elif s_click_xy is not None:
                    active_mask, mask_preview = _extract_click_mask_helper(rgb, s_click_xy, 6.0, 0.0)
                else:
                    raise gr.Error("Click an object on the Input Photo first, or switch Region back to 'Global'!")

            t0 = time.perf_counter()
            with _INFER_LOCK:
                restored_u8, _, _ = inferencer.restore(
                    image_rgb_u8=rgb,
                    action=cfg_res["action_spec"],
                    bg_action="none",
                    mask_2d=active_mask,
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
                f"**Resolution:** `{w}×{h}`{space_cap_note} &nbsp;|&nbsp; "
                f"**Latency:** `{elapsed_ms:.0f} ms` &nbsp;|&nbsp; "
                f"**Pixel Δ:** mean `{float(diff_abs.mean()):.2f}` / max `{float(diff_abs.max()):.1f}`"
            )
            comp_payload = (ref_rgb, restored_u8) if has_image_slider else _make_side_by_side(ref_rgb, restored_u8)
            return (
                comp_payload,
                restored_u8,
                heatmap_u8,
                png_path,
                metrics_txt,
                cfg_res["summary_md"],
                mask_preview if mask_preview is not None else gr.update(),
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
                simple_mask_mode,
                simple_click_xy_state,
                simple_mask_state,
            ],
            outputs=[
                simple_compare_view,
                simple_restored_out,
                simple_heatmap_out,
                simple_download_png,
                simple_metrics_md,
                simple_profile_md,
                simple_mask_preview,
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
            return (
                img_np,
                gr.update(selected="tab_restore"),
                gr.update(value=cfg_res["detail_scale"]),
                gr.update(value=cfg_res["upscale"]),
                gr.update(value=cfg_res["steps"]),
                gr.update(value=cfg_res["step_mode"]),
                gr.update(value=cfg_res["supersample_2x"]),
                gr.update(value=cfg_res["supersample_scale"]),
                gr.update(value=cfg_res["pre_denoise_1x"]),
                gr.update(value=cfg_res["skip_preserve"]),
                gr.update(value=cfg_res["unsharp_amount"]),
                gr.update(value=s2_on),
                gr.update(value=cfg_res["gen_refine_strength"] if s2_on else 0.18),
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
                stage1_steps_slider,
                step_mode_dd,
                supersample_2x_chk,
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

        # ── Tab 2 Callbacks: Synthetic Degradation Test Lab ──
        def _on_synth_recipe(recipe_name: str):
            rec = SYNTH_RECIPES.get(recipe_name)
            if rec is None:
                return [gr.update() for _ in SLIDER_SPECS]
            return [gr.update(value=float(rec.get(k, 0.0))) for k, _, _, _, _, _ in SLIDER_SPECS]

        synth_recipe_dd.change(_on_synth_recipe, inputs=[synth_recipe_dd], outputs=synth_sliders)

        def _synthesize_degraded(clean_np: Optional[np.ndarray], seed_val: float, *sev_vals):
            clean_rgb = _ensure_rgb_u8(clean_np)
            if clean_rgb is None:
                raise gr.Error("Upload a clean photo first!")
            h, w = clean_rgb.shape[:2]
            rng = np.random.default_rng(int(seed_val or 42))
            params = synth_pipeline.sample_params(h, w, rng=rng)
            state_vec = np.array([float(v) for v in sev_vals], dtype=np.float32)
            deg_u8 = synth_pipeline.render_with_params(clean_rgb, state_vec, params)
            in_psnr = compute_psnr_u8(deg_u8, clean_rgb)
            in_ssim = compute_ssim_u8(deg_u8, clean_rgb)
            info = (
                f"**Synthesized Degraded Input:** `{w}×{h}` &nbsp;|&nbsp; "
                f"**Input PSNR:** `{in_psnr:.2f} dB` &nbsp;|&nbsp; **Input SSIM:** `{in_ssim:.3f}`\n\n"
                f"Click **2. Send to Tab 1** to auto-fill exact directional recovery sliders and test PSNR gains!"
            )
            return deg_u8, clean_rgb, info

        synth_btn.click(
            _synthesize_degraded,
            inputs=[clean_upload, synth_seed_num, *synth_sliders],
            outputs=[synth_preview, clean_ref_state, synth_info_md],
        )

        def _send_synth_to_tab1(deg_np: Optional[np.ndarray], clean_np: Optional[np.ndarray], *sev_vals):
            deg_rgb = _ensure_rgb_u8(deg_np)
            if deg_rgb is None:
                raise gr.Error("Click '1. Synthesize Degraded Image' first!")
            clean_rgb = _ensure_rgb_u8(clean_np)
            state_vec = np.array([float(v) for v in sev_vals], dtype=np.float32)
            full_act = synth_pipeline.compute_full_restore_action(state_vec)
            suggested = [round(float(x) * 20.0) / 20.0 for x in full_act.tolist()]
            if all(abs(v) < 1e-4 for v in suggested):
                suggested = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
            return (
                deg_rgb,
                clean_rgb,
                None,
                None,
                None,
                gr.update(selected="tab_restore"),
                *[gr.update(value=v) for v in suggested],
            )

        send_to_restore_btn.click(
            _send_synth_to_tab1,
            inputs=[synth_preview, clean_upload, *synth_sliders],
            outputs=[
                input_image,
                clean_ref_state,
                click_xy_state,
                extracted_mask_state,
                mask_preview_img,
                main_tabs,
                *slider_controls,
            ],
        )

        # ── Tab 3 Callback: Full Benchmark Sheets ──
        @_gpu_decorator(duration=120)
        def _run_benchmark_suite(img_np: Optional[np.ndarray], b_size: int):
            rgb = _ensure_rgb_u8(img_np)
            if rgb is None:
                raise gr.Error("Please upload an image for the benchmark first!")
            out_dir = Path(tempfile.gettempdir()) / "controllable_restoration_gradio" / "benchmark"
            out_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            with _INFER_LOCK:
                if _is_zerogpu():
                    inferencer.ensure_device("cuda")
                res = inferencer.benchmark(
                    image_rgb_u8=rgb,
                    output_dir=str(out_dir),
                    image_stem="gradio_bench",
                    steps=1,
                    benchmark_size=int(b_size),
                )
            dt = time.perf_counter() - t0
            outputs_map = res.get("outputs", {})
            raw_bgr = cv2.imread(outputs_map.get("raw_asis_sweep_png", ""))
            syn_bgr = cv2.imread(outputs_map.get("synthetic_artifact_sweep_png", ""))
            raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB) if raw_bgr is not None else None
            syn_rgb = cv2.cvtColor(syn_bgr, cv2.COLOR_BGR2RGB) if syn_bgr is not None else None
            return (
                raw_rgb,
                syn_rgb,
                f"Benchmark completed in `{dt:.1f}s`! Saved sheets & JSON metrics in `{out_dir}`.",
            )

        run_bench_btn.click(
            _run_benchmark_suite,
            inputs=[bench_input, bench_size_slider],
            outputs=[bench_raw_sheet, bench_synth_sheet, bench_status_md],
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
    """Python-callable launcher ideal for Kaggle / Colab / Jupyter notebooks, local, or HF Spaces."""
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
    parser = argparse.ArgumentParser(description="Launch Gradio Web UI for Controllable Image Restoration (V7)")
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
        help="Optional Hugging Face Model Repo ID (e.g. 'user/repo') to auto-download model_best.pt & feature_corrector_best.pt",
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
