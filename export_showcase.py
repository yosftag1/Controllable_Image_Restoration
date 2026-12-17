"""Multi-Scene, Multi-Modality Web Showcase Exporter for Controllable Image Restoration (V7).

Exports clean, un-annotated WebP (and optional lossless PNG) image sets across diverse scene
categories (`landscapes`, `cities`, `people`, `animals`, `nature`, `night`, `text`, `general`)
and all 10 restoration/control modalities:
  1. `single`       : 10 isolated degradations + clean Latin text restoration
  2. `upscale`      : True 2x Super-Resolution (`--upscale 2`) vs bicubic & HR GT
  3. `compound`     : 4 multi-degradation realistic camera stress tests
  4. `selective`    : 6 orthogonality & identity-lock proofs (fix A, keep B untouched)
  5. `sliders`      : Continuous severity sweeps (0.0 -> 1.0 and -0.8 -> +0.8) for web scrubbers
  6. `detail_scale` : Continuous Stage-1 `detail_scale` progression (0.0 -> 1.0)
  7. `spatial`      : 1-click DINOv2 semantic object masking & FG/BG dual-region control
  8. `ablation`     : Head-to-head Raw SD-Turbo vs Stage-1 vs Stage-2 Vanilla vs +FeatureCorrector
  9. `paired`       : Real paired camera benchmarks (GoPro, HIDE, RealBlur-J, RealSR, TextOCR...)
  10. `wild`        : Unpaired real-world photos

Outputs:
  - `<output_dir>/images/<modality>/<case_id>/*.webp` (clean, un-annotated, ready for drag sliders)
  - `<output_dir>/previews/<modality>/<case_id>_sheet.png` (annotated QA contact sheets with zooms)
  - `<output_dir>/showcase_manifest.json` (structured index for GitHub Pages `docs/index.html`)
  - `<output_dir>/GALLERY.md` (human-readable gallery & metrics summary)
"""

import argparse
import gc
import inspect
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import zipfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

if "/kaggle/working/Controllable_Image_Restoration" not in sys.path:
    sys.path.insert(0, "/kaggle/working/Controllable_Image_Restoration")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np
from PIL import Image

from config import Config
from data.selective_dataset import SelectiveDegradationPipeline, render_text_overlay
from evaluate_comprehensive import discover_all_paired_benchmarks
from utils.calibration_profiles import resolve_simple_controls
from utils.eval_metrics import (
    MetricSuite,
    compute_mae_u8,
    compute_masked_metrics,
    compute_max_abs_diff_u8,
    compute_psnr_y,
)
from utils.eval_reporting import render_comparison_grid, render_diff_heatmap
from utils.semantic_mask import render_mask_overlay_preview

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

CANONICAL_CATEGORIES: Tuple[str, ...] = (
    "landscapes",
    "cities",
    "people",
    "animals",
    "nature",
    "night",
    "text",
    "general",
)

ALL_MODALITIES: Tuple[str, ...] = (
    "single",
    "upscale",
    "compound",
    "selective",
    "sliders",
    "detail_scale",
    "spatial",
    "ablation",
    "paired",
    "wild",
)

_CATEGORY_KEYWORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("people", ("people", "person", "portrait", "face", "human", "pedestrian", "crowd", "woman", "man", "child", "hide", "freckles")),
    ("animals", ("animal", "wildlife", "bird", "macaw", "dog", "cat", "fox", "deer", "horse", "lion", "tiger", "fish", "pet", "insect", "monkey", "macaque", "owl", "panda", "wolf", "kingfisher", "parrot", "peacock")),
    ("night", ("night", "dark", "neon", "lowlight", "low_light", "realblur", "dusk", "twilight", "midnight", "aurora", "milky", "shibuya")),
    ("text", ("text", "sign", "ocr", "book", "doc", "storefront", "billboard", "poster", "street_sign", "marquee", "cinema", "theater", "diner", "cafe")),
    ("cities", ("city", "cities", "urban", "building", "street", "arch", "architecture", "bridge", "tower", "downtown", "village", "gopro", "venice", "library", "havana", "vintage_car")),
    ("landscapes", ("landscape", "mountain", "sunset", "sunrise", "valley", "lake", "ocean", "sea", "beach", "coast", "sky", "water", "desert", "canyon", "dune", "lofoten", "fjord")),
    ("nature", ("nature", "plant", "grass", "forest", "flower", "leaf", "leaves", "tree", "botanical", "macro", "garden", "moss", "wood", "sakura", "cherry", "bamboo")),
)

_SHOWCASE_CAT_TO_PROFILE: Dict[str, str] = {
    "text": "text_signage",
    "people": "portraits",
    "animals": "wildlife_fur",
    "nature": "nature_landscape",
    "landscapes": "nature_landscape",
    "cities": "cities_architecture",
    "night": "night_lowlight",
    "general": "general",
}


def _calibrated_restore_kwargs(
    cat: str,
    severity: str,
    action_spec: str,
    upscale: int,
    has_corrector: bool,
    is_tone_only: bool = False,
) -> Dict[str, Any]:
    """Resolve human-calibrated 1.5x/2.0x SS, pre-denoise, detail_scale & Stage-2 settings."""
    case_k = _SHOWCASE_CAT_TO_PROFILE.get(str(cat or "general").lower(), "general")
    prob_k = "tone_only" if is_tone_only else ("upscale_2x" if int(upscale) > 1 else "auto_clean")
    cfg = resolve_simple_controls(
        case_key=case_k,
        problem_key=prob_k,
        severity=severity,
        detail_pct=None,
        strength_pct=100.0,
        fast_mode=False,
        has_feature_corrector=has_corrector,
    )
    has_denoise = "denoise" in str(action_spec or "").lower() or str(action_spec or "").strip().lower() == "all"
    kw: Dict[str, Any] = {
        "detail_scale": float(cfg["detail_scale"]),
        "steps": int(cfg["steps"]),
        "step_mode": str(cfg["step_mode"]),
        "skip_preserve": float(cfg["skip_preserve"]),
        "unsharp_amount": float(cfg["unsharp_amount"]),
        "supersample_scale": 1.0 if int(upscale) > 1 else float(cfg["supersample_scale"]),
        "supersample_2x": bool(int(upscale) == 1 and float(cfg["supersample_scale"]) >= 1.99),
        "pre_denoise_1x": bool(cfg["pre_denoise_1x"] and has_denoise),
    }
    if float(cfg["gen_refine_strength"]) > 1e-4 and has_corrector:
        kw.update(
            {
                "gen_refine_strength": float(cfg["gen_refine_strength"]),
                "structure_lock": float(cfg["gen_structure_lock"]),
                "gen_steps": int(cfg["gen_refine_steps"]),
                "corrector_strength": float(cfg["gen_corrector_strength"]),
            }
        )
    return kw

# -----------------------------------------------------------------------------
# Modality Definitions
# -----------------------------------------------------------------------------

SINGLE_SHOWCASE_REGIMES: List[Dict[str, Any]] = [
    {
        "name": "denoise_high_iso",
        "title": "High-ISO Sensor Denoising",
        "state": {"denoise": 0.80},
        "action": "denoise=1.0",
        "is_detail": False,
        "noise_mode": 1,
        "preferred_cats": ("night", "people", "animals", "cities"),
    },
    {
        "name": "deartifact_jpeg",
        "title": "Heavy JPEG & Sky Banding Cleanup",
        "state": {"deartifact": 0.80},
        "action": "deartifact=1.0",
        "is_detail": True,
        "artifact_mode": 2,
        "preferred_cats": ("landscapes", "cities", "nature", "animals"),
    },
    {
        "name": "deblur_motion",
        "title": "Curved Camera-Shake Motion Deblur",
        "state": {"deblur_motion": 0.78},
        "action": "deblur_motion=1.0",
        "is_detail": True,
        "preferred_cats": ("cities", "people", "animals", "landscapes"),
    },
    {
        "name": "super_resolution",
        "title": "Blind Super-Resolution Detail Recovery",
        "state": {"super_resolution": 0.80},
        "action": "super_resolution=1.0",
        "is_detail": True,
        "sr_mode": 0,
        "preferred_cats": ("animals", "cities", "nature", "landscapes"),
    },
    {
        "name": "dehaze",
        "title": "Atmospheric Haze & Fog Removal",
        "state": {"dehaze": 0.72},
        "action": "dehaze=1.0",
        "is_detail": True,
        "preferred_cats": ("landscapes", "cities", "nature", "general"),
    },
    {
        "name": "exposure_brighten",
        "title": "Low-Light Shadow Exposure Recovery (+0.75)",
        "state": {"exposure": -0.75},
        "action": "exposure=0.75",
        "is_detail": False,
        "preferred_cats": ("night", "cities", "people", "landscapes"),
    },
    {
        "name": "exposure_darken",
        "title": "Overexposed Highlight Recovery (-0.70)",
        "state": {"exposure": 0.70},
        "action": "exposure=-0.70",
        "is_detail": False,
        "preferred_cats": ("landscapes", "nature", "cities", "animals"),
    },
    {
        "name": "warmth_cool",
        "title": "Tungsten Yellow Cast Removal (-0.70 Cool)",
        "state": {"warmth": 0.70},
        "action": "warmth=-0.70",
        "is_detail": False,
        "preferred_cats": ("cities", "people", "night", "general"),
    },
    {
        "name": "warmth_warm",
        "title": "Cold Blue Cast Correction (+0.70 Warm)",
        "state": {"warmth": -0.70},
        "action": "warmth=0.70",
        "is_detail": False,
        "preferred_cats": ("landscapes", "nature", "animals", "cities"),
    },
    {
        "name": "text_degraded",
        "title": "Degraded Typography & Signage Recovery",
        "state": {"super_resolution": 0.75, "deartifact": 0.50},
        "action": "super_resolution=1.0,deartifact=0.7",
        "is_detail": True,
        "render_text": True,
        "preferred_cats": ("text", "cities", "general", "landscapes"),
    },
]

COMPOUND_SHOWCASE_PRESETS: List[Dict[str, Any]] = [
    {
        "name": "night_handheld",
        "title": "Night Handheld (Dark + Heavy ISP Noise + Motion Shake)",
        "state": {"denoise": 0.75, "deblur_motion": 0.72, "exposure": -0.65},
        "action": "denoise=1.0,deblur_motion=1.0,exposure=0.65",
        "preferred_cats": ("night", "cities", "people", "landscapes"),
    },
    {
        "name": "web_torture",
        "title": "Compressed Web Photo (Low-Res + Heavy JPEG + Noise + Cool Cast)",
        "state": {"denoise": 0.45, "deartifact": 0.80, "super_resolution": 0.75, "warmth": -0.45},
        "action": "denoise=0.7,deartifact=1.0,super_resolution=1.0,warmth=0.45",
        "preferred_cats": ("animals", "people", "cities", "nature"),
    },
    {
        "name": "hazy_lowres",
        "title": "Hazy Low-Res Landscape (Fog + Softness + Banding + Warm Cast)",
        "state": {"dehaze": 0.65, "super_resolution": 0.60, "deartifact": 0.55, "warmth": 0.50},
        "action": "dehaze=1.0,super_resolution=1.0,deartifact=0.8,warmth=-0.50",
        "preferred_cats": ("landscapes", "cities", "nature", "general"),
    },
    {
        "name": "mild_everyday",
        "title": "Everyday Snapshot Polish (Mild Noise + Mild JPEG + Softness)",
        "state": {"denoise": 0.35, "deartifact": 0.40, "super_resolution": 0.40},
        "action": "denoise=1.0,deartifact=1.0,super_resolution=1.0",
        "preferred_cats": ("people", "animals", "nature", "cities"),
    },
]

SELECTIVE_SHOWCASE_SCENARIOS: List[Dict[str, Any]] = [
    {
        "name": "night_keep_motion_blur",
        "title": "Night Action Shot: Denoise + Brighten, KEEP Motion Blur",
        "state": {"denoise": 0.75, "deblur_motion": 0.72, "exposure": -0.65},
        "selective_action": "denoise=1.0,exposure=0.65,deblur_motion=0.0",
        "full_action": "denoise=1.0,exposure=0.65,deblur_motion=1.0",
        "preferred_cats": ("night", "cities", "people", "animals"),
    },
    {
        "name": "sr_keep_haze",
        "title": "Misty Morning: Sharpen Details, KEEP Atmospheric Haze",
        "state": {"dehaze": 0.68, "super_resolution": 0.72},
        "selective_action": "super_resolution=1.0,dehaze=0.0",
        "full_action": "super_resolution=1.0,dehaze=1.0",
        "preferred_cats": ("landscapes", "nature", "cities", "general"),
    },
    {
        "name": "denoise_keep_warmth",
        "title": "Golden-Hour Grain Cleanup: Denoise ONLY, KEEP Warm Sunset Cast",
        "state": {"denoise": 0.75, "warmth": 0.62},
        "selective_action": "denoise=1.0,warmth=0.0",
        "full_action": "denoise=1.0,warmth=-0.62",
        "preferred_cats": ("landscapes", "people", "animals", "cities"),
    },
    {
        "name": "dejpeg_keep_blur",
        "title": "DeJPEG ONLY: Strip Compression Blocks, KEEP Artistic Motion",
        "state": {"deartifact": 0.80, "deblur_motion": 0.68},
        "selective_action": "deartifact=1.0,deblur_motion=0.0",
        "full_action": "deartifact=1.0,deblur_motion=1.0",
        "preferred_cats": ("cities", "animals", "people", "landscapes"),
    },
    {
        "name": "artistic_golden_grade",
        "title": "Pure Radiometric Grade: Golden Hour (+0.25 Exp, +0.50 Warm) on Clean Photo",
        "state": {},
        "selective_action": "exposure=0.25,warmth=0.50",
        "full_action": "none",
        "preferred_cats": ("landscapes", "cities", "nature", "people"),
    },
    {
        "name": "identity_lock",
        "title": "Zero-Action Identity Lock (`action='none'` -> 0.00 px Change)",
        "state": {"denoise": 0.60, "deblur_motion": 0.60},
        "selective_action": "none",
        "full_action": "all",
        "preferred_cats": ("animals", "cities", "people", "landscapes"),
    },
]

SLIDER_SWEEP_AXES: List[Dict[str, Any]] = [
    {
        "axis": "denoise",
        "title": "Continuous Denoise Slider (0.0 -> 1.0)",
        "state": {"denoise": 0.82},
        "steps": [0.0, 0.25, 0.50, 0.75, 1.0],
        "preferred_cats": ("night", "people", "animals"),
    },
    {
        "axis": "deblur_motion",
        "title": "Continuous Motion Deblur Slider (0.0 -> 1.0)",
        "state": {"deblur_motion": 0.80},
        "steps": [0.0, 0.25, 0.50, 0.75, 1.0],
        "preferred_cats": ("cities", "people", "animals"),
    },
    {
        "axis": "super_resolution",
        "title": "Continuous Super-Resolution Slider (0.0 -> 1.0)",
        "state": {"super_resolution": 0.82},
        "steps": [0.0, 0.25, 0.50, 0.75, 1.0],
        "preferred_cats": ("animals", "cities", "nature"),
    },
    {
        "axis": "dehaze",
        "title": "Continuous Dehaze Slider (0.0 -> 1.0)",
        "state": {"dehaze": 0.75},
        "steps": [0.0, 0.25, 0.50, 0.75, 1.0],
        "preferred_cats": ("landscapes", "cities", "nature"),
    },
    {
        "axis": "exposure",
        "title": "Bidirectional Exposure Control (-0.80 <-> +0.80)",
        "state": {},
        "steps": [-0.80, -0.40, 0.0, 0.40, 0.80],
        "preferred_cats": ("landscapes", "cities", "night"),
    },
    {
        "axis": "warmth",
        "title": "Bidirectional White Balance / Warmth (-0.80 Cool <-> +0.80 Warm)",
        "state": {},
        "steps": [-0.80, -0.40, 0.0, 0.40, 0.80],
        "preferred_cats": ("landscapes", "nature", "people"),
    },
]


# -----------------------------------------------------------------------------
# Helpers: I/O, Categorization, Salient Point & Diversity Sampling
# -----------------------------------------------------------------------------


def _sanitize_id(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(text)).strip("_") or "item"


def _read_rgb(path: Path) -> Optional[np.ndarray]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _resize_for_showcase(rgb_u8: np.ndarray, max_side: int = 640, mult: int = 8) -> np.ndarray:
    """Aspect-preserving resize with dimensions snapped cleanly to multiples of `mult`."""
    h, w = rgb_u8.shape[:2]
    max_side = max(mult * 4, int(max_side))
    if max(h, w) > max_side:
        scale = float(max_side) / float(max(h, w))
        nh = max(mult * 2, int(round(h * scale / mult)) * mult)
        nw = max(mult * 2, int(round(w * scale / mult)) * mult)
        return cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA)
    nh = max(mult * 2, (h // mult) * mult)
    nw = max(mult * 2, (w // mult) * mult)
    if nh != h or nw != w:
        y0 = (h - nh) // 2
        x0 = (w - nw) // 2
        return rgb_u8[y0 : y0 + nh, x0 : x0 + nw].copy()
    return rgb_u8


def _save_showcase_image(
    rgb_u8: np.ndarray,
    base_path_no_ext: Path,
    out_root: Path,
    save_png: bool = False,
    webp_quality: int = 92,
) -> str:
    """Save clean un-annotated WebP (and optional PNG) and return path relative to `out_root`."""
    base_path_no_ext.parent.mkdir(parents=True, exist_ok=True)
    webp_path = Path(f"{base_path_no_ext}.webp")
    pil_im = Image.fromarray(rgb_u8)
    pil_im.save(str(webp_path), format="WEBP", quality=int(webp_quality), method=4)
    if save_png:
        png_path = Path(f"{base_path_no_ext}.png")
        pil_im.save(str(png_path), format="PNG")
    return str(webp_path.relative_to(out_root))


def _save_preview_png(rgb_u8: np.ndarray, out_path: Path, out_root: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))
    return str(out_path.relative_to(out_root))


def infer_scene_category(path: Path) -> str:
    """Infer a canonical scene category from parent directories and filename."""
    parts_lower = " ".join([p.lower() for p in path.parts[-3:]])
    stem_lower = path.stem.lower()
    haystack = f"{parts_lower} {stem_lower}"
    for cat, kws in _CATEGORY_KEYWORDS:
        for kw in kws:
            if re.search(rf"(^|[^a-z0-9]){re.escape(kw)}([^a-z0-9]|$)", haystack) or kw in stem_lower:
                return cat
    return "general"


def _collect_image_paths(root: Path) -> List[Path]:
    if root.is_file() and root.suffix.lower() in IMAGE_EXTS:
        return [root]
    if not root.is_dir():
        return []
    out: List[Path] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            out.append(p)
    return out


def _image_diversity_descriptor(rgb_u8: np.ndarray) -> np.ndarray:
    """Lightweight 4D visual signature (brightness, saturation, edge density, warm-cool balance)."""
    small = cv2.resize(rgb_u8, (96, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = float(np.mean(np.sqrt(gx * gx + gy * gy)))
    r_m = float(small[:, :, 0].mean()) / 255.0
    b_m = float(small[:, :, 2].mean()) / 255.0
    return np.array([float(hsv[:, :, 2].mean()), float(hsv[:, :, 1].mean()), edge * 4.0, r_m - b_m], dtype=np.float32)


def _select_diverse_subset(
    candidates: List[Tuple[Path, np.ndarray]],
    k: int,
) -> List[Tuple[Path, np.ndarray]]:
    """Farthest-point greedy selection in lightweight visual descriptor space."""
    if len(candidates) <= k:
        return candidates
    descs = [_image_diversity_descriptor(im) for _, im in candidates]
    # Start with sharpest/richest image
    start_idx = int(np.argmax([d[2] + 0.3 * d[1] for d in descs]))
    chosen = [start_idx]
    chosen_set = {start_idx}
    while len(chosen) < k:
        best_idx = -1
        best_dist = -1.0
        for idx, d in enumerate(descs):
            if idx in chosen_set:
                continue
            min_d = min(float(np.linalg.norm(d - descs[c])) for c in chosen)
            if min_d > best_dist:
                best_dist = min_d
                best_idx = idx
        if best_idx < 0:
            break
        chosen.append(best_idx)
        chosen_set.add(best_idx)
    return [candidates[i] for i in chosen]


def _make_synthetic_fallback_scenes(eval_size: int) -> Dict[str, List[Tuple[str, np.ndarray]]]:
    """Deterministic fallback scenes used only in `--mock` mode when no directories are passed."""
    sz = max(64, int(eval_size))
    out: Dict[str, List[Tuple[str, np.ndarray]]] = {}
    for c_idx, cat in enumerate(("landscapes", "cities", "people", "animals", "nature", "night")):
        rng = np.random.default_rng(100 + c_idx)
        y = np.linspace(0.0, 1.0, sz, dtype=np.float32)[:, None]
        x = np.linspace(0.0, 1.0, sz, dtype=np.float32)[None, :]
        r = np.clip(0.25 + 0.55 * x + 0.2 * np.sin(10.0 * y + c_idx), 0.0, 1.0)
        g = np.clip(0.20 + 0.55 * y + 0.2 * np.cos(8.0 * x + c_idx), 0.0, 1.0)
        b = np.clip(0.30 + 0.45 * (1.0 - x) + 0.15 * np.sin(12.0 * (x + y)), 0.0, 1.0)
        img = np.stack([r, g, b], axis=-1)
        img = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
        cv2.rectangle(img, (sz // 5, sz // 5), (4 * sz // 5, 4 * sz // 5), (240, 210, 160), 2)
        cv2.circle(img, (sz // 2, sz // 2), sz // 6, (int(rng.integers(80, 230)), 180, 230), -1)
        out[cat] = [(f"mock_{cat}_01", img)]
    return out


def discover_categorized_scenes(
    scenes_dir: Optional[str] = None,
    val_root: Optional[str] = None,
    scenes_per_category: int = 2,
    eval_size: int = 640,
    mock: bool = False,
) -> Dict[str, List[Tuple[str, np.ndarray]]]:
    """Collect and categorize clean HR scenes across custom folders, OST, and DIV2K/Flickr2K."""
    by_cat_paths: Dict[str, List[Path]] = {c: [] for c in CANONICAL_CATEGORIES}
    seen_paths = set()

    for raw_arg in (scenes_dir, val_root):
        if not raw_arg:
            continue
        for root_str in [s.strip() for s in str(raw_arg).split(",") if s.strip()]:
            root = Path(root_str)
            for p in _collect_image_paths(root):
                rp = str(p.resolve())
                if rp in seen_paths:
                    continue
                seen_paths.add(rp)
                cat = infer_scene_category(p)
                by_cat_paths[cat].append(p)

    # Cap per-category decode work (sample evenly from huge folders like 10k OST) before diversity pick
    selected: Dict[str, List[Tuple[str, np.ndarray]]] = {}
    max_probe = max(12, int(scenes_per_category) * 6)
    for cat in CANONICAL_CATEGORIES:
        paths = by_cat_paths[cat]
        if not paths:
            continue
        if len(paths) > max_probe:
            idxs = np.linspace(0, len(paths) - 1, max_probe, dtype=int)
            paths = [paths[int(i)] for i in idxs]
        decoded: List[Tuple[Path, np.ndarray]] = []
        for p in paths:
            im = _read_rgb(p)
            if im is not None and min(im.shape[:2]) >= 64:
                decoded.append((p, _resize_for_showcase(im, max_side=eval_size, mult=8)))
        if decoded:
            picked = _select_diverse_subset(decoded, k=int(scenes_per_category))
            selected[cat] = [(_sanitize_id(p.stem), im) for p, im in picked]

    if not selected and mock:
        return _make_synthetic_fallback_scenes(eval_size=eval_size)
    return selected


def _pick_scene_for_prefs(
    scenes_by_cat: Dict[str, List[Tuple[str, np.ndarray]]],
    preferred_cats: Sequence[str],
    cursor_by_cat: Dict[str, int],
) -> Optional[Tuple[str, str, np.ndarray]]:
    """Pick a scene prioritizing `preferred_cats` and rotating through available items."""
    order = list(preferred_cats) + [c for c in CANONICAL_CATEGORIES if c not in preferred_cats]
    for cat in order:
        items = scenes_by_cat.get(cat)
        if items:
            idx = cursor_by_cat.get(cat, 0) % len(items)
            cursor_by_cat[cat] = idx + 1
            stem, img = items[idx]
            return cat, stem, img
    return None


def _round_robin_scenes(
    scenes_by_cat: Dict[str, List[Tuple[str, np.ndarray]]],
    max_total: int,
) -> List[Tuple[str, str, np.ndarray]]:
    """Collect up to `max_total` scenes rotating across all populated categories."""
    cats = [c for c in CANONICAL_CATEGORIES if scenes_by_cat.get(c)]
    out: List[Tuple[str, str, np.ndarray]] = []
    depth = 0
    while len(out) < max_total and cats:
        added = False
        for c in cats:
            items = scenes_by_cat[c]
            if depth < len(items):
                stem, img = items[depth]
                out.append((c, stem, img))
                added = True
                if len(out) >= max_total:
                    break
        if not added:
            break
        depth += 1
    return out


def find_salient_click_point(rgb_u8: np.ndarray) -> Tuple[int, int]:
    """Find a high-detail foreground pixel inside the central [0.22..0.78] region for 1-click masks."""
    h, w = rgb_u8.shape[:2]
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    smooth = cv2.GaussianBlur(mag, (0, 0), sigmaX=max(5.0, min(h, w) * 0.04))

    y0, y1 = int(h * 0.22), max(int(h * 0.22) + 1, int(h * 0.78))
    x0, x1 = int(w * 0.22), max(int(w * 0.22) + 1, int(w * 0.78))
    sub = smooth[y0:y1, x0:x1]
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return int(x0 + ix), int(y0 + iy)


def _parse_click_points(raw: Optional[str]) -> Dict[str, Tuple[float, float]]:
    out: Dict[str, Tuple[float, float]] = {}
    if not raw:
        return out
    for item in str(raw).split(";"):
        item = item.strip()
        if "=" not in item:
            continue
        stem, xy_str = item.split("=", 1)
        parts = [p.strip() for p in xy_str.split(",")]
        if len(parts) == 2:
            out[_sanitize_id(stem.strip())] = (float(parts[0]), float(parts[1]))
    return out


def _auto_discover_kaggle_paths() -> Tuple[Optional[str], Optional[str]]:
    """Auto-discover DIV2K_valid/OST clean roots and GoPro/HIDE/RealBlur paired roots on Kaggle."""
    kaggle_in = Path("/kaggle/input")
    if not kaggle_in.is_dir():
        return None, None
    val_roots: List[str] = []
    paired_roots: List[str] = []
    for p in sorted(kaggle_in.rglob("*")):
        if not p.is_dir():
            continue
        low = p.name.lower()
        if low in ("div2k_valid", "div2k_valid_hr", "ost", "ost300"):
            val_roots.append(str(p))
        elif low in ("gopro", "hide", "realblur_j", "textocr", "realsr"):
            paired_roots.append(str(p.parent))
    v_str = ",".join(sorted(set(val_roots))) if val_roots else None
    p_str = ",".join(sorted(set(paired_roots))) if paired_roots else None
    return v_str, p_str


# -----------------------------------------------------------------------------
# Inference Adapter (Real Model or Offline Dummy Runner)
# -----------------------------------------------------------------------------


class ShowcaseRunner:
    """Unified restoration & 1-click masking interface supporting real PyTorch or offline mock runs."""

    def __init__(
        self,
        inferencer: Any = None,
        config: Optional[Config] = None,
        custom_fn: Optional[Callable[..., np.ndarray]] = None,
        has_feature_corrector: bool = False,
        tile_size: int = 512,
        tile_overlap: int = 96,
        seed: int = 42,
        s2_strength: float = 0.25,
        s2_steps: int = 1,
        s2_lock: float = 0.75,
        s2_guidance: float = 0.25,
        s2_corrector_strength: float = 0.85,
        use_calibrated: bool = False,
    ):
        self.inferencer = inferencer
        self.config = config or (inferencer.config if inferencer is not None else Config())
        self.custom_fn = custom_fn
        self.use_calibrated = bool(use_calibrated)
        self.has_feature_corrector = (
            bool(inferencer.refiner.feature_corrector is not None)
            if inferencer is not None
            else bool(has_feature_corrector)
        )
        self.tile_size = int(tile_size)
        self.tile_overlap = int(tile_overlap)
        self.seed = int(seed)
        self.s2_kwargs: Dict[str, Any] = {
            "gen_refine_strength": float(s2_strength),
            "gen_steps": int(s2_steps),
            "structure_lock": float(s2_lock),
            "pnp_lock": 0.0,
            "guidance_scale": float(s2_guidance),
            "corrector_strength": float(s2_corrector_strength),
        }

    def restore(
        self,
        rgb_u8: np.ndarray,
        action: str = "all",
        bg_action: str = "none",
        mask_2d: Optional[np.ndarray] = None,
        detail_scale: float = 0.65,
        upscale: int = 1,
        gen_refine_strength: float = 0.0,
        gen_steps: int = 1,
        structure_lock: float = 0.75,
        pnp_lock: float = 0.0,
        guidance_scale: float = 0.25,
        corrector_strength: float = 0.85,
        bypass_trained: bool = False,
        steps: int = 1,
        step_mode: str = "legacy",
        skip_preserve: float = 0.0,
        supersample_2x: bool = False,
        unsharp_amount: float = 0.0,
        supersample_scale: float = 1.0,
        pre_denoise_1x: bool = False,
        corrector_up1_scale: float = 1.0,
        corrector_up2_scale: float = 1.0,
        corrector_schedule: str = "constant",
        gen_sampler: str = "ancestral",
        skip_vae_strength: float = 0.0,
        skip_vae_edge_mask: bool = True,
    ) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        if self.custom_fn is not None:
            src_in = rgb_u8
            if int(upscale) > 1:
                h0, w0 = rgb_u8.shape[:2]
                src_in = cv2.resize(rgb_u8, (w0 * int(upscale), h0 * int(upscale)), interpolation=cv2.INTER_CUBIC)
            cb_kwargs: Dict[str, Any] = {
                "action": action,
                "bg_action": bg_action,
                "mask_2d": mask_2d,
                "detail_scale": detail_scale,
                "gen_refine_strength": gen_refine_strength,
                "corrector_strength": corrector_strength,
                "bypass_trained": bypass_trained,
            }
            extra_kwargs = {
                "steps": int(steps),
                "step_mode": str(step_mode),
                "skip_preserve": float(skip_preserve),
                "supersample_2x": bool(supersample_2x),
                "unsharp_amount": float(unsharp_amount),
                "supersample_scale": float(supersample_scale),
                "pre_denoise_1x": bool(pre_denoise_1x),
                "corrector_up1_scale": float(corrector_up1_scale),
                "corrector_up2_scale": float(corrector_up2_scale),
                "corrector_schedule": str(corrector_schedule),
                "gen_sampler": str(gen_sampler),
                "skip_vae_strength": float(skip_vae_strength),
                "skip_vae_edge_mask": bool(skip_vae_edge_mask),
            }
            sig = inspect.signature(self.custom_fn)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            for ek, ev in extra_kwargs.items():
                if has_var_kw or ek in sig.parameters:
                    cb_kwargs[ek] = ev
            out = self.custom_fn(src_in, **cb_kwargs)
            return out, (time.perf_counter() - t0) * 1000.0

        assert self.inferencer is not None
        out, _, _ = self.inferencer.restore(
            image_rgb_u8=rgb_u8,
            action=action,
            bg_action=bg_action,
            mask_2d=mask_2d,
            steps=int(steps),
            fidelity_scale=1.0,
            detail_scale=float(detail_scale),
            tile_size=self.tile_size,
            tile_overlap=self.tile_overlap,
            upscale=int(upscale),
            gen_refine_strength=float(gen_refine_strength),
            gen_prompt="",
            gen_structure_lock=float(structure_lock),
            gen_refine_steps=int(gen_steps),
            gen_seed=self.seed,
            bypass_trained=bool(bypass_trained),
            gen_guidance_scale=float(guidance_scale),
            gen_adaptive_strength=True,
            gen_pnp_lock=float(pnp_lock),
            gen_corrector_strength=float(corrector_strength if self.has_feature_corrector else 0.0),
            step_mode=str(step_mode),
            skip_preserve=float(skip_preserve),
            supersample_2x=bool(supersample_2x),
            unsharp_amount=float(unsharp_amount),
            supersample_scale=float(supersample_scale),
            pre_denoise_1x=bool(pre_denoise_1x),
            gen_corrector_up1_scale=float(corrector_up1_scale),
            gen_corrector_up2_scale=float(corrector_up2_scale),
            gen_corrector_schedule=str(corrector_schedule),
            gen_sampler=str(gen_sampler),
            gen_skip_vae_strength=float(skip_vae_strength),
            gen_skip_vae_edge_mask=bool(skip_vae_edge_mask),
        )
        return out, (time.perf_counter() - t0) * 1000.0

    def extract_click_mask(self, rgb_u8: np.ndarray, point_xy: Tuple[float, float], feather_sigma: float = 6.0) -> np.ndarray:
        if self.inferencer is not None:
            import torch
            from utils.semantic_mask import extract_one_click_semantic_mask

            src_t = (
                torch.from_numpy(rgb_u8.astype(np.float32) / 255.0)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.inferencer.device)
            )
            return extract_one_click_semantic_mask(
                self.inferencer.model.semantic_encoder,
                src_t,
                point_xy=point_xy,
                threshold=None,
                feather_sigma=float(feather_sigma),
            )
        # Offline fallback: smooth elliptical foreground mask centered on `point_xy`
        h, w = rgb_u8.shape[:2]
        cx, cy = float(point_xy[0]), float(point_xy[1])
        if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and (cx < 1.0 or cy < 1.0):
            cx, cy = cx * w, cy * h
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(mask, (int(round(cx)), int(round(cy))), (max(12, w // 4), max(12, h // 4)), 0, 0, 360, 1.0, -1)
        if feather_sigma > 0.0:
            mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=float(feather_sigma), sigmaY=float(feather_sigma))
        return np.clip(mask, 0.0, 1.0)


# -----------------------------------------------------------------------------
# Modality Exporters
# -----------------------------------------------------------------------------


def _eval_variant_metrics(
    metrics: Optional[MetricSuite],
    pred_u8: np.ndarray,
    gt_u8: Optional[np.ndarray],
    src_u8: Optional[np.ndarray],
    rt_ms: float,
    compute_nr: bool = True,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {"runtime_ms": round(float(rt_ms), 1)}
    if metrics is None:
        if gt_u8 is not None and gt_u8.shape == pred_u8.shape:
            row["psnr_y"] = round(float(compute_psnr_y(pred_u8, gt_u8)), 3)
        return row
    if gt_u8 is not None and gt_u8.shape == pred_u8.shape:
        m = metrics.evaluate_pair(pred_u8, gt_u8, src_u8=src_u8, compute_nr=compute_nr)
    else:
        m = metrics.evaluate_no_reference(pred_u8) if compute_nr else {}
    for k, v in m.items():
        if isinstance(v, (int, float)) and np.isfinite(v):
            row[k] = round(float(v), 4)
    return row


def _fmt_panel_footer(m: Dict[str, Any]) -> Tuple[str, str]:
    p1_parts = []
    if "psnr_y" in m:
        p1_parts.append(f"PSNR-Y {m['psnr_y']:.2f}dB")
    if "lpips" in m:
        p1_parts.append(f"LPIPS {m['lpips']:.3f}")
    p2_parts = []
    if "musiq" in m:
        p2_parts.append(f"MUSIQ {m['musiq']:.1f}")
    if "runtime_ms" in m and m["runtime_ms"] > 0:
        p2_parts.append(f"{m['runtime_ms']:.0f}ms")
    return " | ".join(p1_parts), " | ".join(p2_parts)


def _apply_degradation_state(
    pipeline: SelectiveDegradationPipeline,
    clean_u8: np.ndarray,
    state_dict: Dict[str, float],
    rng: np.random.Generator,
    overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Any, np.ndarray]:
    h, w = clean_u8.shape[:2]
    params = pipeline.sample_params(h, w, rng=rng)
    if overrides:
        for k in ("noise_mode", "artifact_mode", "sr_mode"):
            if k in overrides:
                setattr(params, k, int(overrides[k]))
    s_vec = np.zeros(pipeline.config.NUM_ACTIONS, dtype=np.float32)
    for k_deg, val in state_dict.items():
        if k_deg in pipeline.type_to_idx:
            s_vec[pipeline.type_to_idx[k_deg]] = float(val)
    deg_u8 = pipeline.render_with_params(clean_u8, s_vec, params) if np.any(np.abs(s_vec) > 1e-4) else clean_u8.copy()
    return deg_u8, params, s_vec


def export_single_modality(
    scenes_by_cat: Dict[str, List[Tuple[str, np.ndarray]]],
    pipeline: SelectiveDegradationPipeline,
    runner: ShowcaseRunner,
    metrics: Optional[MetricSuite],
    out_root: Path,
    save_png: bool,
    save_previews: bool,
    seed: int,
    debug: bool,
    scenes_per_regime: int = 1,
) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    cursor: Dict[str, int] = {}
    regimes = SINGLE_SHOWCASE_REGIMES[:3] if debug else SINGLE_SHOWCASE_REGIMES
    n_per = 1 if debug else max(1, int(scenes_per_regime or 1))

    for r_idx, reg in enumerate(regimes):
        is_tone = reg["name"].startswith("exposure_") or reg["name"].startswith("warmth_")
        for rep_idx in range(n_per):
            picked = _pick_scene_for_prefs(scenes_by_cat, reg["preferred_cats"], cursor)
            if picked is None:
                continue
            cat, stem, clean_base = picked
            rng = np.random.default_rng(seed + 100 + r_idx * 17 + rep_idx * 101)
            clean_u8 = (
                render_text_overlay(clean_base, rng=rng)
                if (reg.get("render_text") and cat != "text")
                else clean_base
            )
            deg_u8, _, _ = _apply_degradation_state(pipeline, clean_u8, reg["state"], rng, overrides=reg)

            case_id = _sanitize_id(f"{cat}__{stem}__{reg['name']}")
            case_dir = out_root / "images" / "single" / case_id
            img_paths: Dict[str, str] = {
                "input": _save_showcase_image(deg_u8, case_dir / "input", out_root, save_png=save_png),
                "gt": _save_showcase_image(clean_u8, case_dir / "gt", out_root, save_png=save_png),
            }
            var_metrics: Dict[str, Dict[str, Any]] = {
                "input": _eval_variant_metrics(metrics, deg_u8, clean_u8, deg_u8, 0.0, compute_nr=True),
            }
            panels = [("Input", deg_u8, *_fmt_panel_footer(var_metrics["input"]))]

            s1_bal, rt1 = runner.restore(deg_u8, action=reg["action"], detail_scale=0.65)
            img_paths["stage1_d065"] = _save_showcase_image(s1_bal, case_dir / "stage1_d065", out_root, save_png=save_png)
            var_metrics["stage1_d065"] = _eval_variant_metrics(metrics, s1_bal, clean_u8, deg_u8, rt1)
            panels.append(("Stage-1 (1x d=0.65)", s1_bal, *_fmt_panel_footer(var_metrics["stage1_d065"])))

            if runner.use_calibrated:
                cal_kw = _calibrated_restore_kwargs(
                    cat=cat,
                    severity="medium",
                    action_spec=reg["action"],
                    upscale=1,
                    has_corrector=runner.has_feature_corrector,
                    is_tone_only=is_tone,
                )
                s1_cal, rt_cal = runner.restore(deg_u8, action=reg["action"], **cal_kw)
                img_paths["calibrated"] = _save_showcase_image(s1_cal, case_dir / "calibrated", out_root, save_png=save_png)
                var_metrics["calibrated"] = _eval_variant_metrics(metrics, s1_cal, clean_u8, deg_u8, rt_cal)
                panels.append(("Calibrated (SS)", s1_cal, *_fmt_panel_footer(var_metrics["calibrated"])))

            if reg.get("is_detail"):
                s1_det, rt2 = runner.restore(deg_u8, action=reg["action"], detail_scale=1.0)
                img_paths["stage1_d100"] = _save_showcase_image(s1_det, case_dir / "stage1_d100", out_root, save_png=save_png)
                var_metrics["stage1_d100"] = _eval_variant_metrics(metrics, s1_det, clean_u8, deg_u8, rt2)
                panels.append(("Stage-1 (1x d=1.0)", s1_det, *_fmt_panel_footer(var_metrics["stage1_d100"])))

                if runner.has_feature_corrector:
                    s2_c, rt3 = runner.restore(
                        deg_u8,
                        action=reg["action"],
                        detail_scale=0.65,
                        **runner.s2_kwargs,
                    )
                    img_paths["stage2_corr"] = _save_showcase_image(s2_c, case_dir / "stage2_corr", out_root, save_png=save_png)
                    var_metrics["stage2_corr"] = _eval_variant_metrics(metrics, s2_c, clean_u8, deg_u8, rt3)
                    panels.append(("Stage-2 +Corrector", s2_c, *_fmt_panel_footer(var_metrics["stage2_corr"])))

            panels.append(("Ground Truth", clean_u8, "Reference", ""))
            preview_rel = None
            if save_previews:
                sheet = render_comparison_grid(
                    title=f"[Single | {cat}] {reg['title']} ({stem})",
                    panels=panels,
                    include_zoom=True,
                    zoom_ref_u8=clean_u8,
                )
                preview_rel = _save_preview_png(sheet, out_root / "previews" / "single" / f"{case_id}_sheet.png", out_root)

            cases.append(
                {
                    "case_id": case_id,
                    "modality": "single",
                    "category": cat,
                    "sub_regime": reg["name"],
                    "title": reg["title"],
                    "action": reg["action"],
                    "width": int(clean_u8.shape[1]),
                    "height": int(clean_u8.shape[0]),
                    "images": img_paths,
                    "preview_sheet": preview_rel,
                    "metrics": var_metrics,
                }
            )
    return cases


def export_upscale_modality(
    scenes_by_cat: Dict[str, List[Tuple[str, np.ndarray]]],
    runner: ShowcaseRunner,
    metrics: Optional[MetricSuite],
    out_root: Path,
    max_cases: int,
    save_png: bool,
    save_previews: bool,
) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    picked_list = _round_robin_scenes(scenes_by_cat, max_total=max_cases)
    for cat, stem, hr_raw in picked_list:
        # Ensure exact even multiples of 16 so 2x downscale -> 2x upscale matches HR GT pixel-for-pixel
        h, w = (hr_raw.shape[0] // 16) * 16, (hr_raw.shape[1] // 16) * 16
        if h < 64 or w < 64:
            continue
        hr_gt = hr_raw[:h, :w].copy()
        lr_in = cv2.resize(hr_gt, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        bicubic = cv2.resize(lr_in, (w, h), interpolation=cv2.INTER_CUBIC)

        case_id = _sanitize_id(f"{cat}__{stem}__sr2x")
        case_dir = out_root / "images" / "upscale" / case_id
        img_paths = {
            "input_lr": _save_showcase_image(lr_in, case_dir / "input_lr", out_root, save_png=save_png),
            "input_bicubic": _save_showcase_image(bicubic, case_dir / "input_bicubic", out_root, save_png=save_png),
            "gt": _save_showcase_image(hr_gt, case_dir / "gt", out_root, save_png=save_png),
        }
        var_metrics: Dict[str, Dict[str, Any]] = {
            "input_bicubic": _eval_variant_metrics(metrics, bicubic, hr_gt, bicubic, 0.0),
        }
        panels = [("2x Bicubic", bicubic, *_fmt_panel_footer(var_metrics["input_bicubic"]))]

        act = "super_resolution=1.0,deartifact=0.3"
        s1_2x, rt1 = runner.restore(lr_in, action=act, detail_scale=0.65, upscale=2)
        img_paths["stage1_2x"] = _save_showcase_image(s1_2x, case_dir / "stage1_2x", out_root, save_png=save_png)
        var_metrics["stage1_2x"] = _eval_variant_metrics(metrics, s1_2x, hr_gt, bicubic, rt1)
        panels.append(("Stage-1 2x SR", s1_2x, *_fmt_panel_footer(var_metrics["stage1_2x"])))

        if runner.use_calibrated:
            cal_kw = _calibrated_restore_kwargs(
                cat=cat,
                severity="sr2x",
                action_spec=act,
                upscale=2,
                has_corrector=runner.has_feature_corrector,
            )
            cal_2x, rt_c = runner.restore(lr_in, action=act, upscale=2, **cal_kw)
            img_paths["calibrated_2x"] = _save_showcase_image(cal_2x, case_dir / "calibrated_2x", out_root, save_png=save_png)
            var_metrics["calibrated_2x"] = _eval_variant_metrics(metrics, cal_2x, hr_gt, bicubic, rt_c)
            panels.append(("Calibrated 2x SR", cal_2x, *_fmt_panel_footer(var_metrics["calibrated_2x"])))

        if runner.has_feature_corrector:
            s2_2x, rt2 = runner.restore(
                lr_in,
                action=act,
                detail_scale=0.65,
                upscale=2,
                **runner.s2_kwargs,
            )
            img_paths["stage2_2x"] = _save_showcase_image(s2_2x, case_dir / "stage2_2x", out_root, save_png=save_png)
            var_metrics["stage2_2x"] = _eval_variant_metrics(metrics, s2_2x, hr_gt, bicubic, rt2)
            panels.append(("Stage-2 2x +Corr", s2_2x, *_fmt_panel_footer(var_metrics["stage2_2x"])))

        panels.append(("HR Ground Truth", hr_gt, "Reference", ""))
        preview_rel = None
        if save_previews:
            sheet = render_comparison_grid(
                title=f"[2x Upscale | {cat}] {stem} ({w // 2}x{h // 2} -> {w}x{h})",
                panels=panels,
                include_zoom=True,
                zoom_ref_u8=hr_gt,
            )
            preview_rel = _save_preview_png(sheet, out_root / "previews" / "upscale" / f"{case_id}_sheet.png", out_root)

        cases.append(
            {
                "case_id": case_id,
                "modality": "upscale",
                "category": cat,
                "sub_regime": "sr2x",
                "title": f"2x Super-Resolution Upscale ({cat})",
                "action": act,
                "width": int(w),
                "height": int(h),
                "images": img_paths,
                "preview_sheet": preview_rel,
                "metrics": var_metrics,
            }
        )
    return cases


def export_compound_modality(
    scenes_by_cat: Dict[str, List[Tuple[str, np.ndarray]]],
    pipeline: SelectiveDegradationPipeline,
    runner: ShowcaseRunner,
    metrics: Optional[MetricSuite],
    out_root: Path,
    save_png: bool,
    save_previews: bool,
    seed: int,
    debug: bool,
    scenes_per_regime: int = 1,
) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    cursor: Dict[str, int] = {}
    presets = COMPOUND_SHOWCASE_PRESETS[:2] if debug else COMPOUND_SHOWCASE_PRESETS
    n_per = 1 if debug else max(1, int(scenes_per_regime or 1))

    for p_idx, preset in enumerate(presets):
        sev_label = "mild" if preset["name"] == "mild_everyday" else "heavy"
        for rep_idx in range(n_per):
            picked = _pick_scene_for_prefs(scenes_by_cat, preset["preferred_cats"], cursor)
            if picked is None:
                continue
            cat, stem, clean_u8 = picked
            rng = np.random.default_rng(seed + 300 + p_idx * 23 + rep_idx * 107)
            deg_u8, _, _ = _apply_degradation_state(pipeline, clean_u8, preset["state"], rng)

            case_id = _sanitize_id(f"{cat}__{stem}__{preset['name']}")
            case_dir = out_root / "images" / "compound" / case_id
            img_paths = {
                "input": _save_showcase_image(deg_u8, case_dir / "input", out_root, save_png=save_png),
                "gt": _save_showcase_image(clean_u8, case_dir / "gt", out_root, save_png=save_png),
            }
            var_metrics = {
                "input": _eval_variant_metrics(metrics, deg_u8, clean_u8, deg_u8, 0.0),
            }
            panels = [("Compound Input", deg_u8, *_fmt_panel_footer(var_metrics["input"]))]

            s1_bal, rt1 = runner.restore(deg_u8, action=preset["action"], detail_scale=0.65)
            img_paths["stage1_d065"] = _save_showcase_image(s1_bal, case_dir / "stage1_d065", out_root, save_png=save_png)
            var_metrics["stage1_d065"] = _eval_variant_metrics(metrics, s1_bal, clean_u8, deg_u8, rt1)
            panels.append(("Stage-1 (1x d=0.65)", s1_bal, *_fmt_panel_footer(var_metrics["stage1_d065"])))

            if runner.use_calibrated:
                cal_kw = _calibrated_restore_kwargs(
                    cat=cat,
                    severity=sev_label,
                    action_spec=preset["action"],
                    upscale=1,
                    has_corrector=runner.has_feature_corrector,
                )
                s1_cal, rt_cal = runner.restore(deg_u8, action=preset["action"], **cal_kw)
                img_paths["calibrated"] = _save_showcase_image(s1_cal, case_dir / "calibrated", out_root, save_png=save_png)
                var_metrics["calibrated"] = _eval_variant_metrics(metrics, s1_cal, clean_u8, deg_u8, rt_cal)
                panels.append(("Calibrated (SS)", s1_cal, *_fmt_panel_footer(var_metrics["calibrated"])))

            s1_det, rt2 = runner.restore(deg_u8, action=preset["action"], detail_scale=1.0)
            img_paths["stage1_d100"] = _save_showcase_image(s1_det, case_dir / "stage1_d100", out_root, save_png=save_png)
            var_metrics["stage1_d100"] = _eval_variant_metrics(metrics, s1_det, clean_u8, deg_u8, rt2)
            panels.append(("Stage-1 (1x d=1.0)", s1_det, *_fmt_panel_footer(var_metrics["stage1_d100"])))

            if runner.has_feature_corrector:
                s2_c, rt3 = runner.restore(
                    deg_u8,
                    action=preset["action"],
                    detail_scale=0.65,
                    **runner.s2_kwargs,
                )
                img_paths["stage2_corr"] = _save_showcase_image(s2_c, case_dir / "stage2_corr", out_root, save_png=save_png)
                var_metrics["stage2_corr"] = _eval_variant_metrics(metrics, s2_c, clean_u8, deg_u8, rt3)
                panels.append(("Stage-2 +Corrector", s2_c, *_fmt_panel_footer(var_metrics["stage2_corr"])))

            panels.append(("Ground Truth", clean_u8, "Reference", ""))
            preview_rel = None
            if save_previews:
                sheet = render_comparison_grid(
                    title=f"[Compound | {cat}] {preset['title']} ({stem})",
                    panels=panels,
                    include_zoom=True,
                    zoom_ref_u8=clean_u8,
                )
                preview_rel = _save_preview_png(sheet, out_root / "previews" / "compound" / f"{case_id}_sheet.png", out_root)

            cases.append(
                {
                    "case_id": case_id,
                    "modality": "compound",
                    "category": cat,
                    "sub_regime": preset["name"],
                    "title": preset["title"],
                    "action": preset["action"],
                    "width": int(clean_u8.shape[1]),
                    "height": int(clean_u8.shape[0]),
                    "images": img_paths,
                    "preview_sheet": preview_rel,
                    "metrics": var_metrics,
                }
            )
    return cases


def export_selective_modality(
    scenes_by_cat: Dict[str, List[Tuple[str, np.ndarray]]],
    pipeline: SelectiveDegradationPipeline,
    runner: ShowcaseRunner,
    metrics: Optional[MetricSuite],
    out_root: Path,
    save_png: bool,
    save_previews: bool,
    seed: int,
    debug: bool,
) -> List[Dict[str, Any]]:
    from utils.semantic_mask import parse_action_spec

    cases: List[Dict[str, Any]] = []
    cursor: Dict[str, int] = {}
    scenarios = SELECTIVE_SHOWCASE_SCENARIOS[:3] if debug else SELECTIVE_SHOWCASE_SCENARIOS
    signed_types = getattr(pipeline.config, "SIGNED_ACTION_TYPES", ["exposure", "warmth"])

    for s_idx, sc in enumerate(scenarios):
        picked = _pick_scene_for_prefs(scenes_by_cat, sc["preferred_cats"], cursor)
        if picked is None:
            continue
        cat, stem, clean_u8 = picked
        rng = np.random.default_rng(seed + 500 + s_idx * 29)
        deg_u8, params, s_src = _apply_degradation_state(pipeline, clean_u8, sc["state"], rng)

        sel_act_vec = parse_action_spec(sc["selective_action"], pipeline.config.DEGRADATION_TYPES, signed_types=signed_types)
        s_tgt = pipeline.compute_target_state(s_src, sel_act_vec)
        sel_gt = pipeline.render_with_params(clean_u8, s_tgt, params) if np.any(np.abs(s_tgt) > 1e-4) else clean_u8.copy()

        sel_pred, rt_sel = runner.restore(deg_u8, action=sc["selective_action"], detail_scale=0.65)
        full_pred, rt_full = runner.restore(deg_u8, action=sc["full_action"], detail_scale=0.65)
        err_heat = render_diff_heatmap(sel_pred, sel_gt, amplify=4.0)

        case_id = _sanitize_id(f"{cat}__{stem}__{sc['name']}")
        case_dir = out_root / "images" / "selective" / case_id
        img_paths = {
            "input": _save_showcase_image(deg_u8, case_dir / "input", out_root, save_png=save_png),
            "selective_gt": _save_showcase_image(sel_gt, case_dir / "selective_gt", out_root, save_png=save_png),
            "full_gt": _save_showcase_image(clean_u8, case_dir / "full_gt", out_root, save_png=save_png),
            "selective_pred": _save_showcase_image(sel_pred, case_dir / "selective_pred", out_root, save_png=save_png),
            "full_pred": _save_showcase_image(full_pred, case_dir / "full_pred", out_root, save_png=save_png),
            "error_heatmap": _save_showcase_image(err_heat, case_dir / "error_heatmap", out_root, save_png=save_png),
        }
        m_sel = _eval_variant_metrics(metrics, sel_pred, sel_gt, deg_u8, rt_sel, compute_nr=False)
        m_full_vs_sel = {"psnr_y_vs_sel_gt": round(float(compute_psnr_y(full_pred, sel_gt)), 3)}
        m_sel["selectivity_margin_db"] = round(float(compute_psnr_y(sel_pred, sel_gt) - compute_psnr_y(full_pred, sel_gt)), 3)
        m_sel["mae_vs_input_u8"] = round(float(compute_mae_u8(sel_pred, deg_u8)), 3)
        m_sel["max_diff_vs_input_u8"] = round(float(compute_max_abs_diff_u8(sel_pred, deg_u8)), 2)

        preview_rel = None
        if save_previews:
            panels = [
                ("Input", deg_u8, f"State: {list(sc['state'].keys()) or ['clean']}", ""),
                ("Selective Pred", sel_pred, f"PSNR vs SelGT {m_sel.get('psnr_y', 0.0):.2f}dB", f"Margin {m_sel['selectivity_margin_db']:+.2f}dB"),
                ("Selective GT", sel_gt, "Exact Target", ""),
                ("Full Restore", full_pred, f"vs SelGT {m_full_vs_sel['psnr_y_vs_sel_gt']:.2f}dB", ""),
                ("4x |Pred-SelGT|", err_heat, f"MAE vs In {m_sel['mae_vs_input_u8']:.2f}px", ""),
            ]
            sheet = render_comparison_grid(
                title=f"[Selective | {cat}] {sc['title']} ({stem})",
                panels=panels,
                include_zoom=True,
                zoom_ref_u8=sel_gt,
            )
            preview_rel = _save_preview_png(sheet, out_root / "previews" / "selective" / f"{case_id}_sheet.png", out_root)

        cases.append(
            {
                "case_id": case_id,
                "modality": "selective",
                "category": cat,
                "sub_regime": sc["name"],
                "title": sc["title"],
                "action": sc["selective_action"],
                "width": int(clean_u8.shape[1]),
                "height": int(clean_u8.shape[0]),
                "images": img_paths,
                "preview_sheet": preview_rel,
                "metrics": {"selective_pred": m_sel, "full_pred": m_full_vs_sel},
            }
        )
    return cases


def export_sliders_modality(
    scenes_by_cat: Dict[str, List[Tuple[str, np.ndarray]]],
    pipeline: SelectiveDegradationPipeline,
    runner: ShowcaseRunner,
    metrics: Optional[MetricSuite],
    out_root: Path,
    save_png: bool,
    save_previews: bool,
    seed: int,
    debug: bool,
) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    cursor: Dict[str, int] = {}
    axes = SLIDER_SWEEP_AXES[:2] if debug else SLIDER_SWEEP_AXES

    for a_idx, spec in enumerate(axes):
        picked = _pick_scene_for_prefs(scenes_by_cat, spec["preferred_cats"], cursor)
        if picked is None:
            continue
        cat, stem, clean_u8 = picked
        rng = np.random.default_rng(seed + 700 + a_idx * 31)
        deg_u8, _, _ = _apply_degradation_state(pipeline, clean_u8, spec["state"], rng)

        case_id = _sanitize_id(f"{cat}__{stem}__{spec['axis']}")
        case_dir = out_root / "images" / "sliders" / case_id
        img_paths: Dict[str, str] = {
            "input": _save_showcase_image(deg_u8, case_dir / "input", out_root, save_png=save_png),
            "gt": _save_showcase_image(clean_u8, case_dir / "gt", out_root, save_png=save_png),
        }
        var_metrics: Dict[str, Dict[str, Any]] = {}
        panels = []
        step_keys: List[Dict[str, Any]] = []

        for val in spec["steps"]:
            act = "none" if abs(val) < 1e-6 else f"{spec['axis']}={val:.2f}"
            pred_u8, rt_ms = runner.restore(deg_u8, action=act, detail_scale=0.65)
            key = f"step_{val:+.2f}" if spec["axis"] in ("exposure", "warmth") else f"step_{val:.2f}"
            img_paths[key] = _save_showcase_image(pred_u8, case_dir / key, out_root, save_png=save_png)
            m = _eval_variant_metrics(metrics, pred_u8, clean_u8 if spec["state"] else None, deg_u8, rt_ms, compute_nr=False)
            var_metrics[key] = m
            step_keys.append({"value": float(val), "key": key, "image": img_paths[key]})
            panels.append((f"{spec['axis']}={val:+.2f}" if spec["axis"] in ("exposure", "warmth") else f"{val:.2f}", pred_u8, *_fmt_panel_footer(m)))

        preview_rel = None
        if save_previews:
            sheet = render_comparison_grid(
                title=f"[Slider Sweep | {cat}] {spec['title']} ({stem})",
                panels=panels,
                include_zoom=False,
                zoom_ref_u8=clean_u8,
            )
            preview_rel = _save_preview_png(sheet, out_root / "previews" / "sliders" / f"{case_id}_sheet.png", out_root)

        cases.append(
            {
                "case_id": case_id,
                "modality": "sliders",
                "category": cat,
                "sub_regime": spec["axis"],
                "title": spec["title"],
                "action": f"{spec['axis']} sweep",
                "steps": step_keys,
                "width": int(clean_u8.shape[1]),
                "height": int(clean_u8.shape[0]),
                "images": img_paths,
                "preview_sheet": preview_rel,
                "metrics": var_metrics,
            }
        )
    return cases


def export_detail_scale_modality(
    scenes_by_cat: Dict[str, List[Tuple[str, np.ndarray]]],
    pipeline: SelectiveDegradationPipeline,
    runner: ShowcaseRunner,
    metrics: Optional[MetricSuite],
    out_root: Path,
    max_cases: int,
    save_png: bool,
    save_previews: bool,
    seed: int,
) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    picked_list = _round_robin_scenes(scenes_by_cat, max_total=max_cases)
    d_vals = (0.0, 0.35, 0.65, 1.0)

    for idx, (cat, stem, clean_u8) in enumerate(picked_list):
        rng = np.random.default_rng(seed + 900 + idx * 19)
        deg_u8, _, _ = _apply_degradation_state(
            pipeline, clean_u8, {"super_resolution": 0.78, "deartifact": 0.45}, rng
        )
        act = "super_resolution=1.0,deartifact=0.6"
        case_id = _sanitize_id(f"{cat}__{stem}__detail_scale")
        case_dir = out_root / "images" / "detail_scale" / case_id
        img_paths = {
            "input": _save_showcase_image(deg_u8, case_dir / "input", out_root, save_png=save_png),
            "gt": _save_showcase_image(clean_u8, case_dir / "gt", out_root, save_png=save_png),
        }
        var_metrics: Dict[str, Dict[str, Any]] = {}
        panels = [("Input", deg_u8, f"PSNR-Y {compute_psnr_y(deg_u8, clean_u8):.2f}dB", "")]

        for d in d_vals:
            pred_u8, rt_ms = runner.restore(deg_u8, action=act, detail_scale=d)
            k = f"d_{d:.2f}"
            img_paths[k] = _save_showcase_image(pred_u8, case_dir / k, out_root, save_png=save_png)
            m = _eval_variant_metrics(metrics, pred_u8, clean_u8, deg_u8, rt_ms, compute_nr=True)
            var_metrics[k] = m
            panels.append((f"detail={d:.2f}", pred_u8, *_fmt_panel_footer(m)))

        panels.append(("GT", clean_u8, "Reference", ""))
        preview_rel = None
        if save_previews:
            sheet = render_comparison_grid(
                title=f"[Detail Scale Sweep | {cat}] {stem} (d=0.00 -> 1.00)",
                panels=panels,
                include_zoom=True,
                zoom_ref_u8=clean_u8,
            )
            preview_rel = _save_preview_png(
                sheet, out_root / "previews" / "detail_scale" / f"{case_id}_sheet.png", out_root
            )

        cases.append(
            {
                "case_id": case_id,
                "modality": "detail_scale",
                "category": cat,
                "sub_regime": "detail_scale_sweep",
                "title": f"Stage-1 Detail Scale Progression ({cat})",
                "action": act,
                "width": int(clean_u8.shape[1]),
                "height": int(clean_u8.shape[0]),
                "images": img_paths,
                "preview_sheet": preview_rel,
                "metrics": var_metrics,
            }
        )
    return cases


def export_spatial_modality(
    scenes_by_cat: Dict[str, List[Tuple[str, np.ndarray]]],
    pipeline: SelectiveDegradationPipeline,
    runner: ShowcaseRunner,
    out_root: Path,
    click_overrides: Dict[str, Tuple[float, float]],
    max_cases: int,
    save_png: bool,
    save_previews: bool,
    seed: int,
) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    picked_list = _round_robin_scenes(scenes_by_cat, max_total=max_cases)
    spatial_modes = [
        ("fg_restore_bg_preserve", "1-Click Object Restore (BG 100% Preserved)", "all", "none", "click"),
        ("dual_region_fg_vs_bg", "1-Click Dual-Region Control (Sharp FG, Keep BG Motion)", "all", "denoise=1.0,deblur_motion=0.0", "click"),
        ("split_screen_mask", "Left/Right Split Spatial Isolation", "all", "none", "split"),
    ]

    for idx, (cat, stem, clean_u8) in enumerate(picked_list):
        mode_name, mode_title, fg_act, bg_act, mask_kind = spatial_modes[idx % len(spatial_modes)]
        rng = np.random.default_rng(seed + 1100 + idx * 37)
        deg_u8, _, _ = _apply_degradation_state(
            pipeline, clean_u8, {"denoise": 0.65, "deblur_motion": 0.72}, rng
        )
        h, w = deg_u8.shape[:2]

        if mask_kind == "click":
            pt = click_overrides.get(stem) or find_salient_click_point(clean_u8)
            mask_2d = runner.extract_click_mask(deg_u8, point_xy=pt, feather_sigma=6.0)
            overlay_u8 = render_mask_overlay_preview(deg_u8, mask_2d, point_xy=pt)
        else:
            pt = None
            mask_2d = np.zeros((h, w), dtype=np.float32)
            mask_2d[:, : w // 2] = 1.0
            overlay_u8 = render_mask_overlay_preview(deg_u8, mask_2d, point_xy=None)

        spa_kw: Dict[str, Any] = {"detail_scale": 0.65}
        if runner.use_calibrated:
            cal_kw = _calibrated_restore_kwargs(
                cat=cat,
                severity="medium",
                action_spec=fg_act,
                upscale=1,
                has_corrector=False,
            )
            spa_kw = {
                "detail_scale": cal_kw["detail_scale"],
                "supersample_scale": min(1.5, float(cal_kw["supersample_scale"])),
                "pre_denoise_1x": bool(cal_kw["pre_denoise_1x"]),
                "skip_preserve": float(cal_kw["skip_preserve"]),
            }
        restored_u8, rt_ms = runner.restore(
            deg_u8, action=fg_act, bg_action=bg_act, mask_2d=mask_2d, **spa_kw
        )
        diff_u8 = render_diff_heatmap(restored_u8, deg_u8, amplify=4.0)
        mm = compute_masked_metrics(restored_u8, clean_u8, deg_u8, mask_2d)
        mm["runtime_ms"] = round(float(rt_ms), 1)

        case_id = _sanitize_id(f"{cat}__{stem}__{mode_name}")
        case_dir = out_root / "images" / "spatial" / case_id
        img_paths = {
            "input": _save_showcase_image(deg_u8, case_dir / "input", out_root, save_png=save_png),
            "mask_overlay": _save_showcase_image(overlay_u8, case_dir / "mask_overlay", out_root, save_png=save_png),
            "restored": _save_showcase_image(restored_u8, case_dir / "restored", out_root, save_png=save_png),
            "diff_heatmap": _save_showcase_image(diff_u8, case_dir / "diff_heatmap", out_root, save_png=save_png),
            "gt": _save_showcase_image(clean_u8, case_dir / "gt", out_root, save_png=save_png),
        }

        preview_rel = None
        if save_previews:
            panels = [
                ("Degraded Input", deg_u8, f"FG='{fg_act}'", f"BG='{bg_act}'"),
                ("1-Click Semantic Mask", overlay_u8, f"Point={pt}" if pt else "Split 50/50", ""),
                ("Localized Output", restored_u8, f"FG +{mm['fg_psnr_gain_db']:.2f}dB", f"BG Leak {mm['bg_leakage_mean_u8']:.2f}px"),
                ("4x |Out - In|", diff_u8, f"BG PSNR {mm['bg_psnr_db']:.1f}dB", f"{rt_ms:.0f}ms"),
            ]
            sheet = render_comparison_grid(
                title=f"[Spatial | {cat}] {mode_title} ({stem})",
                panels=panels,
                include_zoom=False,
                zoom_ref_u8=clean_u8,
            )
            preview_rel = _save_preview_png(sheet, out_root / "previews" / "spatial" / f"{case_id}_sheet.png", out_root)

        cases.append(
            {
                "case_id": case_id,
                "modality": "spatial",
                "category": cat,
                "sub_regime": mode_name,
                "title": mode_title,
                "action": fg_act,
                "bg_action": bg_act,
                "click_point": list(pt) if pt is not None else None,
                "width": int(w),
                "height": int(h),
                "images": img_paths,
                "preview_sheet": preview_rel,
                "metrics": {"restored": {k: round(float(v), 4) for k, v in mm.items()}},
            }
        )
    return cases


def export_ablation_modality(
    scenes_by_cat: Dict[str, List[Tuple[str, np.ndarray]]],
    pipeline: SelectiveDegradationPipeline,
    runner: ShowcaseRunner,
    metrics: Optional[MetricSuite],
    out_root: Path,
    max_cases: int,
    save_png: bool,
    save_previews: bool,
    seed: int,
) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    picked_list = _round_robin_scenes(scenes_by_cat, max_total=max_cases)

    for idx, (cat, stem, clean_u8) in enumerate(picked_list):
        rng = np.random.default_rng(seed + 1300 + idx * 41)
        reg_state = {"super_resolution": 0.80, "deartifact": 0.55} if idx % 2 == 0 else {"deblur_motion": 0.80, "denoise": 0.45}
        reg_name = "sr_dejpeg" if idx % 2 == 0 else "motion_denoise"
        act = "super_resolution=1.0,deartifact=0.7" if idx % 2 == 0 else "deblur_motion=1.0,denoise=0.7"
        deg_u8, _, _ = _apply_degradation_state(pipeline, clean_u8, reg_state, rng)

        case_id = _sanitize_id(f"{cat}__{stem}__{reg_name}")
        case_dir = out_root / "images" / "ablation" / case_id
        img_paths = {
            "input": _save_showcase_image(deg_u8, case_dir / "input", out_root, save_png=save_png),
            "gt": _save_showcase_image(clean_u8, case_dir / "gt", out_root, save_png=save_png),
        }
        var_metrics = {
            "input": _eval_variant_metrics(metrics, deg_u8, clean_u8, deg_u8, 0.0),
        }
        panels = [("Input", deg_u8, *_fmt_panel_footer(var_metrics["input"]))]

        s2_van_kw = {**runner.s2_kwargs, "corrector_strength": 0.0}
        variants: List[Tuple[str, str, Dict[str, Any]]] = [
            ("raw_sdturbo_bypass", "Raw SD-Turbo", dict(detail_scale=0.0, gen_refine_strength=0.50, gen_steps=2, structure_lock=0.55, pnp_lock=0.0, corrector_strength=0.0, bypass_trained=True)),
            ("stage1_d000", "Stage-1 (d=0.0)", dict(detail_scale=0.0)),
            ("stage1_d065", "Stage-1 (1x d=0.65)", dict(detail_scale=0.65)),
            ("stage1_d100", "Stage-1 (1x d=1.0)", dict(detail_scale=1.0)),
            ("stage2_vanilla", "S2 Vanilla", dict(detail_scale=0.65, **s2_van_kw)),
        ]
        if runner.use_calibrated:
            cal_kw = _calibrated_restore_kwargs(
                cat=cat,
                severity="medium",
                action_spec=act,
                upscale=1,
                has_corrector=runner.has_feature_corrector,
            )
            variants.append(("calibrated", "Calibrated (SS)", cal_kw))
        if runner.has_feature_corrector:
            variants.append(
                ("stage2_corr", "S2 +Corrector", dict(detail_scale=0.65, **runner.s2_kwargs))
            )

        for v_key, v_lbl, v_kw in variants:
            pred_u8, rt_ms = runner.restore(deg_u8, action=act, **v_kw)
            img_paths[v_key] = _save_showcase_image(pred_u8, case_dir / v_key, out_root, save_png=save_png)
            m = _eval_variant_metrics(metrics, pred_u8, clean_u8, deg_u8, rt_ms)
            var_metrics[v_key] = m
            panels.append((v_lbl, pred_u8, *_fmt_panel_footer(m)))

        panels.append(("GT", clean_u8, "Reference", ""))
        preview_rel = None
        if save_previews:
            sheet = render_comparison_grid(
                title=f"[Method Ablation | {cat}] {reg_name} ({stem})",
                panels=panels,
                include_zoom=True,
                zoom_ref_u8=clean_u8,
            )
            preview_rel = _save_preview_png(sheet, out_root / "previews" / "ablation" / f"{case_id}_sheet.png", out_root)

        cases.append(
            {
                "case_id": case_id,
                "modality": "ablation",
                "category": cat,
                "sub_regime": reg_name,
                "title": f"Architecture Ablation ({cat} / {reg_name})",
                "action": act,
                "width": int(clean_u8.shape[1]),
                "height": int(clean_u8.shape[0]),
                "images": img_paths,
                "preview_sheet": preview_rel,
                "metrics": var_metrics,
            }
        )
    return cases


def export_paired_modality(
    paired_buckets: Dict[str, List[Tuple[Path, Path]]],
    runner: ShowcaseRunner,
    metrics: Optional[MetricSuite],
    out_root: Path,
    max_per_dataset: int,
    eval_size: int,
    save_png: bool,
    save_previews: bool,
) -> List[Dict[str, Any]]:
    ds_action_map = {
        "gopro": ("deblur_motion=1.0", "cities"),
        "hide": ("deblur_motion=1.0", "people"),
        "realblur_j": ("deblur_motion=1.0,denoise=0.5", "night"),
        "realsr": ("super_resolution=1.0,deartifact=0.3", "general"),
        "drealsr": ("super_resolution=1.0,deartifact=0.3", "general"),
        "textocr": ("deblur_motion=1.0,super_resolution=0.7", "text"),
        "sidd": ("denoise=1.0", "general"),
        "sots": ("dehaze=1.0", "landscapes"),
        "lol": ("exposure=0.80,denoise=0.7", "night"),
    }
    cases: List[Dict[str, Any]] = []
    for ds_name, pairs in sorted(paired_buckets.items()):
        if not pairs:
            continue
        act, cat = ds_action_map.get(ds_name.lower(), ("all", "general"))
        step = max(1, len(pairs) // max(1, int(max_per_dataset)))
        chosen = pairs[::step][: int(max_per_dataset)]

        for pair in chosen:
            if isinstance(pair, dict):
                deg_p = Path(pair["deg_path"])
                gt_p = Path(pair["gt_path"])
                pair_act = str(pair.get("default_action") or act)
            else:
                deg_p, gt_p = Path(pair[0]), Path(pair[1])
                pair_act = act
            deg_raw = _read_rgb(deg_p)
            gt_raw = _read_rgb(gt_p)
            if deg_raw is None or gt_raw is None:
                continue
            gt_u8 = _resize_for_showcase(gt_raw, max_side=eval_size, mult=8)
            deg_u8 = cv2.resize(deg_raw, (gt_u8.shape[1], gt_u8.shape[0]), interpolation=cv2.INTER_CUBIC)

            stem = _sanitize_id(deg_p.stem)
            case_id = _sanitize_id(f"{ds_name}__{stem}")
            case_dir = out_root / "images" / "paired" / case_id
            img_paths = {
                "input": _save_showcase_image(deg_u8, case_dir / "input", out_root, save_png=save_png),
                "gt": _save_showcase_image(gt_u8, case_dir / "gt", out_root, save_png=save_png),
            }
            var_metrics = {
                "input": _eval_variant_metrics(metrics, deg_u8, gt_u8, deg_u8, 0.0),
            }
            panels = [(f"{ds_name} Input", deg_u8, *_fmt_panel_footer(var_metrics["input"]))]

            s1_bal, rt1 = runner.restore(deg_u8, action=pair_act, detail_scale=0.65)
            img_paths["stage1_d065"] = _save_showcase_image(s1_bal, case_dir / "stage1_d065", out_root, save_png=save_png)
            var_metrics["stage1_d065"] = _eval_variant_metrics(metrics, s1_bal, gt_u8, deg_u8, rt1)
            panels.append(("Stage-1 (d=0.65)", s1_bal, *_fmt_panel_footer(var_metrics["stage1_d065"])))

            s1_det, rt2 = runner.restore(deg_u8, action=pair_act, detail_scale=1.0)
            img_paths["stage1_d100"] = _save_showcase_image(s1_det, case_dir / "stage1_d100", out_root, save_png=save_png)
            var_metrics["stage1_d100"] = _eval_variant_metrics(metrics, s1_det, gt_u8, deg_u8, rt2)
            panels.append(("Stage-1 (1x d=1.0)", s1_det, *_fmt_panel_footer(var_metrics["stage1_d100"])))

            if runner.use_calibrated:
                cal_kw = _calibrated_restore_kwargs(
                    cat=cat,
                    severity="medium",
                    action_spec=pair_act,
                    upscale=1,
                    has_corrector=runner.has_feature_corrector,
                )
                s1_cal, rt_cal = runner.restore(deg_u8, action=pair_act, **cal_kw)
                img_paths["calibrated"] = _save_showcase_image(s1_cal, case_dir / "calibrated", out_root, save_png=save_png)
                var_metrics["calibrated"] = _eval_variant_metrics(metrics, s1_cal, gt_u8, deg_u8, rt_cal)
                panels.append(("Calibrated (SS)", s1_cal, *_fmt_panel_footer(var_metrics["calibrated"])))

            if runner.has_feature_corrector:
                s2_c, rt3 = runner.restore(
                    deg_u8,
                    action=pair_act,
                    detail_scale=0.65,
                    **runner.s2_kwargs,
                )
                img_paths["stage2_corr"] = _save_showcase_image(s2_c, case_dir / "stage2_corr", out_root, save_png=save_png)
                var_metrics["stage2_corr"] = _eval_variant_metrics(metrics, s2_c, gt_u8, deg_u8, rt3)
                panels.append(("Stage-2 +Corrector", s2_c, *_fmt_panel_footer(var_metrics["stage2_corr"])))

            panels.append(("Real Sharp GT", gt_u8, "Reference", ""))
            preview_rel = None
            if save_previews:
                sheet = render_comparison_grid(
                    title=f"[Real Paired | {ds_name}] {stem}",
                    panels=panels,
                    include_zoom=True,
                    zoom_ref_u8=gt_u8,
                )
                preview_rel = _save_preview_png(sheet, out_root / "previews" / "paired" / f"{case_id}_sheet.png", out_root)

            cases.append(
                {
                    "case_id": case_id,
                    "modality": "paired",
                    "category": cat,
                    "sub_regime": ds_name,
                    "title": f"Real {ds_name.upper()} Benchmark ({stem})",
                    "action": pair_act,
                    "width": int(gt_u8.shape[1]),
                    "height": int(gt_u8.shape[0]),
                    "images": img_paths,
                    "preview_sheet": preview_rel,
                    "metrics": var_metrics,
                }
            )
    return cases


def export_wild_modality(
    wild_paths: Sequence[Path],
    runner: ShowcaseRunner,
    metrics: Optional[MetricSuite],
    out_root: Path,
    eval_size: int,
    save_png: bool,
    save_previews: bool,
) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for p in wild_paths:
        raw = _read_rgb(p)
        if raw is None or min(raw.shape[:2]) < 64:
            continue
        rgb_u8 = _resize_for_showcase(raw, max_side=eval_size, mult=8)
        cat = infer_scene_category(p)
        stem = _sanitize_id(p.stem)
        case_id = _sanitize_id(f"{cat}__{stem}")
        case_dir = out_root / "images" / "wild" / case_id
        img_paths = {
            "input": _save_showcase_image(rgb_u8, case_dir / "input", out_root, save_png=save_png),
        }
        var_metrics = {
            "input": _eval_variant_metrics(metrics, rgb_u8, None, rgb_u8, 0.0, compute_nr=True),
        }
        panels = [("Wild Input", rgb_u8, *_fmt_panel_footer(var_metrics["input"]))]

        s1_all, rt1 = runner.restore(rgb_u8, action="all", detail_scale=0.65)
        img_paths["stage1_all"] = _save_showcase_image(s1_all, case_dir / "stage1_all", out_root, save_png=save_png)
        var_metrics["stage1_all"] = _eval_variant_metrics(metrics, s1_all, None, rgb_u8, rt1, compute_nr=True)
        panels.append(("Stage-1 All (1x d=0.65)", s1_all, *_fmt_panel_footer(var_metrics["stage1_all"])))

        if runner.use_calibrated:
            cal_kw = _calibrated_restore_kwargs(
                cat=cat,
                severity="medium",
                action_spec="denoise=1.0,deartifact=1.0,super_resolution=1.0",
                upscale=1,
                has_corrector=runner.has_feature_corrector,
            )
            s1_cal, rt_cal = runner.restore(rgb_u8, action="denoise=1.0,deartifact=1.0,super_resolution=1.0", **cal_kw)
            img_paths["calibrated"] = _save_showcase_image(s1_cal, case_dir / "calibrated", out_root, save_png=save_png)
            var_metrics["calibrated"] = _eval_variant_metrics(metrics, s1_cal, None, rgb_u8, rt_cal, compute_nr=True)
            panels.append(("Calibrated (SS)", s1_cal, *_fmt_panel_footer(var_metrics["calibrated"])))

        sr_in = _resize_for_showcase(rgb_u8, max_side=max(128, eval_size // 2), mult=8)
        s1_2x, rt2 = runner.restore(sr_in, action="super_resolution=1.0,deartifact=0.4", detail_scale=0.65, upscale=2)
        img_paths["stage1_sr2x"] = _save_showcase_image(s1_2x, case_dir / "stage1_sr2x", out_root, save_png=save_png)
        var_metrics["stage1_sr2x"] = _eval_variant_metrics(metrics, s1_2x, None, rgb_u8, rt2, compute_nr=True)

        if runner.has_feature_corrector:
            s2_c, rt3 = runner.restore(
                rgb_u8,
                action="all",
                detail_scale=0.65,
                **runner.s2_kwargs,
            )
            img_paths["stage2_corr"] = _save_showcase_image(s2_c, case_dir / "stage2_corr", out_root, save_png=save_png)
            var_metrics["stage2_corr"] = _eval_variant_metrics(metrics, s2_c, None, rgb_u8, rt3, compute_nr=True)
            panels.append(("Stage-2 +Corrector", s2_c, *_fmt_panel_footer(var_metrics["stage2_corr"])))

        preview_rel = None
        if save_previews:
            sheet = render_comparison_grid(
                title=f"[Wild Photo | {cat}] {stem}",
                panels=panels,
                include_zoom=True,
                zoom_ref_u8=s1_all,
            )
            preview_rel = _save_preview_png(sheet, out_root / "previews" / "wild" / f"{case_id}_sheet.png", out_root)

        cases.append(
            {
                "case_id": case_id,
                "modality": "wild",
                "category": cat,
                "sub_regime": "unpaired_wild",
                "title": f"In-the-Wild Photo ({cat} / {stem})",
                "action": "all",
                "width": int(rgb_u8.shape[1]),
                "height": int(rgb_u8.shape[0]),
                "images": img_paths,
                "preview_sheet": preview_rel,
                "metrics": var_metrics,
            }
        )
    return cases


# -----------------------------------------------------------------------------
# Manifest & Markdown Gallery Writers
# -----------------------------------------------------------------------------


def write_gallery_markdown(gallery_path: Path, manifest: Dict[str, Any]) -> Path:
    meta = manifest.get("metadata", {})
    cases = manifest.get("cases", [])
    lines: List[str] = [
        "# Controllable Image Restoration (V7) — Multi-Scene Showcase Gallery\n",
        f"- **Model:** `{meta.get('model_path') or 'mock'}` | **Feature Corrector:** `{meta.get('feature_corrector_path') or 'not loaded'}`",
        f"- **Total Cases Exported:** `{len(cases)}` | **Categories Covered:** `{meta.get('categories_summary', {})}`",
        f"- **Modalities:** `{meta.get('active_modalities', [])}` | **Elapsed:** `{meta.get('elapsed_sec', 0.0):.1f}s`\n",
    ]
    by_mod: Dict[str, List[Dict[str, Any]]] = {}
    for c in cases:
        by_mod.setdefault(c["modality"], []).append(c)

    for mod in ALL_MODALITIES:
        mod_cases = by_mod.get(mod)
        if not mod_cases:
            continue
        lines.append(f"## {mod.replace('_', ' ').title()} ({len(mod_cases)} cases)\n")
        lines.append("| Case ID | Category | Title | Variants | Key Metrics |")
        lines.append("| :--- | :---: | :--- | :--- | :--- |")
        for c in mod_cases:
            var_keys = ", ".join(c.get("images", {}).keys())
            m_bits: List[str] = []
            for vk in ("stage1_d065", "stage1_2x", "stage2_corr", "selective_pred", "restored", "stage1_all"):
                mv = (c.get("metrics") or {}).get(vk)
                if isinstance(mv, dict):
                    parts = []
                    if "psnr_y" in mv:
                        parts.append(f"PSNR {mv['psnr_y']:.2f}")
                    if "lpips" in mv:
                        parts.append(f"LPIPS {mv['lpips']:.3f}")
                    if "musiq" in mv:
                        parts.append(f"MUSIQ {mv['musiq']:.1f}")
                    if "selectivity_margin_db" in mv:
                        parts.append(f"Margin {mv['selectivity_margin_db']:+.2f}dB")
                    if "bg_leakage_mean_u8" in mv:
                        parts.append(f"BG leak {mv['bg_leakage_mean_u8']:.2f}px")
                    if parts:
                        m_bits.append(f"`{vk}`: {' / '.join(parts)}")
            lines.append(f"| `{c['case_id']}` | `{c['category']}` | {c['title']} | `{var_keys}` | {'; '.join(m_bits) or '—'} |")
        lines.append("")

    gallery_path.write_text("\n".join(lines), encoding="utf-8")
    return gallery_path


_BROWSE_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Showcase Gallery Picker — Controllable Image Restoration</title>
  <style>
    :root { --bg:#fff; --band:#f6f7f9; --bdr:#dfe3e8; --txt:#1c1f23; --mut:#5c6570; --acc:#1d5fa7; --ok:#15803d; --okbg:#dcfce7; --rm:#b91c1c; --rmbg:#fee2e2; --hero:#6d28d9; --herobg:#ede9fe; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; color:var(--txt); background:var(--bg); font-size:14px; }
    header { position:sticky; top:0; z-index:20; background:#fff; border-bottom:1px solid var(--bdr); padding:10px 18px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; }
    .pill { font-size:12px; font-weight:600; background:var(--band); border:1px solid var(--bdr); border-radius:999px; padding:3px 10px; color:var(--mut); }
    .btn { padding:6px 12px; border:1px solid var(--bdr); border-radius:5px; background:#fff; font-weight:600; font-size:12.5px; cursor:pointer; }
    .btn:hover { background:var(--band); }
    .btn-primary { background:var(--acc); border-color:var(--acc); color:#fff; }
    .bar { background:var(--band); border-bottom:1px solid var(--bdr); padding:8px 18px; display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
    .chip { padding:4px 10px; border-radius:999px; border:1px solid var(--bdr); background:#fff; font-size:12px; cursor:pointer; }
    .chip.active { background:var(--txt); border-color:var(--txt); color:#fff; }
    main { max-width:1280px; margin:0 auto; padding:14px 18px 40px; }
    .head { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:10px; }
    .controls { display:flex; flex-wrap:wrap; align-items:center; gap:10px; padding:8px 12px; background:var(--band); border:1px solid var(--bdr); border-radius:6px; margin-bottom:10px; }
    .ba { position:relative; max-width:820px; margin:0 auto; overflow:hidden; border-radius:6px; border:1px solid var(--bdr); background:#111; user-select:none; touch-action:none; cursor:ew-resize; }
    .ba img { display:block; width:100%; max-height:540px; object-fit:contain; pointer-events:none; }
    .ba .after { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; }
    .ba-line { position:absolute; top:0; bottom:0; width:2px; background:#fff; box-shadow:0 0 4px rgba(0,0,0,.6); pointer-events:none; }
    .ba-hdl { position:absolute; top:50%; transform:translate(-50%,-50%); width:30px; height:30px; border-radius:50%; background:#fff; border:1px solid #888; display:flex; align-items:center; justify-content:center; font-weight:700; pointer-events:none; }
    .ba-lbl { position:absolute; top:10px; padding:3px 8px; border-radius:4px; font-size:11.5px; font-weight:600; background:rgba(15,20,26,.78); color:#fff; pointer-events:none; }
    .ba-lbl.l { left:10px; } .ba-lbl.r { right:10px; }
    .votes { display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin:12px auto; max-width:820px; }
    .vbtn { padding:7px 14px; border-radius:6px; border:1.5px solid var(--bdr); background:#fff; font-weight:700; cursor:pointer; }
    .vbtn.keep.active { background:var(--okbg); border-color:var(--ok); color:var(--ok); }
    .vbtn.hero.active { background:var(--herobg); border-color:var(--hero); color:var(--hero); }
    .vbtn.drop.active { background:var(--rmbg); border-color:var(--rm); color:var(--rm); }
    .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(175px,1fr)); gap:8px; margin-top:14px; }
    .card { border:2px solid var(--bdr); border-radius:6px; overflow:hidden; cursor:pointer; position:relative; background:#fff; }
    .card.sel { border-color:var(--acc); }
    .card img { display:block; width:100%; height:118px; object-fit:cover; background:#111; }
    .card-b { padding:6px 8px; font-size:11.5px; }
    .card-t { font-weight:700; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    .card-s { color:var(--mut); font-size:11px; }
    .tag { position:absolute; top:5px; right:5px; padding:2px 6px; border-radius:4px; font-size:10px; font-weight:700; }
    .tag-keep { background:var(--okbg); color:var(--ok); }
    .tag-hero { background:var(--hero); color:#fff; }
    .tag-drop { background:var(--rmbg); color:var(--rm); }
  </style>
</head>
<body>
  <header>
    <div style="display:flex;align-items:center;gap:10px;font-weight:700;">
      <span>Showcase Gallery Picker</span>
      <span class="pill" id="stat-pill">0 cases</span>
    </div>
    <div style="display:flex;gap:8px;">
      <button class="btn btn-primary" id="btn-export">Export showcase_selection.json</button>
    </div>
  </header>
  <div class="bar" id="mod-bar"></div>
  <div class="bar" id="cat-bar" style="background:#fff;"></div>
  <main>
    <div class="head">
      <div>
        <div style="font-size:17px;font-weight:700;" id="c-title">Loading...</div>
        <div style="font-size:12px;color:var(--mut);font-family:monospace;" id="c-meta"></div>
      </div>
      <div style="display:flex;gap:6px;align-items:center;">
        <button class="btn" id="btn-prev">← Prev</button>
        <span class="pill" id="c-idx">1 / 1</span>
        <button class="btn" id="btn-next">Next →</button>
      </div>
    </div>
    <div class="controls">
      <label>Left: <select id="sel-l"></select></label>
      <label>Right: <select id="sel-r"></select></label>
      <span style="margin-left:auto;font-size:12px;color:var(--mut);">Keys: <code>K</code> Keep · <code>H</code> ★ Hero · <code>X</code> Remove · <code>←/→</code> Prev/Next</span>
    </div>
    <div class="ba" id="ba">
      <img id="im-l" src="" alt="Left" />
      <img class="after" id="im-r" src="" alt="Right" />
      <div class="ba-line"></div>
      <div class="ba-hdl">⇄</div>
      <span class="ba-lbl l" id="lbl-l">Input</span>
      <span class="ba-lbl r" id="lbl-r">Output</span>
    </div>
    <div class="votes">
      <button class="vbtn keep" id="v-keep">[K] ✓ Keep</button>
      <button class="vbtn hero" id="v-hero">[H] ★ Hero (Teaser/Top)</button>
      <button class="vbtn drop" id="v-drop">[X] ✕ Remove</button>
      <input id="c-note" type="text" placeholder="Optional note..." style="flex:1 1 220px;padding:7px 10px;border:1px solid var(--bdr);border-radius:5px;" />
    </div>
    <div class="grid" id="grid"></div>
  </main>
  <script>
    const MANIFEST = __SHOWCASE_MANIFEST_JSON__;
    const STORE_KEY = "cir_showcase_pick_" + (MANIFEST.metadata && MANIFEST.metadata.total_cases || 0);
    let st = { mod: "all", cat: "all", idx: 0, pct: 50, picks: {} };
    try { const s = JSON.parse(localStorage.getItem(STORE_KEY) || "null"); if (s && s.picks) st.picks = s.picks; } catch (e) {}
    function save() { try { localStorage.setItem(STORE_KEY, JSON.stringify({ picks: st.picks })); } catch (e) {} }
    function filtered() {
      return (MANIFEST.cases || []).filter((c) => (st.mod === "all" || c.modality === st.mod) && (st.cat === "all" || c.category === st.cat));
    }
    function setWipe(p) {
      st.pct = Math.max(1, Math.min(99, p));
      document.getElementById("im-r").style.clipPath = "inset(0 0 0 " + st.pct + "%)";
      document.querySelector(".ba-line").style.left = st.pct + "%";
      document.querySelector(".ba-hdl").style.left = st.pct + "%";
    }
    const ba = document.getElementById("ba");
    let drag = false;
    ba.addEventListener("pointerdown", (e) => { drag = true; ba.setPointerCapture(e.pointerId); const r = ba.getBoundingClientRect(); if (r.width) setWipe(((e.clientX - r.left) / r.width) * 100); });
    ba.addEventListener("pointermove", (e) => { if (!drag) return; const r = ba.getBoundingClientRect(); if (r.width) setWipe(((e.clientX - r.left) / r.width) * 100); });
    ba.addEventListener("pointerup", () => { drag = false; });
    ba.addEventListener("pointercancel", () => { drag = false; });

    function bestDefaultRight(keys) {
      for (const pref of ["calibrated", "calibrated_2x", "restored", "selective_pred", "stage1_2x", "stage1_d100", "stage1_d065", "stage1_all"]) {
        if (keys.includes(pref)) return pref;
      }
      return keys[Math.min(1, keys.length - 1)] || keys[0];
    }
    function bestDefaultLeft(keys) {
      for (const pref of ["input_bicubic", "input"]) {
        if (keys.includes(pref)) return pref;
      }
      return keys[0];
    }
    function renderFilters() {
      const mods = ["all", ...Array.from(new Set((MANIFEST.cases || []).map((c) => c.modality)))];
      const cats = ["all", ...Array.from(new Set((MANIFEST.cases || []).map((c) => c.category)))];
      const mb = document.getElementById("mod-bar"); mb.innerHTML = "<strong style='font-size:11.5px;color:var(--mut);'>MODALITY:</strong>";
      mods.forEach((m) => { const b = document.createElement("button"); b.className = "chip" + (st.mod === m ? " active" : ""); b.textContent = m; b.onclick = () => { st.mod = m; st.idx = 0; renderFilters(); render(); }; mb.appendChild(b); });
      const cb = document.getElementById("cat-bar"); cb.innerHTML = "<strong style='font-size:11.5px;color:var(--mut);'>CATEGORY:</strong>";
      cats.forEach((c) => { const b = document.createElement("button"); b.className = "chip" + (st.cat === c ? " active" : ""); b.textContent = c; b.onclick = () => { st.cat = c; st.idx = 0; renderFilters(); render(); }; cb.appendChild(b); });
    }
    function updateImages(c) {
      const lk = document.getElementById("sel-l").value;
      const rk = document.getElementById("sel-r").value;
      document.getElementById("im-l").src = c.images[lk] || "";
      document.getElementById("im-r").src = c.images[rk] || "";
      const lm = (c.metrics || {})[lk]; const rm = (c.metrics || {})[rk];
      document.getElementById("lbl-l").textContent = lk + (lm && lm.psnr_y != null ? " (" + lm.psnr_y.toFixed(2) + "dB)" : "");
      document.getElementById("lbl-r").textContent = rk + (rm && rm.psnr_y != null ? " (" + rm.psnr_y.toFixed(2) + "dB)" : "");
      setWipe(st.pct);
    }
    function render() {
      const list = filtered();
      const kept = Object.values(st.picks).filter((x) => x.status === "keep" || x.status === "hero").length;
      const dropped = Object.values(st.picks).filter((x) => x.status === "drop").length;
      document.getElementById("stat-pill").textContent = (MANIFEST.cases || []).length + " cases · " + kept + " kept · " + dropped + " removed";
      document.getElementById("c-idx").textContent = list.length ? (st.idx + 1) + " / " + list.length : "0 / 0";
      const grid = document.getElementById("grid"); grid.innerHTML = "";
      if (!list.length) { document.getElementById("c-title").textContent = "No cases match filter."; return; }
      if (st.idx >= list.length) st.idx = list.length - 1;
      const c = list[st.idx];
      document.getElementById("c-title").textContent = c.title || c.case_id;
      document.getElementById("c-meta").textContent = c.case_id + " | " + c.modality + "/" + c.category + " | " + c.width + "×" + c.height;
      const keys = Object.keys(c.images || {});
      const sl = document.getElementById("sel-l"); const sr = document.getElementById("sel-r");
      sl.innerHTML = ""; sr.innerHTML = "";
      keys.forEach((k) => { sl.add(new Option(k, k)); sr.add(new Option(k, k)); });
      sl.value = bestDefaultLeft(keys); sr.value = bestDefaultRight(keys);
      updateImages(c);
      const pk = st.picks[c.case_id] || { status: null, note: "" };
      document.getElementById("v-keep").classList.toggle("active", pk.status === "keep");
      document.getElementById("v-hero").classList.toggle("active", pk.status === "hero");
      document.getElementById("v-drop").classList.toggle("active", pk.status === "drop");
      document.getElementById("c-note").value = pk.note || "";
      list.forEach((item, i) => {
        const card = document.createElement("div"); card.className = "card" + (i === st.idx ? " sel" : "");
        const p = st.picks[item.case_id];
        const tag = p && p.status === "hero" ? '<span class="tag tag-hero">★ HERO</span>' : p && p.status === "keep" ? '<span class="tag tag-keep">KEEP</span>' : p && p.status === "drop" ? '<span class="tag tag-drop">REMOVE</span>' : "";
        const ik = bestDefaultRight(Object.keys(item.images || {}));
        card.innerHTML = tag + '<img src="' + (item.images[ik] || "") + '" loading="lazy" /><div class="card-b"><div class="card-t">' + item.case_id + '</div><div class="card-s">' + item.modality + " · " + item.category + '</div></div>';
        card.onclick = () => { st.idx = i; render(); };
        grid.appendChild(card);
      });
    }
    function setPick(status) {
      const list = filtered(); if (!list.length) return;
      const c = list[st.idx];
      if (!st.picks[c.case_id]) st.picks[c.case_id] = { status: null, note: "" };
      st.picks[c.case_id].status = st.picks[c.case_id].status === status ? null : status;
      save(); render();
    }
    document.getElementById("sel-l").onchange = () => { const l = filtered(); if (l.length) updateImages(l[st.idx]); };
    document.getElementById("sel-r").onchange = () => { const l = filtered(); if (l.length) updateImages(l[st.idx]); };
    document.getElementById("v-keep").onclick = () => setPick("keep");
    document.getElementById("v-hero").onclick = () => setPick("hero");
    document.getElementById("v-drop").onclick = () => setPick("drop");
    document.getElementById("c-note").oninput = (e) => { const l = filtered(); if (!l.length) return; const id = l[st.idx].case_id; if (!st.picks[id]) st.picks[id] = { status: null, note: "" }; st.picks[id].note = e.target.value; save(); };
    document.getElementById("btn-prev").onclick = () => { const l = filtered(); if (!l.length) return; st.idx = (st.idx - 1 + l.length) % l.length; render(); };
    document.getElementById("btn-next").onclick = () => { const l = filtered(); if (!l.length) return; st.idx = (st.idx + 1) % l.length; render(); };
    document.getElementById("btn-export").onclick = () => {
      const payload = { exported_at: new Date().toISOString(), picks: st.picks };
      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
      const u = URL.createObjectURL(blob); const a = document.createElement("a"); a.href = u; a.download = "showcase_selection.json"; document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(u);
    };
    document.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
      if (e.key === "k" || e.key === "K") setPick("keep");
      else if (e.key === "h" || e.key === "H") setPick("hero");
      else if (e.key === "x" || e.key === "X") setPick("drop");
      else if (e.key === "ArrowLeft") document.getElementById("btn-prev").click();
      else if (e.key === "ArrowRight") document.getElementById("btn-next").click();
    });
    renderFilters(); render();
  </script>
</body>
</html>
"""


def write_browse_html(out_root: Path, manifest: Dict[str, Any]) -> Path:
    safe_json = json.dumps(manifest, indent=2).replace("</", "<\\/")
    html_txt = _BROWSE_HTML_TEMPLATE.replace("__SHOWCASE_MANIFEST_JSON__", safe_json)
    browse_path = out_root / "browse.html"
    browse_path.write_text(html_txt, encoding="utf-8")
    return browse_path


# -----------------------------------------------------------------------------
# Main Orchestrator & CLI
# -----------------------------------------------------------------------------


def run_showcase(
    args: argparse.Namespace,
    custom_fn: Optional[Callable[..., np.ndarray]] = None,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    val_root = args.val_root
    paired_roots = args.paired_roots
    if args.auto_discover_kaggle:
        auto_v, auto_p = _auto_discover_kaggle_paths()
        val_root = val_root or auto_v
        paired_roots = paired_roots or auto_p

    if str(args.modalities).strip().lower() == "all":
        active_modalities = list(ALL_MODALITIES)
    else:
        active_modalities = [m.strip().lower() for m in str(args.modalities).split(",") if m.strip()]

    cfg = Config()
    if args.backbone:
        cfg.GENERATOR_BACKBONE = args.backbone
    if args.vision_encoder:
        cfg.SEMANTIC_ENCODER_TYPE = args.vision_encoder
    if args.mock:
        cfg.GENERATOR_BACKBONE = "mock_tiny"
        cfg.SEMANTIC_ENCODER_TYPE = "mock_tiny"

    use_calibrated = (not bool(args.debug)) if getattr(args, "calibrated", None) is None else bool(args.calibrated)
    scenes_per_regime = max(1, int(getattr(args, "scenes_per_regime", 1) or 1))

    inferencer = None
    if custom_fn is None:
        from inference import ControllableInferencer

        inferencer = ControllableInferencer(
            checkpoint_path=args.model,
            config=cfg,
            feature_corrector_path=args.feature_corrector,
        )
        cfg = inferencer.config
        runner = ShowcaseRunner(
            inferencer=inferencer,
            config=cfg,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
            seed=args.seed,
            s2_strength=args.s2_strength,
            s2_steps=args.s2_steps,
            s2_lock=args.s2_lock,
            s2_guidance=args.s2_guidance,
            s2_corrector_strength=args.s2_corrector_strength,
            use_calibrated=use_calibrated,
        )
    else:
        runner = ShowcaseRunner(
            inferencer=None,
            config=cfg,
            custom_fn=custom_fn,
            has_feature_corrector=bool(args.feature_corrector),
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
            seed=args.seed,
            s2_strength=args.s2_strength,
            s2_steps=args.s2_steps,
            s2_lock=args.s2_lock,
            s2_guidance=args.s2_guidance,
            s2_corrector_strength=args.s2_corrector_strength,
            use_calibrated=use_calibrated,
        )

    eval_size = 128 if args.debug else int(args.eval_size)
    scenes_per_cat = 1 if args.debug else int(args.scenes_per_category)
    max_per_mod = 2 if args.debug else int(args.max_cases_per_modality)
    max_paired = 1 if args.debug else int(args.max_paired_per_dataset)
    max_wild = 2 if args.debug else int(args.max_wild)

    scenes_by_cat = discover_categorized_scenes(
        scenes_dir=args.scenes_dir,
        val_root=val_root,
        scenes_per_category=scenes_per_cat,
        eval_size=eval_size,
        mock=bool(args.mock or custom_fn is not None),
    )
    paired_buckets = discover_all_paired_benchmarks(paired_roots) if paired_roots else {}
    wild_paths: List[Path] = []
    if args.wild_dir:
        for w_str in [s.strip() for s in str(args.wild_dir).split(",") if s.strip()]:
            wild_paths.extend(_collect_image_paths(Path(w_str)))
        wild_paths = sorted(set(wild_paths))[:max_wild]

    metrics: Optional[MetricSuite] = None
    if not args.no_metrics:
        metrics = MetricSuite(
            device="cuda",
            use_lpips=(not args.no_lpips),
            use_dists=(not args.no_pyiqa),
            nr_metrics=[] if args.no_pyiqa else ["musiq"],
            allow_pyiqa=(not args.no_pyiqa),
            mock_mode=bool(args.mock or custom_fn is not None),
        )

    pipeline = SelectiveDegradationPipeline(cfg)
    click_overrides = _parse_click_points(args.click_points)
    save_previews = not bool(args.no_previews)
    all_cases: List[Dict[str, Any]] = []

    print(
        f"[Showcase] Categories found: { {k: len(v) for k, v in scenes_by_cat.items()} } | "
        f"Paired: { {k: len(v) for k, v in paired_buckets.items()} } | Wild: {len(wild_paths)}",
        flush=True,
    )

    if "single" in active_modalities and scenes_by_cat:
        print("[Showcase] 1/10 Exporting single degradations...", flush=True)
        all_cases.extend(
            export_single_modality(
                scenes_by_cat, pipeline, runner, metrics, out_root, args.save_png, save_previews, args.seed, args.debug, scenes_per_regime=scenes_per_regime
            )
        )
    if "upscale" in active_modalities and scenes_by_cat:
        print("[Showcase] 2/10 Exporting 2x Super-Resolution upscales...", flush=True)
        all_cases.extend(
            export_upscale_modality(
                scenes_by_cat, runner, metrics, out_root, max_per_mod, args.save_png, save_previews
            )
        )
    if "compound" in active_modalities and scenes_by_cat:
        print("[Showcase] 3/10 Exporting compound restorations...", flush=True)
        all_cases.extend(
            export_compound_modality(
                scenes_by_cat, pipeline, runner, metrics, out_root, args.save_png, save_previews, args.seed, args.debug, scenes_per_regime=scenes_per_regime
            )
        )
    if "selective" in active_modalities and scenes_by_cat:
        print("[Showcase] 4/10 Exporting selective orthogonality & identity lock...", flush=True)
        all_cases.extend(
            export_selective_modality(
                scenes_by_cat, pipeline, runner, metrics, out_root, args.save_png, save_previews, args.seed, args.debug
            )
        )
    if "sliders" in active_modalities and scenes_by_cat:
        print("[Showcase] 5/10 Exporting continuous slider progressions...", flush=True)
        all_cases.extend(
            export_sliders_modality(
                scenes_by_cat, pipeline, runner, metrics, out_root, args.save_png, save_previews, args.seed, args.debug
            )
        )
    if "detail_scale" in active_modalities and scenes_by_cat:
        print("[Showcase] 6/10 Exporting detail_scale progressions...", flush=True)
        all_cases.extend(
            export_detail_scale_modality(
                scenes_by_cat, pipeline, runner, metrics, out_root, min(4, max_per_mod), args.save_png, save_previews, args.seed
            )
        )
    if "spatial" in active_modalities and scenes_by_cat:
        print("[Showcase] 7/10 Exporting 1-click DINOv2 spatial masking & dual-region...", flush=True)
        all_cases.extend(
            export_spatial_modality(
                scenes_by_cat, pipeline, runner, out_root, click_overrides, max_per_mod, args.save_png, save_previews, args.seed
            )
        )
    if "ablation" in active_modalities and scenes_by_cat:
        print("[Showcase] 8/10 Exporting Stage-1 vs Stage-2 vs Raw SD-Turbo ablations...", flush=True)
        all_cases.extend(
            export_ablation_modality(
                scenes_by_cat, pipeline, runner, metrics, out_root, min(4, max_per_mod), args.save_png, save_previews, args.seed
            )
        )
    if "paired" in active_modalities and paired_buckets:
        print("[Showcase] 9/10 Exporting real paired camera benchmarks...", flush=True)
        all_cases.extend(
            export_paired_modality(
                paired_buckets, runner, metrics, out_root, max_paired, eval_size, args.save_png, save_previews
            )
        )
    if "wild" in active_modalities and wild_paths:
        print("[Showcase] 10/10 Exporting unpaired wild photos...", flush=True)
        all_cases.extend(
            export_wild_modality(
                wild_paths, runner, metrics, out_root, eval_size, args.save_png, save_previews
            )
        )

    if inferencer is not None:
        inferencer.model.clear_runtime_contexts()
        gc.collect()

    elapsed = time.perf_counter() - t_start
    cat_counts: Dict[str, int] = {}
    mod_counts: Dict[str, int] = {}
    for c in all_cases:
        cat_counts[c["category"]] = cat_counts.get(c["category"], 0) + 1
        mod_counts[c["modality"]] = mod_counts.get(c["modality"], 0) + 1

    manifest = {
        "schema_version": "1.0",
        "metadata": {
            "model_path": args.model,
            "feature_corrector_path": args.feature_corrector,
            "backbone": cfg.GENERATOR_BACKBONE,
            "eval_size": eval_size,
            "stage2_settings": runner.s2_kwargs,
            "active_modalities": active_modalities,
            "categories_summary": cat_counts,
            "modalities_summary": mod_counts,
            "total_cases": len(all_cases),
            "elapsed_sec": round(elapsed, 2),
        },
        "cases": all_cases,
    }

    manifest_path = out_root / "showcase_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    gallery_path = write_gallery_markdown(out_root / "GALLERY.md", manifest)
    browse_path = write_browse_html(out_root, manifest)

    print(f"\n{'=' * 72}", flush=True)
    print(f"✓ Showcase Export Complete in {elapsed:.1f}s ({len(all_cases)} cases, calibrated={use_calibrated})", flush=True)
    print(f"  - Manifest : {manifest_path}", flush=True)
    print(f"  - Gallery  : {gallery_path}", flush=True)
    print(f"  - Browser  : {browse_path}", flush=True)
    print(f"  - WebP Dir : {out_root / 'images'}", flush=True)
    if getattr(args, "zip", False):
        zip_path = out_root.resolve().with_suffix(".zip")
        with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(out_root.rglob("*")):
                if p.is_file():
                    zf.write(str(p), arcname=str(p.relative_to(out_root.parent)))
        print(f"  - Archive  : {zip_path} ({zip_path.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
    print(f"{'=' * 72}", flush=True)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export Multi-Scene, Multi-Modality Clean WebP Showcase & Manifest for Paper Explainer"
    )
    parser.add_argument("--model", type=str, default=None, help="Path to trained Stage-1 model_best.pt")
    parser.add_argument("--feature-corrector", type=str, default=None, help="Optional UNetFeatureCorrector .pt")
    parser.add_argument("--backbone", type=str, default=None, help="Optional generator backbone override")
    parser.add_argument("--vision-encoder", type=str, default=None, help="Optional vision encoder override")

    parser.add_argument(
        "--scenes-dir",
        type=str,
        default=None,
        help="Comma-separated custom scene folders (supports subfolders like landscapes/, cities/, people/, animals/, nature/, night/, text/)",
    )
    parser.add_argument(
        "--val-root",
        type=str,
        default=None,
        help="Comma-separated clean HR pools (e.g. DIV2K_valid, OST, Flickr2K, Urban100)",
    )
    parser.add_argument(
        "--paired-roots",
        type=str,
        default=None,
        help="Comma-separated real paired dataset roots (GoPro, HIDE, RealBlur-J, RealSR, TextOCR)",
    )
    parser.add_argument("--wild-dir", type=str, default=None, help="Comma-separated unpaired real-world photo folders")
    parser.add_argument("--auto-discover-kaggle", action="store_true", help="Auto-scan /kaggle/input for datasets")

    parser.add_argument(
        "--modalities",
        type=str,
        default="all",
        help="Comma-separated modalities or 'all': single,upscale,compound,selective,sliders,detail_scale,spatial,ablation,paired,wild",
    )
    parser.add_argument("--scenes-per-category", type=int, default=2, help="Diverse scenes picked per category (default: 2)")
    parser.add_argument("--max-cases-per-modality", type=int, default=6, help="Max cases for round-robin modalities (default: 6)")
    parser.add_argument("--max-paired-per-dataset", type=int, default=3, help="Max real paired scenes per dataset (default: 3)")
    parser.add_argument("--max-wild", type=int, default=6, help="Max unpaired wild photos (default: 6)")
    parser.add_argument("--eval-size", type=int, default=768, help="Aspect-preserving max image side in px (default: 768)")
    parser.add_argument("--scenes-per-regime", type=int, default=1, help="Number of scenes exported per single/compound regime (default: 1)")
    parser.add_argument("--calibrated", dest="calibrated", action="store_true", default=None, help="Export human-calibrated 1.5x/2.0x SS + 1x pre-denoise outputs (default ON except --debug)")
    parser.add_argument("--no-calibrated", dest="calibrated", action="store_false", help="Disable calibrated SS outputs (legacy 1x only)")
    parser.add_argument("--zip", action="store_true", help="Zip output directory to <output-dir>.zip for 1-click Kaggle download")
    parser.add_argument("--tile-size", type=int, default=512, help="Inference tile size (default: 512)")
    parser.add_argument("--tile-overlap", type=int, default=96, help="Inference tile overlap (default: 96)")
    parser.add_argument("--s2-strength", type=float, default=0.25, help="Stage-2 refine strength (default: 0.25, grounded)")
    parser.add_argument("--s2-steps", type=int, default=1, help="Stage-2 denoising steps (default: 1)")
    parser.add_argument("--s2-lock", type=float, default=0.75, help="Stage-2 low-freq structure lock (default: 0.75)")
    parser.add_argument("--s2-guidance", type=float, default=0.25, help="Stage-2 fidelity score guidance (default: 0.25)")
    parser.add_argument("--s2-corrector-strength", type=float, default=0.85, help="Stage-2 FeatureCorrector strength (default: 0.85)")
    parser.add_argument("--click-points", type=str, default=None, help="Optional 'stem=x,y;...' overrides for 1-click masks")

    parser.add_argument("--save-png", action="store_true", help="Also save lossless PNG alongside WebP")
    parser.add_argument("--no-previews", action="store_true", help="Skip annotated QA contact sheets in previews/")
    parser.add_argument("--no-metrics", action="store_true", help="Skip PSNR/LPIPS/MUSIQ metric computation")
    parser.add_argument("--no-lpips", action="store_true", help="Disable LPIPS metric")
    parser.add_argument("--no-pyiqa", action="store_true", help="Disable pyiqa (DISTS/MUSIQ)")

    parser.add_argument("--output-dir", type=str, default="./outputs/showcase", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--debug", action="store_true", help="Fast tiny run for quick verification")
    parser.add_argument("--mock", action="store_true", help="Use offline mock_tiny backbones")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_showcase(args)


if __name__ == "__main__":
    main()
