"""Comprehensive Multi-Dataset Evaluation & Hyperparameter Sweet-Spot Discovery Suite.

Tests `ControllableRestorer` + `GenerativeDetailRefiner` (+ optional `UNetFeatureCorrector` &
`DINOv2VisualProjector`) across:
  1. `synthetic`       : 15 single & compound degradation regimes on clean HR benchmarks (Targeted + Blind "all")
  2. `controllability` : Identity lock, clean false-positive stability, selective orthogonality (zero-leakage),
                         partial slider monotonicity (0 -> 1), and spatial masking (L/R split, box, 1-click DINOv2)
  3. `paired`          : Auto-discovered real paired datasets (GoPro, HIDE, RealBlur-J, RealSR, DrealSR, TextOCR,
                         SIDD, SOTS, LOL, DPDD) evaluated at native scale
  4. `wild`            : Unpaired in-the-wild real photos scored with NR-IQA (MUSIQ, CLIPIQA, NIQE) + visual zooms
  5. `sweeps_1d`       : Continuous `detail_scale` (0.0 -> 1.0) Fidelity-vs-Realism Pareto curves
  6. `sweeps_2d`       : 2D heatmaps & visual matrices (`gen_refine_strength x structure_lock` and
                         `pnp_lock x corrector_strength`)

Outputs `REPORT.md`, `summary.json`, `sweet_spot_recommendations.json`, incremental CSVs (`--resume`-safe),
high-DPI Matplotlib charts (`plots/`), and annotated comparison grids with 2.5x detail zoom crops (`visuals/`).
"""

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

if "/kaggle/working/Controllable_Image_Restoration" not in sys.path:
    sys.path.insert(0, "/kaggle/working/Controllable_Image_Restoration")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np

from config import Config, DebugConfig
from data.selective_dataset import (
    SelectiveDegradationPipeline,
    _collect_images,
    _infer_clean_dataset_bucket,
    _infer_paired_dataset_bucket,
    _is_degraded_or_excluded_for_clean_pool,
    _normalize_pair_stem,
    discover_paired_blur_datasets,
    render_text_overlay,
)
from utils.eval_metrics import (
    MetricSuite,
    compute_image_characteristics,
    compute_mae_u8,
    compute_masked_metrics,
    compute_max_abs_diff_u8,
    compute_psnr_rgb,
    compute_psnr_y,
)
from utils.eval_reporting import (
    aggregate_metrics,
    analyze_sweet_spots,
    append_csv_rows,
    load_csv_rows,
    load_existing_csv_keys,
    plot_2d_heatmap,
    plot_ablation_bars,
    plot_detail_scale_curves,
    plot_pareto_frontier,
    plot_partial_monotonicity,
    plot_runtime_vs_quality,
    render_2d_visual_matrix,
    render_comparison_grid,
    render_diff_heatmap,
    select_highest_detail_crop_box,
    write_markdown_report,
)
from utils.semantic_mask import build_spatial_action_overlay, parse_action_spec, render_mask_overlay_preview


# =============================================================================
# 1. Preset Matrix Definition (22 Presets Across fast / standard / exhaustive)
# =============================================================================


@dataclass(frozen=True)
class EvalPreset:
    """Single inference configuration evaluated across regimes and datasets."""

    name: str
    family: str  # "stage1", "s2_vanilla", "s2_corr", "s2_vp", "s2_full", "bypass"
    tier: str = "standard"  # "fast", "standard", "exhaustive"
    steps: int = 1
    detail_scale: float = 0.50
    fidelity_scale: float = 1.0
    gen_refine: float = 0.0
    gen_steps: int = 2
    structure_lock: float = 0.55
    pnp_lock: float = 0.50
    guidance_scale: float = 0.35
    adaptive_strength: bool = True
    use_visual_projector: bool = False
    visual_steer_alpha: float = 1.0
    corrector_strength: float = 0.0
    bypass_trained: bool = False


ALL_PRESETS: Tuple[EvalPreset, ...] = (
    # Tier A: Stage-1 Only
    EvalPreset("S1_fid_d0.0", "stage1", tier="fast", detail_scale=0.0),
    EvalPreset("S1_bal_d0.35", "stage1", tier="standard", detail_scale=0.35),
    EvalPreset("S1_mid_d0.65", "stage1", tier="fast", detail_scale=0.65),
    EvalPreset("S1_det_d1.0", "stage1", tier="fast", detail_scale=1.0),
    EvalPreset("S1_2step_d0.5", "stage1", tier="exhaustive", steps=2, detail_scale=0.50),
    # Tier B: Stage-1 + Raw SD-Turbo Refine (No Visual Projector, No Feature Corrector)
    EvalPreset(
        "S2_vanilla_low", "s2_vanilla", tier="standard", detail_scale=0.50,
        gen_refine=0.30, gen_steps=1, structure_lock=0.65, pnp_lock=0.50, guidance_scale=0.35,
    ),
    EvalPreset(
        "S2_vanilla_mid", "s2_vanilla", tier="fast", detail_scale=0.50,
        gen_refine=0.50, gen_steps=2, structure_lock=0.55, pnp_lock=0.50, guidance_scale=0.35,
    ),
    EvalPreset(
        "S2_vanilla_nopnp", "s2_vanilla", tier="standard", detail_scale=0.50,
        gen_refine=0.50, gen_steps=2, structure_lock=0.55, pnp_lock=0.0, guidance_scale=0.35,
    ),
    EvalPreset(
        "S2_vanilla_high", "s2_vanilla", tier="exhaustive", detail_scale=0.50,
        gen_refine=0.70, gen_steps=2, structure_lock=0.45, pnp_lock=0.65, guidance_scale=0.35,
    ),
    # Tier C: Stage-1 + Feature Corrector (`up_1 + up_2`)
    EvalPreset(
        "S2_corr_1step_t299", "s2_corr", tier="fast", detail_scale=0.50,
        gen_refine=0.40, gen_steps=1, structure_lock=0.55, pnp_lock=0.0, guidance_scale=0.0,
        corrector_strength=1.0,
    ),
    EvalPreset(
        "S2_corr_1step_pnp", "s2_corr", tier="standard", detail_scale=0.50,
        gen_refine=0.40, gen_steps=1, structure_lock=0.55, pnp_lock=0.50, guidance_scale=0.35,
        corrector_strength=1.0,
    ),
    EvalPreset(
        "S2_corr_2step_bal", "s2_corr", tier="fast", detail_scale=0.50,
        gen_refine=0.50, gen_steps=2, structure_lock=0.55, pnp_lock=0.50, guidance_scale=0.35,
        corrector_strength=1.0,
    ),
    EvalPreset(
        "S2_corr_2step_strong", "s2_corr", tier="standard", detail_scale=0.50,
        gen_refine=0.65, gen_steps=2, structure_lock=0.45, pnp_lock=0.55, guidance_scale=0.35,
        corrector_strength=1.25,
    ),
    EvalPreset(
        "S2_corr_low_lock", "s2_corr", tier="exhaustive", detail_scale=0.50,
        gen_refine=0.50, gen_steps=2, structure_lock=0.30, pnp_lock=0.35, guidance_scale=0.35,
        corrector_strength=1.0,
    ),
    EvalPreset(
        "S2_corr_no_adapt", "s2_corr", tier="exhaustive", detail_scale=0.50,
        gen_refine=0.50, gen_steps=2, structure_lock=0.55, pnp_lock=0.50, guidance_scale=0.35,
        adaptive_strength=False, corrector_strength=1.0,
    ),
    # Tier D: Stage-1 + DINOv2 Visual Projector
    EvalPreset(
        "S2_vp_only", "s2_vp", tier="fast", detail_scale=0.50,
        gen_refine=0.50, gen_steps=2, structure_lock=0.55, pnp_lock=0.50, guidance_scale=0.35,
        use_visual_projector=True, visual_steer_alpha=1.0,
    ),
    EvalPreset(
        "S2_vp_steer0", "s2_vp", tier="standard", detail_scale=0.50,
        gen_refine=0.50, gen_steps=2, structure_lock=0.55, pnp_lock=0.50, guidance_scale=0.35,
        use_visual_projector=True, visual_steer_alpha=0.0,
    ),
    EvalPreset(
        "S2_vp_steer1.5", "s2_vp", tier="exhaustive", detail_scale=0.50,
        gen_refine=0.50, gen_steps=2, structure_lock=0.55, pnp_lock=0.50, guidance_scale=0.35,
        use_visual_projector=True, visual_steer_alpha=1.5,
    ),
    # Tier E: Full Stack (Stage-1 + FeatureCorrector + VisualProjector)
    EvalPreset(
        "S2_full_gentle", "s2_full", tier="standard", detail_scale=0.50,
        gen_refine=0.35, gen_steps=1, structure_lock=0.60, pnp_lock=0.40, guidance_scale=0.25,
        use_visual_projector=True, visual_steer_alpha=1.0, corrector_strength=1.0,
    ),
    EvalPreset(
        "S2_full_balanced", "s2_full", tier="fast", detail_scale=0.50,
        gen_refine=0.50, gen_steps=2, structure_lock=0.55, pnp_lock=0.50, guidance_scale=0.35,
        use_visual_projector=True, visual_steer_alpha=1.0, corrector_strength=1.0,
    ),
    EvalPreset(
        "S2_full_detail", "s2_full", tier="exhaustive", detail_scale=0.80,
        gen_refine=0.65, gen_steps=2, structure_lock=0.40, pnp_lock=0.55, guidance_scale=0.35,
        use_visual_projector=True, visual_steer_alpha=1.0, corrector_strength=1.0,
    ),
    # Tier F: Raw Frozen SD-Turbo Bypass Ablation
    EvalPreset(
        "Raw_SDTurbo_bypass", "bypass", tier="standard", detail_scale=0.0,
        gen_refine=0.50, gen_steps=2, structure_lock=0.55, pnp_lock=0.50, guidance_scale=0.35,
        bypass_trained=True,
    ),
)

_TIER_ORDER = {"fast": 0, "standard": 1, "exhaustive": 2}


def build_preset_suite(
    sweep_tier: str = "standard",
    has_feature_corrector: bool = False,
    has_visual_projector: bool = False,
) -> List[EvalPreset]:
    """Filter active presets by tier and loaded auxiliary checkpoints."""
    max_rank = _TIER_ORDER.get(str(sweep_tier).lower(), 1)
    active: List[EvalPreset] = []
    for p in ALL_PRESETS:
        if _TIER_ORDER.get(p.tier, 1) > max_rank:
            continue
        if p.family == "s2_corr" and not has_feature_corrector:
            continue
        if p.family == "s2_vp" and not has_visual_projector:
            continue
        if p.family == "s2_full" and not (has_feature_corrector and has_visual_projector):
            continue
        active.append(p)
    return active


# =============================================================================
# 2. Synthetic Regimes & Controllability Scenarios
# =============================================================================


SYNTHETIC_REGIMES: List[Dict[str, Any]] = [
    # Single-artifact isolation
    {"name": "denoise_mild", "state": {"denoise": 0.40}, "action": "denoise=1.0", "noise_mode": 0},
    {"name": "denoise_heavy", "state": {"denoise": 0.80}, "action": "denoise=1.0", "noise_mode": 1},
    {"name": "deartifact_jpeg", "state": {"deartifact": 0.80}, "action": "deartifact=1.0", "artifact_mode": 2},
    {"name": "deblur_motion_mod", "state": {"deblur_motion": 0.45}, "action": "deblur_motion=1.0"},
    {"name": "deblur_motion_heavy", "state": {"deblur_motion": 0.80}, "action": "deblur_motion=1.0"},
    {"name": "super_res_2x4x", "state": {"super_resolution": 0.80}, "action": "super_resolution=1.0", "sr_mode": 0},
    {"name": "dehaze", "state": {"dehaze": 0.70}, "action": "dehaze=1.0"},
    {"name": "exposure_dark", "state": {"exposure": -0.70}, "action": "exposure=0.70"},
    {"name": "exposure_bright", "state": {"exposure": 0.65}, "action": "exposure=-0.65"},
    {"name": "warmth_cast", "state": {"warmth": 0.65}, "action": "warmth=-0.65"},
    {
        "name": "text_degraded",
        "state": {"super_resolution": 0.65, "deartifact": 0.60, "deblur_motion": 0.45},
        "action": "super_resolution=1.0,deartifact=1.0,deblur_motion=1.0",
        "render_text": True,
    },
    # Compound real-world regimes
    {
        "name": "night_handheld",
        "state": {"exposure": -0.68, "denoise": 0.72, "deblur_motion": 0.70},
        "action": "denoise=1.0,exposure=0.68,deblur_motion=1.0",
    },
    {
        "name": "web_torture",
        "state": {"super_resolution": 0.72, "deartifact": 0.75, "denoise": 0.45, "warmth": -0.45},
        "action": "super_resolution=1.0,deartifact=1.0,denoise=1.0,warmth=0.45",
        "sr_mode": 1,
    },
    {
        "name": "hazy_lowres",
        "state": {"super_resolution": 0.75, "dehaze": 0.60, "deartifact": 0.50},
        "action": "super_resolution=1.0,dehaze=1.0,deartifact=1.0",
    },
    {
        "name": "mild_everyday",
        "state": {"denoise": 0.45, "deartifact": 0.50, "warmth": 0.55},
        "action": "denoise=1.0,deartifact=1.0,warmth=-0.55",
    },
]

SELECTIVE_SCENARIOS: List[Dict[str, Any]] = [
    {
        "name": "night_keep_blur",
        "state": {"exposure": -0.68, "denoise": 0.72, "deblur_motion": 0.70},
        "selective_action": "denoise=1.0,exposure=0.68,deblur_motion=0.0",
        "kept_degradation": "deblur_motion",
    },
    {
        "name": "mild_keep_warmth",
        "state": {"denoise": 0.45, "deartifact": 0.50, "warmth": 0.55},
        "selective_action": "denoise=1.0,deartifact=1.0,warmth=0.0",
        "kept_degradation": "warmth",
    },
    {
        "name": "haze_keep_haze",
        "state": {"super_resolution": 0.78, "dehaze": 0.55, "deartifact": 0.55},
        "selective_action": "super_resolution=1.0,deartifact=1.0,dehaze=0.0",
        "kept_degradation": "dehaze",
    },
    {
        "name": "web_dejpeg_only",
        "state": {"super_resolution": 0.72, "deartifact": 0.75, "denoise": 0.45},
        "selective_action": "deartifact=1.0,super_resolution=0.0,denoise=0.0",
        "kept_degradation": "super_resolution+denoise",
    },
]


# =============================================================================
# 3. Generalized Dataset Auto-Discovery & Deterministic Cropping
# =============================================================================


_GENERAL_PAIRED_FOLDER_SPECS: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...], str], ...] = (
    # (degraded_dir_names, gt_dir_names, default_action)
    (("lr", "lr_x4", "lr_x2", "lr_bicubic", "lq", "test_lr", "lr_bicubic_x4", "lr_bicubic_x2"),
     ("hr", "hq", "gt", "test_hr", "sharp", "clean"),
     "super_resolution=1.0"),
    (("noisy", "noise", "input_noisy"),
     ("clean", "gt", "target", "ground_truth"),
     "denoise=1.0"),
    (("hazy", "haze", "foggy"),
     ("gt", "clear", "clean", "sharp", "target"),
     "dehaze=1.0"),
    (("low", "lowlight", "dark"),
     ("high", "normal", "gt", "clean"),
     "exposure=0.70,denoise=0.70"),
)

_LR_SUFFIX_RE = re.compile(r"^(?P<stem>.+?)_(?:LR|lr)(?P<scale>[234])?$", re.IGNORECASE)
_HR_SUFFIX_RE = re.compile(r"^(?P<stem>.+?)_(?:HR|hr)$", re.IGNORECASE)


def _infer_general_bucket_and_action(deg_path: Path, default_action: str) -> Tuple[str, str]:
    low = str(deg_path).replace("\\", "/").lower()
    if "realsr" in low:
        return "realsr", "super_resolution=1.0"
    if "drealsr" in low:
        return "drealsr", "super_resolution=1.0"
    if "div2k" in low:
        return "div2k_sr", "super_resolution=1.0"
    if "sidd" in low:
        return "sidd", "denoise=1.0"
    if "cbsd" in low or "bsd68" in low:
        return "cbsd68", "denoise=1.0"
    if "sots" in low or "reside" in low or "haze" in low:
        return "sots_haze", "dehaze=1.0"
    if "lol" in low:
        return "lol_lowlight", "exposure=0.70,denoise=0.70"
    bkey = _infer_paired_dataset_bucket(deg_path)
    if bkey == "textocr":
        return "textocr", "deblur_motion=1.0,super_resolution=0.70"
    if bkey == "dpdd":
        return "dpdd", "super_resolution=1.0"
    if bkey in ("gopro", "hide", "realblur", "blurdataset"):
        return bkey, "deblur_motion=1.0"
    return bkey, default_action


def discover_all_paired_benchmarks(
    roots_spec: Optional[str],
    exclude_domain_subsets: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    """Auto-discover real paired test benchmarks (GoPro, HIDE, RealBlur, RealSR, DrealSR, TextOCR, SIDD, SOTS, LOL)."""
    if not roots_spec:
        return {}
    raw_roots = [s.strip() for s in str(roots_spec).split(",") if s.strip()]
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    seen_sigs = set()

    def _add(deg_p: Path, gt_p: Path, def_act: str):
        sig = (str(deg_p), str(gt_p))
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)
        bkey, act = _infer_general_bucket_and_action(deg_p, def_act)
        buckets.setdefault(bkey, []).append({"deg_path": deg_p, "gt_path": gt_p, "default_action": act})

    # 1. Reuse repo blur/text/defocus discovery (test/val split)
    blur_pairs = discover_paired_blur_datasets(
        raw_roots,
        default_channel="deblur_motion",
        is_train=False,
        exclude_domain_subsets=exclude_domain_subsets,
    )
    for bp, sp, ch in blur_pairs:
        def_act = "super_resolution=1.0" if ch == "super_resolution" else "deblur_motion=1.0"
        _add(bp, sp, def_act)

    # 2. Discover sibling SR / Denoise / Dehaze / Low-Light folders AND same-folder *_LR4 <-> *_HR pairs
    for r_str in raw_roots:
        if not os.path.exists(r_str):
            continue
        for cur_dir, dirs, files in os.walk(r_str, followlinks=True):
            lower_dirs = {d.lower(): d for d in dirs}

            # 2a. Sibling folder matching
            for deg_names, gt_names, def_act in _GENERAL_PAIRED_FOLDER_SPECS:
                found_deg = [lower_dirs[k] for k in deg_names if k in lower_dirs]
                found_gt = [lower_dirs[k] for k in gt_names if k in lower_dirs]
                if not found_deg or not found_gt:
                    continue
                gt_dir = Path(cur_dir) / found_gt[0]
                gt_imgs = _collect_images(gt_dir)
                if not gt_imgs:
                    continue
                gt_index: Dict[str, Path] = {}
                for gp in gt_imgs:
                    rel = os.path.splitext(os.path.relpath(str(gp), str(gt_dir)))[0]
                    gt_index[_normalize_pair_stem(rel)] = gp
                for d_sub in found_deg:
                    d_dir = Path(cur_dir) / d_sub
                    for dp in _collect_images(d_dir):
                        rel_d = os.path.splitext(os.path.relpath(str(dp), str(d_dir)))[0]
                        k_d = _normalize_pair_stem(rel_d)
                        # Also strip trailing x2/x4/LR2/LR4 suffixes on stem
                        k_clean = re.sub(r"(?:x[234]|_lr[234]?|_x[234])$", "", k_d, flags=re.IGNORECASE)
                        gt_match = gt_index.get(k_d) or gt_index.get(k_clean)
                        if gt_match is not None:
                            _add(dp, gt_match, def_act)

            # 2b. Same-folder RealSR/DrealSR suffix matching (*_LR4.png <-> *_HR.png)
            hr_by_stem: Dict[str, Path] = {}
            lr_candidates: List[Tuple[str, Path]] = []
            for fname in files:
                stem, ext = os.path.splitext(fname)
                if ext.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}:
                    continue
                m_hr = _HR_SUFFIX_RE.match(stem)
                if m_hr:
                    hr_by_stem[m_hr.group("stem").lower()] = Path(cur_dir) / fname
                    continue
                m_lr = _LR_SUFFIX_RE.match(stem)
                if m_lr:
                    lr_candidates.append((m_lr.group("stem").lower(), Path(cur_dir) / fname))
            for lr_stem, lr_p in lr_candidates:
                if lr_stem in hr_by_stem:
                    _add(lr_p, hr_by_stem[lr_stem], "super_resolution=1.0")

    for k in buckets:
        buckets[k].sort(key=lambda d: str(d["deg_path"]))
    return dict(sorted(buckets.items()))


def auto_discover_kaggle_roots() -> Tuple[Optional[str], Optional[str]]:
    """Best-effort scan of `/kaggle/input` for clean validation and paired benchmark directories."""
    kroot = Path("/kaggle/input")
    if not kroot.exists():
        return None, None
    val_dirs: List[str] = []
    paired_dirs: List[str] = []
    for sub in sorted(kroot.iterdir()):
        low = sub.name.lower()
        if any(tok in low for tok in ("div2k", "df2k", "flickr", "urban100", "cbsd")):
            # Prefer test/valid subfolder if present
            for cand in (sub / "test" / "DIV2K_valid", sub / "DIV2K_valid_HR", sub / "valid", sub):
                if cand.exists():
                    val_dirs.append(str(cand))
                    break
        if any(tok in low for tok in ("deblur", "dblur", "gopro", "realblur", "realsr", "drealsr", "textocr", "sidd")):
            paired_dirs.append(str(sub))
    return (",".join(val_dirs) if val_dirs else None), (",".join(paired_dirs) if paired_dirs else None)


def _read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not decode image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _prepare_eval_image(rgb_u8: np.ndarray, eval_size: int, mode: str = "sharp") -> np.ndarray:
    """Deterministically crop or resize a single image to multiple-of-8 evaluation size."""
    h, w = rgb_u8.shape[:2]
    if eval_size <= 0:
        nh = max(64, (h // 8) * 8)
        nw = max(64, (w // 8) * 8)
        return rgb_u8[:nh, :nw].copy()

    sz = max(64, (int(eval_size) // 8) * 8)
    if mode == "resize":
        scale = float(sz) / float(max(h, w))
        nh = max(64, int(round((h * scale) / 8.0)) * 8)
        nw = max(64, int(round((w * scale) / 8.0)) * 8)
        return cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)

    if h >= sz and w >= sz:
        if mode == "sharp":
            y0, x0, y1, x1 = select_highest_detail_crop_box(rgb_u8, crop_size=sz)
            return rgb_u8[y0:y1, x0:x1].copy()
        y0 = (h - sz) // 2
        x0 = (w - sz) // 2
        return rgb_u8[y0 : y0 + sz, x0 : x0 + sz].copy()

    nh = max(64, (min(h, sz) // 8) * 8)
    nw = max(64, (min(w, sz) // 8) * 8)
    return cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_CUBIC)


def _prepare_paired_eval_images(
    deg_u8: np.ndarray,
    gt_u8: np.ndarray,
    eval_size: int,
    crop_mode: str = "center",
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Align paired `(deg, gt)` at native HR scale (bicubic-upscaling LR for RealSR/DrealSR) and crop."""
    dh, dw = deg_u8.shape[:2]
    gh, gw = gt_u8.shape[:2]
    sr_scale = 1.0
    if (dh, dw) != (gh, gw):
        if dh < gh and dw < gw:
            sr_scale = round(float(gh) / float(max(1, dh)), 2)
        deg_u8 = cv2.resize(deg_u8, (gw, gh), interpolation=cv2.INTER_CUBIC)

    if eval_size <= 0 or crop_mode == "full":
        nh = max(64, (gh // 8) * 8)
        nw = max(64, (gw // 8) * 8)
        return deg_u8[:nh, :nw].copy(), gt_u8[:nh, :nw].copy(), sr_scale

    sz = max(64, (int(eval_size) // 8) * 8)
    if crop_mode == "resize":
        scale = float(sz) / float(max(gh, gw))
        nh = max(64, int(round((gh * scale) / 8.0)) * 8)
        nw = max(64, int(round((gw * scale) / 8.0)) * 8)
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        return cv2.resize(deg_u8, (nw, nh), interpolation=interp), cv2.resize(gt_u8, (nw, nh), interpolation=interp), sr_scale

    if gh >= sz and gw >= sz:
        if crop_mode == "sharp":
            y0, x0, y1, x1 = select_highest_detail_crop_box(gt_u8, crop_size=sz)
        else:
            y0 = (gh - sz) // 2
            x0 = (gw - sz) // 2
            y1, x1 = y0 + sz, x0 + sz
        return deg_u8[y0:y1, x0:x1].copy(), gt_u8[y0:y1, x0:x1].copy(), sr_scale

    nh = max(64, (gh // 8) * 8)
    nw = max(64, (gw // 8) * 8)
    return deg_u8[:nh, :nw].copy(), gt_u8[:nh, :nw].copy(), sr_scale


def _generate_synthetic_demo_images(n: int = 4, size: int = 128) -> List[Tuple[str, np.ndarray]]:
    """Generate deterministic structured synthetic RGB images for `--mock` / offline testing."""
    out: List[Tuple[str, np.ndarray]] = []
    for i in range(n):
        yy, xx = np.meshgrid(np.linspace(15, 240, size), np.linspace(15, 240, size), indexing="ij")
        img = np.stack(
            [
                (xx + i * 25) % 255,
                (yy + i * 40) % 255,
                np.clip(128 + 0.35 * xx - 0.3 * yy, 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)
        cv2.circle(img, (size // 2, size // 2), size // 5, (230, 75, 60), -1)
        cv2.rectangle(img, (size // 8, size // 8), (size // 3, size - size // 6), (50, 210, 190), -1)
        # High-frequency checkerboard patch
        q = size // 4
        cb = (((np.arange(q)[:, None] + np.arange(q)[None, :]) % 2) * 190 + 30).astype(np.uint8)
        img[size - q - 4 : size - 4, size - q - 4 : size - 4] = cb[:, :, None]
        out.append((f"mock_img_{i:02d}", img))
    return out


# =============================================================================
# 4. Fast Stage-1 Caching Inference Runner
# =============================================================================


class CachedEvalRunner:
    """Runs presets with Stage-1 tensor caching per image (3-4x speedup, bit-identical to `inference.py`)."""

    def __init__(
        self,
        inferencer: Any = None,
        config: Optional[Config] = None,
        custom_fn: Optional[Callable] = None,
        tile_size: Optional[int] = None,
        tile_overlap: Optional[int] = None,
        seed: int = 42,
    ):
        self.inferencer = inferencer
        self.config = config or (inferencer.config if inferencer is not None else Config())
        self.custom_fn = custom_fn
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.seed = int(seed)
        self._s1_cache: Dict[Tuple, Tuple[Any, float, Any, Any]] = {}

    def clear_image_cache(self) -> None:
        self._s1_cache.clear()

    def extract_one_click_mask(self, rgb_u8: np.ndarray, point_xy: Tuple[float, float] = (0.5, 0.5)) -> np.ndarray:
        """Extract 1-click DINOv2 mask when inferencer is loaded, else fallback radial Gaussian mask."""
        h, w = rgb_u8.shape[:2]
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
                self.inferencer.model.semantic_encoder, src_t, point_xy=point_xy, feather_sigma=6.0
            )
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cy, cx = point_xy[1] * h, point_xy[0] * w
        dist2 = ((yy - cy) / max(1.0, 0.28 * h)) ** 2 + ((xx - cx) / max(1.0, 0.28 * w)) ** 2
        return np.exp(-0.5 * dist2).astype(np.float32)

    def run_preset(
        self,
        rgb_u8: np.ndarray,
        action: str,
        preset: EvalPreset,
        bg_action: str = "none",
        mask_2d: Optional[np.ndarray] = None,
        cache_tag: str = "",
    ) -> Tuple[np.ndarray, float, float]:
        """Run `preset` on `rgb_u8` and return `(pred_u8, total_runtime_ms, effective_gen_strength)`."""
        if self.custom_fn is not None:
            t0 = time.perf_counter()
            pred_u8 = self.custom_fn(rgb_u8, action, preset, bg_action=bg_action, mask_2d=mask_2d)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            eff_g = preset.gen_refine if action.strip().lower() not in ("none", "zero", "identity") else 0.0
            return pred_u8, dt_ms, eff_g

        import torch

        inf = self.inferencer
        dev = inf.device
        use_amp = (dev.type == "cuda") and bool(inf.config.USE_AMP)
        h, w = rgb_u8.shape[:2]
        eff_tile = int(getattr(inf.config, "INFERENCE_TILE_SIZE", 512) or 0) if self.tile_size is None else int(self.tile_size)
        eff_ov = int(getattr(inf.config, "INFERENCE_TILE_OVERLAP", 96) or 0) if self.tile_overlap is None else int(self.tile_overlap)

        s1_key = (
            cache_tag,
            action,
            bg_action,
            preset.steps,
            round(preset.fidelity_scale, 4),
            round(preset.detail_scale, 4),
            bool(preset.bypass_trained),
            mask_2d is not None,
        )

        if s1_key in self._s1_cache:
            pred_t, s1_ms, overlay, src_t = self._s1_cache[s1_key]
        else:
            src_t = (
                torch.from_numpy(rgb_u8.astype(np.float32) / 255.0)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(dev)
            )
            signed_types = getattr(inf.config, "SIGNED_ACTION_TYPES", ["exposure", "warmth"])
            fg_vec = parse_action_spec(action, inf.config.DEGRADATION_TYPES, signed_types=signed_types)
            bg_vec = parse_action_spec(bg_action, inf.config.DEGRADATION_TYPES, signed_types=signed_types)
            if mask_2d is None:
                overlay = torch.from_numpy(fg_vec).unsqueeze(0).to(device=dev, dtype=torch.float32)
            else:
                overlay = build_spatial_action_overlay(h, w, fg_vec, bg_vec, mask_2d=mask_2d, device=dev)

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            if preset.bypass_trained:
                pred_t = src_t
            else:
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                    pred_t = inf.model.sample(
                        src_01=src_t,
                        action_input=overlay,
                        steps=int(preset.steps),
                        fidelity_scale=float(preset.fidelity_scale),
                        detail_scale=float(preset.detail_scale),
                        tile_size=eff_tile,
                        tile_overlap=eff_ov,
                    )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            s1_ms = (time.perf_counter() - t0) * 1000.0
            self._s1_cache[s1_key] = (pred_t, s1_ms, overlay, src_t)

        # Stage-2 Generative Refine (mirrors inference.py:320-351 identically)
        eff_gen_strength = float(preset.gen_refine or 0.0)
        gated_strength = 0.0
        s2_ms = 0.0
        final_t = pred_t

        if eff_gen_strength > 1e-4:
            if preset.bypass_trained:
                gated_strength = eff_gen_strength
            else:
                act_map_4d = inf.model.action_overlay.ensure_spatial_map(overlay, h, w)
                gated_strength = float(inf.model._compute_inference_detail_scale(act_map_4d, eff_gen_strength))
            if gated_strength > 1e-4:
                mask_t = (
                    torch.from_numpy(mask_2d).to(device=dev, dtype=torch.float32) if mask_2d is not None else None
                )
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t1 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                    final_t = inf.refiner.refine(
                        restored_01=pred_t,
                        strength=gated_strength,
                        prompt="",
                        structure_lock=float(preset.structure_lock),
                        steps=int(preset.gen_steps),
                        seed=self.seed,
                        tile_size=eff_tile,
                        tile_overlap=eff_ov,
                        mask_2d=mask_t,
                        guidance_scale=float(preset.guidance_scale),
                        src_01=(None if preset.bypass_trained else src_t),
                        adaptive_strength=(bool(preset.adaptive_strength) and not preset.bypass_trained),
                        use_visual_projector=bool(preset.use_visual_projector),
                        visual_steer_alpha=float(preset.visual_steer_alpha),
                        pnp_lock=float(preset.pnp_lock),
                        corrector_strength=float(preset.corrector_strength),
                    )
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                s2_ms = (time.perf_counter() - t1) * 1000.0

        pred_u8 = np.clip(
            np.round(final_t[0].float().permute(1, 2, 0).cpu().numpy() * 255.0), 0.0, 255.0
        ).astype(np.uint8)
        return pred_u8, (s1_ms + s2_ms), gated_strength


# =============================================================================
# 5. Suite Execution Functions
# =============================================================================


def _spearman_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 3 or len(xs) != len(ys):
        return 0.0
    xa = np.asarray(xs, dtype=np.float64)
    ya = np.asarray(ys, dtype=np.float64)
    if np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(xa)).astype(np.float64)
    ry = np.argsort(np.argsort(ya)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def _format_panel_footer(m: Dict[str, Any], runtime_ms: Optional[float] = None) -> Tuple[str, str]:
    f1_parts = []
    if "psnr_y" in m:
        f1_parts.append(f"PSNR-Y {m['psnr_y']:.2f}dB")
    if "lpips" in m:
        f1_parts.append(f"LPIPS {m['lpips']:.3f}")
    elif "edge_grad_l1" in m:
        f1_parts.append(f"Edge {m['edge_grad_l1']:.3f}")
    if "musiq" in m:
        f1_parts.append(f"MUSIQ {m['musiq']:.1f}")
    f2_parts = []
    if "sharpness_ratio_vs_gt" in m:
        f2_parts.append(f"Shp {m['sharpness_ratio_vs_gt']:.2f}x")
    elif "sharpness_ratio_vs_src" in m:
        f2_parts.append(f"Shp {m['sharpness_ratio_vs_src']:.2f}x")
    if "color_delta_e" in m:
        f2_parts.append(f"dE {m['color_delta_e']:.1f}")
    if runtime_ms is not None and runtime_ms > 0:
        f2_parts.append(f"{runtime_ms:.0f}ms")
    return " | ".join(f1_parts), " | ".join(f2_parts)


def _save_png(path: Path, rgb_u8: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))
    return path


def _select_top_visual_presets(presets: Sequence[EvalPreset], max_cols: int = 6) -> List[EvalPreset]:
    """Pick representative presets across families for clean contact sheets."""
    priority = [
        "S1_fid_d0.0",
        "S1_det_d1.0",
        "S2_vanilla_mid",
        "S2_corr_1step_t299",
        "S2_corr_2step_bal",
        "S2_vp_only",
        "S2_full_balanced",
        "Raw_SDTurbo_bypass",
    ]
    by_name = {p.name: p for p in presets}
    picked: List[EvalPreset] = [by_name[n] for n in priority if n in by_name]
    for p in presets:
        if p not in picked:
            picked.append(p)
    return picked[:max_cols]


def run_synthetic_suite(
    clean_items: Sequence[Tuple[str, str, np.ndarray]],
    config: Config,
    runner: CachedEvalRunner,
    metrics: MetricSuite,
    presets: Sequence[EvalPreset],
    model_label: str,
    out_dir: Path,
    csv_path: Path,
    existing_keys: set,
    sweep_tier: str,
    max_visuals: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Suite 1: 15 synthetic single & compound regimes (Targeted + Blind 'all')."""
    print(f"\n[Suite 1/6] Synthetic Multi-Regime Evaluation ({len(clean_items)} clean imgs x {len(SYNTHETIC_REGIMES)} regimes)...", flush=True)
    pipeline = SelectiveDegradationPipeline(config)
    vis_presets = {p.name for p in _select_top_visual_presets(presets, max_cols=6)}
    blind_presets = [p for p in presets if p.name in ("S1_fid_d0.0", "S1_det_d1.0", "S2_corr_2step_bal", "S2_full_balanced", "S2_vanilla_mid")]
    if sweep_tier == "fast":
        blind_presets = blind_presets[:2]

    new_rows: List[Dict[str, Any]] = []
    vis_dir = out_dir / "visuals" / "synthetic_regimes"

    for r_idx, reg in enumerate(SYNTHETIC_REGIMES):
        reg_name = reg["name"]
        for i_idx, (bucket, img_id, clean_base) in enumerate(clean_items):
            rng = np.random.default_rng(seed + r_idx * 997 + i_idx * 31)
            clean_u8 = render_text_overlay(clean_base, rng=rng) if reg.get("render_text") else clean_base
            h, w = clean_u8.shape[:2]
            params = pipeline.sample_params(h, w, rng=rng)
            if "noise_mode" in reg:
                params.noise_mode = int(reg["noise_mode"])
            if "artifact_mode" in reg:
                params.artifact_mode = int(reg["artifact_mode"])
            if "sr_mode" in reg:
                params.sr_mode = int(reg["sr_mode"])

            s_src = np.zeros(config.NUM_ACTIONS, dtype=np.float32)
            for k_deg, val in reg["state"].items():
                if k_deg in pipeline.type_to_idx:
                    s_src[pipeline.type_to_idx[k_deg]] = float(val)
            deg_u8 = pipeline.render_with_params(clean_u8, s_src, params)
            chars = compute_image_characteristics(deg_u8)

            # Record degraded baseline
            base_key = (model_label, "synthetic", bucket, reg_name, img_id, "targeted", "Degraded_Input")
            deg_m = metrics.evaluate_pair(deg_u8, clean_u8, src_u8=deg_u8, compute_nr=(i_idx < 4))
            if base_key not in existing_keys:
                row = {
                    "model_label": model_label,
                    "suite": "synthetic",
                    "dataset": bucket,
                    "regime": reg_name,
                    "image_id": img_id,
                    "action_mode": "targeted",
                    "action_spec": "none",
                    "preset": "Degraded_Input",
                    "preset_family": "baseline",
                    "runtime_ms": 0.0,
                    "effective_gen_strength": 0.0,
                    **chars,
                    **deg_m,
                }
                new_rows.append(row)
                existing_keys.add(base_key)

            want_vis = i_idx < max_visuals
            panels = (
                [
                    ("1. Ground Truth", clean_u8, "Reference GT", ""),
                    ("2. Degraded Input", deg_u8, *_format_panel_footer(deg_m)),
                ]
                if want_vis
                else []
            )

            runner.clear_image_cache()
            # Targeted action across all active presets
            for p in presets:
                rk = (model_label, "synthetic", bucket, reg_name, img_id, "targeted", p.name)
                if rk in existing_keys and not (want_vis and p.name in vis_presets):
                    continue
                pred_u8, rt_ms, eff_g = runner.run_preset(
                    deg_u8, reg["action"], p, cache_tag=f"syn_{r_idx}_{i_idx}"
                )
                m = metrics.evaluate_pair(pred_u8, clean_u8, src_u8=deg_u8, compute_nr=(i_idx < 4))
                if rk not in existing_keys:
                    row = {
                        "model_label": model_label,
                        "suite": "synthetic",
                        "dataset": bucket,
                        "regime": reg_name,
                        "image_id": img_id,
                        "action_mode": "targeted",
                        "action_spec": reg["action"],
                        "preset": p.name,
                        "preset_family": p.family,
                        "runtime_ms": round(rt_ms, 2),
                        "effective_gen_strength": round(eff_g, 4),
                        **chars,
                        **m,
                    }
                    new_rows.append(row)
                    existing_keys.add(rk)
                if want_vis and p.name in vis_presets:
                    panels.append((p.name, pred_u8, *_format_panel_footer(m, rt_ms)))

            # Blind "all" preset comparison (measures Targeted vs Blind gap)
            for p in blind_presets:
                rk_b = (model_label, "synthetic", bucket, reg_name, img_id, "blind_all", p.name)
                if rk_b in existing_keys:
                    continue
                pred_b, rt_b, eff_gb = runner.run_preset(
                    deg_u8, "all", p, cache_tag=f"syn_all_{r_idx}_{i_idx}"
                )
                mb = metrics.evaluate_pair(pred_b, clean_u8, src_u8=deg_u8, compute_nr=False)
                new_rows.append(
                    {
                        "model_label": model_label,
                        "suite": "synthetic",
                        "dataset": bucket,
                        "regime": reg_name,
                        "image_id": img_id,
                        "action_mode": "blind_all",
                        "action_spec": "all",
                        "preset": p.name,
                        "preset_family": p.family,
                        "runtime_ms": round(rt_b, 2),
                        "effective_gen_strength": round(eff_gb, 4),
                        **chars,
                        **mb,
                    }
                )
                existing_keys.add(rk_b)

            runner.clear_image_cache()
            if want_vis and len(panels) > 2:
                sheet = render_comparison_grid(
                    title=f"[{model_label}] Synthetic: {reg_name} ({img_id}) — Action: {reg['action']}",
                    panels=panels,
                    include_zoom=True,
                    zoom_ref_u8=clean_u8,
                )
                _save_png(vis_dir / f"{model_label}_{reg_name}_{img_id}.png", sheet)

        # Flush incrementally after each regime so Kaggle timeouts lose zero work
        if new_rows:
            append_csv_rows(csv_path, new_rows)
            new_rows = []
        print(f"  ✓ completed synthetic regime '{reg_name}'", flush=True)

    return load_csv_rows(csv_path)


def run_controllability_suite(
    clean_items: Sequence[Tuple[str, str, np.ndarray]],
    config: Config,
    runner: CachedEvalRunner,
    metrics: MetricSuite,
    model_label: str,
    out_dir: Path,
    ctrl_csv_path: Path,
    max_visuals: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Suite 2: Identity lock, false-positive clean stability, selective orthogonality, monotonicity & masks."""
    print(f"\n[Suite 2/6] Controllability, Orthogonality & Spatial Masking Audit...", flush=True)
    pipeline = SelectiveDegradationPipeline(config)
    signed_types = getattr(config, "SIGNED_ACTION_TYPES", ["exposure", "warmth"])
    vis_dir = out_dir / "visuals" / "controllability"

    p_fid = EvalPreset("S1_fid_d0.0", "stage1", detail_scale=0.0)
    p_det = EvalPreset("S1_mid_d0.65", "stage1", detail_scale=0.65)

    ctrl_rows: List[Dict[str, Any]] = []
    partial_rows: List[Dict[str, Any]] = []
    sub_items = list(clean_items[: max(2, min(6, len(clean_items)))])

    # 2A. Identity Lock + Clean False-Positive Stability
    for i_idx, (_b, img_id, clean_u8) in enumerate(sub_items):
        rng = np.random.default_rng(seed + 500 + i_idx)
        h, w = clean_u8.shape[:2]
        params = pipeline.sample_params(h, w, rng=rng)
        s_src = np.zeros(config.NUM_ACTIONS, dtype=np.float32)
        s_src[pipeline.type_to_idx["denoise"]] = 0.65
        s_src[pipeline.type_to_idx["deblur_motion"]] = 0.60
        deg_u8 = pipeline.render_with_params(clean_u8, s_src, params)

        pred_id, _, _ = runner.run_preset(deg_u8, "none", p_fid, cache_tag=f"id_{i_idx}")
        ctrl_rows.append(
            {
                "model_label": model_label,
                "test_type": "identity_lock",
                "scenario": "action_none_on_degraded",
                "image_id": img_id,
                "identity_max_diff_u8": round(compute_max_abs_diff_u8(pred_id, deg_u8), 4),
                "identity_mean_diff_u8": round(compute_mae_u8(pred_id, deg_u8), 5),
            }
        )

        # False-positive test: already-clean image with action="all"
        pred_fp, _, _ = runner.run_preset(clean_u8, "all", p_fid, cache_tag=f"fp_{i_idx}")
        m_fp = metrics.evaluate_pair(pred_fp, clean_u8, src_u8=clean_u8)
        ctrl_rows.append(
            {
                "model_label": model_label,
                "test_type": "false_positive_clean",
                "scenario": "action_all_on_clean",
                "image_id": img_id,
                "psnr_vs_clean": round(m_fp["psnr_y"], 3),
                "mae_vs_clean": round(m_fp["mae_u8"], 3),
                "sharpness_ratio_vs_gt": round(m_fp["sharpness_ratio_vs_gt"], 3),
            }
        )
        runner.clear_image_cache()

    # 2B. Selective Orthogonality (Zero-Leakage)
    for s_idx, sc in enumerate(SELECTIVE_SCENARIOS):
        for i_idx, (_b, img_id, clean_u8) in enumerate(sub_items):
            rng = np.random.default_rng(seed + 1100 + s_idx * 41 + i_idx)
            h, w = clean_u8.shape[:2]
            params = pipeline.sample_params(h, w, rng=rng)
            s_src = np.zeros(config.NUM_ACTIONS, dtype=np.float32)
            for k_deg, val in sc["state"].items():
                if k_deg in pipeline.type_to_idx:
                    s_src[pipeline.type_to_idx[k_deg]] = float(val)
            deg_u8 = pipeline.render_with_params(clean_u8, s_src, params)

            a_sel = parse_action_spec(sc["selective_action"], config.DEGRADATION_TYPES, signed_types=signed_types)
            s_tgt_sel = pipeline.compute_target_state(s_src, a_sel)
            tgt_sel_u8 = pipeline.render_with_params(clean_u8, s_tgt_sel, params)

            pred_sel, rt_s, _ = runner.run_preset(deg_u8, sc["selective_action"], p_fid, cache_tag=f"sel_{s_idx}_{i_idx}")
            psnr_sel = compute_psnr_y(pred_sel, tgt_sel_u8)
            psnr_cln = compute_psnr_y(pred_sel, clean_u8)
            ctrl_rows.append(
                {
                    "model_label": model_label,
                    "test_type": "selective_orthogonality",
                    "scenario": sc["name"],
                    "image_id": img_id,
                    "psnr_vs_selective_target": round(psnr_sel, 3),
                    "psnr_vs_clean": round(psnr_cln, 3),
                    "selectivity_margin_db": round(psnr_sel - psnr_cln, 3),
                }
            )
            runner.clear_image_cache()

            if i_idx < min(2, max_visuals):
                hm = render_diff_heatmap(pred_sel, tgt_sel_u8, amplify=4.0)
                panels = [
                    ("1. Degraded Input", deg_u8, f"Kept: {sc['kept_degradation']}", ""),
                    ("2. Exact Selective GT", tgt_sel_u8, "Target (Untouched Kept)", ""),
                    ("3. Model Selective Pred", pred_sel, f"PSNR-Y {psnr_sel:.2f}dB", f"Margin {psnr_sel - psnr_cln:+.2f}dB"),
                    ("4. |Pred - SelGT| x4", hm, "Dark = Zero Leakage", f"{rt_s:.0f}ms"),
                ]
                sheet = render_comparison_grid(
                    title=f"[{model_label}] Orthogonality: {sc['name']} ({sc['selective_action']})",
                    panels=panels,
                    include_zoom=True,
                    zoom_ref_u8=tgt_sel_u8,
                )
                _save_png(vis_dir / f"{model_label}_orthogonality_{sc['name']}_{img_id}.png", sheet)

    # 2C. Partial Slider Monotonicity Sweep (alpha in [0.0, 0.25, 0.50, 0.75, 1.0])
    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]
    for reg_key, state_val, act_sign in (
        ("denoise", 0.75, 1.0),
        ("deblur_motion", 0.75, 1.0),
        ("super_resolution", 0.80, 1.0),
        ("exposure", -0.70, 1.0),
    ):
        for i_idx, (_b, img_id, clean_u8) in enumerate(sub_items[: max(1, min(3, len(sub_items)))]):
            rng = np.random.default_rng(seed + 2200 + i_idx)
            h, w = clean_u8.shape[:2]
            params = pipeline.sample_params(h, w, rng=rng)
            s_src = np.zeros(config.NUM_ACTIONS, dtype=np.float32)
            s_src[pipeline.type_to_idx[reg_key]] = float(state_val)
            deg_u8 = pipeline.render_with_params(clean_u8, s_src, params)

            maes_vs_deg = []
            strip_panels = []
            for a_val in alphas:
                act_mag = a_val * (abs(state_val) if reg_key == "exposure" else 1.0) * act_sign
                spec = "none" if a_val <= 1e-6 else f"{reg_key}={act_mag:.3f}"
                a_vec = parse_action_spec(spec, config.DEGRADATION_TYPES, signed_types=signed_types)
                s_tgt = pipeline.compute_target_state(s_src, a_vec)
                tgt_u8 = pipeline.render_with_params(clean_u8, s_tgt, params)
                pred_a, _, _ = runner.run_preset(deg_u8, spec, p_fid, cache_tag=f"part_{reg_key}_{i_idx}_{a_val}")
                p_tgt = compute_psnr_y(pred_a, tgt_u8)
                m_deg = compute_mae_u8(pred_a, deg_u8)
                maes_vs_deg.append(m_deg)
                partial_rows.append(
                    {
                        "model_label": model_label,
                        "regime": reg_key,
                        "image_id": img_id,
                        "slider_alpha": a_val,
                        "psnr_vs_partial_target": round(p_tgt, 3),
                        "mae_vs_degraded": round(m_deg, 3),
                    }
                )
                if i_idx == 0:
                    strip_panels.append((f"alpha={a_val:.2f}", pred_a, f"vsTgt {p_tgt:.2f}dB", f"|d|Deg {m_deg:.1f}px"))
            runner.clear_image_cache()
            rho = _spearman_corr(alphas, maes_vs_deg)
            ctrl_rows.append(
                {
                    "model_label": model_label,
                    "test_type": "partial_monotonicity",
                    "scenario": reg_key,
                    "image_id": img_id,
                    "monotonicity_spearman": round(rho, 4),
                }
            )
            if i_idx == 0 and strip_panels:
                sheet = render_comparison_grid(
                    title=f"[{model_label}] Partial Slider Sweep: {reg_key} ({img_id}, Spearman={rho:.3f})",
                    panels=strip_panels,
                    include_zoom=False,
                    zoom_ref_u8=clean_u8,
                    panel_size=240,
                )
                _save_png(vis_dir / f"{model_label}_partial_strip_{reg_key}.png", sheet)

    # 2D. Spatial Mask Isolation (L/R Split + Center Box + 1-Click Semantic Mask)
    for i_idx, (_b, img_id, clean_u8) in enumerate(sub_items[: max(1, min(3, len(sub_items)))]):
        rng = np.random.default_rng(seed + 3300 + i_idx)
        h, w = clean_u8.shape[:2]
        params = pipeline.sample_params(h, w, rng=rng)
        s_src = np.zeros(config.NUM_ACTIONS, dtype=np.float32)
        s_src[pipeline.type_to_idx["denoise"]] = 0.65
        s_src[pipeline.type_to_idx["deblur_motion"]] = 0.65
        deg_u8 = pipeline.render_with_params(clean_u8, s_src, params)

        split_m = np.zeros((h, w), dtype=np.float32)
        split_m[:, : w // 2] = 1.0
        split_m = cv2.GaussianBlur(split_m, (0, 0), sigmaX=5.0, sigmaY=5.0)

        box_m = np.zeros((h, w), dtype=np.float32)
        box_m[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = 1.0
        box_m = cv2.GaussianBlur(box_m, (0, 0), sigmaX=5.0, sigmaY=5.0)

        click_m = runner.extract_one_click_mask(deg_u8, point_xy=(0.5, 0.5))

        for m_name, m2d in (("split_lr_mask", split_m), ("center_box_mask", box_m), ("one_click_dino_mask", click_m)):
            pred_m, _, _ = runner.run_preset(
                deg_u8, "denoise=1.0,deblur_motion=1.0", p_det, bg_action="none", mask_2d=m2d, cache_tag=f"msk_{m_name}_{i_idx}"
            )
            mm = compute_masked_metrics(pred_m, clean_u8, deg_u8, m2d)
            ctrl_rows.append(
                {
                    "model_label": model_label,
                    "test_type": "spatial_masking",
                    "scenario": m_name,
                    "image_id": img_id,
                    **{k: round(v, 4) for k, v in mm.items()},
                }
            )
            if i_idx == 0:
                overlay_vis = render_mask_overlay_preview(deg_u8, m2d, point_xy=(0.5, 0.5) if "click" in m_name else None)
                hm_bg = render_diff_heatmap(pred_m, deg_u8, amplify=4.0)
                panels = [
                    ("1. Mask Overlay", overlay_vis, f"FG area {mm['fg_area_frac']*100:.0f}%", ""),
                    ("2. Degraded Input", deg_u8, f"PSNR {compute_psnr_rgb(deg_u8, clean_u8):.2f}dB", ""),
                    ("3. Masked Output", pred_m, f"FG Gain {mm['fg_psnr_gain_db']:+.2f}dB", f"BG Leak max {mm['bg_leakage_max_u8']:.1f}px"),
                    ("4. |Pred - Input| x4", hm_bg, "BG should stay black", f"BG mean {mm['bg_leakage_mean_u8']:.2f}px"),
                ]
                sheet = render_comparison_grid(
                    title=f"[{model_label}] Spatial Mask Isolation: {m_name} ({img_id})",
                    panels=panels,
                    include_zoom=False,
                    zoom_ref_u8=clean_u8,
                    panel_size=260,
                )
                _save_png(vis_dir / f"{model_label}_mask_{m_name}_{img_id}.png", sheet)
        runner.clear_image_cache()

    append_csv_rows(ctrl_csv_path, ctrl_rows)
    print(f"  ✓ controllability audit recorded ({len(ctrl_rows)} rows)", flush=True)
    return ctrl_rows, partial_rows


def run_paired_real_suite(
    paired_buckets: Dict[str, List[Dict[str, Any]]],
    runner: CachedEvalRunner,
    metrics: MetricSuite,
    presets: Sequence[EvalPreset],
    model_label: str,
    out_dir: Path,
    csv_path: Path,
    existing_keys: set,
    max_paired_images: int,
    eval_size: int,
    crop_mode: str,
    sweep_tier: str,
    max_visuals: int,
) -> None:
    """Suite 3: Auto-discovered real paired benchmark datasets (GoPro, HIDE, RealBlur, RealSR, DrealSR, TextOCR...)."""
    if not paired_buckets:
        print("\n[Suite 3/6] Real Paired Datasets: none discovered (pass --paired-roots to enable).", flush=True)
        return

    print(f"\n[Suite 3/6] Real Paired Benchmarks ({len(paired_buckets)} datasets: {list(paired_buckets.keys())})...", flush=True)
    vis_presets = {p.name for p in _select_top_visual_presets(presets, max_cols=6)}
    blind_presets = [p for p in presets if p.name in ("S1_fid_d0.0", "S1_det_d1.0", "S2_corr_2step_bal", "S2_full_balanced")]
    if sweep_tier == "fast":
        blind_presets = blind_presets[:2]

    vis_dir = out_dir / "visuals" / "paired_real"

    for bname, recs in paired_buckets.items():
        # Deterministic evenly spaced subsample across full test set
        if max_paired_images > 0 and len(recs) > max_paired_images:
            idxs = np.linspace(0, len(recs) - 1, max_paired_images, dtype=int)
            selected = [recs[i] for i in idxs]
        else:
            selected = recs

        new_rows: List[Dict[str, Any]] = []
        for idx, rec in enumerate(selected):
            deg_raw = _read_rgb(rec["deg_path"])
            gt_raw = _read_rgb(rec["gt_path"])
            deg_u8, gt_u8, sr_scale = _prepare_paired_eval_images(deg_raw, gt_raw, eval_size=eval_size, crop_mode=crop_mode)
            img_id = f"{bname}_{idx:03d}_{rec['deg_path'].stem[:24]}"
            chars = compute_image_characteristics(deg_u8)
            crop_b = 4 if sr_scale >= 2.0 else 0

            deg_m = metrics.evaluate_pair(deg_u8, gt_u8, src_u8=deg_u8, crop_border=crop_b, compute_nr=(idx < 6))
            bk = (model_label, "paired", bname, bname, img_id, "targeted", "Degraded_Input")
            if bk not in existing_keys:
                new_rows.append(
                    {
                        "model_label": model_label,
                        "suite": "paired",
                        "dataset": bname,
                        "regime": bname,
                        "image_id": img_id,
                        "action_mode": "targeted",
                        "action_spec": "none",
                        "preset": "Degraded_Input",
                        "preset_family": "baseline",
                        "runtime_ms": 0.0,
                        "effective_gen_strength": 0.0,
                        "sr_scale": sr_scale,
                        **chars,
                        **deg_m,
                    }
                )
                existing_keys.add(bk)

            want_vis = idx < max_visuals
            panels = (
                [
                    ("1. Ground Truth", gt_u8, f"{bname} GT", f"scale={sr_scale}x"),
                    ("2. Real Input", deg_u8, *_format_panel_footer(deg_m)),
                ]
                if want_vis
                else []
            )

            runner.clear_image_cache()
            for p in presets:
                rk = (model_label, "paired", bname, bname, img_id, "targeted", p.name)
                if rk in existing_keys and not (want_vis and p.name in vis_presets):
                    continue
                pred_u8, rt_ms, eff_g = runner.run_preset(
                    deg_u8, rec["default_action"], p, cache_tag=f"pair_{bname}_{idx}"
                )
                m = metrics.evaluate_pair(pred_u8, gt_u8, src_u8=deg_u8, crop_border=crop_b, compute_nr=(idx < 6))
                if rk not in existing_keys:
                    new_rows.append(
                        {
                            "model_label": model_label,
                            "suite": "paired",
                            "dataset": bname,
                            "regime": bname,
                            "image_id": img_id,
                            "action_mode": "targeted",
                            "action_spec": rec["default_action"],
                            "preset": p.name,
                            "preset_family": p.family,
                            "runtime_ms": round(rt_ms, 2),
                            "effective_gen_strength": round(eff_g, 4),
                            "sr_scale": sr_scale,
                            **chars,
                            **m,
                        }
                    )
                    existing_keys.add(rk)
                if want_vis and p.name in vis_presets:
                    panels.append((p.name, pred_u8, *_format_panel_footer(m, rt_ms)))

            for p in blind_presets:
                rk_b = (model_label, "paired", bname, bname, img_id, "blind_all", p.name)
                if rk_b in existing_keys:
                    continue
                pred_b, rt_b, eff_gb = runner.run_preset(deg_u8, "all", p, cache_tag=f"pair_all_{bname}_{idx}")
                mb = metrics.evaluate_pair(pred_b, gt_u8, src_u8=deg_u8, crop_border=crop_b, compute_nr=False)
                new_rows.append(
                    {
                        "model_label": model_label,
                        "suite": "paired",
                        "dataset": bname,
                        "regime": bname,
                        "image_id": img_id,
                        "action_mode": "blind_all",
                        "action_spec": "all",
                        "preset": p.name,
                        "preset_family": p.family,
                        "runtime_ms": round(rt_b, 2),
                        "effective_gen_strength": round(eff_gb, 4),
                        "sr_scale": sr_scale,
                        **chars,
                        **mb,
                    }
                )
                existing_keys.add(rk_b)

            runner.clear_image_cache()
            if want_vis and len(panels) > 2:
                sheet = render_comparison_grid(
                    title=f"[{model_label}] Real Paired ({bname}): {img_id} — Action: {rec['default_action']}",
                    panels=panels,
                    include_zoom=True,
                    zoom_ref_u8=gt_u8,
                )
                _save_png(vis_dir / f"{model_label}_{img_id}.png", sheet)

        if new_rows:
            append_csv_rows(csv_path, new_rows)
        print(f"  ✓ completed paired dataset '{bname}' ({len(selected)} pairs)", flush=True)


def run_wild_suite(
    wild_paths: Sequence[Path],
    runner: CachedEvalRunner,
    metrics: MetricSuite,
    presets: Sequence[EvalPreset],
    model_label: str,
    out_dir: Path,
    csv_path: Path,
    existing_keys: set,
    eval_size: int,
    max_visuals: int,
) -> None:
    """Suite 4: Unpaired in-the-wild photos scored with NR-IQA + comparison sheets."""
    if not wild_paths:
        print("\n[Suite 4/6] Wild Photos: none provided (pass --wild-dir to enable).", flush=True)
        return
    print(f"\n[Suite 4/6] In-the-Wild Real Photos ({len(wild_paths)} images)...", flush=True)
    vis_presets = {p.name for p in _select_top_visual_presets(presets, max_cols=6)}
    vis_dir = out_dir / "visuals" / "wild_photos"
    new_rows: List[Dict[str, Any]] = []

    for idx, wp in enumerate(wild_paths):
        raw_u8 = _read_rgb(wp)
        img_u8 = _prepare_eval_image(raw_u8, eval_size=eval_size, mode="resize" if eval_size > 0 else "center")
        img_id = f"wild_{idx:03d}_{wp.stem[:24]}"
        chars = compute_image_characteristics(img_u8)
        in_m = metrics.evaluate_no_reference(img_u8, src_u8=img_u8)

        bk = (model_label, "wild", "wild", "wild", img_id, "wild", "Degraded_Input")
        if bk not in existing_keys:
            new_rows.append(
                {
                    "model_label": model_label,
                    "suite": "wild",
                    "dataset": "wild",
                    "regime": "wild",
                    "image_id": img_id,
                    "action_mode": "wild",
                    "action_spec": "none",
                    "preset": "Degraded_Input",
                    "preset_family": "baseline",
                    "runtime_ms": 0.0,
                    "effective_gen_strength": 0.0,
                    **chars,
                    **in_m,
                }
            )
            existing_keys.add(bk)

        want_vis = idx < max_visuals
        panels = [("1. Raw Photo", img_u8, *_format_panel_footer(in_m))] if want_vis else []

        runner.clear_image_cache()
        for p in presets:
            rk = (model_label, "wild", "wild", "wild", img_id, "wild", p.name)
            if rk in existing_keys and not (want_vis and p.name in vis_presets):
                continue
            pred_u8, rt_ms, eff_g = runner.run_preset(img_u8, "all", p, cache_tag=f"wild_{idx}")
            m = metrics.evaluate_no_reference(pred_u8, src_u8=img_u8)
            if rk not in existing_keys:
                new_rows.append(
                    {
                        "model_label": model_label,
                        "suite": "wild",
                        "dataset": "wild",
                        "regime": "wild",
                        "image_id": img_id,
                        "action_mode": "wild",
                        "action_spec": "all",
                        "preset": p.name,
                        "preset_family": p.family,
                        "runtime_ms": round(rt_ms, 2),
                        "effective_gen_strength": round(eff_g, 4),
                        **chars,
                        **m,
                    }
                )
                existing_keys.add(rk)
            if want_vis and p.name in vis_presets:
                panels.append((p.name, pred_u8, *_format_panel_footer(m, rt_ms)))

        runner.clear_image_cache()
        if want_vis and len(panels) > 1:
            sheet = render_comparison_grid(
                title=f"[{model_label}] Wild Photo: {wp.name} (action='all')",
                panels=panels,
                include_zoom=True,
                zoom_ref_u8=img_u8,
            )
            _save_png(vis_dir / f"{model_label}_{img_id}.png", sheet)

    if new_rows:
        append_csv_rows(csv_path, new_rows)
    print(f"  ✓ completed wild photo evaluation ({len(wild_paths)} images)", flush=True)


def run_1d_detail_sweep(
    clean_items: Sequence[Tuple[str, str, np.ndarray]],
    config: Config,
    runner: CachedEvalRunner,
    metrics: MetricSuite,
    model_label: str,
    seed: int,
) -> List[Dict[str, Any]]:
    """Suite 5: Continuous 1D `detail_scale` (0.0 -> 1.0) Fidelity-to-Detail sweep."""
    print("\n[Suite 5/6] 1D Continuous `detail_scale` Sweep (0.0 -> 1.0)...", flush=True)
    pipeline = SelectiveDegradationPipeline(config)
    target_regimes = [
        r for r in SYNTHETIC_REGIMES if r["name"] in ("super_res_2x4x", "deblur_motion_heavy", "web_torture", "text_degraded", "denoise_heavy")
    ]
    d_vals = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    sub_items = list(clean_items[: max(1, min(4, len(clean_items)))])
    rows: List[Dict[str, Any]] = []

    for r_idx, reg in enumerate(target_regimes):
        for i_idx, (_b, img_id, clean_base) in enumerate(sub_items):
            rng = np.random.default_rng(seed + 4400 + r_idx * 37 + i_idx)
            clean_u8 = render_text_overlay(clean_base, rng=rng) if reg.get("render_text") else clean_base
            h, w = clean_u8.shape[:2]
            params = pipeline.sample_params(h, w, rng=rng)
            s_src = np.zeros(config.NUM_ACTIONS, dtype=np.float32)
            for k_deg, val in reg["state"].items():
                if k_deg in pipeline.type_to_idx:
                    s_src[pipeline.type_to_idx[k_deg]] = float(val)
            deg_u8 = pipeline.render_with_params(clean_u8, s_src, params)
            runner.clear_image_cache()

            for d_v in d_vals:
                p = EvalPreset(f"S1_d{d_v:.1f}", "stage1", detail_scale=d_v)
                pred_u8, rt_ms, _ = runner.run_preset(deg_u8, reg["action"], p, cache_tag=f"sw1d_{r_idx}_{i_idx}")
                m = metrics.evaluate_pair(pred_u8, clean_u8, src_u8=deg_u8, compute_nr=False)
                rows.append(
                    {
                        "model_label": model_label,
                        "regime": reg["name"],
                        "image_id": img_id,
                        "detail_scale": d_v,
                        "runtime_ms": round(rt_ms, 2),
                        **m,
                    }
                )
            runner.clear_image_cache()
    print(f"  ✓ completed 1D detail_scale sweep ({len(rows)} points)", flush=True)
    return rows


def run_2d_sweeps(
    clean_items: Sequence[Tuple[str, str, np.ndarray]],
    config: Config,
    runner: CachedEvalRunner,
    metrics: MetricSuite,
    model_label: str,
    has_feature_corrector: bool,
    has_visual_projector: bool,
    sweep_tier: str,
    out_dir: Path,
    seed: int,
) -> Dict[str, List[Dict[str, Any]]]:
    """Suite 6: 2D hyperparameter heatmaps & visual matrices (strength x lock, pnp x corrector/guidance)."""
    print("\n[Suite 6/6] 2D Hyperparameter Heatmaps (`strength x lock` & `pnp x corrector`)...", flush=True)
    pipeline = SelectiveDegradationPipeline(config)
    vis_dir = out_dir / "visuals" / "sweeps_2d"
    target_regimes = [
        r for r in SYNTHETIC_REGIMES if r["name"] in ("super_res_2x4x", "deblur_motion_heavy", "text_degraded")
    ]
    sub_items = list(clean_items[: max(1, min(2 if sweep_tier == "fast" else 3, len(clean_items)))])

    strengths = [0.25, 0.50, 0.75] if sweep_tier == "fast" else [0.20, 0.35, 0.50, 0.65, 0.80]
    locks = [0.25, 0.50, 0.75]

    pnp_vals = [0.0, 0.35, 0.65]
    if has_feature_corrector:
        sec_col_name = "corrector_strength"
        sec_vals = [0.0, 0.50, 1.0, 1.50] if sweep_tier != "fast" else [0.0, 0.75, 1.25]
        sw2_name = "pnp_lock_x_corrector_strength"
    else:
        sec_col_name = "guidance_scale"
        sec_vals = [0.0, 0.25, 0.50, 0.75] if sweep_tier != "fast" else [0.0, 0.35, 0.70]
        sw2_name = "pnp_lock_x_guidance_scale"

    results: Dict[str, List[Dict[str, Any]]] = {
        "strength_x_structure_lock": [],
        sw2_name: [],
    }

    for r_idx, reg in enumerate(target_regimes):
        for i_idx, (_b, img_id, clean_base) in enumerate(sub_items):
            rng = np.random.default_rng(seed + 5500 + r_idx * 43 + i_idx)
            clean_u8 = render_text_overlay(clean_base, rng=rng) if reg.get("render_text") else clean_base
            h, w = clean_u8.shape[:2]
            params = pipeline.sample_params(h, w, rng=rng)
            s_src = np.zeros(config.NUM_ACTIONS, dtype=np.float32)
            for k_deg, val in reg["state"].items():
                if k_deg in pipeline.type_to_idx:
                    s_src[pipeline.type_to_idx[k_deg]] = float(val)
            deg_u8 = pipeline.render_with_params(clean_u8, s_src, params)
            runner.clear_image_cache()

            # Sweep 6A: strength x structure_lock
            grid_imgs_a: List[List[np.ndarray]] = []
            grid_foots_a: List[List[str]] = []
            for s_v in strengths:
                row_im, row_ft = [], []
                for l_v in locks:
                    p = EvalPreset(
                        f"s{s_v:.2f}_l{l_v:.2f}",
                        "s2_corr" if has_feature_corrector else "s2_vanilla",
                        detail_scale=0.50,
                        gen_refine=s_v,
                        gen_steps=2,
                        structure_lock=l_v,
                        pnp_lock=0.50,
                        guidance_scale=0.35,
                        use_visual_projector=has_visual_projector,
                        corrector_strength=1.0 if has_feature_corrector else 0.0,
                    )
                    pred_u8, rt_ms, _ = runner.run_preset(deg_u8, reg["action"], p, cache_tag=f"sw2a_{r_idx}_{i_idx}")
                    m = metrics.evaluate_pair(pred_u8, clean_u8, src_u8=deg_u8, compute_nr=False)
                    results["strength_x_structure_lock"].append(
                        {
                            "model_label": model_label,
                            "sweep_name": "strength_x_structure_lock",
                            "regime": reg["name"],
                            "image_id": img_id,
                            "row_val": s_v,
                            "col_val": l_v,
                            "runtime_ms": round(rt_ms, 2),
                            **m,
                        }
                    )
                    if i_idx == 0:
                        row_im.append(pred_u8)
                        sec_txt = f"LPIPS {m['lpips']:.3f}" if "lpips" in m else f"Edge {m['edge_grad_l1']:.3f}"
                        row_ft.append(f"{m['psnr_y']:.1f}dB | {sec_txt}")
                if i_idx == 0:
                    grid_imgs_a.append(row_im)
                    grid_foots_a.append(row_ft)

            if i_idx == 0 and grid_imgs_a:
                mat_u8 = render_2d_visual_matrix(
                    title=f"[{model_label}] 2D Sweep: gen_refine Strength x Structure Lock ({reg['name']})",
                    row_labels=[f"str={v:.2f}" for v in strengths],
                    col_labels=[f"lock={v:.2f}" for v in locks],
                    grid_imgs=grid_imgs_a,
                    grid_footers=grid_foots_a,
                )
                _save_png(vis_dir / f"{model_label}_strength_x_lock_{reg['name']}.png", mat_u8)

            # Sweep 6B: pnp_lock x corrector_strength (or guidance_scale)
            grid_imgs_b: List[List[np.ndarray]] = []
            grid_foots_b: List[List[str]] = []
            for pnp_v in pnp_vals:
                row_im, row_ft = [], []
                for sec_v in sec_vals:
                    p = EvalPreset(
                        f"pnp{pnp_v:.2f}_{sec_col_name[:4]}{sec_v:.2f}",
                        "s2_corr" if has_feature_corrector else "s2_vanilla",
                        detail_scale=0.50,
                        gen_refine=0.50,
                        gen_steps=2,
                        structure_lock=0.55,
                        pnp_lock=pnp_v,
                        guidance_scale=(0.35 if has_feature_corrector else sec_v),
                        use_visual_projector=has_visual_projector,
                        corrector_strength=(sec_v if has_feature_corrector else 0.0),
                    )
                    pred_u8, rt_ms, _ = runner.run_preset(deg_u8, reg["action"], p, cache_tag=f"sw2b_{r_idx}_{i_idx}")
                    m = metrics.evaluate_pair(pred_u8, clean_u8, src_u8=deg_u8, compute_nr=False)
                    results[sw2_name].append(
                        {
                            "model_label": model_label,
                            "sweep_name": sw2_name,
                            "regime": reg["name"],
                            "image_id": img_id,
                            "row_val": pnp_v,
                            "col_val": sec_v,
                            "runtime_ms": round(rt_ms, 2),
                            **m,
                        }
                    )
                    if i_idx == 0:
                        row_im.append(pred_u8)
                        sec_txt = f"LPIPS {m['lpips']:.3f}" if "lpips" in m else f"Edge {m['edge_grad_l1']:.3f}"
                        row_ft.append(f"{m['psnr_y']:.1f}dB | {sec_txt}")
                if i_idx == 0:
                    grid_imgs_b.append(row_im)
                    grid_foots_b.append(row_ft)

            if i_idx == 0 and grid_imgs_b:
                mat_u8 = render_2d_visual_matrix(
                    title=f"[{model_label}] 2D Sweep: PnP Lock x {sec_col_name} ({reg['name']})",
                    row_labels=[f"pnp={v:.2f}" for v in pnp_vals],
                    col_labels=[f"{sec_col_name[:4]}={v:.2f}" for v in sec_vals],
                    grid_imgs=grid_imgs_b,
                    grid_footers=grid_foots_b,
                )
                _save_png(vis_dir / f"{model_label}_{sw2_name}_{reg['name']}.png", mat_u8)

            runner.clear_image_cache()

    print(
        f"  ✓ completed 2D sweeps ({sum(len(v) for v in results.values())} evaluations)",
        flush=True,
    )
    return results


# =============================================================================
# 6. Top-Level Orchestrator (`run_evaluation`) & CLI
# =============================================================================


def _parse_extra_models(spec: Optional[str]) -> List[Tuple[str, str]]:
    if not spec:
        return []
    out: List[Tuple[str, str]] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            lbl, path = part.split("=", 1)
            out.append((lbl.strip(), path.strip()))
        else:
            out.append((Path(part).stem, part))
    return out


def _load_clean_validation_items(
    val_root: Optional[str],
    max_per_bucket: int,
    eval_size: int,
    mock: bool,
) -> List[Tuple[str, str, np.ndarray]]:
    """Load deterministic clean HR images grouped by dataset bucket (`div2k`, `flickr2k`, etc.)."""
    if val_root:
        buckets: Dict[str, List[Path]] = {}
        for r_str in [s.strip() for s in str(val_root).split(",") if s.strip()]:
            r_path = Path(r_str)
            if not r_path.exists():
                continue
            for p in _collect_images(r_path):
                if _is_degraded_or_excluded_for_clean_pool(p, r_path):
                    continue
                b = _infer_clean_dataset_bucket(p)
                buckets.setdefault(b, []).append(p)
        items: List[Tuple[str, str, np.ndarray]] = []
        for bname, paths in sorted(buckets.items()):
            paths = sorted(set(paths))
            if max_per_bucket > 0 and len(paths) > max_per_bucket:
                idxs = np.linspace(0, len(paths) - 1, max_per_bucket, dtype=int)
                paths = [paths[i] for i in idxs]
            for idx, p in enumerate(paths):
                rgb = _prepare_eval_image(_read_rgb(p), eval_size=eval_size, mode="sharp")
                items.append((bname, f"{bname}_{idx:03d}_{p.stem[:20]}", rgb))
        if items:
            return items

    if mock:
        sz = max(64, min(256, eval_size if eval_size > 0 else 128))
        return [("mock_clean", img_id, im) for img_id, im in _generate_synthetic_demo_images(n=max(2, min(4, max_per_bucket)), size=sz)]
    return []


def run_evaluation(
    args: argparse.Namespace,
    custom_runner: Optional[CachedEvalRunner] = None,
) -> Dict[str, Any]:
    """Run all requested evaluation suites, compute sweet spots, render plots & write REPORT.md."""
    t_start = time.perf_counter()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "per_image_metrics.csv"
    ctrl_csv_path = out_dir / "controllability_metrics.csv"
    plots_dir = out_dir / "plots"

    suites_raw = [s.strip().lower() for s in str(args.suites).split(",") if s.strip()]
    all_suite_names = ["synthetic", "controllability", "paired", "wild", "sweeps_1d", "sweeps_2d"]
    active_suites = all_suite_names if ("all" in suites_raw or not suites_raw) else suites_raw

    # Optional Kaggle auto-discovery
    val_root = args.val_root
    paired_roots = args.paired_roots
    if getattr(args, "auto_discover_kaggle", False):
        k_val, k_pair = auto_discover_kaggle_roots()
        val_root = val_root or k_val
        paired_roots = paired_roots or k_pair

    cfg = DebugConfig() if args.debug else Config()
    if args.backbone:
        cfg.GENERATOR_BACKBONE = args.backbone
    if args.vision_encoder:
        cfg.SEMANTIC_ENCODER_TYPE = args.vision_encoder
    if args.mock:
        cfg.GENERATOR_BACKBONE = "mock_tiny"
        cfg.SEMANTIC_ENCODER_TYPE = "mock_tiny"

    inferencer = None
    if custom_runner is None:
        from inference import ControllableInferencer

        inferencer = ControllableInferencer(
            checkpoint_path=args.model,
            config=cfg,
            visual_projector_path=args.visual_projector,
            feature_corrector_path=args.feature_corrector,
        )
        cfg = inferencer.config
        runner = CachedEvalRunner(
            inferencer=inferencer,
            config=cfg,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
            seed=args.seed,
        )
        has_corr = inferencer.refiner.feature_corrector is not None
        has_vp = inferencer.refiner.visual_projector is not None
    else:
        runner = custom_runner
        cfg = runner.config
        has_corr = bool(args.feature_corrector)
        has_vp = bool(args.visual_projector)

    nr_list = [] if str(args.nr_metrics).strip().lower() in ("", "none") else [
        s.strip() for s in str(args.nr_metrics).split(",") if s.strip()
    ]
    metrics = MetricSuite(
        device="cuda",
        use_lpips=(not args.no_lpips),
        use_dists=True,
        nr_metrics=nr_list,
        allow_pyiqa=(not args.no_pyiqa),
        mock_mode=bool(args.mock or custom_runner is not None),
    )

    presets = build_preset_suite(
        sweep_tier=args.sweep_tier,
        has_feature_corrector=has_corr,
        has_visual_projector=has_vp,
    )
    print(
        f"[Eval] Tier='{args.sweep_tier}' | Active presets ({len(presets)}): {[p.name for p in presets]}",
        flush=True,
    )

    # Load datasets
    max_synth = 2 if args.debug else int(args.max_synth_images)
    max_paired = 2 if args.debug else int(args.max_paired_images)
    max_wild = 2 if args.debug else int(args.max_wild_images)
    eval_size = 128 if args.debug else int(args.eval_size)

    clean_items = _load_clean_validation_items(val_root, max_per_bucket=max_synth, eval_size=eval_size, mock=args.mock)
    paired_buckets = discover_all_paired_benchmarks(paired_roots)
    wild_paths: List[Path] = []
    if args.wild_dir:
        for w_str in [s.strip() for s in str(args.wild_dir).split(",") if s.strip()]:
            wild_paths.extend(_collect_images(Path(w_str)))
        wild_paths = sorted(set(wild_paths))[:max_wild]

    key_fields = ("model_label", "suite", "dataset", "regime", "image_id", "action_mode", "preset")
    existing_keys = load_existing_csv_keys(csv_path, key_fields) if args.resume else set()
    if args.resume and existing_keys:
        print(f"[Resume] Loaded {len(existing_keys)} previously evaluated keys from {csv_path}", flush=True)

    # Multi-checkpoint loop (primary model + optional --extra-models)
    model_schedule: List[Tuple[str, Optional[str]]] = [("primary", args.model)]
    model_schedule.extend(_parse_extra_models(args.extra_models))

    all_ctrl_rows: List[Dict[str, Any]] = []
    all_partial_rows: List[Dict[str, Any]] = []
    all_1d_rows: List[Dict[str, Any]] = []
    all_2d_by_name: Dict[str, List[Dict[str, Any]]] = {}

    for m_idx, (m_label, m_path) in enumerate(model_schedule):
        if m_idx > 0 and inferencer is not None and m_path:
            print(f"\n[Model Switch] Switching checkpoint -> '{m_label}' ({m_path})...", flush=True)
            inferencer.switch_checkpoint(m_path)
            runner.clear_image_cache()

        if "synthetic" in active_suites and clean_items:
            run_synthetic_suite(
                clean_items=clean_items,
                config=cfg,
                runner=runner,
                metrics=metrics,
                presets=presets,
                model_label=m_label,
                out_dir=out_dir,
                csv_path=csv_path,
                existing_keys=existing_keys,
                sweep_tier=args.sweep_tier,
                max_visuals=int(args.max_visual_samples),
                seed=int(args.seed),
            )

        if "controllability" in active_suites and clean_items:
            c_rows, p_rows = run_controllability_suite(
                clean_items=clean_items,
                config=cfg,
                runner=runner,
                metrics=metrics,
                model_label=m_label,
                out_dir=out_dir,
                ctrl_csv_path=ctrl_csv_path,
                max_visuals=int(args.max_visual_samples),
                seed=int(args.seed),
            )
            all_ctrl_rows.extend(c_rows)
            all_partial_rows.extend(p_rows)

        if "paired" in active_suites and paired_buckets:
            run_paired_real_suite(
                paired_buckets=paired_buckets,
                runner=runner,
                metrics=metrics,
                presets=presets,
                model_label=m_label,
                out_dir=out_dir,
                csv_path=csv_path,
                existing_keys=existing_keys,
                max_paired_images=max_paired,
                eval_size=eval_size,
                crop_mode=args.paired_crop_mode,
                sweep_tier=args.sweep_tier,
                max_visuals=int(args.max_visual_samples),
            )

        if "wild" in active_suites and wild_paths:
            run_wild_suite(
                wild_paths=wild_paths,
                runner=runner,
                metrics=metrics,
                presets=presets,
                model_label=m_label,
                out_dir=out_dir,
                csv_path=csv_path,
                existing_keys=existing_keys,
                eval_size=eval_size,
                max_visuals=int(args.max_visual_samples),
            )

        if "sweeps_1d" in active_suites and clean_items:
            all_1d_rows.extend(
                run_1d_detail_sweep(
                    clean_items=clean_items,
                    config=cfg,
                    runner=runner,
                    metrics=metrics,
                    model_label=m_label,
                    seed=int(args.seed),
                )
            )

        if "sweeps_2d" in active_suites and clean_items:
            sw2 = run_2d_sweeps(
                clean_items=clean_items,
                config=cfg,
                runner=runner,
                metrics=metrics,
                model_label=m_label,
                has_feature_corrector=has_corr,
                has_visual_projector=has_vp,
                sweep_tier=args.sweep_tier,
                out_dir=out_dir,
                seed=int(args.seed),
            )
            for k, v in sw2.items():
                all_2d_by_name.setdefault(k, []).extend(v)

        if inferencer is not None:
            inferencer.model.clear_runtime_contexts()
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    # Aggregate, Analyze Sweet Spots & Render All Charts
    per_image_rows = load_csv_rows(csv_path)
    agg_by_regime = aggregate_metrics(
        per_image_rows, group_keys=["model_label", "suite", "dataset", "regime", "action_mode", "preset"]
    )
    agg_csv_path = out_dir / "aggregated_by_regime.csv"
    if agg_csv_path.exists():
        agg_csv_path.unlink()
    append_csv_rows(agg_csv_path, agg_by_regime)

    ctrl_summary = aggregate_metrics(all_ctrl_rows, group_keys=["model_label", "test_type", "scenario"]) if all_ctrl_rows else []
    flat_2d_rows = [r for rows in all_2d_by_name.values() for r in rows]
    sweet_spots = analyze_sweet_spots(per_image_rows, agg_by_regime, sweep_2d_rows=flat_2d_rows)

    generated_plots: List[str] = []
    has_lpips = any(isinstance(r.get("lpips"), (int, float)) for r in agg_by_regime)
    has_musiq = any(isinstance(r.get("musiq"), (int, float)) for r in agg_by_regime)

    p1 = plot_pareto_frontier(
        agg_by_regime,
        plots_dir / "pareto_fidelity_vs_perceptual.png",
        y_metric=("lpips" if has_lpips else "edge_grad_l1"),
        title="Fidelity (PSNR-Y) vs. Perceptual Quality Pareto Frontier",
    )
    if p1:
        generated_plots.append(str(p1.relative_to(out_dir)))

    if has_musiq:
        p1b = plot_pareto_frontier(
            agg_by_regime,
            plots_dir / "pareto_fidelity_vs_musiq.png",
            y_metric="musiq",
            title="Fidelity (PSNR-Y) vs. No-Reference Realism (MUSIQ) Pareto Frontier",
        )
        if p1b:
            generated_plots.append(str(p1b.relative_to(out_dir)))

    p2 = plot_detail_scale_curves(all_1d_rows, plots_dir / "detail_scale_curves.png")
    if p2:
        generated_plots.append(str(p2.relative_to(out_dir)))

    if all_2d_by_name.get("strength_x_structure_lock"):
        p3 = plot_2d_heatmap(
            all_2d_by_name["strength_x_structure_lock"],
            row_label="gen_refine strength",
            col_label="structure_lock",
            title="2D Sweet-Spot Heatmap: Refine Strength × Structure Lock",
            out_path=plots_dir / "heatmap_strength_vs_lock.png",
        )
        if p3:
            generated_plots.append(str(p3.relative_to(out_dir)))

    for sw_name, sw_rows in all_2d_by_name.items():
        if sw_name == "strength_x_structure_lock" or not sw_rows:
            continue
        col_lbl = "corrector_strength" if "corrector" in sw_name else "guidance_scale"
        p4 = plot_2d_heatmap(
            sw_rows,
            row_label="pnp_lock",
            col_label=col_lbl,
            title=f"2D Synergy Heatmap: PnP Lock × {col_lbl}",
            out_path=plots_dir / "heatmap_pnp_vs_corrector.png",
        )
        if p4:
            generated_plots.append(str(p4.relative_to(out_dir)))

    p5 = plot_ablation_bars(agg_by_regime, plots_dir / "ablation_bar_chart.png")
    if p5:
        generated_plots.append(str(p5.relative_to(out_dir)))

    p6 = plot_partial_monotonicity(all_partial_rows, plots_dir / "partial_monotonicity_curves.png")
    if p6:
        generated_plots.append(str(p6.relative_to(out_dir)))

    p7 = plot_runtime_vs_quality(agg_by_regime, plots_dir / "runtime_vs_quality.png")
    if p7:
        generated_plots.append(str(p7.relative_to(out_dir)))

    elapsed = time.perf_counter() - t_start
    summary = {
        "metadata": {
            "model_path": args.model,
            "extra_models": args.extra_models,
            "backbone": cfg.GENERATOR_BACKBONE,
            "feature_corrector_path": args.feature_corrector,
            "visual_projector_path": args.visual_projector,
            "sweep_tier": args.sweep_tier,
            "eval_size": eval_size,
            "active_suites": active_suites,
            "active_presets": [asdict(p) for p in presets],
            "available_perceptual": list(metrics.available_perceptual),
            "available_nr": list(metrics.available_nr),
            "paired_datasets_found": {k: len(v) for k, v in paired_buckets.items()},
            "clean_images_evaluated": len(clean_items),
            "wild_images_evaluated": len(wild_paths),
            "total_elapsed_sec": round(elapsed, 2),
        },
        "sweet_spots": sweet_spots,
        "aggregated_by_regime": agg_by_regime,
        "controllability_summary": ctrl_summary,
        "plots": generated_plots,
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "sweet_spot_recommendations.json").write_text(json.dumps(sweet_spots, indent=2), encoding="utf-8")
    report_path = write_markdown_report(out_dir / "REPORT.md", summary)

    print(f"\n{'=' * 74}", flush=True)
    print(f"✓ Comprehensive Evaluation Complete in {elapsed:.1f}s!", flush=True)
    print(f"  - Master Report       : {report_path}", flush=True)
    print(f"  - Sweet-Spot JSON     : {out_dir / 'sweet_spot_recommendations.json'}", flush=True)
    print(f"  - Per-Image CSV       : {csv_path}", flush=True)
    print(f"  - Aggregated CSV      : {agg_csv_path}", flush=True)
    print(f"  - Plots Generated     : {len(generated_plots)} -> {plots_dir}", flush=True)
    print(f"{'=' * 74}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Comprehensive Multi-Dataset Evaluation & Hyperparameter Sweet-Spot Suite"
    )
    # Checkpoints & backbones
    parser.add_argument("--model", type=str, default=None, help="Path to primary Stage-1 model_best.pt")
    parser.add_argument(
        "--extra-models",
        type=str,
        default=None,
        help="Optional comma-separated 'label=path' extra checkpoints to compare (e.g. 'ft=checkpoints/finetune_detail/model_best.pt')",
    )
    parser.add_argument("--feature-corrector", type=str, default=None, help="Path to UNetFeatureCorrector .pt")
    parser.add_argument("--visual-projector", type=str, default=None, help="Path to DINOv2VisualProjector .pt")
    parser.add_argument("--backbone", type=str, default=None, help="Optional generator backbone override")
    parser.add_argument("--vision-encoder", type=str, default=None, help="Optional vision encoder override")

    # Datasets
    parser.add_argument("--val-root", type=str, default=None, help="Comma-separated clean HR validation roots (DIV2K/Flickr2K/Urban100)")
    parser.add_argument(
        "--paired-roots",
        type=str,
        default=None,
        help="Comma-separated real paired dataset roots (GoPro, HIDE, RealBlur-J, RealSR, DrealSR, TextOCR, SIDD, SOTS, LOL)",
    )
    parser.add_argument("--wild-dir", type=str, default=None, help="Comma-separated unpaired in-the-wild photo folders")
    parser.add_argument("--auto-discover-kaggle", action="store_true", help="Auto-scan /kaggle/input for common datasets")

    # Suites & sweep controls
    parser.add_argument(
        "--suites",
        type=str,
        default="all",
        help="Comma-separated suites or 'all': synthetic,controllability,paired,wild,sweeps_1d,sweeps_2d",
    )
    parser.add_argument(
        "--sweep-tier",
        type=str,
        choices=["fast", "standard", "exhaustive"],
        default="standard",
        help="Preset sweep density (fast ~8 presets, standard ~15 presets, exhaustive all 22 presets)",
    )
    parser.add_argument("--max-synth-images", type=int, default=12, help="Max clean HR images per bucket for synthetic suite")
    parser.add_argument("--max-paired-images", type=int, default=16, help="Max pairs per real paired dataset bucket")
    parser.add_argument("--max-wild-images", type=int, default=10, help="Max unpaired wild photos")
    parser.add_argument("--max-visual-samples", type=int, default=4, help="Max contact sheets saved per regime/dataset")
    parser.add_argument("--eval-size", type=int, default=512, help="Evaluation crop/side in px (0 = native full res)")
    parser.add_argument(
        "--paired-crop-mode",
        type=str,
        choices=["center", "sharp", "resize", "full"],
        default="center",
        help="How to align real paired images (default: 'center' preserves true physical blur/SR kernel)",
    )
    parser.add_argument("--tile-size", type=int, default=None, help="Override inference tile size")
    parser.add_argument("--tile-overlap", type=int, default=None, help="Override inference tile overlap")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic evaluation seed")

    # Metrics & Output
    parser.add_argument(
        "--nr-metrics",
        type=str,
        default="musiq,clipiqa,niqe",
        help="Comma-separated pyiqa NR-IQA metrics (or 'none' to disable)",
    )
    parser.add_argument("--no-lpips", action="store_true", help="Disable VGG-LPIPS computation")
    parser.add_argument("--no-pyiqa", action="store_true", help="Disable pyiqa (DISTS + NR-IQA)")
    parser.add_argument("--output-dir", type=str, default="./outputs/comprehensive_eval", help="Output directory")
    parser.add_argument("--resume", action="store_true", help="Skip already-recorded rows in per_image_metrics.csv")
    parser.add_argument("--debug", action="store_true", help="Tiny debug run (2 images, 128px)")
    parser.add_argument("--mock", action="store_true", help="Offline mock_tiny backbones + synthetic demo images")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
