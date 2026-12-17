"""Human-in-the-Loop Calibration Sweep & Interactive Review Workbench for Controllable Image Restoration.

Runs a structured grid of fidelity-to-generative settings across 6 scene/use-case buckets
(`text_signage`, `portraits`, `wildlife_fur`, `nature_landscape`, `cities_architecture`,
`night_lowlight`) and 4 degradation severities (`mild`, `medium`, `heavy`, `sr2x`), saving:

  1. `<output_dir>/images/<case_id>/*.webp` — clean un-annotated candidate outputs, Input, and GT
  2. `<output_dir>/calibration_manifest.json` — structured index, parameters, and metrics
  3. `<output_dir>/review.html` — self-contained local Calibration Review Workbench
     (Before/After drag slider, 3-Up Synchronized Zoom Loupe, 1-click Too Weak / Sweet Spot /
      Too Much / Winner voting, auto-computed per-bucket caps, and `calibration_decisions.json` export)

Example (Kaggle T4, ~4-6 min):
    python run_calibration_sweep.py \
        --model ./checkpoints/model_best.pt \
        --feature-corrector ./checkpoints/feature_corrector/feature_corrector_best.pt \
        --scenes-dir ./test_scenes/clean \
        --preset standard \
        --output-dir ./outputs/calibration_sweep \
        --zip

Offline Smoke Test (CPU, ~3s):
    python run_calibration_sweep.py --mock --preset quick --no-metrics --output-dir /tmp/cal_smoke --zip
"""

import argparse
import csv
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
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
from data.selective_dataset import SelectiveDegradationPipeline
from export_showcase import IMAGE_EXTS, ShowcaseRunner
from utils.eval_metrics import (
    MetricSuite,
    compute_edge_grad_l1,
    compute_psnr_y,
    compute_ssim_y,
)


SIGNED_AXES = {"exposure", "warmth"}

BUCKET_META: Dict[str, Dict[str, str]] = {
    "text_signage": {
        "label": "Text & Signage",
        "fallback_dir": "text",
        "desc": "Real-world signs, storefronts, neon typography, and fine lettering.",
    },
    "portraits": {
        "label": "Portraits & People",
        "fallback_dir": "people",
        "desc": "CC0 portraits testing skin texture, eyes, glasses, and facial fidelity.",
    },
    "wildlife_fur": {
        "label": "Wildlife & Fur (Snow Monkeys)",
        "fallback_dir": "animals",
        "desc": "Snow monkeys (Macaca fuscata) testing fine fur strands and natural detail.",
    },
    "nature_landscape": {
        "label": "Nature & Landscapes",
        "fallback_dir": "landscapes",
        "desc": "Waterfalls, foliage, alpine lakes, haze, and sky gradients.",
    },
    "cities_architecture": {
        "label": "Cities & Architecture",
        "fallback_dir": "cities",
        "desc": "Facades, rooftops, geometric lines, and urban camera shake.",
    },
    "night_lowlight": {
        "label": "Night & Low-Light",
        "fallback_dir": "night",
        "desc": "High-ISO night noise, underexposure, and handheld night blur.",
    },
    "real_photos": {
        "label": "Real Unpaired Photos",
        "fallback_dir": "",
        "desc": "Real-world degraded images with no synthetic ground truth.",
    },
}


# -----------------------------------------------------------------------------
# Ordered Candidate Ladders (Ultra-Faithful -> Max Generative)
# -----------------------------------------------------------------------------

PHOTO_LADDER: List[Dict[str, Any]] = [
    {
        "id": "P0_ultra_safe",
        "short": "P0 Ultra-Safe",
        "label": "Ultra-Safe Fidelity (d=0, act=0.60, skip=0.35)",
        "action_scale": 0.60,
        "detail_scale": 0.00,
        "skip_preserve": 0.35,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "stage2": False,
    },
    {
        "id": "P1_fidelity",
        "short": "P1 Fidelity+",
        "label": "Pure Fidelity + Light Unsharp (d=0, act=0.80)",
        "action_scale": 0.80,
        "detail_scale": 0.00,
        "skip_preserve": 0.15,
        "unsharp_amount": 0.15,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "stage2": False,
    },
    {
        "id": "P2_gentle",
        "short": "P2 Gentle",
        "label": "Gentle Natural (d=0.20, act=0.85, skip=0.10)",
        "action_scale": 0.85,
        "detail_scale": 0.20,
        "skip_preserve": 0.10,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "stage2": False,
    },
    {
        "id": "P3_natural",
        "short": "P3 Natural",
        "label": "Natural Balanced (d=0.35, act=0.90)",
        "action_scale": 0.90,
        "detail_scale": 0.35,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "stage2": False,
    },
    {
        "id": "P4_medium",
        "short": "P4 Medium",
        "label": "Medium Detail (d=0.50, act=1.00)",
        "action_scale": 1.00,
        "detail_scale": 0.50,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "stage2": False,
    },
    {
        "id": "P5_old_default",
        "short": "P5 Old Def (0.65)",
        "label": "Current Default (d=0.65, act=1.00)",
        "action_scale": 1.00,
        "detail_scale": 0.65,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "stage2": False,
    },
    {
        "id": "P6_max_stage1",
        "short": "P6 Max (1.0)",
        "label": "Max Stage-1 (d=1.00, act=1.00 — ceiling check)",
        "action_scale": 1.00,
        "detail_scale": 1.00,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "stage2": False,
    },
]

PHOTO_STAGE2_CANDIDATE: Dict[str, Any] = {
    "id": "P7_s2_subtle",
    "short": "P7 S2 Subtle",
    "label": "Stage-2 Subtle (d=0.35, s=0.15, lock=0.85, 1-step)",
    "action_scale": 0.90,
    "detail_scale": 0.35,
    "skip_preserve": 0.00,
    "unsharp_amount": 0.00,
    "steps": 1,
    "step_mode": "legacy",
    "supersample_2x": False,
    "stage2": True,
    "gen_refine_strength": 0.15,
    "gen_structure_lock": 0.85,
    "gen_steps": 1,
    "corrector_strength": 0.85,
}

TEXT_LADDER: List[Dict[str, Any]] = [
    {
        "id": "T0_stroke_lock",
        "short": "T0 Stroke-Lock",
        "label": "Stroke-Locked Fidelity (d=0, act=0.55, skip=0.60, unsharp=0.25)",
        "action_scale": 0.55,
        "detail_scale": 0.00,
        "skip_preserve": 0.60,
        "unsharp_amount": 0.25,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "stage2": False,
    },
    {
        "id": "T1_fidelity_skip",
        "short": "T1 Fidelity+Skip",
        "label": "Fidelity + Med Skip (d=0, act=0.75, skip=0.40, unsharp=0.25)",
        "action_scale": 0.75,
        "detail_scale": 0.00,
        "skip_preserve": 0.40,
        "unsharp_amount": 0.25,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "stage2": False,
    },
    {
        "id": "T2_light_detail_skip",
        "short": "T2 Light+Skip",
        "label": "Light Detail + Skip Anchor (d=0.20, act=0.80, skip=0.45)",
        "action_scale": 0.80,
        "detail_scale": 0.20,
        "skip_preserve": 0.45,
        "unsharp_amount": 0.15,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "stage2": False,
    },
    {
        "id": "T3_ss2x_fidelity",
        "short": "T3 2xSS Fidelity",
        "label": "2x Supersample Fidelity (ss2x, d=0, skip=0.35, unsharp=0.20)",
        "action_scale": 0.75,
        "detail_scale": 0.00,
        "skip_preserve": 0.35,
        "unsharp_amount": 0.20,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": True,
        "sr2x_override": {
            "short": "T3 Safe SR2x",
            "label": "Stroke-Safe 2x SR (d=0, act=0.65, skip=0.50, unsharp=0.30)",
            "action_scale": 0.65,
            "skip_preserve": 0.50,
            "unsharp_amount": 0.30,
            "supersample_2x": False,
        },
        "stage2": False,
    },
    {
        "id": "T4_ss2x_gentle",
        "short": "T4 2xSS Gentle",
        "label": "2x Supersample Gentle (ss2x, d=0.25, skip=0.25, unsharp=0.10)",
        "action_scale": 0.85,
        "detail_scale": 0.25,
        "skip_preserve": 0.25,
        "unsharp_amount": 0.10,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": True,
        "sr2x_override": {
            "short": "T4 Gentle SR2x",
            "label": "Gentle 2x SR (d=0.25, act=0.85, skip=0.25, unsharp=0.10)",
            "supersample_2x": False,
        },
        "stage2": False,
    },
    {
        "id": "T5_latent_frac3",
        "short": "T5 3-Step Frac",
        "label": "3-Step Latent Fractional (d=0.10, act=0.80, skip=0.40)",
        "action_scale": 0.80,
        "detail_scale": 0.10,
        "skip_preserve": 0.40,
        "unsharp_amount": 0.15,
        "steps": 3,
        "step_mode": "latent_fractional",
        "supersample_2x": False,
        "stage2": False,
    },
    {
        "id": "T6_latent_damped3",
        "short": "T6 3-Step Damped",
        "label": "3-Step Latent Damped (d=0.10, act=0.80, skip=0.40)",
        "action_scale": 0.80,
        "detail_scale": 0.10,
        "skip_preserve": 0.40,
        "unsharp_amount": 0.15,
        "steps": 3,
        "step_mode": "latent_damped",
        "supersample_2x": False,
        "stage2": False,
    },
    {
        "id": "T7_old_default_ref",
        "short": "T7 Old Def (0.65)",
        "label": "Old Default Control (d=0.65, act=1.00, no text-safe)",
        "action_scale": 1.00,
        "detail_scale": 0.65,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "stage2": False,
    },
]

ROUND2_LADDER: List[Dict[str, Any]] = [
    {
        "id": "R0_1x_d065",
        "short": "R0 1x d=0.65",
        "label": "1x Balanced (act=1.00, d=0.65)",
        "action_scale": 1.00,
        "detail_scale": 0.65,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": False,
    },
    {
        "id": "R1_1x_d100",
        "short": "R1 1x d=1.0",
        "label": "1x Max Stage-1 (R1 P6 baseline, act=1.00, d=1.00)",
        "action_scale": 1.00,
        "detail_scale": 1.00,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": False,
    },
    {
        "id": "R2_ss15_d065",
        "short": "R2 1.5x d=0.65",
        "label": "1.5xSS Balanced (ss=1.5x, act=1.00, d=0.65, skip=0.10, unsharp=0.10)",
        "action_scale": 1.00,
        "detail_scale": 0.65,
        "skip_preserve": 0.10,
        "unsharp_amount": 0.10,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.5,
        "stage2": False,
    },
    {
        "id": "R3_ss15_d100",
        "short": "R3 1.5x d=1.0",
        "label": "1.5xSS Max Stage-1 (ss=1.5x, act=1.00, d=1.00)",
        "action_scale": 1.00,
        "detail_scale": 1.00,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.5,
        "stage2": False,
    },
    {
        "id": "R4_ss20_d050",
        "short": "R4 2.0x d=0.50",
        "label": "2xSS Crisp Text-Safe (ss=2.0x, act=1.00, d=0.50, skip=0.15, unsharp=0.15)",
        "action_scale": 1.00,
        "detail_scale": 0.50,
        "skip_preserve": 0.15,
        "unsharp_amount": 0.15,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": True,
        "supersample_scale": 2.0,
        "stage2": False,
    },
    {
        "id": "R5_ss20_d075",
        "short": "R5 2.0x d=0.75",
        "label": "2xSS High Detail (ss=2.0x, act=1.00, d=0.75, unsharp=0.10)",
        "action_scale": 1.00,
        "detail_scale": 0.75,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.10,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": True,
        "supersample_scale": 2.0,
        "stage2": False,
    },
    {
        "id": "R6_ss20_d100",
        "short": "R6 2.0x d=1.0",
        "label": "2xSS Max Stage-1 (ss=2.0x, act=1.00, d=1.00)",
        "action_scale": 1.00,
        "detail_scale": 1.00,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": True,
        "supersample_scale": 2.0,
        "stage2": False,
    },
]

ROUND2_STAGE2_CANDIDATE: Dict[str, Any] = {
    "id": "R7_ss15_d085_s2",
    "short": "R7 1.5x +S2",
    "label": "1.5xSS + Stage-2 Gentle (ss=1.5x, d=0.85, s=0.18, lock=0.85)",
    "action_scale": 1.00,
    "detail_scale": 0.85,
    "skip_preserve": 0.00,
    "unsharp_amount": 0.00,
    "steps": 1,
    "step_mode": "legacy",
    "supersample_2x": False,
    "supersample_scale": 1.5,
    "stage2": True,
    "gen_refine_strength": 0.18,
    "gen_structure_lock": 0.85,
    "gen_steps": 1,
    "corrector_strength": 0.85,
}


STAGE2_LAB_LADDER: List[Dict[str, Any]] = [
    {
        "id": "S00_s1_1x",
        "short": "S00 S1 1x",
        "label": "Stage-1 Baseline (1-pass, 1x native, d=0.85)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "pre_denoise_1x": False,
        "stage2": False,
    },
    {
        "id": "S01_s1_ss15",
        "short": "S01 S1 1.5xSS",
        "label": "Stage-1 Calibrated Ref (1.5xSS + 1xPreDN, d=0.85)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.5,
        "pre_denoise_1x": True,
        "sr2x_override": {
            "short": "S01 S1 SR2x",
            "label": "Stage-1 2x SR Ref (d=0.85, native 2x)",
            "supersample_scale": 1.0,
            "pre_denoise_1x": False,
        },
        "stage2": False,
    },
    {
        "id": "S02_s1_rgbprog3",
        "short": "S02 S1 Prog3",
        "label": "Stage-1 RGB Progressive (3-pass weak->crisp, d=0.85)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 3,
        "step_mode": "rgb_progressive",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "pre_denoise_1x": False,
        "stage2": False,
    },
    {
        "id": "S03_s2_base_1st",
        "short": "S03 S2 Base",
        "label": "Old Stage-2 Baseline (s=0.30, 1st, corr=1.0, up1=1.0, up2=1.0, anc, skip=0)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": True,
        "gen_refine_strength": 0.30,
        "gen_structure_lock": 0.75,
        "gen_steps": 1,
        "corrector_strength": 1.00,
        "corrector_up1_scale": 1.00,
        "corrector_up2_scale": 1.00,
        "corrector_schedule": "constant",
        "gen_sampler": "ancestral",
        "skip_vae_strength": 0.00,
        "skip_vae_edge_mask": True,
    },
    {
        "id": "S04_up1_045",
        "short": "S04 up1=0.45",
        "label": "Axis 1 Split: up1=0.45, up2=1.0 (s=0.30, 1st, corr=1.0)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": True,
        "gen_refine_strength": 0.30,
        "gen_structure_lock": 0.75,
        "gen_steps": 1,
        "corrector_strength": 1.00,
        "corrector_up1_scale": 0.45,
        "corrector_up2_scale": 1.00,
        "corrector_schedule": "constant",
        "gen_sampler": "ancestral",
        "skip_vae_strength": 0.00,
        "skip_vae_edge_mask": True,
    },
    {
        "id": "S05_up1_000",
        "short": "S05 up2 Only",
        "label": "Axis 1 Split: up1=0.0, up2=1.0 (up2-only, s=0.30, 1st, corr=1.0)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": True,
        "gen_refine_strength": 0.30,
        "gen_structure_lock": 0.75,
        "gen_steps": 1,
        "corrector_strength": 1.00,
        "corrector_up1_scale": 0.00,
        "corrector_up2_scale": 1.00,
        "corrector_schedule": "constant",
        "gen_sampler": "ancestral",
        "skip_vae_strength": 0.00,
        "skip_vae_edge_mask": True,
    },
    {
        "id": "S06_skip_025_edge",
        "short": "S06 Skip .25E",
        "label": "Axis 2 Skip-VAE: 0.25 Edge-Masked (s=0.30, 1st, corr=1.0, up1=1.0)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": True,
        "gen_refine_strength": 0.30,
        "gen_structure_lock": 0.75,
        "gen_steps": 1,
        "corrector_strength": 1.00,
        "corrector_up1_scale": 1.00,
        "corrector_up2_scale": 1.00,
        "corrector_schedule": "constant",
        "gen_sampler": "ancestral",
        "skip_vae_strength": 0.25,
        "skip_vae_edge_mask": True,
    },
    {
        "id": "S07_skip_050_edge",
        "short": "S07 Skip .50E",
        "label": "Axis 2 Skip-VAE: 0.50 Edge-Masked (s=0.30, 1st, corr=1.0, up1=1.0)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": True,
        "gen_refine_strength": 0.30,
        "gen_structure_lock": 0.75,
        "gen_steps": 1,
        "corrector_strength": 1.00,
        "corrector_up1_scale": 1.00,
        "corrector_up2_scale": 1.00,
        "corrector_schedule": "constant",
        "gen_sampler": "ancestral",
        "skip_vae_strength": 0.50,
        "skip_vae_edge_mask": True,
    },
    {
        "id": "S08_skip_025_full",
        "short": "S08 Skip .25F",
        "label": "Axis 2 Control: 0.25 Full-Frame Skip-VAE (no edge mask, s=0.30, 1st)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": True,
        "gen_refine_strength": 0.30,
        "gen_structure_lock": 0.75,
        "gen_steps": 1,
        "corrector_strength": 1.00,
        "corrector_up1_scale": 1.00,
        "corrector_up2_scale": 1.00,
        "corrector_schedule": "constant",
        "gen_sampler": "ancestral",
        "skip_vae_strength": 0.25,
        "skip_vae_edge_mask": False,
    },
    {
        "id": "S09_3st_anc_const",
        "short": "S09 3st Anc",
        "label": "Axis 3 Control: 3-Step Ancestral + Constant corr (s=0.30, corr=1.0)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": True,
        "gen_refine_strength": 0.30,
        "gen_structure_lock": 0.75,
        "gen_steps": 3,
        "corrector_strength": 1.00,
        "corrector_up1_scale": 1.00,
        "corrector_up2_scale": 1.00,
        "corrector_schedule": "constant",
        "gen_sampler": "ancestral",
        "skip_vae_strength": 0.00,
        "skip_vae_edge_mask": True,
    },
    {
        "id": "S10_3st_ddim_const",
        "short": "S10 3st DDIM",
        "label": "Axis 3: 3-Step DDIM Deterministic + Constant corr (s=0.30, corr=1.0)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": True,
        "gen_refine_strength": 0.30,
        "gen_structure_lock": 0.75,
        "gen_steps": 3,
        "corrector_strength": 1.00,
        "corrector_up1_scale": 1.00,
        "corrector_up2_scale": 1.00,
        "corrector_schedule": "constant",
        "gen_sampler": "ddim",
        "skip_vae_strength": 0.00,
        "skip_vae_edge_mask": True,
    },
    {
        "id": "S11_3st_ddim_decay",
        "short": "S11 3st Decay",
        "label": "Axis 3: 3-Step DDIM + Decay (1.0->0.25) (s=0.30, corr=1.0)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": True,
        "gen_refine_strength": 0.30,
        "gen_structure_lock": 0.75,
        "gen_steps": 3,
        "corrector_strength": 1.00,
        "corrector_up1_scale": 1.00,
        "corrector_up2_scale": 1.00,
        "corrector_schedule": "linear_decay",
        "gen_sampler": "ddim",
        "skip_vae_strength": 0.00,
        "skip_vae_edge_mask": True,
    },
    {
        "id": "S12_3st_ddim_last",
        "short": "S12 3st Last",
        "label": "Axis 3: 3-Step DDIM + Final Step Only corr (s=0.30, corr=1.0)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": True,
        "gen_refine_strength": 0.30,
        "gen_structure_lock": 0.75,
        "gen_steps": 3,
        "corrector_strength": 1.00,
        "corrector_up1_scale": 1.00,
        "corrector_up2_scale": 1.00,
        "corrector_schedule": "last_only",
        "gen_sampler": "ddim",
        "skip_vae_strength": 0.00,
        "skip_vae_edge_mask": True,
    },
    {
        "id": "S13_3st_hyb_split",
        "short": "S13 3st Hyb",
        "label": "Axis 3: 3-Step DDIM Hybrid (eta=0.35) + Split 1/N (s=0.30, corr=1.0)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": True,
        "gen_refine_strength": 0.30,
        "gen_structure_lock": 0.75,
        "gen_steps": 3,
        "corrector_strength": 1.00,
        "corrector_up1_scale": 1.00,
        "corrector_up2_scale": 1.00,
        "corrector_schedule": "split_decayed",
        "gen_sampler": "ddim_hybrid",
        "skip_vae_strength": 0.00,
        "skip_vae_edge_mask": True,
    },
    {
        "id": "S14_6st_ddim_split",
        "short": "S14 6st DDIM",
        "label": "Axis 3 High-Step: 6-Step DDIM + Split 1/N (s=0.30, corr=1.0)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": True,
        "gen_refine_strength": 0.30,
        "gen_structure_lock": 0.75,
        "gen_steps": 6,
        "corrector_strength": 1.00,
        "corrector_up1_scale": 1.00,
        "corrector_up2_scale": 1.00,
        "corrector_schedule": "split_decayed",
        "gen_sampler": "ddim",
        "skip_vae_strength": 0.00,
        "skip_vae_edge_mask": True,
    },
    {
        "id": "S15_combo_1st_safe",
        "short": "S15 Combo 1st",
        "label": "Combo A (1-Step): up1=0.45 + up2=1.0 + Edge Skip 0.25 (s=0.30)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": True,
        "gen_refine_strength": 0.30,
        "gen_structure_lock": 0.75,
        "gen_steps": 1,
        "corrector_strength": 1.00,
        "corrector_up1_scale": 0.45,
        "corrector_up2_scale": 1.00,
        "corrector_schedule": "constant",
        "gen_sampler": "ancestral",
        "skip_vae_strength": 0.25,
        "skip_vae_edge_mask": True,
    },
    {
        "id": "S16_combo_3st_ddim",
        "short": "S16 Combo 3st",
        "label": "Combo B (3-Step DDIM): up1=0.45 + Decay + Edge Skip 0.25 (s=0.30)",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": True,
        "gen_refine_strength": 0.30,
        "gen_structure_lock": 0.75,
        "gen_steps": 3,
        "corrector_strength": 1.00,
        "corrector_up1_scale": 0.45,
        "corrector_up2_scale": 1.00,
        "corrector_schedule": "linear_decay",
        "gen_sampler": "ddim",
        "skip_vae_strength": 0.25,
        "skip_vae_edge_mask": True,
    },
    {
        "id": "S17_combo_gentle2st",
        "short": "S17 Gentle 2st",
        "label": "Combo C (Gentle s=0.20): 2st DDIM + up1=0.45 + Last + Edge Skip 0.20",
        "action_scale": 1.00,
        "detail_scale": 0.85,
        "skip_preserve": 0.00,
        "unsharp_amount": 0.00,
        "steps": 1,
        "step_mode": "legacy",
        "supersample_2x": False,
        "supersample_scale": 1.0,
        "stage2": True,
        "gen_refine_strength": 0.20,
        "gen_structure_lock": 0.80,
        "gen_steps": 2,
        "corrector_strength": 1.00,
        "corrector_up1_scale": 0.45,
        "corrector_up2_scale": 1.00,
        "corrector_schedule": "last_only",
        "gen_sampler": "ddim",
        "skip_vae_strength": 0.20,
        "skip_vae_edge_mask": True,
    },
]


# -----------------------------------------------------------------------------
# Curated Case Plans (Quick = 6, Standard = 24, Full = 36)
# -----------------------------------------------------------------------------

STANDARD_CASES: List[Dict[str, Any]] = [
    # 1. Text & Signage (5 cases)
    {
        "case_key": "text_mild_seattle",
        "bucket": "text_signage",
        "severity": "mild",
        "title": "Seattle Bookshop Sign — Mild Softness + JPEG",
        "scene_stem": "text_seattle_bookshop_sign",
        "ladder": "text",
        "upscale": 1,
        "injected_state": {"super_resolution": 0.35, "deartifact": 0.35},
        "base_action": {"super_resolution": 1.0, "deartifact": 1.0},
        "quick": False,
    },
    {
        "case_key": "text_med_bmv",
        "bucket": "text_signage",
        "severity": "medium",
        "title": "BMV Books Signage — Moderate SR + JPEG",
        "scene_stem": "text_bmv_books_sign",
        "ladder": "text",
        "upscale": 1,
        "injected_state": {"super_resolution": 0.65, "deartifact": 0.55},
        "base_action": {"super_resolution": 1.0, "deartifact": 1.0},
        "quick": True,
    },
    {
        "case_key": "text_heavy_moore",
        "bucket": "text_signage",
        "severity": "heavy",
        "title": "Moore Hotel Brick Signs — Heavy SR + JPEG",
        "scene_stem": "city_moore_hotel_brick_signs",
        "ladder": "text",
        "upscale": 1,
        "injected_state": {"super_resolution": 0.80, "deartifact": 0.70},
        "base_action": {"super_resolution": 1.0, "deartifact": 1.0},
        "quick": False,
    },
    {
        "case_key": "text_heavy_neon_motion",
        "bucket": "text_signage",
        "severity": "heavy",
        "title": "Boulevard Hotel Neon — Night Noise + Motion Shake",
        "scene_stem": "text_boulevard_hotel_neon",
        "ladder": "text",
        "upscale": 1,
        "injected_state": {"denoise": 0.65, "deblur_motion": 0.60},
        "base_action": {"denoise": 1.0, "deblur_motion": 1.0},
        "quick": False,
    },
    {
        "case_key": "text_sr2x_carlyle",
        "bucket": "text_signage",
        "severity": "sr2x",
        "title": "Carlyle Art Deco Sign — True 2x Upscale",
        "scene_stem": "text_carlyle_artdeco_sign",
        "ladder": "text",
        "upscale": 2,
        "injected_state": {},
        "base_action": {"super_resolution": 1.0, "deartifact": 0.25},
        "quick": False,
    },
    # 2. Portraits & People (4 cases)
    {
        "case_key": "portrait_mild_studio",
        "bucket": "portraits",
        "severity": "mild",
        "title": "Studio Portrait (CC0) — Mild Everyday Snapshot",
        "scene_stem": "person_studio_glasses_cc0",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"denoise": 0.30, "deartifact": 0.35, "super_resolution": 0.35},
        "base_action": {"denoise": 1.0, "deartifact": 1.0, "super_resolution": 1.0},
        "quick": True,
    },
    {
        "case_key": "portrait_med_street",
        "bucket": "portraits",
        "severity": "medium",
        "title": "Street Portrait (CC0) — Moderate Web Compression",
        "scene_stem": "person_smiling_street_cc0",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"denoise": 0.45, "deartifact": 0.60, "super_resolution": 0.55},
        "base_action": {"denoise": 1.0, "deartifact": 1.0, "super_resolution": 1.0},
        "quick": False,
    },
    {
        "case_key": "portrait_heavy_elder",
        "bucket": "portraits",
        "severity": "heavy",
        "title": "Elder Portrait Texture (CC0) — Heavy Web Torture",
        "scene_stem": "person_elder_hat_texture_cc0",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"denoise": 0.55, "deartifact": 0.80, "super_resolution": 0.75},
        "base_action": {"denoise": 1.0, "deartifact": 1.0, "super_resolution": 1.0},
        "quick": False,
    },
    {
        "case_key": "portrait_sr2x_outdoor",
        "bucket": "portraits",
        "severity": "sr2x",
        "title": "Outdoor Glasses Portrait (CC0) — True 2x Upscale",
        "scene_stem": "person_outdoor_glasses_cc0",
        "ladder": "photo",
        "upscale": 2,
        "injected_state": {},
        "base_action": {"super_resolution": 1.0, "deartifact": 0.25},
        "quick": False,
    },
    # 3. Wildlife & Fine Fur — Snow Monkeys (4 cases)
    {
        "case_key": "monkey_mild_baby",
        "bucket": "wildlife_fur",
        "severity": "mild",
        "title": "Snow Monkey Baby — Mild Softness + JPEG",
        "scene_stem": "snow_monkey_baby_in_snow",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"super_resolution": 0.35, "deartifact": 0.35},
        "base_action": {"super_resolution": 1.0, "deartifact": 1.0},
        "quick": False,
    },
    {
        "case_key": "monkey_med_pair",
        "bucket": "wildlife_fur",
        "severity": "medium",
        "title": "Snow Monkey Pair — Moderate Noise + JPEG + SR",
        "scene_stem": "snow_monkey_pair_frost",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"denoise": 0.40, "deartifact": 0.60, "super_resolution": 0.60},
        "base_action": {"denoise": 1.0, "deartifact": 1.0, "super_resolution": 1.0},
        "quick": False,
    },
    {
        "case_key": "monkey_heavy_poolside",
        "bucket": "wildlife_fur",
        "severity": "heavy",
        "title": "Snow Monkey Poolside — Heavy Motion + ISO Noise",
        "scene_stem": "snow_monkey_poolside_reflection",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"deblur_motion": 0.68, "denoise": 0.55},
        "base_action": {"deblur_motion": 1.0, "denoise": 1.0},
        "quick": False,
    },
    {
        "case_key": "monkey_sr2x_meditation",
        "bucket": "wildlife_fur",
        "severity": "sr2x",
        "title": "Snow Monkey Meditation Closeup — True 2x Upscale",
        "scene_stem": "snow_monkey_meditation_closeup",
        "ladder": "photo",
        "upscale": 2,
        "injected_state": {},
        "base_action": {"super_resolution": 1.0, "deartifact": 0.25},
        "quick": True,
    },
    # 4. Nature & Landscapes (4 cases)
    {
        "case_key": "nature_mild_peaks",
        "bucket": "nature_landscape",
        "severity": "mild",
        "title": "Mountain Peaks Lake — Mild Haze + Banding",
        "scene_stem": "landscape_mountain_peaks_lake",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"dehaze": 0.35, "deartifact": 0.40},
        "base_action": {"dehaze": 1.0, "deartifact": 1.0},
        "quick": False,
    },
    {
        "case_key": "nature_med_waterfall",
        "bucket": "nature_landscape",
        "severity": "medium",
        "title": "Sunlit Forest Waterfall — Moderate Haze + SR + Warm",
        "scene_stem": "nature_sunlit_forest_waterfall",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"dehaze": 0.55, "super_resolution": 0.50, "warmth": 0.40},
        "base_action": {"dehaze": 1.0, "super_resolution": 1.0, "warmth": -0.40},
        "quick": True,
    },
    {
        "case_key": "nature_heavy_alpine",
        "bucket": "nature_landscape",
        "severity": "heavy",
        "title": "Alpine Lake Reflection — Heavy Haze + SR + Banding",
        "scene_stem": "landscape_alpine_lake_reflection",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"dehaze": 0.72, "super_resolution": 0.68, "deartifact": 0.60},
        "base_action": {"dehaze": 1.0, "super_resolution": 1.0, "deartifact": 1.0},
        "quick": False,
    },
    {
        "case_key": "nature_sr2x_ferns",
        "bucket": "nature_landscape",
        "severity": "sr2x",
        "title": "Ferns & Stream Waterfall — True 2x Upscale",
        "scene_stem": "nature_ferns_stream_waterfall",
        "ladder": "photo",
        "upscale": 2,
        "injected_state": {},
        "base_action": {"super_resolution": 1.0, "deartifact": 0.25},
        "quick": False,
    },
    # 5. Cities & Architecture (3 cases)
    {
        "case_key": "city_med_foggy",
        "bucket": "cities_architecture",
        "severity": "medium",
        "title": "Foggy Skyline — Moderate Haze + Softness",
        "scene_stem": "city_foggy_skyline_haze",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"dehaze": 0.65, "super_resolution": 0.55},
        "base_action": {"dehaze": 1.0, "super_resolution": 1.0},
        "quick": False,
    },
    {
        "case_key": "city_heavy_paris_motion",
        "bucket": "cities_architecture",
        "severity": "heavy",
        "title": "Paris Architecture — Heavy Curved Motion Blur",
        "scene_stem": "city_paris_architecture_view",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"deblur_motion": 0.72},
        "base_action": {"deblur_motion": 1.0},
        "quick": True,
    },
    {
        "case_key": "city_sr2x_paris_roofs",
        "bucket": "cities_architecture",
        "severity": "sr2x",
        "title": "Paris Rooftops Aerial — True 2x Upscale",
        "scene_stem": "city_paris_rooftops_aerial",
        "ladder": "photo",
        "upscale": 2,
        "injected_state": {},
        "base_action": {"super_resolution": 1.0, "deartifact": 0.25},
        "quick": False,
    },
    # 6. Night & Low-Light (4 cases)
    {
        "case_key": "night_mild_bluehour",
        "bucket": "night_lowlight",
        "severity": "mild",
        "title": "Boston Harbor Blue Hour — Mild ISO Noise + Dark",
        "scene_stem": "night_boston_harbor_bluehour",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"denoise": 0.40, "exposure": -0.30},
        "base_action": {"denoise": 1.0, "exposure": 0.30},
        "quick": False,
    },
    {
        "case_key": "night_med_bridge_noise",
        "bucket": "night_lowlight",
        "severity": "medium",
        "title": "Night Bridge Skyline — Heavy High-ISO Noise",
        "scene_stem": "night_bridge_skyline_trails",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"denoise": 0.80},
        "base_action": {"denoise": 1.0},
        "quick": False,
    },
    {
        "case_key": "night_heavy_handheld",
        "bucket": "night_lowlight",
        "severity": "heavy",
        "title": "Night Skyline Water — Dark + ISO Noise + Shake",
        "scene_stem": "night_skyline_water_reflection",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"denoise": 0.75, "deblur_motion": 0.65, "exposure": -0.55},
        "base_action": {"denoise": 1.0, "deblur_motion": 1.0, "exposure": 0.55},
        "quick": True,
    },
    {
        "case_key": "night_heavy_kabukicho_text",
        "bucket": "night_lowlight",
        "severity": "heavy",
        "title": "Tokyo Kabukicho Neon Signs — Night Handheld (Text Ladder)",
        "scene_stem": "text_tokyo_kabukicho_signs",
        "ladder": "text",
        "upscale": 1,
        "injected_state": {"denoise": 0.70, "deblur_motion": 0.55, "exposure": -0.40},
        "base_action": {"denoise": 1.0, "deblur_motion": 1.0, "exposure": 0.40},
        "quick": False,
    },
]

FULL_EXTRA_CASES: List[Dict[str, Any]] = [
    {
        "case_key": "text_med_librairie",
        "bucket": "text_signage",
        "severity": "medium",
        "title": "Librairie Storefront — Motion Blur + Noise",
        "scene_stem": "text_librairie_storefront",
        "ladder": "text",
        "upscale": 1,
        "injected_state": {"deblur_motion": 0.55, "denoise": 0.35},
        "base_action": {"deblur_motion": 1.0, "denoise": 1.0},
    },
    {
        "case_key": "text_heavy_beguiling",
        "bucket": "text_signage",
        "severity": "heavy",
        "title": "Beguiling Bookstore — Heavy JPEG + Noise",
        "scene_stem": "text_beguiling_bookstore",
        "ladder": "text",
        "upscale": 1,
        "injected_state": {"deartifact": 0.75, "denoise": 0.45},
        "base_action": {"deartifact": 1.0, "denoise": 1.0},
    },
    {
        "case_key": "text_med_porvenir",
        "bucket": "text_signage",
        "severity": "medium",
        "title": "Porvenir Bookstore — Moderate SR + JPEG",
        "scene_stem": "text_porvenir_storefront",
        "ladder": "text",
        "upscale": 1,
        "injected_state": {"super_resolution": 0.65, "deartifact": 0.50},
        "base_action": {"super_resolution": 1.0, "deartifact": 1.0},
    },
    {
        "case_key": "portrait_heavy_brick_motion",
        "bucket": "portraits",
        "severity": "heavy",
        "title": "Full-Body Portrait Brick Wall (CC0) — Motion + Noise",
        "scene_stem": "person_brick_wall_fullbody_cc0",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"deblur_motion": 0.65, "denoise": 0.55},
        "base_action": {"deblur_motion": 1.0, "denoise": 1.0},
    },
    {
        "case_key": "monkey_med_onsen_haze",
        "bucket": "wildlife_fur",
        "severity": "medium",
        "title": "Snow Monkey Onsen Steam — Haze + Softness",
        "scene_stem": "snow_monkey_onsen_snow_pd",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"dehaze": 0.58, "super_resolution": 0.60},
        "base_action": {"dehaze": 1.0, "super_resolution": 1.0},
    },
    {
        "case_key": "monkey_heavy_bathing_noise",
        "bucket": "wildlife_fur",
        "severity": "heavy",
        "title": "Snow Monkey Bathing — Heavy ISO Noise",
        "scene_stem": "snow_monkey_bathing_onsen_pd",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"denoise": 0.80},
        "base_action": {"denoise": 1.0},
    },
    {
        "case_key": "nature_med_autumn_jpeg",
        "bucket": "nature_landscape",
        "severity": "medium",
        "title": "Autumn Foliage Waterfall — Heavy JPEG + Banding",
        "scene_stem": "nature_autumn_foliage_waterfall",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"deartifact": 0.78},
        "base_action": {"deartifact": 1.0},
    },
    {
        "case_key": "nature_heavy_mossy_torture",
        "bucket": "nature_landscape",
        "severity": "heavy",
        "title": "Mossy Cliff Waterfall — Compound Web Torture",
        "scene_stem": "nature_mossy_cliff_waterfall",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"denoise": 0.45, "deartifact": 0.75, "super_resolution": 0.70},
        "base_action": {"denoise": 1.0, "deartifact": 1.0, "super_resolution": 1.0},
    },
    {
        "case_key": "nature_med_sunset_dark",
        "bucket": "nature_landscape",
        "severity": "medium",
        "title": "Sunset Mountain Lake — Underexposed + Noise",
        "scene_stem": "landscape_sunset_mountain_lake",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"exposure": -0.65, "denoise": 0.55},
        "base_action": {"exposure": 0.65, "denoise": 1.0},
    },
    {
        "case_key": "nature_med_misty_pine",
        "bucket": "nature_landscape",
        "severity": "medium",
        "title": "Misty Pine Valley — Softness + Haze",
        "scene_stem": "landscape_misty_pine_valley",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"super_resolution": 0.70, "dehaze": 0.55},
        "base_action": {"super_resolution": 1.0, "dehaze": 1.0},
    },
    {
        "case_key": "city_mild_paris_arch",
        "bucket": "cities_architecture",
        "severity": "mild",
        "title": "Paris Architecture — Mild Softness + JPEG",
        "scene_stem": "city_paris_architecture_view",
        "ladder": "photo",
        "upscale": 1,
        "injected_state": {"super_resolution": 0.35, "deartifact": 0.40},
        "base_action": {"super_resolution": 1.0, "deartifact": 1.0},
    },
]

ROUND2_CASES: List[Dict[str, Any]] = [
    {
        "case_key": "r2_text_bmv_med",
        "bucket": "text_signage",
        "severity": "medium",
        "title": "BMV Books Signage — Moderate SR + JPEG (R2 High-Res/SS)",
        "scene_stem": "text_bmv_books_sign",
        "ladder": "round2",
        "upscale": 1,
        "injected_state": {"super_resolution": 0.65, "deartifact": 0.55},
        "base_action": {"super_resolution": 1.0, "deartifact": 1.0},
    },
    {
        "case_key": "r2_text_moore_heavy",
        "bucket": "text_signage",
        "severity": "heavy",
        "title": "Moore Hotel Brick Signs — Heavy SR + JPEG (R2 High-Res/SS)",
        "scene_stem": "city_moore_hotel_brick_signs",
        "ladder": "round2",
        "upscale": 1,
        "injected_state": {"super_resolution": 0.78, "deartifact": 0.65},
        "base_action": {"super_resolution": 1.0, "deartifact": 1.0},
    },
    {
        "case_key": "r2_text_seattle_mild",
        "bucket": "text_signage",
        "severity": "mild",
        "title": "Seattle Bookshop Sign — Mild Softness + JPEG (R2 High-Res/SS)",
        "scene_stem": "text_seattle_bookshop_sign",
        "ladder": "round2",
        "upscale": 1,
        "injected_state": {"super_resolution": 0.35, "deartifact": 0.35},
        "base_action": {"super_resolution": 1.0, "deartifact": 1.0},
    },
    {
        "case_key": "r2_kabukicho_mild",
        "bucket": "text_signage",
        "severity": "mild",
        "title": "Tokyo Kabukicho Neon — Mild Noise + JPEG + Dark (Text & People)",
        "scene_stem": "text_tokyo_kabukicho_signs",
        "ladder": "round2",
        "upscale": 1,
        "injected_state": {"denoise": 0.40, "deartifact": 0.35, "exposure": -0.20},
        "base_action": {"denoise": 1.0, "deartifact": 1.0, "exposure": 0.20},
    },
    {
        "case_key": "r2_kabukicho_med",
        "bucket": "night_lowlight",
        "severity": "medium",
        "title": "Tokyo Kabukicho Neon — Moderate Handheld Night (Text & People)",
        "scene_stem": "text_tokyo_kabukicho_signs",
        "ladder": "round2",
        "upscale": 1,
        "injected_state": {"denoise": 0.55, "deblur_motion": 0.38, "exposure": -0.30},
        "base_action": {"denoise": 1.0, "deblur_motion": 1.0, "exposure": 0.30},
    },
    {
        "case_key": "r2_portrait_studio_mild",
        "bucket": "portraits",
        "severity": "mild",
        "title": "Studio Portrait (CC0) — Mild Everyday Snapshot (R2 High-Res/SS)",
        "scene_stem": "person_studio_glasses_cc0",
        "ladder": "round2",
        "upscale": 1,
        "injected_state": {"denoise": 0.30, "deartifact": 0.35, "super_resolution": 0.35},
        "base_action": {"denoise": 1.0, "deartifact": 1.0, "super_resolution": 1.0},
    },
    {
        "case_key": "r2_portrait_street_med",
        "bucket": "portraits",
        "severity": "medium",
        "title": "Street Portrait (CC0) — Moderate Web Compression (R2 High-Res/SS)",
        "scene_stem": "person_smiling_street_cc0",
        "ladder": "round2",
        "upscale": 1,
        "injected_state": {"denoise": 0.45, "deartifact": 0.60, "super_resolution": 0.55},
        "base_action": {"denoise": 1.0, "deartifact": 1.0, "super_resolution": 1.0},
    },
    {
        "case_key": "r2_monkey_pair_med",
        "bucket": "wildlife_fur",
        "severity": "medium",
        "title": "Snow Monkey Pair — Moderate Noise + JPEG + SR (R2 High-Res/SS)",
        "scene_stem": "snow_monkey_pair_frost",
        "ladder": "round2",
        "upscale": 1,
        "injected_state": {"denoise": 0.40, "deartifact": 0.60, "super_resolution": 0.60},
        "base_action": {"denoise": 1.0, "deartifact": 1.0, "super_resolution": 1.0},
    },
    {
        "case_key": "r2_monkey_baby_mild",
        "bucket": "wildlife_fur",
        "severity": "mild",
        "title": "Snow Monkey Baby — Mild Softness + JPEG (R2 High-Res/SS)",
        "scene_stem": "snow_monkey_baby_in_snow",
        "ladder": "round2",
        "upscale": 1,
        "injected_state": {"super_resolution": 0.35, "deartifact": 0.35},
        "base_action": {"super_resolution": 1.0, "deartifact": 1.0},
    },
    {
        "case_key": "r2_city_foggy_med",
        "bucket": "cities_architecture",
        "severity": "medium",
        "title": "Foggy Skyline — Moderate Haze + Softness (Building Detail/Signs)",
        "scene_stem": "city_foggy_skyline_haze",
        "ladder": "round2",
        "upscale": 1,
        "injected_state": {"dehaze": 0.65, "super_resolution": 0.55},
        "base_action": {"dehaze": 1.0, "super_resolution": 1.0},
    },
    {
        "case_key": "r2_nature_peaks_mild",
        "bucket": "nature_landscape",
        "severity": "mild",
        "title": "Mountain Peaks Lake — Mild Haze + Banding (Texture Check)",
        "scene_stem": "landscape_mountain_peaks_lake",
        "ladder": "round2",
        "upscale": 1,
        "injected_state": {"dehaze": 0.35, "deartifact": 0.40},
        "base_action": {"dehaze": 1.0, "deartifact": 1.0},
    },
    {
        "case_key": "r2_nature_alpine_heavy",
        "bucket": "nature_landscape",
        "severity": "heavy",
        "title": "Alpine Lake Reflection — Heavy Haze + SR + Banding (R2 High-Res/SS)",
        "scene_stem": "landscape_alpine_lake_reflection",
        "ladder": "round2",
        "upscale": 1,
        "injected_state": {"dehaze": 0.72, "super_resolution": 0.68, "deartifact": 0.60},
        "base_action": {"dehaze": 1.0, "super_resolution": 1.0, "deartifact": 1.0},
    },
]

STAGE2_LAB_CASES: List[Dict[str, Any]] = [
    {
        "case_key": "s2lab_tiger_whiskers",
        "bucket": "wildlife_fur",
        "severity": "medium",
        "title": "Thirsty Tiger — Whiskers & Fine Fur (Thin-Line Stress Test)",
        "scene_stem": "animal_tiger_thirsty_cc0",
        "ladder": "stage2_lab",
        "upscale": 1,
        "injected_state": {"super_resolution": 0.60, "deartifact": 0.55},
        "base_action": {"super_resolution": 1.0, "deartifact": 1.0},
    },
    {
        "case_key": "s2lab_monkey_sr2x",
        "bucket": "wildlife_fur",
        "severity": "sr2x",
        "title": "Snow Monkey Meditation — 2x SR Eyelashes & Frost Fur",
        "scene_stem": "snow_monkey_meditation_closeup",
        "ladder": "stage2_lab",
        "upscale": 2,
        "injected_state": {},
        "base_action": {"super_resolution": 1.0, "deartifact": 0.25},
    },
    {
        "case_key": "s2lab_portrait_glasses",
        "bucket": "portraits",
        "severity": "medium",
        "title": "Outdoor Glasses Portrait — Glasses Rims, Eyelashes & Hair",
        "scene_stem": "person_outdoor_glasses_cc0",
        "ladder": "stage2_lab",
        "upscale": 1,
        "injected_state": {"denoise": 0.40, "deartifact": 0.55, "super_resolution": 0.55},
        "base_action": {"denoise": 1.0, "deartifact": 1.0, "super_resolution": 1.0},
    },
    {
        "case_key": "s2lab_text_bmv",
        "bucket": "text_signage",
        "severity": "medium",
        "title": "BMV Books Signage — Small Letter Strokes & Serif Edges",
        "scene_stem": "text_bmv_books_sign",
        "ladder": "stage2_lab",
        "upscale": 1,
        "injected_state": {"super_resolution": 0.60, "deartifact": 0.55},
        "base_action": {"super_resolution": 1.0, "deartifact": 1.0},
    },
    {
        "case_key": "s2lab_text_moore_sr2x",
        "bucket": "text_signage",
        "severity": "sr2x",
        "title": "Moore Hotel Brick Signs — 2x SR Mortar Lines & Text",
        "scene_stem": "city_moore_hotel_brick_signs",
        "ladder": "stage2_lab",
        "upscale": 2,
        "injected_state": {},
        "base_action": {"super_resolution": 1.0, "deartifact": 0.25},
    },
    {
        "case_key": "s2lab_city_paris_motion",
        "bucket": "cities_architecture",
        "severity": "heavy",
        "title": "Paris Architecture — Wrought-Iron Railings & Motion Blur",
        "scene_stem": "city_paris_architecture_view",
        "ladder": "stage2_lab",
        "upscale": 1,
        "injected_state": {"deblur_motion": 0.68},
        "base_action": {"deblur_motion": 1.0},
    },
    {
        "case_key": "s2lab_nature_ferns",
        "bucket": "nature_landscape",
        "severity": "medium",
        "title": "Ferns & Stream Waterfall — Fine Fern Fronds & Foliage",
        "scene_stem": "nature_ferns_stream_waterfall",
        "ladder": "stage2_lab",
        "upscale": 1,
        "injected_state": {"dehaze": 0.50, "super_resolution": 0.55},
        "base_action": {"dehaze": 1.0, "super_resolution": 1.0},
    },
    {
        "case_key": "s2lab_night_neon",
        "bucket": "night_lowlight",
        "severity": "medium",
        "title": "Rainy Neon Reflections — Glowing Lines & High-ISO Noise",
        "scene_stem": "night_rainy_neon_reflections",
        "ladder": "stage2_lab",
        "upscale": 1,
        "injected_state": {"denoise": 0.70},
        "base_action": {"denoise": 1.0},
    },
]


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _sanitize_id(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(text)).strip("_") or "item"


def _read_rgb(path: Path) -> Optional[np.ndarray]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _resize_snap_mult(rgb_u8: np.ndarray, max_side: int = 576, mult: int = 16) -> np.ndarray:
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


def _save_webp(rgb_u8: np.ndarray, out_path: Path, out_root: Path, quality: int = 93) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_u8).save(str(out_path), format="WEBP", quality=int(quality), method=4)
    return str(out_path.relative_to(out_root))


def _index_scenes(scenes_dir: Path) -> Tuple[Dict[str, Path], Dict[str, List[Path]], List[Path]]:
    """Index all images by stem and parent category folder for deterministic lookup with fallback."""
    by_stem: Dict[str, Path] = {}
    by_dir: Dict[str, List[Path]] = {}
    all_paths: List[Path] = []
    if not scenes_dir.exists():
        return by_stem, by_dir, all_paths
    for p in sorted(scenes_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            all_paths.append(p)
            by_stem[p.stem.lower()] = p
            parent_name = p.parent.name.lower()
            by_dir.setdefault(parent_name, []).append(p)
    return by_stem, by_dir, all_paths


def _resolve_scene_path(
    preferred_stem: str,
    bucket: str,
    by_stem: Dict[str, Path],
    by_dir: Dict[str, List[Path]],
    all_paths: List[Path],
    fallback_idx: int,
) -> Optional[Path]:
    key = preferred_stem.lower()
    if key in by_stem:
        return by_stem[key]
    for st, p in by_stem.items():
        if key in st or st in key:
            return p
    fb_dir = BUCKET_META.get(bucket, {}).get("fallback_dir", "")
    if fb_dir and fb_dir in by_dir and by_dir[fb_dir]:
        return by_dir[fb_dir][fallback_idx % len(by_dir[fb_dir])]
    if all_paths:
        return all_paths[fallback_idx % len(all_paths)]
    return None


def build_scaled_action_spec(base_action: Dict[str, float], action_scale: float) -> str:
    """Scale ONLY unsigned restoration axes by `action_scale`; keep signed exposure/warmth exact."""
    parts: List[str] = []
    for k, v in base_action.items():
        val = float(v)
        if k in SIGNED_AXES:
            scaled = max(-1.0, min(1.0, val))
        else:
            scaled = max(0.0, min(1.0, val * float(action_scale)))
        if abs(scaled) > 1e-4:
            parts.append(f"{k}={scaled:.3f}")
    return ",".join(parts) if parts else "none"


def resolve_candidate_for_case(cand: Dict[str, Any], is_sr2x: bool) -> Dict[str, Any]:
    """Return concrete candidate parameters, ensuring `upscale=2` never stacks supersampling."""
    c = dict(cand)
    if is_sr2x and "sr2x_override" in c:
        c.update(c["sr2x_override"])
    c.pop("sr2x_override", None)
    ss_scale = float(c.get("supersample_scale", 2.0 if c.get("supersample_2x") else 1.0))
    if is_sr2x:
        c["supersample_2x"] = False
        ss_scale = 1.0
    c["supersample_scale"] = ss_scale
    c["supersample_2x"] = bool(ss_scale >= 1.99)
    return c


def _apply_degradation(
    pipeline: SelectiveDegradationPipeline,
    clean_u8: np.ndarray,
    state_dict: Dict[str, float],
    rng: np.random.Generator,
) -> np.ndarray:
    if not state_dict:
        return clean_u8.copy()
    h, w = clean_u8.shape[:2]
    params = pipeline.sample_params(h, w, rng=rng)
    s_vec = np.zeros(pipeline.config.NUM_ACTIONS, dtype=np.float32)
    for k, v in state_dict.items():
        if k in pipeline.type_to_idx:
            s_vec[pipeline.type_to_idx[k]] = float(v)
    if not np.any(np.abs(s_vec) > 1e-4):
        return clean_u8.copy()
    return pipeline.render_with_params(clean_u8, s_vec, params)


def compute_thin_line_retention(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    """Measure retention [0, 1] of the sharpest top-10% GT thin lines/edges (capped to prevent halo gaming)."""
    gt_gray = cv2.cvtColor(gt_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    pr_gray = cv2.cvtColor(pred_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx_gt = cv2.Scharr(gt_gray, cv2.CV_32F, 1, 0) / 32.0
    gy_gt = cv2.Scharr(gt_gray, cv2.CV_32F, 0, 1) / 32.0
    gx_pr = cv2.Scharr(pr_gray, cv2.CV_32F, 1, 0) / 32.0
    gy_pr = cv2.Scharr(pr_gray, cv2.CV_32F, 0, 1) / 32.0
    mag_gt = np.sqrt(gx_gt * gx_gt + gy_gt * gy_gt)
    mag_pr = np.sqrt(gx_pr * gx_pr + gy_pr * gy_pr)
    thresh = max(12.0, float(np.percentile(mag_gt, 90.0)))
    mask = mag_gt >= thresh
    if not np.any(mask):
        mask = mag_gt >= max(1.0, float(np.percentile(mag_gt, 90.0)))
    if not np.any(mask):
        return 1.0
    ratio = np.minimum(mag_pr[mask], mag_gt[mask]) / np.maximum(mag_gt[mask], 1e-6)
    return float(np.clip(np.mean(ratio), 0.0, 1.0))


def _compute_metrics(
    pred_u8: np.ndarray,
    gt_u8: Optional[np.ndarray],
    src_u8: np.ndarray,
    rt_ms: float,
    metric_suite: Optional[MetricSuite],
) -> Dict[str, Any]:
    row: Dict[str, Any] = {"runtime_ms": round(float(rt_ms), 1)}
    if gt_u8 is not None and gt_u8.shape == pred_u8.shape:
        row["psnr_y"] = round(float(compute_psnr_y(pred_u8, gt_u8)), 3)
        row["ssim_y"] = round(float(compute_ssim_y(pred_u8, gt_u8)), 4)
        row["edge_grad_l1"] = round(float(compute_edge_grad_l1(pred_u8, gt_u8)), 4)
        row["line_retention"] = round(float(compute_thin_line_retention(pred_u8, gt_u8)), 4)
    if metric_suite is not None:
        if gt_u8 is not None and gt_u8.shape == pred_u8.shape:
            extra = metric_suite.evaluate_pair(pred_u8, gt_u8, src_u8=src_u8, compute_nr=True)
        else:
            extra = metric_suite.evaluate_no_reference(pred_u8)
        for k in ("lpips", "musiq", "dists"):
            if k in extra and isinstance(extra[k], (int, float)) and np.isfinite(extra[k]):
                row[k] = round(float(extra[k]), 4)
    return row


def _make_mock_restore_fn():
    """Deterministic fast CPU mock callback simulating fidelity -> over-sharpened progression."""

    def _mock_fn(
        rgb_u8: np.ndarray,
        action: str = "all",
        detail_scale: float = 0.0,
        skip_preserve: float = 0.0,
        unsharp_amount: float = 0.0,
        gen_refine_strength: float = 0.0,
        supersample_2x: bool = False,
        supersample_scale: float = 1.0,
        steps: int = 1,
        step_mode: str = "legacy",
        **kwargs,
    ) -> np.ndarray:
        f = rgb_u8.astype(np.float32)
        # Mild denoise/smooth base proportional to (1 - skip_preserve)
        smooth_w = max(0.0, min(0.5, 0.35 * (1.0 - float(skip_preserve))))
        blur = cv2.GaussianBlur(f, (0, 0), sigmaX=1.0, sigmaY=1.0)
        base = f * (1.0 - smooth_w) + blur * smooth_w
        # Detail boost proportional to detail_scale + unsharp_amount + gen_refine_strength
        boost = float(detail_scale) * 0.9 + float(unsharp_amount) * 0.5 + float(gen_refine_strength) * 1.2
        if float(gen_refine_strength) > 1e-4:
            up1_s = float(kwargs.get("corrector_up1_scale", 1.0))
            skip_s = float(kwargs.get("skip_vae_strength", 0.0))
            sampler_s = str(kwargs.get("gen_sampler", "ancestral"))
            boost += 0.15 * (1.0 - up1_s) + 0.20 * skip_s
            if sampler_s == "ddim":
                boost += 0.05
        eff_ss = float(supersample_scale or (2.0 if supersample_2x else 1.0))
        if eff_ss > 1.01:
            boost *= max(0.80, 1.0 - 0.08 * (eff_ss - 1.0))
        if int(steps) > 1:
            boost *= 0.90
        detail = f - blur
        out = np.clip(base + boost * detail, 0.0, 255.0)
        return np.round(out).astype(np.uint8)

    return _mock_fn


# -----------------------------------------------------------------------------
# Interactive Calibration Review Workbench (Self-Contained HTML)
# -----------------------------------------------------------------------------

_REVIEW_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Calibration Review Workbench — Controllable Image Restoration</title>
  <style>
    :root {
      --bg: #ffffff;
      --band: #f6f7f9;
      --border: #dfe3e8;
      --text: #1c1f23;
      --muted: #5c6570;
      --accent: #1d5fa7;
      --weak: #b45309;
      --weak-bg: #fef3c7;
      --good: #15803d;
      --good-bg: #dcfce7;
      --over: #b91c1c;
      --over-bg: #fee2e2;
      --win: #6d28d9;
      --win-bg: #ede9fe;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: var(--text);
      background: var(--bg);
      font-size: 14px;
      line-height: 1.45;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 20;
      background: #ffffff;
      border-bottom: 1px solid var(--border);
      padding: 10px 18px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .hdr-title {
      font-size: 15px;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .pill-stat {
      font-size: 12px;
      font-weight: 600;
      background: var(--band);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 3px 10px;
      color: var(--muted);
    }
    .hdr-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }
    button, select {
      font: inherit;
      cursor: pointer;
    }
    .btn {
      padding: 6px 12px;
      border: 1px solid var(--border);
      border-radius: 5px;
      background: #fff;
      color: var(--text);
      font-size: 12.5px;
      font-weight: 600;
    }
    .btn:hover { background: var(--band); }
    .btn-primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
    }
    .btn-primary:hover { background: #174c87; }

    .filter-bar {
      background: var(--band);
      border-bottom: 1px solid var(--border);
      padding: 8px 18px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    .filter-group {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 5px;
    }
    .filter-label {
      font-size: 11.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      margin-right: 4px;
    }
    .chip {
      padding: 4px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: #fff;
      font-size: 12px;
      color: var(--text);
    }
    .chip.active {
      background: var(--text);
      border-color: var(--text);
      color: #fff;
    }

    main {
      max-width: 1320px;
      margin: 0 auto;
      padding: 14px 18px 40px;
    }
    .case-header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 10px;
    }
    .case-title {
      font-size: 17px;
      font-weight: 700;
      margin: 0;
    }
    .case-meta {
      font-size: 12px;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      margin-top: 2px;
    }
    .nav-row {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .mode-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 10px;
      padding: 8px 12px;
      background: var(--band);
      border: 1px solid var(--border);
      border-radius: 6px;
    }
    .mode-controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }

    /* Wipe Slider */
    .stage-wipe {
      max-width: 780px;
      margin: 0 auto;
    }
    .ba-slider {
      position: relative;
      width: 100%;
      overflow: hidden;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: #111;
      user-select: none;
      touch-action: none;
      cursor: ew-resize;
    }
    .ba-slider img {
      display: block;
      width: 100%;
      height: auto;
      max-height: 540px;
      object-fit: contain;
      pointer-events: none;
    }
    .ba-slider .ba-after {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: contain;
    }
    .ba-line {
      position: absolute;
      top: 0;
      bottom: 0;
      width: 2px;
      background: #fff;
      box-shadow: 0 0 4px rgba(0,0,0,0.65);
      pointer-events: none;
    }
    .ba-handle {
      position: absolute;
      top: 50%;
      transform: translate(-50%, -50%);
      width: 30px;
      height: 30px;
      border-radius: 50%;
      background: #fff;
      border: 1px solid #888;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 13px;
      font-weight: 700;
      pointer-events: none;
      box-shadow: 0 1px 4px rgba(0,0,0,0.35);
    }
    .ba-lbl {
      position: absolute;
      top: 10px;
      padding: 3px 8px;
      border-radius: 4px;
      font-size: 11.5px;
      font-weight: 600;
      background: rgba(15, 20, 26, 0.78);
      color: #fff;
      pointer-events: none;
    }
    .ba-lbl.left { left: 10px; }
    .ba-lbl.right { right: 10px; }

    /* 3-Up Synchronized Zoom Loupe */
    .stage-loupe {
      display: none;
    }
    .loupe-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
    }
    .loupe-grid.two-col {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .loupe-card {
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #fff;
      overflow: hidden;
    }
    .loupe-card-hdr {
      padding: 6px 10px;
      font-size: 12px;
      font-weight: 700;
      background: var(--band);
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
    }
    .loupe-img-wrap {
      position: relative;
      background: #111;
      cursor: crosshair;
      overflow: hidden;
    }
    .loupe-img-wrap img {
      display: block;
      width: 100%;
      height: 290px;
      object-fit: contain;
      pointer-events: none;
    }
    .loupe-crosshair {
      position: absolute;
      width: 24px;
      height: 24px;
      border: 2px solid #facc15;
      border-radius: 50%;
      transform: translate(-50%, -50%);
      pointer-events: none;
      box-shadow: 0 0 0 1px rgba(0,0,0,0.7);
      display: none;
    }
    .loupe-zoom-box {
      width: 100%;
      height: 210px;
      background-color: #111;
      background-repeat: no-repeat;
      border-top: 1px solid var(--border);
    }

    /* Info + Rating Bar */
    .spec-bar {
      margin-top: 10px;
      padding: 8px 12px;
      background: var(--band);
      border: 1px solid var(--border);
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
    }
    .vote-bar {
      margin-top: 10px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    .vbtn {
      padding: 7px 14px;
      border-radius: 6px;
      border: 1.5px solid var(--border);
      background: #fff;
      font-weight: 700;
      font-size: 13px;
    }
    .vbtn.weak.active { background: var(--weak-bg); border-color: var(--weak); color: var(--weak); }
    .vbtn.good.active { background: var(--good-bg); border-color: var(--good); color: var(--good); }
    .vbtn.over.active { background: var(--over-bg); border-color: var(--over); color: var(--over); }
    .vbtn.win.active { background: var(--win-bg); border-color: var(--win); color: var(--win); }
    .note-input {
      flex: 1 1 240px;
      padding: 7px 10px;
      border: 1px solid var(--border);
      border-radius: 5px;
      font-size: 13px;
    }

    /* Candidate Thumbnail Strip */
    .strip-title {
      margin: 16px 0 8px;
      font-size: 12.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
    }
    .cand-strip {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
      gap: 8px;
    }
    .cand-tile {
      border: 2px solid var(--border);
      border-radius: 6px;
      overflow: hidden;
      background: #fff;
      cursor: pointer;
      transition: border-color 0.12s;
      position: relative;
    }
    .cand-tile.selected {
      border-color: var(--accent);
      box-shadow: 0 0 0 2px rgba(29, 95, 167, 0.18);
    }
    .cand-tile img {
      display: block;
      width: 100%;
      height: 112px;
      object-fit: cover;
      background: #111;
    }
    .cand-tile-body {
      padding: 6px 8px;
    }
    .cand-tile-name {
      font-size: 12px;
      font-weight: 700;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .cand-tile-sub {
      font-size: 11px;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      margin-top: 2px;
    }
    .badge {
      position: absolute;
      top: 5px;
      right: 5px;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 10.5px;
      font-weight: 700;
      box-shadow: 0 1px 2px rgba(0,0,0,0.2);
    }
    .badge-weak { background: var(--weak-bg); color: var(--weak); }
    .badge-good { background: var(--good-bg); color: var(--good); }
    .badge-over { background: var(--over-bg); color: var(--over); }
    .badge-win {
      position: absolute;
      top: 5px;
      left: 5px;
      background: var(--win);
      color: #fff;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 10.5px;
      font-weight: 700;
    }

    /* Summary Drawer */
    .summary-panel {
      margin-top: 24px;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
      background: #fff;
    }
    .summary-panel h3 { margin: 0 0 8px; font-size: 15px; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
    }
    th, td {
      padding: 7px 9px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }
    th {
      background: var(--band);
      font-size: 11.5px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      color: var(--muted);
    }
    .hotkeys-hint {
      font-size: 11.5px;
      color: var(--muted);
      margin-top: 8px;
    }
    @media (max-width: 860px) {
      .loupe-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <div class="hdr-title">
      <span>Calibration Review Workbench</span>
      <span class="pill-stat" id="progress-pill">0 / 0 reviewed</span>
    </div>
    <div class="hdr-actions">
      <button class="btn" id="btn-import">Import JSON</button>
      <input type="file" id="import-file" accept=".json" style="display:none" />
      <button class="btn" id="btn-scroll-summary">Summary &amp; Caps</button>
      <button class="btn btn-primary" id="btn-export">Export calibration_decisions.json</button>
    </div>
  </header>

  <div class="filter-bar">
    <div class="filter-group" id="bucket-filters">
      <span class="filter-label">Case:</span>
    </div>
    <div class="filter-group" id="severity-filters" style="margin-left:auto;">
      <span class="filter-label">Severity:</span>
    </div>
  </div>

  <main>
    <div class="case-header">
      <div>
        <h1 class="case-title" id="case-title">Loading...</h1>
        <div class="case-meta" id="case-meta"></div>
      </div>
      <div class="nav-row">
        <button class="btn" id="btn-prev">← Prev Case</button>
        <span class="pill-stat" id="case-counter">1 / 1</span>
        <button class="btn" id="btn-next">Next Case →</button>
      </div>
    </div>

    <div class="mode-bar">
      <div class="mode-controls">
        <button class="chip active" id="mode-wipe">Wipe Slider</button>
        <button class="chip" id="mode-loupe">3-Up Synced Zoom Loupe</button>
        <label id="wipe-left-wrap" style="font-size:12.5px; margin-left:8px;">
          Left:
          <select id="wipe-left-sel" style="padding:3px 6px; border:1px solid var(--border); border-radius:4px;"></select>
        </label>
        <label id="loupe-zoom-wrap" style="font-size:12.5px; display:none; margin-left:8px;">
          Zoom:
          <select id="loupe-zoom-sel" style="padding:3px 6px; border:1px solid var(--border); border-radius:4px;">
            <option value="2.5">2.5×</option>
            <option value="3.5" selected>3.5×</option>
            <option value="5">5×</option>
          </select>
          <span id="loupe-lock-hint" style="margin-left:6px; color:var(--muted);">(hover to inspect · click to lock)</span>
        </label>
      </div>
      <div style="font-size:12px; color:var(--muted);">
        Keys: <code>1</code> Weak · <code>2</code> Good · <code>3</code> Too Much · <code>W</code> ★ Winner · <code>←/→</code> Case · <code>↑/↓</code> Candidate
      </div>
    </div>

    <!-- Wipe Slider View -->
    <div class="stage-wipe" id="stage-wipe">
      <div class="ba-slider" id="ba-slider">
        <img id="ba-left" src="" alt="Left reference" />
        <img class="ba-after" id="ba-right" src="" alt="Right candidate" />
        <div class="ba-line"></div>
        <div class="ba-handle">⇄</div>
        <span class="ba-lbl left" id="ba-lbl-l">Input</span>
        <span class="ba-lbl right" id="ba-lbl-r">Candidate</span>
      </div>
    </div>

    <!-- 3-Up Synchronized Zoom Loupe View -->
    <div class="stage-loupe" id="stage-loupe">
      <div class="loupe-grid" id="loupe-grid">
        <div class="loupe-card">
          <div class="loupe-card-hdr"><span>Input (Degraded)</span><span id="loupe-m-in"></span></div>
          <div class="loupe-img-wrap" data-loupe="in">
            <img id="loupe-img-in" src="" alt="Input" />
            <div class="loupe-crosshair" id="loupe-ch-in"></div>
          </div>
          <div class="loupe-zoom-box" id="loupe-z-in"></div>
        </div>
        <div class="loupe-card">
          <div class="loupe-card-hdr"><span id="loupe-hdr-cand">Candidate</span><span id="loupe-m-cand"></span></div>
          <div class="loupe-img-wrap" data-loupe="cand">
            <img id="loupe-img-cand" src="" alt="Candidate" />
            <div class="loupe-crosshair" id="loupe-ch-cand"></div>
          </div>
          <div class="loupe-zoom-box" id="loupe-z-cand"></div>
        </div>
        <div class="loupe-card" id="loupe-card-gt">
          <div class="loupe-card-hdr"><span>Ground Truth (Clean)</span><span>Reference</span></div>
          <div class="loupe-img-wrap" data-loupe="gt">
            <img id="loupe-img-gt" src="" alt="Ground Truth" />
            <div class="loupe-crosshair" id="loupe-ch-gt"></div>
          </div>
          <div class="loupe-zoom-box" id="loupe-z-gt"></div>
        </div>
      </div>
    </div>

    <div class="spec-bar">
      <span id="spec-params"></span>
      <span id="spec-metrics"></span>
    </div>

    <div class="vote-bar">
      <button class="vbtn weak" id="vote-weak" title="Hotkey: 1">[1] Too Weak</button>
      <button class="vbtn good" id="vote-good" title="Hotkey: 2">[2] Sweet Spot (Good)</button>
      <button class="vbtn over" id="vote-over" title="Hotkey: 3">[3] Too Much (Fake/Artifacts)</button>
      <button class="vbtn win" id="vote-win" title="Hotkey: W">[W] ★ Pick Winner</button>
      <input class="note-input" id="case-note" type="text" placeholder="Optional note for this case (e.g. 'letters warp above d=0.20', 'skin plastic at P4')..." />
    </div>

    <div class="strip-title">Candidates (Ordered Ultra-Faithful → Max Generative)</div>
    <div class="cand-strip" id="cand-strip"></div>

    <section class="summary-panel" id="summary-panel">
      <h3>Live Calibration Summary &amp; Auto-Computed Safe Caps</h3>
      <p style="margin:0 0 10px; font-size:12.5px; color:var(--muted);">
        Aggregates your votes by <strong>(Case Bucket × Severity)</strong> to compute the highest safe <code>detail_scale</code> / <code>action_scale</code> not marked "Too Much" and your picked winning settings. Click <strong>Export calibration_decisions.json</strong> when finished.
      </p>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Case Bucket</th>
              <th>Severity</th>
              <th>Reviewed</th>
              <th>Picked Winner(s)</th>
              <th>Safe Upper Cap (Not "Too Much")</th>
              <th>Marked "Too Much"</th>
            </tr>
          </thead>
          <tbody id="summary-tbody"></tbody>
        </table>
      </div>
    </section>
  </main>

  <script>
    const MANIFEST = __MANIFEST_JSON__;
    const STORAGE_KEY = "cir_calibration_decisions_" + (MANIFEST.run_id || "default");

    let state = {
      bucketFilter: "all",
      severityFilter: "all",
      caseIdx: 0,
      candIdx: 0,
      viewMode: "wipe",
      wipePct: 50,
      loupeLocked: false,
      loupePos: { x: 0.5, y: 0.5 },
      decisions: {} // case_id -> { ratings: { cand_id: "weak"|"good"|"over" }, winner: cand_id|null, note: "" }
    };

    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (parsed && typeof parsed === "object" && parsed.decisions) {
          state.decisions = parsed.decisions;
        }
      }
    } catch (e) {}

    function persist() {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify({ run_id: MANIFEST.run_id, decisions: state.decisions }));
      } catch (e) {}
    }

    function ensureDecision(caseId) {
      if (!state.decisions[caseId]) {
        state.decisions[caseId] = { ratings: {}, winner: null, note: "" };
      }
      return state.decisions[caseId];
    }

    function getFilteredCases() {
      return MANIFEST.cases.filter((c) => {
        if (state.bucketFilter !== "all" && c.bucket !== state.bucketFilter) return false;
        if (state.severityFilter !== "all" && c.severity !== state.severityFilter) return false;
        return true;
      });
    }

    function activeCase() {
      const list = getFilteredCases();
      if (!list.length) return null;
      if (state.caseIdx >= list.length) state.caseIdx = list.length - 1;
      if (state.caseIdx < 0) state.caseIdx = 0;
      return list[state.caseIdx];
    }

    function fmtMetrics(m) {
      if (!m) return "";
      const parts = [];
      if (m.psnr_y != null) parts.push("PSNR-Y " + Number(m.psnr_y).toFixed(2) + " dB");
      if (m.ssim_y != null) parts.push("SSIM " + Number(m.ssim_y).toFixed(3));
      if (m.line_retention != null) parts.push("LineRet " + (Number(m.line_retention) * 100).toFixed(1) + "%");
      if (m.lpips != null) parts.push("LPIPS " + Number(m.lpips).toFixed(3));
      if (m.musiq != null) parts.push("MUSIQ " + Number(m.musiq).toFixed(1));
      if (m.runtime_ms != null && m.runtime_ms > 0) parts.push(Math.round(m.runtime_ms) + " ms");
      return parts.join(" · ");
    }

    function fmtParams(p) {
      const bits = [
        "act×" + Number(p.action_scale).toFixed(2),
        "detail=" + Number(p.detail_scale).toFixed(2),
        "skip=" + Number(p.skip_preserve).toFixed(2)
      ];
      if (p.supersample_scale && Number(p.supersample_scale) > 1.01) {
        bits.push("ss=" + Number(p.supersample_scale).toFixed(1) + "×");
      } else if (p.supersample_2x) {
        bits.push("ss=2.0×");
      }
      if (p.steps > 1) bits.push(p.steps + "-step " + p.step_mode);
      if (p.unsharp_amount > 0) bits.push("unsharp=" + Number(p.unsharp_amount).toFixed(2));
      if (p.stage2) {
        const s2bits = ["s=" + p.gen_refine_strength, "lock=" + p.gen_structure_lock];
        if (p.gen_steps && p.gen_steps > 1) s2bits.push(p.gen_steps + "st");
        if (p.gen_sampler && p.gen_sampler !== "ancestral") s2bits.push(p.gen_sampler);
        if (p.corrector_up1_scale != null && Math.abs(Number(p.corrector_up1_scale) - 1.0) > 1e-3) {
          s2bits.push("up1=" + Number(p.corrector_up1_scale).toFixed(2));
        }
        if (p.corrector_up2_scale != null && Math.abs(Number(p.corrector_up2_scale) - 1.0) > 1e-3) {
          s2bits.push("up2=" + Number(p.corrector_up2_scale).toFixed(2));
        }
        if (p.corrector_schedule && p.corrector_schedule !== "constant") s2bits.push(p.corrector_schedule);
        if (p.skip_vae_strength && Number(p.skip_vae_strength) > 1e-4) {
          s2bits.push("s2skip=" + Number(p.skip_vae_strength).toFixed(2) + (p.skip_vae_edge_mask === false ? "F" : "E"));
        }
        bits.push("S2(" + s2bits.join(",") + ")");
      }
      return bits.join(" | ");
    }

    // Build filter chips
    function buildFilters() {
      const bWrap = document.getElementById("bucket-filters");
      const sWrap = document.getElementById("severity-filters");
      bWrap.innerHTML = '<span class="filter-label">Case:</span>';
      sWrap.innerHTML = '<span class="filter-label">Severity:</span>';

      const buckets = ["all", ...Array.from(new Set(MANIFEST.cases.map((c) => c.bucket)))];
      buckets.forEach((b) => {
        const btn = document.createElement("button");
        btn.className = "chip" + (state.bucketFilter === b ? " active" : "");
        btn.textContent = b === "all" ? "All (" + MANIFEST.cases.length + ")" : (MANIFEST.bucket_labels[b] || b);
        btn.onclick = () => { state.bucketFilter = b; state.caseIdx = 0; state.candIdx = 0; buildFilters(); renderAll(); };
        bWrap.appendChild(btn);
      });

      const sevs = ["all", ...Array.from(new Set(MANIFEST.cases.map((c) => c.severity)))];
      sevs.forEach((s) => {
        const btn = document.createElement("button");
        btn.className = "chip" + (state.severityFilter === s ? " active" : "");
        btn.textContent = s === "all" ? "All" : s.toUpperCase();
        btn.onclick = () => { state.severityFilter = s; state.caseIdx = 0; state.candIdx = 0; buildFilters(); renderAll(); };
        sWrap.appendChild(btn);
      });
    }

    // Wipe Slider interaction
    const baSlider = document.getElementById("ba-slider");
    let baDragging = false;
    function setWipePos(pct) {
      state.wipePct = Math.max(1, Math.min(99, pct));
      document.getElementById("ba-right").style.clipPath = "inset(0 0 0 " + state.wipePct + "%)";
      baSlider.querySelector(".ba-line").style.left = state.wipePct + "%";
      baSlider.querySelector(".ba-handle").style.left = state.wipePct + "%";
    }
    baSlider.addEventListener("pointerdown", (e) => {
      baDragging = true;
      baSlider.setPointerCapture(e.pointerId);
      const r = baSlider.getBoundingClientRect();
      if (r.width > 0) setWipePos(((e.clientX - r.left) / r.width) * 100);
    });
    baSlider.addEventListener("pointermove", (e) => {
      if (!baDragging) return;
      const r = baSlider.getBoundingClientRect();
      if (r.width > 0) setWipePos(((e.clientX - r.left) / r.width) * 100);
    });
    baSlider.addEventListener("pointerup", () => { baDragging = false; });
    baSlider.addEventListener("pointercancel", () => { baDragging = false; });

    // Synced 3-Up Loupe
    function updateLoupeZoom() {
      const z = parseFloat(document.getElementById("loupe-zoom-sel").value) || 3.5;
      const px = Math.max(0, Math.min(1, state.loupePos.x));
      const py = Math.max(0, Math.min(1, state.loupePos.y));
      const bgPos = (px * 100).toFixed(2) + "% " + (py * 100).toFixed(2) + "%";
      const bgSize = (z * 100).toFixed(0) + "%";
      ["in", "cand", "gt"].forEach((k) => {
        const img = document.getElementById("loupe-img-" + k);
        const box = document.getElementById("loupe-z-" + k);
        const ch = document.getElementById("loupe-ch-" + k);
        if (!img || !img.getAttribute("src")) return;
        box.style.backgroundImage = 'url("' + img.getAttribute("src") + '")';
        box.style.backgroundSize = bgSize;
        box.style.backgroundPosition = bgPos;
        ch.style.display = "block";
        ch.style.left = (px * 100) + "%";
        ch.style.top = (py * 100) + "%";
      });
    }

    document.querySelectorAll(".loupe-img-wrap").forEach((wrap) => {
      wrap.addEventListener("mousemove", (e) => {
        if (state.loupeLocked) return;
        const r = wrap.getBoundingClientRect();
        if (r.width > 0 && r.height > 0) {
          state.loupePos = {
            x: (e.clientX - r.left) / r.width,
            y: (e.clientY - r.top) / r.height
          };
          updateLoupeZoom();
        }
      });
      wrap.addEventListener("click", (e) => {
        const r = wrap.getBoundingClientRect();
        if (r.width > 0 && r.height > 0) {
          state.loupePos = {
            x: (e.clientX - r.left) / r.width,
            y: (e.clientY - r.top) / r.height
          };
        }
        state.loupeLocked = !state.loupeLocked;
        document.getElementById("loupe-lock-hint").textContent = state.loupeLocked
          ? "(LOCKED · click anywhere on image to unlock)"
          : "(hover to inspect · click to lock)";
        updateLoupeZoom();
      });
    });
    document.getElementById("loupe-zoom-sel").addEventListener("change", updateLoupeZoom);

    document.getElementById("mode-wipe").onclick = () => {
      state.viewMode = "wipe";
      document.getElementById("mode-wipe").classList.add("active");
      document.getElementById("mode-loupe").classList.remove("active");
      document.getElementById("stage-wipe").style.display = "block";
      document.getElementById("stage-loupe").style.display = "none";
      document.getElementById("wipe-left-wrap").style.display = "inline";
      document.getElementById("loupe-zoom-wrap").style.display = "none";
    };
    document.getElementById("mode-loupe").onclick = () => {
      state.viewMode = "loupe";
      document.getElementById("mode-loupe").classList.add("active");
      document.getElementById("mode-wipe").classList.remove("active");
      document.getElementById("stage-wipe").style.display = "none";
      document.getElementById("stage-loupe").style.display = "block";
      document.getElementById("wipe-left-wrap").style.display = "none";
      document.getElementById("loupe-zoom-wrap").style.display = "inline";
      updateLoupeZoom();
    };

    function renderWipe() {
      const c = activeCase();
      if (!c) return;
      const cand = c.candidates[state.candIdx];
      const leftVal = document.getElementById("wipe-left-sel").value || "input";
      let leftSrc = c.input_image;
      let leftLbl = c.upscale > 1 ? "2× Bicubic Input" : "Degraded Input";
      if (leftVal === "gt" && c.gt_image) {
        leftSrc = c.gt_image;
        leftLbl = "Ground Truth";
      } else if (leftVal.startsWith("cand:")) {
        const cid = leftVal.slice(5);
        const found = c.candidates.find((x) => x.id === cid);
        if (found) {
          leftSrc = found.image;
          leftLbl = found.short;
        }
      }
      document.getElementById("ba-left").src = leftSrc;
      document.getElementById("ba-right").src = cand.image;
      document.getElementById("ba-lbl-l").textContent = leftLbl;
      document.getElementById("ba-lbl-r").textContent = cand.short;
      setWipePos(state.wipePct);
    }

    function renderLoupe() {
      const c = activeCase();
      if (!c) return;
      const cand = c.candidates[state.candIdx];
      document.getElementById("loupe-img-in").src = c.input_image;
      document.getElementById("loupe-m-in").textContent = fmtMetrics(c.input_metrics);
      document.getElementById("loupe-img-cand").src = cand.image;
      document.getElementById("loupe-hdr-cand").textContent = cand.short;
      document.getElementById("loupe-m-cand").textContent = fmtMetrics(cand.metrics);
      const gtCard = document.getElementById("loupe-card-gt");
      const grid = document.getElementById("loupe-grid");
      if (c.gt_image) {
        gtCard.style.display = "block";
        grid.classList.remove("two-col");
        document.getElementById("loupe-img-gt").src = c.gt_image;
      } else {
        gtCard.style.display = "none";
        grid.classList.add("two-col");
      }
      updateLoupeZoom();
    }

    function renderVotes() {
      const c = activeCase();
      if (!c) return;
      const cand = c.candidates[state.candIdx];
      const dec = ensureDecision(c.case_id);
      const curRating = dec.ratings[cand.id] || null;
      document.getElementById("vote-weak").classList.toggle("active", curRating === "weak");
      document.getElementById("vote-good").classList.toggle("active", curRating === "good");
      document.getElementById("vote-over").classList.toggle("active", curRating === "over");
      document.getElementById("vote-win").classList.toggle("active", dec.winner === cand.id);
      document.getElementById("case-note").value = dec.note || "";
    }

    function renderStrip() {
      const c = activeCase();
      const strip = document.getElementById("cand-strip");
      strip.innerHTML = "";
      if (!c) return;
      const dec = ensureDecision(c.case_id);
      c.candidates.forEach((cand, idx) => {
        const tile = document.createElement("div");
        tile.className = "cand-tile" + (idx === state.candIdx ? " selected" : "");
        const r = dec.ratings[cand.id];
        let badgeHtml = "";
        if (r === "weak") badgeHtml = '<span class="badge badge-weak">WEAK</span>';
        else if (r === "good") badgeHtml = '<span class="badge badge-good">GOOD</span>';
        else if (r === "over") badgeHtml = '<span class="badge badge-over">TOO MUCH</span>';
        const winHtml = dec.winner === cand.id ? '<span class="badge-win">★ WIN</span>' : "";
        const mSub = cand.metrics && cand.metrics.psnr_y != null
          ? cand.metrics.psnr_y.toFixed(2) + "dB" + (cand.metrics.lpips != null ? " · L " + cand.metrics.lpips.toFixed(3) : "")
          : "d=" + cand.params.detail_scale.toFixed(2);
        tile.innerHTML =
          winHtml + badgeHtml +
          '<img src="' + cand.image + '" alt="' + cand.short + '" loading="lazy" />' +
          '<div class="cand-tile-body">' +
            '<div class="cand-tile-name">' + cand.short + '</div>' +
            '<div class="cand-tile-sub">' + mSub + '</div>' +
          '</div>';
        tile.onclick = () => {
          state.candIdx = idx;
          renderCandidateFocus();
        };
        strip.appendChild(tile);
      });
    }

    function renderCandidateFocus() {
      const c = activeCase();
      if (!c) return;
      const cand = c.candidates[state.candIdx];
      document.getElementById("spec-params").textContent = cand.label + "  [" + fmtParams(cand.params) + "]";
      document.getElementById("spec-metrics").textContent = fmtMetrics(cand.metrics);
      renderWipe();
      renderLoupe();
      renderVotes();
      renderStrip();
    }

    function computeBucketSummary() {
      const groups = {};
      MANIFEST.cases.forEach((c) => {
        const gk = c.bucket + "::" + c.severity;
        if (!groups[gk]) {
          groups[gk] = {
            bucket: c.bucket,
            bucket_label: MANIFEST.bucket_labels[c.bucket] || c.bucket,
            severity: c.severity,
            total_cases: 0,
            reviewed_cases: 0,
            winners: [],
            safe_max_detail: null,
            safe_max_action: null,
            too_much_ids: new Set(),
            good_ids: new Set()
          };
        }
        const g = groups[gk];
        g.total_cases += 1;
        const dec = state.decisions[c.case_id];
        if (!dec) return;
        const hasAny = dec.winner || Object.keys(dec.ratings || {}).length > 0;
        if (hasAny) g.reviewed_cases += 1;
        if (dec.winner) {
          const wc = c.candidates.find((x) => x.id === dec.winner);
          if (wc) {
            g.winners.push({ case_id: c.case_id, cand_id: wc.id, short: wc.short, params: wc.params });
          }
        }
        c.candidates.forEach((cand) => {
          const r = (dec.ratings || {})[cand.id];
          if (r === "over") {
            g.too_much_ids.add(cand.short);
          } else if (r === "good" || dec.winner === cand.id) {
            g.good_ids.add(cand.short);
            const d = Number(cand.params.detail_scale);
            const a = Number(cand.params.action_scale);
            if (g.safe_max_detail === null || d > g.safe_max_detail) g.safe_max_detail = d;
            if (g.safe_max_action === null || a > g.safe_max_action) g.safe_max_action = a;
          }
        });
      });
      return Object.values(groups).map((g) => ({
        bucket: g.bucket,
        bucket_label: g.bucket_label,
        severity: g.severity,
        total_cases: g.total_cases,
        reviewed_cases: g.reviewed_cases,
        winners: g.winners,
        safe_max_detail: g.safe_max_detail,
        safe_max_action: g.safe_max_action,
        good_candidates: Array.from(g.good_ids),
        too_much_candidates: Array.from(g.too_much_ids)
      }));
    }

    function renderSummary() {
      let reviewedTotal = 0;
      MANIFEST.cases.forEach((c) => {
        const d = state.decisions[c.case_id];
        if (d && (d.winner || Object.keys(d.ratings || {}).length > 0)) reviewedTotal += 1;
      });
      document.getElementById("progress-pill").textContent = reviewedTotal + " / " + MANIFEST.cases.length + " cases reviewed";

      const rows = computeBucketSummary();
      const tbody = document.getElementById("summary-tbody");
      tbody.innerHTML = "";
      rows.forEach((r) => {
        const tr = document.createElement("tr");
        const winTxt = r.winners.length
          ? r.winners.map((w) => w.short).join(", ")
          : "—";
        const capTxt = r.safe_max_detail !== null
          ? "detail ≤ " + r.safe_max_detail.toFixed(2) + ", act ≤ " + r.safe_max_action.toFixed(2)
          : "—";
        const overTxt = r.too_much_candidates.length ? r.too_much_candidates.join(", ") : "—";
        tr.innerHTML =
          "<td><strong>" + r.bucket_label + "</strong></td>" +
          "<td>" + r.severity.toUpperCase() + "</td>" +
          "<td>" + r.reviewed_cases + " / " + r.total_cases + "</td>" +
          "<td>" + winTxt + "</td>" +
          "<td><code>" + capTxt + "</code></td>" +
          "<td style='color:var(--over);'>" + overTxt + "</td>";
        tbody.appendChild(tr);
      });
    }

    function renderAll() {
      const list = getFilteredCases();
      const c = activeCase();
      document.getElementById("case-counter").textContent = list.length ? (state.caseIdx + 1) + " / " + list.length : "0 / 0";
      if (!c) {
        document.getElementById("case-title").textContent = "No cases match this filter.";
        document.getElementById("case-meta").textContent = "";
        document.getElementById("cand-strip").innerHTML = "";
        renderSummary();
        return;
      }
      if (state.candIdx >= c.candidates.length) state.candIdx = 0;

      document.getElementById("case-title").textContent = c.title;
      document.getElementById("case-meta").textContent =
        "bucket=" + c.bucket + " | severity=" + c.severity + " | ladder=" + c.ladder +
        " | state=" + JSON.stringify(c.injected_state) + " | " + c.width + "×" + c.height;

      // Populate wipe left dropdown
      const lSel = document.getElementById("wipe-left-sel");
      const prevL = lSel.value;
      lSel.innerHTML = "";
      lSel.add(new Option(c.upscale > 1 ? "2× Bicubic Input" : "Degraded Input", "input"));
      if (c.gt_image) lSel.add(new Option("Ground Truth (Clean)", "gt"));
      c.candidates.forEach((cand) => lSel.add(new Option(cand.short, "cand:" + cand.id)));
      if (Array.from(lSel.options).some((o) => o.value === prevL)) lSel.value = prevL;

      renderCandidateFocus();
      renderSummary();
    }

    function setRating(rating) {
      const c = activeCase();
      if (!c) return;
      const cand = c.candidates[state.candIdx];
      const dec = ensureDecision(c.case_id);
      if (dec.ratings[cand.id] === rating) {
        delete dec.ratings[cand.id];
      } else {
        dec.ratings[cand.id] = rating;
      }
      persist();
      renderVotes();
      renderStrip();
      renderSummary();
    }

    function toggleWinner() {
      const c = activeCase();
      if (!c) return;
      const cand = c.candidates[state.candIdx];
      const dec = ensureDecision(c.case_id);
      if (dec.winner === cand.id) {
        dec.winner = null;
      } else {
        dec.winner = cand.id;
        if (!dec.ratings[cand.id]) dec.ratings[cand.id] = "good";
      }
      persist();
      renderVotes();
      renderStrip();
      renderSummary();
    }

    document.getElementById("vote-weak").onclick = () => setRating("weak");
    document.getElementById("vote-good").onclick = () => setRating("good");
    document.getElementById("vote-over").onclick = () => setRating("over");
    document.getElementById("vote-win").onclick = () => toggleWinner();
    document.getElementById("wipe-left-sel").onchange = renderWipe;
    document.getElementById("case-note").addEventListener("input", (e) => {
      const c = activeCase();
      if (!c) return;
      ensureDecision(c.case_id).note = e.target.value;
      persist();
    });

    document.getElementById("btn-prev").onclick = () => {
      const list = getFilteredCases();
      if (!list.length) return;
      state.caseIdx = (state.caseIdx - 1 + list.length) % list.length;
      state.candIdx = 0;
      renderAll();
    };
    document.getElementById("btn-next").onclick = () => {
      const list = getFilteredCases();
      if (!list.length) return;
      state.caseIdx = (state.caseIdx + 1) % list.length;
      state.candIdx = 0;
      renderAll();
    };
    document.getElementById("btn-scroll-summary").onclick = () => {
      document.getElementById("summary-panel").scrollIntoView({ behavior: "smooth" });
    };

    document.getElementById("btn-export").onclick = () => {
      const payload = {
        run_id: MANIFEST.run_id,
        exported_at: new Date().toISOString(),
        preset: MANIFEST.preset,
        bucket_summary: computeBucketSummary(),
        cases: MANIFEST.cases.map((c) => {
          const dec = state.decisions[c.case_id] || { ratings: {}, winner: null, note: "" };
          const winCand = dec.winner ? c.candidates.find((x) => x.id === dec.winner) : null;
          return {
            case_id: c.case_id,
            bucket: c.bucket,
            severity: c.severity,
            ladder: c.ladder,
            title: c.title,
            winner_id: dec.winner || null,
            winner_params: winCand ? winCand.params : null,
            ratings: dec.ratings || {},
            note: dec.note || ""
          };
        })
      };
      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "calibration_decisions.json";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    };

    document.getElementById("btn-import").onclick = () => document.getElementById("import-file").click();
    document.getElementById("import-file").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const parsed = JSON.parse(String(reader.result || "{}"));
          if (Array.isArray(parsed.cases)) {
            parsed.cases.forEach((item) => {
              state.decisions[item.case_id] = {
                ratings: item.ratings || {},
                winner: item.winner_id || null,
                note: item.note || ""
              };
            });
            persist();
            renderAll();
          }
        } catch (err) {
          alert("Could not parse JSON file: " + err);
        }
      };
      reader.readAsText(file);
    });

    document.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT")) {
        return;
      }
      const c = activeCase();
      if (!c) return;
      if (e.key === "1") { e.preventDefault(); setRating("weak"); }
      else if (e.key === "2") { e.preventDefault(); setRating("good"); }
      else if (e.key === "3") { e.preventDefault(); setRating("over"); }
      else if (e.key === "w" || e.key === "W") { e.preventDefault(); toggleWinner(); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); document.getElementById("btn-prev").click(); }
      else if (e.key === "ArrowRight") { e.preventDefault(); document.getElementById("btn-next").click(); }
      else if (e.key === "ArrowUp") {
        e.preventDefault();
        state.candIdx = (state.candIdx - 1 + c.candidates.length) % c.candidates.length;
        renderCandidateFocus();
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        state.candIdx = (state.candIdx + 1) % c.candidates.length;
        renderCandidateFocus();
      }
    });

    buildFilters();
    renderAll();
  </script>
</body>
</html>
"""


def write_review_html(manifest: Dict[str, Any], out_root: Path) -> Path:
    """Embed `manifest` inline (with `</` escaped) into a zero-dependency `review.html`."""
    safe_json = json.dumps(manifest, indent=2).replace("</", "<\\/")
    html = _REVIEW_HTML_TEMPLATE.replace("__MANIFEST_JSON__", safe_json)
    out_path = out_root / "review.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path


def write_sweep_summary(manifest: Dict[str, Any], out_root: Path) -> Tuple[Path, Path]:
    """Export quantitative `SWEEP_SUMMARY.md` leaderboard and `sweep_summary.csv`."""
    csv_path = out_root / "sweep_summary.csv"
    md_path = out_root / "SWEEP_SUMMARY.md"

    fieldnames = [
        "case_id",
        "bucket",
        "severity",
        "candidate_id",
        "short",
        "stage2",
        "steps",
        "step_mode",
        "gen_steps",
        "gen_sampler",
        "gen_refine_strength",
        "corrector_strength",
        "corrector_up1_scale",
        "corrector_up2_scale",
        "corrector_schedule",
        "skip_vae_strength",
        "skip_vae_edge_mask",
        "psnr_y",
        "ssim_y",
        "line_retention",
        "edge_grad_l1",
        "lpips",
        "musiq",
        "runtime_ms",
    ]

    agg: Dict[str, Dict[str, Any]] = {}
    cand_order: List[str] = []
    by_bucket: Dict[str, Dict[str, Dict[str, List[float]]]] = {}

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for c in manifest.get("cases", []):
            bk = str(c.get("bucket", "unknown"))
            for cand in c.get("candidates", []):
                cid = str(cand["id"])
                p = cand.get("params", {})
                m = cand.get("metrics", {})
                if cid not in agg:
                    cand_order.append(cid)
                    agg[cid] = {
                        "short": cand.get("short", cid),
                        "label": cand.get("label", cid),
                        "vals": {k: [] for k in ("psnr_y", "ssim_y", "line_retention", "edge_grad_l1", "lpips", "musiq", "runtime_ms")},
                    }
                for mk in agg[cid]["vals"]:
                    v = m.get(mk)
                    if isinstance(v, (int, float)) and np.isfinite(v):
                        agg[cid]["vals"][mk].append(float(v))
                        by_bucket.setdefault(bk, {}).setdefault(cid, {}).setdefault(mk, []).append(float(v))

                writer.writerow(
                    {
                        "case_id": c.get("case_id", ""),
                        "bucket": bk,
                        "severity": c.get("severity", ""),
                        "candidate_id": cid,
                        "short": cand.get("short", cid),
                        "stage2": p.get("stage2", False),
                        "steps": p.get("steps", 1),
                        "step_mode": p.get("step_mode", "legacy"),
                        "gen_steps": p.get("gen_steps", 0),
                        "gen_sampler": p.get("gen_sampler", ""),
                        "gen_refine_strength": p.get("gen_refine_strength", 0.0),
                        "corrector_strength": p.get("corrector_strength", 0.0),
                        "corrector_up1_scale": p.get("corrector_up1_scale", 1.0),
                        "corrector_up2_scale": p.get("corrector_up2_scale", 1.0),
                        "corrector_schedule": p.get("corrector_schedule", "constant"),
                        "skip_vae_strength": p.get("skip_vae_strength", 0.0),
                        "skip_vae_edge_mask": p.get("skip_vae_edge_mask", True),
                        "psnr_y": m.get("psnr_y", ""),
                        "ssim_y": m.get("ssim_y", ""),
                        "line_retention": m.get("line_retention", ""),
                        "edge_grad_l1": m.get("edge_grad_l1", ""),
                        "lpips": m.get("lpips", ""),
                        "musiq": m.get("musiq", ""),
                        "runtime_ms": m.get("runtime_ms", ""),
                    }
                )

    def _mean(vals: List[float]) -> Optional[float]:
        return float(np.mean(vals)) if vals else None

    def _fmt(v: Optional[float], spec: str = ".2f") -> str:
        return format(v, spec) if v is not None else "—"

    base_cid = "S03_s2_base_1st" if "S03_s2_base_1st" in agg else (cand_order[0] if cand_order else None)
    base_psnr = _mean(agg[base_cid]["vals"]["psnr_y"]) if base_cid else None
    base_lr = _mean(agg[base_cid]["vals"]["line_retention"]) if base_cid else None

    lines = [
        f"# Sweep Summary — `{manifest.get('preset', '')}` ({manifest.get('num_cases', 0)} cases)",
        "",
        f"- **Run ID:** `{manifest.get('run_id', '')}`",
        f"- **Elapsed:** `{manifest.get('elapsed_sec', 0)}s` | **Stage-2 Active:** `{manifest.get('stage2_included', False)}`",
        f"- **Delta Baseline:** `{base_cid}`" if base_cid else "- **Delta Baseline:** N/A",
        "",
        "## Overall Candidate Leaderboard (Mean Across All Cases)",
        "",
        "| Candidate | PSNR-Y (dB) | Δ PSNR | SSIM-Y | LineRet ↑ | Δ LineRet | EdgeL1 ↓ | LPIPS ↓ | MUSIQ ↑ | Time (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for cid in cand_order:
        vals = agg[cid]["vals"]
        p_m = _mean(vals["psnr_y"])
        s_m = _mean(vals["ssim_y"])
        lr_m = _mean(vals["line_retention"])
        eg_m = _mean(vals["edge_grad_l1"])
        lp_m = _mean(vals["lpips"])
        mq_m = _mean(vals["musiq"])
        rt_m = _mean(vals["runtime_ms"])
        dp = (p_m - base_psnr) if (p_m is not None and base_psnr is not None) else None
        dlr = ((lr_m - base_lr) * 100.0) if (lr_m is not None and base_lr is not None) else None
        dp_s = f"{dp:+.2f}" if dp is not None else "—"
        dlr_s = f"{dlr:+.2f}%" if dlr is not None else "—"
        lr_s = f"{lr_m * 100.0:.1f}%" if lr_m is not None else "—"
        lines.append(
            f"| `{cid}` ({agg[cid]['short']}) | {_fmt(p_m, '.2f')} | {dp_s} | {_fmt(s_m, '.4f')} | "
            f"{lr_s} | {dlr_s} | {_fmt(eg_m, '.4f')} | {_fmt(lp_m, '.4f')} | {_fmt(mq_m, '.1f')} | {_fmt(rt_m, '.0f')} |"
        )

    if by_bucket:
        lines.extend(["", "## Top Candidates by Scene Bucket", ""])
        lines.append("| Bucket | Best PSNR-Y | Best LineRet ↑ | Best LPIPS ↓ |")
        lines.append("|---|---|---|---|")
        for bk in sorted(by_bucket.keys()):
            c_map = by_bucket[bk]
            best_p = max(
                ((cid, _mean(d.get("psnr_y", []))) for cid, d in c_map.items()),
                key=lambda x: x[1] if x[1] is not None else -1e9,
                default=(None, None),
            )
            best_lr = max(
                ((cid, _mean(d.get("line_retention", []))) for cid, d in c_map.items()),
                key=lambda x: x[1] if x[1] is not None else -1e9,
                default=(None, None),
            )
            best_lp = min(
                ((cid, _mean(d.get("lpips", []))) for cid, d in c_map.items() if d.get("lpips")),
                key=lambda x: x[1] if x[1] is not None else 1e9,
                default=(None, None),
            )
            p_cell = f"`{best_p[0]}` ({best_p[1]:.2f} dB)" if best_p[1] is not None else "—"
            lr_cell = f"`{best_lr[0]}` ({best_lr[1] * 100.0:.1f}%)" if best_lr[1] is not None else "—"
            lp_cell = f"`{best_lp[0]}` ({best_lp[1]:.4f})" if best_lp[1] is not None else "—"
            lines.append(f"| `{bk}` | {p_cell} | {lr_cell} | {lp_cell} |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, csv_path


def _zip_directory(src_dir: Path, zip_path: Path) -> Path:
    with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                zf.write(str(p), arcname=str(p.relative_to(src_dir.parent)))
    return zip_path


# -----------------------------------------------------------------------------
# Main Calibration Sweep Orchestrator
# -----------------------------------------------------------------------------


def run_calibration_sweep(args: argparse.Namespace) -> Dict[str, Any]:
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    scenes_dir = Path(args.scenes_dir).resolve()

    cfg = Config()
    pipeline = SelectiveDegradationPipeline(cfg)

    if args.mock:
        runner = ShowcaseRunner(
            inferencer=None,
            config=cfg,
            custom_fn=_make_mock_restore_fn(),
            has_feature_corrector=bool((args.include_stage2 or args.preset == "stage2_lab") and not args.no_stage2),
            tile_size=int(args.tile_size),
            tile_overlap=int(args.tile_overlap),
            seed=int(args.seed),
        )
    else:
        if not args.model:
            raise ValueError("Provide `--model <path/to/model_best.pt>` or pass `--mock` for offline testing.")
        from inference import ControllableInferencer

        inferencer = ControllableInferencer(
            checkpoint_path=args.model,
            config=cfg,
            device=args.device,
            feature_corrector_path=args.feature_corrector,
        )
        runner = ShowcaseRunner(
            inferencer=inferencer,
            config=inferencer.config,
            tile_size=int(args.tile_size),
            tile_overlap=int(args.tile_overlap),
            seed=int(args.seed),
        )

    use_stage2 = bool(
        (args.include_stage2 or args.preset == "stage2_lab" or (args.feature_corrector is not None))
        and (not args.no_stage2)
        and runner.has_feature_corrector
    )
    if args.preset == "stage2_lab" and not use_stage2:
        print(
            "[Warning] `--preset stage2_lab` was launched without a loaded Feature Corrector! "
            "Pass `--feature-corrector ./checkpoints/feature_corrector/feature_corrector_best.pt` "
            "to benchmark the Feature Corrector axes.",
            flush=True,
        )

    metric_suite: Optional[MetricSuite] = None
    if not args.no_metrics:
        try:
            metric_suite = MetricSuite(device="cpu" if args.mock else args.device)
        except Exception as exc:
            print(f"[Calibration] Optional MetricSuite unavailable ({exc}); using fast NumPy metrics.", flush=True)
            metric_suite = None

    by_stem, by_dir, all_paths = _index_scenes(scenes_dir)
    if not all_paths:
        raise FileNotFoundError(f"No images found under `--scenes-dir {scenes_dir}`.")

    # Select case list by preset
    if args.preset == "quick":
        case_specs = [c for c in STANDARD_CASES if c.get("quick")]
    elif args.preset == "round2":
        case_specs = list(ROUND2_CASES)
    elif args.preset == "stage2_lab":
        case_specs = list(STAGE2_LAB_CASES)
    elif args.preset == "full":
        case_specs = list(STANDARD_CASES) + list(FULL_EXTRA_CASES)
    else:
        case_specs = list(STANDARD_CASES)

    eff_max_side = (
        int(args.max_side)
        if args.max_side is not None
        else (768 if args.preset in ("round2", "stage2_lab") else 576)
    )

    if args.buckets:
        allowed = {b.strip() for b in args.buckets.split(",") if b.strip()}
        case_specs = [c for c in case_specs if c["bucket"] in allowed]

    # Optional unpaired real degraded images directory
    real_specs: List[Dict[str, Any]] = []
    if args.real_dir:
        real_root = Path(args.real_dir).resolve()
        if real_root.is_dir():
            for rp in sorted(real_root.rglob("*")):
                if rp.is_file() and rp.suffix.lower() in IMAGE_EXTS:
                    real_specs.append(
                        {
                            "case_key": f"real_{_sanitize_id(rp.stem)}",
                            "bucket": "real_photos",
                            "severity": "real",
                            "title": f"Real Photo — {rp.name}",
                            "explicit_path": rp,
                            "ladder": "text" if ("text" in rp.stem.lower() or "sign" in rp.stem.lower()) else "photo",
                            "upscale": 1,
                            "injected_state": {},
                            "base_action": {
                                "denoise": 0.6,
                                "deartifact": 0.7,
                                "deblur_motion": 0.6,
                                "super_resolution": 0.8,
                            },
                        }
                    )

    all_specs = case_specs + real_specs
    manifest_cases: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    print(
        f"[Calibration] Running preset='{args.preset}' ({len(all_specs)} cases, stage2={use_stage2}, "
        f"max_side={eff_max_side}, mock={args.mock}) -> {out_root}",
        flush=True,
    )

    for idx, spec in enumerate(all_specs):
        is_real = "explicit_path" in spec
        img_path = (
            spec["explicit_path"]
            if is_real
            else _resolve_scene_path(spec["scene_stem"], spec["bucket"], by_stem, by_dir, all_paths, idx)
        )
        if img_path is None:
            print(f"  [Skip] Could not resolve scene for {spec['case_key']}", flush=True)
            continue

        raw_rgb = _read_rgb(img_path)
        if raw_rgb is None:
            print(f"  [Skip] Unreadable image: {img_path}", flush=True)
            continue

        clean_u8 = _resize_snap_mult(raw_rgb, max_side=eff_max_side, mult=16)
        h, w = clean_u8.shape[:2]
        upscale = int(spec.get("upscale", 1))
        is_sr2x = upscale > 1

        rng = np.random.default_rng(int(args.seed) + 1000 + idx * 37)
        case_id = _sanitize_id(spec["case_key"])
        case_dir = out_root / "images" / case_id

        if is_real:
            input_for_model = clean_u8
            input_for_view = clean_u8
            gt_u8 = None
        elif is_sr2x:
            lr_u8 = cv2.resize(clean_u8, (w // upscale, h // upscale), interpolation=cv2.INTER_AREA)
            bic_u8 = cv2.resize(lr_u8, (w, h), interpolation=cv2.INTER_CUBIC)
            input_for_model = lr_u8
            input_for_view = bic_u8
            gt_u8 = clean_u8
        else:
            deg_u8 = _apply_degradation(pipeline, clean_u8, spec.get("injected_state", {}), rng)
            input_for_model = deg_u8
            input_for_view = deg_u8
            gt_u8 = clean_u8

        in_rel = _save_webp(input_for_view, case_dir / "input.webp", out_root, quality=args.webp_quality)
        gt_rel = (
            _save_webp(gt_u8, case_dir / "gt.webp", out_root, quality=args.webp_quality)
            if gt_u8 is not None
            else None
        )
        in_metrics = _compute_metrics(input_for_view, gt_u8, input_for_view, 0.0, metric_suite)

        if spec["ladder"] == "stage2_lab":
            ladder = list(STAGE2_LAB_LADDER)
        elif spec["ladder"] == "round2":
            ladder = list(ROUND2_LADDER)
            if use_stage2:
                ladder.append(ROUND2_STAGE2_CANDIDATE)
        elif spec["ladder"] == "text":
            ladder = list(TEXT_LADDER)
        else:
            ladder = list(PHOTO_LADDER)
            if use_stage2:
                ladder.append(PHOTO_STAGE2_CANDIDATE)

        cand_entries: List[Dict[str, Any]] = []
        print(
            f"  [{idx + 1:02d}/{len(all_specs):02d}] {case_id} ({spec['bucket']}/{spec['severity']}, "
            f"{w}x{h}, {len(ladder)} cands)...",
            flush=True,
        )

        for raw_cand in ladder:
            cand = resolve_candidate_for_case(raw_cand, is_sr2x=is_sr2x)
            act_str = build_scaled_action_spec(spec["base_action"], cand["action_scale"])
            s2_kwargs: Dict[str, Any] = {}
            if cand.get("stage2"):
                s2_kwargs = {
                    "gen_refine_strength": float(cand.get("gen_refine_strength", 0.15)),
                    "structure_lock": float(cand.get("gen_structure_lock", 0.85)),
                    "gen_steps": int(cand.get("gen_steps", 1)),
                    "corrector_strength": float(cand.get("corrector_strength", 0.85)),
                    "corrector_up1_scale": float(cand.get("corrector_up1_scale", 1.0)),
                    "corrector_up2_scale": float(cand.get("corrector_up2_scale", 1.0)),
                    "corrector_schedule": str(cand.get("corrector_schedule", "constant")),
                    "gen_sampler": str(cand.get("gen_sampler", "ancestral")),
                    "skip_vae_strength": float(cand.get("skip_vae_strength", 0.0)),
                    "skip_vae_edge_mask": bool(cand.get("skip_vae_edge_mask", True)),
                }

            pred_u8, rt_ms = runner.restore(
                input_for_model,
                action=act_str,
                detail_scale=float(cand["detail_scale"]),
                upscale=upscale,
                steps=int(cand.get("steps", 1)),
                step_mode=str(cand.get("step_mode", "legacy")),
                skip_preserve=float(cand.get("skip_preserve", 0.0)),
                supersample_2x=bool(cand.get("supersample_2x", False)),
                unsharp_amount=float(cand.get("unsharp_amount", 0.0)),
                supersample_scale=float(cand.get("supersample_scale", 1.0)),
                pre_denoise_1x=bool(cand.get("pre_denoise_1x", False)),
                **s2_kwargs,
            )

            cand_rel = _save_webp(pred_u8, case_dir / f"{cand['id']}.webp", out_root, quality=args.webp_quality)
            c_metrics = _compute_metrics(pred_u8, gt_u8, input_for_view, rt_ms, metric_suite)
            cand_entries.append(
                {
                    "id": cand["id"],
                    "short": cand["short"],
                    "label": cand["label"],
                    "image": cand_rel,
                    "action_spec": act_str,
                    "params": {
                        "action_scale": float(cand["action_scale"]),
                        "detail_scale": float(cand["detail_scale"]),
                        "skip_preserve": float(cand.get("skip_preserve", 0.0)),
                        "unsharp_amount": float(cand.get("unsharp_amount", 0.0)),
                        "steps": int(cand.get("steps", 1)),
                        "step_mode": str(cand.get("step_mode", "legacy")),
                        "supersample_2x": bool(cand.get("supersample_2x", False)),
                        "supersample_scale": float(cand.get("supersample_scale", 1.0)),
                        "pre_denoise_1x": bool(cand.get("pre_denoise_1x", False)),
                        "stage2": bool(cand.get("stage2", False)),
                        "gen_refine_strength": float(cand.get("gen_refine_strength", 0.0)),
                        "gen_structure_lock": float(cand.get("gen_structure_lock", 0.75)),
                        "gen_steps": int(cand.get("gen_steps", 1)) if cand.get("stage2") else 0,
                        "corrector_strength": float(cand.get("corrector_strength", 0.0)) if cand.get("stage2") else 0.0,
                        "corrector_up1_scale": float(cand.get("corrector_up1_scale", 1.0)),
                        "corrector_up2_scale": float(cand.get("corrector_up2_scale", 1.0)),
                        "corrector_schedule": str(cand.get("corrector_schedule", "constant")),
                        "gen_sampler": str(cand.get("gen_sampler", "ancestral")),
                        "skip_vae_strength": float(cand.get("skip_vae_strength", 0.0)),
                        "skip_vae_edge_mask": bool(cand.get("skip_vae_edge_mask", True)),
                    },
                    "metrics": c_metrics,
                }
            )

        manifest_cases.append(
            {
                "case_id": case_id,
                "bucket": spec["bucket"],
                "severity": spec["severity"],
                "ladder": spec["ladder"],
                "title": spec["title"],
                "source_image": img_path.name,
                "upscale": upscale,
                "width": int(w),
                "height": int(h),
                "injected_state": spec.get("injected_state", {}),
                "base_action": spec.get("base_action", {}),
                "input_image": in_rel,
                "gt_image": gt_rel,
                "input_metrics": in_metrics,
                "candidates": cand_entries,
            }
        )
        gc.collect()

    elapsed_s = round(time.perf_counter() - t_start, 2)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + args.preset
    manifest = {
        "run_id": run_id,
        "preset": args.preset,
        "elapsed_sec": elapsed_s,
        "stage2_included": use_stage2,
        "bucket_labels": {k: v["label"] for k, v in BUCKET_META.items()},
        "num_cases": len(manifest_cases),
        "cases": manifest_cases,
    }

    manifest_path = out_root / "calibration_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    review_path = write_review_html(manifest, out_root)
    summary_md_path, summary_csv_path = write_sweep_summary(manifest, out_root)

    print(
        f"[Calibration] Done in {elapsed_s:.1f}s -> {len(manifest_cases)} cases\n"
        f"  Manifest : {manifest_path}\n"
        f"  Summary  : {summary_md_path}\n"
        f"  CSV      : {summary_csv_path}\n"
        f"  Workbench: {review_path}",
        flush=True,
    )

    if args.zip:
        zip_path = out_root.with_suffix(".zip")
        _zip_directory(out_root, zip_path)
        size_mb = zip_path.stat().st_size / (1024 * 1024)
        print(f"  Archive  : {zip_path} ({size_mb:.2f} MB)", flush=True)

    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run multi-case / multi-severity calibration sweep and build interactive review.html workbench."
    )
    p.add_argument("--model", type=str, default=None, help="Path to Stage-1 checkpoint (.pt)")
    p.add_argument("--feature-corrector", type=str, default=None, help="Optional Stage-2 feature_corrector_best.pt")
    p.add_argument("--scenes-dir", type=str, default="./test_scenes/clean", help="Directory of clean test scenes")
    p.add_argument("--real-dir", type=str, default=None, help="Optional directory of real degraded photos (no GT)")
    p.add_argument("--output-dir", type=str, default="./outputs/calibration_sweep", help="Output directory")
    p.add_argument(
        "--preset",
        type=str,
        choices=["quick", "standard", "full", "round2", "stage2_lab"],
        default="standard",
        help="quick=6, standard=24, full=35, round2=12 high-res/SS, stage2_lab=8 thin-line scenes x 18 Stage-2 ablations",
    )
    p.add_argument("--buckets", type=str, default=None, help="Optional comma-separated bucket filter")
    p.add_argument(
        "--max-side",
        type=int,
        default=None,
        help="Max image side snapped to multiples of 16 (default: 768 for round2/stage2_lab, 576 otherwise)",
    )
    p.add_argument("--tile-size", type=int, default=512, help="Tiled inference tile size")
    p.add_argument("--tile-overlap", type=int, default=96, help="Tiled inference overlap")
    p.add_argument("--include-stage2", action="store_true", help="Include Stage-2 ultra-gentle candidate")
    p.add_argument("--no-stage2", action="store_true", help="Force-disable Stage-2 even if corrector is provided")
    p.add_argument("--no-metrics", action="store_true", help="Skip LPIPS/MUSIQ (fast NumPy PSNR/SSIM always run)")
    p.add_argument("--device", type=str, default="cuda", help="Inference device ('cuda' or 'cpu')")
    p.add_argument("--webp-quality", type=int, default=93, help="WebP quality (1-100)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for deterministic degradations")
    p.add_argument("--mock", action="store_true", help="Run fast deterministic CPU mock inferencer (offline test)")
    p.add_argument("--zip", action="store_true", help="Zip output directory to <output-dir>.zip for easy download")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_calibration_sweep(args)


if __name__ == "__main__":
    main()
