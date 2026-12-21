"""Calibrated V8 Case x Severity Restoration Profiles & Safe Limits.

Single source of truth for the Simplified Guided UI in `app.py`:
  1. V8's 4-scale Discrepancy-Gated CFW (`1x`, `1/2x`, `1/4x`, `1/8x`) and native `512x512`
     training eliminate the 4-channel `f8` VAE bottleneck natively at `1.0x` resolution without
     needing internal `2x` supersampling on general photography or external Stage-2 correctors.
  2. External Stage-2 (`UNetFeatureCorrector`) is retired (`allow_stage2=False`, `s2_strength=0.0`)
     across all default profiles; all crisp detail control flows through the single phase-locked
     `detail_scale` dial (`sem_branch` trained with 2x low-pass anchoring, covariance DISTS, TSD & R1-GAN).
  3. Heavy camera-shake motion deblurring supports single-VAE 2-step `latent_two_step` (`t=499 -> 249`).
"""

from typing import Any, Dict, List, Optional, Tuple


CASE_ORDER: Tuple[str, ...] = (
    "general",
    "text_signage",
    "portraits",
    "wildlife_fur",
    "nature_landscape",
    "cities_architecture",
    "night_lowlight",
)

SEVERITY_CHOICES: List[Tuple[str, str]] = [
    ("Mild", "mild"),
    ("Moderate", "medium"),
    ("Heavy", "heavy"),
]

PROBLEM_ORDER: Tuple[str, ...] = (
    "auto_clean",
    "text_polish",
    "denoise_lowlight",
    "motion_deblur",
    "dehaze_clear",
    "upscale_2x",
    "tone_only",
)

# Unsigned base slider weights: [denoise, deartifact, deblur_motion, super_resolution, dehaze]
PROBLEM_RECIPES: Dict[str, Dict[str, Any]] = {
    "auto_clean": {
        "label": "Auto Clean & Sharpen (Everyday)",
        "upscale": 1,
        "unsigned": {"denoise": 1.0, "deartifact": 1.0, "deblur_motion": 0.0, "super_resolution": 1.0, "dehaze": 0.0},
    },
    "text_polish": {
        "label": "Text & Signage Cleanup",
        "upscale": 1,
        "unsigned": {"denoise": 0.45, "deartifact": 1.0, "deblur_motion": 0.0, "super_resolution": 1.0, "dehaze": 0.0},
    },
    "denoise_lowlight": {
        "label": "Denoise & Low-Light Cleanup",
        "upscale": 1,
        "unsigned": {"denoise": 1.0, "deartifact": 0.6, "deblur_motion": 0.0, "super_resolution": 0.0, "dehaze": 0.0},
    },
    "motion_deblur": {
        "label": "Fix Camera Shake / Motion Blur",
        "upscale": 1,
        "unsigned": {"denoise": 0.8, "deartifact": 0.3, "deblur_motion": 1.0, "super_resolution": 0.0, "dehaze": 0.0},
    },
    "dehaze_clear": {
        "label": "Remove Haze & Fog",
        "upscale": 1,
        "unsigned": {"denoise": 0.0, "deartifact": 0.6, "deblur_motion": 0.0, "super_resolution": 1.0, "dehaze": 1.0},
    },
    "upscale_2x": {
        "label": "2× Super-Resolution Upscale",
        "upscale": 2,
        "unsigned": {"denoise": 0.0, "deartifact": 0.25, "deblur_motion": 0.0, "super_resolution": 1.0, "dehaze": 0.0},
    },
    "tone_only": {
        "label": "Lighting & Color Grade Only (Zero Structural Edit)",
        "upscale": 1,
        "unsigned": {"denoise": 0.0, "deartifact": 0.0, "deblur_motion": 0.0, "super_resolution": 0.0, "dehaze": 0.0},
    },
}

CASE_PROFILES: Dict[str, Dict[str, Any]] = {
    "general": {
        "label": "General Photo (Auto)",
        "note": "Native 1x 4-scale Discrepancy-CFW restoration preserves sharp background structure with sub-second latency; external Stage-2 retired.",
        "allow_stage2": False,
        "max_stage2_strength": 0.0,
        "severities": {
            "mild": {
                "supersample_scale": 1.0,
                "detail_scale": 0.55,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "medium": {
                "supersample_scale": 1.0,
                "detail_scale": 0.70,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "heavy": {
                "supersample_scale": 1.0,
                "detail_scale": 0.85,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "sr2x": {
                "supersample_scale": 1.0,
                "detail_scale": 0.75,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
        },
    },
    "text_signage": {
        "label": "Text & Signage (Stroke-Safe)",
        "note": "1x Discrepancy-CFW skip bridge preserves crisp glyph strokes directly (1.5x boost on heavy tiny text); Stage-2 locked OFF.",
        "allow_stage2": False,
        "max_stage2_strength": 0.0,
        "severities": {
            "mild": {
                "supersample_scale": 1.0,
                "detail_scale": 0.50,
                "max_detail_scale": 0.85,
                "skip_preserve": 0.15,
                "unsharp_amount": 0.10,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "medium": {
                "supersample_scale": 1.0,
                "detail_scale": 0.65,
                "max_detail_scale": 0.85,
                "skip_preserve": 0.10,
                "unsharp_amount": 0.10,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "heavy": {
                "supersample_scale": 1.5,
                "detail_scale": 0.75,
                "max_detail_scale": 0.85,
                "skip_preserve": 0.10,
                "unsharp_amount": 0.10,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": True,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "sr2x": {
                "supersample_scale": 1.0,
                "detail_scale": 0.45,
                "max_detail_scale": 0.75,
                "skip_preserve": 0.25,
                "unsharp_amount": 0.10,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
        },
    },
    "portraits": {
        "label": "Portraits & People",
        "note": "Native 1x CFW preserves skin pores, eyelashes, and glasses geometry cleanly without supersampling latency; Stage-2 locked OFF.",
        "allow_stage2": False,
        "max_stage2_strength": 0.0,
        "severities": {
            "mild": {
                "supersample_scale": 1.0,
                "detail_scale": 0.60,
                "max_detail_scale": 0.90,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "medium": {
                "supersample_scale": 1.0,
                "detail_scale": 0.75,
                "max_detail_scale": 0.95,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "heavy": {
                "supersample_scale": 1.0,
                "detail_scale": 0.85,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "sr2x": {
                "supersample_scale": 1.0,
                "detail_scale": 0.65,
                "max_detail_scale": 0.85,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
        },
    },
    "wildlife_fur": {
        "label": "Wildlife & Fine Fur (Snow Monkeys)",
        "note": "Phase-B DISTS + Target Score Distillation synthesizes natural fur & feather micro-detail natively in 1 step.",
        "allow_stage2": False,
        "max_stage2_strength": 0.0,
        "severities": {
            "mild": {
                "supersample_scale": 1.0,
                "detail_scale": 0.70,
                "max_detail_scale": 0.90,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "medium": {
                "supersample_scale": 1.0,
                "detail_scale": 0.80,
                "max_detail_scale": 0.95,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "heavy": {
                "supersample_scale": 1.0,
                "detail_scale": 0.85,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "sr2x": {
                "supersample_scale": 1.0,
                "detail_scale": 0.90,
                "max_detail_scale": 1.00,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
        },
    },
    "nature_landscape": {
        "label": "Nature & Landscapes",
        "note": "Native 512px tiled CFW + DINOv2 2D spatial adapters recover crisp foliage, rock strata, and distant ridges in 1 step.",
        "allow_stage2": False,
        "max_stage2_strength": 0.0,
        "severities": {
            "mild": {
                "supersample_scale": 1.0,
                "detail_scale": 0.70,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "medium": {
                "supersample_scale": 1.0,
                "detail_scale": 0.85,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "heavy": {
                "supersample_scale": 1.0,
                "detail_scale": 0.90,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "sr2x": {
                "supersample_scale": 1.0,
                "detail_scale": 0.90,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
        },
    },
    "cities_architecture": {
        "label": "Cities & Architecture",
        "note": "Haar wavelet HF supervision + 1x CFW bridges keep window grids, brick lines, and street signs straight and sharp.",
        "allow_stage2": False,
        "max_stage2_strength": 0.0,
        "severities": {
            "mild": {
                "supersample_scale": 1.0,
                "detail_scale": 0.65,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "medium": {
                "supersample_scale": 1.0,
                "detail_scale": 0.75,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.05,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "heavy": {
                "supersample_scale": 1.0,
                "detail_scale": 0.85,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.05,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "sr2x": {
                "supersample_scale": 1.0,
                "detail_scale": 0.85,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
        },
    },
    "night_lowlight": {
        "label": "Night & Low-Light",
        "note": "Dedicated `denoise_exp` + `deartifact_exp` specialists strip correlated ISP/codec noise while keeping neon bloom signs crisp.",
        "allow_stage2": False,
        "max_stage2_strength": 0.0,
        "severities": {
            "mild": {
                "supersample_scale": 1.0,
                "detail_scale": 0.55,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "medium": {
                "supersample_scale": 1.0,
                "detail_scale": 0.70,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "heavy": {
                "supersample_scale": 1.0,
                "detail_scale": 0.85,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
            "sr2x": {
                "supersample_scale": 1.0,
                "detail_scale": 0.75,
                "max_detail_scale": 1.0,
                "skip_preserve": 0.0,
                "unsharp_amount": 0.0,
                "steps": 1,
                "step_mode": "legacy",
                "pre_denoise_1x": False,
                "stage2": False,
                "s2_strength": 0.0,
                "s2_lock": 0.85,
            },
        },
    },
}


def get_case_choices() -> List[Tuple[str, str]]:
    return [(CASE_PROFILES[k]["label"], k) for k in CASE_ORDER]


def get_problem_choices() -> List[Tuple[str, str]]:
    return [(PROBLEM_RECIPES[k]["label"], k) for k in PROBLEM_ORDER]


def _effective_severity_key(problem_key: str, severity: str) -> str:
    if problem_key == "upscale_2x":
        return "sr2x"
    sev = str(severity or "medium").lower()
    return sev if sev in ("mild", "medium", "heavy") else "medium"


def get_default_detail_pct(case_key: str, problem_key: str, severity: str) -> float:
    """Return the calibrated default slider position (0..100) for `(case_key, problem_key, severity)`."""
    prof = CASE_PROFILES.get(case_key, CASE_PROFILES["general"])
    sev_k = _effective_severity_key(problem_key, severity)
    rec = prof["severities"][sev_k]
    max_d = max(1e-4, float(rec["max_detail_scale"]))
    pct = 100.0 * float(rec["detail_scale"]) / max_d
    return float(max(0.0, min(100.0, round(pct / 5.0) * 5.0)))


def resolve_simple_controls(
    case_key: str,
    problem_key: str,
    severity: str,
    detail_pct: Optional[float] = None,
    strength_pct: float = 100.0,
    exposure: float = 0.0,
    warmth: float = 0.0,
    fast_mode: bool = False,
    has_feature_corrector: bool = True,
    input_max_side: Optional[int] = None,
) -> Dict[str, Any]:
    """Resolve simplified user controls into exact capped `ControllableInferencer.restore()` parameters."""
    ck = case_key if case_key in CASE_PROFILES else "general"
    pk = problem_key if problem_key in PROBLEM_RECIPES else "auto_clean"
    prof = CASE_PROFILES[ck]
    prob = PROBLEM_RECIPES[pk]
    sev_k = _effective_severity_key(pk, severity)
    rec = prof["severities"][sev_k]

    upscale = int(prob["upscale"])
    strength_scale = max(0.0, min(1.0, float(strength_pct) / 100.0))
    exp_v = max(-1.0, min(1.0, float(exposure or 0.0)))
    warm_v = max(-1.0, min(1.0, float(warmth or 0.0)))

    u_map = prob["unsigned"]
    sliders_7 = [
        round(float(u_map["denoise"]) * strength_scale, 3),
        round(float(u_map["deartifact"]) * strength_scale, 3),
        round(float(u_map["deblur_motion"]) * strength_scale, 3),
        round(float(u_map["super_resolution"]) * strength_scale, 3),
        round(float(u_map["dehaze"]) * strength_scale, 3),
        round(exp_v, 3),
        round(warm_v, 3),
    ]
    axis_names = ("denoise", "deartifact", "deblur_motion", "super_resolution", "dehaze", "exposure", "warmth")
    action_spec = ",".join(f"{name}={val:.3f}" for name, val in zip(axis_names, sliders_7))

    max_detail = float(rec["max_detail_scale"])
    if detail_pct is None:
        eff_detail = float(rec["detail_scale"])
    else:
        frac = max(0.0, min(1.0, float(detail_pct) / 100.0))
        eff_detail = round(frac * max_detail, 3)

    is_tone_only = pk == "tone_only"
    if is_tone_only or bool(fast_mode):
        ss_scale = 1.0
        pre_denoise = False
        use_s2 = False
        steps = 1
        step_mode = "legacy"
        skip_preserve = 0.0 if is_tone_only else float(rec["skip_preserve"])
        unsharp = 0.0 if is_tone_only else float(rec["unsharp_amount"])
        if is_tone_only:
            eff_detail = 0.0
    else:
        ss_scale = 1.0 if (upscale > 1 or pk == "motion_deblur") else float(rec["supersample_scale"])
        if input_max_side is not None and int(input_max_side) > 0 and ss_scale > 1.01:
            max_ss = 1536.0 / float(input_max_side)
            if max_ss < 1.2:
                ss_scale = 1.0
            else:
                ss_scale = round(min(ss_scale, max_ss), 2)
        pre_denoise = bool(rec["pre_denoise_1x"]) and (ss_scale > 1.01) and (sliders_7[0] >= 0.25)
        steps = 2 if (pk == "motion_deblur" and sev_k == "heavy") else int(rec["steps"])
        step_mode = "latent_two_step" if (pk == "motion_deblur" and sev_k == "heavy") else str(rec["step_mode"])
        skip_preserve = float(rec["skip_preserve"])
        unsharp = float(rec["unsharp_amount"])
        det_ratio = (eff_detail / max(1e-4, max_detail)) if max_detail > 0 else 0.0
        use_s2 = bool(
            prof["allow_stage2"]
            and rec["stage2"]
            and has_feature_corrector
            and upscale == 1
            and det_ratio >= 0.65
        )

    s2_strength = min(float(prof["max_stage2_strength"]), float(rec["s2_strength"])) if use_s2 else 0.0
    s2_lock = float(rec["s2_lock"]) if use_s2 else 0.75
    s2_corr = 0.85 if use_s2 else 0.0
    s2_skip = 0.35 if use_s2 else 0.0

    tags: List[str] = []
    if upscale > 1:
        tags.append(f"{upscale}× Upscale")
    elif ss_scale > 1.01:
        tags.append(f"{ss_scale:.1f}× Supersample")
    else:
        tags.append("1× Fast" if fast_mode else "1× Native")
    tags.append(f"detail={eff_detail:.2f} (cap {max_detail:.2f})")
    if pre_denoise:
        tags.append("1× Pre-Denoise")
    if skip_preserve > 1e-4:
        tags.append(f"skipKeep={skip_preserve:.2f}")
    if unsharp > 1e-4:
        tags.append(f"unsharp={unsharp:.2f}")
    if steps > 1:
        tags.append(f"{steps}-step {step_mode}")
    if use_s2:
        tags.append(f"Stage-2 s={s2_strength:.2f} (DDIM, skip={s2_skip:.2f}, lock={s2_lock:.2f})")
    else:
        tags.append("Stage-2 OFF" if prof["allow_stage2"] else "Stage-2 LOCKED OFF")

    summary_md = f"**Calibrated Profile:** `{' · '.join(tags)}`\n\n*{prof['note']}*"

    return {
        "case_key": ck,
        "problem_key": pk,
        "severity": sev_k,
        "action_spec": action_spec,
        "sliders_7": sliders_7,
        "detail_scale": eff_detail,
        "upscale": upscale,
        "supersample_scale": ss_scale,
        "supersample_2x": bool(ss_scale >= 1.99),
        "skip_preserve": skip_preserve,
        "unsharp_amount": unsharp,
        "steps": steps,
        "step_mode": step_mode,
        "pre_denoise_1x": pre_denoise,
        "gen_refine_strength": s2_strength,
        "gen_structure_lock": s2_lock,
        "gen_refine_steps": 1,
        "gen_corrector_strength": s2_corr,
        "gen_sampler": "ddim",
        "gen_skip_vae_strength": s2_skip,
        "gen_skip_vae_edge_mask": True,
        "safe_caps": {
            "max_detail_scale": max_detail,
            "allow_stage2": bool(prof["allow_stage2"]),
            "max_stage2_strength": float(prof["max_stage2_strength"]),
        },
        "case_note": prof["note"],
        "summary_md": summary_md,
    }
