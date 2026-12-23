"""Stage and deploy a lean Hugging Face Spaces (ZeroGPU / CPU / GPU) demo bundle.

Pure-Python (does not require PyTorch locally). Copies ONLY the minimal runtime files
needed by `app.py` (excluding `docs/`, `train*.py`, `evaluate_*.py`, `_temp/`, etc.),
generates a ZeroGPU-safe `requirements.txt` and Space `README.md` YAML header, and
optionally creates/updates the Space directly on Hugging Face Hub (`--push`).

Examples:
    # 1. Dry-run: build & inspect the clean Space folder locally
    python deploy_hf_space.py \\
        --hf-repo-id your-username/controllable-image-restoration-v7 \\
        --staging-dir ./_hf_space_staging

    # 2. Push directly to Hugging Face Spaces (requires HF_TOKEN env var or `hf auth login`)
    python deploy_hf_space.py \\
        --space-id your-username/controllable-image-restoration \\
        --hf-repo-id your-username/controllable-image-restoration-v7 \\
        --hardware zerogpu \\
        --push
"""

import argparse
import os
from pathlib import Path
import shutil
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent

SPACE_RUNTIME_FILES: List[str] = [
    "app.py",
    "config.py",
    "inference.py",
    "models/__init__.py",
    "models/action_overlay.py",
    "models/controllable_restorer.py",
    "models/feature_corrector.py",
    "models/generative_refiner.py",
    "models/lora_layers.py",
    "models/semantic_encoder.py",
    "models/skip_vae.py",
    "data/__init__.py",
    "data/selective_dataset.py",
    "utils/__init__.py",
    "utils/calibration_profiles.py",
    "utils/image_benchmark.py",
    "utils/semantic_mask.py",
    "utils/xla_utils.py",
]

SPACE_BASE_REQUIREMENTS: List[str] = [
    "diffusers>=0.30.0",
    "transformers>=4.46.0",
    "accelerate>=0.33.0",
    "safetensors>=0.4.3",
    "huggingface_hub>=0.24.0",
    "numpy>=1.24.0",
    "opencv-python-headless>=4.8.0",
    "Pillow>=10.0.0",
]


def build_space_requirements(hardware: str = "zerogpu") -> str:
    """Return Space `requirements.txt` (omits `torch` on ZeroGPU to avoid CUDA mismatch errors)."""
    lines: List[str] = []
    if hardware != "zerogpu":
        lines.append("torch>=2.1.0")
    lines.extend(SPACE_BASE_REQUIREMENTS)
    return "\n".join(lines) + "\n"


def build_space_readme(
    title: str = "Controllable Image Restoration (V8-Turbo CFW)",
    sdk_version: str = "5.23.1",
    hardware: str = "zerogpu",
    hf_repo_id: Optional[str] = None,
) -> str:
    hw_line = "hardware: zerogpu\n" if hardware == "zerogpu" else f"suggested_hardware: {hardware}\n"
    repo_note = (
        f"Checkpoints are auto-downloaded from [`{hf_repo_id}`](https://huggingface.co/{hf_repo_id})."
        if hf_repo_id
        else "Set `HF_REPO_ID=<your-username>/<model-repo>` in Space Settings → Variables to load trained weights."
    )
    return f"""---
title: {title}
emoji: ✨
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: {sdk_version}
python_version: 3.10
app_file: app.py
{hw_line}short_description: 1-step 7-control image restoration, SR & 1-click masks
pinned: false
---

# {title}

Interactive live demo for **Controllable Pretrained Image Restoration (V8-Turbo — 4-Scale Discrepancy CFW + 5-Expert LoRA-MoE)**:
- **5 orthogonal `[0, 1]` artifact sliders:** `denoise`, `deartifact`, `deblur_motion`, `super_resolution`, `dehaze`
- **2 directional `[-1, +1]` radiometric sliders:** `exposure` and `warmth`
- **4-Scale Discrepancy-Gated CFW (`1x`..`1/8x`)**, **Continuous Crisp Detail dial (`detail_scale`)**, and **2× / 4× Super-Resolution**
- **30 ms 1-click DINOv2-Reg semantic object masking** for independent foreground vs. background control

{repo_note}

- **Interactive Paper-Style Explainer:** [yosftag1.github.io/Controllable_Image_Restoration](https://yosftag1.github.io/Controllable_Image_Restoration/)
- **Source Code:** [github.com/yosftag1/Controllable_Image_Restoration](https://github.com/yosftag1/Controllable_Image_Restoration)
"""


def stage_space_bundle(
    staging_dir: Path,
    hardware: str = "zerogpu",
    sdk_version: str = "5.23.1",
    hf_repo_id: Optional[str] = None,
    title: str = "Controllable Image Restoration (V8-Turbo CFW)",
    source_root: Path = PROJECT_ROOT,
) -> Dict[str, object]:
    """Assemble a clean, self-contained Hugging Face Space directory."""
    staging_dir = Path(staging_dir).resolve()
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    copied_files: List[str] = []
    for rel in SPACE_RUNTIME_FILES:
        src = source_root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Required runtime file missing: {src}")
        dst = staging_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied_files.append(rel)

    examples_src = source_root / "assets" / "examples"
    example_count = 0
    if examples_src.is_dir():
        examples_dst = staging_dir / "assets" / "examples"
        examples_dst.mkdir(parents=True, exist_ok=True)
        for p in sorted(examples_src.iterdir()):
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                shutil.copy2(p, examples_dst / p.name)
                copied_files.append(f"assets/examples/{p.name}")
                example_count += 1

    (staging_dir / "requirements.txt").write_text(build_space_requirements(hardware), encoding="utf-8")
    (staging_dir / "README.md").write_text(
        build_space_readme(title=title, sdk_version=sdk_version, hardware=hardware, hf_repo_id=hf_repo_id),
        encoding="utf-8",
    )
    copied_files.extend(["requirements.txt", "README.md"])

    total_bytes = sum(p.stat().st_size for p in staging_dir.rglob("*") if p.is_file())
    return {
        "staging_dir": str(staging_dir),
        "file_count": len(copied_files),
        "example_count": example_count,
        "total_bytes": total_bytes,
        "files": copied_files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage & deploy Hugging Face Spaces demo bundle")
    parser.add_argument(
        "--hf-repo-id",
        type=str,
        default=None,
        help="HF Model Repo ID containing model_best.pt & feature_corrector_best.pt",
    )
    parser.add_argument(
        "--space-id",
        type=str,
        default=None,
        help="Target HF Space ID (e.g. 'username/controllable-image-restoration')",
    )
    parser.add_argument(
        "--hardware",
        type=str,
        choices=["zerogpu", "cpu-basic", "t4-small", "a10g-small"],
        default="zerogpu",
        help="Target Hugging Face Spaces hardware tier (default: zerogpu)",
    )
    parser.add_argument("--sdk-version", type=str, default="5.23.1", help="Gradio SDK version for Space README")
    parser.add_argument("--title", type=str, default="Controllable Image Restoration (V8-Turbo CFW)")
    parser.add_argument("--staging-dir", type=str, default="./_hf_space_staging", help="Local bundle staging directory")
    parser.add_argument("--push", action="store_true", help="Create/update the Space on Hugging Face Hub")
    parser.add_argument("--private", action="store_true", help="Create Space as private when using --push")
    args = parser.parse_args()

    if args.push and not args.space_id:
        raise SystemExit("Error: --space-id is required when --push is set.")
    if args.push and not args.hf_repo_id:
        raise SystemExit("Error: --hf-repo-id is required when --push is set.")

    summary = stage_space_bundle(
        staging_dir=Path(args.staging_dir),
        hardware=args.hardware,
        sdk_version=args.sdk_version,
        hf_repo_id=args.hf_repo_id,
        title=args.title,
    )
    mb = float(summary["total_bytes"]) / (1024.0 * 1024.0)
    print(
        f"[Space] Staged {summary['file_count']} files ({summary['example_count']} demo examples, "
        f"{mb:.2f} MB) in {summary['staging_dir']}"
    )

    if args.push:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN") or None
        api = HfApi(token=token)
        api.create_repo(
            repo_id=args.space_id,
            repo_type="space",
            space_sdk="gradio",
            space_hardware=args.hardware,
            private=bool(args.private),
            exist_ok=True,
        )
        api.add_space_variable(repo_id=args.space_id, key="HF_REPO_ID", value=args.hf_repo_id)
        print(f"[Space] Set Space variable HF_REPO_ID={args.hf_repo_id}")
        print(f"[Space] Uploading bundle -> https://huggingface.co/spaces/{args.space_id} ...")
        api.upload_folder(
            folder_path=str(summary["staging_dir"]),
            repo_id=args.space_id,
            repo_type="space",
            delete_patterns=["*"],
            commit_message=f"Deploy Controllable Image Restoration V7 demo ({args.hardware})",
        )
        print(f"[Space] Live Space URL: https://huggingface.co/spaces/{args.space_id}")


if __name__ == "__main__":
    main()
