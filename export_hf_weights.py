"""Export lean weights-only FP16 checkpoints for Hugging Face Hub & Spaces ZeroGPU.

Strips AdamW optimizer, scheduler, and discriminator training state from `model_best.pt`
(~820 MB -> ~130 MB) and optional `feature_corrector_best.pt` (~48 MB -> ~6 MB), validates
tensor finiteness, generates a Hugging Face Model Card (`README.md`), and optionally pushes
directly to a Hugging Face Model Repo (`--push-to-hub`).

Example (run on Kaggle where your training checkpoints live):
    python export_hf_weights.py \\
        --model /kaggle/input/<your-ckpt>/model_best.pt \\
        --feature-corrector /kaggle/input/<your-fc>/feature_corrector_best.pt \\
        --output-dir ./hf_export \\
        --push-to-hub your-username/controllable-image-restoration-v7
"""

import argparse
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch


def _load_ckpt_cpu(path: Path) -> dict:
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def _convert_state_dict(state: Dict[str, torch.Tensor], use_fp16: bool) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if not isinstance(v, torch.Tensor):
            continue
        t = v.detach().cpu()
        if t.is_floating_point():
            if not torch.isfinite(t).all():
                raise ValueError(f"Non-finite values detected in tensor '{k}' during export!")
            if use_fp16:
                t = t.to(torch.float16)
        out[k] = t.contiguous()
    return out


def _fmt_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024.0 * 1024.0):.2f} MB"


def export_stage1_checkpoint(
    src_path: Path,
    dst_path: Path,
    use_fp16: bool = True,
) -> Tuple[int, int, dict]:
    """Export weights-only Stage-1 adapter checkpoint (`model_best.pt`)."""
    raw_bytes = src_path.stat().st_size
    ckpt = _load_ckpt_cpu(src_path)
    raw_state = ckpt.get("trainable_state_dict") or ckpt.get("model_state_dict")
    if not isinstance(raw_state, dict) or not raw_state:
        raise ValueError(f"No 'trainable_state_dict' or 'model_state_dict' found in {src_path}")

    clean_state = _convert_state_dict(raw_state, use_fp16=use_fp16)
    payload = {
        "trainable_state_dict": clean_state,
        "model_config": ckpt.get("model_config", {}),
        "stage": ckpt.get("stage"),
        "epoch": ckpt.get("epoch"),
        "best_psnr": ckpt.get("best_psnr"),
        "best_val_lpips": ckpt.get("best_val_lpips"),
        "weights_only_export": True,
        "export_dtype": "fp16" if use_fp16 else "fp32",
    }
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(dst_path))
    out_bytes = dst_path.stat().st_size
    meta = {
        "tensors": len(clean_state),
        "params": sum(int(t.numel()) for t in clean_state.values()),
        "stage": payload["stage"],
        "epoch": payload["epoch"],
        "best_psnr": payload["best_psnr"],
    }
    return raw_bytes, out_bytes, meta


def export_feature_corrector_checkpoint(
    src_path: Path,
    dst_path: Path,
    use_fp16: bool = True,
) -> Tuple[int, int, dict]:
    """Export weights-only Stage-2 UNetFeatureCorrector checkpoint (`feature_corrector_best.pt`)."""
    raw_bytes = src_path.stat().st_size
    ckpt = _load_ckpt_cpu(src_path)
    cfg = ckpt.get("corrector_config")
    if not isinstance(cfg, dict) or "layer_channels" not in cfg:
        raise ValueError(f"Missing 'corrector_config' in feature corrector checkpoint: {src_path}")
    raw_state = ckpt.get("state_dict")
    if not isinstance(raw_state, dict) or not raw_state:
        raise ValueError(f"Missing 'state_dict' in feature corrector checkpoint: {src_path}")

    clean_state = _convert_state_dict(raw_state, use_fp16=use_fp16)
    payload = {
        "corrector_config": cfg,
        "state_dict": clean_state,
        "epoch": ckpt.get("epoch"),
        "best_lpips": ckpt.get("best_lpips"),
        "weights_only_export": True,
        "export_dtype": "fp16" if use_fp16 else "fp32",
    }
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(dst_path))
    out_bytes = dst_path.stat().st_size
    meta = {
        "tensors": len(clean_state),
        "params": sum(int(t.numel()) for t in clean_state.values()),
        "blocks": sorted(cfg["layer_channels"].keys()),
        "epoch": payload["epoch"],
    }
    return raw_bytes, out_bytes, meta


def render_model_card(
    repo_id: Optional[str],
    dtype_str: str,
    s1_bytes: int,
    s1_meta: dict,
    fc_bytes: Optional[int] = None,
    fc_meta: Optional[dict] = None,
) -> str:
    title = repo_id or "Controllable Image Restoration (V8-Turbo — 4-Scale CFW)"
    fc_row = (
        f"| `feature_corrector_best.pt` | Stage-2 `UNetFeatureCorrector` (`{', '.join(fc_meta['blocks'])}`) | "
        f"`{fc_meta['params'] / 1e6:.2f}M` | `{dtype_str}` | `{_fmt_mb(fc_bytes)}` |\n"
        if (fc_bytes is not None and fc_meta is not None)
        else ""
    )
    return f"""---
license: mit
tags:
  - image-restoration
  - super-resolution
  - deblurring
  - denoising
  - sd-turbo
  - dinov2
  - lora
library_name: diffusers
---

# {title}

Weights-only inference adapters for **Controllable Pretrained Image Restoration (V8-Turbo — 4-Scale Discrepancy CFW + 5-Expert LoRA-MoE)**:
an orthogonal, spatially controllable 1-step diffusion restoration framework built on frozen
`facebook/dinov2-with-registers-base` and signal-matched residual `stabilityai/sd-turbo` (`t = 249`, with `499 -> 249` 2-step motion unroll).

- **Code & Training Scripts:** [GitHub Repository](https://github.com/yosftag1/Controllable_Image_Restoration)
- **Interactive Paper-Style Explainer & Benchmarks:** [yosftag1.github.io/Controllable_Image_Restoration](https://yosftag1.github.io/Controllable_Image_Restoration/)

## Exported Weights

| File | Component | Parameters | Dtype | Size |
| :--- | :--- | :---: | :---: | :---: |
| `model_best.pt` | Stage-1 Routed LoRA-MoE + Action Overlay + SkipVAE Bridges + Tone Head | `{s1_meta['params'] / 1e6:.2f}M` | `{dtype_str}` | `{_fmt_mb(s1_bytes)}` |
{fc_row}
## Usage with Gradio Studio / Hugging Face Spaces

```bash
git clone https://github.com/yosftag1/Controllable_Image_Restoration.git
cd Controllable_Image_Restoration
pip install -r requirements.txt

python app.py --hf-repo {repo_id or "<your-username>/<your-model-repo>"}
```
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Export lean weights-only FP16 checkpoints for Hugging Face Hub")
    parser.add_argument("--model", type=str, required=True, help="Path to Stage-1 training checkpoint (model_best.pt)")
    parser.add_argument(
        "--feature-corrector",
        type=str,
        default=None,
        help="Optional path to Stage-2 feature_corrector_best.pt",
    )
    parser.add_argument("--output-dir", type=str, default="./hf_export", help="Directory to write exported files")
    parser.add_argument("--fp32", action="store_true", help="Keep weights in FP32 instead of FP16")
    parser.add_argument(
        "--push-to-hub",
        type=str,
        default=None,
        help="Optional HF Model Repo ID (e.g. 'username/controllable-image-restoration-v7') to upload immediately",
    )
    parser.add_argument("--private", action="store_true", help="Create private HF Model Repo when using --push-to-hub")
    args = parser.parse_args()

    use_fp16 = not bool(args.fp32)
    dtype_str = "fp16" if use_fp16 else "fp32"
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    src_model = Path(args.model)
    if not src_model.is_file():
        raise FileNotFoundError(f"Stage-1 checkpoint not found: {src_model}")

    dst_model = out_dir / "model_best.pt"
    s1_raw, s1_out, s1_meta = export_stage1_checkpoint(src_model, dst_model, use_fp16=use_fp16)
    ratio1 = s1_raw / max(1, s1_out)
    print(
        f"[Export] model_best.pt: {_fmt_mb(s1_raw)} -> {_fmt_mb(s1_out)} ({ratio1:.1f}x smaller, "
        f"{s1_meta['params'] / 1e6:.2f}M params, {dtype_str})"
    )

    fc_out: Optional[int] = None
    fc_meta: Optional[dict] = None
    if args.feature_corrector:
        src_fc = Path(args.feature_corrector)
        if not src_fc.is_file():
            raise FileNotFoundError(f"Feature corrector checkpoint not found: {src_fc}")
        dst_fc = out_dir / "feature_corrector_best.pt"
        fc_raw, fc_out, fc_meta = export_feature_corrector_checkpoint(src_fc, dst_fc, use_fp16=use_fp16)
        ratio2 = fc_raw / max(1, fc_out)
        print(
            f"[Export] feature_corrector_best.pt: {_fmt_mb(fc_raw)} -> {_fmt_mb(fc_out)} ({ratio2:.1f}x smaller, "
            f"{fc_meta['params'] / 1e6:.2f}M params, {dtype_str})"
        )

    card_path = out_dir / "README.md"
    card_path.write_text(
        render_model_card(
            repo_id=args.push_to_hub,
            dtype_str=dtype_str,
            s1_bytes=s1_out,
            s1_meta=s1_meta,
            fc_bytes=fc_out,
            fc_meta=fc_meta,
        ),
        encoding="utf-8",
    )
    print(f"[Export] Wrote model card -> {card_path}")

    if args.push_to_hub:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN") or None
        api = HfApi(token=token)
        api.create_repo(
            repo_id=args.push_to_hub,
            repo_type="model",
            private=bool(args.private),
            exist_ok=True,
        )
        print(f"[HF Hub] Uploading {out_dir} -> https://huggingface.co/{args.push_to_hub} ...")
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.push_to_hub,
            repo_type="model",
            commit_message=f"Upload weights-only {dtype_str} inference checkpoints",
        )
        print(f"[HF Hub] Done! Model repo: https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
