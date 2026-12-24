# Controllable Diffusion Image Restoration

**Efficient, Grounded Use of Pretrained Generative Models for Image-to-Image Tasks**

[**Project Page (Interactive Comparisons)**](https://yosftag1.github.io/Controllable_Image_Restoration/) ·
[**Live Demo (HF Spaces)**](https://huggingface.co/spaces/yosftag/controllable-image-restoration) ·
[**Weights (HF Hub)**](https://huggingface.co/yosftag/controllable-image-restoration-v7)

---

## Visual Examples

| Degraded Input | Restored Output |
| :---: | :---: |
| <img src="docs/assets/showcase/final/night_bridge_denoise/input.webp" width="420" alt="High-ISO night skyline input" /> | <img src="docs/assets/showcase/final/night_bridge_denoise/calibrated.webp" width="420" alt="Restored night skyline output" /> |
| *High-ISO Night Noise* | *Denoised (23.10 → 27.87 dB, LPIPS 0.676 → 0.318)* |
| <img src="docs/assets/showcase/calibrated/monkey_pair/input.webp" width="420" alt="Noisy and compressed snow monkey pair" /> | <img src="docs/assets/showcase/calibrated/monkey_pair/r5_ss20_d075.webp" width="420" alt="Restored snow monkey pair" /> |
| *Compound Noise + JPEG + Softness* | *Restored (2× Internal Supersampling, d=0.75)* |
| <img src="docs/assets/showcase/final/sakura_sr2x/input_bicubic.webp" width="420" alt="Sakura 2x bicubic input" /> | <img src="docs/assets/showcase/final/sakura_sr2x/calibrated_2x.webp" width="420" alt="Sakura 2x super-resolution output" /> |
| *2× Bicubic* | *2× Super-Resolution (1024px)* |

See the [**Project Page**](https://yosftag1.github.io/Controllable_Image_Restoration/) for interactive drag sliders, continuous intensity controls, selective orthogonality demos, ablations, and full benchmarks.

---

## Overview

Instead of training a full restoration network from scratch, this project adapts frozen **SD-Turbo** and **DINOv2** using small trainable adapters (**6.4% of total parameters**, **136 MB** FP16 checkpoint):

- **Hybrid Shared + Specialist LoRA Experts:** Shared base LoRA paired with slider-routed specialists (`motion_deconv`, `sr_detail`, `clean_atmos`) and lightweight 1×1 per-block feature modulation.
- **Action-Gated Skip-VAE:** Passes crisp input details around the 8× VAE bottleneck for denoising and tone edits, while suppressing blurry/hazy encoder skips for motion deblurring, super-resolution, and dehazing.
- **Optional Stage-2 Feature Corrector:** A lightweight 3.2M-parameter spatial residual module on UNet decoder blocks `up_1` and `up_2` for extra micro-texture on organic scenes when desired.
- **Fast, Bounded Inference:** **744 ms** at 512×512 on a single Tesla T4, scaling to 1080p at a flat **~5.2 GB VRAM** via overlapping 512×512 tiles blended with whole-image DINOv2 context.

### Controls

| Control | Range | Effect (`0.0` = untouched) |
| :--- | :---: | :--- |
| `denoise` | `[0, 1]` | Remove sensor & high-ISO noise |
| `deartifact` | `[0, 1]` | Remove JPEG blocks, ringing & banding |
| `deblur_motion` | `[0, 1]` | Reduce camera shake & motion blur |
| `super_resolution` | `[0, 1]` | Recover sharpness & upscale 2× / 4× |
| `dehaze` | `[0, 1]` | Clear atmospheric fog & haze |
| `exposure` | `[-1, +1]` | Darken highlights (−) or lift shadows (+) |
| `warmth` | `[-1, +1]` | Cool yellow cast (−) or warm blue cast (+) |
| `detail_scale` | `[0, 1]` | Blend strict fidelity (`0.0`) to sharper detail (`1.0`) |

---

## Quick Start

### Install
```bash
pip install -r requirements.txt
python tests/smoke_test.py
```

### Launch the Gradio UI
Weights download automatically from Hugging Face Hub if `--model` is omitted:
```bash
pip install -q gradio
python app.py
```

### CLI Inference
```bash
# 2x Super-Resolution + JPEG cleanup
python inference.py \
  --model checkpoints/model_best.pt \
  --image photo.jpg \
  --action "super_resolution=1.0,deartifact=0.6" \
  --upscale 2 --detail-scale 0.75

# Selective fix: denoise + lift shadows, keep motion blur untouched
python inference.py \
  --model checkpoints/model_best.pt \
  --image night_shot.jpg \
  --action "denoise=1.0,exposure=0.65,deblur_motion=0.0"
```

### Training & Evaluation
```bash
# Phased Stage-1 training (Phase A fidelity -> Phase B detail)
python train.py --patch-size 384 --batch-size 4 --grad-accum 2 \
  --train-root /path/to/df2k_ost/train \
  --val-root /path/to/DIV2K_valid \
  --paired-motion-root /path/to/deblur_datasets

# Optional Stage-2 Feature Corrector (up_1 + up_2, ~3.2M params)
python train_feature_corrector.py \
  --model checkpoints/model_best.pt \
  --train-root /path/to/df2k_ost/train

# Deploy the Gradio demo to Hugging Face Spaces (ZeroGPU)
python deploy_hf_space.py \
  --space-id yosftag/controllable-image-restoration \
  --hf-repo-id yosftag/controllable-image-restoration-v7 \
  --hardware zerogpu --push
```
