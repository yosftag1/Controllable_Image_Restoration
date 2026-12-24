# Controllable Diffusion Image Restoration

**Efficient, Grounded Use of Pretrained Generative Models for Image-to-Image Tasks**

[**Project Page (Full Report & Interactive Comparisons)**](https://yosftag1.github.io/Controllable_Image_Restoration/) ·
[**Live Demo (HF Spaces)**](https://huggingface.co/spaces/yosftag/controllable-image-restoration) ·
[**Weights (HF Hub)**](https://huggingface.co/yosftag/controllable-image-restoration-v7)

---
This is an exploration of how to efficiently utilize pretrained generative models for grounded image-to-image tasks, with controllable image restoration serving as the case study. To this end, I adapted a frozen **SD-Turbo** and **DINOv2** with lightweight LoRA adapters for controllable restoration across **denoising**, **removing compression artifacts**, **removing motion blur**, **super-resolution (2×/4×)**, **dehazing**, **exposure**, **warmth/temperature**, and a continuous **detail** dial.

For a full write-up on the architecture details, examples, benchmarks, and discussion/limitatiosn, please see the [**Project Page**](https://yosftag1.github.io/Controllable_Image_Restoration/).

---

## Visual Examples

| Input | Output |
| :---: | :---: |
| <img src="docs/assets/showcase/final/night_bridge_denoise/input.webp" width="420" alt="High-ISO night skyline input" /> | <img src="docs/assets/showcase/final/night_bridge_denoise/calibrated.webp" width="420" alt="Restored night skyline" /> |
| *High-ISO Night Noise* | *Denoised (1024px)* |
| <img src="docs/assets/showcase/calibrated/monkey_pair/input.webp" width="420" alt="Degraded snow monkey pair" /> | <img src="docs/assets/showcase/calibrated/monkey_pair/r5_ss20_d075.webp" width="420" alt="Restored snow monkey pair" /> |
| *Noise + JPEG + Softness* | *Compound Restoration (2× SS)* |
| <img src="docs/assets/showcase/final/sakura_sr2x/input_bicubic.webp" width="420" alt="Sakura 2x bicubic" /> | <img src="docs/assets/showcase/final/sakura_sr2x/calibrated_2x.webp" width="420" alt="Sakura 2x super-resolution" /> |
| *2× Bicubic* | *2× Super-Resolution (1024px)* |
| <img src="docs/assets/showcase/final/sunset_lake_dehaze/input.webp" width="420" alt="Dense haze lake input" /> | <img src="docs/assets/showcase/final/sunset_lake_dehaze/stage1_d100.webp" width="420" alt="Dehazed lake output" /> |
| *Dense Haze* | *Dehaze (+13.42 dB)* |
| <img src="docs/assets/showcase/calibrated/seattle_bookshop/input.webp" width="420" alt="Degraded bookshop signage" /> | <img src="docs/assets/showcase/calibrated/seattle_bookshop/r4_ss20_d050.webp" width="420" alt="Restored bookshop signage" /> |
| *Degraded Text* | *Text-Safe 2× Supersampling* |
| <img src="docs/assets/showcase/final/night_milky_way_denoise/input.webp" width="420" alt="Noisy starry night" /> | <img src="docs/assets/showcase/final/night_milky_way_denoise/calibrated.webp" width="420" alt="Denoised Milky Way" /> |
| *Starry Night Noise* | *Denoised (Stars Preserved)* |
| <img src="docs/assets/showcase/final/kingfisher_torture/input.webp" width="420" alt="Compound degraded kingfisher" /> | <img src="docs/assets/showcase/final/kingfisher_torture/calibrated.webp" width="420" alt="Restored kingfisher" /> |
| *Low-Res + JPEG + Noise + Color Cast* | *Compound Restoration (1024px)* |

---

## Quick Start

```bash
pip install -r requirements.txt
```

**Gradio UI** *(auto-downloads weights from Hugging Face Hub)*:
```bash
pip install -q gradio
python app.py
```

**CLI Inference:**
```bash
python inference.py --model checkpoints/model_best.pt --image photo.jpg \
  --action "denoise=1.0,super_resolution=1.0" --upscale 2 --detail-scale 0.75
```

**Training:**
```bash
python train.py --patch-size 384 --batch-size 4 --grad-accum 2 \
  --train-root /path/to/df2k_ost/train --val-root /path/to/DIV2K_valid \
  --paired-motion-root /path/to/deblur_datasets
```

# Optional Stage-2 Feature Corrector (up_1 + up_2, ~3.2M params)
python train_feature_corrector.py \
  --model checkpoints/model_best.pt \
  --train-root /path/to/df2k_ost/train

Additional scripts are also included for running multi-dataset benchmarks (`evaluate_comprehensive.py`), exporting showcase galleries (`export_showcase.py`), and profiling latency/VRAM (`profile_model.py`).
