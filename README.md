# Controllable Pretrained Image Restoration (V7 — SD-Turbo Crisp 7-Control)

> **Interactive Paper-Style Explainer (GitHub Pages):** [yosftag1.github.io/Controllable_Image_Restoration](https://yosftag1.github.io/Controllable_Image_Restoration/) (source in [`docs/index.html`](docs/index.html)) — before/after drag sliders, continuous intensity scrubbers, 1-click DINOv2 mask demos, benchmarks, and Tesla T4 profiling.

An **orthogonal, spatially controllable image restoration & super-resolution framework** built on **Frozen DINOv2-with-Registers** (`facebook/dinov2-with-registers-base`) and **1-Step ADD-Distilled SD-Turbo** (`stabilityai/sd-turbo`, `t = 499`), with **Routed Specialist LoRA-MoE** and **Stage-2 Detail-Gated VAE Decoder LoRA**.

All control resides in a **7-Channel Spatial Control Overlay** $\mathbf{A}(y, x)$, a **Crisp Detail** dial (`detail_scale` $\in [0, 1]$), an optional **2× / 4× Super-Resolution Upscale** (`--upscale 2|4`), and optional full-frame lens distortion correction (`--lens-k1`):

### Control Knobs (Streamlined 7 Core Controls)

| Knob | Range | LoRA Expert | Stage-1 Budget | Meaning |
| :--- | :---: | :---: | :---: | :--- |
| **`denoise`** | `[0.0, 1.0]` | `clean_atmos` | **21%** | `0.0` = keep grain · `1.0` = remove white, demosaiced ISP & post-noise JPEG grain |
| **`deartifact`** | `[0.0, 1.0]` | `clean_atmos` | 10% | `0.0` = keep · `1.0` = remove JPEG blocks, ringing, 4:2:0 subsampling & banding |
| **`deblur_motion`** | `[0.0, 1.0]` | `motion_deconv` | **26%** | `0.0` = keep panning streaks · `1.0` = deconvolve real & curved/noisy camera shake |
| **`super_resolution`** | `[0.0, 1.0]` | `sr_detail` | **25%** | `0.0` = keep original softness · `1.0` = Real-ESRGAN blind SR & crisp detail enhancement |
| **`dehaze`** | `[0.0, 1.0]` | `clean_atmos` | 7% | `0.0` = keep atmospheric mist · `1.0` = clear haze & restore contrast |
| **`exposure`** | `[-1.0, +1.0]` | `1×1` Radiometric | 6% | `-1.0` = darken / recover washout · `0.0` = keep mood lighting · `+1.0` = brighten shadows |
| **`warmth`** | `[-1.0, +1.0]` | `1×1` Radiometric | 5% | `-1.0` = cool / remove warm yellow cast · `0.0` = keep · `+1.0` = warm / remove cold blue cast |
| **`detail_scale`** | `[0.0, 1.0]` | `sem_branch` (UNet + VAE Dec) | Stage 2 (`d=1.0`) | `0.0` = Stage-1 faithful crisp · `1.0` = full Stage-2 photographic micro-detail (0% overshoot) |

---

## Core Architecture (V7)

1. **1-Step ADD-Distilled `SD-Turbo` (`t = 499`) + Routed Specialist LoRA-MoE**:
   - Uses the exact single-step `DDPMScheduler` `pred_original_sample` formulation (`z_in = z_src` at unit variance, $\hat{z}_0 = (z_{\text{src}} - \sqrt{1-\bar{\alpha}_t}\hat{\epsilon})/\sqrt{\bar{\alpha}_t}$ at SD-Turbo's native ADD midpoint `t = 499`).
   - Shared Base LoRA (`lin=16, conv=12`) + 3 additive slider-routed specialists (`motion_deconv r=12`, `sr_detail r=12`, `clean_atmos r=8`) eliminate gradient conflicts between denoising and high-frequency deconvolution/SR.
   - LoRA branches run fused (`FUSED_LORA = True`, set env `LORA_FUSED=0` to fall back) and default training crop is 320 px (pass `--patch-size 384` for the previous size).
2. **Destructive-Skip Shutdown + Detail-Gated VAE Decoder LoRA**:
   - Disables blind unconditioned VAE encoder LoRA (`VAE_ENC_LORA_RANK = 0`).
   - Shuts down blurry/low-res/hazy encoder skips (`90–98%` off) for `deblur_motion`, `super_resolution`, and `dehaze` in **both** Stage 1 and Stage 2 so input blur never bleeds through.
   - Adds a Stage-2 `sem_branch`-only VAE Decoder LoRA (`r = 8`, zero at `detail_scale = 0.0` and zero on `denoise`/tone) for crisp 1–2px micro-edges.
3. **Phased Training (default, `TRAINING_MODE = "phased"`), Real LPIPS & Full-Res U-Net Pixel Discriminator**:
   - **Phase A `fidelity_stage` (epochs `1..PIXEL_STAGE_EPOCHS`):** trains ONLY the fidelity/pixel group at `detail_scale = 0` (no GAN): UNet LoRA-MoE, **learned destructive-skip fade** (`SKIP_FADE_MODE = "learned"`, per decoder level × destructive slider, initialised at the legacy 90/95/98 % shutdown), skip bridges, and a **fidelity VAE-decoder LoRA** (`VAE_DEC_PIX_LORA_RANK = 8`, routed by structural sliders). Text crops (`PHASED_TEXT_SAMPLING`) and 1–2× zoom augmentation (`SCALE_AUG_PROB`) are on. Best checkpoint = `restore_psnr − 4·LPIPS`.
   - **Phase B `detail_stage`:** reloads the best Phase-A weights (`model_best_fidelity.pt`), **freezes them**, and trains ONLY the detail branch (UNet + VAE-decoder `sem_branch`) with `detail_scale ~ {1.0 | U(0.25, 1)}` + GAN. Best checkpoint = lowest LPIPS whose PSNR stays within `PHASE_B_MAX_PSNR_DROP` (1 dB) of Phase A. `detail_scale = 0` is bit-identical to the Phase-A model.
   - **`--training-mode joint`:** previous single-phase mode (shared weights also receive detail/GAN gradients). **`--training-mode staged`:** legacy fixed-`d=1` Stage 2.
4. **Artifact-First, Dataset-Balanced Sampling & Single-to-Compound Curriculum**:
   - Samples by artifact budget first (Big 3 = 72%), then balances across datasets inside each artifact (`DIV2K` 45% / `Flickr2K` 35% / `OST` 20% for clean pool; per-subdataset balanced GoPro/HIDE/RealBlur + synthetic DIV2K for motion blur; `REUSE_PAIRED_CLEAN_FOR_SYNTH = False`).
   - Starts ~84% single-artifact -> ~62% single / 38% compound, boosts `denoise + deblur_motion` with demosaiced & noise-before-JPEG ISP noise, and explicitly trains the `"all"` preset (`16%` on both synthetic and real pairs).

---

## Quick Start

### 1. Install & Run Smoke Tests
```bash
pip install -r requirements.txt
python tests/smoke_test.py
```

### 2. Kaggle 2× T4 Training (Configurable Resolution `--patch-size` & `--grad-accum`)

**Default 384×384 Balanced Pilot Run (`--pilot` — 8 pixel + 4 semantic epochs @ 700 opt steps, eff batch 8):**
```python
%run train.py --pilot \
  --patch-size 384 --batch-size 4 --grad-accum 2 \
  --train-root /kaggle/input/datasets/thaihoa1476050/df2k-ost/train \
  --paired-motion-root /kaggle/input/datasets/jishnuparayilshibu/a-curated-list-of-image-deblurring-datasets \
  --val-root /kaggle/input/datasets/thaihoa1476050/df2k-ost/test/DIV2K_valid
```

**Full Native 512×512 Run (10 pixel + 5 semantic epochs, 2/GPU × 2 grad accum = eff batch 8):**
```python
%run train.py \
  --patch-size 512 --batch-size 4 --grad-accum 2 \
  --train-root /kaggle/input/datasets/thaihoa1476050/df2k-ost/train \
  --paired-motion-root /kaggle/input/datasets/jishnuparayilshibu/a-curated-list-of-image-deblurring-datasets \
  --val-root /kaggle/input/datasets/thaihoa1476050/df2k-ost/test/DIV2K_valid
```
With the default phased mode, `--pixel-epochs` sets the Phase-A length and `--epochs` the total. Phase A → B happens automatically in one run. Watch the `skip_fade(learned) L0[...] L1[...] L2[...]` line after each epoch to see which skips the model re-opens.

**Phase B only, from an existing Phase-A checkpoint:**
```bash
python train.py --resume checkpoints/model_best_fidelity.pt --remaining-pixel-epochs 0 --extra-epochs 4 \
  --train-root ... --val-root ... --paired-motion-root ...
```

**Detail + Text Fine-Tune (resume from `model_best.pt`, ~4 extra epochs):**
```bash
python train.py --resume /kaggle/input/<controllable_resteration_v1>/model_best.pt --finetune-detail \
  --train-root "/kaggle/input/<df2k-ost>/train" --val-root "/kaggle/input/<df2k-ost>/test/DIV2K_valid" \
  --paired-motion-root "/kaggle/input/<dblur>/DBlur" --extra-epochs 4
```
Outputs are written to `checkpoints/finetune_detail/` (with the new `model_best.pt` saved there) and `logs/finetune_detail/` so the resumed checkpoint is not overwritten. Pass `--ft-pixel-lr 0` to freeze the fidelity (`detail_scale=0`) path completely.

**In-Space SD-Turbo Feature Corrector (`up_1 + up_2`, ~3.5M params, ~20–30 min on 1× T4):**
```bash
python train_feature_corrector.py \
  --model /kaggle/input/<your-ckpt>/model_best.pt \
  --train-root "/kaggle/input/<df2k-ost>/train" \
  --epochs 2 --steps-per-epoch 800 --batch-size 4 --grad-accum 2 --patch-size 320
```
Saves `checkpoints/feature_corrector/feature_corrector_best.pt` and preview strips in `outputs/feature_corrector_previews/`. Pass `--feature-corrector checkpoints/feature_corrector/feature_corrector_best.pt` to `inference.py` or `app.py` (auto-loaded by `app.py` if present).

### 3. Controllable Inference, 2×/4× Super-Resolution & Gradio Studio
```bash
# 2x Super-Resolution + DeJPEG with crisp Stage-2 detail + SD-Turbo Generative Refine pass:
python inference.py \
    --model checkpoints/model_best.pt \
    --image lowres_photo.jpg \
    --action "super_resolution=1.0,deartifact=0.6" \
    --upscale 2 \
    --detail-scale 0.80 \
    --gen-refine 0.55 \
    --prompt "marching band playing brass saxophones, crisp faces, red and gold uniforms" \
    --structure-lock 0.55

# Night Handheld Shot: Denoise + brighten shadows (+0.65), KEEP motion blur untouched!
python inference.py \
    --model checkpoints/model_best.pt \
    --image night_panning.jpg \
    --action "denoise=1.0,exposure=0.65,motion=0.0" \
    --detail-scale 0.0
```
```python
!pip install -q gradio
%run app.py --model ./checkpoints/model_best.pt
```

### 4. Comprehensive Multi-Dataset Evaluation & Sweet-Spot Discovery
Runs all 6 evaluation suites (`synthetic`, `controllability`, `paired`, `wild`, `sweeps_1d`, `sweeps_2d`) across Stage-1 and Stage-2 presets, outputting `REPORT.md`, `sweet_spot_recommendations.json`, incremental CSVs (`--resume`-safe), Pareto/2D-heatmap plots, and 2.5× zoomed visual contact sheets:
```bash
pip install -q pyiqa  # optional, enables MUSIQ / CLIPIQA / NIQE / DISTS

python evaluate_comprehensive.py \
  --model /kaggle/input/<your-ckpt>/model_best.pt \
  --feature-corrector /kaggle/input/<your-fc>/feature_corrector_best.pt \
  --val-root /kaggle/input/datasets/thaihoa1476050/df2k-ost/test/DIV2K_valid \
  --paired-roots /kaggle/input/datasets/jishnuparayilshibu/a-curated-list-of-image-deblurring-datasets \
  --sweep-tier standard \
  --output-dir ./outputs/comprehensive_eval \
  --resume
```
Pass `--sweep-tier fast` for a ~5–10 min smoke benchmark or `--sweep-tier exhaustive` for all presets + full 2D grids; add `--extra-models ft=/path/to/finetune_detail/model_best.pt` to compare checkpoints head-to-head.

### 5. Exporting a Multi-Scene Web Showcase Gallery (`export_showcase.py`)
Generates clean, un-annotated WebP pairs (for interactive drag sliders on GitHub Pages) plus annotated QA contact sheets, `showcase_manifest.json`, and `GALLERY.md` across diverse scene categories (`landscapes`, `cities`, `people`, `animals`, `nature`, `night`, `text`) and all 10 modalities (`single`, `upscale`, `compound`, `selective`, `sliders`, `detail_scale`, `spatial`, `ablation`, `paired`, `wild`):
```bash
python export_showcase.py \
  --model /kaggle/input/<your-ckpt>/model_best.pt \
  --feature-corrector /kaggle/input/<your-fc>/feature_corrector_best.pt \
  --val-root "/kaggle/input/datasets/thaihoa1476050/df2k-ost/test/DIV2K_valid,/kaggle/input/datasets/thaihoa1476050/df2k-ost/train/OST" \
  --paired-roots "/kaggle/input/datasets/jishnuparayilshibu/a-curated-list-of-image-deblurring-datasets" \
  --scenes-per-category 2 \
  --eval-size 640 \
  --output-dir ./outputs/showcase
```
Add `--scenes-dir /path/to/custom_photos` (optionally organized into `landscapes/`, `cities/`, `people/`, `animals/`, `nature/`, `night/`, `text/`) and `--wild-dir /path/to/wild_photos` to include your own photography.

### 6. Hosting a Free Public Demo on Hugging Face Spaces (ZeroGPU)
`app.py` natively supports **Hugging Face Spaces ZeroGPU** (`import spaces` before PyTorch, CPU-only main-process startup with lazy on-GPU move inside `@spaces.GPU`, public-safe resolution guard, 8 curated 1-click sample photos in `assets/examples/`, and automatic checkpoint download from a Hugging Face Model Repo):

1. **Export & Upload Lean FP16 Checkpoints (~136 MB vs ~868 MB full training state)** — run on Kaggle where your `.pt` checkpoints live:
   ```bash
   export HF_TOKEN="hf_..."   # write token from https://huggingface.co/settings/tokens
   python export_hf_weights.py \
     --model /kaggle/input/<your-ckpt>/model_best.pt \
     --feature-corrector /kaggle/input/<your-fc>/feature_corrector_best.pt \
     --output-dir ./hf_export \
     --push-to-hub <your-username>/controllable-image-restoration-v7
   ```
2. **Stage & Deploy the Lean ZeroGPU Space** — run locally or from Kaggle (automatically uploads only runtime files, generates a ZeroGPU-safe `requirements.txt` & YAML `README.md`, and sets `HF_REPO_ID` on the Space):
   ```bash
   export HF_TOKEN="hf_..."
   python deploy_hf_space.py \
     --space-id <your-username>/controllable-image-restoration \
     --hf-repo-id <your-username>/controllable-image-restoration-v7 \
     --hardware zerogpu \
     --push
   ```
   *(Pass `--hardware cpu-basic` for a free CPU fallback, or omit `--push` to inspect the staged folder in `./_hf_space_staging` first.)*

### 7. Profiling Speed, Peak VRAM, System RAM & Disk Storage (`profile_model.py`)
Measures exact parameter counts (frozen vs trainable), checkpoint & HF cache disk footprint, steady-state & peak GPU VRAM / host RAM, multi-resolution latency (`256px` → `1080p` tiled), mode comparisons, and a Stage-1 internal sub-module latency breakdown (~45–60s on 1× T4):
```bash
python profile_model.py \
  --model /kaggle/input/<your-ckpt>/model_best.pt \
  --feature-corrector /kaggle/input/<your-fc>/feature_corrector_best.pt \
  --output-dir ./outputs/profile
```
Outputs `PROFILE_REPORT.md`, `profile_summary.json`, and `profile_charts.png` (add `--profile-cpu` to also benchmark CPU fallback speed).
