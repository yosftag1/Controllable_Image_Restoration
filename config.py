"""Configuration for Controllable Pretrained Image Restoration (1-Step SD-Turbo + Routed LoRA-MoE)."""


class Config:
    """Crisp 2-stage baseline: 1-Step SD-Turbo (t=499) + Routed Specialist LoRA-MoE + Frozen DINOv2-Reg."""

    PROJECT_NAME = "controllable_image_restoration"
    MODEL_VERSION = "v7_sdturbo_crisp7"

    # -------------------------------------------------------------------------
    # 1. Frozen Pretrained Semantic Vision Encoder (Context, 1-Click Masks & Stage-2 DINOv2 Disc)
    # -------------------------------------------------------------------------
    SEMANTIC_ENCODER_TYPE = "dinov2_reg"
    DINOV2_REG_MODEL_ID = "facebook/dinov2-with-registers-base"
    DINOV2_FALLBACK_MODEL_ID = "facebook/dinov2-with-registers-small"

    # -------------------------------------------------------------------------
    # 2. Pretrained 1-Step Generator Backbone & Routed Specialist LoRA-MoE
    # -------------------------------------------------------------------------
    GENERATOR_BACKBONE = "sd-turbo"

    GENERATOR_REPO_MAP = {
        "sd-turbo": "stabilityai/sd-turbo",
        "sd-2.1-base": "sd2-community/stable-diffusion-2-1-base",
        "sd-1.5": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "bk-sdm-small": "nota-ai/bk-sdm-small",
        "tiny-sd": "segmind/tiny-sd",
        "bk-sdm-tiny": "nota-ai/bk-sdm-tiny",
    }
    GENERATOR_FALLBACK_REPOS = {
        "sd-turbo": [
            "stabilityai/sd-turbo",
            "sd2-community/stable-diffusion-2-1-base",
        ],
        "sd-2.1-base": [
            "sd2-community/stable-diffusion-2-1-base",
            "Manojb/stable-diffusion-2-1-base",
            "stable-diffusion-v1-5/stable-diffusion-v1-5",
        ],
        "sd-1.5": [
            "stable-diffusion-v1-5/stable-diffusion-v1-5",
            "runwayml/stable-diffusion-v1-5",
        ],
    }

    # Shared Base Pixel LoRA + Additive Slider-Routed Specialist Experts (no task interference!)
    FUSED_LORA = True
    UNET_LORA_RANK = 16
    UNET_LORA_ALPHA = 16.0
    UNET_CONV_LORA_RANK = 12
    UNET_CONV_LORA_ALPHA = 12.0
    LORA_EXPERT_SPECS = [
        {"name": "motion_deconv", "sliders": ["deblur_motion"], "rank": 12},
        {"name": "sr_detail", "sliders": ["super_resolution"], "rank": 12},
        {"name": "clean_atmos", "sliders": ["denoise", "deartifact", "dehaze"], "rank": 8},
    ]

    # Stage-2 Semantic-Detail LoRA (spatially routed strictly to DETAIL_ACTION_TYPES — never fires on denoise/tone)
    SEM_DETAIL_LORA_RANK = 16
    SEM_DETAIL_LORA_ALPHA = 16.0
    SEM_DETAIL_CONV_LORA_RANK = 12
    SEM_DETAIL_CONV_LORA_ALPHA = 12.0

    # VAE: Disable blind unconditioned encoder LoRA; use detail-gated Stage-2 Decoder LoRA for crisp 1-2px edges!
    VAE_ENC_LORA_RANK = 0
    VAE_ENC_LORA_ALPHA = 0.0
    VAE_DEC_LORA_RANK = 8
    VAE_DEC_LORA_ALPHA = 8.0
    # Fidelity-path VAE Decoder LoRA (pixel group, active at detail_scale=0, routed by structural sliders).
    # Gives the faithful path its own decoder capacity for crisp 1-2px strokes / text. 0 = legacy (none).
    VAE_DEC_PIX_LORA_RANK = 8
    TONE_HEAD_HIDDEN_DIM = 32

    DEFAULT_POS_PROMPT = (
        "a sharp, high-resolution, crisp natural photograph, fine optical detail, "
        "clean micro-texture, accurate colors, natural contrast"
    )
    DEFAULT_NEG_PROMPT = (
        "blurry, motion blur, low resolution, hazy, washed out, noisy, jpeg artifacts, "
        "smeared, painterly, plastic, wavy fake texture, ringing, oversharpened halos"
    )
    PROMPT_SEQ_LEN = 77

    # Single user-facing Generative Detail dial (`detail_scale` in [0, 1]) — gated to DETAIL_ACTION_TYPES only
    DEFAULT_FIDELITY_SCALE = 1.0
    DEFAULT_DETAIL_SCALE = 0.65
    DEFAULT_GEN_REFINE_STRENGTH = 0.0
    DEFAULT_GEN_REFINE_STEPS = 1
    DEFAULT_GEN_STRUCTURE_LOCK = 0.75
    DEFAULT_GEN_GUIDANCE_SCALE = 0.25
    DEFAULT_GEN_ADAPTIVE_STRENGTH = True
    DEFAULT_GEN_PNP_LOCK = 0.0
    DEFAULT_CORRECTOR_STRENGTH = 0.85
    DEFAULT_GEN_SAMPLER = "ddim"
    DEFAULT_GEN_SKIP_VAE_STRENGTH = 0.35
    DEFAULT_GEN_SKIP_VAE_EDGE_MASK = True

    # Native 1-Step ADD-distilled SD-Turbo midpoint (`t=499`: 1/sqrt_ab=1.90, strong crisp prior, stable FP16)
    DEFAULT_INFERENCE_STEPS = 1
    RESTORATION_TIMESTEPS = (499,)
    INFERENCE_TILE_SIZE = 512
    INFERENCE_TILE_OVERLAP = 96
    INITIAL_VELOCITY_SCALE = 1.0
    # Drop encoder skips on 15% of training steps so UNet `hat_z_0` carries full sharp restoration on its own
    SKIP_DROPOUT_PROB = 0.15
    # Destructive-task encoder-skip fade (deblur_motion / super_resolution / dehaze):
    #   "fixed"   = legacy hard-coded 90/95/98% shutdown per decoder level.
    #   "learned" = per-level x per-destructive-slider learnable fade, initialised AT the legacy values
    #               (so old checkpoints behave identically) and trained with its own LR / zero weight decay
    #               so the model can re-open skips where they carry useful geometry (e.g. SR text strokes).
    SKIP_FADE_MODE = "learned"
    SKIP_FADE_LR = 3e-3

    # -------------------------------------------------------------------------
    # 3. Streamlined 7-Control Orthogonal Space (5 Unsigned [0, 1] Fixes + 2 Signed [-1, +1] Grades)
    # -------------------------------------------------------------------------
    DEGRADATION_TYPES = [
        "denoise",
        "deartifact",
        "deblur_motion",
        "super_resolution",
        "dehaze",
        "exposure",
        "warmth",
    ]
    UNSIGNED_ACTION_TYPES = [
        "denoise",
        "deartifact",
        "deblur_motion",
        "super_resolution",
        "dehaze",
    ]
    SIGNED_ACTION_TYPES = [
        "exposure",
        "warmth",
    ]
    # Tasks allowed to activate Stage-2 `sem_branch` (UNet + VAE Dec LoRA) & DINOv2 Disc (keeps `denoise`/tone 100% faithful)
    DETAIL_ACTION_TYPES = [
        "deblur_motion",
        "super_resolution",
        "deartifact",
        "dehaze",
    ]
    # Destructive tasks where input encoder skips are blurry/low-res/veiled and MUST be shut down (~95%+) in Stage 1 & 2
    DESTRUCTIVE_SKIP_ACTIONS = [
        "deblur_motion",
        "super_resolution",
        "dehaze",
    ]
    NUM_ACTIONS = len(DEGRADATION_TYPES)
    ACTION_HIDDEN_DIM = 128
    SPATIAL_MOD_HIDDEN_DIM = 64

    ZERO_ACTION_LOCK_THRESHOLD = 0.03

    # -------------------------------------------------------------------------
    # 4. Artifact-First Balanced Sampling, Single-to-Compound Curriculum & Crisp Synthesis
    # -------------------------------------------------------------------------
    # Primary artifact sampling weights (balanced around artifacts first, then datasets inside each artifact!)
    # Big 3 (`deblur_motion`, `super_resolution`, `denoise`) get ~72% of Stage-1 training budget.
    ARTIFACT_SAMPLING_WEIGHTS = {
        "deblur_motion": 0.26,
        "super_resolution": 0.25,
        "denoise": 0.21,
        "deartifact": 0.10,
        "dehaze": 0.07,
        "exposure": 0.06,
        "warmth": 0.05,
    }
    # Stage-2 artifact sampling weights (heavily focused on crisp detail synthesis tasks)
    STAGE2_ARTIFACT_SAMPLING_WEIGHTS = {
        "super_resolution": 0.42,
        "deblur_motion": 0.40,
        "deartifact": 0.10,
        "dehaze": 0.05,
        "denoise": 0.03,
        "exposure": 0.00,
        "warmth": 0.00,
    }

    # Within `deblur_motion`, fraction using real paired datasets (GoPro/HIDE/RealBlur) vs synthetic DIV2K/DF2K
    MOTION_REAL_PAIR_FRAC = 0.50
    # Within `deblur_motion` compounds, explicit probability of pairing with realistic camera noise (`denoise`)
    MOTION_NOISE_COMPOUND_PROB = 0.45

    MIN_SEVERITY = 0.25
    MAX_COMPOUND_DEGRADATIONS = 3
    # Lower steady-state compound ratio (~38% compound / ~62% single-artifact) + strong single-artifact curriculum!
    COMPOUND_PROB = 0.38
    CURRICULUM_WARMUP_EPOCHS = 4

    SPATIAL_MASK_PROB = 0.20

    # Strict Clean-Patch Laplacian Sharpness Gate (filters out soft/bokeh patches from Flickr2K/OST!)
    CLEAN_PATCH_SHARPNESS_CANDIDATES = 5
    CLEAN_PATCH_MIN_LAPLACIAN_VAR = 65.0
    CLEAN_PATCH_SMOOTH_ALLOW_PROB = 0.08

    # Clean dataset source balancing weights (so 800 crisp DIV2K images aren't drowned out by 10k OST!)
    CLEAN_DATASET_WEIGHTS = {
        "div2k": 0.45,
        "flickr2k": 0.35,
        "lsdir": 0.40,
        "ost": 0.20,
    }

    # Action sampling distribution (must sum to 1.0):
    # Note: `ACTION_DIST_BLIND_ALL` explicitly trains `[1, 1, 1, 1, 1, 0, 0]` on BOTH synth & real pairs!
    ACTION_DIST_FULL = 0.50
    ACTION_DIST_BLIND_ALL = 0.16
    ACTION_DIST_SELECTIVE = 0.16
    ACTION_DIST_PARTIAL = 0.10
    ACTION_DIST_FALSE_POS = 0.04
    ACTION_DIST_IDENTITY = 0.04

    # Physical camera, Real-ESRGAN SR & compression parameter ranges
    GAUSSIAN_NOISE_STD_RANGE = (8.0, 48.0)
    MOTION_BLUR_KERNEL_RANGE = (7, 39)
    MOTION_BLUR_ANGLE_RANGE = (0.0, 180.0)
    MOTION_CURVE_MAX_BEND = 0.38
    MOTION_NONUNIFORM_PROB = 0.25
    MOTION_HDR_STREAK_PROB = 0.55
    PAIRED_NATIVE_CROP_PROB = 0.85
    PAIRED_MIN_MOTION_DIFF = 9.0
    SR_BLUR_SIGMA_RANGE = (0.4, 2.2)
    SR_DOWNSAMPLE_SCALE_RANGE = (0.25, 0.65)
    JPEG_QUALITY_RANGE = (12, 55)
    BANDING_LEVELS_RANGE = (8, 26)
    EXPOSURE_STRENGTH_KAPPA = 2.15
    WARMTH_R_KAPPA = 1.15
    WARMTH_G_KAPPA = 0.12
    WARMTH_B_KAPPA = 1.30

    # -------------------------------------------------------------------------
    # 5. Hybrid Multi-Dataset Paths, Hardware & 2-Stage Training Schedule
    # -------------------------------------------------------------------------
    DATASET_NAME = "DIV2K"
    DATASET_PATH = "./data/DIV2K"
    TRAIN_DATASET_PATH = None
    VAL_DATASET_PATH = None

    PAIRED_MOTION_DATASET_PATH = None
    PAIRED_DEFOCUS_DATASET_PATH = None
    PAIRED_REAL_PROB = 0.50  # Legacy alias synced to `MOTION_REAL_PAIR_FRAC`
    # NEVER dump soft 720p GoPro/HIDE/RealBlur frames into the clean synthetic GT / SR / GAN-real pool!
    REUSE_PAIRED_CLEAN_FOR_SYNTH = False

    TRAIN_IMAGES_COUNT = 0
    VAL_IMAGES_COUNT = 0
    MIN_STEPS_PER_EPOCH = 800   # Optimizer steps per epoch (x GRAD_ACCUM_STEPS micro-batches)
    MAX_STEPS_PER_EPOCH = 0

    OUTPUT_DIR = "./outputs"
    LOG_DIR = "./logs"
    CHECKPOINT_DIR = "./checkpoints"

    # 320 default for 2x T4 speed; --patch-size 384/512 still supported
    PATCH_SIZE = 320
    BATCH_SIZE = 4        # Per-optimizer micro-batch across all GPUs (2/GPU on 2x T4 -> fits 384px & 512px cleanly!)
    GRAD_ACCUM_STEPS = 2  # Effective global batch size = BATCH_SIZE * GRAD_ACCUM_STEPS = 8
    NUM_WORKERS = 4
    DATALOADER_PREFETCH_FACTOR = 4
    DECODE_CACHE_SIZE = 16
    CROPS_PER_DECODE = 8
    DEVICE = "cuda"
    USE_AMP = True
    # Store frozen SD-Turbo UNet + VAE weights in FP16 on CUDA (identical math under AMP autocast,
    # ~1.8 GB less VRAM, no per-op weight casts). Trainable adapters stay FP32.
    FP16_FROZEN_BASE = True
    # Opt-in NHWC memory layout for UNet / VAE convs (often 10-25% faster FP16 convs on tensor cores).
    # Off by default until verified on your GPU with `profile_model.py` (custom `.view` ops may object).
    CHANNELS_LAST = False
    # Run the LPIPS-VGG loss network in FP16 autocast (was forced FP32; one of the heavier training ops)
    LPIPS_FP16 = True
    CUDNN_BENCHMARK = True
    GRADIENT_CHECKPOINTING = True
    MULTI_GPU = True
    SEED = 42

    # Training Mode:
    #   "phased" (default): Phase A `fidelity_stage` (epochs 1..PIXEL_STAGE_EPOCHS) trains ONLY the pixel /
    #            fidelity group at detail_scale=0 (no GAN), selected on PSNR (+ light LPIPS penalty).
    #            Phase B `detail_stage` reloads the best Phase-A weights, FREEZES them, and trains ONLY the
    #            detail branch with randomized detail_scale in [PHASE_B_D_RANGE] + GAN, selected on LPIPS
    #            with a PSNR floor. Guarantees d=0 == best faithful model (no GAN gradients leak into it).
    #   "joint"  : Train pixel + semantic/detail adapters jointly from step 0 with per-step randomized
    #            detail_scale (shared weights receive detail/GAN gradients).
    #   "staged" (Legacy 2-Stage): Pixel Stage -> Semantic Stage at fixed detail_scale=1.0.
    TRAINING_MODE = "phased"
    EPOCHS = 15
    PIXEL_STAGE_EPOCHS = 10

    # Phase A (`fidelity_stage`) checkpoint selection: score = restore_psnr - W * val_lpips
    PHASE_A_SELECT_LPIPS_WEIGHT = 4.0
    # Phase B (`detail_stage`)
    PHASE_B_PIXEL_LR = 0.0                     # 0 = fidelity path fully frozen (d=0 output bit-identical)
    PHASE_B_SEM_LR_MULT = 1.25                 # detail-branch LR = LEARNING_RATE * mult
    PHASE_B_D_ONE_PROB = 0.50                  # P(d=1); otherwise d ~ U(PHASE_B_D_RANGE). d=0 gives no grad.
    PHASE_B_D_RANGE = (0.25, 1.0)
    PHASE_B_GAN_WARMUP_STEPS = 400             # fresh discriminator -> D-only warmup steps
    PHASE_B_MAX_PSNR_DROP = 1.0                # best-ckpt PSNR floor = Phase-A best PSNR - this (dB)
    PHASED_TEXT_SAMPLING = True                # enable TextOCR / rendered-text crops in phased training

    # Scale augmentation (train only, synthetic clean crops): with prob P, crop a PATCH/s window and
    # bicubic-upscale it to PATCH (s ~ U(1, MAX)) so the model also learns content at the 1.5-2x
    # magnification used by supersampled inference. Zoomed crops are excluded from GAN "real" samples.
    SCALE_AUG_PROB = 0.20
    SCALE_AUG_MAX = 2.0

    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP_NORM = 1.0
    CHECKPOINT_EVERY_N_EPOCHS = 4

    # Clean Phase-Aligned Loss Objective (ZERO phase-blind FFT magnitude, ZERO covariance-free VGG-std!):
    LOSS_L1_WEIGHT = 1.0
    LOSS_LATENT_WEIGHT = 0.25
    LOSS_PIXEL_STAGE_PERCEPTUAL_WEIGHT = 0.35  # Un-blurred full-res VGG perceptual in Stage 1 -> crisp, non-hazy base!
    LOSS_PIXEL_STAGE_EDGE_WEIGHT = 0.25        # Phase-aligned Sobel/Laplacian edge gradient L1 in Stage 1
    LOSS_PRESERVE_WEIGHT = 0.50

    # Stage 2 (`semantic_stage`, trained at fixed detail_scale = 1.0 -> zero overshoot!)
    LOSS_SEMANTIC_STAGE_LP_L1_WEIGHT = 0.35
    LOSS_SEMANTIC_STAGE_FULL_L1_WEIGHT = 0.20  # Anchors exact geometry & color without blurring crisp edges
    LOSS_SEMANTIC_STAGE_LATENT_LP_WEIGHT = 0.10
    LOSS_PERCEPTUAL_WEIGHT = 0.80              # Un-blurred VGG + True Gaussian-Windowed DISTS (with covariance!)
    LOSS_EDGE_GRAD_WEIGHT = 0.35               # Phase-aligned multi-scale Sobel + Laplacian gradient L1
    LOSS_GAN_WEIGHT = 0.08                     # Adversarial weight (full-res U-Net pixel disc or DINOv2)
    GAN_DISC_LR = 1e-4
    GAN_WARMUP_STEPS = 1500                    # Opt steps before G gets adversarial loss (D still trains)
    DINO_DISC_MAX_SIZE = 252                   # 18x18 DINOv2 patch grid (legacy DISC_TYPE="dino" only)

    # Joint (Option A) detail_scale sampling per optimizer step: P(d=0), P(d=1), rest -> d ~ U(JOINT_D_MID_RANGE)
    JOINT_D_ZERO_PROB = 0.40
    JOINT_D_ONE_PROB = 0.40
    JOINT_D_MID_RANGE = (0.25, 1.0)
    # Fidelity recipe (d=0)
    JOINT_FID_L1_WEIGHT = 1.0
    JOINT_FID_LATENT_WEIGHT = 0.25
    JOINT_FID_LPIPS_WEIGHT = 0.5
    JOINT_FID_EDGE_WEIGHT = 0.25
    # Detail recipe (d=1)
    JOINT_DET_L1_WEIGHT = 0.5
    JOINT_DET_LATENT_WEIGHT = 0.05             # low-pass latent anchor only
    JOINT_DET_LPIPS_WEIGHT = 1.0
    JOINT_DET_EDGE_WEIGHT = 0.10
    JOINT_GAN_MIN_D = 0.25                     # GAN (G and D) only on steps with d >= this
    USE_REAL_LPIPS = True
    DISC_TYPE = "unet_pixel"                   # "unet_pixel" (full-res) or "dino" (legacy 252px DINOv2 heads)
    DISC_NUM_FEAT = 64
    LOSS_CSD_WEIGHT = 0.0
    CSD_EVERY_N_STEPS = 4
    CSD_CFG_SCALE = 5.0
    CSD_STEP_SCALE = 0.30
    CSD_TIMESTEP_RANGE = (150, 400)
    PERCEPTUAL_LAYERS = ["relu1_2", "relu2_2", "relu3_4", "relu4_4"]

    USE_TQDM = False
    LOG_INTERVAL = 100
    PROFILE_PHASES = False   # --profile: synchronize & time each training phase (diagnostic only; slows training slightly)
    SAMPLE_EVERY_N_STEPS = 500
    DISPLAY_INLINE_IMAGES = True
    INLINE_IMAGE_MAX_WIDTH = 2000
    VAL_EPOCH_INTERVAL = 1
    EVAL_IMAGE_COUNT = 4
    EVAL_SWEEP_CROP_SIZE = 320

    # -------------------------------------------------------------------------
    # 6. Detail + Text Fine-Tune (resume from model_best.pt)
    # -------------------------------------------------------------------------
    FINETUNE_DETAIL = False          # enabled by --finetune-detail
    FT_EXTRA_EPOCHS = 4
    FT_SEM_LR = 3e-5                 # unet_sem_lora + vae_sem_lora (detail branch)
    FT_PIXEL_LR = 5e-6               # pixel group (0.0 => fully frozen, d=0 output bit-identical)
    FT_ETA_MIN_RATIO = 0.1           # cosine eta_min = ratio * min(active lrs)
    FT_D_ZERO_PROB = 0.20
    FT_D_ONE_PROB = 0.60
    FT_DET_L1_WEIGHT = 0.20
    FT_DET_LATENT_WEIGHT = 0.02
    FT_DET_LPIPS_WEIGHT = 1.0
    FT_DET_EDGE_WEIGHT = 0.10
    FT_GAN_WEIGHT = 0.25
    FT_GAN_WARMUP_STEPS = 400        # D re-initialised (model_best.pt has no disc state) -> D-only warmup
    FT_GAN_MIN_D = 0.5
    # Text data (train only)
    TEXT_PAIR_PROB = 0.12            # real TextOCR blur/sharp pair
    TEXT_CLEAN_PROB = 0.10           # TextOCR sharp image -> synthetic degradation pipeline
    TEXT_RENDER_PROB = 0.06          # render synthetic text onto a normal clean crop
    TEXT_FT_ONLY = True              # text sampling probs only active when FINETUNE_DETAIL (or phased + PHASED_TEXT_SAMPLING)
    JOINT_DET_L1_LOWPASS = True      # detail-end L1 on 2x low-passed images (applies only when FINETUNE_DETAIL)
    PAIRED_ALLOW_EVAL_SPLIT_FOR_TRAIN = False  # never train on HIDE/RealBlur_J test-only sets


class PilotConfig(Config):
    """Balanced ~3.5-hour 1-step SD-Turbo preset (`--pilot` / `--5h`) for Kaggle 2x T4 (8 pixel + 4 semantic epochs)."""

    EPOCHS = 12
    PIXEL_STAGE_EPOCHS = 8
    CURRICULUM_WARMUP_EPOCHS = 3
    LEARNING_RATE = 1.15e-4
    MAX_STEPS_PER_EPOCH = 700
    MIN_STEPS_PER_EPOCH = 700
    VAL_IMAGES_COUNT = 60
    LOG_INTERVAL = 100
    SAMPLE_EVERY_N_STEPS = 350
    CHECKPOINT_EVERY_N_EPOCHS = 3


class DebugConfig(Config):
    """Lightweight debug configuration for rapid end-to-end verification."""

    EPOCHS = 2
    PIXEL_STAGE_EPOCHS = 1
    CURRICULUM_WARMUP_EPOCHS = 0
    GAN_WARMUP_STEPS = 0
    PHASE_B_GAN_WARMUP_STEPS = 0
    MIN_STEPS_PER_EPOCH = 0
    PATCH_SIZE = 128
    BATCH_SIZE = 2
    GRAD_ACCUM_STEPS = 1
    TRAIN_IMAGES_COUNT = 8
    VAL_IMAGES_COUNT = 2
    LOG_INTERVAL = 2
    SAMPLE_EVERY_N_STEPS = 0
    EVAL_IMAGE_COUNT = 1
    EVAL_SWEEP_CROP_SIZE = 128


def apply_detail_finetune_overrides(config: Config) -> None:
    """Apply detail + text fine-tune overrides without touching fidelity (d=0) weights."""
    config.FINETUNE_DETAIL = True
    config.TRAINING_MODE = "joint"
    config.JOINT_D_ZERO_PROB = float(getattr(config, "FT_D_ZERO_PROB", 0.20))
    config.JOINT_D_ONE_PROB = float(getattr(config, "FT_D_ONE_PROB", 0.60))
    config.JOINT_DET_L1_WEIGHT = float(getattr(config, "FT_DET_L1_WEIGHT", 0.20))
    config.JOINT_DET_LATENT_WEIGHT = float(getattr(config, "FT_DET_LATENT_WEIGHT", 0.02))
    config.JOINT_DET_LPIPS_WEIGHT = float(getattr(config, "FT_DET_LPIPS_WEIGHT", 1.0))
    config.JOINT_DET_EDGE_WEIGHT = float(getattr(config, "FT_DET_EDGE_WEIGHT", 0.10))
    config.LOSS_GAN_WEIGHT = float(getattr(config, "FT_GAN_WEIGHT", 0.25))
    config.GAN_WARMUP_STEPS = int(getattr(config, "FT_GAN_WARMUP_STEPS", 400))
    config.JOINT_GAN_MIN_D = float(getattr(config, "FT_GAN_MIN_D", 0.5))
