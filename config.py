"""Configuration for Controllable Pretrained Image Restoration (V8-Turbo — 4-Scale CFW + 5-Expert LoRA-MoE)."""


class Config:
    """V8-Turbo baseline: 1-Step SD-Turbo (t=249 residual + 499->249 motion) + 4-Scale Discrepancy CFW + DINOv2-Reg."""

    PROJECT_NAME = "controllable_image_restoration"
    MODEL_VERSION = "v8_sdturbo_cfw"

    # -------------------------------------------------------------------------
    # 1. Frozen Pretrained Semantic Vision Encoder (Full 2D Spatial Grid + 1-Click Masks + DINOv2 Disc)
    # -------------------------------------------------------------------------
    SEMANTIC_ENCODER_TYPE = "dinov2_reg"
    DINOV2_REG_MODEL_ID = "facebook/dinov2-with-registers-base"
    DINOV2_FALLBACK_MODEL_ID = "facebook/dinov2-with-registers-small"
    DINO_CROSS_TOKENS = 64              # 8x8 pooled semantic tokens in cross-attention (up from 4x4=16)
    USE_DINO_SPATIAL_ADAPTERS = True    # Inject full H/14 x W/14 2D DINOv2 grid into UNet down_1, down_2, mid

    # -------------------------------------------------------------------------
    # 2. Pretrained 1-Step Generator Backbone & 5-Expert Bounded LoRA-MoE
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

    # Shared Base Pixel LoRA + 5 Non-Conflicting Slider-Routed Specialists + Sub-Linear Multi-Slider Norm
    FUSED_LORA = True
    UNET_LORA_RANK = 12
    UNET_LORA_ALPHA = 12.0
    UNET_CONV_LORA_RANK = 12
    UNET_CONV_LORA_ALPHA = 12.0
    LORA_EXPERT_SPECS = [
        {"name": "denoise_exp", "sliders": ["denoise"], "rank": 8},
        {"name": "deartifact_exp", "sliders": ["deartifact"], "rank": 8},
        {"name": "motion_deconv", "sliders": ["deblur_motion"], "rank": 12},
        {"name": "sr_detail", "sliders": ["super_resolution"], "rank": 12},
        {"name": "dehaze_exp", "sliders": ["dehaze"], "rank": 6},
    ]
    LORA_MULTI_EXPERT_NORM = True
    LORA_MULTI_EXPERT_BETA = 0.35

    # Phase-B Semantic-Detail LoRA (spatially routed strictly to DETAIL_ACTION_TYPES — never fires on denoise/tone)
    SEM_DETAIL_LORA_RANK = 16
    SEM_DETAIL_LORA_ALPHA = 16.0
    SEM_DETAIL_CONV_LORA_RANK = 12
    SEM_DETAIL_CONV_LORA_ALPHA = 12.0

    # VAE: Action-routed Encoder LoRA (`enc_fid`, 0 on tone/identity!) + 4-Scale Discrepancy CFW + Dual Decoder LoRA
    VAE_ENC_LORA_RANK = 12
    VAE_ENC_LORA_ALPHA = 12.0
    VAE_DEC_LORA_RANK = 8
    VAE_DEC_LORA_ALPHA = 8.0
    VAE_DEC_PIX_LORA_RANK = 8
    SKIP_BRIDGE_MODE = "cfw_4scale"     # "cfw_4scale" (1x, 1/2x, 1/4x, 1/8x content-gated) or "legacy_3scale"
    TONE_HEAD_HIDDEN_DIM = 32
    RADIOMETRIC_STRUCT_RAMP = 0.22      # Smooth Hermite ramp [0, 0.22] replacing V7's hard 0.08 cliff

    DEFAULT_POS_PROMPT = (
        "sharp high-resolution natural photograph, crisp optical focus, clean micro-texture, accurate color"
    )
    DEFAULT_NEG_PROMPT = (
        "blurry, motion blur, low resolution, hazy, washed out, noisy, jpeg blocks, "
        "smeared, painterly, plastic, wavy fake texture, ringing, oversharpened halos"
    )
    PROMPT_SEQ_LEN = 77

    # Single user-facing Crisp Detail dial (`detail_scale` in [0, 1]) — external Stage-2 retired by default!
    DEFAULT_FIDELITY_SCALE = 1.0
    DEFAULT_DETAIL_SCALE = 0.65
    DEFAULT_GEN_REFINE_STRENGTH = 0.0
    DEFAULT_GEN_REFINE_STEPS = 1
    DEFAULT_GEN_STRUCTURE_LOCK = 0.75
    DEFAULT_GEN_GUIDANCE_SCALE = 0.25
    DEFAULT_GEN_ADAPTIVE_STRENGTH = True
    DEFAULT_GEN_PNP_LOCK = 0.0
    DEFAULT_CORRECTOR_STRENGTH = 0.0
    DEFAULT_GEN_SAMPLER = "ddim"
    DEFAULT_GEN_SKIP_VAE_STRENGTH = 0.35
    DEFAULT_GEN_SKIP_VAE_EDGE_MASK = True

    # Signal-Matched Residual ADD Step @ t=249 (1/sqrt_ab=1.22x vs 1.90x at t=499!) + 2-Step Motion Unroll
    DEFAULT_INFERENCE_STEPS = 1
    RESTORATION_TIMESTEPS = (249,)
    MOTION_TWO_STEP_TIMESTEPS = (499, 249)
    TRAIN_MOTION_TWO_STEP_PROB = 0.25
    RESIDUAL_LATENT_PRED = True
    SIGNAL_MATCH_LATENT_INPUT = True
    PAD_MULTIPLE = 64                   # Exact 64x alignment -> 100% 2D spatial LoRA routing + static compile shapes

    INFERENCE_TILE_SIZE = 512
    INFERENCE_TILE_OVERLAP = 96
    LOCK_TILE_SIZE_ON_UPSCALE = True    # Keep 512x512 tiles on --upscale 2/4 so attention token count never drifts
    INITIAL_VELOCITY_SCALE = 1.0
    SKIP_DROPOUT_PROB = 0.10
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
    DETAIL_ACTION_TYPES = [
        "deblur_motion",
        "super_resolution",
        "deartifact",
        "dehaze",
    ]
    DESTRUCTIVE_SKIP_ACTIONS = [
        "deblur_motion",
        "super_resolution",
        "dehaze",
    ]
    NUM_ACTIONS = len(DEGRADATION_TYPES)
    ACTION_HIDDEN_DIM = 128
    SPATIAL_MOD_HIDDEN_DIM = 64
    SPATIAL_MOD_KERNEL_SIZE = 3         # 3x3 masked boundary-aware SFT modulator (exact 0 outside active mask)

    ZERO_ACTION_LOCK_THRESHOLD = 0.03

    # -------------------------------------------------------------------------
    # 4. Data Pipeline V2: True 2-Order Camera/Web Physics, Discrete HR Downscale & Clean-FP Hygiene
    # -------------------------------------------------------------------------
    ARTIFACT_SAMPLING_WEIGHTS = {
        "deblur_motion": 0.26,
        "super_resolution": 0.25,
        "denoise": 0.21,
        "deartifact": 0.10,
        "dehaze": 0.07,
        "exposure": 0.06,
        "warmth": 0.05,
    }
    STAGE2_ARTIFACT_SAMPLING_WEIGHTS = {
        "super_resolution": 0.42,
        "deblur_motion": 0.40,
        "deartifact": 0.10,
        "dehaze": 0.05,
        "denoise": 0.03,
        "exposure": 0.00,
        "warmth": 0.00,
    }

    MOTION_REAL_PAIR_FRAC = 0.50
    MOTION_NOISE_COMPOUND_PROB = 0.45
    LR_PRE_UPSAMPLE_PROB = 0.50         # Apply noise + JPEG at LR BEFORE bicubic upsample on 50% of SR compounds!
    CLEAN_FALSE_POS_PROB = 0.10         # 10% clean / sharp-FG false-positive protection (`s_src=0, action>0` -> clean)

    MIN_SEVERITY = 0.25
    MAX_COMPOUND_DEGRADATIONS = 3
    COMPOUND_PROB = 0.38
    CURRICULUM_WARMUP_EPOCHS = 4
    SPATIAL_MASK_PROB = 0.20

    CLEAN_PATCH_SHARPNESS_CANDIDATES = 5
    CLEAN_PATCH_MIN_LAPLACIAN_VAR = 65.0
    CLEAN_PATCH_SMOOTH_ALLOW_PROB = 0.08

    CLEAN_DATASET_WEIGHTS = {
        "div2k": 0.45,
        "flickr2k": 0.35,
        "lsdir": 0.40,
        "ffhq": 0.22,
        "ost": 0.20,
    }

    # Action sampling distribution (must sum to 1.0):
    ACTION_DIST_FULL = 0.50
    ACTION_DIST_BLIND_ALL = 0.16
    ACTION_DIST_SELECTIVE = 0.16
    ACTION_DIST_PARTIAL = 0.10
    ACTION_DIST_FALSE_POS = 0.04
    ACTION_DIST_IDENTITY = 0.04

    # True physical camera, 2nd-order SR & continuous codec parameter ranges (zero alpha-blend cheat!)
    GAUSSIAN_NOISE_STD_RANGE = (8.0, 48.0)
    SHOT_NOISE_PROB = 0.50
    MOTION_BLUR_KERNEL_RANGE = (7, 49)
    MOTION_BLUR_ANGLE_RANGE = (0.0, 180.0)
    MOTION_CURVE_MAX_BEND = 0.38
    MOTION_NONUNIFORM_PROB = 0.25
    MOTION_HDR_STREAK_PROB = 0.55
    PAIRED_NATIVE_CROP_PROB = 1.00      # 100% native 1.0x crops on GoPro/HIDE/RealBlur (never alter real noise/blur)
    PAIRED_MIN_MOTION_DIFF = 9.0
    SR_BLUR_SIGMA_RANGE = (0.4, 2.2)
    SR_DOWNSAMPLE_SCALE_RANGE = (0.25, 0.65)
    SR_SCALE_COUPLE_EXP = 0.65          # Scale-coupled SR floor r_min(s) = min(0.50, 0.25 * s**0.65)
    JPEG_QUALITY_RANGE = (12, 82)       # Continuous severity->Q mapping Q(s) in [12, 82] + random 8x8 grid shift
    WEBP_CODEC_PROB = 0.25              # Mix WebP compression alongside JPEG
    BANDING_LEVELS_RANGE = (8, 36)      # Continuous LAB quantization depth without clean-pixel alpha blending
    EXPOSURE_STRENGTH_KAPPA = 2.15
    WARMTH_R_KAPPA = 1.15
    WARMTH_G_KAPPA = 0.12
    WARMTH_B_KAPPA = 1.30

    # -------------------------------------------------------------------------
    # 5. Native 512x512 (+20% Multi-Aspect), Discrete HR Downscaling & Ada/Blackwell Engine
    # -------------------------------------------------------------------------
    DATASET_NAME = "DIV2K"
    DATASET_PATH = "./data/DIV2K"
    TRAIN_DATASET_PATH = None
    VAL_DATASET_PATH = None

    PAIRED_MOTION_DATASET_PATH = None
    PAIRED_DEFOCUS_DATASET_PATH = None
    PAIRED_REAL_PROB = 0.50
    REUSE_PAIRED_CLEAN_FOR_SYNTH = False

    TRAIN_IMAGES_COUNT = 0
    VAL_IMAGES_COUNT = 0
    STRATIFIED_VAL_SIZE = 120           # Fixed 5-bucket stratified validation set (synth, real_motion, text, lr_up, clean_fp)
    MIN_STEPS_PER_EPOCH = 1000
    MAX_STEPS_PER_EPOCH = 0

    OUTPUT_DIR = "./outputs"
    LOG_DIR = "./logs"
    CHECKPOINT_DIR = "./checkpoints"

    # Native 512x512 SD-Turbo training grid + 20% 64-aligned multi-aspect buckets
    PATCH_SIZE = 512
    MULTI_ASPECT_PROB = 0.20
    MULTI_ASPECT_BUCKETS = (
        (512, 512, 0.80),
        (512, 384, 0.07),
        (384, 512, 0.07),
        (384, 384, 0.06),
    )
    # Discrete clean-ratio INTER_AREA downscaling {1.0x: 55%, 1.5x: 15%, 2.0x: 30%}; Upscaling SCALE_AUG permanently off!
    SCALE_AUG_PROB = 0.0
    SCALE_AUG_MAX = 1.0
    HR_DOWNSCALE_TIERS = (
        (1.0, 0.55),
        (1.5, 0.15),
        (2.0, 0.30),
    )

    BATCH_SIZE = 8
    GRAD_ACCUM_STEPS = 2                # Effective global batch size = 16 (G4 profile overrides to 16 x 1)
    NUM_WORKERS = 8
    DATALOADER_PREFETCH_FACTOR = 4
    DECODE_CACHE_SIZE = 32
    CROPS_PER_DECODE = 3                # Low reuse across a 32-image ring eliminates duplicate-crop batch correlation
    USE_GPU_DEGRADATION = True          # Optional batched GPU PyTorch degradation accelerator on CUDA
    DEVICE = "cuda"
    USE_AMP = True
    AMP_DTYPE = "auto"                  # "auto" -> bfloat16 (no GradScaler) on Ada L4 / Blackwell G4; float16 on T4
    FP16_FROZEN_BASE = True             # Casts frozen UNet/VAE/DINOv2 to active AMP dtype (BF16 on L4/G4, FP16 on T4)
    CHANNELS_LAST = False               # Contiguous NCHW is 22-50% faster on AutoencoderKL GroupNorm on A100/Ada!
    LPIPS_FP16 = True
    CUDNN_BENCHMARK = False             # Avoids 30-65s per-aspect-bucket cuDNN autotune stalls & 1.5 GB probe workspaces
    GRADIENT_CHECKPOINTING = True       # UNet gradient checkpointing (disabled automatically on A100-40GB / G4-96GB)
    VAE_GRADIENT_CHECKPOINTING = True   # Per-ResNet 512x512 SkipVAE checkpointing (saves ~8-12 GB peak VRAM at <4% cost)
    AUTO_DISABLE_GRAD_CKPT_VRAM_GB = 38.0  # Auto-turns UNet GRADIENT_CHECKPOINTING=False on A100-40GB & 96 GB G4
    USE_TORCH_COMPILE = False           # Enable via --compile (zero-graph-break Triton mode='default')
    FUSED_ADAMW = True                  # Single-kernel multi-tensor fused AdamW on CUDA
    MULTI_GPU = True
    SEED = 42

    # Phased V8 Training Schedule (12 Phase-A fidelity epochs + 6 Phase-B frozen-base detail epochs)
    TRAINING_MODE = "phased"
    EPOCHS = 18
    PIXEL_STAGE_EPOCHS = 12

    PHASE_A_SELECT_LPIPS_WEIGHT = 4.0
    PHASE_A_MIN_CLEAN_FP_PSNR = 33.0
    PHASE_B_PIXEL_LR = 0.0
    PHASE_B_SEM_LR_MULT = 1.25
    PHASE_B_D_ONE_PROB = 0.50
    PHASE_B_D_RANGE = (0.25, 1.0)
    PHASE_B_GAN_WARMUP_STEPS = 1200
    PHASE_B_MAX_PSNR_DROP = 1.0
    PHASED_TEXT_SAMPLING = True

    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP_NORM = 1.0
    CHECKPOINT_EVERY_N_EPOCHS = 4

    # Phase-A Fidelity Objective (Charbonnier + 3-Scale Edge + Haar Wavelet HF + Latent + Un-blurred VGG19/DISTS + CleanFP/Idle)
    LOSS_L1_WEIGHT = 1.0
    LOSS_LATENT_WEIGHT = 0.20
    LOSS_PIXEL_STAGE_PERCEPTUAL_WEIGHT = 0.25
    LOSS_PIXEL_STAGE_EDGE_WEIGHT = 0.30
    LOSS_WAVELET_HF_WEIGHT = 0.15
    LOSS_PRESERVE_WEIGHT = 0.50

    # Phase-B / Detail Objective (2x Low-Pass Anchor + Covariance DISTS + 3-Scale Edge + Target Score Distillation + R1-GAN)
    LOSS_SEMANTIC_STAGE_LP_L1_WEIGHT = 0.40
    LOSS_SEMANTIC_STAGE_FULL_L1_WEIGHT = 0.12
    LOSS_SEMANTIC_STAGE_LATENT_LP_WEIGHT = 0.08
    LOSS_PERCEPTUAL_WEIGHT = 0.65
    LOSS_EDGE_GRAD_WEIGHT = 0.30
    LOSS_GAN_WEIGHT = 0.05
    GAN_DISC_LR = 1e-4
    GAN_WARMUP_STEPS = 1200
    GAN_R1_WEIGHT = 1.0
    GAN_R1_INTERVAL = 16
    DINO_DISC_MAX_SIZE = 252

    # Joint / Interpolated Fidelity<->Detail Weights (used by phased & joint modes)
    JOINT_D_ZERO_PROB = 0.40
    JOINT_D_ONE_PROB = 0.40
    JOINT_D_MID_RANGE = (0.25, 1.0)
    JOINT_FID_L1_WEIGHT = 1.0
    JOINT_FID_LATENT_WEIGHT = 0.20
    JOINT_FID_LPIPS_WEIGHT = 0.25
    JOINT_FID_EDGE_WEIGHT = 0.30
    JOINT_FID_WAVELET_WEIGHT = 0.15
    JOINT_DET_LP_L1_WEIGHT = 0.40
    JOINT_DET_FULL_L1_WEIGHT = 0.12
    JOINT_DET_L1_WEIGHT = 0.52
    JOINT_DET_LATENT_WEIGHT = 0.08
    JOINT_DET_DISTS_WEIGHT = 0.65
    JOINT_DET_LPIPS_WEIGHT = 0.65
    JOINT_DET_EDGE_WEIGHT = 0.30
    JOINT_DET_WAVELET_WEIGHT = 0.05
    JOINT_DET_L1_LOWPASS = True         # Active in BOTH phased Phase B and joint/finetune modes!
    JOINT_USE_COVARIANCE_DISTS = True   # Use un-blurred VGG19 + True Covariance DISTS instead of raw VGG-LPIPS
    JOINT_GAN_MIN_D = 0.25
    USE_REAL_LPIPS = True
    DISC_TYPE = "unet_pixel"
    DISC_NUM_FEAT = 64

    # Target-Anchored Score Distillation (PiSA-SR / TSD-SR diffusion-prior texture guidance, zero drift at hat_z_0 == z_tgt!)
    LOSS_CSD_WEIGHT = 0.20
    CSD_EVERY_N_STEPS = 2
    CSD_CFG_SCALE = 4.5
    CSD_STEP_SCALE = 0.30
    CSD_TIMESTEP_RANGE = (150, 350)
    PERCEPTUAL_LAYERS = ["relu1_2", "relu2_2", "relu3_4", "relu4_4"]

    USE_TQDM = False
    LOG_INTERVAL = 100
    PROFILE_PHASES = False
    SAMPLE_EVERY_N_STEPS = 500
    DISPLAY_INLINE_IMAGES = True
    INLINE_IMAGE_MAX_WIDTH = 2000
    VAL_EPOCH_INTERVAL = 1
    EVAL_IMAGE_COUNT = 4
    EVAL_SWEEP_CROP_SIZE = 512

    # -------------------------------------------------------------------------
    # 6. Detail + Text Fine-Tune & Scene Text Synthesis
    # -------------------------------------------------------------------------
    FINETUNE_DETAIL = False
    FT_EXTRA_EPOCHS = 4
    FT_SEM_LR = 3e-5
    FT_PIXEL_LR = 0.0
    FT_ETA_MIN_RATIO = 0.1
    FT_D_ZERO_PROB = 0.20
    FT_D_ONE_PROB = 0.60
    FT_DET_L1_WEIGHT = 0.40
    FT_DET_LATENT_WEIGHT = 0.05
    FT_DET_LPIPS_WEIGHT = 0.65
    FT_DET_EDGE_WEIGHT = 0.30
    FT_GAN_WEIGHT = 0.06
    FT_GAN_WARMUP_STEPS = 1000
    FT_GAN_MIN_D = 0.35

    # Perspective + Emissive Neon Scene Text (active in phased & full training)
    TEXT_PAIR_PROB = 0.10
    TEXT_CLEAN_PROB = 0.08
    TEXT_RENDER_PROB = 0.12
    TEXT_PERSPECTIVE_PROB = 0.55
    TEXT_NEON_BLOOM_PROB = 0.35
    TEXT_FT_ONLY = False
    PAIRED_ALLOW_EVAL_SPLIT_FOR_TRAIN = False


class PilotConfig(Config):
    """Fast pilot preset (`--pilot`) for 15-45 min gate checks on G4 / L4 (8 fidelity + 4 detail epochs)."""

    EPOCHS = 12
    PIXEL_STAGE_EPOCHS = 8
    CURRICULUM_WARMUP_EPOCHS = 3
    LEARNING_RATE = 1.15e-4
    MAX_STEPS_PER_EPOCH = 500
    MIN_STEPS_PER_EPOCH = 500
    VAL_IMAGES_COUNT = 60
    STRATIFIED_VAL_SIZE = 60
    LOG_INTERVAL = 25
    SAMPLE_EVERY_N_STEPS = 250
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
    MULTI_ASPECT_PROB = 0.0
    BATCH_SIZE = 2
    GRAD_ACCUM_STEPS = 1
    TRAIN_IMAGES_COUNT = 8
    VAL_IMAGES_COUNT = 4
    STRATIFIED_VAL_SIZE = 8
    LOG_INTERVAL = 2
    SAMPLE_EVERY_N_STEPS = 0
    EVAL_IMAGE_COUNT = 1
    EVAL_SWEEP_CROP_SIZE = 128
    USE_GPU_DEGRADATION = False


def apply_gpu_hardware_profile(config: Config, profile: str = "auto", vram_gb: float = 0.0, cc_major: int = 0) -> str:
    """Tune batch size, grad accum, checkpointing, BF16, channels-last & workers for G4, A100-40GB, L4, or T4."""
    prof = (profile or "auto").strip().lower()
    if prof == "auto":
        if vram_gb >= 60.0 or cc_major >= 10:
            prof = "g4"
        elif vram_gb >= 38.0:
            prof = "a100"
        elif vram_gb >= 20.0 or cc_major >= 8:
            prof = "l4"
        elif vram_gb > 0.0:
            prof = "t4"
        else:
            return "cpu/default"

    if prof == "g4":
        # Google Cloud G4 (RTX PRO 6000 Blackwell 96 GB) / A100-80GB / H100: 512px, UNet GradCkpt OFF, BF16, batch=16
        config.AMP_DTYPE = "bf16"
        config.CHANNELS_LAST = False
        config.GRADIENT_CHECKPOINTING = False
        config.VAE_GRADIENT_CHECKPOINTING = True
        config.BATCH_SIZE = 16
        config.GRAD_ACCUM_STEPS = 1
        config.NUM_WORKERS = max(int(getattr(config, "NUM_WORKERS", 8)), 12)
        config.FUSED_ADAMW = True
    elif prof == "a100":
        # NVIDIA A100-SXM4-40GB (39.5 GiB): UNet GradCkpt OFF + selective high-res VAE ckpt, contiguous NCHW BF16,
        # batch=4 x 4 accum = 16 (~22-25 GB / 39.5 GB VRAM across Phase A, 2-step motion unroll & Phase-B Disc+R1+CSD)
        config.AMP_DTYPE = "bf16"
        config.CHANNELS_LAST = False
        config.GRADIENT_CHECKPOINTING = False
        config.VAE_GRADIENT_CHECKPOINTING = True
        config.BATCH_SIZE = 4
        config.GRAD_ACCUM_STEPS = 4
        config.NUM_WORKERS = max(int(getattr(config, "NUM_WORKERS", 8)), 8)
        config.FUSED_ADAMW = True
    elif prof == "l4":
        # NVIDIA L4 (Ada 24 GB GDDR6): 512px, BF16, contiguous NCHW, batch=4 x 4 accum = 16, UNet + high-res VAE GradCkpt ON
        config.AMP_DTYPE = "bf16"
        config.CHANNELS_LAST = False
        config.GRADIENT_CHECKPOINTING = True
        config.VAE_GRADIENT_CHECKPOINTING = True
        config.BATCH_SIZE = 4
        config.GRAD_ACCUM_STEPS = 4
        config.NUM_WORKERS = max(int(getattr(config, "NUM_WORKERS", 8)), 8)
        config.FUSED_ADAMW = True
    elif prof == "t4":
        # Legacy Turing T4 (15 GB, sm_75): FP16 + GradScaler, batch=4 x 2 accum
        config.AMP_DTYPE = "fp16"
        config.CHANNELS_LAST = False
        config.GRADIENT_CHECKPOINTING = True
        config.VAE_GRADIENT_CHECKPOINTING = True
        config.BATCH_SIZE = 4
        config.GRAD_ACCUM_STEPS = 2
    elif prof in ("tpu", "tpu_v5e", "tpu_v3"):
        # Kaggle TPU VM v5e-8 / v3-8 (8 chips x 16 GB HBM = 128 GB): static 512px XLA graph, native BF16 MXUs,
        # 2/chip x 8 chips = Eff Batch 16 in 1 step (zero grad accum!), zero dynamic aspect/2-step recompiles!
        config.DEVICE = "xla"
        config.AMP_DTYPE = "bf16"
        config.CHANNELS_LAST = False
        config.GRADIENT_CHECKPOINTING = True
        config.VAE_GRADIENT_CHECKPOINTING = True
        config.BATCH_SIZE = 16
        config.GRAD_ACCUM_STEPS = 1
        config.MULTI_ASPECT_PROB = 0.0
        config.TRAIN_MOTION_TWO_STEP_PROB = 0.0
        config.USE_GPU_DEGRADATION = False
        config.USE_TORCH_COMPILE = False
        config.FUSED_ADAMW = False
        config.NUM_WORKERS = 32
    return prof


def apply_detail_finetune_overrides(config: Config) -> None:
    """Apply detail + text fine-tune overrides without touching fidelity (d=0) weights."""
    config.FINETUNE_DETAIL = True
    config.TRAINING_MODE = "joint"
    config.JOINT_D_ZERO_PROB = float(getattr(config, "FT_D_ZERO_PROB", 0.20))
    config.JOINT_D_ONE_PROB = float(getattr(config, "FT_D_ONE_PROB", 0.60))
    config.JOINT_DET_LP_L1_WEIGHT = float(getattr(config, "FT_DET_L1_WEIGHT", 0.40))
    config.JOINT_DET_L1_WEIGHT = float(getattr(config, "FT_DET_L1_WEIGHT", 0.40))
    config.JOINT_DET_LATENT_WEIGHT = float(getattr(config, "FT_DET_LATENT_WEIGHT", 0.05))
    config.JOINT_DET_DISTS_WEIGHT = float(getattr(config, "FT_DET_LPIPS_WEIGHT", 0.65))
    config.JOINT_DET_LPIPS_WEIGHT = float(getattr(config, "FT_DET_LPIPS_WEIGHT", 0.65))
    config.JOINT_DET_EDGE_WEIGHT = float(getattr(config, "FT_DET_EDGE_WEIGHT", 0.30))
    config.LOSS_GAN_WEIGHT = float(getattr(config, "FT_GAN_WEIGHT", 0.06))
    config.GAN_WARMUP_STEPS = int(getattr(config, "FT_GAN_WARMUP_STEPS", 1000))
    config.JOINT_GAN_MIN_D = float(getattr(config, "FT_GAN_MIN_D", 0.35))
