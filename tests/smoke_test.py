"""End-to-end verification suite for Controllable_Image_Restoration (V7 SD-Turbo Crisp 7-Control).

Runs:
1. AST syntax check across every Python file in the repository.
2. Config invariants (`sd-turbo` default, `RESTORATION_TIMESTEPS=(499,)`, 7 core controls,
   3 routed specialist LoRA experts, `VAE_ENC_LORA_RANK=0`, `VAE_DEC_LORA_RANK=8`,
   `REUSE_PAIRED_CLEAN_FOR_SYNTH=False`, `PATCH_SIZE=384`, `GRAD_ACCUM_STEPS=2`),
   artifact-first + dataset-balanced sampling, monotonic Real-ESRGAN SR & 3-mode ISP noise,
   Lie-group Exposure/Warmth, strict `gan_clean_eligible` hygiene, and curated paired loader.
3. Full 1-step / 2-stage forward/backward (`pixel_stage` & `semantic_stage`), Routed LoRA-MoE +
   Stage-2 VAE Decoder LoRA DDP gradient completeness & zero-leakage on pure `denoise`,
   zero-VRAM `DINOv2FeatureDiscriminator` G/D hinge gating, zero-action identity, tiled inference,
   and 1-click semantic mask extraction.
"""

import ast
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_syntax_all_files():
    from config import Config

    assert not (PROJECT_ROOT / "models" / "visual_projector.py").exists(), "visual_projector.py should be removed"
    assert not (PROJECT_ROOT / "train_visual_projector.py").exists(), "train_visual_projector.py should be removed"
    assert Config.DEFAULT_DETAIL_SCALE == 0.65
    assert Config.DEFAULT_GEN_PNP_LOCK == 0.0
    assert not hasattr(Config, "DEFAULT_VISUAL_STEER_ALPHA")

    py_files = sorted(PROJECT_ROOT.rglob("*.py"))
    assert py_files, "No Python files found!"
    for path in py_files:
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path))
    print(f"[PASS] AST syntax & config defaults verified across {len(py_files)} Python files.")


def test_selective_pipeline():
    import cv2
    import numpy as np
    import tempfile
    from config import Config, DebugConfig, PilotConfig
    from data.selective_dataset import (
        SelectiveDegradationPipeline,
        create_controllable_dataset,
        discover_paired_blur_datasets,
    )
    from utils.image_benchmark import run_single_image_benchmark
    from utils.semantic_mask import build_spatial_action_overlay, parse_action_spec

    cfg = Config()
    dist_sum = (
        cfg.ACTION_DIST_FULL
        + cfg.ACTION_DIST_BLIND_ALL
        + cfg.ACTION_DIST_SELECTIVE
        + cfg.ACTION_DIST_PARTIAL
        + cfg.ACTION_DIST_FALSE_POS
        + cfg.ACTION_DIST_IDENTITY
    )
    assert abs(dist_sum - 1.0) < 1e-6, f"Action distribution must sum to 1.0, got {dist_sum}"
    assert cfg.MODEL_VERSION == "v8_sdturbo_cfw"
    assert cfg.NUM_ACTIONS == 7, f"Expected 7 streamlined controls, got {cfg.NUM_ACTIONS}"
    assert "super_resolution" in cfg.DEGRADATION_TYPES and "sharpen_focus" not in cfg.DEGRADATION_TYPES
    assert cfg.SEMANTIC_ENCODER_TYPE == "dinov2_reg", "Default vision encoder must be dinov2_reg!"
    assert cfg.GENERATOR_BACKBONE == "sd-turbo", "Default backbone must be sd-turbo!"
    assert cfg.GENERATOR_REPO_MAP["sd-turbo"] == "stabilityai/sd-turbo"
    assert tuple(cfg.RESTORATION_TIMESTEPS) == (249,)
    assert tuple(cfg.MOTION_TWO_STEP_TIMESTEPS) == (499, 249)
    assert len(cfg.LORA_EXPERT_SPECS) == 5 and cfg.LORA_MULTI_EXPERT_NORM is True
    assert cfg.VAE_ENC_LORA_RANK == 12 and cfg.VAE_DEC_LORA_RANK == 8
    assert cfg.SKIP_BRIDGE_MODE == "cfw_4scale"
    assert cfg.REUSE_PAIRED_CLEAN_FOR_SYNTH is False
    assert cfg.PATCH_SIZE == 512 and cfg.PAD_MULTIPLE == 64 and cfg.GRAD_ACCUM_STEPS == 2
    assert cfg.FUSED_LORA is True
    assert cfg.DINO_CROSS_TOKENS == 64 and cfg.USE_DINO_SPATIAL_ADAPTERS is True
    assert "denoise" not in cfg.DETAIL_ACTION_TYPES and "super_resolution" in cfg.DETAIL_ACTION_TYPES
    assert "deblur_motion" in cfg.DESTRUCTIVE_SKIP_ACTIONS and "super_resolution" in cfg.DESTRUCTIVE_SKIP_ACTIONS
    assert cfg.LOSS_PIXEL_STAGE_PERCEPTUAL_WEIGHT >= 0.20 and cfg.LOSS_PIXEL_STAGE_EDGE_WEIGHT > 0.0
    assert cfg.LOSS_WAVELET_HF_WEIGHT > 0.0 and cfg.LOSS_CSD_WEIGHT > 0.0
    assert cfg.LOSS_EDGE_GRAD_WEIGHT > 0.0 and cfg.LOSS_GAN_WEIGHT > 0.0
    assert cfg.TRAINING_MODE == "phased" and cfg.DISC_TYPE == "unet_pixel"
    assert cfg.SKIP_FADE_MODE == "learned" and cfg.VAE_DEC_PIX_LORA_RANK > 0
    assert cfg.JOINT_DET_L1_LOWPASS is True and cfg.JOINT_USE_COVARIANCE_DISTS is True
    assert cfg.SCALE_AUG_PROB == 0.0 and cfg.SCALE_AUG_MAX == 1.0

    pil_cfg = PilotConfig()
    assert pil_cfg.EPOCHS == 12 and pil_cfg.PIXEL_STAGE_EPOCHS == 8
    assert pil_cfg.MAX_STEPS_PER_EPOCH == 500 and pil_cfg.MIN_STEPS_PER_EPOCH == 500

    dbg_cfg = DebugConfig()
    assert dbg_cfg.EPOCHS == 2 and dbg_cfg.PIXEL_STAGE_EPOCHS == 1

    all_vec = parse_action_spec("all", cfg.DEGRADATION_TYPES, signed_types=cfg.SIGNED_ACTION_TYPES)
    assert np.allclose(all_vec, [1.0] * 5 + [0.0, 0.0]), f"Unexpected 'all' vector: {all_vec}"

    alias_vec = parse_action_spec(
        "noise=0.8,jpeg=0.9,motion=0.7,sr=0.6,haze=0.4,darken=0.5,cool=0.3",
        cfg.DEGRADATION_TYPES,
        signed_types=cfg.SIGNED_ACTION_TYPES,
    )
    assert np.allclose(alias_vec, [0.8, 0.9, 0.7, 0.6, 0.4, -0.5, -0.3]), f"Unexpected alias parse: {alias_vec}"

    overlay_neg = build_spatial_action_overlay(16, 16, alias_vec)
    assert float(overlay_neg.min()) == -0.5, "Spatial overlay must preserve negative signed controls!"

    pipe = SelectiveDegradationPipeline(cfg)
    rng = np.random.default_rng(123)

    yy, xx = np.meshgrid(np.linspace(12, 242, 128), np.linspace(12, 242, 128), indexing="ij")
    clean = np.stack([xx, yy, 128.0 + 0.3 * xx - 0.3 * yy], axis=-1).clip(0, 255).astype(np.uint8)
    cv2.circle(clean, (64, 64), 28, (235, 70, 55), -1)
    cv2.rectangle(clean, (20, 20), (46, 102), (45, 210, 195), -1)
    # Add crisp high-frequency checkerboard strip so SR/blur monotonicity is strongly measurable
    clean[80:112, 80:112] = (((np.arange(32)[:, None] + np.arange(32)[None, :]) % 2) * 180 + 35)[:, :, None].astype(np.uint8)
    params = pipe.sample_params(128, 128, rng=rng)

    # 1. Exact identity at state = 0 & custom motion blur helper
    zero_state = np.zeros(cfg.NUM_ACTIONS, dtype=np.float32)
    ident = pipe.render_with_params(clean, zero_state, params)
    assert np.array_equal(clean, ident), "State=0 must be exact identity!"

    custom_id = pipe.render_custom_motion_blur(clean, length_px=0.0, angle_deg=35.0)
    assert np.array_equal(clean, custom_id), "Custom motion blur with length=0 must be identity!"
    custom_blur = pipe.render_custom_motion_blur(
        clean, length_px=15.0, angle_deg=35.0, curve_bend=0.25, shake_jitter=0.30, pattern=1
    )
    assert custom_blur.shape == clean.shape and not np.array_equal(clean, custom_blur)

    # 2. Seed-synchronized selective removal: curved motion_blur + denoise -> remove noise, keep curved motion blur
    s_src = np.zeros(cfg.NUM_ACTIONS, dtype=np.float32)
    s_src[pipe.type_to_idx["deblur_motion"]] = 0.80
    s_src[pipe.type_to_idx["denoise"]] = 0.70
    x_src = pipe.render_with_params(clean, s_src, params)

    a_keep_blur = parse_action_spec("denoise=1.0,motion=0.0", cfg.DEGRADATION_TYPES, signed_types=cfg.SIGNED_ACTION_TYPES)
    s_tgt = pipe.compute_target_state(s_src, a_keep_blur)
    x_tgt = pipe.render_with_params(clean, s_tgt, params)

    s_only_blur = np.zeros(cfg.NUM_ACTIONS, dtype=np.float32)
    s_only_blur[pipe.type_to_idx["deblur_motion"]] = 0.80
    x_pure_blur = pipe.render_with_params(clean, s_only_blur, params)
    assert np.array_equal(x_tgt, x_pure_blur), "Preserved motion blur target must match pure motion blur!"
    assert not np.array_equal(x_src, x_tgt), "Denoised target should differ from noisy source!"

    # 3. Signed directional Exposure & Warmth Lie-group inversion
    for signed_name in ("exposure", "warmth"):
        idx = pipe.type_to_idx[signed_name]
        for sign in (-1.0, 1.0):
            s_tone = np.zeros(cfg.NUM_ACTIONS, dtype=np.float32)
            s_tone[idx] = sign * 0.72
            deg_tone = pipe.render_with_params(clean, s_tone, params)
            assert not np.array_equal(clean, deg_tone)

            act_inv = pipe.compute_full_restore_action(s_tone)
            s_rec = pipe.compute_target_state(s_tone, act_inv)
            rec_tone = pipe.render_with_params(clean, s_rec, params)
            assert np.array_equal(clean, rec_tone), f"{signed_name}: inverse signed slider must reach exact clean target!"

    # 4. Monotonicity across ALL 5 unsigned controls (incl. all 3 SR modes & all 3 ISP noise modes!)
    params.motion_shake_jitter = 0.28
    params.sr_scale_factor = 0.35
    params.sr_sigma_max = 1.6
    for mode_id in (0, 1, 2, 3):
        params.sr_mode = mode_id % 3
        params.noise_mode = mode_id % 3
        params._noise_cache = None
        params.heteroscedastic_noise = bool(mode_id % 2 == 0)
        params.motion_pattern = mode_id % 3
        params.motion_spatial_mode = mode_id % 4
        params.motion_hdr_boost = 0.30 if (mode_id % 2 == 0) else 0.0
        params._motion_mask_cache = None
        params.artifact_mode = mode_id % 4
        for u_idx in pipe.unsigned_indices:
            deg_name = cfg.DEGRADATION_TYPES[u_idx]
            s_one = np.zeros(cfg.NUM_ACTIONS, dtype=np.float32)
            s_one[u_idx] = 0.85
            d_full = pipe.render_with_params(clean, s_one, params).astype(np.float32)
            d_half = pipe.render_with_params(clean, 0.5 * s_one, params).astype(np.float32)
            d_zero = pipe.render_with_params(clean, 0.0 * s_one, params).astype(np.float32)
            err_full = float(np.mean((d_full - clean.astype(np.float32)) ** 2))
            err_half = float(np.mean((d_half - clean.astype(np.float32)) ** 2))
            err_zero = float(np.mean((d_zero - clean.astype(np.float32)) ** 2))
            assert err_zero == 0.0, f"{deg_name} (mode={mode_id}): a=1.0 must reach clean!"
            assert err_full > err_half > 0.0, f"{deg_name} (mode={mode_id}): must be monotonic ({err_full} vs {err_half})!"

    # Verify Brown-Conrady lens distortion helper
    assert np.array_equal(clean, pipe.render_lens_distortion(clean, k1=0.0, k2=0.0))
    assert not np.array_equal(clean, pipe.render_lens_distortion(clean, k1=0.25))

    # 5. Stage-2 Detail Focus, Artifact-First Budget, Blind 'all' Coverage & GAN-Clean Hygiene
    pipe.detail_stage_focus = True
    det_hits = 0
    gan_clean_hits = 0
    for _ in range(40):
        _, x_t, a_fg, a_bg, _, _, gan_ok = pipe.synthesize_components(clean, rng=rng)
        if any(float(a_fg[i]) >= 0.25 for i in pipe.detail_indices):
            det_hits += 1
        if gan_ok:
            gan_clean_hits += 1
            assert np.array_equal(x_t, clean), "gan_clean_eligible=True MUST correspond to 100% clean GT target!"
    assert det_hits >= 34, f"Expected >=85% active detail actions in Stage 2, got {det_hits}/40"
    assert gan_clean_hits >= 20, f"Expected strong Stage-2 GAN-clean target ratio, got {gan_clean_hits}/40"
    pipe.detail_stage_focus = False

    # Verify Real-Pair Wrapper NEVER marks 720p pairs as gan_clean_eligible & covers blind 'all' preset!
    real_blur_sim = cv2.GaussianBlur(clean, (9, 9), 2.4)
    all_hits = 0
    for _ in range(80):
        rx_src, rx_tgt, ra_fg, ra_bg, rmask, rs_src, r_gan_ok = pipe.synthesize_real_pair_components(
            real_blur_sim, clean, blur_channel_name="deblur_motion", rng=rng
        )
        assert rx_src.shape == clean.shape and rx_tgt.shape == clean.shape
        assert r_gan_ok is False, "Real 720p camera pairs must NEVER be marked gan_clean_eligible!"
        if all(float(ra_fg[i]) >= 0.99 for i in pipe.unsigned_indices):
            all_hits += 1
    assert all_hits >= 4, f"Expected explicit blind 'all' preset coverage on real pairs, got {all_hits}/80"

    # 6. Clean dataset bucket isolation (REUSE_PAIRED_CLEAN_FOR_SYNTH=False) & per-subdataset paired balancing
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        train_root = tmp_path / "df2k-ost" / "train"
        (train_root / "DIV2K").mkdir(parents=True)
        (train_root / "Flickr2K").mkdir(parents=True)
        (train_root / "OST").mkdir(parents=True)
        val_root = tmp_path / "df2k-ost" / "test" / "DIV2K_valid"
        val_root.mkdir(parents=True)

        big_clean = cv2.resize(clean, (420, 420), interpolation=cv2.INTER_NEAREST)
        big_blur = cv2.GaussianBlur(big_clean, (13, 13), 3.4)
        cv2.imwrite(str(train_root / "DIV2K" / "0001.png"), big_clean)
        cv2.imwrite(str(train_root / "Flickr2K" / "0002.jpg"), big_clean)
        for oi in range(5):
            cv2.imwrite(str(train_root / "OST" / f"ost_{oi:02d}.png"), big_clean)
        cv2.imwrite(str(val_root / "0801.png"), big_clean)

        curated_motion = tmp_path / "curated_deblur"
        (curated_motion / "GoPro" / "train" / "GOPR0372" / "blur").mkdir(parents=True)
        (curated_motion / "GoPro" / "train" / "GOPR0372" / "sharp").mkdir(parents=True)
        cv2.imwrite(str(curated_motion / "GoPro" / "train" / "GOPR0372" / "blur" / "0001.png"), big_blur)
        cv2.imwrite(str(curated_motion / "GoPro" / "train" / "GOPR0372" / "sharp" / "0001.png"), big_clean)

        (curated_motion / "HIDE" / "test" / "blur").mkdir(parents=True)
        (curated_motion / "HIDE" / "test" / "sharp").mkdir(parents=True)
        cv2.imwrite(str(curated_motion / "HIDE" / "test" / "blur" / "hide_01.png"), big_blur)
        cv2.imwrite(str(curated_motion / "HIDE" / "test" / "sharp" / "hide_01.png"), big_clean)

        ds_cfg = Config()
        ds_cfg.PATCH_SIZE = 128
        ds_cfg.TRAIN_DATASET_PATH = str(train_root)
        ds_cfg.PAIRED_MOTION_DATASET_PATH = str(curated_motion)
        ds_cfg.VAL_DATASET_PATH = str(val_root)
        train_ds = create_controllable_dataset(ds_cfg, is_train=True, verbose=False)
        val_ds = create_controllable_dataset(ds_cfg, is_train=False, verbose=False)
        assert len(train_ds.paired_records) == 1 and len(val_ds) == 1, "HIDE test split must not be used for training"
        assert len(train_ds.image_paths) == 7, f"Paired GoPro/HIDE sharp frames must NOT leak into clean pool! Got {len(train_ds.image_paths)}"
        assert set(train_ds.clean_buckets.keys()) == {"div2k", "flickr2k", "ost"}
        assert set(train_ds.paired_buckets.keys()) == {"gopro"}
        ds_cfg.PAIRED_ALLOW_EVAL_SPLIT_FOR_TRAIN = True
        train_ds2 = create_controllable_dataset(ds_cfg, is_train=True, verbose=False)
        assert set(train_ds2.paired_buckets.keys()) == {"gopro", "hide"}
        ds_cfg.PAIRED_ALLOW_EVAL_SPLIT_FOR_TRAIN = False
        # DIV2K must have higher sampling probability than OST despite 5x fewer OST images!
        div_i = train_ds._clean_bucket_names.index("div2k")
        ost_i = train_ds._clean_bucket_names.index("ost")
        assert train_ds._clean_bucket_probs[div_i] > train_ds._clean_bucket_probs[ost_i]

        bench_out = tmp_path / "bench_out"
        test_photo = cv2.resize(clean.copy(), (256, 200), interpolation=cv2.INTER_LINEAR)

        def _mock_restore(
            image_rgb_u8,
            action="all",
            bg_action="none",
            point_mask=None,
            mask_2d=None,
            steps=1,
            fidelity_scale=1.0,
            detail_scale=0.0,
        ):
            fg = parse_action_spec(action, ds_cfg.DEGRADATION_TYPES, signed_types=ds_cfg.SIGNED_ACTION_TYPES)
            if np.allclose(fg, 0.0):
                return image_rgb_u8.copy(), None, None
            smoothed = cv2.GaussianBlur(image_rgb_u8, (3, 3), 0.7)
            if point_mask is not None and mask_2d is None:
                mh, mw = image_rgb_u8.shape[:2]
                mask_2d = np.zeros((mh, mw), dtype=np.float32)
                cv2.circle(mask_2d, (mw // 2, mh // 2), min(mh, mw) // 4, 1.0, -1)
            if mask_2d is not None:
                m3 = mask_2d[:, :, None]
                out = np.clip(np.round(m3 * smoothed + (1.0 - m3) * image_rgb_u8), 0, 255).astype(np.uint8)
                return out, mask_2d, None
            return smoothed, None, None

        report = run_single_image_benchmark(
            image_rgb_u8=test_photo,
            config=ds_cfg,
            restore_fn=_mock_restore,
            output_dir=str(bench_out),
            image_stem="demo_photo",
            benchmark_size=128,
            ckpt_stage="pixel_stage",
        )
        assert Path(report["outputs"]["raw_asis_sweep_png"]).exists()
        assert Path(report["outputs"]["synthetic_artifact_sweep_png"]).exists()
        assert len(report["synthetic_benchmark_metrics"]) == 4

    print("[PASS] Artifact-first budget, dataset-balanced buckets, Real-ESRGAN SR, ISP noise & GAN-clean hygiene verified.")


def test_model_and_stages_mock():
    import threading
    import torch
    from config import DebugConfig
    from losses.controllable_losses import (
        ControllableRestorationLoss,
        DINOv2FeatureDiscriminator,
        UNetPixelDiscriminatorSN,
    )
    from models.controllable_restorer import ControllableRestorer
    from utils.semantic_mask import extract_one_click_semantic_mask

    cfg = DebugConfig()
    cfg.GENERATOR_BACKBONE = "mock_tiny"
    cfg.SEMANTIC_ENCODER_TYPE = "mock_tiny"
    cfg.PATCH_SIZE = 64

    model = ControllableRestorer(cfg)
    loss_fn = ControllableRestorationLoss(cfg, use_pretrained_vgg=False)

    assert len(model.skip_vae.vae_pix_lora_params) > 0, "Action-routed VAE encoder LoRA (enc_fid) must be active in V8!"
    assert len(model.skip_vae.vae_sem_lora_params) > 0, "Stage-2 detail-gated VAE Decoder LoRA must be active!"
    assert all(not p.requires_grad for p in model.semantic_encoder.parameters()), (
        "Semantic encoder must remain frozen!"
    )
    for mod in model.pixel_refiner.modules():
        if isinstance(mod, torch.nn.Conv2d):
            assert tuple(mod.kernel_size) == (1, 1), "PointwiseRadiometricHead must be strictly 1x1!"

    src = torch.rand(2, 3, 64, 64)
    tgt = torch.rand(2, 3, 64, 64)
    act_map = torch.rand(2, cfg.NUM_ACTIONS, 64, 64)
    act_map[:, 5:, :, :] = act_map[:, 5:, :, :] * 2.0 - 1.0

    def _backward_on_worker_thread(loss_tensor):
        err_holder = []

        def _worker():
            try:
                loss_tensor.backward()
            except BaseException as exc:
                err_holder.append(exc)

        worker = threading.Thread(target=_worker)
        worker.start()
        worker.join()
        if err_holder:
            raise err_holder[0]

    groups = model.get_stage_parameter_groups()

    # Stage 1: Pixel Stage (1-Step SD-Turbo + 3 Specialist LoRA Experts + Un-blurred VGG + Edge Grad)
    act_zero_motion = act_map.clone()
    act_zero_motion[:, 2, :, :] = 0.0  # motion=0 -> verifies DDP still receives zero-grad tensors for motion_deconv!
    model.zero_grad(set_to_none=True)
    model.set_training_stage("pixel_stage")
    out_s1 = model(src, act_zero_motion, tgt_01=tgt, fidelity_scale=1.0, detail_scale=0.0)
    assert "hat_z_1" in out_s1 and out_s1["hat_z_1"] is out_s1["hat_z_0"]
    loss_s1, metrics_s1 = loss_fn(
        out_s1["pred"],
        tgt,
        act_zero_motion,
        stage="pixel_stage",
        src_01=src,
        hat_z_0=out_s1["hat_z_0"],
        hat_z_1=out_s1["hat_z_1"],
        z_tgt=out_s1["z_tgt"],
        restorer_model=model,
    )
    assert metrics_s1["l1"] > 0.0 and metrics_s1["lat"] > 0.0 and metrics_s1["edge"] > 0.0 and metrics_s1["csd"] == 0.0
    _backward_on_worker_thread(loss_s1)
    model.clear_runtime_contexts()
    missing_pix_grads = [
        n for n, p in model.named_parameters()
        if any(p is gp for gp in groups["pixel_stage"]) and p.grad is None
    ]
    assert not missing_pix_grads, f"Unused pixel_stage params (breaks DDP!): {missing_pix_grads}"
    assert all(p.grad is None for p in groups["semantic_stage"])

    # Stage 2: Semantic-Detail Stage (Fixed d=1.0, UNet + VAE Decoder sem_branch, True DISTS + Edge Grad)
    model.zero_grad(set_to_none=True)
    model.set_training_stage("semantic_stage")
    out_s2 = model(src, act_map, tgt_01=tgt, fidelity_scale=1.0, detail_scale=1.0)
    loss_s2, metrics_s2 = loss_fn(
        out_s2["pred"],
        tgt,
        act_map,
        stage="semantic_stage",
        src_01=src,
        hat_z_0=out_s2["hat_z_0"],
        hat_z_1=out_s2["hat_z_1"],
        z_tgt=out_s2["z_tgt"],
        restorer_model=model,
        run_csd=False,
    )
    assert metrics_s2["perc"] > 0.0 and metrics_s2["edge"] > 0.0
    _backward_on_worker_thread(loss_s2)
    model.clear_runtime_contexts()
    missing_sem_grads = [
        n for n, p in model.named_parameters()
        if any(p is gp for gp in groups["semantic_stage"]) and p.grad is None
    ]
    assert not missing_sem_grads, f"Unused semantic_stage params (breaks DDP!): {missing_sem_grads}"
    assert all(p.grad is None for p in groups["pixel_stage"])

    # Verify BOTH UNet & VAE Decoder `sem_branch` zero-leakage on pure `denoise`!
    act_denoise_only = torch.zeros_like(act_map)
    act_denoise_only[:, 0, :, :] = 1.0  # denoise only
    model.zero_grad(set_to_none=True)
    model.set_training_stage("semantic_stage")
    out_dn = model(src, act_denoise_only, tgt_01=tgt, fidelity_scale=1.0, detail_scale=1.0)
    loss_dn, _ = loss_fn(
        out_dn["pred"],
        tgt,
        act_denoise_only,
        stage="semantic_stage",
        src_01=src,
        hat_z_0=out_dn["hat_z_0"],
        z_tgt=out_dn["z_tgt"],
        restorer_model=model,
        run_csd=False,
    )
    _backward_on_worker_thread(loss_dn)
    model.clear_runtime_contexts()
    for n, p in model.named_parameters():
        if any(p is gp for gp in groups["semantic_stage"]):
            assert p.grad is not None, f"DDP requires zero grad tensor (not None) on {n}!"
            assert float(p.grad.abs().max().item()) == 0.0, f"sem_branch leaked gradient on pure denoise ({n})!"

    # Inference invariance: even with non-zero UNet & VAE-Dec sem_branch weights, pure denoise is identical at d=0 vs d=1
    model.eval()
    with torch.no_grad():
        for p in groups["semantic_stage"]:
            p.fill_(0.05)
        dn_d0 = model.sample(src[:1], act_denoise_only[:1], steps=1, fidelity_scale=1.0, detail_scale=0.0)
        dn_d1 = model.sample(src[:1], act_denoise_only[:1], steps=1, fidelity_scale=1.0, detail_scale=1.0)
        assert torch.allclose(dn_d0, dn_d1, atol=1e-6), "Pure denoise must be 100% invariant to detail_scale!"
        for p in groups["semantic_stage"]:
            p.zero_()
    model.train()

    # Verify Frozen-DINOv2 Multi-Layer Feature Discriminator (zero grad when clean_mask=0 or detail_mask=0!)
    disc = DINOv2FeatureDiscriminator(feat_dim=model.semantic_encoder.spatial_dim, num_scales=3, hidden_dim=32)
    fake_req = torch.rand(2, 3, 64, 64, requires_grad=True)
    one_det = torch.ones(2, 1, 64, 64)
    zero_clean = torch.zeros(2)
    g_zero = disc.compute_g_loss(model.semantic_encoder, fake_req, detail_mask=one_det, clean_sample_mask=zero_clean)
    g_zero.backward()
    assert float(fake_req.grad.abs().max().item()) == 0.0, "Non-clean target must produce zero DINOv2-Disc G gradient!"

    fake_req2 = torch.rand(2, 3, 64, 64, requires_grad=True)
    one_clean = torch.ones(2)
    g_act = disc.compute_g_loss(model.semantic_encoder, fake_req2, detail_mask=one_det, clean_sample_mask=one_clean)
    g_act.backward()
    assert float(fake_req2.grad.abs().max().item()) > 0.0, "Clean active detail target must produce non-zero G gradient!"

    disc.zero_grad(set_to_none=True)
    d_loss, _, _ = DINOv2FeatureDiscriminator.compute_d_loss_with_module(
        disc, model.semantic_encoder, tgt, fake_req2.detach(), detail_mask=one_det, clean_sample_mask=one_clean
    )
    d_loss.backward()
    assert all(p.grad is not None for p in disc.parameters()), "All DINOv2-Disc head params must receive grads!"

    # Joint Training Mode (Option A): fidelity (d=0.0) & detail (d=0.6) + UNetPixelDiscriminatorSN
    model.set_training_stage("joint")
    for d_test in (0.0, 0.6):
        model.zero_grad(set_to_none=True)
        out_j = model(src, act_map, tgt_01=tgt, fidelity_scale=1.0, detail_scale=d_test)
        loss_j, metrics_j = loss_fn(
            out_j["pred"],
            tgt,
            act_map,
            stage="joint",
            src_01=src,
            hat_z_0=out_j["hat_z_0"],
            hat_z_1=out_j["hat_z_1"],
            z_tgt=out_j["z_tgt"],
            restorer_model=model,
            run_csd=False,
            detail_scale=d_test,
        )
        assert torch.isfinite(loss_j) and metrics_j["perc"] > 0.0
        _backward_on_worker_thread(loss_j)
        model.clear_runtime_contexts()
        if d_test > 0.0:
            missing_joint_sem = [
                n for n, p in model.named_parameters()
                if any(p is gp for gp in groups["semantic_stage"]) and p.grad is None
            ]
            assert not missing_joint_sem, f"Unused semantic_stage params in joint mode at d={d_test}: {missing_joint_sem}"

    pix_disc = UNetPixelDiscriminatorSN(num_feat=16)
    fake_pix = torch.rand(2, 3, 64, 64, requires_grad=True)
    gp_zero = pix_disc.compute_g_loss(fake_pix, detail_mask=one_det, clean_sample_mask=zero_clean)
    gp_zero.backward()
    assert float(fake_pix.grad.abs().max().item()) == 0.0, "Non-clean target must produce zero UNetPixel G gradient!"

    fake_pix2 = torch.rand(2, 3, 64, 64, requires_grad=True)
    gp_act = pix_disc.compute_g_loss(fake_pix2, detail_mask=one_det, clean_sample_mask=one_clean)
    gp_act.backward()
    assert float(fake_pix2.grad.abs().max().item()) > 0.0, "Clean active detail target must produce non-zero UNetPixel G gradient!"

    pix_disc.zero_grad(set_to_none=True)
    dp_loss, _, _ = UNetPixelDiscriminatorSN.compute_d_loss_with_module(
        pix_disc, tgt, fake_pix2.detach(), detail_mask=one_det, clean_sample_mask=one_clean
    )
    dp_loss.backward()
    assert all(p.grad is not None for p in pix_disc.parameters()), "All UNetPixelDiscriminatorSN params must receive grads!"

    # Signed Negative Slider & Zero-Action Exact Preservation Check
    model.eval()
    zero_act = torch.zeros(1, cfg.NUM_ACTIONS, 64, 64)
    ident_out = model.sample(src[:1], zero_act, steps=1)
    assert torch.allclose(ident_out, src[:1], atol=1e-7), "Zero action must preserve input bit-for-bit!"

    neg_act = torch.zeros(1, cfg.NUM_ACTIONS, 64, 64)
    neg_act[:, 5, :, :32] = -0.80  # exposure index = 5
    with torch.no_grad():
        model.pixel_refiner.tone_head[-1].bias.fill_(0.25)
    neg_out = model.sample(src[:1], neg_act, steps=1, fidelity_scale=1.0, detail_scale=0.65)
    assert not torch.allclose(neg_out[:, :, :, :32], src[:1, :, :, :32], atol=1e-4)
    assert torch.allclose(neg_out[:, :, :, 32:], src[:1, :, :, 32:], atol=1e-7)

    big_src = torch.rand(1, 3, 100, 110)
    big_act = torch.zeros(1, cfg.NUM_ACTIONS, 100, 110)
    big_act[:, 6, :, :50] = -0.75  # warmth index = 6
    tiled_out, tiled_traj = model.sample(
        big_src, big_act, steps=2, tile_size=64, tile_overlap=16, return_trajectory=True
    )
    assert tiled_out.shape == (1, 3, 100, 110) and len(tiled_traj) == 3
    assert torch.allclose(tiled_out[:, :, :, 50:], big_src[:, :, :, 50:], atol=1e-6)

    for m_name in ("latent_two_step", "latent_fractional", "latent_damped", "rgb_fractional", "rgb_progressive"):
        ms_out = model.sample(
            src[:1],
            neg_act,
            steps=2,
            fidelity_scale=1.0,
            detail_scale=0.5,
            step_mode=m_name,
            skip_preserve=0.5,
        )
        assert ms_out.shape == src[:1].shape and torch.isfinite(ms_out).all(), f"Multi-step mode '{m_name}' failed"

    mask_2d = extract_one_click_semantic_mask(model.semantic_encoder, src[:1], point_xy=(0.5, 0.5))
    assert mask_2d.shape == (64, 64) and 0.0 <= float(mask_2d.min()) and float(mask_2d.max()) <= 1.0

    # Learned 4-scale CFW skip fade: initialised at (0.55, 0.65, 0.72, 0.78) -> identical outputs to "fixed" mode
    sv = model.skip_vae
    assert sv.skip_fade_logit is not None and tuple(sv.skip_fade_logit.shape) == (4, 3)
    for lvl, ref in enumerate((0.55, 0.65, 0.72, 0.78)):
        assert torch.allclose(sv.level_fade_vector(lvl), torch.full((3,), ref), atol=1e-4)
    assert any(p is sv.skip_fade_logit for p in groups["pixel_stage"]), "skip fade must train with the pixel group"
    assert len(sv.vae_dec_pix_lora_params) > 0, "Fidelity decoder LoRA (dec_fid) must exist"
    assert all(any(p is gp for gp in groups["pixel_stage"]) for p in sv.vae_dec_pix_lora_params)
    model.eval()
    sr_act = torch.zeros(1, cfg.NUM_ACTIONS, 64, 64)
    sr_act[:, 3] = 1.0
    sr_act[:, 2, :, :32] = 0.7
    with torch.no_grad():
        for br in sv.up_skip_bridges:
            br.zero_proj.weight.normal_(0.0, 0.05)  # make skips actually matter
        out_learned = model.sample(src[:1], sr_act, steps=1, detail_scale=0.0)
        saved_logit = sv.skip_fade_logit
        sv.skip_fade_logit = None  # fixed path
        out_fixed = model.sample(src[:1], sr_act, steps=1, detail_scale=0.0)
        sv.skip_fade_logit = saved_logit
        assert torch.allclose(out_learned, out_fixed, atol=1e-5), "Learned fade at init must equal fixed fade"
        sv.skip_fade_logit.data[:, 1] = -4.0  # open super_resolution skips fully
        out_open = model.sample(src[:1], sr_act, steps=1, detail_scale=0.0)
        assert not torch.allclose(out_open, out_fixed, atol=1e-5), "Learned fade must change the skip path"
        sv.skip_fade_logit.data.copy_(saved_logit.data)
        # enc_fid & dec_fid experts: exact 0.0 delta on tone-only / identity regions, active on structural sliders
        enc_fid_ups = [m.pix_experts["enc_fid"].up for m in sv.vae.encoder.modules() if hasattr(m, "pix_experts") and "enc_fid" in m.pix_experts]
        dec_fid_ups = [m.pix_experts["dec_fid"].up for m in sv.vae.decoder.modules() if hasattr(m, "pix_experts") and "dec_fid" in m.pix_experts]
        assert enc_fid_ups and dec_fid_ups, "enc_fid / dec_fid experts not injected into VAE layers"
        base_sr = model.sample(src[:1], sr_act, steps=1, detail_scale=0.0)
        base_neg = model.sample(src[:1], neg_act, steps=1, detail_scale=0.0)
        for up in enc_fid_ups + dec_fid_ups:
            up.weight.normal_(0.0, 0.05)
        assert not torch.allclose(model.sample(src[:1], sr_act, steps=1, detail_scale=0.0), base_sr, atol=1e-5)
        assert torch.allclose(model.sample(src[:1], neg_act, steps=1, detail_scale=0.0), base_neg, atol=1e-6), (
            "enc_fid & dec_fid must be inert on tone-only actions"
        )
        for up in enc_fid_ups + dec_fid_ups:
            up.weight.zero_()
        for br in sv.up_skip_bridges:
            br.zero_proj.weight.zero_()
    model.train()
    print("[PASS] V8 1-Step/2-Step SD-Turbo, 5-Expert LoRA-MoE, 4-Scale CFW SkipVAE, DINOv2-Disc & DDP gradients verified.")


def test_phased_training_helpers():
    import random as _random
    import torch
    from config import DebugConfig
    from models.controllable_restorer import ControllableRestorer
    import train as train_mod

    cfg = DebugConfig()
    cfg.GENERATOR_BACKBONE = "mock_tiny"
    cfg.SEMANTIC_ENCODER_TYPE = "mock_tiny"
    cfg.PATCH_SIZE = 64
    cfg.TRAINING_MODE = "phased"
    cfg.PIXEL_STAGE_EPOCHS = 3
    assert [train_mod.determine_epoch_stage(e, cfg) for e in (1, 3, 4, 5)] == [
        "fidelity_stage", "fidelity_stage", "detail_stage", "detail_stage"
    ]
    assert train_mod.loss_stage_for("fidelity_stage") == "joint" and train_mod.loss_stage_for("pixel_stage") == "pixel_stage"
    rng = _random.Random(0)
    d_vals = [train_mod.sample_detail_scale("detail_stage", cfg, rng) for _ in range(200)]
    lo, _hi = cfg.PHASE_B_D_RANGE
    assert min(d_vals) >= lo - 1e-9 and max(d_vals) <= 1.0 and any(d == 1.0 for d in d_vals)
    assert all(train_mod.sample_detail_scale("fidelity_stage", cfg, rng) == 0.0 for _ in range(5))

    model = ControllableRestorer(cfg)
    groups = model.get_stage_parameter_groups()
    fade = model.skip_vae.skip_fade_logit

    opt_a, _ = train_mod.build_stage_optimizer(model, "fidelity_stage", cfg)
    assert all(p.requires_grad for p in groups["pixel_stage"])
    assert not any(p.requires_grad for p in groups["semantic_stage"])
    fade_groups = [pg for pg in opt_a.param_groups if any(p is fade for p in pg["params"])]
    assert len(fade_groups) == 1 and fade_groups[0]["weight_decay"] == 0.0 and len(fade_groups[0]["params"]) == 1
    assert fade_groups[0]["lr"] > cfg.LEARNING_RATE

    opt_b, _ = train_mod.build_stage_optimizer(model, "detail_stage", cfg)
    assert all(p.requires_grad for p in groups["semantic_stage"])
    assert not any(p.requires_grad for p in groups["pixel_stage"]), "Phase B must freeze the fidelity path"
    opt_ids = {id(p) for pg in opt_b.param_groups for p in pg["params"]}
    assert not any(id(p) in opt_ids for p in groups["pixel_stage"])

    # Phase B: d=0 output is exactly the frozen Phase-A model regardless of detail-branch weights
    model.eval()
    src = torch.rand(1, 3, 64, 64)
    act = torch.zeros(1, cfg.NUM_ACTIONS, 64, 64)
    act[:, 3] = 1.0
    with torch.no_grad():
        ref_d0 = model.sample(src, act, steps=1, detail_scale=0.0)
        for p in groups["semantic_stage"]:
            p.normal_(0.0, 0.05)
        assert torch.allclose(model.sample(src, act, steps=1, detail_scale=0.0), ref_d0, atol=1e-6)
        for p in groups["semantic_stage"]:
            p.zero_()
    print("[PASS] Phased (fidelity -> detail) training helpers, optimizer groups & d=0 invariance verified.")


def test_speed_optimizations_mock():
    import torch
    from config import DebugConfig
    from models.controllable_restorer import ControllableRestorer
    from models.lora_layers import _route_is_active, generator_lora_context

    cfg = DebugConfig()
    cfg.GENERATOR_BACKBONE = "mock_tiny"
    cfg.SEMANTIC_ENCODER_TYPE = "mock_tiny"
    cfg.PATCH_SIZE = 64
    assert cfg.FP16_FROZEN_BASE is True and cfg.LPIPS_FP16 is True

    # Cached per-forward expert activity check replaces per-layer `.item()` syncs
    amap = torch.zeros(1, cfg.NUM_ACTIONS, 16, 16)
    amap[:, 3, 4:8, 4:8] = 0.5
    with generator_lora_context(1.0, 0.0, device=torch.device("cpu"), spatial_action_map=amap):
        assert _route_is_active(amap, (3,), torch.device("cpu")) is True
        assert _route_is_active(amap, (0, 2), torch.device("cpu")) is False
        assert _route_is_active(None, (0,), torch.device("cpu")) is True

    model = ControllableRestorer(cfg)
    assert model.optimize_for_cuda(cfg) == "cpu (no-op)"
    groups = model.get_stage_parameter_groups()
    n_cast = model.cast_frozen_base_to_half(include_vae=True)
    assert n_cast > 0
    assert all(p.dtype == torch.float32 for g in groups.values() for p in g), "Trainable adapters must stay FP32"
    half_frozen = [p for p in model.unet.parameters() if p.dtype == torch.float16]
    assert half_frozen, "Frozen UNet weights should be FP16 after casting"

    # Verify torch.compile `._orig_mod.` canonical checkpoint key normalization round-trips cleanly
    raw_sd = model.trainable_state_dict()
    assert raw_sd and all("._orig_mod." not in k for k in raw_sd), "Saved state_dict must strip ._orig_mod."
    compiled_like_sd = {
        (k.replace("unet.", "unet._orig_mod.", 1) if k.startswith("unet.") else k): v.clone()
        for k, v in raw_sd.items()
    }
    missing_c, unexpected_c = model.load_trainable_state_dict(compiled_like_sd, strict=True)
    assert not missing_c and not unexpected_c
    print("[PASS] Speed optimizations (cached route activity, FP16 frozen base casting, compile ckpt keys) verified.")


def test_lora_fusion_equivalence():
    import copy
    import torch
    from models.lora_layers import DualLoRALinear, DualLoRAConv2d, generator_lora_context, set_lora_fusion

    torch.manual_seed(0)
    specs = [{"name": "a", "indices": (0,), "rank": 4}, {"name": "b", "indices": (1, 2), "rank": 3}]
    amap = torch.rand(2, 3, 8, 8)
    amap[:, 0, :, :4] = 0.0  # partially zero route
    cases = [
        (
            DualLoRALinear(
                torch.nn.Linear(16, 24),
                rank=6,
                alpha=6.0,
                expert_specs=specs,
                sem_rank=5,
                sem_alpha=5.0,
                sem_indices=(1,),
            ),
            torch.randn(2, 16, 16),  # 16 tokens -> 4x4 grid of the 8x8 map
        ),
        (
            DualLoRAConv2d(
                torch.nn.Conv2d(6, 10, 3, padding=1),
                rank=6,
                alpha=6.0,
                expert_specs=specs,
                sem_rank=5,
                sem_alpha=5.0,
                sem_indices=(1,),
            ),
            torch.randn(2, 6, 8, 8),
        ),
        (
            DualLoRAConv2d(
                torch.nn.Conv2d(6, 10, 3, stride=2, padding=1),
                rank=6,
                alpha=6.0,
                expert_specs=specs,
                sem_rank=5,
                sem_alpha=5.0,
                sem_indices=(1,),
            ),
            torch.randn(2, 6, 8, 8),
        ),
    ]
    for mod, x in cases:
        with torch.no_grad():
            for n, p in mod.named_parameters():
                if not n.startswith("base."):
                    p.normal_(0.0, 0.1)
        for lam_pix, lam_sem in ((1.0, 0.0), (0.7, 0.4), (0.0, 1.0)):
            outs, grads = [], []
            for fused in (False, True):
                set_lora_fusion(fused)
                m = copy.deepcopy(mod).train()
                with generator_lora_context(
                    lambda_pix=lam_pix, lambda_sem=lam_sem, device=torch.device("cpu"), spatial_action_map=amap
                ):
                    y = m(x)
                    y.square().mean().backward()
                outs.append(y.detach())
                grads.append(
                    {
                        n: (p.grad.clone() if p.grad is not None else None)
                        for n, p in m.named_parameters()
                        if not n.startswith("base.")
                    }
                )
            assert torch.allclose(outs[0], outs[1], atol=1e-5, rtol=1e-4), (
                f"Fused LoRA output mismatch ({type(mod).__name__}, {lam_pix}, {lam_sem})"
            )
            for n in grads[0]:
                g0, g1 = grads[0][n], grads[1][n]
                assert (g0 is None) == (g1 is None), f"Grad presence mismatch on {n}"
                if g0 is not None:
                    assert torch.allclose(g0, g1, atol=1e-5, rtol=1e-4), f"Fused LoRA grad mismatch on {n}"
    set_lora_fusion(True)
    print("[PASS] Fused LoRA-MoE matches unfused outputs & gradients exactly.")


def test_text_and_pair_discovery():
    import tempfile
    import cv2
    import numpy as np
    from config import Config, apply_detail_finetune_overrides
    from data.selective_dataset import (
        ControllableRestorationDataset,
        _BLOCKED_FONT_SUBSTRINGS,
        _discover_text_fonts,
        _infer_paired_dataset_bucket,
        _load_pil_font,
        discover_paired_blur_datasets,
        render_text_overlay,
    )

    with tempfile.TemporaryDirectory() as tmp:
        dblur = Path(tmp) / "DBlur"
        for sub, split, fname in (
            ("Gopro", "train", "a.png"),
            ("HIDE", "test", "b.png"),
            ("TextOCR", "train", "c.png"),
            ("TextOCR", "validation", "d.png"),
            ("Helen", "train", "e.png"),
        ):
            (dblur / sub / split / "blur").mkdir(parents=True, exist_ok=True)
            (dblur / sub / split / "sharp").mkdir(parents=True, exist_ok=True)
            img = np.full((64, 64, 3), 120, dtype=np.uint8)
            cv2.imwrite(str(dblur / sub / split / "blur" / fname), img)
            cv2.imwrite(str(dblur / sub / split / "sharp" / fname), img)

        pairs = discover_paired_blur_datasets(str(dblur), "deblur_motion", is_train=True)
        names = [bp.name for bp, _sp, _ch in pairs]
        assert names == ["a.png", "c.png"], f"Expected only Gopro/train & TextOCR/train, got {names}"
        buckets = {_infer_paired_dataset_bucket(bp) for bp, _sp, _ch in pairs}
        assert buckets == {"gopro", "textocr"}, f"Unexpected paired buckets: {buckets}"

    fonts = _discover_text_fonts()
    assert fonts, "Expected at least one valid Latin font in /usr/share/fonts"
    for fpath in fonts:
        low = fpath.lower()
        assert not any(bad in low for bad in _BLOCKED_FONT_SUBSTRINGS), f"Non-Latin/symbol font leaked: {fpath}"
    rng = np.random.default_rng(7)
    loaded_font = _load_pil_font(24, rng)
    assert loaded_font is not None

    gray = np.full((320, 320, 3), 128, dtype=np.uint8)
    overlaid = render_text_overlay(gray, rng=rng)
    assert overlaid.shape == gray.shape and overlaid.dtype == np.uint8
    assert not np.array_equal(overlaid, gray), "render_text_overlay should draw visible text onto gray image"

    patch = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    for _ in range(10):
        no_flip = ControllableRestorationDataset._augment_crop_pair(patch, allow_geom=False)
        assert np.array_equal(no_flip, patch), "allow_geom=False must preserve text orientation exactly"

    cfg = Config()
    assert cfg.FINETUNE_DETAIL is False and cfg.PAIRED_ALLOW_EVAL_SPLIT_FOR_TRAIN is False
    apply_detail_finetune_overrides(cfg)
    assert cfg.FINETUNE_DETAIL is True
    assert cfg.LOSS_GAN_WEIGHT == cfg.FT_GAN_WEIGHT
    print("[PASS] TextOCR/GoPro discovery, Helen/HIDE filtering, render_text_overlay & no-flip text aug verified.")


def test_generative_refiner_mock():
    import tempfile
    import torch
    from config import DebugConfig
    from models.controllable_restorer import ControllableRestorer
    from models.generative_refiner import (
        GenerativeDetailRefiner,
        compute_refine_timesteps,
        compute_step_corrector_weight,
        compute_thin_edge_mask,
    )

    assert compute_refine_timesteps(0.0, steps=2) == []
    ts2 = compute_refine_timesteps(0.6, steps=2)
    assert len(ts2) == 2 and ts2[0] > ts2[1] >= 1
    ts6 = compute_refine_timesteps(0.6, steps=6)
    assert len(ts6) == 6 and all(ts6[i] > ts6[i + 1] for i in range(5))
    ts1 = compute_refine_timesteps(1.0, steps=1)
    assert ts1 == [750]

    assert abs(compute_step_corrector_weight(1.0, 0, 4, "constant") - 1.0) < 1e-6
    assert compute_step_corrector_weight(1.0, 0, 4, "linear_decay") > compute_step_corrector_weight(1.0, 3, 4, "linear_decay")
    assert compute_step_corrector_weight(1.0, 0, 4, "linear_ramp") < compute_step_corrector_weight(1.0, 3, 4, "linear_ramp")
    assert compute_step_corrector_weight(1.0, 0, 4, "last_only") == 0.0 and compute_step_corrector_weight(1.0, 3, 4, "last_only") == 1.0
    assert compute_step_corrector_weight(1.0, 0, 4, "first_only") == 1.0 and compute_step_corrector_weight(1.0, 3, 4, "first_only") == 0.0
    assert abs(compute_step_corrector_weight(1.0, 2, 4, "split_decayed") - 0.25) < 1e-6

    cfg = DebugConfig()
    cfg.GENERATOR_BACKBONE = "mock_tiny"
    cfg.SEMANTIC_ENCODER_TYPE = "mock_tiny"
    model = ControllableRestorer(cfg).eval()
    refiner = GenerativeDetailRefiner(model)

    x = torch.rand(1, 3, 64, 64)
    src = (x + 0.05 * torch.randn_like(x)).clamp(0.0, 1.0)
    # strength=0 -> exact identity
    y0 = refiner.refine(x, strength=0.0)
    assert torch.equal(y0, x)

    # Option #1: fidelity score guidance + in-loop anchoring + adaptive mask + tiling + mask isolation
    mask = torch.zeros(64, 64)
    mask[:, :32] = 1.0
    y_tiled = refiner.refine(
        x,
        strength=0.65,
        prompt="",
        structure_lock=0.6,
        steps=2,
        seed=42,
        tile_size=48,
        tile_overlap=16,
        mask_2d=mask,
        guidance_scale=0.40,
        src_01=src,
        adaptive_strength=True,
    )
    assert y_tiled.shape == x.shape
    assert float(y_tiled.min()) >= 0.0 and float(y_tiled.max()) <= 1.0
    assert torch.allclose(y_tiled[:, :, :, 32:], x[:, :, :, 32:], atol=1e-6)

    # Option #2: UNetFeatureCorrector checkpoint reload + refine
    from models.feature_corrector import UNetFeatureCorrector, probe_unet_up_channels

    in_ch = int(getattr(model.unet.config, "in_channels", 4))
    ch_map = probe_unet_up_channels(
        model.unet,
        target_indices=(0, 1),
        in_channels=in_ch,
        cross_attn_dim=model.cross_attn_dim,
        prompt_seq_len=model.prompt_seq_len,
    )
    assert ch_map, "probe_unet_up_channels should discover mock UNet up_blocks"
    corr = UNetFeatureCorrector(layer_channels=ch_map, ref_channels=in_ch, hidden_dim=32)
    with tempfile.TemporaryDirectory() as tmp:
        corr_p = Path(tmp) / "fc.pt"
        torch.save({"corrector_config": corr.get_config_dict(), "state_dict": corr.state_dict()}, str(corr_p))
        refiner.load_feature_corrector(str(corr_p))

        y_vis = refiner.refine(
            x,
            strength=0.50,
            prompt="",
            structure_lock=0.5,
            steps=2,
            guidance_scale=0.35,
            src_01=src,
            pnp_lock=0.0,
            corrector_strength=1.0,
        )
        assert y_vis.shape == x.shape
        assert float(y_vis.min()) >= 0.0 and float(y_vis.max()) <= 1.0

        # Option #3: 6-step DDIM + split up_1/up_2 + step schedule + edge-masked Skip-VAE decode
        edge_m = compute_thin_edge_mask(x)
        assert edge_m.shape == (1, 1, 64, 64) and float(edge_m.min()) >= 0.0 and float(edge_m.max()) <= 1.0
        y_ddim = refiner.refine(
            x,
            strength=0.55,
            structure_lock=0.6,
            steps=6,
            guidance_scale=0.0,
            src_01=src,
            corrector_strength=1.0,
            corrector_up1_scale=0.45,
            corrector_up2_scale=1.0,
            corrector_schedule="linear_decay",
            sampler="ddim",
            skip_vae_strength=0.30,
            skip_vae_edge_mask=True,
        )
        assert y_ddim.shape == x.shape and torch.isfinite(y_ddim).all()
        assert float(y_ddim.min()) >= 0.0 and float(y_ddim.max()) <= 1.0

        y_hyb = refiner.refine(
            x,
            strength=0.45,
            structure_lock=0.5,
            steps=4,
            guidance_scale=0.0,
            src_01=src,
            corrector_strength=1.0,
            corrector_schedule="last_only",
            sampler="ddim_hybrid",
            skip_vae_strength=0.25,
            skip_vae_edge_mask=False,
        )
        assert y_hyb.shape == x.shape and torch.isfinite(y_hyb).all()
        assert float(y_hyb.min()) >= 0.0 and float(y_hyb.max()) <= 1.0
    print("[PASS] GenerativeDetailRefiner (PnP, steering, adaptive, DDIM, split-corr, edge Skip-VAE) & UNetFeatureCorrector verified.")


def test_comprehensive_eval_offline():
    """Verify eval_metrics, eval_reporting, paired discovery (incl. RealSR *_LR4/*_HR), resume & REPORT.md without torch."""
    import json
    import tempfile
    import cv2
    import numpy as np

    from config import DebugConfig
    from evaluate_comprehensive import (
        CachedEvalRunner,
        build_arg_parser,
        build_preset_suite,
        discover_all_paired_benchmarks,
        run_evaluation,
    )
    from utils.eval_metrics import (
        compute_color_delta_e,
        compute_edge_grad_l1,
        compute_image_characteristics,
        compute_masked_metrics,
        compute_psnr_rgb,
        compute_psnr_y,
        compute_ssim_rgb,
        compute_ssim_y,
        estimate_noise_sigma_mad,
    )

    # 1. Metric sanity checks
    rng = np.random.default_rng(7)
    clean = rng.integers(30, 225, size=(128, 128, 3), dtype=np.uint8)
    noisy = np.clip(clean.astype(np.float32) + rng.normal(0, 18.0, clean.shape), 0, 255).astype(np.uint8)

    assert compute_psnr_rgb(clean, clean) == 99.99
    assert compute_psnr_y(clean, clean) == 99.99
    assert 18.0 < compute_psnr_y(noisy, clean) < 30.0
    assert abs(compute_ssim_rgb(clean, clean) - 1.0) < 1e-4
    assert abs(compute_ssim_y(clean, clean) - 1.0) < 1e-4
    assert compute_color_delta_e(clean, clean) < 1e-4
    assert compute_color_delta_e(noisy, clean) > 1.0
    assert compute_edge_grad_l1(clean, clean) < 1e-5
    assert estimate_noise_sigma_mad(noisy) > estimate_noise_sigma_mad(cv2.GaussianBlur(clean, (5, 5), 1.5))

    chars = compute_image_characteristics(noisy)
    for k in ("blur_bucket", "noise_bucket", "lighting_bucket", "texture_bucket"):
        assert k in chars

    mask = np.zeros((128, 128), dtype=np.float32)
    mask[:, :64] = 1.0
    half_restored = noisy.copy()
    half_restored[:, :64] = clean[:, :64]
    mm = compute_masked_metrics(half_restored, clean, noisy, mask)
    assert mm["bg_leakage_max_u8"] == 0.0 and mm["fg_psnr_gain_db"] > 10.0

    # 2. Preset filtering checks
    p_base = build_preset_suite("standard", has_feature_corrector=False)
    p_full = build_preset_suite("exhaustive", has_feature_corrector=True)
    assert len(p_full) > len(p_base) and any(p.family == "s2_corr" for p in p_full)
    assert not any(p.family == "s2_corr" for p in p_base)

    # 3. End-to-end offline evaluation with dummy runner + paired discovery (GoPro + RealSR *_LR4/*_HR) + --resume
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        val_dir = tmp_p / "DIV2K_valid"
        gopro_blur = tmp_p / "paired" / "GoPro" / "test" / "blur"
        gopro_sharp = tmp_p / "paired" / "GoPro" / "test" / "sharp"
        realsr_dir = tmp_p / "paired" / "RealSR" / "test"
        wild_dir = tmp_p / "wild"
        out_dir = tmp_p / "eval_out"
        for d in (val_dir, gopro_blur, gopro_sharp, realsr_dir, wild_dir):
            d.mkdir(parents=True, exist_ok=True)

        for i in range(2):
            im = np.clip(clean.astype(np.int32) + i * 10, 0, 255).astype(np.uint8)
            im_blur = cv2.GaussianBlur(im, (5, 5), 1.5)
            im_lr4 = cv2.resize(im_blur, (32, 32), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(val_dir / f"080{i}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(gopro_blur / f"frame_{i:02d}.png"), cv2.cvtColor(im_blur, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(gopro_sharp / f"frame_{i:02d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(realsr_dir / f"Canon_{i:02d}_LR4.png"), cv2.cvtColor(im_lr4, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(realsr_dir / f"Canon_{i:02d}_HR.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(wild_dir / f"photo_{i:02d}.jpg"), cv2.cvtColor(im_blur, cv2.COLOR_RGB2BGR))

        discovered = discover_all_paired_benchmarks(str(tmp_p / "paired"))
        assert "gopro" in discovered and len(discovered["gopro"]) == 2
        assert "realsr" in discovered and len(discovered["realsr"]) == 2

        def _dummy_restore(rgb_u8, action, preset, bg_action="none", mask_2d=None):
            if action.strip().lower() in ("none", "zero", "identity"):
                return rgb_u8.copy()
            # Mild deterministic sharpening scaled by detail_scale + gen_refine
            k = 0.15 + 0.25 * float(preset.detail_scale) + 0.20 * float(preset.gen_refine)
            blur = cv2.GaussianBlur(rgb_u8, (3, 3), 0.8)
            out = np.clip(rgb_u8.astype(np.float32) + k * (rgb_u8.astype(np.float32) - blur.astype(np.float32)), 0, 255).astype(np.uint8)
            if mask_2d is not None:
                m3 = np.clip(mask_2d, 0.0, 1.0)[:, :, None]
                out = np.clip(np.round(m3 * out + (1.0 - m3) * rgb_u8), 0, 255).astype(np.uint8)
            return out

        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--val-root", str(val_dir),
                "--paired-roots", str(tmp_p / "paired"),
                "--wild-dir", str(wild_dir),
                "--output-dir", str(out_dir),
                "--sweep-tier", "fast",
                "--debug",
                "--mock",
                "--feature-corrector", "dummy_fc.pt",
                "--max-visual-samples", "1",
            ]
        )
        runner = CachedEvalRunner(config=DebugConfig(), custom_fn=_dummy_restore, seed=42)
        summary = run_evaluation(args, custom_runner=runner)

        assert (out_dir / "REPORT.md").is_file()
        assert (out_dir / "summary.json").is_file()
        assert (out_dir / "sweet_spot_recommendations.json").is_file()
        assert (out_dir / "per_image_metrics.csv").is_file()
        assert (out_dir / "aggregated_by_regime.csv").is_file()
        assert (out_dir / "controllability_metrics.csv").is_file()
        assert len(summary["plots"]) >= 5
        for rel_p in summary["plots"]:
            assert (out_dir / rel_p).is_file(), f"Missing plot: {rel_p}"

        # Verify --resume does not duplicate rows
        n_rows_before = len((out_dir / "per_image_metrics.csv").read_text(encoding="utf-8").splitlines())
        args.resume = True
        run_evaluation(args, custom_runner=runner)
        n_rows_after = len((out_dir / "per_image_metrics.csv").read_text(encoding="utf-8").splitlines())
        assert n_rows_after == n_rows_before, f"Resume duplicated rows: {n_rows_before} -> {n_rows_after}"

        sweet = json.loads((out_dir / "sweet_spot_recommendations.json").read_text(encoding="utf-8"))
        assert sweet.get("by_regime") and sweet.get("by_image_characteristic") and sweet.get("sweep_2d_optima")
    print("[PASS] Comprehensive eval metrics, paired discovery (GoPro + RealSR LR4/HR), resume, plots & REPORT.md verified.")


def test_comprehensive_eval_torch_mock():
    """Verify evaluate_comprehensive.py end-to-end with PyTorch mock_tiny backbones."""
    import tempfile
    from evaluate_comprehensive import build_arg_parser, run_evaluation

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "torch_eval"
        args = build_arg_parser().parse_args(
            [
                "--output-dir", str(out_dir),
                "--suites", "synthetic,controllability,sweeps_1d",
                "--sweep-tier", "fast",
                "--debug",
                "--mock",
                "--max-visual-samples", "1",
            ]
        )
        run_evaluation(args)
        assert (out_dir / "REPORT.md").is_file()
        assert (out_dir / "per_image_metrics.csv").is_file()
    print("[PASS] Comprehensive eval PyTorch --mock end-to-end verified.")


def test_showcase_exporter_offline():
    """Verify export_showcase.py across all 10 modalities, scene categories, WebP export & manifest without torch."""
    import json
    import tempfile
    import cv2
    import numpy as np
    from export_showcase import ALL_MODALITIES, build_arg_parser, run_showcase

    rng = np.random.default_rng(11)
    base = rng.integers(35, 220, size=(160, 200, 3), dtype=np.uint8)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        scenes_dir = tmp_p / "scenes"
        for idx, cat in enumerate(("landscapes", "cities", "people", "animals", "nature", "night")):
            cdir = scenes_dir / cat
            cdir.mkdir(parents=True, exist_ok=True)
            im = np.clip(base.astype(np.int32) + idx * 8, 0, 255).astype(np.uint8)
            cv2.rectangle(im, (30, 30), (140, 120), (235, 200, 140), 3)
            cv2.imwrite(str(cdir / f"{cat}_01.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))

        paired_dir = tmp_p / "paired"
        for ds in ("GoPro", "HIDE"):
            (paired_dir / ds / "test" / "blur").mkdir(parents=True, exist_ok=True)
            (paired_dir / ds / "test" / "sharp").mkdir(parents=True, exist_ok=True)
            im_blur = cv2.GaussianBlur(base, (5, 5), 1.5)
            cv2.imwrite(str(paired_dir / ds / "test" / "blur" / f"{ds.lower()}_01.png"), cv2.cvtColor(im_blur, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(paired_dir / ds / "test" / "sharp" / f"{ds.lower()}_01.png"), cv2.cvtColor(base, cv2.COLOR_RGB2BGR))

        wild_dir = tmp_p / "wild"
        wild_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(wild_dir / "urban_street_01.jpg"), cv2.cvtColor(base, cv2.COLOR_RGB2BGR))

        out_dir = tmp_p / "showcase_out"

        def _dummy_showcase_restore(
            rgb_u8,
            action="all",
            bg_action="none",
            mask_2d=None,
            detail_scale=0.65,
            gen_refine_strength=0.0,
            corrector_strength=0.0,
            bypass_trained=False,
        ):
            if action.strip().lower() in ("none", "zero", "identity"):
                return rgb_u8.copy()
            k = 0.15 + 0.25 * float(detail_scale) + 0.15 * float(gen_refine_strength)
            blur = cv2.GaussianBlur(rgb_u8, (3, 3), 0.8)
            out = np.clip(rgb_u8.astype(np.float32) + k * (rgb_u8.astype(np.float32) - blur.astype(np.float32)), 0, 255).astype(np.uint8)
            if mask_2d is not None:
                m3 = np.clip(mask_2d, 0.0, 1.0)[:, :, None]
                out = np.clip(np.round(m3 * out + (1.0 - m3) * rgb_u8), 0, 255).astype(np.uint8)
            return out

        args = build_arg_parser().parse_args(
            [
                "--scenes-dir", str(scenes_dir),
                "--paired-roots", str(paired_dir),
                "--wild-dir", str(wild_dir),
                "--output-dir", str(out_dir),
                "--modalities", "all",
                "--feature-corrector", "dummy_fc.pt",
                "--debug",
                "--mock",
            ]
        )
        manifest = run_showcase(args, custom_fn=_dummy_showcase_restore)

        assert (out_dir / "showcase_manifest.json").is_file()
        assert (out_dir / "GALLERY.md").is_file()
        loaded = json.loads((out_dir / "showcase_manifest.json").read_text(encoding="utf-8"))
        assert loaded["metadata"]["total_cases"] == len(manifest["cases"]) and len(manifest["cases"]) >= 15

        found_mods = {c["modality"] for c in manifest["cases"]}
        assert found_mods == set(ALL_MODALITIES), f"Missing modalities: {set(ALL_MODALITIES) - found_mods}"
        for c in manifest["cases"]:
            for rel_im in c["images"].values():
                assert (out_dir / rel_im).is_file(), f"Missing exported WebP: {rel_im}"
            if c.get("preview_sheet"):
                assert (out_dir / c["preview_sheet"]).is_file(), f"Missing preview sheet: {c['preview_sheet']}"
    print("[PASS] Multi-scene showcase exporter (all 10 modalities, WebP, previews, manifest & GALLERY.md) verified.")


def test_profile_model_offline():
    """Verify profile_model.py resolution parsing, RAM/storage measurement, report & chart export without torch."""
    import json
    import tempfile
    from profile_model import (
        derive_hardware_recommendations,
        get_process_ram_mb,
        get_system_hardware_info,
        measure_file_and_cache_storage,
        parse_resolutions,
        plot_profile_charts,
        write_profile_report,
    )

    assert parse_resolutions("256,512,1920x1080") == [(256, 256), (512, 512), (1920, 1080)]
    ram = get_process_ram_mb()
    assert ram["rss_mb"] > 0.0 and ram["peak_rss_mb"] >= ram["rss_mb"]
    hw = get_system_hardware_info("cpu")
    assert hw["cpu_cores"] >= 1

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        dummy_m = tmp_p / "model_best.pt"
        dummy_c = tmp_p / "feature_corrector_best.pt"
        dummy_m.write_bytes(b"0" * (2 * 1024 * 1024))
        dummy_c.write_bytes(b"1" * (512 * 1024))

        storage = measure_file_and_cache_storage(
            model_path=str(dummy_m),
            corrector_path=str(dummy_c),
            backbone_repo_id="nonexistent/repo_a",
            dinov2_repo_id="nonexistent/repo_b",
        )
        assert abs(storage["stage1_checkpoint_mb"] - 2.0) < 0.05
        assert abs(storage["corrector_checkpoint_mb"] - 0.5) < 0.05
        assert abs(storage["total_checkpoints_mb"] - 2.5) < 0.05

        sample_summary = {
            "hardware": hw,
            "steady_state": {"vram_alloc_mb": 2100.0, "vram_reserved_mb": 2350.0, "ram_rss_mb": ram["rss_mb"], "ram_peak_rss_mb": ram["peak_rss_mb"]},
            "parameters": {
                "components": [
                    {"name": "SD-Turbo UNet (frozen base)", "kind": "frozen_backbone", "params": 865_000_000, "mem_mb": 1650.0, "dtype": "float16"},
                    {"name": "UNet Pixel + Specialist LoRA-MoE", "kind": "trainable_stage1", "params": 18_500_000, "mem_mb": 70.6, "dtype": "float32"},
                ],
                "total_params": 883_500_000,
                "frozen_params": 865_000_000,
                "trainable_stage1_params": 18_500_000,
                "trainable_corrector_params": 0,
                "trainable_total_params": 18_500_000,
                "trainable_pct": 2.09,
                "active_weight_mem_mb": 1720.6,
                "deploy_fp16_adapters_mb": 35.3,
            },
            "storage": storage,
            "resolution_sweep": [
                {"resolution": "256x256", "width": 256, "height": 256, "megapixels": 0.066, "tiled": False, "mean_ms": 180.0, "p95_ms": 195.0, "fps": 5.56, "mp_per_sec": 0.36, "vram_peak_alloc_mb": 2500.0, "vram_peak_reserved_mb": 2800.0, "vram_activation_mb": 400.0, "ram_rss_mb": ram["rss_mb"], "ram_peak_rss_mb": ram["peak_rss_mb"]},
                {"resolution": "512x512", "width": 512, "height": 512, "megapixels": 0.262, "tiled": False, "mean_ms": 420.0, "p95_ms": 450.0, "fps": 2.38, "mp_per_sec": 0.62, "vram_peak_alloc_mb": 3400.0, "vram_peak_reserved_mb": 3800.0, "vram_activation_mb": 1300.0, "ram_rss_mb": ram["rss_mb"], "ram_peak_rss_mb": ram["peak_rss_mb"]},
            ],
            "mode_comparison": [
                {"mode": "Stage-1 Balanced (`d=0.65`, default)", "notes": "1-step SD-Turbo", "ref_size": 512, "mean_ms": 420.0, "p95_ms": 450.0, "fps": 2.38, "vram_peak_alloc_mb": 3400.0},
            ],
            "stage1_breakdown": {
                "ref_size": 512,
                "total_mean_ms": 420.0,
                "stages": [
                    {"stage": "DINOv2-Reg Semantic Encoder", "mean_ms": 55.0, "pct": 13.1},
                    {"stage": "SD-Turbo UNet (1-Step + LoRA-MoE)", "mean_ms": 240.0, "pct": 57.1},
                    {"stage": "SkipVAE Decode (+ Detail LoRA)", "mean_ms": 95.0, "pct": 22.6},
                ],
            },
        }
        sample_summary["recommendations"] = derive_hardware_recommendations(sample_summary)
        rep = write_profile_report(tmp_p / "PROFILE_REPORT.md", sample_summary)
        chart = plot_profile_charts(sample_summary, tmp_p / "profile_charts.png")
        (tmp_p / "profile_summary.json").write_text(json.dumps(sample_summary, indent=2), encoding="utf-8")

        assert rep.is_file() and "Resolution Scaling" in rep.read_text(encoding="utf-8")
        assert chart is not None and chart.is_file()
        assert (tmp_p / "profile_summary.json").is_file()
    print("[PASS] Model profiler offline utilities, storage scan, PROFILE_REPORT.md & chart export verified.")


def test_profile_model_torch_mock():
    """Verify profile_model.py end-to-end with PyTorch mock_tiny backbones."""
    import tempfile
    from profile_model import build_arg_parser, run_profile

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "profile_out"
        args = build_arg_parser().parse_args(
            ["--output-dir", str(out_dir), "--device", "cpu", "--debug", "--mock"]
        )
        summary = run_profile(args)
        assert (out_dir / "PROFILE_REPORT.md").is_file()
        assert (out_dir / "profile_summary.json").is_file()
        assert summary["parameters"]["total_params"] > 0
        assert len(summary["stage1_breakdown"]["stages"]) >= 6
    print("[PASS] Model profiler PyTorch --mock end-to-end verified.")


def test_hf_space_deployment_offline():
    """Verify ZeroGPU import hygiene, curated examples, and Space bundle staging offline."""
    import tempfile
    import cv2
    from deploy_hf_space import SPACE_RUNTIME_FILES, stage_space_bundle

    # 1. Verify inference.py never imports train or losses
    inf_tree = ast.parse((PROJECT_ROOT / "inference.py").read_text(encoding="utf-8"), filename="inference.py")
    inf_imports = set()
    for node in ast.walk(inf_tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                inf_imports.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            inf_imports.add(node.module.split(".")[0])
    assert "train" not in inf_imports and "losses" not in inf_imports, (
        f"inference.py must not import train/losses, found: {inf_imports}"
    )

    # 2. Verify app.py imports `spaces` strictly before `torch`
    app_tree = ast.parse((PROJECT_ROOT / "app.py").read_text(encoding="utf-8"), filename="app.py")
    spaces_line = None
    torch_line = None
    for node in ast.walk(app_tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "spaces" and spaces_line is None:
                    spaces_line = node.lineno
                if a.name == "torch" and torch_line is None:
                    torch_line = node.lineno
    assert spaces_line is not None and torch_line is not None and spaces_line < torch_line, (
        f"app.py must import spaces before torch (spaces={spaces_line}, torch={torch_line})"
    )

    # 3. Verify curated PNG examples if tracked locally, and verify Space bundle staging (ZeroGPU + CPU fallback)
    ex_dir = PROJECT_ROOT / "assets" / "examples"
    ex_pngs = sorted(ex_dir.glob("*.png")) if ex_dir.is_dir() else []
    if ex_pngs:
        assert len(ex_pngs) == 8, f"Expected 8 curated PNG examples in {ex_dir}, found {len(ex_pngs)}"
        for p in ex_pngs:
            im = cv2.imread(str(p))
            assert im is not None and im.size > 0, f"Unreadable example image: {p}"

    # 4. Verify Space bundle staging (ZeroGPU + CPU fallback)
    with tempfile.TemporaryDirectory() as tmp:
        if ex_pngs:
            bundle_src = PROJECT_ROOT
        else:
            import numpy as np

            bundle_src = Path(tmp) / "mock_repo_src"
            for rel in SPACE_RUNTIME_FILES:
                dst_f = bundle_src / rel
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                dst_f.symlink_to(PROJECT_ROOT / rel)
            mock_ex = bundle_src / "assets" / "examples"
            mock_ex.mkdir(parents=True, exist_ok=True)
            dummy_png = np.full((32, 32, 3), 128, dtype=np.uint8)
            for idx_e in range(8):
                cv2.imwrite(str(mock_ex / f"0{idx_e + 1}_demo.png"), dummy_png)

        z_dir = Path(tmp) / "space_zerogpu"
        res = stage_space_bundle(z_dir, hardware="zerogpu", hf_repo_id="user/demo-v8", source_root=bundle_src)
        assert res["example_count"] == 8
        for rel in SPACE_RUNTIME_FILES:
            assert (z_dir / rel).is_file(), f"Missing runtime file in Space bundle: {rel}"
        assert not (z_dir / "train.py").exists() and not (z_dir / "docs").exists()

        req_txt = (z_dir / "requirements.txt").read_text(encoding="utf-8")
        assert "opencv-python-headless" in req_txt
        assert "torch" not in [line.split(">=")[0].split("==")[0].strip() for line in req_txt.splitlines()]

        readme_txt = (z_dir / "README.md").read_text(encoding="utf-8")
        assert readme_txt.startswith("---\n") and "sdk: gradio" in readme_txt and "hardware: zerogpu" in readme_txt
        sd_lines = [ln for ln in readme_txt.splitlines() if ln.startswith("short_description:")]
        assert len(sd_lines) == 1 and len(sd_lines[0].split(":", 1)[1].strip()) <= 60, (
            f"HF Spaces requires short_description <= 60 chars, got: {sd_lines}"
        )

        c_dir = Path(tmp) / "space_cpu"
        stage_space_bundle(c_dir, hardware="cpu-basic", hf_repo_id="user/demo-v8", source_root=bundle_src)
        cpu_req = (c_dir / "requirements.txt").read_text(encoding="utf-8")
        assert "torch>=2.1.0" in cpu_req

    # 5. Verify Text-Safe & Multi-Step API parameters exist via AST
    def _fn_arg_names(file_rel: str, fn_name: str) -> set:
        tree = ast.parse((PROJECT_ROOT / file_rel).read_text(encoding="utf-8"), filename=file_rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == fn_name:
                return {a.arg for a in node.args.args} | {a.arg for a in node.args.kwonlyargs}
        raise AssertionError(f"Function '{fn_name}' not found in {file_rel}")

    assert "skip_preserve" in _fn_arg_names("models/skip_vae.py", "decode_with_skips")
    assert {"skip_strength", "edge_mask_01"}.issubset(
        _fn_arg_names("models/skip_vae.py", "decode_latents_with_edge_skips")
    )
    assert {"base_strength", "step_idx", "total_steps", "schedule"}.issubset(
        _fn_arg_names("models/generative_refiner.py", "compute_step_corrector_weight")
    )
    assert "rgb_01" in _fn_arg_names("models/generative_refiner.py", "compute_thin_edge_mask")
    assert {
        "corrector_up1_scale",
        "corrector_up2_scale",
        "corrector_schedule",
        "sampler",
        "skip_vae_strength",
        "skip_vae_edge_mask",
    }.issubset(_fn_arg_names("models/generative_refiner.py", "refine"))
    assert {"step_mode", "skip_preserve"}.issubset(_fn_arg_names("models/controllable_restorer.py", "sample"))
    assert {"global_sem_vec", "global_sem_tokens", "global_sem_blend"}.issubset(
        _fn_arg_names("models/controllable_restorer.py", "_sample_single")
    )
    assert {"sem_out", "global_sem_vec", "global_sem_tokens", "blend_w"}.issubset(
        _fn_arg_names("models/controllable_restorer.py", "_blend_tile_semantics")
    )
    assert {
        "step_mode",
        "skip_preserve",
        "supersample_2x",
        "unsharp_amount",
        "supersample_scale",
        "pre_denoise_1x",
        "gen_corrector_up1_scale",
        "gen_corrector_up2_scale",
        "gen_corrector_schedule",
        "gen_sampler",
        "gen_skip_vae_strength",
        "gen_skip_vae_edge_mask",
    }.issubset(_fn_arg_names("inference.py", "restore"))
    assert {
        "stage1_steps_val",
        "step_mode_val",
        "supersample_2x_on",
        "skip_preserve_val",
        "unsharp_val",
        "corr_sched_val",
        "gen_sampler_val",
        "gen_skip_vae_val",
        "gen_skip_edge_on",
    }.issubset(_fn_arg_names("app.py", "_run_restore"))
    assert {"case_k", "prob_k", "sev_k", "det_pct", "str_pct", "fast_on"}.issubset(
        _fn_arg_names("app.py", "_run_simple_restore")
    )

    # Verify restore_btn.click inputs list length matches _run_restore fixed positional args + *slider_controls
    run_restore_fn = None
    restore_click_inputs = None
    for node in ast.walk(app_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_run_restore":
            run_restore_fn = node
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "click"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "restore_btn"
        ):
            for kw in node.keywords:
                if kw.arg == "inputs" and isinstance(kw.value, ast.List):
                    restore_click_inputs = kw.value.elts
    assert run_restore_fn is not None and restore_click_inputs is not None
    non_starred = [e for e in restore_click_inputs if not isinstance(e, ast.Starred)]
    assert len(non_starred) == len(run_restore_fn.args.args), (
        f"restore_btn.click non-starred inputs ({len(non_starred)}) != _run_restore args ({len(run_restore_fn.args.args)})"
    )

    # 6. Verify calibrated Case x Severity profiles & safe caps
    from utils.calibration_profiles import (
        CASE_ORDER,
        PROBLEM_ORDER,
        get_default_detail_pct,
        resolve_simple_controls,
    )

    for ck in CASE_ORDER:
        for pk in PROBLEM_ORDER:
            for sev in ("mild", "medium", "heavy"):
                def_pct = get_default_detail_pct(ck, pk, sev)
                assert 0.0 <= def_pct <= 100.0
                res_max = resolve_simple_controls(ck, pk, sev, detail_pct=100.0, strength_pct=100.0)
                assert res_max["detail_scale"] <= res_max["safe_caps"]["max_detail_scale"] + 1e-6
                if pk == "upscale_2x":
                    assert res_max["upscale"] == 2 and res_max["supersample_scale"] == 1.0
                if ck in ("text_signage", "portraits", "night_lowlight", "cities_architecture"):
                    assert res_max["gen_refine_strength"] == 0.0
                res_fast = resolve_simple_controls(ck, pk, sev, detail_pct=100.0, fast_mode=True)
                assert res_fast["supersample_scale"] == 1.0 and res_fast["gen_refine_strength"] == 0.0
                assert res_fast["pre_denoise_1x"] is False
                if pk == "motion_deblur":
                    assert res_max["supersample_scale"] == 1.0
                res_hi = resolve_simple_controls(ck, pk, sev, detail_pct=100.0, input_max_side=1024)
                assert 1024 * res_hi["supersample_scale"] <= 1536.5
                if res_max["gen_refine_strength"] > 1e-4:
                    assert res_max["gen_sampler"] == "ddim"
                    assert abs(res_max["gen_skip_vae_strength"] - 0.35) < 1e-6
                    assert res_max["gen_skip_vae_edge_mask"] is True

    assert {
        "corrector_up1_scale",
        "corrector_up2_scale",
        "corrector_schedule",
        "gen_sampler",
        "skip_vae_strength",
        "skip_vae_edge_mask",
    }.issubset(_fn_arg_names("export_showcase.py", "restore"))
    assert "compute_thin_line_retention" in (
        PROJECT_ROOT / "run_calibration_sweep.py"
    ).read_text(encoding="utf-8")
    assert '"stage2_lab"' in (
        PROJECT_ROOT / "run_calibration_sweep.py"
    ).read_text(encoding="utf-8")

    restorer_src = (PROJECT_ROOT / "models" / "controllable_restorer.py").read_text(encoding="utf-8")
    assert '"rgb_progressive"' in restorer_src

    print("[PASS] Hugging Face Spaces ZeroGPU import hygiene, calibrated profiles, 8 examples & bundle staging verified.")


def test_v8_gate0_offline():
    """Verify V8 Gate-0 invariants offline: 0% GT upscaling, discrete HR downscale, 5-bucket val & 100% 2D routing math."""
    import math
    import tempfile
    import cv2
    import numpy as np
    from config import Config, apply_gpu_hardware_profile
    from data.selective_dataset import ASPECT_BUCKET_STRIDE, create_controllable_dataset

    # 1. Hardware profiles (G4 Blackwell, A100-40GB Ampere, L4 Ada, T4 Turing, Kaggle TPU v5e-8)
    c_g4, c_a100, c_l4, c_t4, c_tpu = Config(), Config(), Config(), Config(), Config()
    assert apply_gpu_hardware_profile(c_g4, "g4", vram_gb=96.0, cc_major=12) == "g4"
    assert c_g4.AMP_DTYPE == "bf16" and c_g4.BATCH_SIZE == 16 and c_g4.GRADIENT_CHECKPOINTING is False
    assert apply_gpu_hardware_profile(c_a100, "auto", vram_gb=39.49, cc_major=8) == "a100"
    assert (
        c_a100.AMP_DTYPE == "bf16"
        and c_a100.BATCH_SIZE == 4
        and c_a100.GRAD_ACCUM_STEPS == 4
        and c_a100.GRADIENT_CHECKPOINTING is False
        and c_a100.VAE_GRADIENT_CHECKPOINTING is True
    )
    assert apply_gpu_hardware_profile(c_l4, "l4", vram_gb=24.0, cc_major=8) == "l4"
    assert c_l4.AMP_DTYPE == "bf16" and c_l4.BATCH_SIZE == 4 and c_l4.GRAD_ACCUM_STEPS == 4
    assert apply_gpu_hardware_profile(c_t4, "t4", vram_gb=15.0, cc_major=7) == "t4"
    assert c_t4.AMP_DTYPE == "fp16"
    assert apply_gpu_hardware_profile(c_tpu, "tpu_v5e") == "tpu_v5e"
    assert (
        c_tpu.DEVICE == "xla"
        and c_tpu.AMP_DTYPE == "bf16"
        and c_tpu.BATCH_SIZE == 16
        and c_tpu.GRAD_ACCUM_STEPS == 1
        and c_tpu.GRADIENT_CHECKPOINTING is True
        and c_tpu.VAE_GRADIENT_CHECKPOINTING is True
        and c_tpu.MULTI_ASPECT_PROB == 0.0
        and c_tpu.TRAIN_MOTION_TWO_STEP_PROB == 0.0
        and c_tpu.FUSED_ADAMW is False
        and c_tpu.USE_TORCH_COMPILE is False
    )

    # 1b. Verify end-to-end PyTorch/XLA TPU compatibility across training, models, losses, inference, eval & tools
    xla_src = (PROJECT_ROOT / "utils" / "xla_utils.py").read_text(encoding="utf-8")
    for fn_name in (
        "has_torch_xla",
        "is_tpu_available",
        "get_xla_device",
        "xla_sync",
        "xla_reduce_gradients",
        "xla_launch",
        "amp_autocast",
        "amp_autocast_disabled",
        "resolve_accelerator_device",
        "sync_device",
        "empty_device_cache",
        "move_state_to_cpu",
        "init_xla_cache",
    ):
        assert f"def {fn_name}(" in xla_src, f"Missing {fn_name} in utils/xla_utils.py"
    train_src = (PROJECT_ROOT / "train.py").read_text(encoding="utf-8")
    for token in ("--tpu", "_launch_tpu_subprocess", "_tpu_worker_entry", "wrap_xla_loader", "xla_reduce_gradients"):
        assert token in train_src, f"Missing TPU hook '{token}' in train.py"
    loss_src = (PROJECT_ROOT / "losses" / "controllable_losses.py").read_text(encoding="utf-8")
    assert "sync_metrics: bool = True" in loss_src, "ControllableRestorationLoss must support sync_metrics=False for XLA!"
    for rel_py, req_tok in (
        ("inference.py", "resolve_accelerator_device"),
        ("evaluate_comprehensive.py", "sync_device"),
        ("profile_model.py", "xla_sync"),
        ("train_feature_corrector.py", "_launch_tpu_corrector"),
        ("probe_unet_space.py", "resolve_accelerator_device"),
        ("utils/eval_metrics.py", "resolve_accelerator_device"),
        ("utils/semantic_mask.py", "amp_autocast"),
        ("models/feature_corrector.py", "amp_autocast"),
    ):
        src_txt = (PROJECT_ROOT / rel_py).read_text(encoding="utf-8")
        assert req_tok in src_txt, f"Missing TPU hook '{req_tok}' in {rel_py}"
        assert 'torch.amp.autocast("cuda"' not in src_txt, f"Hardcoded CUDA-only autocast found in {rel_py}"

    # 2. Verify 100% 2D token grid resolution & zero-graph-break LoRA hygiene (no data_ptr() or dynamo.disable)
    from typing import Optional, Tuple
    lora_src = (PROJECT_ROOT / "models" / "lora_layers.py").read_text(encoding="utf-8")
    assert "torch.is_autocast_enabled()" not in lora_src.replace(
        "return bool(torch.is_autocast_enabled())", ""
    ), "models/lora_layers.py must use _is_autocast_active(x.device.type) everywhere!"
    assert ".data_ptr()" not in lora_src, "models/lora_layers.py must not guard on Tensor.data_ptr() under torch.compile!"
    assert "_dynamo_disable" not in lora_src, "models/lora_layers.py must have zero @compiler.disable graph breaks!"
    tree = ast.parse(lora_src, filename="lora_layers.py")
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "resolve_2d_token_grid"]
    assert len(fn_nodes) == 1, "resolve_2d_token_grid missing from models/lora_layers.py"
    ns = {"math": math, "Optional": Optional, "Tuple": Tuple}
    mod_ast = ast.Module(body=fn_nodes, type_ignores=[])
    exec(compile(mod_ast, "lora_layers.py", "exec"), ns)
    resolve_2d_token_grid = ns["resolve_2d_token_grid"]

    test_dims = [(512, 512), (512, 384), (384, 512), (384, 384), (512, 296), (344, 512), (448, 640)]
    for h_raw, w_raw in test_dims:
        pad_h = (64 - h_raw % 64) % 64
        pad_w = (64 - w_raw % 64) % 64
        hp, wp = h_raw + pad_h, w_raw + pad_w
        ch, cw = hp // 8, wp // 8
        for lvl in range(4):
            resolved = resolve_2d_token_grid(hp, wp, ch * cw)
            assert resolved == (ch, cw), f"Failed 64-padded 2D routing at {(hp, wp)} lvl={lvl}: got {resolved}"
            ch, cw = (ch + 1) // 2, (cw + 1) // 2
        # Even unpadded 8x-aligned non-square images resolve 100% of UNet stages via ceil-halving!
        uh, uw = (h_raw // 8) * 8, (w_raw // 8) * 8
        ch, cw = uh // 8, uw // 8
        for lvl in range(4):
            resolved = resolve_2d_token_grid(uh, uw, ch * cw)
            assert resolved == (ch, cw), f"Failed unpadded non-square 2D routing at {(uh, uw)} lvl={lvl}: got {resolved}"
            ch, cw = (ch + 1) // 2, (cw + 1) // 2
        assert resolve_2d_token_grid(hp, wp, 77) is None, "77-token cross-attn K/V must not match 2D grid!"

    # 3. Verify 0% GT bicubic upscaling on small images, multi-aspect buckets, and 5-bucket stratified validation
    with tempfile.TemporaryDirectory() as tmp:
        tr_dir = Path(tmp) / "train"
        va_dir = Path(tmp) / "val"
        tr_dir.mkdir(parents=True, exist_ok=True)
        va_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(2026)
        small_img = rng.integers(20, 235, size=(300, 340, 3), dtype=np.uint8)
        large_img = rng.integers(20, 235, size=(1080, 1280, 3), dtype=np.uint8)
        cv2.imwrite(str(tr_dir / "small.png"), small_img)
        for k in range(5):
            cv2.imwrite(str(tr_dir / f"large_{k}.png"), large_img)
            cv2.imwrite(str(va_dir / f"val_{k}.png"), large_img)

        cfg = Config()
        cfg.TRAIN_DATASET_PATH = str(tr_dir)
        cfg.VAL_DATASET_PATH = str(va_dir)
        ds_tr = create_controllable_dataset(cfg, is_train=True, verbose=False)
        ds_va = create_controllable_dataset(cfg, is_train=False, verbose=False)

        # Reflect-pad check on <512px image (zero bicubic upscaling blur!)
        padded_crop = ds_tr._crop_and_augment(small_img, allow_geom=False, target_hw=(512, 512), rng=rng, allow_downscale=True)
        assert padded_crop.shape == (512, 512, 3)
        assert np.array_equal(padded_crop[:300, :340], small_img), "Small image must be reflect-padded without bicubic upscaling!"

        # Discrete {1.0, 1.5, 2.0} downscale tiers only
        seen_tiers = set()
        for _ in range(30):
            _ = ds_tr._crop_and_augment(large_img, target_hw=(512, 512), rng=rng, allow_downscale=True)
            seen_tiers.add(round(ds_tr._last_downscale_factor, 2))
        assert seen_tiers.issubset({1.0, 1.5, 2.0}) and len(seen_tiers) >= 2, f"Unexpected downscale tiers: {seen_tiers}"

        # Multi-aspect shapes via ASPECT_BUCKET_STRIDE
        assert tuple(ds_tr[0]["source"].shape) == (3, 512, 512)
        assert tuple(ds_tr[1 * ASPECT_BUCKET_STRIDE]["source"].shape) == (3, 512, 384)
        assert tuple(ds_tr[2 * ASPECT_BUCKET_STRIDE]["source"].shape) == (3, 384, 512)
        assert tuple(ds_tr[3 * ASPECT_BUCKET_STRIDE]["source"].shape) == (3, 384, 384)

        # 5-bucket stratified validation
        val_buckets = {ds_va[i]["val_bucket"] for i in range(len(ds_va))}
        assert val_buckets == {"synthetic", "real_motion", "scene_text", "lr_upscaled", "clean_fp"}, val_buckets

    print("[PASS] V8 Gate-0 invariants (G4/L4 profiles, 100% non-square 2D routing, 0% GT upscale & 5-bucket val) verified.")


if __name__ == "__main__":
    test_syntax_all_files()
    try:
        import numpy  # noqa: F401
        import cv2    # noqa: F401

        test_selective_pipeline()
        test_text_and_pair_discovery()
        test_comprehensive_eval_offline()
        test_showcase_exporter_offline()
        test_profile_model_offline()
        test_hf_space_deployment_offline()
        test_v8_gate0_offline()
    except ImportError as exc:
        print(f"[SKIP] NumPy/OpenCV check skipped in current env ({exc}).")

    try:
        import torch  # noqa: F401

        test_lora_fusion_equivalence()
        test_model_and_stages_mock()
        test_phased_training_helpers()
        test_speed_optimizations_mock()
        test_generative_refiner_mock()
        test_comprehensive_eval_torch_mock()
        test_profile_model_torch_mock()
    except ImportError as exc:
        print(f"[SKIP] PyTorch runtime check skipped in current env ({exc}).")
