"""Inference-time SD-Turbo Generative Detail Refinement Pass (zero extra GPU VRAM).

Reuses the already-loaded frozen SD-Turbo UNet and VAE inside `ControllableRestorer`
(with all restoration LoRAs and spatial action mods temporarily disabled) to run a
1-to-4-step noise-injected img2img pass with:
  1. Fidelity score-space steering (`eps_pos + w * (eps_pos - eps_neg)`) — zero training
  2. In-loop latent low-frequency anchoring between denoising steps — stops geometry drift
  3. Adaptive spatial strength mask from `|restored - input|` — protects sharp/flat areas
  4. Optional trained `UNetFeatureCorrector` (`up_1 + up_2`) in-space texture correction
"""

import math
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from models.controllable_restorer import ControllableRestorer, _spatial_action_context
from models.feature_corrector import UNetFeatureCorrector
from models.lora_layers import generator_lora_context, infer_module_dtype
from models.semantic_encoder import load_hf_public_safe


def _build_gaussian_kernel_1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    sigma = max(0.5, float(sigma))
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / kernel.sum().clamp(min=1e-8)
    return kernel


def _gaussian_lowpass(x: torch.Tensor, sigma: float = 8.0) -> torch.Tensor:
    """Separable reflect-padded 2D Gaussian low-pass filter on (B, C, H, W) tensor."""
    if sigma <= 0.25 or min(x.shape[-2], x.shape[-1]) < 4:
        return x
    c = x.shape[1]
    k1d = _build_gaussian_kernel_1d(sigma, device=x.device, dtype=torch.float32)
    rad = k1d.numel() // 2
    x_f = x.float()
    pad_x = min(rad, max(0, x_f.shape[-1] - 1))
    pad_y = min(rad, max(0, x_f.shape[-2] - 1))
    if pad_x < rad or pad_y < rad:
        k_eff = _build_gaussian_kernel_1d(
            min(sigma, max(0.5, min(x_f.shape[-2], x_f.shape[-1]) / 6.0)), x.device, torch.float32
        )
        rad = min(k_eff.numel() // 2, max(0, min(x_f.shape[-2], x_f.shape[-1]) - 1))
        if rad == 0:
            return x_f
        k1d = k_eff[k_eff.numel() // 2 - rad : k_eff.numel() // 2 + rad + 1]
        k1d = k1d / k1d.sum().clamp(min=1e-8)

    kx = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    out = F.pad(x_f, (rad, rad, 0, 0), mode="reflect")
    out = F.conv2d(out, kx, groups=c)
    out = F.pad(out, (0, 0, rad, rad), mode="reflect")
    out = F.conv2d(out, ky, groups=c)
    return out


def compute_refine_timesteps(
    strength: float,
    steps: int = 2,
    num_train_timesteps: int = 1000,
    t_min: int = 50,
    t_max: int = 750,
) -> List[int]:
    """Map strength in (0, 1] and step count to descending SD-Turbo timesteps.

    Uses a gentle convex curve (`s ** 1.2`) starting at `t_min=50` so low strengths
    (0.05-0.25) stay tightly grounded to the restored image while 0.6-1.0 still
    reaches full generative freedom (`t_max=750`).
    """
    s = min(1.0, max(0.0, float(strength)))
    if s <= 1e-4:
        return []
    n_steps = max(1, min(12, int(steps)))
    t_start = int(round(t_min + (s ** 1.2) * (t_max - t_min)))
    t_start = max(1, min(num_train_timesteps - 1, t_start))
    if n_steps == 1:
        return [t_start]
    raw = [max(1, int(round(t_start * (n_steps - i) / float(n_steps)))) for i in range(n_steps)]
    out: List[int] = []
    for t in raw:
        if not out or t < out[-1]:
            out.append(t)
    return out


def compute_step_corrector_weight(
    base_strength: float,
    step_idx: int,
    total_steps: int,
    schedule: str = "constant",
) -> float:
    """Compute effective feature-corrector strength for denoising step `step_idx` of `total_steps`."""
    base = max(0.0, float(base_strength))
    if base <= 1e-5:
        return 0.0
    n_tot = max(1, int(total_steps))
    if n_tot <= 1:
        return base

    sched = (schedule or "constant").strip().lower()
    frac = float(step_idx) / float(max(1, n_tot - 1))
    if sched == "linear_decay":
        return base * (1.0 - 0.75 * frac)
    if sched == "linear_ramp":
        return base * (0.25 + 0.75 * frac)
    if sched == "last_only":
        return base if int(step_idx) == (n_tot - 1) else 0.0
    if sched == "first_only":
        return base if int(step_idx) == 0 else 0.0
    if sched == "split_decayed":
        return base / float(n_tot)
    return base


def compute_thin_edge_mask(
    rgb_01: torch.Tensor,
    low_thresh: float = 0.015,
    high_thresh: float = 0.10,
) -> torch.Tensor:
    """Build a seamless [B, 1, H, W] thin-line / edge mask via reflect-padded 3x3 Scharr gradients."""
    x = rgb_01.float()
    if x.shape[1] >= 3:
        y = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    else:
        y = x.mean(dim=1, keepdim=True)

    dev = y.device
    kx = torch.tensor(
        [[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]],
        device=dev,
        dtype=torch.float32,
    ).view(1, 1, 3, 3) / 32.0
    ky = torch.tensor(
        [[-3.0, -10.0, -3.0], [0.0, 0.0, 0.0], [3.0, 10.0, 3.0]],
        device=dev,
        dtype=torch.float32,
    ).view(1, 1, 3, 3) / 32.0

    y_pad = F.pad(y, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(y_pad, kx)
    gy = F.conv2d(y_pad, ky)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-8)

    denom = max(1e-4, float(high_thresh) - float(low_thresh))
    edge = ((mag - float(low_thresh)) / denom).clamp(0.0, 1.0)
    edge = F.max_pool2d(edge, kernel_size=3, stride=1, padding=1)
    edge = _gaussian_lowpass(edge, sigma=1.0).clamp(0.0, 1.0)
    return edge


def compute_adaptive_spatial_mask(
    restored_01: torch.Tensor,
    src_01: torch.Tensor,
    floor: float = 0.35,
    sigma: float = 6.0,
) -> torch.Tensor:
    """Build a smooth [B, 1, H, W] refinement map stronger where `|restored - src|` is large."""
    diff = (restored_01.float() - src_01.float()).abs().mean(dim=1, keepdim=True)
    diff_s = _gaussian_lowpass(diff, sigma=sigma)
    mean_v = diff_s.mean(dim=(2, 3), keepdim=True)
    std_v = diff_s.std(dim=(2, 3), keepdim=True)
    scale = (mean_v + 2.0 * std_v).clamp(min=0.04)
    norm_w = (diff_s / scale).clamp(0.0, 1.0)
    fl = min(1.0, max(0.0, float(floor)))
    return fl + (1.0 - fl) * norm_w


def _collect_pnp_targets(unet: torch.nn.Module):
    """Locate decoder self-attention Q/K projections (up_blocks 1 & 2) and early spatial ResNet (up_blocks 1)."""
    attn_qk = []
    feat_target = None
    up_blocks = getattr(unet, "up_blocks", None)
    if up_blocks is None:
        return attn_qk, feat_target

    for idx in (1, 2):
        if idx >= len(up_blocks):
            continue
        blk = up_blocks[idx]
        for mname, mod in blk.named_modules():
            if mname.endswith(".attn1.to_q") or mname.endswith(".attn1.to_k"):
                attn_qk.append((f"up{idx}.{mname}", mod))

    if len(up_blocks) > 1:
        inner = getattr(up_blocks[1], "block", up_blocks[1])
        resnets = getattr(inner, "resnets", None)
        if resnets is not None and len(resnets) > 1:
            feat_target = ("up1.res1", resnets[1])
    return attn_qk, feat_target


class GenerativeDetailRefiner:
    """Zero-extra-VRAM SD-Turbo img2img detail refiner sharing weights with `ControllableRestorer`."""

    def __init__(
        self,
        restorer: ControllableRestorer,
        feature_corrector: Optional[UNetFeatureCorrector] = None,
    ):
        self.restorer = restorer
        self.feature_corrector: Optional[UNetFeatureCorrector] = feature_corrector
        self.feature_corrector_path: Optional[str] = None
        self._tokenizer = None
        self._text_encoder = None
        self._prompt_cache: Dict[str, torch.Tensor] = {}

    def set_feature_corrector(
        self,
        corrector: Optional[UNetFeatureCorrector],
        path: Optional[str] = None,
    ) -> None:
        self.feature_corrector = corrector
        self.feature_corrector_path = path

    def load_feature_corrector(self, ckpt_path: str, device: Optional[torch.device] = None) -> UNetFeatureCorrector:
        dev = device or next(self.restorer.parameters()).device
        mod = UNetFeatureCorrector.from_checkpoint(ckpt_path, device=dev)
        self.feature_corrector = mod
        self.feature_corrector_path = str(ckpt_path)
        return mod

    def _ensure_clip_cpu(self) -> bool:
        if self._tokenizer is not None and self._text_encoder is not None:
            return True
        repo_id = getattr(self.restorer, "generator_repo_id", None)
        if not repo_id:
            return False
        try:
            from transformers import AutoTokenizer, CLIPTextModel

            self._tokenizer = load_hf_public_safe(AutoTokenizer.from_pretrained, repo_id, subfolder="tokenizer")
            try:
                self._text_encoder = load_hf_public_safe(
                    CLIPTextModel.from_pretrained,
                    repo_id,
                    subfolder="text_encoder",
                    variant="fp16",
                    torch_dtype=torch.float32,
                )
            except Exception:
                self._text_encoder = load_hf_public_safe(
                    CLIPTextModel.from_pretrained, repo_id, subfolder="text_encoder"
                )
            self._text_encoder.eval()
            return True
        except Exception as exc:
            print(f"[GenerativeRefiner] Could not load CLIP text encoder on CPU ({exc}); using default prompt anchor.")
            return False

    def encode_prompt(self, user_prompt: str = "") -> torch.Tensor:
        """Encode optional user subject prompt on CPU (cached by string; 0 MB GPU VRAM)."""
        clean_user = (user_prompt or "").strip()
        if not clean_user:
            return self.restorer.pos_prompt_embeds

        base_pos = str(getattr(self.restorer.config, "DEFAULT_POS_PROMPT", "")).strip()
        full_prompt = f"{clean_user}, {base_pos}" if base_pos else clean_user
        cached = self._prompt_cache.get(full_prompt)
        if cached is not None:
            return cached

        if not self._ensure_clip_cpu():
            return self.restorer.pos_prompt_embeds

        seq_len = int(getattr(self.restorer, "prompt_seq_len", 77))
        max_len = int(getattr(self._tokenizer, "model_max_length", seq_len) or seq_len)
        if max_len <= 0 or max_len > 256:
            max_len = seq_len

        with torch.no_grad():
            inputs = self._tokenizer(
                [full_prompt],
                padding="max_length",
                max_length=max_len,
                truncation=True,
                return_tensors="pt",
            )
            out = self._text_encoder(inputs.input_ids)
            emb = (out[0] if isinstance(out, (tuple, list)) else out.last_hidden_state).detach().clone().float().cpu()

        cross_dim = int(getattr(self.restorer, "cross_attn_dim", emb.shape[-1]))
        if emb.ndim != 3 or emb.shape[-1] != cross_dim:
            return self.restorer.pos_prompt_embeds

        if len(self._prompt_cache) >= 32:
            self._prompt_cache.pop(next(iter(self._prompt_cache)))
        self._prompt_cache[full_prompt] = emb.contiguous()
        return self._prompt_cache[full_prompt]

    def _raw_to_eps(
        self,
        raw_out: torch.Tensor,
        z_t: torch.Tensor,
        sqrt_ab: torch.Tensor,
        sqrt_om: torch.Tensor,
    ) -> torch.Tensor:
        pred_type = getattr(self.restorer, "prediction_type", "epsilon")
        if pred_type == "v_prediction":
            return sqrt_om * z_t.float() + sqrt_ab * raw_out.float()
        if pred_type == "sample":
            return (z_t.float() - sqrt_ab * raw_out.float()) / sqrt_om.clamp(min=1e-6)
        return raw_out.float()

    def _predict_x0_frozen(
        self,
        z_t: torch.Tensor,
        t_val: int,
        prompt_emb: torch.Tensor,
        neg_emb: Optional[torch.Tensor] = None,
        guidance_scale: float = 0.0,
    ) -> torch.Tensor:
        bsz = z_t.shape[0]
        dev = z_t.device
        t_tensor = torch.full((bsz,), int(t_val), device=dev, dtype=torch.long)
        abar_table = (
            self.restorer.alphas_cumprod
            if self.restorer.alphas_cumprod.device == dev
            else self.restorer.alphas_cumprod.to(dev)
        )
        alpha_bar = abar_table.index_select(0, t_tensor).view(-1, 1, 1, 1).float()
        sqrt_ab = torch.sqrt(alpha_bar.clamp(min=1e-6))
        sqrt_om = torch.sqrt((1.0 - alpha_bar).clamp(min=0.0))

        unet_dtype = infer_module_dtype(self.restorer.unet, fallback=z_t.dtype)
        pos_in = prompt_emb.to(device=dev, dtype=unet_dtype)
        if pos_in.shape[0] == 1 and bsz > 1:
            pos_in = pos_in.expand(bsz, -1, -1)

        w_cfg = max(0.0, float(guidance_scale))
        if w_cfg > 1e-4 and neg_emb is not None:
            neg_in = neg_emb.to(device=dev, dtype=unet_dtype)
            if neg_in.shape[0] == 1 and bsz > 1:
                neg_in = neg_in.expand(bsz, -1, -1)
            cat_z = torch.cat([z_t, z_t], dim=0).to(unet_dtype)
            cat_t = torch.cat([t_tensor, t_tensor], dim=0)
            cat_emb = torch.cat([pos_in, neg_in], dim=0)
            raw_all = self.restorer.unet(cat_z, cat_t, encoder_hidden_states=cat_emb).sample.float()
            raw_pos, raw_neg = raw_all.chunk(2, dim=0)
            eps_pos = self._raw_to_eps(raw_pos, z_t, sqrt_ab, sqrt_om)
            eps_neg = self._raw_to_eps(raw_neg, z_t, sqrt_ab, sqrt_om)
            # Gentle clamp keeps distilled SD-Turbo free of contrast/color burn
            delta = (eps_pos - eps_neg).clamp(-2.5, 2.5)
            eps_guided = eps_pos + w_cfg * delta
            return (z_t.float() - sqrt_om * eps_guided) / sqrt_ab

        raw_pred = self.restorer.unet(
            z_t.to(unet_dtype),
            t_tensor,
            encoder_hidden_states=pos_in,
        ).sample.float()

        pred_type = getattr(self.restorer, "prediction_type", "epsilon")
        if pred_type == "v_prediction":
            return sqrt_ab * z_t.float() - sqrt_om * raw_pred
        if pred_type == "sample":
            return raw_pred
        return (z_t.float() - sqrt_om * raw_pred) / sqrt_ab

    @torch.no_grad()
    def _refine_tile(
        self,
        tile_01: torch.Tensor,
        timesteps: List[int],
        text_emb: torch.Tensor,
        neg_emb: Optional[torch.Tensor],
        guidance_scale: float,
        structure_lock: float,
        seed: int,
        pnp_lock: float = 0.0,
        corrector_strength: float = 1.0,
        tile_noise_slice: Optional[List[torch.Tensor]] = None,
        corrector_up1_scale: float = 1.0,
        corrector_up2_scale: float = 1.0,
        corrector_schedule: str = "constant",
        sampler: str = "ancestral",
        ddim_eta: Optional[float] = None,
        skip_vae_strength: float = 0.0,
        skip_vae_edge_mask: bool = True,
    ) -> torch.Tensor:
        _, _, th, tw = tile_01.shape
        pad_h = (8 - th % 8) % 8
        pad_w = (8 - tw % 8) % 8
        if pad_h > 0 or pad_w > 0:
            tile_padded = F.pad(tile_01, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            tile_padded = tile_01

        dev = tile_01.device
        abar_table = (
            self.restorer.alphas_cumprod
            if self.restorer.alphas_cumprod.device == dev
            else self.restorer.alphas_cumprod.to(dev)
        )

        cond_emb = text_emb

        lock = min(1.0, max(0.0, float(structure_lock)))
        pnp_w = min(1.0, max(0.0, float(pnp_lock)))
        pnp_attn_mods, pnp_feat_mod = _collect_pnp_targets(self.restorer.unet) if pnp_w > 1e-4 else ([], None)
        use_pnp = bool(pnp_w > 1e-4 and (pnp_attn_mods or pnp_feat_mod is not None))
        corr_w = max(0.0, float(corrector_strength))
        up1_mult = max(0.0, float(corrector_up1_scale))
        up2_mult = max(0.0, float(corrector_up2_scale))
        use_corr = bool(self.feature_corrector is not None and corr_w > 1e-4)
        corr_up_idxs = self.feature_corrector.target_up_indices() if use_corr else []
        skip_w = min(1.0, max(0.0, float(skip_vae_strength)))
        sampler_mode = (sampler or "ancestral").strip().lower()

        with generator_lora_context(
            lambda_pix=0.0, lambda_sem=0.0, device=dev, spatial_action_map=None
        ), _spatial_action_context(None, device=dev):
            if skip_w > 1e-4:
                z_0_raw, enc_skips = self.restorer.skip_vae.encode_with_skips(tile_padded)
                z_0 = z_0_raw.float()
                edge_mask = compute_thin_edge_mask(tile_padded) if bool(skip_vae_edge_mask) else None
            else:
                z_0 = self.restorer.skip_vae.encode_target_latents(tile_padded).float()
                enc_skips = None
                edge_mask = None
            lp_z0 = _gaussian_lowpass(z_0, sigma=2.0) if (lock > 1e-4 and len(timesteps) > 1) else None
            unet_dtype = infer_module_dtype(self.restorer.unet, fallback=z_0.dtype)
            bsz = z_0.shape[0]

            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed) & 0x7FFFFFFF)

            def _get_eps(step_idx: int) -> torch.Tensor:
                if (
                    tile_noise_slice is not None
                    and step_idx < len(tile_noise_slice)
                    and tile_noise_slice[step_idx].shape == z_0.shape
                ):
                    return tile_noise_slice[step_idx].to(device=dev, dtype=torch.float32)
                return torch.randn(z_0.shape, generator=gen, dtype=torch.float32).to(dev)

            t0 = timesteps[0]
            abar_0 = abar_table[t0].float()
            eps_cur = _get_eps(0)
            z_t = torch.sqrt(abar_0.clamp(min=1e-6)) * z_0 + torch.sqrt((1.0 - abar_0).clamp(min=0.0)) * eps_cur

            hat_z_0 = z_0
            for idx, t_val in enumerate(timesteps):
                pnp_cache: Dict[str, torch.Tensor] = {}
                corr_ref_cache: Dict[str, torch.Tensor] = {}
                t_ref = torch.full((bsz,), int(t_val), device=dev, dtype=torch.long)

                if use_pnp:
                    # Pass 1: capture reference Q/K on noise-matched `z_t_ref` (only needed when PnP is enabled!)
                    cap_handles = []

                    def _make_cap(store: Dict[str, torch.Tensor], k_name: str):
                        def _cap(_m, _i, out):
                            t_o = out[0] if isinstance(out, (tuple, list)) else out
                            if isinstance(t_o, torch.Tensor):
                                store[k_name] = t_o.detach()
                        return _cap

                    for k_name, mod in pnp_attn_mods:
                        cap_handles.append(mod.register_forward_hook(_make_cap(pnp_cache, k_name)))
                    if idx == 0 and pnp_feat_mod is not None:
                        cap_handles.append(pnp_feat_mod[1].register_forward_hook(_make_cap(pnp_cache, pnp_feat_mod[0])))
                    try:
                        abar_v = abar_table[t_val].float()
                        z_t_ref = (
                            torch.sqrt(abar_v.clamp(min=1e-6)) * z_0
                            + torch.sqrt((1.0 - abar_v).clamp(min=0.0)) * eps_cur
                        )
                        ref_emb = cond_emb.to(device=dev, dtype=unet_dtype)
                        if ref_emb.shape[0] == 1 and bsz > 1:
                            ref_emb = ref_emb.expand(bsz, -1, -1)
                        _ = self.restorer.unet(z_t_ref.to(unet_dtype), t_ref, encoder_hidden_states=ref_emb)
                    finally:
                        for h_cap in cap_handles:
                            h_cap.remove()

                inj_handles = []
                if use_pnp and pnp_cache:
                    def _make_inj(ref_t: torch.Tensor, w_blend: float):
                        def _inj(_m, _i, out):
                            if not isinstance(out, torch.Tensor):
                                return out
                            r = ref_t.to(device=out.device, dtype=out.dtype)
                            if out.shape[0] != r.shape[0] and out.shape[0] % r.shape[0] == 0:
                                reps = out.shape[0] // r.shape[0]
                                r = r.repeat(reps, *([1] * (r.ndim - 1)))
                            if r.shape != out.shape:
                                return out
                            return out * (1.0 - w_blend) + r * w_blend
                        return _inj

                    for k_name, mod in pnp_attn_mods:
                        if k_name in pnp_cache:
                            inj_handles.append(mod.register_forward_hook(_make_inj(pnp_cache[k_name], pnp_w)))
                    if idx == 0 and pnp_feat_mod is not None and pnp_feat_mod[0] in pnp_cache:
                        inj_handles.append(
                            pnp_feat_mod[1].register_forward_hook(_make_inj(pnp_cache[pnp_feat_mod[0]], 0.60 * pnp_w))
                        )

                if use_corr:
                    step_corr_w = compute_step_corrector_weight(
                        corr_w, idx, len(timesteps), schedule=corrector_schedule
                    )
                    up_blocks = getattr(self.restorer.unet, "up_blocks", None)
                    if up_blocks is not None and step_corr_w > 1e-5:
                        corr_mod = self.feature_corrector

                        def _make_corr_inj(k_name: str, layer_w: float):
                            def _cinj(_m, _i, out):
                                if not isinstance(out, torch.Tensor):
                                    return out
                                return corr_mod.forward_layer(k_name, out, z_0, t_ref, strength=layer_w)
                            return _cinj

                        for uidx in corr_up_idxs:
                            k_name = f"up_{uidx}"
                            layer_mult = up1_mult if uidx == 1 else (up2_mult if uidx == 2 else 1.0)
                            layer_w = step_corr_w * layer_mult
                            if uidx < len(up_blocks) and layer_w > 1e-5:
                                inj_handles.append(
                                    up_blocks[uidx].register_forward_hook(_make_corr_inj(k_name, layer_w))
                                )

                try:
                    hat_z_0 = self._predict_x0_frozen(
                        z_t,
                        t_val,
                        cond_emb,
                        neg_emb=neg_emb,
                        guidance_scale=guidance_scale,
                    )
                finally:
                    for h_inj in inj_handles:
                        h_inj.remove()

                if idx + 1 < len(timesteps):
                    if lp_z0 is not None:
                        lp_hat = _gaussian_lowpass(hat_z_0, sigma=2.0)
                        hat_z_0 = hat_z_0 + (0.75 * lock) * (lp_z0 - lp_hat)
                    t_next = timesteps[idx + 1]
                    abar_n = abar_table[t_next].float()
                    if sampler_mode in ("ddim", "ddim_hybrid"):
                        abar_cur = abar_table[t_val].float()
                        one_minus_c = (1.0 - abar_cur).clamp(min=1e-6)
                        one_minus_n = (1.0 - abar_n).clamp(min=0.0)
                        eps_hat = (z_t.float() - torch.sqrt(abar_cur.clamp(min=1e-6)) * hat_z_0) / torch.sqrt(one_minus_c)
                        eta = (
                            (0.0 if sampler_mode == "ddim" else 0.35)
                            if ddim_eta is None
                            else min(1.0, max(0.0, float(ddim_eta)))
                        )
                        ratio = (1.0 - abar_cur / abar_n.clamp(min=1e-6)).clamp(min=0.0)
                        sigma_sq = torch.minimum((eta * eta) * (one_minus_n / one_minus_c) * ratio, one_minus_n)
                        sigma = torch.sqrt(sigma_sq.clamp(min=0.0))
                        dir_scale = torch.sqrt((one_minus_n - sigma_sq).clamp(min=0.0))
                        if eta > 1e-5:
                            eps_fresh = _get_eps(idx + 1)
                            noise_term = dir_scale * eps_hat + sigma * eps_fresh
                        else:
                            noise_term = dir_scale * eps_hat
                        z_t = torch.sqrt(abar_n.clamp(min=1e-6)) * hat_z_0 + noise_term
                        eps_cur = noise_term / torch.sqrt(one_minus_n.clamp(min=1e-6))
                    else:
                        eps_cur = _get_eps(idx + 1)
                        z_t = (
                            torch.sqrt(abar_n.clamp(min=1e-6)) * hat_z_0
                            + torch.sqrt((1.0 - abar_n).clamp(min=0.0)) * eps_cur
                        )

            if enc_skips is not None and skip_w > 1e-4:
                gen_rgb = self.restorer.skip_vae.decode_latents_with_edge_skips(
                    hat_z_0,
                    enc_skips,
                    skip_strength=skip_w,
                    edge_mask_01=edge_mask,
                    high_res_only=True,
                    release_skips=True,
                )[:, :, :th, :tw]
            else:
                gen_rgb = self.restorer.skip_vae.decode_latents(hat_z_0)[:, :, :th, :tw]
        return gen_rgb.clamp_(0.0, 1.0)

    @torch.no_grad()
    def refine(
        self,
        restored_01: torch.Tensor,
        strength: float = 0.0,
        prompt: str = "",
        structure_lock: float = 0.75,
        steps: int = 1,
        seed: int = 42,
        tile_size: int = 512,
        tile_overlap: int = 96,
        mask_2d: Optional[torch.Tensor] = None,
        guidance_scale: float = 0.25,
        src_01: Optional[torch.Tensor] = None,
        adaptive_strength: bool = True,
        pnp_lock: float = 0.0,
        corrector_strength: float = 0.85,
        corrector_up1_scale: float = 1.0,
        corrector_up2_scale: float = 1.0,
        corrector_schedule: str = "constant",
        sampler: str = "ancestral",
        ddim_eta: Optional[float] = None,
        skip_vae_strength: float = 0.0,
        skip_vae_edge_mask: bool = True,
    ) -> torch.Tensor:
        """Apply tiled SD-Turbo generative refinement with score steering, in-loop anchoring & adaptive masking."""
        s = min(1.0, max(0.0, float(strength)))
        if s <= 1e-4:
            return restored_01

        num_sched = int(self.restorer.alphas_cumprod.numel())
        timesteps = compute_refine_timesteps(s, steps=steps, num_train_timesteps=num_sched)
        if not timesteps:
            return restored_01

        text_emb = self.encode_prompt(prompt)
        neg_emb = getattr(self.restorer, "neg_prompt_embeds", None)
        bsz, _, h, w = restored_01.shape
        dev = restored_01.device

        if tile_size <= 0 or (h <= tile_size and w <= tile_size):
            gen_01 = self._refine_tile(
                restored_01,
                timesteps,
                text_emb=text_emb,
                neg_emb=neg_emb,
                guidance_scale=guidance_scale,
                structure_lock=structure_lock,
                seed=seed,
                pnp_lock=pnp_lock,
                corrector_strength=corrector_strength,
                corrector_up1_scale=corrector_up1_scale,
                corrector_up2_scale=corrector_up2_scale,
                corrector_schedule=corrector_schedule,
                sampler=sampler,
                ddim_eta=ddim_eta,
                skip_vae_strength=skip_vae_strength,
                skip_vae_edge_mask=skip_vae_edge_mask,
            )
        else:
            tile_h = min(h, int(tile_size))
            tile_w = min(w, int(tile_size))
            overlap = min(int(tile_overlap), min(tile_h, tile_w) // 2)
            y_starts = ControllableRestorer._compute_tile_starts(h, tile_h, overlap)
            x_starts = ControllableRestorer._compute_tile_starts(w, tile_w, overlap)

            lat_ch = int(getattr(self.restorer.unet.config, "in_channels", 4))
            lat_h = (h + 7) // 8
            lat_w = (w + 7) // 8
            noise_gen = torch.Generator(device="cpu")
            noise_gen.manual_seed(int(seed) & 0x7FFFFFFF)
            full_noises = [
                torch.randn((bsz, lat_ch, lat_h, lat_w), generator=noise_gen, dtype=torch.float32)
                for _ in range(len(timesteps))
            ]

            acc_rgb = torch.zeros_like(restored_01, dtype=torch.float32)
            acc_w = torch.zeros((1, 1, h, w), device=dev, dtype=torch.float32)

            for ty_i, y0 in enumerate(y_starts):
                y1 = y0 + tile_h
                for tx_i, x0 in enumerate(x_starts):
                    x1 = x0 + tile_w
                    src_tile = restored_01[:, :, y0:y1, x0:x1]
                    tile_slice: Optional[List[torch.Tensor]] = None
                    if y0 % 8 == 0 and x0 % 8 == 0:
                        ly0, lx0 = y0 // 8, x0 // 8
                        ly1, lx1 = ly0 + (tile_h + 7) // 8, lx0 + (tile_w + 7) // 8
                        if ly1 <= lat_h and lx1 <= lat_w:
                            tile_slice = [n[:, :, ly0:ly1, lx0:lx1] for n in full_noises]
                    tile_seed = int(seed) + ty_i * 1009 + tx_i * 37
                    tile_out = self._refine_tile(
                        src_tile,
                        timesteps,
                        text_emb=text_emb,
                        neg_emb=neg_emb,
                        guidance_scale=guidance_scale,
                        structure_lock=structure_lock,
                        seed=tile_seed,
                        pnp_lock=pnp_lock,
                        corrector_strength=corrector_strength,
                        tile_noise_slice=tile_slice,
                        corrector_up1_scale=corrector_up1_scale,
                        corrector_up2_scale=corrector_up2_scale,
                        corrector_schedule=corrector_schedule,
                        sampler=sampler,
                        ddim_eta=ddim_eta,
                        skip_vae_strength=skip_vae_strength,
                        skip_vae_edge_mask=skip_vae_edge_mask,
                    )
                    win = ControllableRestorer._build_tile_feather_window(
                        y0, y1, x0, x1, h, w, overlap, device=dev
                    )
                    acc_rgb[:, :, y0:y1, x0:x1].add_(tile_out.float() * win)
                    acc_w[:, :, y0:y1, x0:x1].add_(win)

            gen_01 = (acc_rgb / acc_w.clamp(min=1e-6)).clamp_(0.0, 1.0)

        lock = min(1.0, max(0.0, float(structure_lock)))
        if lock > 1e-4:
            sigma = 10.0 - 7.0 * lock
            lp_rest = _gaussian_lowpass(restored_01.float(), sigma=sigma)
            lp_gen = _gaussian_lowpass(gen_01.float(), sigma=sigma)
            out_01 = (gen_01.float() + lock * (lp_rest - lp_gen)).clamp_(0.0, 1.0)
        else:
            out_01 = gen_01.float().clamp_(0.0, 1.0)

        # Smooth blend ramp over strength in (0, 0.30] eliminates the discontinuous jump
        blend_alpha = min(1.0, s / 0.30)
        if blend_alpha < 1.0:
            out_01 = (restored_01.float() * (1.0 - blend_alpha) + out_01 * blend_alpha).clamp_(0.0, 1.0)

        # Adaptive spatial mask: refine stronger where restorer reconstructed heavy degradation
        if adaptive_strength and src_01 is not None and src_01.shape == restored_01.shape:
            adapt_w = compute_adaptive_spatial_mask(restored_01, src_01, floor=0.35, sigma=6.0)
            out_01 = (restored_01.float() * (1.0 - adapt_w) + out_01 * adapt_w).clamp_(0.0, 1.0)

        if mask_2d is not None:
            m = mask_2d.to(device=dev, dtype=torch.float32)
            if m.ndim == 2:
                m = m.unsqueeze(0).unsqueeze(0)
            elif m.ndim == 3:
                m = m.unsqueeze(1)
            if m.shape[-2:] != (h, w):
                m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
            m = m.clamp(0.0, 1.0)
            out_01 = (restored_01.float() * (1.0 - m) + out_01 * m).clamp_(0.0, 1.0)

        return out_01.to(restored_01.dtype)
