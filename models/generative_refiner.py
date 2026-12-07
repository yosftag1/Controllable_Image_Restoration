"""Inference-time SD-Turbo Generative Detail Refinement Pass (zero extra GPU VRAM).

Reuses the already-loaded frozen SD-Turbo UNet and VAE inside `ControllableRestorer`
(with all restoration LoRAs and spatial action mods temporarily disabled) to run a
1-to-4-step noise-injected img2img pass guided by CLIP text embeddings, followed by
optional frequency-separated low-frequency structure locking.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from models.controllable_restorer import ControllableRestorer, _spatial_action_context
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
    # Clamp reflect pad to < spatial size
    pad_x = min(rad, max(0, x_f.shape[-1] - 1))
    pad_y = min(rad, max(0, x_f.shape[-2] - 1))
    if pad_x < rad or pad_y < rad:
        # Fallback for tiny tensors
        k_eff = _build_gaussian_kernel_1d(min(sigma, max(0.5, min(x_f.shape[-2], x_f.shape[-1]) / 6.0)), x.device, torch.float32)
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
    n_steps = max(1, min(4, int(steps)))
    t_start = int(round(t_min + (s ** 1.2) * (t_max - t_min)))
    t_start = max(1, min(num_train_timesteps - 1, t_start))
    if n_steps == 1:
        return [t_start]
    # Evenly spaced descending schedule from t_start toward 0 (e.g. [650, 325] for 2 steps)
    raw = [max(1, int(round(t_start * (n_steps - i) / float(n_steps)))) for i in range(n_steps)]
    # Deduplicate while preserving descending order
    out: List[int] = []
    for t in raw:
        if not out or t < out[-1]:
            out.append(t)
    return out


class GenerativeDetailRefiner:
    """Zero-extra-VRAM SD-Turbo img2img detail refiner sharing weights with `ControllableRestorer`."""

    def __init__(self, restorer: ControllableRestorer):
        self.restorer = restorer
        self._tokenizer = None
        self._text_encoder = None
        self._prompt_cache: Dict[str, torch.Tensor] = {}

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

        # Keep cache bounded
        if len(self._prompt_cache) >= 32:
            self._prompt_cache.pop(next(iter(self._prompt_cache)))
        self._prompt_cache[full_prompt] = emb.contiguous()
        return self._prompt_cache[full_prompt]

    def _predict_x0_frozen(
        self,
        z_t: torch.Tensor,
        t_val: int,
        prompt_emb: torch.Tensor,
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
        raw_pred = self.restorer.unet(
            z_t.to(unet_dtype),
            t_tensor,
            encoder_hidden_states=prompt_emb.to(device=dev, dtype=unet_dtype).expand(bsz, -1, -1),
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
        prompt_emb: torch.Tensor,
        seed: int,
        tile_noise_slice: Optional[List[torch.Tensor]] = None,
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

        with generator_lora_context(
            lambda_pix=0.0, lambda_sem=0.0, device=dev, spatial_action_map=None
        ), _spatial_action_context(None, device=dev):
            z_0 = self.restorer.skip_vae.encode_target_latents(tile_padded).float()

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
            z_t = torch.sqrt(abar_0.clamp(min=1e-6)) * z_0 + torch.sqrt((1.0 - abar_0).clamp(min=0.0)) * _get_eps(0)

            hat_z_0 = z_0
            for idx, t_val in enumerate(timesteps):
                hat_z_0 = self._predict_x0_frozen(z_t, t_val, prompt_emb)
                if idx + 1 < len(timesteps):
                    t_next = timesteps[idx + 1]
                    abar_n = abar_table[t_next].float()
                    eps_n = _get_eps(idx + 1)
                    z_t = (
                        torch.sqrt(abar_n.clamp(min=1e-6)) * hat_z_0
                        + torch.sqrt((1.0 - abar_n).clamp(min=0.0)) * eps_n
                    )

            gen_rgb = self.restorer.skip_vae.decode_latents(hat_z_0)[:, :, :th, :tw]
        return gen_rgb.clamp_(0.0, 1.0)

    @torch.no_grad()
    def refine(
        self,
        restored_01: torch.Tensor,
        strength: float = 0.0,
        prompt: str = "",
        structure_lock: float = 0.55,
        steps: int = 2,
        seed: int = 42,
        tile_size: int = 512,
        tile_overlap: int = 96,
        mask_2d: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply tiled SD-Turbo generative refinement + low-frequency structure lock."""
        s = min(1.0, max(0.0, float(strength)))
        if s <= 1e-4:
            return restored_01

        num_sched = int(self.restorer.alphas_cumprod.numel())
        timesteps = compute_refine_timesteps(s, steps=steps, num_train_timesteps=num_sched)
        if not timesteps:
            return restored_01

        prompt_emb = self.encode_prompt(prompt)
        bsz, _, h, w = restored_01.shape
        dev = restored_01.device

        if tile_size <= 0 or (h <= tile_size and w <= tile_size):
            gen_01 = self._refine_tile(restored_01, timesteps, prompt_emb, seed=seed)
        else:
            tile_h = min(h, int(tile_size))
            tile_w = min(w, int(tile_size))
            overlap = min(int(tile_overlap), min(tile_h, tile_w) // 2)
            y_starts = ControllableRestorer._compute_tile_starts(h, tile_h, overlap)
            x_starts = ControllableRestorer._compute_tile_starts(w, tile_w, overlap)

            # Shared full-image latent noise grid so overlapping tiles stay spatially coherent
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
                        src_tile, timesteps, prompt_emb, seed=tile_seed, tile_noise_slice=tile_slice
                    )
                    win = ControllableRestorer._build_tile_feather_window(
                        y0, y1, x0, x1, h, w, overlap, device=dev
                    )
                    acc_rgb[:, :, y0:y1, x0:x1].add_(tile_out.float() * win)
                    acc_w[:, :, y0:y1, x0:x1].add_(win)

            gen_01 = (acc_rgb / acc_w.clamp(min=1e-6)).clamp_(0.0, 1.0)

        lock = min(1.0, max(0.0, float(structure_lock)))
        if lock > 1e-4:
            # Higher structure lock uses a tighter low-pass sigma (down to ~3px at lock=1.0)
            # so faces, edges & geometry stay anchored while micro-texture passes through.
            sigma = 10.0 - 7.0 * lock
            lp_rest = _gaussian_lowpass(restored_01.float(), sigma=sigma)
            lp_gen = _gaussian_lowpass(gen_01.float(), sigma=sigma)
            out_01 = (gen_01.float() + lock * (lp_rest - lp_gen)).clamp_(0.0, 1.0)
        else:
            out_01 = gen_01.float().clamp_(0.0, 1.0)

        # Smooth blend ramp over strength in (0, 0.30] eliminates the discontinuous jump
        # at low slider values (e.g. 0.05) while preserving 100% generative output >= 0.30.
        blend_alpha = min(1.0, s / 0.30)
        if blend_alpha < 1.0:
            out_01 = (restored_01.float() * (1.0 - blend_alpha) + out_01 * blend_alpha).clamp_(0.0, 1.0)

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
