"""Skip-Connected AutoencoderKL with 4-Scale Discrepancy-Gated CFW & Action-Routed Encoder/Decoder LoRA.

1. `vae.encoder` supports action-routed `enc_fid` LoRA (`VAE_ENC_LORA_RANK=12`, strictly gated by
   structural sliders so tone-only and identity inputs incur zero latent shift).
2. `SKIP_BRIDGE_MODE="cfw_4scale"` taps all 4 pre-downsample encoder scales (`1x` HxW, `1/2x`, `1/4x`, `1/8x`),
   pre-cleans encoder features conditioned on `action_map`, and gates each pixel/channel using the discrepancy
   `|h_enc - h_dec|` against UNet-decoded features before injecting into `dec.up_blocks[0..3]` (including full `1x` HxW!).
3. Retains `"legacy_3scale"` (`_SpatialSkipBridge`) so V7 checkpoints remain 100% backward-compatible.
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .lora_layers import infer_module_dtype, inject_generator_dual_lora


class _SpatialSkipBridge(nn.Module):
    """Lean action-gated spatial skip bridge from VAE Encoder to VAE Decoder."""

    def __init__(
        self,
        enc_channels: int,
        dec_channels: int,
        num_actions: int,
        hidden_dim: int = 64,
    ):
        super().__init__()
        enc_groups = 32
        while enc_channels % enc_groups != 0 and enc_groups > 1:
            enc_groups //= 2
        self.norm = nn.GroupNorm(num_groups=enc_groups, num_channels=enc_channels, affine=False)

        mid_ch = min(96, max(32, enc_channels // 4))
        self.in_proj = nn.Conv2d(enc_channels, mid_ch, kernel_size=1, bias=False)
        self.dw_conv = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, groups=mid_ch, bias=False)
        nn.init.kaiming_uniform_(self.dw_conv.weight, a=math.sqrt(5))
        self.dw_conv.weight.data.mul_(0.50)

        self.act_mlp = nn.Sequential(
            nn.Conv2d(num_actions, hidden_dim, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, mid_ch, kernel_size=1),
        )
        nn.init.normal_(self.act_mlp[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.act_mlp[-1].bias)

        # Zero-init without bias guarantees step-0 identity and zero DC color shift
        self.zero_proj = nn.Conv2d(mid_ch, dec_channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.zero_proj.weight)

    def forward(
        self,
        dec_feat: torch.Tensor,
        enc_skip: torch.Tensor,
        action_map: torch.Tensor,
        keep_mask: torch.Tensor,
        detail_scale: float = 0.0,
    ) -> torch.Tensor:
        del detail_scale
        target_hw = dec_feat.shape[-2:]
        if enc_skip.shape[-2:] != target_hw:
            enc_skip_f = F.interpolate(enc_skip.float(), size=target_hw, mode="bilinear", align_corners=False)
        else:
            enc_skip_f = enc_skip.float()

        if action_map.shape[-2:] != target_hw:
            a_local = F.interpolate(action_map.float(), size=target_hw, mode="area")
        else:
            a_local = action_map.float()

        h = self.in_proj(self.norm(enc_skip_f))
        h = F.silu(h + self.dw_conv(h))
        gate = torch.sigmoid(self.act_mlp(a_local))

        bridge = self.zero_proj(gate * h) * keep_mask.to(dtype=torch.float32, device=dec_feat.device)
        return dec_feat + bridge.to(dec_feat.dtype)


class _DiscrepancyCFWSkipBridge(nn.Module):
    """4-Scale Discrepancy-Gated Controllable Feature Warping (CFW) bridge (`1x`, `1/2x`, `1/4x`, `1/8x`).

    Pre-cleans encoder skip features using `action_map`, then compares normalized encoder vs. UNet-restored
    decoder features `|h_enc - h_dec|` at every pixel so intact sharp background/text strokes bypass the
    4-channel `f8` bottleneck while motion-blur ghosts or veil discrepancies are locally rejected.
    """

    def __init__(
        self,
        enc_channels: int,
        dec_channels: int,
        num_actions: int,
        hidden_dim: int = 64,
    ):
        super().__init__()
        enc_groups = 32
        while enc_channels % enc_groups != 0 and enc_groups > 1:
            enc_groups //= 2
        dec_groups = 32
        while dec_channels % dec_groups != 0 and dec_groups > 1:
            dec_groups //= 2

        self.enc_norm = nn.GroupNorm(num_groups=enc_groups, num_channels=enc_channels, affine=False)
        self.dec_norm = nn.GroupNorm(num_groups=dec_groups, num_channels=dec_channels, affine=False)

        # Lean high-res mid_ch (32 at 512px, 64 at 256px/128px/64px) cuts 512px bridge HBM bandwidth by ~2x
        mid_ch = min(64, max(24, min(enc_channels, dec_channels) // 4))
        self.enc_proj = nn.Conv2d(enc_channels, mid_ch, kernel_size=1, bias=False)
        self.dec_proj = nn.Conv2d(dec_channels, mid_ch, kernel_size=1, bias=False)

        # Action-conditioned encoder feature pre-cleaner (denoises/deblocks 1x & 1/2x skips before fusion)
        self.act_clean_mlp = nn.Sequential(
            nn.Conv2d(num_actions, hidden_dim, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, mid_ch * 2, kernel_size=1),
        )
        nn.init.zeros_(self.act_clean_mlp[-1].weight)
        nn.init.zeros_(self.act_clean_mlp[-1].bias)

        self.clean_dw = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, groups=mid_ch, bias=False)
        self.clean_pw = nn.Conv2d(mid_ch, mid_ch, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.clean_dw.weight, a=math.sqrt(5))
        self.clean_dw.weight.data.mul_(0.40)

        # Discrepancy-aware spatial+channel gate over [h_enc, h_dec, |h_enc - h_dec|, a_local, detail_scale]
        gate_in_ch = mid_ch * 3 + num_actions + 1
        self.gate_net = nn.Sequential(
            nn.Conv2d(gate_in_ch, mid_ch, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, groups=mid_ch),
            nn.SiLU(),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=1),
        )
        nn.init.normal_(self.gate_net[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gate_net[-1].bias)

        # Zero-init without bias guarantees step-0 identity and zero DC color shift
        self.zero_proj = nn.Conv2d(mid_ch, dec_channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.zero_proj.weight)

    def forward(
        self,
        dec_feat: torch.Tensor,
        enc_skip: torch.Tensor,
        action_map: torch.Tensor,
        keep_mask: torch.Tensor,
        detail_scale: float = 0.0,
    ) -> torch.Tensor:
        target_hw = dec_feat.shape[-2:]
        dev_type = dec_feat.device.type
        if dev_type in ("cuda", "xla", "cpu"):
            try:
                ac_on = bool(torch.is_autocast_enabled(dev_type))
            except TypeError:
                ac_on = bool(torch.is_autocast_enabled())
        else:
            ac_on = bool(torch.is_autocast_enabled())
        if ac_on and dev_type == "xla":
            use_bf16 = True
        elif ac_on:
            ac_dt = (
                torch.get_autocast_dtype(dev_type)
                if hasattr(torch, "get_autocast_dtype")
                else dec_feat.dtype
            )
            use_bf16 = ac_dt == torch.bfloat16
        else:
            use_bf16 = False
        # Stay in native BF16 under CUDA/XLA BF16 autocast (cuts 512x512 HBM traffic 2x vs forced FP32)
        work_dt = torch.bfloat16 if use_bf16 else torch.float32

        if enc_skip.shape[-2:] != target_hw:
            enc_skip_w = F.interpolate(enc_skip.to(work_dt), size=target_hw, mode="bilinear", align_corners=False)
        else:
            enc_skip_w = enc_skip.to(work_dt)

        if action_map.shape[-2:] != target_hw:
            a_local = F.interpolate(action_map.to(work_dt), size=target_hw, mode="area")
        else:
            a_local = action_map.to(work_dt)

        enc_p = self.enc_proj(self.enc_norm(enc_skip_w))
        c_gamma, c_beta = self.act_clean_mlp(a_local).chunk(2, dim=1)
        h_enc = F.silu(enc_p * (1.0 + 0.5 * torch.tanh(c_gamma)) + c_beta)
        h_enc = h_enc + self.clean_pw(F.silu(self.clean_dw(h_enc)))

        h_dec = F.silu(self.dec_proj(self.dec_norm(dec_feat.to(work_dt))))
        discrepancy = (h_enc - h_dec).abs()
        d_chan = torch.full(
            (dec_feat.shape[0], 1, target_hw[0], target_hw[1]),
            float(detail_scale),
            device=dec_feat.device,
            dtype=h_enc.dtype,
        )

        gate = torch.sigmoid(
            self.gate_net(torch.cat([h_enc, h_dec, discrepancy, a_local.to(h_enc.dtype), d_chan], dim=1))
        )
        bridge = self.zero_proj(gate * h_enc) * keep_mask.to(dtype=h_enc.dtype, device=dec_feat.device)
        return dec_feat + bridge.to(dec_feat.dtype)


def _run_vae_resnet(resnet: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Invoke diffusers AutoencoderKL ResnetBlock2D safely across diffusers versions."""
    try:
        return resnet(x, None)
    except TypeError:
        return resnet(x)


def _run_vae_up_block(up_block: nn.Module, h: torch.Tensor, use_ckpt: bool) -> torch.Tensor:
    """Run AutoencoderKL UpDecoderBlock2D with per-ResNet checkpointing (cuts 512x512 peak VRAM by ~3x)."""
    if use_ckpt and hasattr(up_block, "resnets"):
        for resnet in up_block.resnets:
            h = grad_checkpoint(_run_vae_resnet, resnet, h, use_reentrant=False)
        upsamplers = getattr(up_block, "upsamplers", None)
        if upsamplers:
            for upsampler in upsamplers:
                h = grad_checkpoint(upsampler, h, use_reentrant=False)
        return h
    return grad_checkpoint(up_block, h, use_reentrant=False) if use_ckpt else up_block(h)


class _MockAsymmetricDownsample2D(nn.Module):
    """Mimics diffusers AutoencoderKL Downsample2D: asymmetric pad (0,1,0,1) + Conv2d(k=3, s=2, p=0)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.downsamplers_conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.downsamplers_conv(F.pad(x, (0, 1, 0, 1))))


class _MockTinyVAE(nn.Module):
    """Compact AutoencoderKL-compatible 8x VAE for fast offline unit testing."""

    class _Cfg:
        scaling_factor = 0.18215
        latent_channels = 4

    def __init__(self, base_ch: int = 32):
        super().__init__()
        self.config = self._Cfg()
        self.quant_conv = nn.Conv2d(8, 8, kernel_size=1)
        self.post_quant_conv = nn.Conv2d(4, 4, kernel_size=1)

        self.encoder = nn.Module()
        self.encoder.conv_in = nn.Conv2d(3, base_ch, kernel_size=3, padding=1)
        self.encoder.down_blocks = nn.ModuleList(
            [
                _MockAsymmetricDownsample2D(base_ch, base_ch),
                _MockAsymmetricDownsample2D(base_ch, base_ch * 2),
                _MockAsymmetricDownsample2D(base_ch * 2, base_ch * 4),
                nn.Sequential(nn.Conv2d(base_ch * 4, base_ch * 4, 3, stride=1, padding=1), nn.SiLU()),
            ]
        )
        self.encoder.mid_block = nn.Sequential(
            nn.Conv2d(base_ch * 4, base_ch * 4, 3, padding=1),
            nn.SiLU(),
        )
        self.encoder.conv_norm_out = nn.GroupNorm(8, base_ch * 4)
        self.encoder.conv_act = nn.SiLU()
        self.encoder.conv_out = nn.Conv2d(base_ch * 4, 8, kernel_size=3, padding=1)

        self.decoder = nn.Module()
        self.decoder.conv_in = nn.Conv2d(4, base_ch * 4, kernel_size=3, padding=1)
        self.decoder.mid_block = nn.Sequential(
            nn.Conv2d(base_ch * 4, base_ch * 4, 3, padding=1),
            nn.SiLU(),
        )
        self.decoder.up_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(base_ch * 4, base_ch * 4, 3, padding=1),
                    nn.SiLU(),
                ),
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(base_ch * 4, base_ch * 2, 3, padding=1),
                    nn.SiLU(),
                ),
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(base_ch * 2, base_ch, 3, padding=1),
                    nn.SiLU(),
                ),
                nn.Sequential(nn.Conv2d(base_ch, base_ch, 3, padding=1), nn.SiLU()),
            ]
        )
        self.decoder.conv_norm_out = nn.GroupNorm(8, base_ch)
        self.decoder.conv_act = nn.SiLU()
        self.decoder.conv_out = nn.Conv2d(base_ch, 3, kernel_size=3, padding=1)


class SkipConnectedVAE(nn.Module):
    """Wraps AutoencoderKL with destructive-task skip shutdown & Stage-2 detail-gated Decoder LoRA."""

    def __init__(self, vae: nn.Module, config):
        super().__init__()
        self.vae = vae
        self.config = config
        self.scaling_factor = float(getattr(vae.config, "scaling_factor", 0.18215))
        self.gradient_checkpointing = bool(
            getattr(config, "VAE_GRADIENT_CHECKPOINTING", getattr(config, "GRADIENT_CHECKPOINTING", True))
        )

        for p in self.vae.parameters():
            p.requires_grad = False

        deg_names = list(getattr(config, "DEGRADATION_TYPES", []))
        signed_set = set(getattr(config, "SIGNED_ACTION_TYPES", ["exposure", "warmth"]))
        struct_idx = [i for i, n in enumerate(deg_names) if n not in signed_set]
        self.register_buffer("struct_action_indices", torch.tensor(struct_idx, dtype=torch.long), persistent=False)

        raw_destr = getattr(
            config,
            "DESTRUCTIVE_SKIP_ACTIONS",
            ["deblur_motion", "super_resolution", "sharpen_focus", "dehaze", "deflare", "dereflection"],
        )
        destr_set = set(raw_destr)
        destr_idx = [i for i, n in enumerate(deg_names) if n in destr_set]
        self.register_buffer("destructive_action_indices", torch.tensor(destr_idx, dtype=torch.long), persistent=False)

        raw_detail = getattr(config, "DETAIL_ACTION_TYPES", None)
        if raw_detail:
            detail_set = set(raw_detail)
            detail_idx = [i for i, n in enumerate(deg_names) if n in detail_set]
        else:
            detail_idx = list(struct_idx)
        if not detail_idx:
            detail_idx = list(struct_idx)
        self.register_buffer("detail_action_indices", torch.tensor(detail_idx, dtype=torch.long), persistent=False)

        self.skip_bridge_mode = str(getattr(config, "SKIP_BRIDGE_MODE", "cfw_4scale") or "cfw_4scale").strip().lower()
        self.is_cfw_4scale = self.skip_bridge_mode == "cfw_4scale"
        self.num_skip_levels = 4 if self.is_cfw_4scale else 3

        # Action-routed VAE Encoder LoRA (`enc_fid` in V8 cfw_4scale: exact 0.0 delta on tone-only/identity!)
        enc_rank = int(getattr(config, "VAE_ENC_LORA_RANK", 0) or 0)
        enc_alpha = float(getattr(config, "VAE_ENC_LORA_ALPHA", float(enc_rank)))
        if enc_rank > 0:
            if self.is_cfw_4scale and struct_idx:
                enc_pix_params, _ = inject_generator_dual_lora(
                    self.vae.encoder,
                    rank=0,
                    alpha=0.0,
                    conv_rank=0,
                    conv_alpha=0.0,
                    expert_specs=[{"name": "enc_fid", "indices": list(struct_idx), "rank": enc_rank}],
                    sem_rank=0,
                    sem_alpha=0.0,
                    include_conv=True,
                )
            else:
                enc_pix_params, _ = inject_generator_dual_lora(
                    self.vae.encoder,
                    rank=enc_rank,
                    alpha=enc_alpha,
                    expert_specs=None,
                    sem_rank=0,
                    sem_alpha=0.0,
                    include_conv=True,
                )
        else:
            enc_pix_params = []
        self.vae_pix_lora_params = list(enc_pix_params)

        # Probe skip & decoder channel dimensions before wrapping decoder convs
        with torch.no_grad():
            enc_dev = next(self.vae.encoder.parameters()).device
            dummy = torch.zeros(1, 3, 64, 64, device=enc_dev)
            z_dummy, enc_skips = self._raw_encode(dummy)
            dec_channels = self._probe_decoder_channels(z_dummy)

        # VAE Decoder LoRA, two independent branches on the same wrapped decoder layers:
        #   * Stage-2 detail-gated `sem_branch` (scaled by detail_scale, routed by DETAIL_ACTION_TYPES)
        #   * Fidelity `dec_fid` expert (pixel group, scaled by fidelity_scale, routed spatially by the
        #     structural sliders -> exactly 0 where no structural slider is active, e.g. tone-only/identity)
        dec_sem_rank = int(getattr(config, "VAE_DEC_LORA_RANK", 8) or 0)
        dec_sem_alpha = float(getattr(config, "VAE_DEC_LORA_ALPHA", float(dec_sem_rank)))
        dec_pix_rank = int(getattr(config, "VAE_DEC_PIX_LORA_RANK", 0) or 0)
        dec_pix_specs = (
            [{"name": "dec_fid", "indices": list(struct_idx), "rank": dec_pix_rank}]
            if (dec_pix_rank > 0 and struct_idx)
            else None
        )
        if dec_sem_rank > 0 or dec_pix_specs:
            dec_pix_params, dec_sem_params = inject_generator_dual_lora(
                self.vae.decoder,
                rank=0,
                alpha=0.0,
                conv_rank=0,
                conv_alpha=0.0,
                expert_specs=dec_pix_specs,
                sem_rank=dec_sem_rank,
                sem_alpha=dec_sem_alpha,
                sem_conv_rank=dec_sem_rank,
                sem_conv_alpha=dec_sem_alpha,
                sem_indices=detail_idx,
                include_conv=True,
            )
        else:
            dec_pix_params, dec_sem_params = [], []
        self.vae_sem_lora_params = list(dec_sem_params)
        # Kept separate from `vae_pix_lora_params` (encoder) so encoder grad-checkpointing stays off
        self.vae_dec_pix_lora_params = list(dec_pix_params)

        num_actions = config.NUM_ACTIONS
        mod_hidden = getattr(config, "SPATIAL_MOD_HIDDEN_DIM", 64)
        self.skip_dropout_prob = float(getattr(config, "SKIP_DROPOUT_PROB", 0.15))

        # Destructive-skip fade per decoder level (deepest 1/8x -> shallowest 1x in cfw_4scale).
        if self.is_cfw_4scale:
            self.destr_base_fade = (0.55, 0.65, 0.72, 0.78)
            self.destr_detail_fade = (0.08, 0.08, 0.06, 0.05)
            skip_order = (3, 2, 1, 0)
            bridge_cls = _DiscrepancyCFWSkipBridge
        else:
            self.destr_base_fade = (0.90, 0.95, 0.98)
            self.destr_detail_fade = (0.05, 0.03, 0.00)
            skip_order = (2, 1, 0)
            bridge_cls = _SpatialSkipBridge

        self.skip_order: Tuple[int, ...] = skip_order
        self.skip_fade_mode = str(getattr(config, "SKIP_FADE_MODE", "fixed") or "fixed").strip().lower()
        if self.skip_fade_mode == "learned" and len(destr_idx) > 0:
            init = torch.tensor(self.destr_base_fade, dtype=torch.float32).clamp(1e-3, 1.0 - 1.0e-3)
            init_logit = torch.log(init / (1.0 - init)).view(self.num_skip_levels, 1).repeat(1, len(destr_idx))
            self.skip_fade_logit: Optional[nn.Parameter] = nn.Parameter(init_logit)
        else:
            self.skip_fade_mode = "fixed"
            self.skip_fade_logit = None

        self.up_skip_bridges = nn.ModuleList(
            [
                bridge_cls(
                    enc_skips[s_idx].shape[1],
                    dec_channels[lvl_idx],
                    num_actions,
                    hidden_dim=mod_hidden,
                )
                for lvl_idx, s_idx in enumerate(skip_order)
            ]
        )

    def _raw_encode(
        self, x_minus1_to_1: torch.Tensor, collect_skips: bool = True
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        enc = self.vae.encoder
        vae_dtype = infer_module_dtype(enc, fallback=x_minus1_to_1.dtype)
        use_ckpt = (
            getattr(self, "gradient_checkpointing", False)
            and self.training
            and torch.is_grad_enabled()
            and len(self.vae_pix_lora_params) > 0
        )

        h = enc.conv_in(x_minus1_to_1.to(vae_dtype))
        if use_ckpt and not h.requires_grad:
            h = h.requires_grad_(True)
        skips: List[torch.Tensor] = []

        num_down = len(enc.down_blocks)
        if self.is_cfw_4scale:
            has_resnets = num_down > 0 and hasattr(enc.down_blocks[0], "resnets")
            if has_resnets:
                # diffusers AutoencoderKL: tap pre-downsample features at [1x, 1/2x, 1/4x, 1/8x]
                # Only checkpoint high-res stages (1x & 1/2x); 1/4x & 1/8x are tiny in VRAM so skipping recompute is free speed
                for idx, down_block in enumerate(enc.down_blocks):
                    ckpt_blk = use_ckpt and (idx <= 1)
                    for resnet in down_block.resnets:
                        h = (
                            grad_checkpoint(_run_vae_resnet, resnet, h, use_reentrant=False)
                            if ckpt_blk
                            else _run_vae_resnet(resnet, h)
                        )
                    if collect_skips and idx < 4:
                        skips.append(h)
                    downsamplers = getattr(down_block, "downsamplers", None)
                    if downsamplers:
                        for downsampler in downsamplers:
                            h = (
                                grad_checkpoint(downsampler, h, use_reentrant=False)
                                if ckpt_blk
                                else downsampler(h)
                            )
            else:
                # _MockTinyVAE: conv_in is 1x (HxW), down_blocks[0..2] output [1/2x, 1/4x, 1/8x]
                if collect_skips:
                    skips.append(h)
                for idx, down_block in enumerate(enc.down_blocks):
                    h = grad_checkpoint(down_block, h, use_reentrant=False) if use_ckpt else down_block(h)
                    if collect_skips and idx < num_down - 1:
                        skips.append(h)
        else:
            for idx, down_block in enumerate(enc.down_blocks):
                h = grad_checkpoint(down_block, h, use_reentrant=False) if use_ckpt else down_block(h)
                if collect_skips and idx < num_down - 1:
                    skips.append(h)

        h = grad_checkpoint(enc.mid_block, h, use_reentrant=False) if use_ckpt else enc.mid_block(h)
        h = enc.conv_norm_out(h)
        h = enc.conv_act(h)
        moments = enc.conv_out(h)
        if getattr(self.vae, "quant_conv", None) is not None:
            moments = self.vae.quant_conv(moments)

        mean, _ = torch.chunk(moments, 2, dim=1)
        latents = mean * self.scaling_factor
        return latents, skips

    def _probe_decoder_channels(self, z: torch.Tensor) -> List[int]:
        dec = self.vae.decoder
        vae_dtype = infer_module_dtype(dec, fallback=z.dtype)
        h = z.to(vae_dtype) / self.scaling_factor
        if getattr(self.vae, "post_quant_conv", None) is not None:
            h = self.vae.post_quant_conv(h)
        h = dec.conv_in(h)
        h = dec.mid_block(h)

        ch_list: List[int] = []
        for idx, up_block in enumerate(dec.up_blocks):
            if idx < self.num_skip_levels:
                ch_list.append(int(h.shape[1]))
            h = up_block(h)
        return ch_list

    def encode_with_skips(self, rgb_01: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        x_norm = rgb_01 * 2.0 - 1.0
        return self._raw_encode(x_norm, collect_skips=True)

    def encode_target_latents(self, rgb_01: torch.Tensor) -> torch.Tensor:
        """Encode clean/selective target RGB image in [0, 1] into frozen-VAE target latents."""
        x_norm = rgb_01 * 2.0 - 1.0
        latents, _ = self._raw_encode(x_norm, collect_skips=False)
        return latents

    def decode_with_skips(
        self,
        latents: torch.Tensor,
        enc_skips: List[torch.Tensor],
        action_map: torch.Tensor,
        skip_scale: float = 1.0,
        detail_scale: float = 0.0,
        release_skips: bool = False,
        skip_preserve: float = 0.0,
    ) -> torch.Tensor:
        """Decode latents to [0, 1] RGB, suppressing blurry/veiled skips on destructive tasks."""
        dec = self.vae.decoder
        vae_dtype = infer_module_dtype(dec, fallback=latents.dtype)
        use_ckpt = getattr(self, "gradient_checkpointing", False) and self.training and torch.is_grad_enabled()

        bsz = latents.shape[0]
        if self.training and torch.is_grad_enabled() and self.skip_dropout_prob > 0.0:
            keep_prob = max(0.0, min(1.0, 1.0 - self.skip_dropout_prob))
            raw_keep = (
                torch.rand((bsz, 1, 1, 1), device=latents.device, dtype=torch.float32) < keep_prob
            ).float()
            if bsz >= 1 and float(skip_scale) > 0.0:
                fallback = torch.zeros_like(raw_keep)
                fallback[0] = 1.0
                raw_keep = torch.where(raw_keep.sum() > 0.0, raw_keep, fallback)
            keep_mask = raw_keep * float(skip_scale)
        else:
            keep_mask = torch.full((bsz, 1, 1, 1), float(skip_scale), device=latents.device, dtype=torch.float32)

        h = (latents / self.scaling_factor).to(vae_dtype)
        if getattr(self.vae, "post_quant_conv", None) is not None:
            h = self.vae.post_quant_conv(h)

        h = dec.conv_in(h)
        if use_ckpt and not h.requires_grad:
            h = h.requires_grad_(True)
        # dec.mid_block & up_blocks[0..1] (64px / 128px) are tiny in VRAM; only checkpoint high-res 256px/512px stages!
        h = dec.mid_block(h)

        detail_env = min(1.0, max(0.0, float(detail_scale)))
        preserve_env = min(1.0, max(0.0, float(skip_preserve)))
        skip_indices = self.skip_order
        for idx, up_block in enumerate(dec.up_blocks):
            ckpt_lvl = use_ckpt and (idx >= max(0, len(dec.up_blocks) - 2))
            if idx < self.num_skip_levels and len(enc_skips) > skip_indices[idx]:
                s_idx = skip_indices[idx]
                enc_skip = enc_skips[s_idx]
                if release_skips and not ckpt_lvl:
                    enc_skips[s_idx] = None
                if enc_skip is not None:
                    if (1.0 - preserve_env) > 1e-4 and self.destructive_action_indices.numel() > 0:
                        thw = h.shape[-2:]
                        a_loc = (
                            F.interpolate(action_map.float(), size=thw, mode="area")
                            if action_map.shape[-2:] != thw
                            else action_map.float()
                        )
                        di = self.destructive_action_indices.to(a_loc.device)
                        destr_act = a_loc.index_select(1, di).abs().clamp(0.0, 1.0)  # [B, K, h, w]
                        fade_k = self.level_fade_vector(idx, detail_env).to(destr_act.device)  # [K]
                        eff_fade = (destr_act * fade_k.view(1, -1, 1, 1)).amax(dim=1, keepdim=True)
                        eff_keep = keep_mask * (1.0 - eff_fade * (1.0 - preserve_env)).clamp(0.0, 1.0)
                    else:
                        eff_keep = keep_mask

                    h = (
                        grad_checkpoint(
                            self.up_skip_bridges[idx],
                            h,
                            enc_skip,
                            action_map,
                            eff_keep,
                            detail_env,
                            use_reentrant=False,
                        )
                        if ckpt_lvl
                        else self.up_skip_bridges[idx](h, enc_skip, action_map, eff_keep, detail_env)
                    )
                    del enc_skip
            h = _run_vae_up_block(up_block, h, ckpt_lvl)

        h = dec.conv_norm_out(h)
        h = dec.conv_act(h)
        rgb_minus1_to_1 = dec.conv_out(h).float()
        rgb_01 = (rgb_minus1_to_1 * 0.5 + 0.5).clamp(0.0, 1.0)
        return rgb_01

    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Pure frozen-VAE decode without skip bridges (used by generative refinement)."""
        dec = self.vae.decoder
        vae_dtype = infer_module_dtype(dec, fallback=latents.dtype)
        h = (latents / self.scaling_factor).to(vae_dtype)
        if getattr(self.vae, "post_quant_conv", None) is not None:
            h = self.vae.post_quant_conv(h)
        h = dec.conv_in(h)
        h = dec.mid_block(h)
        for up_block in dec.up_blocks:
            h = up_block(h)
        h = dec.conv_norm_out(h)
        h = dec.conv_act(h)
        rgb_minus1_to_1 = dec.conv_out(h).float()
        return (rgb_minus1_to_1 * 0.5 + 0.5).clamp(0.0, 1.0)

    def decode_latents_with_edge_skips(
        self,
        latents: torch.Tensor,
        enc_skips: List[torch.Tensor],
        skip_strength: float = 0.0,
        edge_mask_01: Optional[torch.Tensor] = None,
        high_res_only: bool = True,
        release_skips: bool = True,
    ) -> torch.Tensor:
        """Decode Stage-2 latents with optional edge-masked Stage-1 encoder skip injection."""
        s_w = min(1.0, max(0.0, float(skip_strength)))
        if s_w <= 1e-4 or not enc_skips:
            return self.decode_latents(latents)

        dec = self.vae.decoder
        vae_dtype = infer_module_dtype(dec, fallback=latents.dtype)
        bsz = latents.shape[0]
        zero_action = torch.zeros(
            (bsz, int(self.config.NUM_ACTIONS), 1, 1),
            device=latents.device,
            dtype=torch.float32,
        )

        h = (latents / self.scaling_factor).to(vae_dtype)
        if getattr(self.vae, "post_quant_conv", None) is not None:
            h = self.vae.post_quant_conv(h)
        h = dec.conv_in(h)
        h = dec.mid_block(h)

        if self.num_skip_levels == 4:
            level_weights = (0.0, 0.25, 0.65, 1.0) if high_res_only else (0.25, 0.50, 0.80, 1.0)
        else:
            level_weights = (0.0, 0.50, 1.0) if high_res_only else (0.35, 0.70, 1.0)
        skip_indices = self.skip_order
        for idx, up_block in enumerate(dec.up_blocks):
            if idx < self.num_skip_levels and len(enc_skips) > skip_indices[idx]:
                s_idx = skip_indices[idx]
                enc_skip = enc_skips[s_idx]
                if release_skips:
                    enc_skips[s_idx] = None
                w_lvl = s_w * level_weights[idx]
                if enc_skip is not None and w_lvl > 1e-4:
                    thw = h.shape[-2:]
                    if edge_mask_01 is not None:
                        m_f = edge_mask_01.to(device=latents.device, dtype=torch.float32)
                        if m_f.ndim == 2:
                            m_f = m_f.unsqueeze(0).unsqueeze(0)
                        elif m_f.ndim == 3:
                            m_f = m_f.unsqueeze(1)
                        if m_f.shape[0] != bsz and bsz % m_f.shape[0] == 0:
                            m_f = m_f.repeat(bsz // m_f.shape[0], 1, 1, 1)
                        if m_f.shape[-2] >= thw[0] and m_f.shape[-1] >= thw[1]:
                            m_loc = F.adaptive_max_pool2d(m_f, output_size=thw)
                        else:
                            m_loc = F.interpolate(m_f, size=thw, mode="bilinear", align_corners=False)
                        eff_keep = (m_loc * w_lvl).clamp(0.0, 1.0)
                    else:
                        eff_keep = torch.full((bsz, 1, 1, 1), w_lvl, device=latents.device, dtype=torch.float32)
                    h = self.up_skip_bridges[idx](h, enc_skip, zero_action, eff_keep)
                if enc_skip is not None:
                    del enc_skip
            h = up_block(h)

        h = dec.conv_norm_out(h)
        h = dec.conv_act(h)
        rgb_minus1_to_1 = dec.conv_out(h).float()
        return (rgb_minus1_to_1 * 0.5 + 0.5).clamp(0.0, 1.0)

    def skip_bridge_parameters(self) -> List[nn.Parameter]:
        return list(self.up_skip_bridges.parameters())

    def skip_fade_parameters(self) -> List[nn.Parameter]:
        """Learnable destructive-skip fade logits (own param group: higher LR, zero weight decay)."""
        return [self.skip_fade_logit] if self.skip_fade_logit is not None else []

    def level_fade_vector(self, level_idx: int, detail_env: float = 0.0) -> torch.Tensor:
        """Per-destructive-slider fade in [0, 1] for decoder level `level_idx` (0 = deepest)."""
        k = int(self.destructive_action_indices.numel())
        extra = float(self.destr_detail_fade[level_idx]) * float(detail_env)
        if self.skip_fade_logit is not None:
            base = torch.sigmoid(self.skip_fade_logit[level_idx].float())
        else:
            base = torch.full((max(1, k),), float(self.destr_base_fade[level_idx]), dtype=torch.float32)
        return (base + extra).clamp(0.0, 1.0)

    @torch.no_grad()
    def skip_fade_summary(self) -> str:
        """Human-readable learned fade table, e.g. 'L0[deblur=0.90 sr=0.71 haze=0.93] ...'."""
        names = []
        deg = list(getattr(self.config, "DEGRADATION_TYPES", []))
        short = {"deblur_motion": "deblur", "super_resolution": "sr", "dehaze": "haze"}
        for i in self.destructive_action_indices.tolist():
            n = deg[i] if i < len(deg) else str(i)
            names.append(short.get(n, n))
        parts = []
        for lvl in range(self.num_skip_levels):
            vec = self.level_fade_vector(lvl, 0.0).cpu().tolist()
            parts.append("L%d[%s]" % (lvl, " ".join(f"{n}={v:.2f}" for n, v in zip(names, vec))))
        return f"skip_fade({self.skip_bridge_mode}/{self.skip_fade_mode}) " + " ".join(parts)
