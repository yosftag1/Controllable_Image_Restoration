"""Targeted In-Space Feature Corrector for Frozen SD-Turbo (`up_1` & `up_2`).

Guided by `probe_unet_space.py` findings showing that the `restored -> clean` gap
inside frozen SD-Turbo is concentrated in decoder blocks `up_1` (H/16) and `up_2` (H/8)
and is spatially local (`DirCons ~ 0.14-0.22`).

Each target block attaches a lightweight zero-initialized 3x3 spatial residual corrector
that takes `h_gen` (noisy UNet decoder features) + un-noised `z_ref` (clean restored VAE
latent encoded through a lightweight spatial stem) + timestep `t`, and predicts a sharp,
phase-aligned residual `delta_h` directly in the UNet's native feature space (~2.8M params).
"""

import math
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.lora_layers import generator_lora_context, infer_module_dtype


def _pick_group_count(channels: int, max_groups: int = 32) -> int:
    g = min(max_groups, channels)
    while g > 1 and channels % g != 0:
        g -= 1
    return max(1, g)


class _SpatialResidualCorrectorBlock(nn.Module):
    """Timestep-conditioned 3x3 spatial corrector fusing noisy `h_gen` with un-noised `z_ref`."""

    def __init__(self, channels: int, ref_channels: int = 4, hidden_dim: int = 192, ref_embed_dim: int = 64):
        super().__init__()
        self.channels = int(channels)
        self.ref_channels = int(ref_channels)
        self.hidden_dim = int(hidden_dim)
        self.ref_embed_dim = int(ref_embed_dim)

        # Lightweight spatial encoder on un-noised `z_ref` so 4 latent channels aren't drowned out by 1280 UNet channels
        self.ref_stem = nn.Sequential(
            nn.Conv2d(self.ref_channels, self.ref_embed_dim, kernel_size=3, padding=1),
            nn.GroupNorm(_pick_group_count(self.ref_embed_dim), self.ref_embed_dim),
            nn.SiLU(),
            nn.Conv2d(self.ref_embed_dim, self.ref_embed_dim, kernel_size=3, padding=1),
            nn.GroupNorm(_pick_group_count(self.ref_embed_dim), self.ref_embed_dim),
            nn.SiLU(),
        )
        self.in_proj = nn.Sequential(
            nn.Conv2d(self.channels + self.ref_embed_dim, self.hidden_dim, kernel_size=1),
            nn.GroupNorm(_pick_group_count(self.hidden_dim), self.hidden_dim),
            nn.SiLU(),
        )
        self.t_mlp = nn.Sequential(
            nn.Linear(32, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim * 2),
        )
        self.res1_conv1 = nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1)
        self.res1_gn1 = nn.GroupNorm(_pick_group_count(self.hidden_dim), self.hidden_dim)
        self.res1_conv2 = nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1)
        self.res1_gn2 = nn.GroupNorm(_pick_group_count(self.hidden_dim), self.hidden_dim)

        self.res2_conv1 = nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1)
        self.res2_gn1 = nn.GroupNorm(_pick_group_count(self.hidden_dim), self.hidden_dim)
        self.res2_conv2 = nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1)
        self.res2_gn2 = nn.GroupNorm(_pick_group_count(self.hidden_dim), self.hidden_dim)

        self.out_proj = nn.Conv2d(self.hidden_dim, self.channels, kernel_size=1)
        # Zero-init so step 0 is exact frozen SD-Turbo identity
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        freqs = torch.exp(torch.linspace(0.0, math.log(100.0), 16))
        self.register_buffer("t_freqs", freqs, persistent=False)

    def _encode_t(self, t_norm: torch.Tensor) -> torch.Tensor:
        args = t_norm.float().view(-1, 1) * self.t_freqs.to(device=t_norm.device).view(1, -1) * math.pi
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(self, h_gen: torch.Tensor, z_ref: torch.Tensor, t_norm: torch.Tensor) -> torch.Tensor:
        bsz = h_gen.shape[0]
        r = z_ref.to(device=h_gen.device, dtype=torch.float32)
        if r.shape[0] != bsz and bsz % r.shape[0] == 0:
            r = r.repeat(bsz // r.shape[0], 1, 1, 1)
        if r.shape[-2:] != h_gen.shape[-2:]:
            r = F.interpolate(r, size=h_gen.shape[-2:], mode="bilinear", align_corners=False)

        ref_feat = self.ref_stem(r)
        x = torch.cat([h_gen.float(), ref_feat], dim=1)
        h = self.in_proj(x)

        t_vec = t_norm.to(device=h.device, dtype=torch.float32)
        if t_vec.numel() == 1:
            t_vec = t_vec.expand(bsz)
        elif t_vec.shape[0] != bsz and bsz % t_vec.shape[0] == 0:
            t_vec = t_vec.repeat(bsz // t_vec.shape[0])
        gamma, beta = self.t_mlp(self._encode_t(t_vec)).chunk(2, dim=-1)
        gamma = gamma.view(bsz, self.hidden_dim, 1, 1)
        beta = beta.view(bsz, self.hidden_dim, 1, 1)

        r1 = F.silu(self.res1_gn1(self.res1_conv1(h)) * (1.0 + gamma) + beta)
        h = h + F.silu(self.res1_gn2(self.res1_conv2(r1)))

        r2 = F.silu(self.res2_gn1(self.res2_conv1(h)))
        h = h + F.silu(self.res2_gn2(self.res2_conv2(r2)))

        return self.out_proj(h).to(h_gen.dtype)


@torch.no_grad()
def probe_unet_up_channels(
    unet: nn.Module,
    target_indices: Iterable[int] = (1, 2),
    in_channels: int = 4,
    cross_attn_dim: int = 1024,
    prompt_seq_len: int = 77,
) -> Dict[str, int]:
    """Probe output channel counts for specified `unet.up_blocks` indices."""
    up_blocks = getattr(unet, "up_blocks", None)
    if up_blocks is None:
        return {}
    valid = [int(i) for i in target_indices if 0 <= int(i) < len(up_blocks)]
    if not valid:
        return {}

    dev = next(unet.parameters()).device
    dtype = infer_module_dtype(unet, fallback=torch.float32)
    captured: Dict[str, int] = {}
    handles = []
    for idx in valid:
        key = f"up_{idx}"

        def _make(k: str):
            def _hk(_m, _i, out):
                t = out[0] if isinstance(out, (tuple, list)) else out
                if isinstance(t, torch.Tensor):
                    captured[k] = int(t.shape[1])
            return _hk

        handles.append(up_blocks[idx].register_forward_hook(_make(key)))

    try:
        from models.controllable_restorer import _spatial_action_context
        from utils.xla_utils import amp_autocast

        z = torch.zeros(1, in_channels, 16, 16, device=dev, dtype=dtype)
        t = torch.tensor([499], device=dev, dtype=torch.long)
        emb = torch.zeros(1, prompt_seq_len, cross_attn_dim, device=dev, dtype=dtype)
        with generator_lora_context(
            lambda_pix=0.0, lambda_sem=0.0, device=dev, spatial_action_map=None
        ), _spatial_action_context(None, device=dev), amp_autocast(
            dev, enabled=(dev.type in ("cuda", "xla") and dtype in (torch.float16, torch.bfloat16)), dtype=dtype
        ):
            _ = unet(z, t, encoder_hidden_states=emb)
    finally:
        for h in handles:
            h.remove()
    return captured


class UNetFeatureCorrector(nn.Module):
    """Collection of per-block spatial feature correctors conditioned on un-noised `z_ref`."""

    def __init__(
        self,
        layer_channels: Dict[str, int],
        ref_channels: int = 4,
        hidden_dim: int = 192,
        ref_embed_dim: int = 64,
    ):
        super().__init__()
        self.layer_channels = {str(k): int(v) for k, v in layer_channels.items()}
        self.ref_channels = int(ref_channels)
        self.hidden_dim = int(hidden_dim)
        self.ref_embed_dim = int(ref_embed_dim)
        self.blocks = nn.ModuleDict(
            {
                k: _SpatialResidualCorrectorBlock(
                    channels=ch,
                    ref_channels=self.ref_channels,
                    hidden_dim=min(self.hidden_dim, max(64, ch // 4)),
                    ref_embed_dim=self.ref_embed_dim,
                )
                for k, ch in self.layer_channels.items()
            }
        )

    @property
    def target_keys(self) -> List[str]:
        return sorted(self.blocks.keys())

    def target_up_indices(self) -> List[int]:
        out = []
        for k in self.target_keys:
            if k.startswith("up_"):
                try:
                    out.append(int(k.split("_", 1)[1]))
                except ValueError:
                    pass
        return sorted(out)

    def get_config_dict(self) -> dict:
        return {
            "layer_channels": dict(self.layer_channels),
            "ref_channels": self.ref_channels,
            "hidden_dim": self.hidden_dim,
            "ref_embed_dim": self.ref_embed_dim,
        }

    def forward_layer(
        self,
        layer_key: str,
        h_gen: torch.Tensor,
        z_ref: torch.Tensor,
        t_val: torch.Tensor,
        strength: float = 1.0,
    ) -> torch.Tensor:
        if layer_key not in self.blocks or abs(float(strength)) <= 1e-5:
            return h_gen
        t_norm = t_val.float() / 1000.0
        delta = self.blocks[layer_key](h_gen, z_ref, t_norm)
        return h_gen + float(strength) * delta

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        device: Optional[torch.device] = None,
    ) -> "UNetFeatureCorrector":
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(ckpt_path, map_location="cpu")
        cfg = ckpt.get("corrector_config")
        if not isinstance(cfg, dict) or "layer_channels" not in cfg:
            raise ValueError(f"Invalid feature corrector checkpoint (missing 'corrector_config'): {ckpt_path}")
        mod = cls(
            layer_channels=cfg["layer_channels"],
            ref_channels=int(cfg.get("ref_channels", 4)),
            hidden_dim=int(cfg.get("hidden_dim", 192)),
            ref_embed_dim=int(cfg.get("ref_embed_dim", 64)),
        )
        state = ckpt.get("state_dict") or ckpt
        mod.load_state_dict(state, strict=True)
        if device is not None:
            mod = mod.to(device)
        mod.eval()
        return mod
