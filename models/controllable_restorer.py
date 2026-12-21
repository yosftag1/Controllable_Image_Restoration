"""End-to-End Controllable Pretrained Restoration Model (2-Step SD-2.1 + Shared/Specialist LoRA-MoE).

Architecture:
1. Frozen `DINOv2-with-Registers` semantic encoder for scene context & 1-click object masks.
2. 2-Step Latent Refinement on `SD-2.1-Base` (`t=299 -> 99`):
   - Step 1 (`t=299`): coarse structural deblurring & denoising
   - Step 2 (`t=99`): fine-edge & micro-texture polish (with `sem_branch` in Stage 2)
3. Shared Base LoRA (`r=20`) + Additive Slider-Routed Specialist Experts (`r=8` each)
   + Stage-2 `sem_branch` (`r=16`) + zero-extra-VRAM zero-drift Target-Anchored CSD.
4. Clean 2-path spatial conditioning (`_ActionConditionedConvIn` + 1x1 SPADE + `ActionOverlayEncoder`)
   + `SkipConnectedVAE` (fine-skip fade with `detail_scale`) + 1x1 `PointwiseRadiometricHead`.
"""

from contextlib import contextmanager
import gc
import math
import os
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .action_overlay import ActionOverlayEncoder, PointwiseSpatialModulator
from .lora_layers import (
    _resolve_device_key,
    clear_generator_lora_state,
    generator_lora_context,
    infer_module_device,
    infer_module_dtype,
    inject_generator_dual_lora,
    resolve_expert_specs,
    set_generator_lora_state,
    set_lora_fusion,
    set_lora_multi_expert_norm,
)
from .semantic_encoder import SemanticEncoder, load_hf_public_safe
from .skip_vae import SkipConnectedVAE, _MockTinyVAE


_DEFAULT_SPATIAL_ACTION_MAP: Optional[torch.Tensor] = None
_SPATIAL_MAP_BY_DEVICE: Dict[str, Optional[torch.Tensor]] = {}
_DEFAULT_SEM_SPATIAL_GRID: Optional[torch.Tensor] = None
_SEM_SPATIAL_GRID_BY_DEVICE: Dict[str, Optional[torch.Tensor]] = {}


def set_spatial_action_map(
    action_map: Optional[torch.Tensor],
    device: Optional[torch.device] = None,
) -> None:
    """Persist device-scoped spatial action map across forward + C++ autograd."""
    global _DEFAULT_SPATIAL_ACTION_MAP
    key = _resolve_device_key(device=device, tensor=action_map)
    if key is not None:
        _SPATIAL_MAP_BY_DEVICE[key] = action_map
    else:
        _DEFAULT_SPATIAL_ACTION_MAP = action_map


def _get_spatial_action_map(device: Optional[torch.device] = None) -> Optional[torch.Tensor]:
    if device is not None:
        key = _resolve_device_key(device=device)
        if key is not None and key in _SPATIAL_MAP_BY_DEVICE:
            return _SPATIAL_MAP_BY_DEVICE[key]
    return _DEFAULT_SPATIAL_ACTION_MAP


def clear_spatial_action_map(device: Optional[torch.device] = None) -> None:
    """Release device-scoped spatial action map references after backward completes."""
    global _DEFAULT_SPATIAL_ACTION_MAP
    if device is not None:
        key = _resolve_device_key(device=device)
        if key is not None:
            _SPATIAL_MAP_BY_DEVICE.pop(key, None)
            return
    _SPATIAL_MAP_BY_DEVICE.clear()
    _DEFAULT_SPATIAL_ACTION_MAP = None


def set_semantic_spatial_grid(
    sem_grid: Optional[torch.Tensor],
    device: Optional[torch.device] = None,
) -> None:
    """Persist device-scoped 2D DINOv2 patch grid `[B, D_sem, Hp, Wp]` across UNet forward + autograd."""
    global _DEFAULT_SEM_SPATIAL_GRID
    key = _resolve_device_key(device=device, tensor=sem_grid)
    if key is not None:
        _SEM_SPATIAL_GRID_BY_DEVICE[key] = sem_grid
    else:
        _DEFAULT_SEM_SPATIAL_GRID = sem_grid


def _get_semantic_spatial_grid(device: Optional[torch.device] = None) -> Optional[torch.Tensor]:
    if device is not None:
        key = _resolve_device_key(device=device)
        if key is not None and key in _SEM_SPATIAL_GRID_BY_DEVICE:
            return _SEM_SPATIAL_GRID_BY_DEVICE[key]
    return _DEFAULT_SEM_SPATIAL_GRID


def clear_semantic_spatial_grid(device: Optional[torch.device] = None) -> None:
    """Release device-scoped 2D DINOv2 spatial grid references after backward completes."""
    global _DEFAULT_SEM_SPATIAL_GRID
    if device is not None:
        key = _resolve_device_key(device=device)
        if key is not None:
            _SEM_SPATIAL_GRID_BY_DEVICE.pop(key, None)
            return
    _SEM_SPATIAL_GRID_BY_DEVICE.clear()
    _DEFAULT_SEM_SPATIAL_GRID = None


@contextmanager
def _semantic_grid_context(
    sem_grid: Optional[torch.Tensor],
    device: Optional[torch.device] = None,
):
    global _DEFAULT_SEM_SPATIAL_GRID
    key = _resolve_device_key(device=device, tensor=sem_grid)
    if key is not None:
        had_sem = key in _SEM_SPATIAL_GRID_BY_DEVICE
        prev_sem = _SEM_SPATIAL_GRID_BY_DEVICE.get(key)
        _SEM_SPATIAL_GRID_BY_DEVICE[key] = sem_grid
        try:
            yield
        finally:
            if had_sem:
                _SEM_SPATIAL_GRID_BY_DEVICE[key] = prev_sem
            else:
                _SEM_SPATIAL_GRID_BY_DEVICE.pop(key, None)
    else:
        prev_def_sem = _DEFAULT_SEM_SPATIAL_GRID
        prev_sem_map = dict(_SEM_SPATIAL_GRID_BY_DEVICE)
        _SEM_SPATIAL_GRID_BY_DEVICE.clear()
        _DEFAULT_SEM_SPATIAL_GRID = sem_grid
        try:
            yield
        finally:
            _SEM_SPATIAL_GRID_BY_DEVICE.clear()
            _SEM_SPATIAL_GRID_BY_DEVICE.update(prev_sem_map)
            _DEFAULT_SEM_SPATIAL_GRID = prev_def_sem


def _canonical_param_name(name: str) -> str:
    """Strip DDP `module.` and `torch.compile` `._orig_mod.` wrappers so checkpoints stay canonical."""
    if name.startswith("module."):
        name = name[len("module.") :]
    if name.startswith("_orig_mod."):
        name = name[len("_orig_mod.") :]
    return name.replace("._orig_mod.", ".")


def _safe_reflect_pad(x: torch.Tensor, pad_w: int, pad_h: int) -> torch.Tensor:
    """Reflect-pad `(0, pad_w, 0, pad_h)` safely even when `pad_h >= h` or `pad_w >= w` on tiny tensors."""
    if pad_w <= 0 and pad_h <= 0:
        return x
    h, w = x.shape[-2], x.shape[-1]
    if pad_h < h and pad_w < w and h > 1 and w > 1:
        return F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    cur = x
    rem_h, rem_w = int(pad_h), int(pad_w)
    while rem_h > 0 or rem_w > 0:
        ch, cw = cur.shape[-2], cur.shape[-1]
        step_h = min(rem_h, max(0, ch - 1))
        step_w = min(rem_w, max(0, cw - 1))
        if step_h == 0 and step_w == 0:
            return F.pad(cur, (0, rem_w, 0, rem_h), mode="replicate")
        cur = F.pad(cur, (0, step_w, 0, step_h), mode="reflect")
        rem_h -= step_h
        rem_w -= step_w
    return cur


@contextmanager
def _spatial_action_context(
    action_map: Optional[torch.Tensor],
    device: Optional[torch.device] = None,
):
    global _DEFAULT_SPATIAL_ACTION_MAP
    key = _resolve_device_key(device=device, tensor=action_map)
    if key is not None:
        had_act = key in _SPATIAL_MAP_BY_DEVICE
        prev_act = _SPATIAL_MAP_BY_DEVICE.get(key)
        _SPATIAL_MAP_BY_DEVICE[key] = action_map
        try:
            yield
        finally:
            if had_act:
                _SPATIAL_MAP_BY_DEVICE[key] = prev_act
            else:
                _SPATIAL_MAP_BY_DEVICE.pop(key, None)
    else:
        prev_def_act = _DEFAULT_SPATIAL_ACTION_MAP
        prev_act_map = dict(_SPATIAL_MAP_BY_DEVICE)
        _SPATIAL_MAP_BY_DEVICE.clear()
        _DEFAULT_SPATIAL_ACTION_MAP = action_map
        try:
            yield
        finally:
            _SPATIAL_MAP_BY_DEVICE.clear()
            _SPATIAL_MAP_BY_DEVICE.update(prev_act_map)
            _DEFAULT_SPATIAL_ACTION_MAP = prev_def_act


def _build_default_alphas_cumprod(
    num_train_timesteps: int = 1000,
    beta_start: float = 0.00085,
    beta_end: float = 0.012,
) -> torch.Tensor:
    betas = torch.linspace(
        math.sqrt(beta_start), math.sqrt(beta_end), num_train_timesteps, dtype=torch.float64
    ) ** 2
    alphas = 1.0 - betas
    return torch.cumprod(alphas, dim=0).float()


def _precompute_openclip_prompt_pair(
    repo_id: str,
    pos_prompt: str,
    neg_prompt: str,
    cross_attn_dim: int,
    prompt_seq_len: int = 77,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute positive & negative CLIP text embeddings on CPU (0 MB text-encoder GPU VRAM!)."""
    is_rank0 = os.environ.get("RANK", "0") == "0"
    try:
        from transformers import AutoTokenizer, CLIPTextModel

        if is_rank0:
            print(f"[PromptAnchor] Computing pos/neg CLIP prompt anchors from '{repo_id}'...", flush=True)
        tokenizer = load_hf_public_safe(AutoTokenizer.from_pretrained, repo_id, subfolder="tokenizer")
        try:
            text_encoder = load_hf_public_safe(
                CLIPTextModel.from_pretrained,
                repo_id,
                subfolder="text_encoder",
                variant="fp16",
                torch_dtype=torch.float32,
            )
        except Exception:
            text_encoder = load_hf_public_safe(CLIPTextModel.from_pretrained, repo_id, subfolder="text_encoder")
        text_encoder.eval()
        max_len = int(getattr(tokenizer, "model_max_length", prompt_seq_len) or prompt_seq_len)
        if max_len <= 0 or max_len > 256:
            max_len = prompt_seq_len
        with torch.no_grad():
            text_inputs = tokenizer(
                [pos_prompt, neg_prompt],
                padding="max_length",
                max_length=max_len,
                truncation=True,
                return_tensors="pt",
            )
            out = text_encoder(text_inputs.input_ids)
            embeds = (
                out[0] if isinstance(out, (tuple, list)) else out.last_hidden_state
            ).detach().clone().float().cpu()
        del text_encoder, tokenizer, out, text_inputs
        gc.collect()
        if embeds.ndim == 3 and embeds.shape[0] == 2 and embeds.shape[-1] == cross_attn_dim:
            if is_rank0:
                print(
                    f"[PromptAnchor] Precomputed pos/neg CLIP prompts {tuple(embeds[0:1].shape)} on CPU "
                    f"(0 MB text-encoder VRAM)",
                    flush=True,
                )
            return embeds[0:1].contiguous(), embeds[1:2].contiguous()
    except Exception as exc:
        if is_rank0:
            print(f"[PromptAnchor] Fallback zero prompt anchors ({exc})", flush=True)
    zeros = torch.zeros(1, prompt_seq_len, cross_attn_dim, dtype=torch.float32)
    return zeros, zeros.clone()


class _ActionConditionedConvIn(nn.Module):
    """Injects 1x1 spatial `action_map` directly into UNet `conv_in`."""

    def __init__(self, orig_conv_in: nn.Module, num_actions: int, out_channels: int, hidden_dim: int = 64):
        super().__init__()
        self.orig_conv_in = orig_conv_in
        proj_out = nn.Conv2d(hidden_dim, out_channels, kernel_size=1)
        nn.init.zeros_(proj_out.weight)
        nn.init.zeros_(proj_out.bias)
        self.act_stem = nn.Sequential(
            nn.Conv2d(num_actions, hidden_dim, kernel_size=1),
            nn.SiLU(),
            proj_out,
        )

    @property
    def weight(self) -> torch.Tensor:
        return self.orig_conv_in.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.orig_conv_in.bias

    @property
    def in_channels(self) -> int:
        return self.orig_conv_in.in_channels

    @property
    def out_channels(self) -> int:
        return self.orig_conv_in.out_channels

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            modules = self.__dict__.get("_modules")
            if modules is not None and "orig_conv_in" in modules:
                return getattr(modules["orig_conv_in"], name)
            raise

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        out = self.orig_conv_in(sample)
        action_map = _get_spatial_action_map(out.device)
        if action_map is None:
            return out
        if action_map.device != out.device:
            action_map = action_map.to(out.device)
        target_hw = out.shape[-2:]
        if action_map.shape[-2:] != target_hw:
            a_local = F.interpolate(action_map.float(), size=target_hw, mode="area")
        else:
            a_local = action_map.float()
        delta = self.act_stem(a_local)
        return out + delta.to(out.dtype)


class _DINOv2SpatialAdapter(nn.Module):
    """Fuses full 2D `H/14 x W/14` DINOv2 spatial patch features directly into UNet stages.

    Zero-initialized and gated by structural slider activity (`struct_indices`) so tone-only
    and background `action == 0` pixels remain exact identity while DDP gradients stay allocated.
    """

    def __init__(
        self,
        sem_dim: int,
        out_channels: int,
        struct_indices: Sequence[int],
        hidden_dim: int = 96,
    ):
        super().__init__()
        self.register_buffer("struct_indices", torch.tensor(list(struct_indices), dtype=torch.long), persistent=False)
        self.sem_norm = nn.GroupNorm(num_groups=1, num_channels=sem_dim, affine=True)
        mid_dim = max(hidden_dim, min(192, out_channels // 4))
        proj_out = nn.Conv2d(mid_dim, out_channels, kernel_size=1)
        nn.init.zeros_(proj_out.weight)
        nn.init.zeros_(proj_out.bias)
        self.proj = nn.Sequential(
            nn.Conv2d(sem_dim, mid_dim, kernel_size=1),
            nn.SiLU(),
            proj_out,
        )

    def forward(
        self,
        feat: torch.Tensor,
        sem_grid: torch.Tensor,
        action_map: torch.Tensor,
    ) -> torch.Tensor:
        target_hw = feat.shape[-2:]
        s_grid = sem_grid.float()
        if s_grid.device != feat.device:
            s_grid = s_grid.to(feat.device)
        if s_grid.shape[0] != feat.shape[0]:
            if feat.shape[0] % max(1, s_grid.shape[0]) == 0:
                s_grid = s_grid.repeat_interleave(feat.shape[0] // s_grid.shape[0], dim=0)
            else:
                return feat
        if s_grid.shape[-2:] != target_hw:
            s_local = F.interpolate(s_grid, size=target_hw, mode="bilinear", align_corners=False)
        else:
            s_local = s_grid

        a_f = action_map.float()
        if a_f.shape[-2:] != target_hw:
            a_local = F.interpolate(a_f, size=target_hw, mode="area")
        else:
            a_local = a_f

        if self.struct_indices.numel() > 0:
            s_idx = self.struct_indices.to(a_local.device)
            struct_act = a_local.index_select(1, s_idx).abs().amax(dim=1, keepdim=True)
        else:
            struct_act = a_local.abs().amax(dim=1, keepdim=True)
        struct_gate = (struct_act / 0.05).clamp(0.0, 1.0)

        delta = self.proj(self.sem_norm(s_local)) * struct_gate
        return (feat.float() + delta).to(feat.dtype)


class _SpatialModulatedUNetStage(nn.Module):
    """Wraps a UNet block with Spatial Action Modulation + optional 2D DINOv2 Spatial Adapter."""

    def __init__(
        self,
        orig_block: nn.Module,
        out_channels: int,
        num_actions: int,
        hidden_dim: int = 64,
        kernel_size: int = 1,
        sem_dim: int = 0,
        struct_indices: Sequence[int] = (),
    ):
        super().__init__()
        self.orig_block = orig_block
        self.spatial_mod = PointwiseSpatialModulator(
            num_actions=num_actions,
            channels=out_channels,
            hidden_dim=hidden_dim,
            kernel_size=kernel_size,
        )
        if int(sem_dim) > 0:
            self.dino_adapter: Optional[_DINOv2SpatialAdapter] = _DINOv2SpatialAdapter(
                sem_dim=int(sem_dim),
                out_channels=out_channels,
                struct_indices=struct_indices,
                hidden_dim=max(hidden_dim, 96),
            )
        else:
            self.dino_adapter = None

    def adapter_parameters(self) -> List[nn.Parameter]:
        params = list(self.spatial_mod.parameters())
        if self.dino_adapter is not None:
            params.extend(list(self.dino_adapter.parameters()))
        return params

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            modules = self.__dict__.get("_modules")
            if modules is not None and "orig_block" in modules:
                return getattr(modules["orig_block"], name)
            raise

    def forward(self, *args, **kwargs):
        out = self.orig_block(*args, **kwargs)
        sample = out[0] if isinstance(out, tuple) else out
        action_map = _get_spatial_action_map(sample.device)
        if action_map is None:
            return out
        if action_map.device != sample.device:
            action_map = action_map.to(sample.device)
        mod_sample = self.spatial_mod(sample, action_map)
        if self.dino_adapter is not None:
            sem_grid = _get_semantic_spatial_grid(sample.device)
            if sem_grid is not None:
                mod_sample = self.dino_adapter(mod_sample, sem_grid, action_map)
        return (mod_sample,) + out[1:] if isinstance(out, tuple) else mod_sample


class PointwiseRadiometricHead(nn.Module):
    """Strictly `1x1` (zero spatial receptive field!) Smooth-Hermite Rational-Curve Tone & Warmth Adapter."""

    def __init__(
        self,
        num_actions: int,
        struct_indices: Sequence[int],
        hidden_dim: int = 32,
        struct_ramp: float = 0.22,
        smooth_hermite: bool = True,
    ):
        super().__init__()
        self.struct_ramp = max(0.02, float(struct_ramp))
        self.smooth_hermite = bool(smooth_hermite)
        self.register_buffer("struct_indices", torch.tensor(list(struct_indices), dtype=torch.long), persistent=False)
        tone_in = 9 + num_actions
        tone_out = nn.Conv2d(hidden_dim, 3, kernel_size=1)
        nn.init.zeros_(tone_out.weight)
        nn.init.zeros_(tone_out.bias)
        self.tone_head = nn.Sequential(
            nn.Conv2d(tone_in, hidden_dim, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.SiLU(),
            tone_out,
        )

    def pixel_stage_parameters(self) -> List[nn.Parameter]:
        return list(self.tone_head.parameters())

    def forward(
        self,
        src_01: torch.Tensor,
        vae_rgb_01: torch.Tensor,
        action_map: torch.Tensor,
        fidelity_scale: float = 1.0,
    ) -> torch.Tensor:
        s_f = src_01.float()
        v_f = vae_rgb_01.float()
        a_f = action_map.float()
        if a_f.shape[-2:] != v_f.shape[-2:]:
            a_f = F.interpolate(a_f, size=v_f.shape[-2:], mode="bilinear", align_corners=False)

        if self.struct_indices.numel() > 0:
            s_idx = self.struct_indices.to(a_f.device)
            struct_act = a_f.index_select(1, s_idx).abs().amax(dim=1, keepdim=True)
        else:
            struct_act = a_f.abs().amax(dim=1, keepdim=True)

        u = (struct_act / self.struct_ramp).clamp(0.0, 1.0)
        struct_blend = (u * u * (3.0 - 2.0 * u)) if self.smooth_hermite else u
        base = s_f * (1.0 - struct_blend) + v_f * struct_blend

        if abs(fidelity_scale) >= 1e-6:
            quad = base * (1.0 - base)
            sq = base * base
            tone_delta = self.tone_head(torch.cat([base, quad, sq, a_f], dim=1))
            out = (base + float(fidelity_scale) * tone_delta).clamp(0.0, 1.0)
        else:
            out = base

        return out.to(vae_rgb_01.dtype)


class _MockTinyUNetBlock(nn.Module):
    """Lightweight cross-attention + conv block mimicking diffusers UNet2DConditionModel."""

    def __init__(self, in_ch: int, out_ch: int, cross_dim: int, stride: int = 1, upsample: bool = False):
        super().__init__()
        self.has_cross_attention = True
        self.gradient_checkpointing = False
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest") if upsample else None
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1)
        self.norm1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(out_ch, out_ch)

        self.norm_attn = nn.LayerNorm(out_ch)
        self.to_q = nn.Linear(out_ch, out_ch)
        self.to_k = nn.Linear(cross_dim, out_ch)
        self.to_v = nn.Linear(cross_dim, out_ch)
        self.to_out = nn.Linear(out_ch, out_ch)

    def _forward_impl(self, x: torch.Tensor, temb: torch.Tensor, encoder_hidden_states: torch.Tensor) -> torch.Tensor:
        if self.upsample is not None:
            x = self.upsample(x)
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.time_proj(F.silu(temb)).unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(h)

        b, c, hh, ww = h.shape
        seq = self.norm_attn(h.flatten(2).transpose(1, 2))
        q = self.to_q(seq)
        k = self.to_k(encoder_hidden_states)
        v = self.to_v(encoder_hidden_states)
        attn = F.scaled_dot_product_attention(q, k, v)
        seq_out = self.to_out(attn)
        return h + seq_out.transpose(1, 2).reshape(b, c, hh, ww)

    def forward(self, x: torch.Tensor, temb: torch.Tensor, encoder_hidden_states: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return grad_checkpoint(self._forward_impl, x, temb, encoder_hidden_states, use_reentrant=False)
        return self._forward_impl(x, temb, encoder_hidden_states)


class _MockTinyUNet(nn.Module):
    """Offline UNet2DConditionModel-compatible generator for fast local unit tests."""

    class _Cfg:
        cross_attention_dim = 128
        in_channels = 4
        out_channels = 4
        block_out_channels = (64, 128)

    class _Out:
        def __init__(self, sample):
            self.sample = sample

    def __init__(self):
        super().__init__()
        self.config = self._Cfg()
        c0, c1 = self.config.block_out_channels
        cd = self.config.cross_attention_dim

        self.conv_in = nn.Conv2d(4, c0, kernel_size=3, padding=1)
        self.time_mlp = nn.Sequential(nn.Linear(1, c1), nn.SiLU(), nn.Linear(c1, c1))
        self.t_proj0 = nn.Linear(c1, c0)

        self.down_blocks = nn.ModuleList(
            [
                _MockTinyUNetBlock(c0, c0, cd, stride=1),
                _MockTinyUNetBlock(c0, c1, cd, stride=2),
            ]
        )
        self.mid_block = _MockTinyUNetBlock(c1, c1, cd, stride=1)
        self.up_blocks = nn.ModuleList(
            [
                _MockTinyUNetBlock(c1, c0, cd, upsample=True),
                _MockTinyUNetBlock(c0, c0, cd, stride=1),
            ]
        )
        self.conv_out = nn.Conv2d(c0, 4, kernel_size=3, padding=1)

    def enable_gradient_checkpointing(self, gradient_checkpointing_kwargs=None):
        for mod in self.modules():
            if isinstance(mod, _MockTinyUNetBlock):
                mod.gradient_checkpointing = True

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        return_dict: bool = True,
    ):
        if timestep.ndim == 0:
            timestep = timestep.unsqueeze(0)
        if timestep.shape[0] == 1 and sample.shape[0] > 1:
            timestep = timestep.expand(sample.shape[0])
        t_norm = (timestep.float() / 1000.0).unsqueeze(-1)
        temb1 = self.time_mlp(t_norm)
        temb0 = self.t_proj0(temb1)

        h = self.conv_in(sample)
        h0 = self.down_blocks[0](h, temb0, encoder_hidden_states)
        h1 = self.down_blocks[1](h0, temb1, encoder_hidden_states)
        hm = self.mid_block(h1, temb1, encoder_hidden_states)
        u0 = self.up_blocks[0](hm + h1, temb0, encoder_hidden_states)
        u1 = self.up_blocks[1](u0 + h0, temb0, encoder_hidden_states)
        out = self.conv_out(F.silu(u1))
        return self._Out(out) if return_dict else (out,)


class ControllableRestorer(nn.Module):
    """2-Step SD-2.1-Base Controllable Restorer with Shared+Specialist LoRA-MoE & Zero-Drift CSD."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        set_lora_fusion(bool(getattr(config, "FUSED_LORA", True)))
        set_lora_multi_expert_norm(
            bool(getattr(config, "LORA_MULTI_EXPERT_NORM", True)),
            float(getattr(config, "LORA_MULTI_EXPERT_BETA", 0.35)),
        )
        backbone_key = config.GENERATOR_BACKBONE.lower()

        self.semantic_encoder = SemanticEncoder(config)

        alphas_cumprod = _build_default_alphas_cumprod()
        prediction_type = "epsilon"
        repo_id = None
        if backbone_key == "mock_tiny":
            raw_vae = _MockTinyVAE(base_ch=32)
            raw_unet = _MockTinyUNet()
            prediction_type = "sample"
        else:
            from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel

            primary_repo = config.GENERATOR_REPO_MAP.get(backbone_key, config.GENERATOR_BACKBONE)
            fallback_map = getattr(config, "GENERATOR_FALLBACK_REPOS", {})
            candidate_repos = list(fallback_map.get(backbone_key, [primary_repo]))
            if primary_repo not in candidate_repos:
                candidate_repos.insert(0, primary_repo)

            is_rank0 = os.environ.get("RANK", "0") == "0"
            raw_vae = None
            raw_unet = None
            last_repo_err = None
            for cand_repo in candidate_repos:
                try:
                    if is_rank0:
                        print(f"[Restorer] Loading VAE & UNet from '{cand_repo}'...", flush=True)
                    try:
                        raw_vae = load_hf_public_safe(
                            AutoencoderKL.from_pretrained,
                            cand_repo,
                            subfolder="vae",
                            variant="fp16",
                            torch_dtype=torch.float32,
                        )
                    except Exception:
                        raw_vae = load_hf_public_safe(AutoencoderKL.from_pretrained, cand_repo, subfolder="vae")

                    try:
                        raw_unet = load_hf_public_safe(
                            UNet2DConditionModel.from_pretrained,
                            cand_repo,
                            subfolder="unet",
                            variant="fp16",
                            torch_dtype=torch.float32,
                        )
                    except Exception:
                        raw_unet = load_hf_public_safe(
                            UNet2DConditionModel.from_pretrained, cand_repo, subfolder="unet"
                        )
                    repo_id = cand_repo
                    if is_rank0:
                        print(f"[Restorer] Loaded generator backbone '{repo_id}'", flush=True)
                    break
                except Exception as repo_err:
                    last_repo_err = repo_err
                    if is_rank0:
                        print(
                            f"[Restorer] Repo '{cand_repo}' unavailable ({repo_err}); trying next mirror...",
                            flush=True,
                        )

            if raw_vae is None or raw_unet is None:
                raise RuntimeError(
                    f"Could not load generator backbone '{backbone_key}' from candidates {candidate_repos}: {last_repo_err}"
                )

            try:
                sched = load_hf_public_safe(DDPMScheduler.from_pretrained, repo_id, subfolder="scheduler")
                if getattr(sched, "alphas_cumprod", None) is not None:
                    alphas_cumprod = sched.alphas_cumprod.detach().clone().float()
                prediction_type = str(getattr(sched.config, "prediction_type", "epsilon")).lower()
            except Exception:
                pass

        self.prediction_type = prediction_type
        self.register_buffer("alphas_cumprod", alphas_cumprod, persistent=False)

        deg_names = list(getattr(config, "DEGRADATION_TYPES", []))
        signed_set = set(getattr(config, "SIGNED_ACTION_TYPES", ["exposure", "warmth"]))
        struct_idx = [i for i, n in enumerate(deg_names) if n not in signed_set]
        self.register_buffer("struct_action_indices", torch.tensor(struct_idx, dtype=torch.long), persistent=False)

        raw_detail_types = getattr(config, "DETAIL_ACTION_TYPES", None)
        if raw_detail_types:
            detail_set = set(raw_detail_types)
            detail_idx = [i for i, n in enumerate(deg_names) if n in detail_set]
        else:
            detail_idx = list(struct_idx)
        if not detail_idx:
            detail_idx = list(struct_idx)
        self.register_buffer("detail_action_indices", torch.tensor(detail_idx, dtype=torch.long), persistent=False)

        self.skip_vae = SkipConnectedVAE(raw_vae, config)

        unet_expert_specs = resolve_expert_specs(
            getattr(config, "LORA_EXPERT_SPECS", None),
            deg_names,
            signed_types=signed_set,
            default_rank=8,
        )
        pix_rank = int(getattr(config, "UNET_LORA_RANK", 16))
        pix_alpha = float(getattr(config, "UNET_LORA_ALPHA", float(pix_rank)))
        pix_conv_rank = int(getattr(config, "UNET_CONV_LORA_RANK", pix_rank))
        pix_conv_alpha = float(getattr(config, "UNET_CONV_LORA_ALPHA", float(pix_conv_rank)))
        sem_rank = max(4, int(getattr(config, "SEM_DETAIL_LORA_RANK", 8)))
        sem_alpha = float(getattr(config, "SEM_DETAIL_LORA_ALPHA", float(sem_rank)))
        sem_conv_rank = max(2, int(getattr(config, "SEM_DETAIL_CONV_LORA_RANK", sem_rank)))
        sem_conv_alpha = float(getattr(config, "SEM_DETAIL_CONV_LORA_ALPHA", float(sem_conv_rank)))

        self.unet = raw_unet
        self.unet_pix_lora_params, self.unet_sem_lora_params = inject_generator_dual_lora(
            self.unet,
            rank=pix_rank,
            alpha=pix_alpha,
            conv_rank=pix_conv_rank,
            conv_alpha=pix_conv_alpha,
            expert_specs=unet_expert_specs,
            sem_rank=sem_rank,
            sem_alpha=sem_alpha,
            sem_conv_rank=sem_conv_rank,
            sem_conv_alpha=sem_conv_alpha,
            sem_indices=detail_idx,
            include_conv=True,
        )

        if getattr(config, "GRADIENT_CHECKPOINTING", True) and hasattr(self.unet, "enable_gradient_checkpointing"):
            try:
                self.unet.enable_gradient_checkpointing(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.unet.enable_gradient_checkpointing()

        cross_attn_dim = getattr(self.unet.config, "cross_attention_dim", 768)
        if isinstance(cross_attn_dim, (list, tuple)):
            cross_attn_dim = int(cross_attn_dim[-1])
        else:
            cross_attn_dim = int(cross_attn_dim)

        prompt_seq_len = int(getattr(config, "PROMPT_SEQ_LEN", 77))
        if repo_id is not None:
            pos_prompt = str(getattr(config, "DEFAULT_POS_PROMPT", ""))
            neg_prompt = str(getattr(config, "DEFAULT_NEG_PROMPT", ""))
            base_prompt_embeds, neg_prompt_embeds = _precompute_openclip_prompt_pair(
                repo_id=repo_id,
                pos_prompt=pos_prompt,
                neg_prompt=neg_prompt,
                cross_attn_dim=cross_attn_dim,
                prompt_seq_len=prompt_seq_len,
            )
            prompt_seq_len = int(base_prompt_embeds.shape[1])
        else:
            base_prompt_embeds = torch.zeros(1, prompt_seq_len, cross_attn_dim, dtype=torch.float32)
            neg_prompt_embeds = torch.zeros(1, prompt_seq_len, cross_attn_dim, dtype=torch.float32)

        self.generator_repo_id = repo_id
        self.cross_attn_dim = cross_attn_dim
        self.prompt_seq_len = prompt_seq_len
        self.register_buffer("pos_prompt_embeds", base_prompt_embeds.clone(), persistent=False)
        self.register_buffer("neg_prompt_embeds", neg_prompt_embeds.clone(), persistent=False)

        self.spatial_mod_params: List[nn.Parameter] = []
        self._attach_unet_spatial_overlays(
            config,
            cross_attn_dim=cross_attn_dim,
            prompt_seq_len=prompt_seq_len,
            struct_indices=struct_idx,
        )

        dino_cross_tokens = int(getattr(config, "DINO_CROSS_TOKENS", 64))
        self.action_overlay = ActionOverlayEncoder(
            num_actions=config.NUM_ACTIONS,
            sem_spatial_dim=self.semantic_encoder.spatial_dim,
            sem_global_dim=self.semantic_encoder.global_dim,
            cross_attn_dim=cross_attn_dim,
            action_hidden_dim=config.ACTION_HIDDEN_DIM,
            prompt_seq_len=prompt_seq_len,
            base_prompt_embeds=base_prompt_embeds,
            vis_spatial_tokens=dino_cross_tokens,
        )

        tone_hidden = int(getattr(config, "TONE_HEAD_HIDDEN_DIM", 32))
        struct_ramp = float(getattr(config, "RADIOMETRIC_STRUCT_RAMP", 0.22))
        smooth_hermite = bool(getattr(config, "RADIOMETRIC_SMOOTH_HERMITE", struct_ramp > 0.10))
        self.pixel_refiner = PointwiseRadiometricHead(
            num_actions=config.NUM_ACTIONS,
            struct_indices=struct_idx,
            hidden_dim=tone_hidden,
            struct_ramp=struct_ramp,
            smooth_hermite=smooth_hermite,
        )

        latent_ch = int(getattr(self.unet.config, "out_channels", 4))
        init_scale = float(getattr(config, "INITIAL_VELOCITY_SCALE", 1.0))
        self.velocity_scale = nn.Parameter(torch.full((1, latent_ch, 1, 1), init_scale))
        self.residual_latent_pred = bool(getattr(config, "RESIDUAL_LATENT_PRED", True))
        if bool(getattr(config, "SIGNAL_MATCH_LATENT_INPUT", True)):
            self.latent_in_log_scale: Optional[nn.Parameter] = nn.Parameter(torch.zeros(1, latent_ch, 1, 1))
            self.latent_in_bias: Optional[nn.Parameter] = nn.Parameter(torch.zeros(1, latent_ch, 1, 1))
        else:
            self.latent_in_log_scale = None
            self.latent_in_bias = None
        self.motion_action_idx = deg_names.index("deblur_motion") if "deblur_motion" in deg_names else -1
        self.profile_phases = False
        self.phase_times: Dict[str, float] = {}
        self.phase_counts: Dict[str, int] = {}

    def _ptime(self, name: str, t0: float, ref: torch.Tensor) -> float:
        if not self.profile_phases or ref.device.type != "cuda":
            return t0
        torch.cuda.synchronize(ref.device)
        t1 = time.perf_counter()
        self.phase_times[name] = self.phase_times.get(name, 0.0) + (t1 - t0)
        self.phase_counts[name] = self.phase_counts.get(name, 0) + 1
        return t1

    def _attach_unet_spatial_overlays(
        self,
        config,
        cross_attn_dim: int,
        prompt_seq_len: int = 77,
        struct_indices: Sequence[int] = (),
    ):
        num_actions = config.NUM_ACTIONS
        mod_hidden = getattr(config, "SPATIAL_MOD_HIDDEN_DIM", 64)
        mod_ksize = int(getattr(config, "SPATIAL_MOD_KERNEL_SIZE", 3))
        use_dino_spatial = bool(getattr(config, "USE_DINO_SPATIAL_ADAPTERS", True))
        sem_dim = int(self.semantic_encoder.spatial_dim) if use_dino_spatial else 0

        in_ch = int(getattr(self.unet.config, "in_channels", 4))
        unet_dev = infer_module_device(self.unet)
        unet_dtype = infer_module_dtype(self.unet)

        probed_channels: Dict[str, int] = {}
        hooks = []

        def _make_probe_hook(stage_key: str):
            def _hook(_module, _inputs, output):
                sample = output[0] if isinstance(output, tuple) else output
                probed_channels[stage_key] = int(sample.shape[1])

            return _hook

        hooks.append(self.unet.conv_in.register_forward_hook(_make_probe_hook("conv_in")))
        for idx, blk in enumerate(self.unet.down_blocks):
            hooks.append(blk.register_forward_hook(_make_probe_hook(f"down_{idx}")))
        hooks.append(self.unet.mid_block.register_forward_hook(_make_probe_hook("mid")))
        for idx, blk in enumerate(self.unet.up_blocks):
            hooks.append(blk.register_forward_hook(_make_probe_hook(f"up_{idx}")))

        try:
            t_probe = self._get_restoration_timesteps()[0]
            with torch.no_grad():
                dummy_lat = torch.zeros(1, in_ch, 32, 32, device=unet_dev, dtype=unet_dtype)
                dummy_t = torch.tensor([t_probe], device=unet_dev, dtype=torch.long)
                dummy_enc = torch.zeros(1, prompt_seq_len, cross_attn_dim, device=unet_dev, dtype=unet_dtype)
                self.unet(dummy_lat, dummy_t, encoder_hidden_states=dummy_enc)
        finally:
            for handle in hooks:
                handle.remove()

        if "conv_in" in probed_channels:
            wrapped_cin = _ActionConditionedConvIn(
                self.unet.conv_in, num_actions, probed_channels["conv_in"], hidden_dim=mod_hidden
            ).to(device=unet_dev)
            self.unet.conv_in = wrapped_cin
            self.spatial_mod_params.extend(list(wrapped_cin.act_stem.parameters()))

        n_down = len(self.unet.down_blocks)
        dino_down_targets = {1, 2} if n_down >= 4 else {max(0, n_down - 1)}
        for idx in range(n_down):
            out_ch = probed_channels[f"down_{idx}"]
            stage_sem_dim = sem_dim if (use_dino_spatial and idx in dino_down_targets) else 0
            wrapped_down = _SpatialModulatedUNetStage(
                self.unet.down_blocks[idx],
                out_ch,
                num_actions,
                hidden_dim=mod_hidden,
                kernel_size=mod_ksize,
                sem_dim=stage_sem_dim,
                struct_indices=struct_indices,
            ).to(device=unet_dev)
            self.unet.down_blocks[idx] = wrapped_down
            self.spatial_mod_params.extend(wrapped_down.adapter_parameters())

        mid_ch = probed_channels["mid"]
        wrapped_mid = _SpatialModulatedUNetStage(
            self.unet.mid_block,
            mid_ch,
            num_actions,
            hidden_dim=mod_hidden,
            kernel_size=mod_ksize,
            sem_dim=sem_dim if use_dino_spatial else 0,
            struct_indices=struct_indices,
        ).to(device=unet_dev)
        self.unet.mid_block = wrapped_mid
        self.spatial_mod_params.extend(wrapped_mid.adapter_parameters())

        for idx in range(len(self.unet.up_blocks)):
            out_ch = probed_channels[f"up_{idx}"]
            wrapped_up = _SpatialModulatedUNetStage(
                self.unet.up_blocks[idx],
                out_ch,
                num_actions,
                hidden_dim=mod_hidden,
                kernel_size=mod_ksize,
            ).to(device=unet_dev)
            self.unet.up_blocks[idx] = wrapped_up
            self.spatial_mod_params.extend(wrapped_up.adapter_parameters())

    @torch.no_grad()
    def cast_frozen_base_to_half(
        self,
        include_vae: bool = True,
        dtype: torch.dtype = torch.float16,
        include_semantic: bool = False,
    ) -> int:
        """Store FROZEN SD-Turbo UNet (+ VAE, + DINOv2 on BF16) weights in BF16/FP16 (CUDA + AMP only)."""
        groups = self.get_stage_parameter_groups()
        trainable_ids = {id(p) for g in groups.values() for p in g}
        roots = [self.unet] + ([self.skip_vae.vae] if include_vae else [])
        n_cast = 0
        for root in roots:
            for mod in root.modules():
                if isinstance(mod, (nn.Conv2d, nn.Linear)):
                    for p in mod.parameters(recurse=False):
                        if id(p) not in trainable_ids and p.is_floating_point() and p.dtype != dtype:
                            p.data = p.data.to(dtype=dtype)
                            n_cast += p.numel()
        if include_semantic and hasattr(self, "semantic_encoder"):
            n_cast += self.semantic_encoder.cast_backbone_dtype(dtype)
        return n_cast

    def apply_channels_last(self) -> None:
        """Convert UNet 4D weights to NHWC (leaves SkipVAE in contiguous NCHW where GroupNorm is 22-50% faster)."""
        self.unet.to(memory_format=torch.channels_last)

    def optimize_for_cuda(self, config=None) -> str:
        """Apply accelerator speed-ups (BF16/FP16 frozen base on CUDA & XLA TPU + optional NHWC)."""
        cfg = config if config is not None else self.config
        dev = next(self.parameters()).device
        if dev.type == "xla":
            tags = []
            if bool(getattr(cfg, "USE_AMP", True)) and bool(getattr(cfg, "FP16_FROZEN_BASE", True)):
                n = self.cast_frozen_base_to_half(
                    include_vae=True,
                    dtype=torch.bfloat16,
                    include_semantic=True,
                )
                tags.append(f"tpu_bf16_frozen_base={n / 1e6:.0f}M")
            return ", ".join(tags) if tags else "xla_default"
        if dev.type != "cuda":
            return "cpu (no-op)"
        cc_major = 0
        try:
            cc_major, _ = torch.cuda.get_device_capability(dev)
        except Exception:
            pass
        raw_amp = str(getattr(cfg, "AMP_DTYPE", "auto") or "auto").strip().lower()
        use_bf16 = (
            raw_amp in ("bf16", "bfloat16")
            or (raw_amp == "auto" and cc_major >= 8 and torch.cuda.is_bf16_supported())
        )
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        tags = []
        if bool(getattr(cfg, "USE_AMP", True)) and bool(getattr(cfg, "FP16_FROZEN_BASE", True)):
            n = self.cast_frozen_base_to_half(
                include_vae=True,
                dtype=amp_dtype,
                include_semantic=use_bf16,
            )
            tag_name = "bf16_frozen_base" if use_bf16 else "fp16_frozen_base"
            tags.append(f"{tag_name}={n / 1e6:.0f}M")
        raw_cl = getattr(cfg, "CHANNELS_LAST", "auto")
        use_cl = (cc_major >= 8) if str(raw_cl).strip().lower() == "auto" else bool(raw_cl)
        if use_cl:
            self.apply_channels_last()
            tags.append("channels_last")
        return ", ".join(tags) if tags else "none"

    def get_stage_parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        extra_lat_params: List[nn.Parameter] = []
        if self.latent_in_log_scale is not None:
            extra_lat_params.append(self.latent_in_log_scale)
        if self.latent_in_bias is not None:
            extra_lat_params.append(self.latent_in_bias)
        pixel_params = (
            list(self.unet_pix_lora_params)
            + list(self.skip_vae.vae_pix_lora_params)
            + list(getattr(self.skip_vae, "vae_dec_pix_lora_params", []))
            + list(self.skip_vae.skip_bridge_parameters())
            + list(self.skip_vae.skip_fade_parameters())
            + list(self.action_overlay.parameters())
            + list(self.spatial_mod_params)
            + list(self.pixel_refiner.pixel_stage_parameters())
            + [self.velocity_scale]
            + extra_lat_params
        )
        semantic_params = list(self.unet_sem_lora_params) + list(self.skip_vae.vae_sem_lora_params)
        return {
            "pixel_stage": pixel_params,
            "semantic_stage": semantic_params,
        }

    def set_training_stage(self, stage: str):
        groups = self.get_stage_parameter_groups()
        for p in self.parameters():
            p.requires_grad = False

        stage = stage.lower()
        stage = {"fidelity_stage": "pixel_stage", "detail_stage": "semantic_stage"}.get(stage, stage)
        if stage == "pixel_stage":
            for p in groups["pixel_stage"]:
                p.requires_grad = True
        elif stage == "semantic_stage":
            for p in groups["semantic_stage"]:
                p.requires_grad = True
        elif stage == "joint":
            for p in groups["pixel_stage"] + groups["semantic_stage"]:
                p.requires_grad = True
        else:
            raise ValueError(f"Unknown training stage: {stage}")

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        groups = self.get_stage_parameter_groups()
        keep_ids = {id(p) for group in groups.values() for p in group}
        out: Dict[str, torch.Tensor] = {}
        for name, param in self.named_parameters():
            if id(param) in keep_ids:
                out[_canonical_param_name(name)] = param.detach().cpu()
        return out

    def load_trainable_state_dict(self, state_dict: Dict[str, torch.Tensor], strict: bool = False):
        norm_state = {_canonical_param_name(k): v for k, v in state_dict.items()}

        groups = self.get_stage_parameter_groups()
        trainable_ids = {id(p) for group in groups.values() for p in group}
        param_map = {_canonical_param_name(k): v for k, v in self.named_parameters()}
        buffer_map = {_canonical_param_name(k): v for k, v in self.named_buffers()}

        loaded_keys = set()
        unexpected: List[str] = []

        with torch.no_grad():
            for name, tensor in norm_state.items():
                if name in param_map:
                    dst = param_map[name]
                    if tuple(dst.shape) != tuple(tensor.shape):
                        unexpected.append(f"{name} (shape {tuple(tensor.shape)} != {tuple(dst.shape)})")
                        continue
                    dst.copy_(tensor.to(device=dst.device, dtype=dst.dtype))
                    loaded_keys.add(name)
                elif name in buffer_map:
                    dst = buffer_map[name]
                    if tuple(dst.shape) != tuple(tensor.shape):
                        unexpected.append(f"{name} (shape {tuple(tensor.shape)} != {tuple(dst.shape)})")
                        continue
                    dst.copy_(tensor.to(device=dst.device, dtype=dst.dtype))
                    loaded_keys.add(name)
                else:
                    unexpected.append(name)

        missing = [
            name
            for name, param in param_map.items()
            if id(param) in trainable_ids and name not in loaded_keys
        ]
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"Error loading controllable adapters (missing={missing}, unexpected={unexpected})"
            )
        return missing, unexpected

    @staticmethod
    def clear_runtime_contexts() -> None:
        clear_generator_lora_state()
        clear_spatial_action_map()
        clear_semantic_spatial_grid()

    def _compute_inference_detail_scale(self, action_map: torch.Tensor, detail_scale: float) -> float:
        if abs(detail_scale) < 1e-6 or self.detail_action_indices.numel() == 0:
            return float(detail_scale)
        idx = self.detail_action_indices.to(action_map.device)
        detail_max = float(action_map.float().index_select(1, idx).abs().max().item())
        gate = min(1.0, max(0.0, detail_max / 0.25))
        return float(detail_scale) * gate

    def _get_restoration_timesteps(self) -> Tuple[int, ...]:
        num_sched = int(self.alphas_cumprod.numel())
        raw = getattr(self.config, "RESTORATION_TIMESTEPS", None)
        if raw is None:
            raw = (int(getattr(self.config, "RESTORATION_TIMESTEP", 249)),)
        elif isinstance(raw, int):
            raw = (raw,)
        steps = tuple(max(1, min(num_sched - 1, int(t))) for t in raw)
        return steps if steps else (min(249, num_sched - 1),)

    def _get_motion_two_step_timesteps(self) -> Tuple[int, ...]:
        num_sched = int(self.alphas_cumprod.numel())
        raw = getattr(self.config, "MOTION_TWO_STEP_TIMESTEPS", (499, 249))
        if isinstance(raw, int):
            raw = (raw,)
        steps = tuple(max(1, min(num_sched - 1, int(t))) for t in (raw or ()))
        return steps if len(steps) >= 2 else self._get_restoration_timesteps()

    def _predict_clean_latent(
        self,
        z_t: torch.Tensor,
        cross_tokens: torch.Tensor,
        action_map: torch.Tensor,
        fidelity_scale: float,
        detail_scale: float,
        timestep_val: int,
        sem_grid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Signal-matched residual 1-step DDPMScheduler clean-latent predictor (`t=249` default)."""
        bsz = z_t.shape[0]
        num_sched = int(self.alphas_cumprod.numel())
        t_val = max(1, min(num_sched - 1, int(timestep_val)))
        t_unet = torch.full((bsz,), t_val, device=z_t.device, dtype=torch.long)

        abar_table = (
            self.alphas_cumprod
            if self.alphas_cumprod.device == z_t.device
            else self.alphas_cumprod.to(z_t.device)
        )
        alpha_bar = abar_table.index_select(0, t_unet).view(-1, 1, 1, 1).float()
        sqrt_alpha_bar = torch.sqrt(alpha_bar.clamp(min=1e-6))
        sqrt_one_minus = torch.sqrt((1.0 - alpha_bar).clamp(min=0.0))

        lat_hw = z_t.shape[-2:]
        a_lat = (
            F.interpolate(action_map.float().abs(), size=lat_hw, mode="area")
            if action_map.shape[-2:] != lat_hw
            else action_map.float().abs()
        )
        act_env = (a_lat.amax(dim=1, keepdim=True) / 0.05).clamp(0.0, 1.0)

        z_base = z_t.float()
        if self.latent_in_log_scale is not None and self.latent_in_bias is not None:
            in_scale = torch.exp(self.latent_in_log_scale.clamp(-0.5, 0.5))
            z_scaled = z_base * (1.0 + act_env * (in_scale - 1.0)) + act_env * self.latent_in_bias
        else:
            z_scaled = z_base

        unet_dtype = infer_module_dtype(self.unet, fallback=z_t.dtype)
        z_in = z_scaled.to(unet_dtype)
        if self.training and torch.is_grad_enabled() and not z_in.requires_grad:
            z_in = z_in.detach().requires_grad_(True)

        with generator_lora_context(
            lambda_pix=fidelity_scale,
            lambda_sem=detail_scale,
            device=z_in.device,
            spatial_action_map=action_map,
        ), _spatial_action_context(action_map, device=z_in.device), _semantic_grid_context(
            sem_grid, device=z_in.device
        ):
            raw_pred = self.unet(
                z_in,
                t_unet,
                encoder_hidden_states=cross_tokens.to(unet_dtype),
            ).sample.float()

        if self.prediction_type == "v_prediction":
            hat_z_ddpm = sqrt_alpha_bar * z_base - sqrt_one_minus * (self.velocity_scale * raw_pred)
        elif self.prediction_type == "sample":
            hat_z_ddpm = z_base + self.velocity_scale * (raw_pred - z_base)
        else:
            eps_pred = self.velocity_scale * raw_pred
            hat_z_ddpm = (z_base - sqrt_one_minus * eps_pred) / sqrt_alpha_bar

        if self.residual_latent_pred:
            # Exact zero latent drift outside active mask regions BEFORE VAE decoding
            return z_base + act_env * (hat_z_ddpm - z_base)
        return hat_z_ddpm

    def compute_target_anchored_csd_loss(
        self,
        hat_z_0: torch.Tensor,
        z_tgt: torch.Tensor,
        action_map: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-extra-VRAM Target-Anchored CSD with exact zero-drift at convergence (`hat_z_0 == z_tgt`)."""
        bsz = hat_z_0.shape[0]
        dev = hat_z_0.device
        num_sched = int(self.alphas_cumprod.numel())
        t_low, t_high = getattr(self.config, "CSD_TIMESTEP_RANGE", (50, 400))
        t_low = max(1, min(int(t_low), num_sched - 1))
        t_high = max(t_low + 1, min(int(t_high), num_sched))

        with torch.no_grad():
            t_csd = torch.randint(t_low, t_high, (bsz,), device=dev, dtype=torch.long)
            abar_table = self.alphas_cumprod if self.alphas_cumprod.device == dev else self.alphas_cumprod.to(dev)
            abar = abar_table.index_select(0, t_csd).view(-1, 1, 1, 1).float()
            sqrt_ab = torch.sqrt(abar.clamp(min=1e-6))
            sqrt_om = torch.sqrt((1.0 - abar).clamp(min=1e-6))

            eps = torch.randn_like(hat_z_0.float())
            z_stu_det = hat_z_0.detach().float()
            z_gt_det = z_tgt.detach().float()

            z_t_stu = sqrt_ab * z_stu_det + sqrt_om * eps
            z_t_gt = sqrt_ab * z_gt_det + sqrt_om * eps

            unet_dtype = infer_module_dtype(self.unet, fallback=hat_z_0.dtype)
            pos_emb = self.pos_prompt_embeds.to(device=dev, dtype=unet_dtype).expand(bsz, -1, -1)
            neg_emb = self.neg_prompt_embeds.to(device=dev, dtype=unet_dtype).expand(bsz, -1, -1)

            def _to_eps(raw_out: torch.Tensor, z_noisy: torch.Tensor) -> torch.Tensor:
                if self.prediction_type == "v_prediction":
                    return sqrt_om * z_noisy + sqrt_ab * raw_out
                if self.prediction_type == "sample":
                    return z_noisy - raw_out
                return raw_out

            with generator_lora_context(
                lambda_pix=0.0, lambda_sem=0.0, device=dev, spatial_action_map=None
            ), _spatial_action_context(None, device=dev), _semantic_grid_context(None, device=dev):
                z_stu_cast = z_t_stu.to(unet_dtype)
                z_gt_cast = z_t_gt.to(unet_dtype)
                raw_stu_pos = self.unet(z_stu_cast, t_csd, encoder_hidden_states=pos_emb).sample.float()
                raw_stu_neg = self.unet(z_stu_cast, t_csd, encoder_hidden_states=neg_emb).sample.float()
                raw_gt_pos = self.unet(z_gt_cast, t_csd, encoder_hidden_states=pos_emb).sample.float()
                raw_gt_neg = self.unet(z_gt_cast, t_csd, encoder_hidden_states=neg_emb).sample.float()

            eps_stu_pos = _to_eps(raw_stu_pos, z_t_stu)
            eps_stu_neg = _to_eps(raw_stu_neg, z_t_stu)
            eps_gt_pos = _to_eps(raw_gt_pos, z_t_gt)
            eps_gt_neg = _to_eps(raw_gt_neg, z_t_gt)

            cfg_scale = float(getattr(self.config, "CSD_CFG_SCALE", 5.0))
            step_mag = float(getattr(self.config, "CSD_STEP_SCALE", 0.30))

            score_dir = (eps_stu_pos - eps_gt_pos) + 0.25 * cfg_scale * (
                (eps_stu_pos - eps_stu_neg) - (eps_gt_pos - eps_gt_neg)
            )
            score_dir = score_dir.clamp(-2.0, 2.0)
            w_t = (1.0 - abar).clamp(0.0, 1.0)
            step_delta = w_t * step_mag * score_dir
            target_csd = (z_stu_det - step_delta).detach()

            if self.detail_action_indices.numel() > 0:
                d_idx = self.detail_action_indices.to(dev)
                act_gate = action_map.float().index_select(1, d_idx).abs().amax(dim=(1, 2, 3)).clamp(0.0, 1.0)
            else:
                act_gate = action_map.float().abs().amax(dim=(1, 2, 3)).clamp(0.0, 1.0)
            act_gate = act_gate.view(-1, 1, 1, 1)

        return (((hat_z_0.float() - target_csd) ** 2) * act_gate).mean()

    def _apply_zero_action_lock(
        self, src_01: torch.Tensor, pred_01: torch.Tensor, action_map: torch.Tensor
    ) -> torch.Tensor:
        thresh = max(1e-4, float(getattr(self.config, "ZERO_ACTION_LOCK_THRESHOLD", 0.03)))
        max_abs_act = action_map.float().abs().amax(dim=1, keepdim=True)
        gate = (max_abs_act / thresh).clamp(0.0, 1.0)
        return (src_01 + gate * (pred_01 - src_01)).clamp(0.0, 1.0)

    def forward_train(
        self,
        src_01: torch.Tensor,
        tgt_01: torch.Tensor,
        action_input: torch.Tensor,
        fidelity_scale: float = 1.0,
        detail_scale: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """2-Step training forward pass returning RGB prediction, `hat_z_0`, `hat_z_1`, and `z_tgt`."""
        tq = time.perf_counter()
        _, _, h, w = src_01.shape
        action_map = self.action_overlay.ensure_spatial_map(action_input, h, w)

        sem_out = self.semantic_encoder(src_01)
        sem_grid = sem_out["grid"]
        cross_tokens = self.action_overlay(
            action_map, sem_out["tokens"], sem_out["global"], sem_grid=sem_grid
        )
        tq = self._ptime("sem", tq, src_01)

        with torch.no_grad(), generator_lora_context(
            lambda_pix=0.0, lambda_sem=0.0, device=tgt_01.device, spatial_action_map=None
        ):
            z_tgt = self.skip_vae.encode_target_latents(tgt_01).detach()
        tq = self._ptime("z_tgt", tq, src_01)

        set_generator_lora_state(
            lambda_pix=fidelity_scale,
            lambda_sem=detail_scale,
            device=src_01.device,
            spatial_action_map=action_map,
        )
        set_spatial_action_map(action_map, device=src_01.device)
        set_semantic_spatial_grid(sem_grid, device=src_01.device)

        z_src, enc_skips = self.skip_vae.encode_with_skips(src_01)
        tq = self._ptime("vae_enc", tq, src_01)
        t_list = self._get_restoration_timesteps()
        two_step_prob = float(getattr(self.config, "TRAIN_MOTION_TWO_STEP_PROB", 0.0) or 0.0)
        if (
            len(t_list) == 1
            and two_step_prob > 0.0
            and self.training
            and src_01.device.type != "xla"
            and self.motion_action_idx >= 0
            and random.random() < two_step_prob
            and float(action_map[:, self.motion_action_idx].abs().max().item()) >= 0.45
        ):
            t_list = self._get_motion_two_step_timesteps()

        if len(t_list) >= 2:
            pix_trainable = torch.is_grad_enabled() and any(
                p.requires_grad for p in self.unet_pix_lora_params
            )
            if pix_trainable:
                hat_z_1 = self._predict_clean_latent(
                    z_t=z_src,
                    cross_tokens=cross_tokens,
                    action_map=action_map,
                    fidelity_scale=fidelity_scale,
                    detail_scale=detail_scale,
                    timestep_val=t_list[0],
                    sem_grid=sem_grid,
                )
            else:
                with torch.no_grad():
                    hat_z_1 = self._predict_clean_latent(
                        z_t=z_src,
                        cross_tokens=cross_tokens,
                        action_map=action_map,
                        fidelity_scale=fidelity_scale,
                        detail_scale=0.0,
                        timestep_val=t_list[0],
                        sem_grid=sem_grid,
                    )
            hat_z_0 = self._predict_clean_latent(
                z_t=hat_z_1,
                cross_tokens=cross_tokens,
                action_map=action_map,
                fidelity_scale=fidelity_scale,
                detail_scale=detail_scale,
                timestep_val=t_list[-1],
                sem_grid=sem_grid,
            )
        else:
            hat_z_0 = self._predict_clean_latent(
                z_t=z_src,
                cross_tokens=cross_tokens,
                action_map=action_map,
                fidelity_scale=fidelity_scale,
                detail_scale=detail_scale,
                timestep_val=t_list[0],
                sem_grid=sem_grid,
            )
            hat_z_1 = hat_z_0
        tq = self._ptime("unet", tq, src_01)

        vae_rgb = self.skip_vae.decode_with_skips(
            hat_z_0, enc_skips, action_map, detail_scale=detail_scale, release_skips=True
        )
        del enc_skips
        toned_rgb = self.pixel_refiner(
            src_01=src_01,
            vae_rgb_01=vae_rgb,
            action_map=action_map,
            fidelity_scale=fidelity_scale,
        )
        pred_rgb = self._apply_zero_action_lock(src_01, toned_rgb, action_map)
        tq = self._ptime("vae_dec", tq, src_01)

        return {
            "pred": pred_rgb,
            "hat_z_0": hat_z_0,
            "hat_z_1": hat_z_1,
            "z_tgt": z_tgt,
        }

    @staticmethod
    def _compute_tile_starts(length: int, tile_size: int, overlap: int) -> List[int]:
        if length <= tile_size:
            return [0]
        stride = max(1, tile_size - overlap)
        n_tiles = 1 + math.ceil((length - tile_size) / stride)
        max_start = length - tile_size
        if n_tiles <= 1:
            return [0]
        return [int(round(i * max_start / (n_tiles - 1))) for i in range(n_tiles)]

    @staticmethod
    def _build_tile_feather_window(
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        full_h: int,
        full_w: int,
        overlap: int,
        device: torch.device,
    ) -> torch.Tensor:
        th = y1 - y0
        tw = x1 - x0
        wy = torch.ones(th, device=device, dtype=torch.float32)
        wx = torch.ones(tw, device=device, dtype=torch.float32)

        ry = min(max(0, overlap), th // 2)
        if ry > 0:
            ramp_y = 0.5 * (
                1.0 - torch.cos(math.pi * (torch.arange(ry, device=device, dtype=torch.float32) + 0.5) / ry)
            )
            if y0 > 0:
                wy[:ry] = ramp_y
            if y1 < full_h:
                wy[-ry:] = torch.minimum(wy[-ry:], ramp_y.flip(0))

        rx = min(max(0, overlap), tw // 2)
        if rx > 0:
            ramp_x = 0.5 * (
                1.0 - torch.cos(math.pi * (torch.arange(rx, device=device, dtype=torch.float32) + 0.5) / rx)
            )
            if x0 > 0:
                wx[:rx] = ramp_x
            if x1 < full_w:
                wx[-rx:] = torch.minimum(wx[-rx:], ramp_x.flip(0))

        return (wy[:, None] * wx[None, :]).clamp_(min=1e-5).unsqueeze(0).unsqueeze(0)

    @staticmethod
    def _blend_tile_semantics(
        sem_out: Dict[str, torch.Tensor],
        global_sem_vec: Optional[torch.Tensor],
        global_sem_tokens: Optional[torch.Tensor],
        blend_w: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Blend whole-image DINOv2 context into tile-local semantics so zoomed tiles retain scene identity."""
        w = min(0.80, max(0.0, float(blend_w or 0.0)))
        if global_sem_vec is None or w <= 1e-4:
            return sem_out["tokens"], sem_out["global"]

        loc_global = sem_out["global"].float()
        g_vec = global_sem_vec.to(device=loc_global.device, dtype=torch.float32)
        if g_vec.shape[0] != loc_global.shape[0] and loc_global.shape[0] % g_vec.shape[0] == 0:
            g_vec = g_vec.repeat(loc_global.shape[0] // g_vec.shape[0], 1)
        sem_global = (1.0 - w) * loc_global + w * g_vec

        if global_sem_tokens is not None and "grid" in sem_out:
            g_side = max(1, int(math.isqrt(int(global_sem_tokens.shape[1]))))
            tile_tok = (
                F.adaptive_avg_pool2d(sem_out["grid"].float(), (g_side, g_side))
                .flatten(2)
                .transpose(1, 2)
            )
            g_tok = global_sem_tokens.to(device=tile_tok.device, dtype=torch.float32)
            if g_tok.shape[0] != tile_tok.shape[0] and tile_tok.shape[0] % g_tok.shape[0] == 0:
                g_tok = g_tok.repeat(tile_tok.shape[0] // g_tok.shape[0], 1, 1)
            tok_w = 0.50 * w
            sem_tokens = (1.0 - tok_w) * tile_tok + tok_w * g_tok
        else:
            sem_tokens = sem_out["tokens"]
        return sem_tokens, sem_global

    @torch.no_grad()
    def _sample_single(
        self,
        src_01: torch.Tensor,
        action_input: torch.Tensor,
        steps: int,
        fidelity_scale: float,
        detail_scale: float,
        return_trajectory: bool = False,
        step_mode: str = "legacy",
        skip_preserve: float = 0.0,
        global_sem_vec: Optional[torch.Tensor] = None,
        global_sem_tokens: Optional[torch.Tensor] = None,
        global_sem_blend: float = 0.0,
    ):
        _, _, h, w = src_01.shape
        action_map = self.action_overlay.ensure_spatial_map(action_input, h, w)

        if action_map.device.type != "xla" and float(action_map.abs().max().item()) <= 1e-5:
            if return_trajectory:
                return src_01.clone(), [src_01.clone() for _ in range(max(1, int(steps)) + 1)]
            return src_01.clone()

        eff_detail = self._compute_inference_detail_scale(action_map, detail_scale)
        t_list = self._get_restoration_timesteps()

        pad_mult = max(8, int(getattr(self.config, "PAD_MULTIPLE", 64)))
        pad_h = (pad_mult - h % pad_mult) % pad_mult
        pad_w = (pad_mult - w % pad_mult) % pad_mult
        steps = max(1, int(steps))
        mode = str(step_mode or "legacy").strip().lower()
        skip_keep = float(skip_preserve or 0.0)
        trajectory: List[torch.Tensor] = [src_01.clone()] if return_trajectory else []

        # Dedicated 2-step `499 -> 249` latent motion unroll inside a single VAE encode/decode!
        if steps == 2 and mode == "latent_two_step" and len(t_list) == 1:
            t_two = self._get_motion_two_step_timesteps()
            if pad_h > 0 or pad_w > 0:
                cur_padded = _safe_reflect_pad(src_01, pad_w, pad_h)
                act_padded = F.pad(action_map, (0, pad_w, 0, pad_h), mode="replicate")
            else:
                cur_padded = src_01
                act_padded = action_map

            sem_out = self.semantic_encoder(cur_padded)
            sem_grid = sem_out["grid"]
            sem_tokens, sem_global = self._blend_tile_semantics(
                sem_out, global_sem_vec, global_sem_tokens, global_sem_blend
            )
            use_grid = None if (global_sem_tokens is not None and global_sem_blend > 1e-4) else sem_grid
            cross_tokens = self.action_overlay(act_padded, sem_tokens, sem_global, sem_grid=use_grid)
            del sem_out

            with generator_lora_context(
                lambda_pix=fidelity_scale,
                lambda_sem=0.0,
                device=cur_padded.device,
                spatial_action_map=act_padded,
            ):
                z_cur, enc_skips = self.skip_vae.encode_with_skips(cur_padded)
                z_mid = self._predict_clean_latent(
                    z_t=z_cur,
                    cross_tokens=cross_tokens,
                    action_map=act_padded,
                    fidelity_scale=fidelity_scale,
                    detail_scale=0.0,
                    timestep_val=t_two[0],
                    sem_grid=sem_grid,
                )
            if return_trajectory:
                with generator_lora_context(
                    lambda_pix=fidelity_scale,
                    lambda_sem=0.0,
                    device=cur_padded.device,
                    spatial_action_map=act_padded,
                ):
                    mid_vae = self.skip_vae.decode_with_skips(
                        z_mid, enc_skips, act_padded, detail_scale=0.0, release_skips=False, skip_preserve=skip_keep
                    )[:, :, :h, :w]
                mid_toned = self.pixel_refiner(src_01, mid_vae, action_map, fidelity_scale=fidelity_scale)
                trajectory.append(self._apply_zero_action_lock(src_01, mid_toned, action_map))

            with generator_lora_context(
                lambda_pix=fidelity_scale,
                lambda_sem=eff_detail,
                device=cur_padded.device,
                spatial_action_map=act_padded,
            ):
                z_fin = self._predict_clean_latent(
                    z_t=z_mid,
                    cross_tokens=cross_tokens,
                    action_map=act_padded,
                    fidelity_scale=fidelity_scale,
                    detail_scale=eff_detail,
                    timestep_val=t_two[-1],
                    sem_grid=sem_grid,
                )
                vae_rgb = self.skip_vae.decode_with_skips(
                    z_fin, enc_skips, act_padded, detail_scale=eff_detail, release_skips=True, skip_preserve=skip_keep
                )[:, :, :h, :w]
            del z_cur, z_mid, z_fin, enc_skips, cross_tokens, sem_grid
            toned_rgb = self.pixel_refiner(src_01, vae_rgb, action_map, fidelity_scale=fidelity_scale)
            cur_rgb = self._apply_zero_action_lock(src_01, toned_rgb, action_map)
            if return_trajectory:
                trajectory.append(cur_rgb)
                return cur_rgb, trajectory
            return cur_rgb

        # Branch A: Single-VAE Latent Multi-Step (`latent_fractional` or `latent_damped`)
        if steps > 1 and mode in ("latent_fractional", "latent_damped"):
            if pad_h > 0 or pad_w > 0:
                cur_padded = _safe_reflect_pad(src_01, pad_w, pad_h)
                act_padded = F.pad(action_map, (0, pad_w, 0, pad_h), mode="replicate")
            else:
                cur_padded = src_01
                act_padded = action_map

            sem_out = self.semantic_encoder(cur_padded)
            sem_grid = sem_out["grid"]
            sem_tokens, sem_global = self._blend_tile_semantics(
                sem_out, global_sem_vec, global_sem_tokens, global_sem_blend
            )
            step_act = (act_padded / float(steps)) if mode == "latent_fractional" else act_padded
            use_grid = None if (global_sem_tokens is not None and global_sem_blend > 1e-4) else sem_grid
            cross_tokens = self.action_overlay(step_act, sem_tokens, sem_global, sem_grid=use_grid)
            del sem_out

            with generator_lora_context(
                lambda_pix=fidelity_scale,
                lambda_sem=0.0,
                device=cur_padded.device,
                spatial_action_map=act_padded,
            ):
                z_cur, enc_skips = self.skip_vae.encode_with_skips(cur_padded)
            eta = 1.0 / float(steps)

            for s_idx in range(steps):
                step_detail = eff_detail if s_idx == steps - 1 else 0.0
                with generator_lora_context(
                    lambda_pix=fidelity_scale,
                    lambda_sem=step_detail,
                    device=cur_padded.device,
                    spatial_action_map=step_act,
                ):
                    z_pred = z_cur
                    for k_step, t_val in enumerate(t_list):
                        d_s = step_detail if k_step == len(t_list) - 1 else 0.0
                        z_pred = self._predict_clean_latent(
                            z_t=z_pred,
                            cross_tokens=cross_tokens,
                            action_map=step_act,
                            fidelity_scale=fidelity_scale,
                            detail_scale=d_s,
                            timestep_val=t_val,
                            sem_grid=sem_grid,
                        )
                if mode == "latent_damped":
                    z_cur = z_cur + eta * (z_pred - z_cur)
                else:
                    z_cur = z_pred

                if return_trajectory and s_idx < steps - 1:
                    with generator_lora_context(
                        lambda_pix=fidelity_scale,
                        lambda_sem=step_detail,
                        device=cur_padded.device,
                        spatial_action_map=act_padded,
                    ):
                        mid_vae = self.skip_vae.decode_with_skips(
                            z_cur,
                            enc_skips,
                            act_padded,
                            detail_scale=step_detail,
                            release_skips=False,
                            skip_preserve=skip_keep,
                        )[:, :, :h, :w]
                    mid_toned = self.pixel_refiner(
                        src_01=src_01,
                        vae_rgb_01=mid_vae,
                        action_map=action_map,
                        fidelity_scale=fidelity_scale,
                    )
                    trajectory.append(self._apply_zero_action_lock(src_01, mid_toned, action_map))

            with generator_lora_context(
                lambda_pix=fidelity_scale,
                lambda_sem=eff_detail,
                device=cur_padded.device,
                spatial_action_map=act_padded,
            ):
                vae_rgb = self.skip_vae.decode_with_skips(
                    z_cur,
                    enc_skips,
                    act_padded,
                    detail_scale=eff_detail,
                    release_skips=True,
                    skip_preserve=skip_keep,
                )[:, :, :h, :w]

            del z_cur, enc_skips, cross_tokens, sem_grid
            toned_rgb = self.pixel_refiner(
                src_01=src_01,
                vae_rgb_01=vae_rgb,
                action_map=action_map,
                fidelity_scale=fidelity_scale,
            )
            cur_rgb = self._apply_zero_action_lock(src_01, toned_rgb, action_map)
            if return_trajectory:
                trajectory.append(cur_rgb)
                return cur_rgb, trajectory
            return cur_rgb

        # Branch B (`rgb_fractional`, `rgb_progressive`) & Branch C (`legacy` / 1-step)
        cur_rgb = src_01

        for i in range(steps):
            if mode == "rgb_fractional" and steps > 1:
                act_step = action_map / float(steps)
            elif mode == "rgb_progressive" and steps > 1:
                act_step = action_map * (0.45 if i < steps - 1 else 0.85)
            else:
                rem_scale = 1.0 if i == 0 else max(0.25, 1.0 - float(i) / float(steps))
                act_step = action_map * rem_scale if rem_scale < 1.0 else action_map

            if pad_h > 0 or pad_w > 0:
                cur_padded = _safe_reflect_pad(cur_rgb, pad_w, pad_h)
                act_padded = F.pad(act_step, (0, pad_w, 0, pad_h), mode="replicate")
            else:
                cur_padded = cur_rgb
                act_padded = act_step

            sem_out = self.semantic_encoder(cur_padded)
            sem_grid = sem_out["grid"]
            sem_tokens, sem_global = self._blend_tile_semantics(
                sem_out, global_sem_vec, global_sem_tokens, global_sem_blend
            )
            use_grid = None if (global_sem_tokens is not None and global_sem_blend > 1e-4) else sem_grid
            cross_tokens = self.action_overlay(act_padded, sem_tokens, sem_global, sem_grid=use_grid)
            del sem_out

            if mode == "rgb_progressive" and steps > 1:
                step_detail = 0.0 if i < steps - 1 else eff_detail
                step_skip = max(skip_keep, 0.35) if i < steps - 1 else skip_keep
            else:
                step_detail = eff_detail if (mode != "rgb_fractional" or i == steps - 1) else 0.0
                step_skip = skip_keep
            with generator_lora_context(
                lambda_pix=fidelity_scale,
                lambda_sem=step_detail,
                device=cur_padded.device,
                spatial_action_map=act_padded,
            ):
                z_cur, enc_skips = self.skip_vae.encode_with_skips(cur_padded)
                for k_step, t_val in enumerate(t_list):
                    d_s = step_detail if k_step == len(t_list) - 1 else 0.0
                    z_cur = self._predict_clean_latent(
                        z_t=z_cur,
                        cross_tokens=cross_tokens,
                        action_map=act_padded,
                        fidelity_scale=fidelity_scale,
                        detail_scale=d_s,
                        timestep_val=t_val,
                        sem_grid=sem_grid,
                    )
                vae_rgb = self.skip_vae.decode_with_skips(
                    z_cur,
                    enc_skips,
                    act_padded,
                    detail_scale=step_detail,
                    release_skips=True,
                    skip_preserve=step_skip,
                )[:, :, :h, :w]

            del z_cur, enc_skips, cross_tokens, sem_grid
            toned_rgb = self.pixel_refiner(
                src_01=cur_rgb,
                vae_rgb_01=vae_rgb,
                action_map=act_step,
                fidelity_scale=fidelity_scale,
            )
            step_rgb = self._apply_zero_action_lock(src_01, toned_rgb, action_map)

            if steps == 1 or mode in ("rgb_fractional", "rgb_progressive"):
                cur_rgb = step_rgb
            else:
                blend = 1.0 if i == steps - 1 else min(1.0, (1.0 / float(steps - i)) + 0.35)
                cur_rgb = self._apply_zero_action_lock(
                    src_01, (cur_rgb + blend * (step_rgb - cur_rgb)).clamp(0.0, 1.0), action_map
                )

            if return_trajectory:
                trajectory.append(cur_rgb)

        if return_trajectory:
            return cur_rgb, trajectory
        return cur_rgb

    @torch.no_grad()
    def sample(
        self,
        src_01: torch.Tensor,
        action_input: torch.Tensor,
        steps: Optional[int] = None,
        fidelity_scale: Optional[float] = None,
        detail_scale: Optional[float] = None,
        return_trajectory: bool = False,
        tile_size: Optional[int] = None,
        tile_overlap: Optional[int] = None,
        step_mode: str = "legacy",
        skip_preserve: float = 0.0,
    ):
        steps = int(steps or getattr(self.config, "DEFAULT_INFERENCE_STEPS", 1))
        fidelity_scale = (
            float(self.config.DEFAULT_FIDELITY_SCALE) if fidelity_scale is None else float(fidelity_scale)
        )
        detail_scale = (
            float(self.config.DEFAULT_DETAIL_SCALE) if detail_scale is None else float(detail_scale)
        )
        if tile_size is None:
            tile_size = int(getattr(self.config, "INFERENCE_TILE_SIZE", 512) or 0)
        else:
            tile_size = int(tile_size)
        if tile_overlap is None:
            tile_overlap = int(getattr(self.config, "INFERENCE_TILE_OVERLAP", 96) or 0)
        else:
            tile_overlap = int(tile_overlap)

        _, _, h, w = src_01.shape
        if action_input.device.type != "xla" and float(action_input.abs().max().item()) <= 1e-5:
            if return_trajectory:
                return src_01.clone(), [src_01.clone() for _ in range(steps + 1)]
            return src_01.clone()

        if tile_size <= 0 or (h <= tile_size and w <= tile_size):
            return self._sample_single(
                src_01=src_01,
                action_input=action_input,
                steps=steps,
                fidelity_scale=fidelity_scale,
                detail_scale=detail_scale,
                return_trajectory=return_trajectory,
                step_mode=step_mode,
                skip_preserve=skip_preserve,
            )

        tile_h = min(h, tile_size)
        tile_w = min(w, tile_size)
        tile_overlap = min(tile_overlap, min(tile_h, tile_w) // 2)
        y_starts = self._compute_tile_starts(h, tile_h, tile_overlap)
        x_starts = self._compute_tile_starts(w, tile_w, tile_overlap)

        full_act_4d = None
        if action_input.ndim == 4:
            full_act_4d = self.action_overlay.ensure_spatial_map(action_input, h, w)

        # Compute whole-image DINOv2 semantics once so zoomed-in tiles keep full scene identity
        max_sem_side = 518
        if max(h, w) > max_sem_side:
            sem_sc = float(max_sem_side) / float(max(h, w))
            sem_h = max(self.semantic_encoder.patch_size, int(round(h * sem_sc)))
            sem_w = max(self.semantic_encoder.patch_size, int(round(w * sem_sc)))
            sem_full_in = F.interpolate(src_01, size=(sem_h, sem_w), mode="bilinear", align_corners=False)
        else:
            sem_full_in = src_01
        full_sem = self.semantic_encoder(sem_full_in)
        full_sem_global = full_sem["global"]
        full_sem_grid = full_sem["grid"].float()
        del full_sem, sem_full_in

        tile_area_ratio = float(tile_h * tile_w) / float(max(1, h * w))
        ctx_w = min(0.75, max(0.25, 1.0 - math.sqrt(tile_area_ratio)))

        acc_rgb = torch.zeros_like(src_01, dtype=torch.float32)
        acc_w = torch.zeros((1, 1, h, w), device=src_01.device, dtype=torch.float32)
        acc_traj = (
            [torch.zeros_like(src_01, dtype=torch.float32) for _ in range(steps + 1)]
            if return_trajectory
            else None
        )

        vis_side = max(4, int(math.isqrt(int(self.action_overlay.vis_spatial_count))))
        for y0 in y_starts:
            y1 = y0 + tile_h
            ys = torch.linspace(
                (y0 + 0.5) / float(h) * 2.0 - 1.0,
                (y1 - 0.5) / float(h) * 2.0 - 1.0,
                vis_side,
                device=src_01.device,
                dtype=torch.float32,
            )
            for x0 in x_starts:
                x1 = x0 + tile_w
                src_tile = src_01[:, :, y0:y1, x0:x1]
                act_tile = full_act_4d[:, :, y0:y1, x0:x1] if full_act_4d is not None else action_input

                xs = torch.linspace(
                    (x0 + 0.5) / float(w) * 2.0 - 1.0,
                    (x1 - 0.5) / float(w) * 2.0 - 1.0,
                    vis_side,
                    device=src_01.device,
                    dtype=torch.float32,
                )
                gy, gx = torch.meshgrid(ys, xs, indexing="ij")
                sample_grid = (
                    torch.stack([gx, gy], dim=-1)
                    .unsqueeze(0)
                    .expand(src_01.shape[0], -1, -1, -1)
                )
                tile_global_tokens = (
                    F.grid_sample(
                        full_sem_grid,
                        sample_grid,
                        mode="bilinear",
                        padding_mode="border",
                        align_corners=False,
                    )
                    .flatten(2)
                    .transpose(1, 2)
                )

                win = self._build_tile_feather_window(
                    y0, y1, x0, x1, h, w, tile_overlap, device=src_01.device
                )
                if return_trajectory:
                    tile_out, tile_traj = self._sample_single(
                        src_01=src_tile,
                        action_input=act_tile,
                        steps=steps,
                        fidelity_scale=fidelity_scale,
                        detail_scale=detail_scale,
                        return_trajectory=True,
                        step_mode=step_mode,
                        skip_preserve=skip_preserve,
                        global_sem_vec=full_sem_global,
                        global_sem_tokens=tile_global_tokens,
                        global_sem_blend=ctx_w,
                    )
                    acc_rgb[:, :, y0:y1, x0:x1].add_(tile_out.float() * win)
                    for s_idx, frame_t in enumerate(tile_traj):
                        acc_traj[s_idx][:, :, y0:y1, x0:x1].add_(frame_t.float() * win)
                else:
                    tile_out = self._sample_single(
                        src_01=src_tile,
                        action_input=act_tile,
                        steps=steps,
                        fidelity_scale=fidelity_scale,
                        detail_scale=detail_scale,
                        return_trajectory=False,
                        step_mode=step_mode,
                        skip_preserve=skip_preserve,
                        global_sem_vec=full_sem_global,
                        global_sem_tokens=tile_global_tokens,
                        global_sem_blend=ctx_w,
                    )
                    acc_rgb[:, :, y0:y1, x0:x1].add_(tile_out.float() * win)

                acc_w[:, :, y0:y1, x0:x1].add_(win)

        inv_w = 1.0 / acc_w.clamp(min=1e-6)
        final_rgb = (acc_rgb * inv_w).clamp_(0.0, 1.0).to(src_01.dtype)

        if return_trajectory:
            traj_out = [(frame_acc * inv_w).clamp_(0.0, 1.0).to(src_01.dtype) for frame_acc in acc_traj]
            return final_rgb, traj_out
        return final_rgb

    def forward(
        self,
        src_01: torch.Tensor,
        action_input: torch.Tensor,
        tgt_01: Optional[torch.Tensor] = None,
        steps: Optional[int] = None,
        fidelity_scale: Optional[float] = None,
        detail_scale: Optional[float] = None,
    ):
        if tgt_01 is not None:
            f_scale = 1.0 if fidelity_scale is None else float(fidelity_scale)
            d_scale = 0.0 if detail_scale is None else float(detail_scale)
            return self.forward_train(
                src_01=src_01,
                tgt_01=tgt_01,
                action_input=action_input,
                fidelity_scale=f_scale,
                detail_scale=d_scale,
            )
        return self.sample(
            src_01=src_01,
            action_input=action_input,
            steps=steps,
            fidelity_scale=fidelity_scale,
            detail_scale=detail_scale,
        )
