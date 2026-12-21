"""Action Embedding & Pointwise 1x1 Spatial Overlay Modulator (Signed + Unsigned Controls).

Implements:
1. PointwiseSpatialModulator: Strictly 1x1 convolutional SPADE-style modulation
   with zero spatial receptive field so whole-image, single-object, and multi-region
   overlays behave locally identically at every pixel.
2. ActionOverlayEncoder: Encodes signed/unsigned spatial action overlays
   A in [-1, 1]^(B x K x H x W) and Vision Semantic features into 77-token
   cross-attention conditioning preserving the base OpenCLIP prompt prefix.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContinuousScalarFourier(nn.Module):
    """Odd/even sinusoidal Fourier features distinguishing signed [-1, +1] and unsigned [0, 1] sliders."""

    def __init__(self, dim: int = 32):
        super().__init__()
        half = max(1, dim // 2)
        freqs = torch.exp(torch.linspace(0.0, math.log(64.0), half))
        self.register_buffer("freqs", freqs)
        self.out_dim = half * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        args = x.unsqueeze(-1).float() * self.freqs * math.pi
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class PointwiseSpatialModulator(nn.Module):
    """Spatial action SFT modulator supporting strict 1x1 (legacy) or masked 3x3 boundary-aware modulation."""

    def __init__(self, num_actions: int, channels: int, hidden_dim: int = 64, kernel_size: int = 1):
        super().__init__()
        self.kernel_size = 3 if int(kernel_size) >= 3 else 1
        num_groups = 32
        while channels % num_groups != 0 and num_groups > 1:
            num_groups //= 2
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=channels, affine=False)

        self.mlp_1x1 = nn.Sequential(
            nn.Conv2d(num_actions, hidden_dim, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.SiLU(),
        )
        if self.kernel_size > 1:
            self.dw_3x3: Optional[nn.Conv2d] = nn.Conv2d(
                hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim
            )
            nn.init.kaiming_uniform_(self.dw_3x3.weight, a=math.sqrt(5))
            self.dw_3x3.weight.data.mul_(0.35)
            nn.init.zeros_(self.dw_3x3.bias)
        else:
            self.dw_3x3 = None

        self.to_gamma_beta = nn.Conv2d(hidden_dim, channels * 2, kernel_size=1)
        nn.init.zeros_(self.to_gamma_beta.weight)
        nn.init.zeros_(self.to_gamma_beta.bias)

    def forward(self, feat: torch.Tensor, action_map: torch.Tensor) -> torch.Tensor:
        """Modulate `feat` [B, C, H_f, W_f] using signed/unsigned `action_map` [B, K, H, W]."""
        target_hw = feat.shape[-2:]
        if action_map.shape[-2:] != target_hw:
            a_local = F.interpolate(action_map.float(), size=target_hw, mode="area")
        else:
            a_local = action_map.float()

        h = self.mlp_1x1(a_local)
        if self.dw_3x3 is not None:
            h = h + F.silu(self.dw_3x3(h))
        gamma, beta = self.to_gamma_beta(h).chunk(2, dim=1)
        if self.dw_3x3 is not None:
            # Explicit active-pixel mask guarantees zero spatial leakage outside masked regions
            act_gate = (a_local.abs().amax(dim=1, keepdim=True) / 0.03).clamp(0.0, 1.0)
            gamma = gamma * act_gate
            beta = beta * act_gate
        normed = self.norm(feat.float())
        modulated = feat.float() + gamma * normed + beta
        return modulated.to(feat.dtype)


class ActionOverlayEncoder(nn.Module):
    """Anchors signed/unsigned slider & semantic tokens onto SD-2.1's 77-token OpenCLIP manifold."""

    def __init__(
        self,
        num_actions: int,
        sem_spatial_dim: int,
        sem_global_dim: int,
        cross_attn_dim: int,
        action_hidden_dim: int = 128,
        tokens_per_action: int = 4,
        prompt_seq_len: int = 77,
        base_prompt_embeds: Optional[torch.Tensor] = None,
        vis_spatial_tokens: int = 16,
    ):
        super().__init__()
        self.num_actions = num_actions
        self.cross_attn_dim = cross_attn_dim
        self.action_hidden_dim = action_hidden_dim

        if base_prompt_embeds is not None:
            prompt_seq_len = int(base_prompt_embeds.shape[1])
            embed_buf = base_prompt_embeds.detach().clone().float()
        else:
            prompt_seq_len = max(num_actions + 4, int(prompt_seq_len))
            embed_buf = torch.zeros(1, prompt_seq_len, cross_attn_dim, dtype=torch.float32)

        self.prompt_seq_len = prompt_seq_len
        req_vis = max(4, int(vis_spatial_tokens))
        if req_vis > 16 and self.prompt_seq_len >= 64 and int(tokens_per_action) > 2:
            # Compact 2 tokens/slider (`7*2=14`) leaves room for a dense 7x7=49 spatial DINOv2 grid + 13 prompt tokens!
            tokens_per_action = 2
        max_op_budget = (self.prompt_seq_len - 21) if self.prompt_seq_len >= 64 else (self.prompt_seq_len - 4)
        self.tokens_per_action = min(
            max(1, int(tokens_per_action)),
            max(1, max_op_budget // max(1, num_actions)),
        )
        self.op_token_count = self.num_actions * self.tokens_per_action
        min_prefix = 12 if (self.prompt_seq_len >= 64 and req_vis > 16) else 0
        avail_after_ops = max(1, self.prompt_seq_len - min_prefix - self.op_token_count - 1)
        raw_vis_cap = min(req_vis, avail_after_ops)
        if raw_vis_cap >= 16:
            sq_side = max(4, int(math.isqrt(raw_vis_cap)))
            self.vis_spatial_count = sq_side * sq_side
        else:
            self.vis_spatial_count = raw_vis_cap
        self.prefix_keep = max(0, self.prompt_seq_len - (self.vis_spatial_count + 1 + self.op_token_count))
        self.register_buffer("base_prompt_embeds", embed_buf, persistent=False)

        self.op_identity = nn.Parameter(torch.randn(num_actions, action_hidden_dim) * 0.02)
        self.preserve_anchor = nn.Parameter(torch.randn(1, 1, action_hidden_dim) * 0.02)
        self.pos_active_anchor = nn.Parameter(torch.randn(1, 1, action_hidden_dim) * 0.02)
        self.neg_active_anchor = nn.Parameter(torch.randn(1, 1, action_hidden_dim) * 0.02)

        self.scalar_fourier = ContinuousScalarFourier(dim=32)
        in_tok_dim = action_hidden_dim + self.scalar_fourier.out_dim * 2 + 5

        self.op_feat_mlp = nn.Sequential(
            nn.Linear(in_tok_dim, action_hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(action_hidden_dim * 2, action_hidden_dim),
            nn.LayerNorm(action_hidden_dim),
        )

        self.op_token_proj = nn.Linear(action_hidden_dim, cross_attn_dim * self.tokens_per_action)
        self.op_token_norm = nn.LayerNorm(cross_attn_dim)
        self.op_token_out = nn.Linear(cross_attn_dim, cross_attn_dim)
        nn.init.normal_(self.op_token_out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.op_token_out.bias)

        self.sem_token_proj = nn.Sequential(
            nn.LayerNorm(sem_spatial_dim),
            nn.Linear(sem_spatial_dim, cross_attn_dim),
            nn.GELU(),
            nn.LayerNorm(cross_attn_dim),
        )
        self.sem_token_out = nn.Linear(cross_attn_dim, cross_attn_dim)
        nn.init.normal_(self.sem_token_out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.sem_token_out.bias)

        self.sem_global_token_proj = nn.Sequential(
            nn.LayerNorm(sem_global_dim),
            nn.Linear(sem_global_dim, cross_attn_dim),
            nn.GELU(),
            nn.LayerNorm(cross_attn_dim),
        )
        self.sem_global_token_out = nn.Linear(cross_attn_dim, cross_attn_dim)
        nn.init.normal_(self.sem_global_token_out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.sem_global_token_out.bias)

    @staticmethod
    def ensure_spatial_map(action_input: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """Accept either [B, K] global vector or [B, K, H, W] spatial map and return [B, K, H, W]."""
        if action_input.ndim == 2:
            return action_input.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, height, width).contiguous()
        if action_input.ndim == 4:
            if action_input.shape[-2:] != (height, width):
                return F.interpolate(action_input.float(), size=(height, width), mode="bilinear", align_corners=False)
            return action_input
        raise ValueError(f"Expected action_input to have 2 or 4 dims, got shape {tuple(action_input.shape)}")

    def forward(
        self,
        action_map: torch.Tensor,
        sem_tokens: torch.Tensor,
        sem_global: torch.Tensor,
        sem_grid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute 77-token cross-attention conditioning [B, 77, cross_attn_dim]."""
        bsz = action_map.shape[0]
        a_fp32 = action_map.float()

        a_mean = a_fp32.mean(dim=(-2, -1))
        a_max = a_fp32.amax(dim=(-2, -1))
        a_min = a_fp32.amin(dim=(-2, -1))
        a_abs_max = torch.maximum(a_max.abs(), a_min.abs())
        a_peak = torch.where(a_max.abs() >= a_min.abs(), a_max, a_min)

        active_gate = (a_abs_max / 0.05).clamp(0.0, 1.0).unsqueeze(-1)
        sign_blend = (0.5 * (torch.tanh(a_peak * 6.0) + 1.0)).unsqueeze(-1)
        dir_anchor = sign_blend * self.pos_active_anchor + (1.0 - sign_blend) * self.neg_active_anchor
        status_vec = (1.0 - active_gate) * self.preserve_anchor + active_gate * dir_anchor
        basis = self.op_identity.unsqueeze(0).expand(bsz, -1, -1) + status_vec

        f_mean = self.scalar_fourier(a_mean)
        f_peak = self.scalar_fourier(a_peak)
        raw_stats = torch.stack([a_mean, a_peak, a_min, a_max, a_abs_max], dim=-1)

        op_in = torch.cat([basis, f_mean, f_peak, raw_stats], dim=-1)
        op_feat = self.op_feat_mlp(op_in)

        op_tokens = self.op_token_proj(op_feat).view(bsz, self.op_token_count, self.cross_attn_dim)
        op_tokens = self.op_token_out(F.silu(self.op_token_norm(op_tokens)))

        n_p = sem_tokens.shape[1]
        side = int(math.isqrt(n_p))
        target_side = int(math.isqrt(self.vis_spatial_count))
        if sem_grid is not None and sem_grid.ndim == 4 and target_side * target_side == self.vis_spatial_count:
            pooled_vis = F.adaptive_avg_pool2d(sem_grid.float(), (target_side, target_side)).flatten(2).transpose(1, 2)
        elif side * side == n_p and target_side * target_side == self.vis_spatial_count:
            grid_2d = sem_tokens.float().transpose(1, 2).reshape(bsz, -1, side, side)
            pooled_vis = F.adaptive_avg_pool2d(grid_2d, (target_side, target_side)).flatten(2).transpose(1, 2)
        else:
            pooled_vis = F.adaptive_avg_pool1d(sem_tokens.float().transpose(1, 2), self.vis_spatial_count).transpose(1, 2)

        vis_spatial_tokens = self.sem_token_out(self.sem_token_proj(pooled_vis))
        vis_global_token = self.sem_global_token_out(
            self.sem_global_token_proj(sem_global.float().unsqueeze(1))
        )

        tail_deltas = torch.cat([vis_spatial_tokens, vis_global_token, op_tokens], dim=1)
        if self.prefix_keep > 0:
            zero_prefix = tail_deltas.new_zeros((bsz, self.prefix_keep, self.cross_attn_dim))
            delta_tokens = torch.cat([zero_prefix, tail_deltas], dim=1)
        else:
            delta_tokens = tail_deltas

        base_prompt = self.base_prompt_embeds
        if base_prompt.device != delta_tokens.device or base_prompt.dtype != delta_tokens.dtype:
            base_prompt = base_prompt.to(device=delta_tokens.device, dtype=delta_tokens.dtype)
        return base_prompt.expand(bsz, -1, -1) + delta_tokens
