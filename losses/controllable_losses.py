"""Crisp Phase-Aligned Loss Objective & Zero-VRAM Frozen-DINOv2 Discriminator (S3Diff / ADD Style).

Stage 1 (`pixel_stage`):
  - Charbonnier RGB L1 (`LOSS_L1_WEIGHT`)
  - Latent Charbonnier (`LOSS_LATENT_WEIGHT`)
  - Un-blurred Full-Res Multi-Layer VGG Perceptual (`LOSS_PIXEL_STAGE_PERCEPTUAL_WEIGHT`)
  - Phase-Aligned Multi-Scale Edge Gradient L1 (`LOSS_PIXEL_STAGE_EDGE_WEIGHT`)
  - Idle-only preservation (`LOSS_PRESERVE_WEIGHT`)

Stage 2 (`semantic_stage`, trained at fixed `detail_scale = 1.0`):
  - Structural Anchor: 2x Low-Pass Charbonnier (`LOSS_SEMANTIC_STAGE_LP_L1_WEIGHT`) +
    Full-Res Charbonnier (`LOSS_SEMANTIC_STAGE_FULL_L1_WEIGHT`) + light Latent Anchor
  - Un-blurred VGG + True Gaussian-Windowed DISTS WITH Structural Covariance (`LOSS_PERCEPTUAL_WEIGHT`)
  - Phase-Aligned Multi-Scale Sobel + Laplacian Edge Gradient L1 (`LOSS_EDGE_GRAD_WEIGHT`)
  - Frozen DINOv2 Multi-Layer Feature Discriminator (`LOSS_GAN_WEIGHT`), strictly masked to
    100% fully restored (`s_tgt == 0`), high-resolution clean photography ONLY!
"""

from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from utils.xla_utils import amp_autocast, amp_autocast_disabled


class MultiLayerVGGPerceptual(nn.Module):
    """Un-blurred full-res (`relu1_2..relu4_4`) VGG Perceptual + True Covariance-Aware DISTS."""

    LAYER_MAP = {
        "relu1_2": 3,
        "relu2_2": 8,
        "relu3_4": 17,
        "relu4_4": 26,
        "relu5_4": 35,
    }
    LAYER_WEIGHTS = {
        3: 0.25,
        8: 0.30,
        17: 0.25,
        26: 0.20,
        35: 0.15,
    }

    def __init__(
        self,
        layers: Iterable[str] = ("relu1_2", "relu2_2", "relu3_4", "relu4_4"),
        use_pretrained: bool = True,
    ):
        super().__init__()
        self.target_indices = sorted(self.LAYER_MAP[name] for name in layers)
        raw_lw = [self.LAYER_WEIGHTS.get(idx, 1.0) for idx in self.target_indices]
        lw_sum = max(1e-6, sum(raw_lw))
        self.slice_weights = [w / lw_sum for w in raw_lw]

        try:
            weights = models.VGG19_Weights.DEFAULT if use_pretrained else None
            vgg = models.vgg19(weights=weights)
        except Exception:
            vgg = models.vgg19(weights=None)

        self.slices = nn.ModuleList()
        prev = 0
        for idx in self.target_indices:
            self.slices.append(nn.Sequential(*list(vgg.features.children())[prev : idx + 1]))
            prev = idx + 1

        self.eval()
        for p in self.parameters():
            p.requires_grad = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Separable 1D Gaussian kernel (window=7, sigma=1.5) for fast local-window covariance DISTS
        coords = torch.arange(7, dtype=torch.float32) - 3.0
        g1 = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
        g1 = g1 / g1.sum()
        self.register_buffer("gauss_1d_h", g1.view(1, 1, 7, 1), persistent=False)
        self.register_buffer("gauss_1d_w", g1.view(1, 1, 1, 7), persistent=False)

    def _local_gauss_mean(self, feat: torch.Tensor) -> torch.Tensor:
        """Separable 7x7 Gaussian local average per channel (handles arbitrary C cleanly)."""
        c = feat.shape[1]
        kh = self.gauss_1d_h.expand(c, 1, 7, 1)
        kw = self.gauss_1d_w.expand(c, 1, 1, 7)
        h = F.pad(feat, (0, 0, 3, 3), mode="reflect")
        h = F.conv2d(h, kh, groups=c)
        h = F.pad(h, (3, 3, 0, 0), mode="reflect")
        return F.conv2d(h, kw, groups=c)

    def _true_dists_map(self, x_f: torch.Tensor, y_f: torch.Tensor) -> torch.Tensor:
        """True covariance-aware DISTS distance map `[B, 1, H, W]` (strict FP32 so `xn*xn` never overflows FP16)."""
        with amp_autocast_disabled(x_f.device):
            x_f = x_f.float()
            y_f = y_f.float()
            ch_scale = y_f.abs().mean(dim=(0, 2, 3), keepdim=True).clamp(min=0.05)
            xn = (x_f / ch_scale).clamp(-64.0, 64.0)
            yn = (y_f / ch_scale).clamp(-64.0, 64.0)

            if xn.shape[-2] >= 7 and xn.shape[-1] >= 7:
                mu_x = self._local_gauss_mean(xn)
                mu_y = self._local_gauss_mean(yn)
                var_x = (self._local_gauss_mean(xn * xn) - mu_x * mu_x).clamp(min=0.0)
                var_y = (self._local_gauss_mean(yn * yn) - mu_y * mu_y).clamp(min=0.0)
                cov_xy = self._local_gauss_mean(xn * yn) - mu_x * mu_y
            else:
                mu_x = xn.mean(dim=(2, 3), keepdim=True)
                mu_y = yn.mean(dim=(2, 3), keepdim=True)
                var_x = ((xn - mu_x) ** 2).mean(dim=(2, 3), keepdim=True)
                var_y = ((yn - mu_y) ** 2).mean(dim=(2, 3), keepdim=True)
                cov_xy = ((xn - mu_x) * (yn - mu_y)).mean(dim=(2, 3), keepdim=True)

            c1 = 1e-4
            c2 = 1e-3
            # Mean texture similarity l(x, y) and phase-locked structural covariance similarity s(x, y)
            l_sim = (2.0 * mu_x * mu_y + c1) / (mu_x * mu_x + mu_y * mu_y + c1)
            s_sim = (2.0 * cov_xy + c2) / (var_x + var_y + c2)
            dists_ch = 0.35 * (1.0 - l_sim) + 0.65 * (1.0 - s_sim)
            return dists_ch.clamp(min=0.0, max=2.0).mean(dim=1, keepdim=True)

    def forward(
        self,
        pred_01: torch.Tensor,
        target_01: torch.Tensor,
        spatial_weight: Optional[torch.Tensor] = None,
        use_dists_texture: bool = False,
    ) -> torch.Tensor:
        # Always full-res un-blurred RGB (never pre-blurring Stage-1 perceptual features!)
        dev_type = pred_01.device.type
        if dev_type in ("cuda", "xla", "cpu"):
            try:
                ac_on = bool(torch.is_autocast_enabled(dev_type))
            except TypeError:
                ac_on = bool(torch.is_autocast_enabled())
        else:
            ac_on = bool(torch.is_autocast_enabled())
        if ac_on and dev_type == "xla":
            use_bf16 = True
        else:
            ac_dt = (
                torch.get_autocast_dtype(dev_type)
                if hasattr(torch, "get_autocast_dtype")
                else torch.get_autocast_gpu_dtype()
            )
            use_bf16 = (pred_01.dtype == torch.bfloat16) or bool(ac_on and ac_dt == torch.bfloat16)
        in_dtype = torch.bfloat16 if use_bf16 else torch.float32
        mean = self.mean.to(device=pred_01.device, dtype=in_dtype)
        std = self.std.to(device=pred_01.device, dtype=in_dtype)
        x = (pred_01.to(dtype=in_dtype) - mean) / std
        with torch.no_grad():
            y_in = (target_01.to(dtype=in_dtype) - mean) / std

        total_pos = pred_01.new_zeros((), dtype=torch.float32)

        for sw, block in zip(self.slice_weights, self.slices):
            if use_bf16:
                x = block(x)
                with torch.no_grad():
                    y_in = block(y_in)
            else:
                with amp_autocast_disabled(pred_01.device):
                    x = block(x.float())
                    with torch.no_grad():
                        y_in = block(y_in.float())

            # Upcast normalization & covariance divisions to FP32 while letting VGG convs run in BF16/AMP
            x_f = x.float()
            y_f = y_in.detach().float()

            if spatial_weight is not None:
                w_l = F.adaptive_avg_pool2d(spatial_weight.float(), output_size=x_f.shape[-2:])
                w_l = w_l / w_l.mean(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            else:
                w_l = None

            x_unit = x_f / torch.sqrt(torch.sum(x_f * x_f, dim=1, keepdim=True) + 1e-8)
            y_unit = y_f / torch.sqrt(torch.sum(y_f * y_f, dim=1, keepdim=True) + 1e-8)
            lpips_map = 0.5 * ((x_unit - y_unit) ** 2).sum(dim=1, keepdim=True)

            if use_dists_texture:
                dists_map = self._true_dists_map(x_f, y_f)
                if dists_map.shape[-2:] != lpips_map.shape[-2:]:
                    dists_map = F.interpolate(
                        dists_map, size=lpips_map.shape[-2:], mode="bilinear", align_corners=False
                    )
                comb_map = 0.40 * lpips_map + 0.60 * dists_map
            else:
                comb_map = lpips_map

            if w_l is not None:
                pos_dist = (comb_map * w_l).mean(dim=(1, 2, 3))
            else:
                pos_dist = comb_map.mean(dim=(1, 2, 3))

            total_pos = total_pos + sw * pos_dist.mean()

        return total_pos


class MultiScaleEdgeGradientLoss(nn.Module):
    """Phase-aligned multi-scale signed Sobel X/Y + Laplacian edge loss (crisp edges, zero smear)."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "luma_w",
            torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 4.0
        sobel_y = sobel_x.t().contiguous()
        lap = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]], dtype=torch.float32) / 4.0
        kernels = torch.stack([sobel_x, sobel_y, lap], dim=0).unsqueeze(1)  # [3, 1, 3, 3]
        self.register_buffer("edge_kernels", kernels, persistent=False)

    def _edge_loss_single_scale(
        self,
        p_y: torch.Tensor,
        t_y: torch.Tensor,
        w_map: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        gp = F.conv2d(F.pad(p_y, (1, 1, 1, 1), mode="reflect"), self.edge_kernels)
        gt = F.conv2d(F.pad(t_y, (1, 1, 1, 1), mode="reflect"), self.edge_kernels)
        diff = torch.sqrt((gp - gt) ** 2 + 1e-6)
        if w_map is not None:
            return (diff * w_map).mean()
        return diff.mean()

    def forward(
        self,
        pred_01: torch.Tensor,
        target_01: torch.Tensor,
        spatial_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        p_y = (pred_01.float() * self.luma_w).sum(dim=1, keepdim=True)
        t_y = (target_01.detach().float() * self.luma_w).sum(dim=1, keepdim=True)

        if spatial_weight is not None:
            w1 = F.adaptive_avg_pool2d(spatial_weight.float(), output_size=p_y.shape[-2:])
            w1 = w1 / w1.mean(dim=(2, 3), keepdim=True).clamp(min=1e-4)
        else:
            w1 = None

        loss_1x = self._edge_loss_single_scale(p_y, t_y, w1)
        if p_y.shape[-2] < 32 or p_y.shape[-1] < 32:
            return loss_1x

        p_half = F.avg_pool2d(p_y, kernel_size=2, stride=2)
        t_half = F.avg_pool2d(t_y, kernel_size=2, stride=2)
        w2 = F.avg_pool2d(w1, kernel_size=2, stride=2) if w1 is not None else None
        loss_2x = self._edge_loss_single_scale(p_half, t_half, w2)

        if p_y.shape[-2] >= 64 and p_y.shape[-1] >= 64:
            p_qtr = F.avg_pool2d(p_half, kernel_size=2, stride=2)
            t_qtr = F.avg_pool2d(t_half, kernel_size=2, stride=2)
            w4 = F.avg_pool2d(w2, kernel_size=2, stride=2) if w2 is not None else None
            loss_4x = self._edge_loss_single_scale(p_qtr, t_qtr, w4)
            return 0.55 * loss_1x + 0.30 * loss_2x + 0.15 * loss_4x
        return 0.65 * loss_1x + 0.35 * loss_2x


class HaarWaveletHighFreqLoss(nn.Module):
    """Exact 1-level 2D orthogonal Haar wavelet (`LH, HL, HH`) high-frequency Charbonnier loss.

    Supervises 1-2px horizontal, vertical, and diagonal stroke energy directly without FFT ringing.
    """

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps_sq = float(eps) * float(eps)
        lh = torch.tensor([[0.5, 0.5], [-0.5, -0.5]], dtype=torch.float32)
        hl = torch.tensor([[0.5, -0.5], [0.5, -0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        bank_1ch = torch.stack([lh, hl, hh], dim=0).unsqueeze(1)  # [3, 1, 2, 2]
        self.register_buffer("haar_hf_rgb", bank_1ch.repeat(3, 1, 1, 1), persistent=False)  # [9, 1, 2, 2]

    def forward(
        self,
        pred_01: torch.Tensor,
        target_01: torch.Tensor,
        spatial_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        p = pred_01.float()
        t = target_01.detach().float()
        pad_h = p.shape[-2] % 2
        pad_w = p.shape[-1] % 2
        if pad_h or pad_w:
            p = F.pad(p, (0, pad_w, 0, pad_h), mode="replicate")
            t = F.pad(t, (0, pad_w, 0, pad_h), mode="replicate")
        wp = F.conv2d(p, self.haar_hf_rgb, stride=2, groups=3)
        wt = F.conv2d(t, self.haar_hf_rgb, stride=2, groups=3)
        diff = torch.sqrt((wp - wt) ** 2 + self.eps_sq)
        if spatial_weight is not None:
            w_sub = F.adaptive_avg_pool2d(spatial_weight.float(), output_size=wp.shape[-2:])
            w_sub = w_sub / w_sub.mean(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            return (diff * w_sub).mean()
        return diff.mean()


# Backward-compatible symbol alias
MultiScaleFreqEdgeLoss = MultiScaleEdgeGradientLoss


class DINOv2FeatureDiscriminator(nn.Module):
    """Zero-extra-backbone-VRAM Frozen-DINOv2 Multi-Layer Feature Discriminator (S3Diff / SD-Turbo ADD style).

    Attaches lightweight Spectral-Norm 2D conv heads onto 3 multi-depth spatial patch grids extracted
    from the already-loaded frozen `SemanticEncoder` (DINOv2-with-Registers). Unlike a scratch pixel
    PatchGAN, it already understands crisp photographic realism from step 1 and is strictly masked
    to 100% clean, fully restored (`s_tgt == 0`), high-res ground-truth targets!
    """

    def __init__(self, feat_dim: int = 768, num_scales: int = 3, hidden_dim: int = 192):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.num_scales = max(1, int(num_scales))
        sn = nn.utils.spectral_norm
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    sn(nn.Conv2d(self.feat_dim, hidden_dim, kernel_size=3, stride=1, padding=1)),
                    nn.LeakyReLU(0.2, inplace=True),
                    sn(nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, stride=1, padding=1)),
                    nn.LeakyReLU(0.2, inplace=True),
                    sn(nn.Conv2d(hidden_dim // 2, 1, kernel_size=1, stride=1, padding=0)),
                )
                for _ in range(self.num_scales)
            ]
        )

    def forward(self, grids: List[torch.Tensor]) -> List[torch.Tensor]:
        outs: List[torch.Tensor] = []
        for idx, head in enumerate(self.heads):
            g = grids[min(idx, len(grids) - 1)]
            with amp_autocast_disabled(g.device):
                outs.append(head(g.float()))
        return outs

    @staticmethod
    def _combine_masks(
        target_hw: Tuple[int, int],
        detail_mask: Optional[torch.Tensor],
        clean_sample_mask: Optional[torch.Tensor],
        bsz: int,
        device: torch.device,
    ) -> torch.Tensor:
        if detail_mask is not None:
            m = detail_mask.float().clamp(0.0, 1.0)
            if m.shape[-2:] != target_hw:
                m = F.adaptive_avg_pool2d(m, output_size=target_hw)
        else:
            m = torch.ones((bsz, 1, target_hw[0], target_hw[1]), device=device, dtype=torch.float32)

        if clean_sample_mask is not None:
            cm = clean_sample_mask.to(device=device, dtype=torch.float32).view(bsz, 1, 1, 1).clamp(0.0, 1.0)
            m = m * cm
        return m

    def compute_g_loss(
        self,
        semantic_encoder: nn.Module,
        fake_01: torch.Tensor,
        detail_mask: Optional[torch.Tensor] = None,
        clean_sample_mask: Optional[torch.Tensor] = None,
        max_size: int = 252,
    ) -> torch.Tensor:
        """Generator Hinge GAN loss (`-E[D(fake)]`) gated strictly to clean fully-restored detail regions."""
        grids = semantic_encoder.extract_discriminator_grids(fake_01, max_size=max_size, enable_grad=True)
        logits_list = self.forward(grids)
        bsz = fake_01.shape[0]
        total = fake_01.new_zeros((), dtype=torch.float32)
        for logits in logits_list:
            m = self._combine_masks(logits.shape[-2:], detail_mask, clean_sample_mask, bsz, logits.device)
            m_sum = m.sum()
            has_m = (m_sum > 1e-4).to(logits.dtype)
            term = -(logits * m).sum() / m_sum.clamp(min=1.0)
            total = total + term * has_m + (logits * 0.0).mean() * (1.0 - has_m)
        return total / float(len(logits_list))

    @classmethod
    def compute_d_loss_with_module(
        cls,
        disc_module: nn.Module,
        semantic_encoder: nn.Module,
        real_01: torch.Tensor,
        fake_01_detached: torch.Tensor,
        detail_mask: Optional[torch.Tensor] = None,
        clean_sample_mask: Optional[torch.Tensor] = None,
        max_size: int = 252,
    ) -> Tuple[torch.Tensor, float, float]:
        """Single-pass DDP-safe Hinge D loss strictly on clean high-res fully-restored targets."""
        bsz = real_01.shape[0]
        cat_x = torch.cat([real_01.detach(), fake_01_detached.detach()], dim=0)
        with torch.no_grad():
            cat_grids = semantic_encoder.extract_discriminator_grids(cat_x, max_size=max_size, enable_grad=False)
        cat_logits_list = disc_module(cat_grids)

        loss_d_total = real_01.new_zeros((), dtype=torch.float32)
        real_mean_acc = 0.0
        fake_mean_acc = 0.0
        for cat_logits in cat_logits_list:
            d_real, d_fake = cat_logits.chunk(2, dim=0)
            m = cls._combine_masks(d_real.shape[-2:], detail_mask, clean_sample_mask, bsz, d_real.device)
            m_sum = m.sum()
            has_m = (m_sum > 1e-4).to(d_real.dtype)
            loss_real = (F.relu(1.0 - d_real) * m).sum() / m_sum.clamp(min=1.0)
            loss_fake = (F.relu(1.0 + d_fake) * m).sum() / m_sum.clamp(min=1.0)
            zero_touch = (d_real * 0.0 + d_fake * 0.0).mean()
            loss_d_total = loss_d_total + 0.5 * (loss_real + loss_fake) * has_m + zero_touch * (1.0 - has_m)
            if d_real.device.type != "xla":
                real_mean_acc += float(d_real.detach().mean().item())
                fake_mean_acc += float(d_fake.detach().mean().item())

        n_sc = float(len(cat_logits_list))
        return loss_d_total / n_sc, real_mean_acc / n_sc, fake_mean_acc / n_sc


# Backward-compatible symbol alias
SpectralPatchDiscriminator = DINOv2FeatureDiscriminator


class UNetPixelDiscriminatorSN(nn.Module):
    """Real-ESRGAN U-Net discriminator with spectral norm: per-pixel realism logits at full resolution."""

    def __init__(self, num_in_ch: int = 3, num_feat: int = 64, skip_connection: bool = True):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.skip_connection = skip_connection
        self.conv0 = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.conv1 = sn(nn.Conv2d(num_feat, num_feat * 2, 4, 2, 1, bias=False))
        self.conv2 = sn(nn.Conv2d(num_feat * 2, num_feat * 4, 4, 2, 1, bias=False))
        self.conv3 = sn(nn.Conv2d(num_feat * 4, num_feat * 8, 4, 2, 1, bias=False))
        self.conv4 = sn(nn.Conv2d(num_feat * 8, num_feat * 4, 3, 1, 1, bias=False))
        self.conv5 = sn(nn.Conv2d(num_feat * 4, num_feat * 2, 3, 1, 1, bias=False))
        self.conv6 = sn(nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1, bias=False))
        self.conv7 = sn(nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=False))
        self.conv8 = sn(nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=False))
        self.conv9 = nn.Conv2d(num_feat, 1, 3, 1, 1)

    def forward(self, x_01: torch.Tensor) -> torch.Tensor:
        dev_type = x_01.device.type
        if dev_type in ("cuda", "xla", "cpu"):
            try:
                ac_on = bool(torch.is_autocast_enabled(dev_type))
            except TypeError:
                ac_on = bool(torch.is_autocast_enabled())
        else:
            ac_on = bool(torch.is_autocast_enabled())
        if ac_on and dev_type == "xla":
            use_bf16 = True
        else:
            ac_dt = (
                torch.get_autocast_dtype(dev_type)
                if hasattr(torch, "get_autocast_dtype")
                else torch.get_autocast_gpu_dtype()
            )
            use_bf16 = bool(ac_on and ac_dt == torch.bfloat16)
        with torch.amp.autocast(device_type=dev_type, enabled=use_bf16, dtype=torch.bfloat16):
            x = (x_01.to(torch.bfloat16) if use_bf16 else x_01.float()) * 2.0 - 1.0
            x0 = F.leaky_relu(self.conv0(x), 0.2)
            x1 = F.leaky_relu(self.conv1(x0), 0.2)
            x2 = F.leaky_relu(self.conv2(x1), 0.2)
            x3 = F.leaky_relu(self.conv3(x2), 0.2)

            u3 = F.interpolate(x3, size=x2.shape[-2:], mode="bilinear", align_corners=False)
            x4 = F.leaky_relu(self.conv4(u3), 0.2)
            if self.skip_connection:
                x4 = x4 + x2

            u4 = F.interpolate(x4, size=x1.shape[-2:], mode="bilinear", align_corners=False)
            x5 = F.leaky_relu(self.conv5(u4), 0.2)
            if self.skip_connection:
                x5 = x5 + x1

            u5 = F.interpolate(x5, size=x0.shape[-2:], mode="bilinear", align_corners=False)
            x6 = F.leaky_relu(self.conv6(u5), 0.2)
            if self.skip_connection:
                x6 = x6 + x0

            out = F.leaky_relu(self.conv7(x6), 0.2)
            out = F.leaky_relu(self.conv8(out), 0.2)
            return self.conv9(out).float()  # [B, 1, H, W]

    def compute_g_loss(
        self,
        fake_01: torch.Tensor,
        detail_mask: Optional[torch.Tensor] = None,
        clean_sample_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Generator Hinge GAN loss (`-E[D(fake)]`) masked to clean fully-restored detail regions."""
        logits = self.forward(fake_01)
        bsz = fake_01.shape[0]
        m = DINOv2FeatureDiscriminator._combine_masks(
            logits.shape[-2:], detail_mask, clean_sample_mask, bsz, logits.device
        )
        m_sum = m.sum()
        has_m = (m_sum > 1e-4).to(logits.dtype)
        loss_val = -(logits * m).sum() / m_sum.clamp(min=1.0)
        return loss_val * has_m + (logits * 0.0).mean() * (1.0 - has_m)

    @classmethod
    def compute_d_loss_with_module(
        cls,
        disc_module: nn.Module,
        real_01: torch.Tensor,
        fake_01_detached: torch.Tensor,
        detail_mask: Optional[torch.Tensor] = None,
        clean_sample_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float, float]:
        """Single-pass DDP/XLA-safe branchless Hinge D loss at full resolution."""
        bsz = real_01.shape[0]
        cat_x = torch.cat([real_01.detach(), fake_01_detached.detach()], dim=0)
        cat_logits = disc_module(cat_x)
        d_real, d_fake = cat_logits.chunk(2, dim=0)
        m = DINOv2FeatureDiscriminator._combine_masks(
            d_real.shape[-2:], detail_mask, clean_sample_mask, bsz, d_real.device
        )
        m_sum = m.sum()
        has_m = (m_sum > 1e-4).to(d_real.dtype)
        loss_real = (F.relu(1.0 - d_real) * m).sum() / m_sum.clamp(min=1.0)
        loss_fake = (F.relu(1.0 + d_fake) * m).sum() / m_sum.clamp(min=1.0)
        zero_touch = (d_real * 0.0 + d_fake * 0.0).mean()
        loss_d = 0.5 * (loss_real + loss_fake) * has_m + zero_touch * (1.0 - has_m)
        if d_real.device.type == "xla":
            return loss_d, 0.0, 0.0
        return loss_d, float(d_real.detach().mean().item()), float(d_fake.detach().mean().item())

    @classmethod
    def compute_r1_penalty(
        cls,
        disc_module: nn.Module,
        real_01: torch.Tensor,
        clean_sample_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Lazy R1 gradient penalty `E[||grad_x D(x_real)||^2]` on clean ground-truth samples."""
        with amp_autocast_disabled(real_01.device):
            x_real = real_01.detach().float().requires_grad_(True)
            logits = disc_module(x_real).float()
            grad_real = torch.autograd.grad(
                outputs=logits.sum(),
                inputs=x_real,
                create_graph=True,
                retain_graph=True,
                only_inputs=True,
            )[0]
            r1_per_sample = grad_real.square().mean(dim=(1, 2, 3))
            if clean_sample_mask is not None:
                cm = clean_sample_mask.to(device=real_01.device, dtype=torch.float32).view(-1).clamp(0.0, 1.0)
                cm_sum = cm.sum()
                has_cm = (cm_sum > 1e-4).to(r1_per_sample.dtype)
                r1_masked = (r1_per_sample * cm).sum() / cm_sum.clamp(min=1.0)
                return r1_masked * has_cm + (r1_per_sample * 0.0).mean() * (1.0 - has_cm)
            return r1_per_sample.mean()


class ControllableRestorationLoss(nn.Module):
    """Crisp phase-aligned 2-stage objective (Charbonnier, Latent, Un-blurred VGG/True-DISTS, Edge Grad, Idle)."""

    def __init__(self, config, use_pretrained_vgg: bool = True):
        super().__init__()
        self.config = config
        self.eps = 1e-3
        use_vgg = use_pretrained_vgg and (config.GENERATOR_BACKBONE.lower() != "mock_tiny")
        self.perceptual = MultiLayerVGGPerceptual(
            layers=getattr(config, "PERCEPTUAL_LAYERS", ["relu1_2", "relu2_2", "relu3_4", "relu4_4"]),
            use_pretrained=use_vgg,
        )
        self.lpips_net = None
        if use_vgg and bool(getattr(config, "USE_REAL_LPIPS", True)):
            try:
                import lpips

                self.lpips_net = lpips.LPIPS(net="vgg", spatial=True, verbose=False).eval()
                for p in self.lpips_net.parameters():
                    p.requires_grad = False
            except Exception as exc:
                print(
                    f"[Loss] Real LPIPS unavailable ({exc}); falling back to built-in VGG perceptual.",
                    flush=True,
                )
        self.edge_grad = MultiScaleEdgeGradientLoss()
        self.freq_edge = self.edge_grad  # Backward-compatible attribute alias
        self.wavelet_hf = HaarWaveletHighFreqLoss()

        b1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32) / 16.0
        b2d = (b1d[:, None] * b1d[None, :]).view(1, 1, 5, 5).repeat(3, 1, 1, 1)
        self.register_buffer("gauss5_kernel", b2d, persistent=False)

    def _gaussian_blur5(self, rgb: torch.Tensor) -> torch.Tensor:
        padded = F.pad(rgb, (2, 2, 2, 2), mode="reflect")
        return F.conv2d(padded, self.gauss5_kernel, groups=3)

    def _lowpass_2x(self, rgb_01: torch.Tensor) -> torch.Tensor:
        """Anti-aliased 2x low-pass structural anchor (locks exact shapes & colors while freeing 1px detail)."""
        return self._gaussian_blur5(rgb_01.float())[:, :, ::2, ::2]

    @staticmethod
    def _build_spatial_focus_weight(action_map: torch.Tensor) -> torch.Tensor:
        max_act = action_map.float().abs().amax(dim=1, keepdim=True)
        raw_w = 0.75 + 0.75 * max_act
        return (raw_w / raw_w.mean(dim=(2, 3), keepdim=True).clamp(min=1e-4)).detach()

    def charbonnier_loss(
        self, pred: torch.Tensor, target: torch.Tensor, spatial_weight: torch.Tensor
    ) -> torch.Tensor:
        diff_sq = (pred.float() - target.float()) ** 2
        charb = torch.sqrt(diff_sq + self.eps * self.eps)
        return (charb * spatial_weight).mean()

    @staticmethod
    def latent_reconstruction_loss(
        hat_z_0: torch.Tensor,
        z_tgt: torch.Tensor,
        spatial_weight: Optional[torch.Tensor] = None,
        lowpass_only: bool = False,
    ) -> torch.Tensor:
        zp = hat_z_0.float()
        zt = z_tgt.float().detach()
        if lowpass_only and zp.shape[-2] >= 4 and zp.shape[-1] >= 4:
            zp = F.avg_pool2d(zp, kernel_size=2, stride=2)
            zt = F.avg_pool2d(zt, kernel_size=2, stride=2)
        charb = torch.sqrt((zp - zt) ** 2 + 1e-6)
        if spatial_weight is not None:
            w_z = F.adaptive_avg_pool2d(spatial_weight.float(), output_size=zp.shape[-2:])
            w_z = w_z / w_z.mean(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            return (charb * w_z).mean()
        return charb.mean()

    @staticmethod
    def idle_preservation_loss(
        pred_01: torch.Tensor,
        src_01: torch.Tensor,
        action_map: torch.Tensor,
    ) -> torch.Tensor:
        """Strictly preserve regions where all control sliders are inactive (zero action)."""
        p_f, s_f, a_f = pred_01.float(), src_01.float(), action_map.float()
        max_abs_act = a_f.abs().amax(dim=1, keepdim=True)
        idle_mask = (1.0 - (max_abs_act / 0.12).clamp(0.0, 1.0)).square()
        return ((p_f - s_f).abs() * idle_mask).mean()

    def lpips_loss(
        self,
        pred_01: torch.Tensor,
        target_01: torch.Tensor,
        spatial_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Real VGG-LPIPS spatial distance (falls back to built-in VGG perceptual when unavailable)."""
        if self.lpips_net is None:
            return self.perceptual(pred_01, target_01, spatial_weight=spatial_weight, use_dists_texture=False)
        # Match active AMP dtype (BF16 on A100/L4/G4/TPU, FP16 on T4) without switching dtypes mid-step
        dev_type = pred_01.device.type
        use_half = bool(getattr(self.config, "LPIPS_FP16", True)) and dev_type in ("cuda", "xla")
        if dev_type == "xla":
            ac_dt = torch.bfloat16
        else:
            ac_on = torch.is_autocast_enabled(dev_type) if dev_type in ("cuda", "xla", "cpu") else torch.is_autocast_enabled()
            ac_dt = (
                torch.get_autocast_dtype(dev_type)
                if (ac_on and hasattr(torch, "get_autocast_dtype"))
                else (torch.bfloat16 if (dev_type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16)
            )
        with amp_autocast(pred_01.device, enabled=use_half, dtype=ac_dt):
            d_map = self.lpips_net(pred_01.float() * 2.0 - 1.0, target_01.detach().float() * 2.0 - 1.0).float()
            if spatial_weight is not None:
                w = F.interpolate(spatial_weight.float(), size=d_map.shape[-2:], mode="bilinear", align_corners=False)
                w = w / w.mean(dim=(2, 3), keepdim=True).clamp(min=1e-4)
                return (d_map * w).mean()
            return d_map.mean()

    def _forward_joint(
        self,
        pred_01: torch.Tensor,
        target_01: torch.Tensor,
        action_map: torch.Tensor,
        src_01: Optional[torch.Tensor] = None,
        hat_z_0: Optional[torch.Tensor] = None,
        hat_z_1: Optional[torch.Tensor] = None,
        z_tgt: Optional[torch.Tensor] = None,
        restorer_model: Optional[nn.Module] = None,
        run_csd: bool = True,
        detail_scale: float = 0.0,
        sync_metrics: bool = True,
    ) -> Tuple[torch.Tensor, Dict]:
        d = min(1.0, max(0.0, float(detail_scale)))

        def _mix(fid_key: str, det_key: str, fid_def: float, det_def: float) -> float:
            return (1.0 - d) * float(getattr(self.config, fid_key, fid_def)) + d * float(
                getattr(self.config, det_key, det_def)
            )

        spatial_w = self._build_spatial_focus_weight(action_map)
        l1_full = self.charbonnier_loss(pred_01, target_01, spatial_w)
        fid_l1_w = float(getattr(self.config, "JOINT_FID_L1_WEIGHT", 1.0))

        # Active in BOTH phased Phase B and joint/finetune modes whenever JOINT_DET_L1_LOWPASS=True!
        if (
            bool(getattr(self.config, "JOINT_DET_L1_LOWPASS", True))
            and d > 0.0
            and pred_01.shape[-2] >= 16
            and pred_01.shape[-1] >= 16
        ):
            pred_lp = self._lowpass_2x(pred_01)
            tgt_lp = self._lowpass_2x(target_01)
            w_lp = F.adaptive_avg_pool2d(spatial_w, output_size=pred_lp.shape[-2:])
            w_lp = w_lp / w_lp.mean(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            l1_lp = self.charbonnier_loss(pred_lp, tgt_lp, w_lp)
            det_lp_w = float(getattr(self.config, "JOINT_DET_LP_L1_WEIGHT", 0.40))
            det_full_w = float(
                getattr(self.config, "JOINT_DET_FULL_L1_WEIGHT", 0.0 if getattr(self.config, "FINETUNE_DETAIL", False) else 0.12)
            )
            det_l1_term = det_lp_w * l1_lp + det_full_w * l1_full
            l1_term = (1.0 - d) * (fid_l1_w * l1_full) + d * det_l1_term
            loss_l1 = (1.0 - d) * l1_full + d * (det_l1_term / max(1e-6, det_lp_w + det_full_w))
        else:
            w_l1 = _mix("JOINT_FID_L1_WEIGHT", "JOINT_DET_L1_WEIGHT", 1.0, 0.5)
            loss_l1 = l1_full
            l1_term = w_l1 * loss_l1

        if hat_z_0 is not None and z_tgt is not None:
            loss_lat_full = self.latent_reconstruction_loss(
                hat_z_0, z_tgt, spatial_weight=spatial_w, lowpass_only=False
            )
            if (
                d <= 1e-4
                and hat_z_1 is not None
                and hat_z_1 is not hat_z_0
                and hat_z_1.requires_grad
            ):
                loss_z1 = self.latent_reconstruction_loss(
                    hat_z_1, z_tgt, spatial_weight=spatial_w, lowpass_only=False
                )
                loss_lat_full = 0.35 * loss_z1 + 0.65 * loss_lat_full
            loss_lat_lp = self.latent_reconstruction_loss(
                hat_z_0, z_tgt, spatial_weight=spatial_w, lowpass_only=True
            )
            loss_latent = (1.0 - d) * loss_lat_full + d * loss_lat_lp
        else:
            loss_latent = pred_01.new_zeros((), dtype=torch.float32)
        w_lat = _mix("JOINT_FID_LATENT_WEIGHT", "JOINT_DET_LATENT_WEIGHT", 0.20, 0.08)

        loss_preserve = (
            self.idle_preservation_loss(pred_01, src_01, action_map)
            if src_01 is not None
            else pred_01.new_zeros((), dtype=torch.float32)
        )
        w_pres = float(getattr(self.config, "LOSS_PRESERVE_WEIGHT", 0.50))

        use_cov_dists = bool(getattr(self.config, "JOINT_USE_COVARIANCE_DISTS", True))
        det_perc_key = "JOINT_DET_DISTS_WEIGHT" if use_cov_dists else "JOINT_DET_LPIPS_WEIGHT"
        w_perc = _mix("JOINT_FID_LPIPS_WEIGHT", det_perc_key, 0.25, 0.65)
        if w_perc > 0.0:
            if use_cov_dists:
                loss_perc = self.perceptual(
                    pred_01,
                    target_01,
                    spatial_weight=spatial_w,
                    use_dists_texture=(d > 0.05),
                )
            else:
                loss_perc = self.lpips_loss(pred_01, target_01, spatial_weight=spatial_w)
        else:
            loss_perc = pred_01.new_zeros((), dtype=torch.float32)

        w_edge = _mix("JOINT_FID_EDGE_WEIGHT", "JOINT_DET_EDGE_WEIGHT", 0.30, 0.30)
        loss_edge = (
            self.edge_grad(pred_01, target_01, spatial_weight=spatial_w)
            if w_edge > 0.0
            else pred_01.new_zeros((), dtype=torch.float32)
        )

        w_wav = _mix("JOINT_FID_WAVELET_WEIGHT", "JOINT_DET_WAVELET_WEIGHT", 0.15, 0.05)
        loss_wav = (
            self.wavelet_hf(pred_01, target_01, spatial_weight=spatial_w)
            if w_wav > 0.0
            else pred_01.new_zeros((), dtype=torch.float32)
        )

        total = (
            l1_term
            + w_lat * loss_latent
            + w_pres * loss_preserve
            + w_perc * loss_perc
            + w_edge * loss_edge
            + w_wav * loss_wav
        )

        loss_csd = pred_01.new_zeros((), dtype=torch.float32)
        csd_w = float(getattr(self.config, "LOSS_CSD_WEIGHT", 0.0))
        if (
            run_csd
            and d >= 0.25
            and csd_w > 0.0
            and restorer_model is not None
            and hat_z_0 is not None
            and z_tgt is not None
        ):
            loss_csd = restorer_model.compute_target_anchored_csd_loss(hat_z_0, z_tgt, action_map)
            total = total + (csd_w * d) * loss_csd

        if not sync_metrics:
            metrics = {
                "l1": loss_l1.detach().float(),
                "lat": loss_latent.detach().float(),
                "perc": loss_perc.detach().float(),
                "edge": loss_edge.detach().float(),
                "wav": loss_wav.detach().float(),
                "freq": loss_edge.detach().float(),
                "pres": loss_preserve.detach().float(),
                "csd": loss_csd.detach().float(),
                "d": float(d),
                "total": total.detach().float(),
            }
            return total, metrics

        m_vals = torch.stack(
            [
                loss_l1.detach().float(),
                loss_latent.detach().float(),
                loss_perc.detach().float(),
                loss_edge.detach().float(),
                loss_wav.detach().float(),
                loss_preserve.detach().float(),
                loss_csd.detach().float(),
                total.detach().float(),
            ]
        ).tolist()
        metrics = {
            "l1": float(m_vals[0]),
            "lat": float(m_vals[1]),
            "perc": float(m_vals[2]),
            "edge": float(m_vals[3]),
            "wav": float(m_vals[4]),
            "freq": float(m_vals[3]),
            "pres": float(m_vals[5]),
            "csd": float(m_vals[6]),
            "d": d,
            "total": float(m_vals[7]),
        }
        return total, metrics

    def forward(
        self,
        pred_01: torch.Tensor,
        target_01: torch.Tensor,
        action_map: torch.Tensor,
        stage: str = "pixel_stage",
        src_01: Optional[torch.Tensor] = None,
        hat_z_0: Optional[torch.Tensor] = None,
        hat_z_1: Optional[torch.Tensor] = None,
        z_tgt: Optional[torch.Tensor] = None,
        restorer_model: Optional[nn.Module] = None,
        run_csd: bool = True,
        detail_scale: float = 0.0,
        sync_metrics: bool = True,
    ) -> Tuple[torch.Tensor, Dict]:
        stage = stage.lower()
        if stage == "joint":
            return self._forward_joint(
                pred_01,
                target_01,
                action_map,
                src_01=src_01,
                hat_z_0=hat_z_0,
                hat_z_1=hat_z_1,
                z_tgt=z_tgt,
                restorer_model=restorer_model,
                run_csd=run_csd,
                detail_scale=float(detail_scale),
                sync_metrics=sync_metrics,
            )
        is_detail_stage = stage == "semantic_stage"
        spatial_w = self._build_spatial_focus_weight(action_map)

        if is_detail_stage and pred_01.shape[-2] >= 16 and pred_01.shape[-1] >= 16:
            pred_lp2 = self._lowpass_2x(pred_01)
            tgt_lp2 = self._lowpass_2x(target_01)
            w_lp2 = F.adaptive_avg_pool2d(spatial_w, output_size=pred_lp2.shape[-2:])
            w_lp2 = w_lp2 / w_lp2.mean(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            loss_l1_lp = self.charbonnier_loss(pred_lp2, tgt_lp2, w_lp2)
            full_w = float(getattr(self.config, "LOSS_SEMANTIC_STAGE_FULL_L1_WEIGHT", 0.20))
            lp_w = float(getattr(self.config, "LOSS_SEMANTIC_STAGE_LP_L1_WEIGHT", 0.35))
            if full_w > 0.0:
                loss_l1_full = self.charbonnier_loss(pred_01, target_01, spatial_w)
                l1_term = lp_w * loss_l1_lp + full_w * loss_l1_full
                loss_l1 = l1_term / max(1e-6, lp_w + full_w)
            else:
                l1_term = lp_w * loss_l1_lp
                loss_l1 = loss_l1_lp
        else:
            loss_l1 = self.charbonnier_loss(pred_01, target_01, spatial_w)
            l1_term = float(self.config.LOSS_L1_WEIGHT) * loss_l1

        if hat_z_0 is not None and z_tgt is not None:
            loss_z0 = self.latent_reconstruction_loss(
                hat_z_0, z_tgt, spatial_weight=spatial_w, lowpass_only=is_detail_stage
            )
            if (
                not is_detail_stage
                and hat_z_1 is not None
                and hat_z_1 is not hat_z_0
                and hat_z_1.requires_grad
            ):
                loss_z1 = self.latent_reconstruction_loss(
                    hat_z_1, z_tgt, spatial_weight=spatial_w, lowpass_only=False
                )
                loss_latent = 0.35 * loss_z1 + 0.65 * loss_z0
            else:
                loss_latent = loss_z0
        else:
            loss_latent = pred_01.new_zeros((), dtype=torch.float32)

        loss_preserve = (
            self.idle_preservation_loss(pred_01, src_01, action_map)
            if src_01 is not None
            else pred_01.new_zeros((), dtype=torch.float32)
        )

        lat_weight = (
            float(getattr(self.config, "LOSS_SEMANTIC_STAGE_LATENT_LP_WEIGHT", 0.10))
            if is_detail_stage
            else float(getattr(self.config, "LOSS_LATENT_WEIGHT", 0.25))
        )
        preserve_weight = float(getattr(self.config, "LOSS_PRESERVE_WEIGHT", 0.50))
        perc_w = (
            float(getattr(self.config, "LOSS_PIXEL_STAGE_PERCEPTUAL_WEIGHT", 0.35))
            if stage == "pixel_stage"
            else float(self.config.LOSS_PERCEPTUAL_WEIGHT)
        )
        edge_w = (
            float(getattr(self.config, "LOSS_PIXEL_STAGE_EDGE_WEIGHT", 0.25))
            if stage == "pixel_stage"
            else float(getattr(self.config, "LOSS_EDGE_GRAD_WEIGHT", getattr(self.config, "LOSS_FREQ_EDGE_WEIGHT", 0.35)))
        )

        total = l1_term + lat_weight * loss_latent + preserve_weight * loss_preserve

        loss_perc = pred_01.new_zeros((), dtype=torch.float32)
        if perc_w > 0.0:
            use_dists = stage in ("semantic_stage", "joint")
            loss_perc = self.perceptual(
                pred_01,
                target_01,
                spatial_weight=spatial_w,
                use_dists_texture=use_dists,
            )
            total = total + perc_w * loss_perc

        loss_edge = pred_01.new_zeros((), dtype=torch.float32)
        if edge_w > 0.0:
            loss_edge = self.edge_grad(pred_01, target_01, spatial_weight=spatial_w)
            total = total + edge_w * loss_edge

        wav_w = (
            float(getattr(self.config, "LOSS_WAVELET_HF_WEIGHT", 0.15))
            if stage == "pixel_stage"
            else float(getattr(self.config, "JOINT_DET_WAVELET_WEIGHT", 0.05))
        )
        loss_wav = pred_01.new_zeros((), dtype=torch.float32)
        if wav_w > 0.0:
            loss_wav = self.wavelet_hf(pred_01, target_01, spatial_weight=spatial_w)
            total = total + wav_w * loss_wav

        loss_csd = pred_01.new_zeros((), dtype=torch.float32)
        csd_w = float(getattr(self.config, "LOSS_CSD_WEIGHT", 0.0))
        if (
            run_csd
            and stage in ("semantic_stage", "joint")
            and csd_w > 0.0
            and restorer_model is not None
            and hat_z_0 is not None
            and z_tgt is not None
        ):
            loss_csd = restorer_model.compute_target_anchored_csd_loss(hat_z_0, z_tgt, action_map)
            total = total + csd_w * loss_csd

        if not sync_metrics:
            metrics = {
                "l1": loss_l1.detach().float(),
                "lat": loss_latent.detach().float(),
                "perc": loss_perc.detach().float(),
                "edge": loss_edge.detach().float(),
                "wav": loss_wav.detach().float(),
                "freq": loss_edge.detach().float(),
                "pres": loss_preserve.detach().float(),
                "csd": loss_csd.detach().float(),
                "total": total.detach().float(),
            }
            return total, metrics

        m_vals = torch.stack(
            [
                loss_l1.detach().float(),
                loss_latent.detach().float(),
                loss_perc.detach().float(),
                loss_edge.detach().float(),
                loss_wav.detach().float(),
                loss_preserve.detach().float(),
                loss_csd.detach().float(),
                total.detach().float(),
            ]
        ).tolist()
        metrics = {
            "l1": float(m_vals[0]),
            "lat": float(m_vals[1]),
            "perc": float(m_vals[2]),
            "edge": float(m_vals[3]),
            "wav": float(m_vals[4]),
            "freq": float(m_vals[3]),
            "pres": float(m_vals[5]),
            "csd": float(m_vals[6]),
            "total": float(m_vals[7]),
        }
        return total, metrics
