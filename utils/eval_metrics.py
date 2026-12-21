"""Comprehensive Image Restoration Evaluation Metrics & Image Characteristic Descriptors.

Provides:
1. Always-available NumPy/OpenCV full-reference & signal metrics (no PyTorch required):
   - PSNR-RGB & BasicSR/MATLAB-convention PSNR-Y (BT.601 Y-channel)
   - SSIM-RGB & SSIM-Y (11x11 sigma=1.5 Gaussian window)
   - MAE, Max |diff|, Laplacian RMS sharpness, Tenengrad, Sobel Edge-Grad L1
   - CIE76 LAB perceptual Color Delta-E
   - Immerkaer (1996) MAD Laplacian noise sigma estimator
   - Input image characteristic descriptors & stratification buckets (blur, noise, lighting, texture)
   - Masked foreground/background orthogonality & leakage metrics
2. `MetricSuite`: Optional PyTorch LPIPS (VGG), `pyiqa` DISTS / MUSIQ / CLIPIQA / MANIQA / NIQE / BRISQUE,
   with graceful CPU fallback on OOM and clean fallback to repo `MultiLayerVGGPerceptual` (`vgg_dists`).
"""

from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np


def _crop_border_2d_or_3d(arr: np.ndarray, crop_border: int) -> np.ndarray:
    b = int(crop_border or 0)
    if b <= 0:
        return arr
    if arr.shape[0] <= 2 * b or arr.shape[1] <= 2 * b:
        return arr
    return arr[b:-b, b:-b]


def rgb_to_y_bt601(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB [H, W, 3] to BT.601 Y channel in [16, 235] (BasicSR / MATLAB convention)."""
    rgb_f = rgb_u8.astype(np.float32)
    y = 16.0 + (
        65.481 * rgb_f[:, :, 0]
        + 128.553 * rgb_f[:, :, 1]
        + 24.966 * rgb_f[:, :, 2]
    ) / 255.0
    return y.astype(np.float32)


def compute_psnr_rgb(pred_u8: np.ndarray, ref_u8: np.ndarray, crop_border: int = 0) -> float:
    """Compute RGB PSNR (dB) between uint8 RGB images (returns 99.99 dB on exact match)."""
    p = _crop_border_2d_or_3d(pred_u8, crop_border).astype(np.float32)
    r = _crop_border_2d_or_3d(ref_u8, crop_border).astype(np.float32)
    mse = float(np.mean((p - r) ** 2))
    if mse <= 1e-10:
        return 99.99
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def compute_psnr_y(pred_u8: np.ndarray, ref_u8: np.ndarray, crop_border: int = 0) -> float:
    """Compute Y-channel PSNR (dB, BasicSR/MATLAB convention with max=255.0)."""
    py = _crop_border_2d_or_3d(rgb_to_y_bt601(pred_u8), crop_border)
    ry = _crop_border_2d_or_3d(rgb_to_y_bt601(ref_u8), crop_border)
    mse = float(np.mean((py - ry) ** 2))
    if mse <= 1e-10:
        return 99.99
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def _ssim_float_array(x: np.ndarray, y: np.ndarray) -> float:
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
    sig_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
    sig_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-8)))


def compute_ssim_rgb(pred_u8: np.ndarray, ref_u8: np.ndarray, crop_border: int = 0) -> float:
    """Standard 11x11 sigma=1.5 Gaussian-windowed RGB SSIM."""
    p = _crop_border_2d_or_3d(pred_u8, crop_border).astype(np.float32)
    r = _crop_border_2d_or_3d(ref_u8, crop_border).astype(np.float32)
    return _ssim_float_array(p, r)


def compute_ssim_y(pred_u8: np.ndarray, ref_u8: np.ndarray, crop_border: int = 0) -> float:
    """Standard 11x11 sigma=1.5 Gaussian-windowed Y-channel SSIM."""
    py = _crop_border_2d_or_3d(rgb_to_y_bt601(pred_u8), crop_border)
    ry = _crop_border_2d_or_3d(rgb_to_y_bt601(ref_u8), crop_border)
    return _ssim_float_array(py, ry)


def compute_mae_u8(pred_u8: np.ndarray, ref_u8: np.ndarray) -> float:
    """Mean absolute pixel difference on [0, 255] scale."""
    return float(np.mean(np.abs(pred_u8.astype(np.float32) - ref_u8.astype(np.float32))))


def compute_max_abs_diff_u8(pred_u8: np.ndarray, ref_u8: np.ndarray) -> float:
    """Maximum absolute pixel difference on [0, 255] scale."""
    return float(np.max(np.abs(pred_u8.astype(np.float32) - ref_u8.astype(np.float32))))


def compute_laplacian_sharpness(rgb_u8: np.ndarray) -> float:
    """RMS 3x3 Laplacian response on grayscale luminance."""
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return float(np.sqrt(np.mean(lap * lap)))


def compute_tenengrad(rgb_u8: np.ndarray) -> float:
    """RMS Sobel gradient magnitude on grayscale luminance."""
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.sqrt(np.mean(gx * gx + gy * gy)))


def compute_edge_grad_l1(pred_u8: np.ndarray, ref_u8: np.ndarray) -> float:
    """Normalized Sobel X/Y edge gradient L1 error on [0, 1] luminance."""
    pg = cv2.cvtColor(pred_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    rg = cv2.cvtColor(ref_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    pgx = cv2.Sobel(pg, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    pgy = cv2.Sobel(pg, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    rgx = cv2.Sobel(rg, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    rgy = cv2.Sobel(rg, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    return float(0.5 * (np.mean(np.abs(pgx - rgx)) + np.mean(np.abs(pgy - rgy))))


def compute_color_delta_e(pred_u8: np.ndarray, ref_u8: np.ndarray) -> float:
    """Mean CIE76 Delta-E perceptual color difference in true L*[0..100], a*, b* units."""
    p_lab = cv2.cvtColor(pred_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(ref_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    dl = (p_lab[:, :, 0] - r_lab[:, :, 0]) * (100.0 / 255.0)
    da = p_lab[:, :, 1] - r_lab[:, :, 1]
    db = p_lab[:, :, 2] - r_lab[:, :, 2]
    return float(np.mean(np.sqrt(dl * dl + da * da + db * db)))


def estimate_noise_sigma_mad(rgb_u8: np.ndarray) -> float:
    """Fast Immerkaer (1996) 3x3 Laplacian MAD noise std estimator (0-255 scale)."""
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    kernel = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float32)
    resp = cv2.filter2D(gray, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT)
    if resp.shape[0] > 4 and resp.shape[1] > 4:
        resp = resp[2:-2, 2:-2]
    mad = float(np.median(np.abs(resp)))
    # Scale factor: sqrt(pi / 2) / 6 for standard Immerkaer mean-abs; for MAD, / (6 * 0.67449)
    sigma = mad / (6.0 * 0.67448975)
    return float(max(0.0, sigma))


def compute_image_characteristics(rgb_u8: np.ndarray) -> Dict[str, Any]:
    """Compute numeric image descriptors & stratification buckets for image-dependent sweet spots."""
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    in_sharpness = compute_laplacian_sharpness(rgb_u8)
    in_tenengrad = compute_tenengrad(rgb_u8)
    in_noise_est = estimate_noise_sigma_mad(rgb_u8)
    in_luma_mean = float(np.mean(gray))
    in_contrast_std = float(np.std(gray))

    # Edge density via Sobel magnitude threshold (robust across resolutions)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    in_edge_density = float(np.mean(gmag > 45.0))

    # Hasler & Susstrunk (2003) colorfulness metric
    rgb_f = rgb_u8.astype(np.float32)
    rg = rgb_f[:, :, 0] - rgb_f[:, :, 1]
    yb = 0.5 * (rgb_f[:, :, 0] + rgb_f[:, :, 1]) - rgb_f[:, :, 2]
    std_root = np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2)
    mean_root = np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    in_colorfulness = float(std_root + 0.3 * mean_root)

    if in_sharpness < 8.0:
        blur_bucket = "very_blurry"
    elif in_sharpness < 18.0:
        blur_bucket = "soft"
    else:
        blur_bucket = "sharp"

    noise_bucket = "noisy" if in_noise_est >= 6.0 else "clean_sensor"

    if in_luma_mean < 75.0:
        lighting_bucket = "dark"
    elif in_luma_mean > 185.0:
        lighting_bucket = "bright"
    else:
        lighting_bucket = "normal"

    if in_edge_density >= 0.18:
        texture_bucket = "high_texture"
    elif in_edge_density >= 0.08:
        texture_bucket = "moderate_texture"
    else:
        texture_bucket = "smooth"

    return {
        "in_sharpness": round(in_sharpness, 4),
        "in_tenengrad": round(in_tenengrad, 4),
        "in_noise_est": round(in_noise_est, 4),
        "in_luma_mean": round(in_luma_mean, 4),
        "in_contrast_std": round(in_contrast_std, 4),
        "in_edge_density": round(in_edge_density, 5),
        "in_colorfulness": round(in_colorfulness, 4),
        "blur_bucket": blur_bucket,
        "noise_bucket": noise_bucket,
        "lighting_bucket": lighting_bucket,
        "texture_bucket": texture_bucket,
    }


def compute_masked_metrics(
    pred_u8: np.ndarray,
    ref_u8: np.ndarray,
    src_u8: np.ndarray,
    mask_2d: np.ndarray,
) -> Dict[str, float]:
    """Evaluate foreground restoration quality (mask>=0.90) & background zero-leakage (mask<=0.05)."""
    m = np.asarray(mask_2d, dtype=np.float32)
    if m.shape[:2] != pred_u8.shape[:2]:
        m = cv2.resize(m, (pred_u8.shape[1], pred_u8.shape[0]), interpolation=cv2.INTER_LINEAR)

    fg = m >= 0.90
    bg = m <= 0.05

    p = pred_u8.astype(np.float32)
    r = ref_u8.astype(np.float32)
    s = src_u8.astype(np.float32)

    out: Dict[str, float] = {
        "fg_area_frac": float(np.mean(m >= 0.50)),
    }

    if np.any(fg):
        fg_diff_pred = p[fg] - r[fg]
        fg_diff_src = s[fg] - r[fg]
        fg_mse_pred = float(np.mean(fg_diff_pred ** 2))
        fg_mse_src = float(np.mean(fg_diff_src ** 2))
        fg_psnr = 99.99 if fg_mse_pred <= 1e-10 else float(10.0 * np.log10((255.0 * 255.0) / fg_mse_pred))
        fg_src_psnr = 99.99 if fg_mse_src <= 1e-10 else float(10.0 * np.log10((255.0 * 255.0) / fg_mse_src))
        out["fg_psnr_rgb"] = fg_psnr
        out["fg_psnr_gain_db"] = fg_psnr - fg_src_psnr
        out["fg_mae_u8"] = float(np.mean(np.abs(fg_diff_pred)))
    else:
        out["fg_psnr_rgb"] = float("nan")
        out["fg_psnr_gain_db"] = float("nan")
        out["fg_mae_u8"] = float("nan")

    if np.any(bg):
        bg_abs = np.abs(p[bg] - s[bg])
        bg_mse = float(np.mean((p[bg] - s[bg]) ** 2))
        out["bg_leakage_mean_u8"] = float(np.mean(bg_abs))
        out["bg_leakage_max_u8"] = float(np.max(bg_abs))
        out["bg_psnr_db"] = 99.99 if bg_mse <= 1e-10 else float(10.0 * np.log10((255.0 * 255.0) / bg_mse))
    else:
        out["bg_leakage_mean_u8"] = 0.0
        out["bg_leakage_max_u8"] = 0.0
        out["bg_psnr_db"] = 99.99

    return out


class MetricSuite:
    """Unified FR + Perceptual + optional NR-IQA evaluator with graceful fallbacks."""

    def __init__(
        self,
        device: str = "cuda",
        use_lpips: bool = True,
        use_dists: bool = True,
        nr_metrics: Sequence[str] = ("musiq", "clipiqa", "niqe"),
        allow_pyiqa: bool = True,
        mock_mode: bool = False,
        verbose: bool = True,
    ):
        self.mock_mode = bool(mock_mode)
        self.verbose = bool(verbose)
        self._torch = None
        self.device = None
        self.lpips_net = None
        self.dists_net = None
        self.dists_key: Optional[str] = None
        self.nr_models: Dict[str, Any] = {}
        self.nr_devices: Dict[str, str] = {}
        self.available_perceptual: Tuple[str, ...] = ()
        self.available_nr: Tuple[str, ...] = ()

        if self.mock_mode:
            return

        try:
            import torch

            self._torch = torch
        except ImportError:
            if self.verbose:
                print("[Metrics] PyTorch unavailable; running NumPy/OpenCV metrics only.", flush=True)
            return

        req_dev = str(device or "auto")
        try:
            from utils.xla_utils import resolve_accelerator_device

            self.device = resolve_accelerator_device(req_dev)
        except Exception:
            if req_dev.startswith("cuda") and not self._torch.cuda.is_available():
                req_dev = "cpu"
            self.device = self._torch.device(req_dev)

        # 1. Real VGG-LPIPS
        if use_lpips:
            try:
                import lpips

                self.lpips_net = lpips.LPIPS(net="vgg", verbose=False).to(self.device).eval()
                for p in self.lpips_net.parameters():
                    p.requires_grad = False
            except Exception as exc:
                if self.verbose:
                    print(f"[Metrics] LPIPS unavailable ({exc}); skipping lpips.", flush=True)

        # 2. pyiqa (DISTS + NR-IQA)
        pyiqa_mod = None
        if allow_pyiqa and (use_dists or nr_metrics):
            try:
                import pyiqa

                pyiqa_mod = pyiqa
            except Exception:
                if self.verbose and nr_metrics:
                    print(
                        "[Metrics] Optional `pyiqa` not installed — skipping MUSIQ/CLIPIQA/NIQE "
                        "(install on Kaggle with: `pip install -q pyiqa`).",
                        flush=True,
                    )

        # Choose safe device for pyiqa models (avoid crowding T4 VRAM if <3GB free; keep CPU on XLA TPU)
        pyiqa_dev = "cpu" if self.device.type == "xla" else str(self.device)
        if pyiqa_dev.startswith("cuda"):
            try:
                free_bytes, _total_bytes = self._torch.cuda.mem_get_info(self.device)
                if free_bytes < 3 * (1024 ** 3):
                    pyiqa_dev = "cpu"
            except Exception:
                pass

        if use_dists:
            if pyiqa_mod is not None:
                try:
                    self.dists_net = pyiqa_mod.create_metric("dists", device=pyiqa_dev)
                    self.dists_key = "dists"
                except Exception as exc:
                    if self.verbose:
                        print(f"[Metrics] pyiqa DISTS failed ({exc}); falling back to repo VGG-DISTS.", flush=True)
            if self.dists_net is None:
                try:
                    from losses.controllable_losses import MultiLayerVGGPerceptual

                    self.dists_net = MultiLayerVGGPerceptual(use_pretrained=True).to(self.device).eval()
                    self.dists_key = "vgg_dists"
                except Exception as exc:
                    if self.verbose:
                        print(f"[Metrics] Fallback VGG-DISTS unavailable ({exc}); skipping.", flush=True)

        if pyiqa_mod is not None and nr_metrics:
            for raw_name in nr_metrics:
                name = str(raw_name).strip().lower()
                if not name or name == "none":
                    continue
                try:
                    self.nr_models[name] = pyiqa_mod.create_metric(name, device=pyiqa_dev)
                    self.nr_devices[name] = pyiqa_dev
                except Exception as exc:
                    if self.verbose:
                        print(f"[Metrics] pyiqa metric '{name}' unavailable ({exc}); skipping.", flush=True)

        perc_list = []
        if self.lpips_net is not None:
            perc_list.append("lpips")
        if self.dists_key is not None:
            perc_list.append(self.dists_key)
        self.available_perceptual = tuple(perc_list)
        self.available_nr = tuple(sorted(self.nr_models.keys()))

        if self.verbose:
            print(
                f"[Metrics] Active perceptual={list(self.available_perceptual)} | "
                f"NR-IQA={list(self.available_nr)} (pyiqa_dev={pyiqa_dev})",
                flush=True,
            )

    def _to_tensor_01(self, rgb_u8: np.ndarray, dev_str: str):
        arr = np.ascontiguousarray(rgb_u8).astype(np.float32) / 255.0
        t = self._torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return t.to(dev_str)

    def _run_pyiqa_safe(self, name: str, model, *u8_imgs: np.ndarray) -> Optional[float]:
        torch = self._torch
        if torch is None or model is None:
            return None
        dev_str = self.nr_devices.get(name, str(self.device))
        try:
            with torch.no_grad():
                tensors = [self._to_tensor_01(im, dev_str) for im in u8_imgs]
                val = model(*tensors)
                return float(val.mean().item()) if hasattr(val, "mean") else float(val)
        except Exception as exc:
            if "out of memory" in str(exc).lower() and dev_str.startswith("cuda"):
                try:
                    torch.cuda.empty_cache()
                    model = model.to("cpu")
                    if name in self.nr_models:
                        self.nr_models[name] = model
                        self.nr_devices[name] = "cpu"
                    with torch.no_grad():
                        tensors = [self._to_tensor_01(im, "cpu") for im in u8_imgs]
                        val = model(*tensors)
                        return float(val.mean().item()) if hasattr(val, "mean") else float(val)
                except Exception:
                    return None
            return None

    def evaluate_pair(
        self,
        pred_u8: np.ndarray,
        ref_u8: np.ndarray,
        src_u8: Optional[np.ndarray] = None,
        crop_border: int = 0,
        compute_nr: bool = False,
    ) -> Dict[str, float]:
        """Compute full-reference, perceptual, sharpness, color, and optional NR metrics."""
        if pred_u8.shape[:2] != ref_u8.shape[:2]:
            pred_u8 = cv2.resize(pred_u8, (ref_u8.shape[1], ref_u8.shape[0]), interpolation=cv2.INTER_LINEAR)

        pred_sharp = compute_laplacian_sharpness(pred_u8)
        ref_sharp = max(1e-4, compute_laplacian_sharpness(ref_u8))

        out: Dict[str, float] = {
            "psnr_rgb": compute_psnr_rgb(pred_u8, ref_u8, crop_border=crop_border),
            "psnr_y": compute_psnr_y(pred_u8, ref_u8, crop_border=crop_border),
            "ssim_rgb": compute_ssim_rgb(pred_u8, ref_u8, crop_border=crop_border),
            "ssim_y": compute_ssim_y(pred_u8, ref_u8, crop_border=crop_border),
            "mae_u8": compute_mae_u8(pred_u8, ref_u8),
            "edge_grad_l1": compute_edge_grad_l1(pred_u8, ref_u8),
            "color_delta_e": compute_color_delta_e(pred_u8, ref_u8),
            "sharpness_rms": pred_sharp,
            "sharpness_ratio_vs_gt": pred_sharp / ref_sharp,
        }

        if src_u8 is not None and src_u8.shape[:2] == pred_u8.shape[:2]:
            src_sharp = max(1e-4, compute_laplacian_sharpness(src_u8))
            out["sharpness_ratio_vs_src"] = pred_sharp / src_sharp
            out["diff_from_src_u8"] = compute_mae_u8(pred_u8, src_u8)

        if self._torch is not None and not self.mock_mode:
            torch = self._torch
            if self.lpips_net is not None:
                try:
                    with torch.no_grad():
                        pt = self._to_tensor_01(pred_u8, str(self.device)) * 2.0 - 1.0
                        rt = self._to_tensor_01(ref_u8, str(self.device)) * 2.0 - 1.0
                        out["lpips"] = float(self.lpips_net(pt, rt).mean().item())
                except Exception:
                    pass

            if self.dists_net is not None and self.dists_key is not None:
                if self.dists_key == "dists":
                    v = self._run_pyiqa_safe("dists", self.dists_net, pred_u8, ref_u8)
                    if v is not None:
                        out["dists"] = v
                else:
                    try:
                        with torch.no_grad():
                            pt = self._to_tensor_01(pred_u8, str(self.device))
                            rt = self._to_tensor_01(ref_u8, str(self.device))
                            out["vgg_dists"] = float(self.dists_net(pt, rt, use_dists_texture=True).item())
                    except Exception:
                        pass

            if compute_nr and self.nr_models:
                for nr_name, nr_mod in self.nr_models.items():
                    v = self._run_pyiqa_safe(nr_name, nr_mod, pred_u8)
                    if v is not None:
                        out[nr_name] = v

        return out

    def evaluate_no_reference(
        self,
        pred_u8: np.ndarray,
        src_u8: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Compute no-reference quality & signal metrics for unpaired in-the-wild photos."""
        pred_sharp = compute_laplacian_sharpness(pred_u8)
        out: Dict[str, float] = {
            "sharpness_rms": pred_sharp,
            "tenengrad": compute_tenengrad(pred_u8),
            "noise_est": estimate_noise_sigma_mad(pred_u8),
        }
        if src_u8 is not None and src_u8.shape[:2] == pred_u8.shape[:2]:
            src_sharp = max(1e-4, compute_laplacian_sharpness(src_u8))
            out["sharpness_ratio_vs_src"] = pred_sharp / src_sharp
            out["diff_from_src_u8"] = compute_mae_u8(pred_u8, src_u8)
            out["color_delta_e_vs_src"] = compute_color_delta_e(pred_u8, src_u8)

        if self._torch is not None and not self.mock_mode and self.nr_models:
            for nr_name, nr_mod in self.nr_models.items():
                v = self._run_pyiqa_safe(nr_name, nr_mod, pred_u8)
                if v is not None:
                    out[nr_name] = v
        return out
