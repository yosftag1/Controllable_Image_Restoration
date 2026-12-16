"""Training-Free Physical Crease, Tear & Scratch Repair via Big-LaMa (TorchScript).

Zero extra pip dependencies: downloads `big-lama.pt` (~196 MB) lazily on first use from
Hugging Face Hub (`fashn-ai/LaMa`) or GitHub releases, runs in FP32 (cuFFT-safe for
non-power-of-2 resolutions), and falls back cleanly to OpenCV Telea in offline environments.

Also includes pure-OpenCV morphological auto-detection for thin white creases, dust, and
dark cracks on vintage physical photographs.
"""

import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - allows offline NumPy/OpenCV mask tests
    torch = None


DEFAULT_LAMA_HF_REPO = "fashn-ai/LaMa"
DEFAULT_LAMA_FILENAME = "big-lama.pt"
FALLBACK_LAMA_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"


def dilate_damage_mask(mask_u8: np.ndarray, dilate_px: int = 4) -> np.ndarray:
    """Normalize any 2D/3D damage mask into binary `{0, 255}` uint8 and optionally dilate."""
    arr = np.asarray(mask_u8)
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = arr[:, :, 3]
        else:
            arr = arr.max(axis=2)
    if arr.dtype.kind == "f":
        thresh = 0.5 if float(arr.max()) <= 1.0 + 1e-4 else 127.0
        binary = (arr > thresh).astype(np.uint8) * 255
    else:
        binary = (arr > 127).astype(np.uint8) * 255

    d = max(0, int(dilate_px or 0))
    if d > 0 and binary.max() > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
        binary = cv2.dilate(binary, k, iterations=1)
    return binary


def detect_scratches_and_creases(
    rgb_u8: np.ndarray,
    sensitivity: float = 0.5,
    mode: str = "bright",
    min_area: int = 12,
    dilate_px: int = 3,
) -> np.ndarray:
    """Pure-OpenCV morphological detector for thin creases, emulsion scratches, and dust.

    Args:
        rgb_u8: Input RGB uint8 image `(H, W, 3)`.
        sensitivity: Detection sensitivity in `[0.05, 1.0]` (higher catches fainter creases).
        mode: `'bright'` (white paper creases/scratches), `'dark'` (dark cracks), or `'both'`.
        min_area: Minimum connected-component pixel area to reject isolated film grain.
        dilate_px: Elliptical dilation radius (px) to cover crease shoulders cleanly.

    Returns:
        Binary uint8 mask `{0, 255}` of shape `(H, W)`.
    """
    h, w = rgb_u8.shape[:2]
    sens = float(np.clip(sensitivity, 0.05, 1.0))
    m_key = str(mode or "bright").strip().lower()

    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
    l_ch = lab[:, :, 0]

    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))

    resp = np.zeros((h, w), dtype=np.float32)
    if m_key in ("bright", "both"):
        th_s = cv2.morphologyEx(l_ch, cv2.MORPH_TOPHAT, k_small).astype(np.float32)
        th_l = cv2.morphologyEx(l_ch, cv2.MORPH_TOPHAT, k_large).astype(np.float32)
        resp = np.maximum(resp, np.maximum(th_s, 0.85 * th_l))
    if m_key in ("dark", "both"):
        bh_s = cv2.morphologyEx(l_ch, cv2.MORPH_BLACKHAT, k_small).astype(np.float32)
        bh_l = cv2.morphologyEx(l_ch, cv2.MORPH_BLACKHAT, k_large).astype(np.float32)
        resp = np.maximum(resp, np.maximum(bh_s, 0.85 * bh_l))

    mean_v = float(resp.mean())
    std_v = float(resp.std())
    if std_v < 1e-3 and float(resp.max()) < 10.0:
        return np.zeros((h, w), dtype=np.uint8)

    adaptive_t = mean_v + (4.2 - 3.0 * sens) * std_v
    floor_t = max(12.0, 48.0 * (1.0 - 0.75 * sens))
    thresh = max(10.0, adaptive_t, floor_t)
    raw = (resp >= thresh).astype(np.uint8) * 255

    min_a = max(1, int(min_area))
    if raw.max() > 0 and min_a > 1:
        num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
        filtered = np.zeros_like(raw)
        for lbl_idx in range(1, num_lbl):
            if int(stats[lbl_idx, cv2.CC_STAT_AREA]) >= min_a:
                filtered[labels == lbl_idx] = 255
        raw = filtered

    return dilate_damage_mask(raw, dilate_px=dilate_px)


def render_damage_mask_overlay(rgb_u8: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    """Visualize active damage mask as a semi-transparent crimson overlay with bright contours."""
    h, w = rgb_u8.shape[:2]
    m = dilate_damage_mask(mask_u8, dilate_px=0)
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)

    out = rgb_u8.astype(np.float32)
    sel = m > 127
    if sel.any():
        tint = np.array([255.0, 45.0, 85.0], dtype=np.float32)
        out[sel] = out[sel] * 0.45 + tint * 0.55

    res = np.clip(np.round(out), 0.0, 255.0).astype(np.uint8)
    if sel.any():
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(res, contours, -1, (255, 220, 90), 1, cv2.LINE_AA)
    return res


def _composite_with_feather(
    orig_u8: np.ndarray,
    filled_u8: np.ndarray,
    mask_dil_u8: np.ndarray,
    feather_px: float = 2.0,
) -> np.ndarray:
    """Preserve untouched pixels outside the damage mask bit-for-bit while feathering the edge."""
    m_f = (mask_dil_u8 > 127).astype(np.float32)
    fp = float(feather_px or 0.0)
    if fp > 0.25:
        k = max(3, int(round(fp * 3.0)) | 1)
        m_soft = cv2.GaussianBlur(m_f, (k, k), sigmaX=fp, sigmaY=fp)
        # Keep interior 100% filled and strictly zero outside dilated region + feather halo
        m_soft = np.maximum(m_f, m_soft)
        # Restrict strictly to mask_dil_u8 so pixels outside the dilated mask never change
        m_f = np.where(mask_dil_u8 > 127, np.clip(m_soft, 0.0, 1.0), 0.0)
    comp = orig_u8.astype(np.float32) * (1.0 - m_f[:, :, None]) + filled_u8.astype(np.float32) * m_f[:, :, None]
    return np.clip(np.round(comp), 0.0, 255.0).astype(np.uint8)


class LaMaInpainter:
    """Lazy-loaded, ZeroGPU-safe Big-LaMa TorchScript inpainter with OpenCV Telea fallback."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        allow_download: bool = True,
    ):
        self.model_path = (model_path or "").strip() or None
        self.allow_download = bool(allow_download)
        self._resolved_path: Optional[str] = None
        self._model = None
        self._device = None
        self._load_failed = False

    def _resolve_weights_path(self) -> Optional[str]:
        if self._resolved_path and os.path.isfile(self._resolved_path):
            return self._resolved_path

        for cand in (self.model_path, os.environ.get("LAMA_MODEL_PATH")):
            if cand and os.path.isfile(cand):
                self._resolved_path = str(cand)
                return self._resolved_path

        if not self.allow_download:
            return None

        # Primary: Hugging Face Hub (`fashn-ai/LaMa/big-lama.pt`)
        try:
            from huggingface_hub import hf_hub_download

            try:
                p = hf_hub_download(repo_id=DEFAULT_LAMA_HF_REPO, filename=DEFAULT_LAMA_FILENAME)
            except Exception as err:
                msg = str(err)
                if "401" in msg or "Invalid username or password" in msg:
                    p = hf_hub_download(repo_id=DEFAULT_LAMA_HF_REPO, filename=DEFAULT_LAMA_FILENAME, token=False)
                else:
                    raise
            if p and os.path.isfile(p):
                self._resolved_path = str(p)
                return self._resolved_path
        except Exception as exc:
            print(f"[LaMa] HF Hub download failed ({exc}); trying GitHub release fallback...", flush=True)

        # Secondary: Sanster/IOPaint GitHub release mirror
        if torch is not None:
            try:
                cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
                cache_dir.mkdir(parents=True, exist_ok=True)
                dst = cache_dir / DEFAULT_LAMA_FILENAME
                if not dst.is_file():
                    print(f"[LaMa] Downloading {FALLBACK_LAMA_URL} -> {dst} ...", flush=True)
                    torch.hub.download_url_to_file(FALLBACK_LAMA_URL, str(dst), progress=True)
                if dst.is_file():
                    self._resolved_path = str(dst)
                    return self._resolved_path
            except Exception as exc:
                print(f"[LaMa] GitHub release download failed ({exc}); will use OpenCV Telea fallback.", flush=True)

        return None

    def ensure_device(self, device) -> None:
        if self._model is not None and torch is not None and device is not None:
            dev = torch.device(device)
            if self._device != dev:
                self._model = self._model.to(dev)
                self._device = dev

    def _ensure_loaded(self, device) -> bool:
        if torch is None:
            return False
        if self._model is not None:
            self.ensure_device(device)
            return True
        if self._load_failed:
            return False

        weights_path = self._resolve_weights_path()
        if not weights_path:
            self._load_failed = True
            return False

        try:
            print(f"[LaMa] Loading TorchScript Big-LaMa from {weights_path} ...", flush=True)
            mod = torch.jit.load(weights_path, map_location="cpu")
            mod.eval()
            dev = torch.device(device) if device is not None else torch.device("cpu")
            mod = mod.to(dev)
            self._model = mod
            self._device = dev
            return True
        except Exception as exc:
            print(f"[LaMa] Failed to load '{weights_path}' ({exc}); using OpenCV Telea fallback.", flush=True)
            self._load_failed = True
            return False

    def inpaint(
        self,
        rgb_u8: np.ndarray,
        mask_u8: np.ndarray,
        dilate_px: int = 4,
        feather_px: float = 2.0,
        device=None,
    ) -> Tuple[np.ndarray, str]:
        """Repair physical creases, tears, and scratches marked in `mask_u8`."""
        h, w = rgb_u8.shape[:2]
        m = dilate_damage_mask(mask_u8, dilate_px=dilate_px)
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)

        if int(m.max()) == 0:
            return rgb_u8.copy(), "Identity (Empty Mask)"

        if torch is None or not self._ensure_loaded(device):
            bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
            filled_bgr = cv2.inpaint(bgr, m, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
            filled_rgb = cv2.cvtColor(filled_bgr, cv2.COLOR_BGR2RGB)
            comp = _composite_with_feather(rgb_u8, filled_rgb, m, feather_px=feather_px)
            return comp, "OpenCV Telea (Fallback)"

        dev = self._device or torch.device("cpu")
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        if pad_h > 0 or pad_w > 0:
            img_pad = cv2.copyMakeBorder(rgb_u8, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            mask_pad = cv2.copyMakeBorder(m, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
        else:
            img_pad = rgb_u8
            mask_pad = m

        img_t = (
            torch.from_numpy(img_pad.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=dev, dtype=torch.float32)
        )
        mask_t = (
            torch.from_numpy((mask_pad > 127).astype(np.float32))
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device=dev, dtype=torch.float32)
        )

        # Big-LaMa FFC uses torch.fft.rfft2 which requires FP32 on CUDA for non-power-of-2 sizes.
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            out_t = self._model(img_t, mask_t)

        out_np = out_t[0].permute(1, 2, 0).detach().float().cpu().numpy()[:h, :w]
        if float(out_np.max()) <= 2.0:
            out_np = out_np * 255.0
        filled_rgb = np.clip(np.round(out_np), 0.0, 255.0).astype(np.uint8)
        comp = _composite_with_feather(rgb_u8, filled_rgb, m, feather_px=feather_px)
        return comp, "Big-LaMa (FFC)"
