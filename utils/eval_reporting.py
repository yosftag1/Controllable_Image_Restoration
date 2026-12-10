"""Visual Contact Sheets, Matplotlib Analysis Plots, Sweet-Spot Recommender & Report Exporters.

Provides:
1. High-clarity comparison grids with automatic highest-gradient 2.5x zoom row
2. 2D hyperparameter visual matrices and error heatmaps
3. Matplotlib plots (Pareto frontier, detail_scale curves, 2D heatmaps, ablation bars,
   partial monotonicity curves, runtime-vs-quality scatter)
4. Automated Pareto & Sweet-Spot analyzer stratified by regime, paired dataset, AND
   input image characteristics (blur, noise, lighting, texture)
5. Crash-safe incremental CSV I/O (for `--resume`), aggregation, and `REPORT.md` generator
"""

import csv
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# 1. Visual Renderers (Contact Sheets, Zoom Crops, 2D Visual Matrix, Diff Map)
# =============================================================================


def select_highest_detail_crop_box(ref_u8: np.ndarray, crop_size: int = 128) -> Tuple[int, int, int, int]:
    """Deterministically locate the (y0, x0, y1, x1) crop with highest Sobel gradient energy."""
    h, w = ref_u8.shape[:2]
    cs = min(int(crop_size), h, w)
    if cs <= 0 or (h <= cs and w <= cs):
        return (0, 0, h, w)

    gray = cv2.cvtColor(ref_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = np.sqrt(gx * gx + gy * gy)

    # Integral image for O(1) window energy queries across a coarse stride
    integ = cv2.integral(energy)
    stride = max(8, cs // 8)
    best_score = -1.0
    best_box = ((h - cs) // 2, (w - cs) // 2, (h - cs) // 2 + cs, (w - cs) // 2 + cs)
    for y0 in range(0, h - cs + 1, stride):
        y1 = y0 + cs
        for x0 in range(0, w - cs + 1, stride):
            x1 = x0 + cs
            s = float(integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0])
            if s > best_score:
                best_score = s
                best_box = (y0, x0, y1, x1)
    return best_box


def render_diff_heatmap(pred_u8: np.ndarray, ref_u8: np.ndarray, amplify: float = 4.0) -> np.ndarray:
    """Render amplified |pred - ref| error map using INFERNO colormap (returns RGB uint8)."""
    if pred_u8.shape[:2] != ref_u8.shape[:2]:
        pred_u8 = cv2.resize(pred_u8, (ref_u8.shape[1], ref_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
    diff = np.mean(np.abs(pred_u8.astype(np.float32) - ref_u8.astype(np.float32)), axis=2)
    scaled = np.clip(diff * float(amplify), 0.0, 255.0).astype(np.uint8)
    hm_bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)


def render_comparison_grid(
    title: str,
    panels: Sequence[Tuple[str, np.ndarray, str, str]],
    include_zoom: bool = True,
    zoom_ref_u8: Optional[np.ndarray] = None,
    panel_size: int = 320,
    zoom_box: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """Render a side-by-side comparison contact sheet with optional 2.5x highest-detail zoom row.

    Args:
        title: Top banner string.
        panels: List of `(col_label, rgb_u8, footer_line_1, footer_line_2)`.
        include_zoom: If True, adds a second row showing zoomed detail crops.
        zoom_ref_u8: Reference image used to select the highest-detail crop box.
        panel_size: Width/height of each square-ish display cell.
        zoom_box: Optional explicit `(y0, x0, y1, x1)` crop box.
    """
    if not panels:
        return np.zeros((64, 256, 3), dtype=np.uint8)

    ref_im = zoom_ref_u8 if zoom_ref_u8 is not None else panels[0][1]
    rh, rw = ref_im.shape[:2]
    scale = float(panel_size) / float(max(rh, rw, 1))
    tw = max(128, int(round(rw * scale)))
    th = max(128, int(round(rh * scale)))

    crop_side = max(48, min(rh, rw) // 3)
    box = zoom_box if zoom_box is not None else select_highest_detail_crop_box(ref_im, crop_size=crop_side)
    y0, x0, y1, x1 = box

    pad = 8
    top_h = 40
    hdr_h = 26
    foot_h = 36
    zoom_h = th if include_zoom else 0
    zoom_hdr_h = 22 if include_zoom else 0

    n_cols = len(panels)
    sheet_w = n_cols * (tw + pad) + pad
    sheet_h = top_h + hdr_h + th + foot_h + (pad + zoom_hdr_h + zoom_h if include_zoom else 0) + pad
    canvas = np.full((sheet_h, sheet_w, 3), 18, dtype=np.uint8)

    cv2.rectangle(canvas, (0, 0), (sheet_w, top_h - 2), (28, 34, 44), -1)
    cv2.putText(
        canvas,
        title[:150],
        (pad + 4, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 246, 252),
        1,
        cv2.LINE_AA,
    )

    col_font = float(np.clip(tw / 680.0, 0.34, 0.48))
    sub_font = float(np.clip(tw / 760.0, 0.30, 0.42))

    y_hdr = top_h
    y_img = y_hdr + hdr_h
    y_foot = y_img + th
    y_zhdr = y_foot + foot_h + pad
    y_zimg = y_zhdr + zoom_hdr_h

    for idx, (label, img_u8, f1, f2) in enumerate(panels):
        cx0 = pad + idx * (tw + pad)
        disp = cv2.resize(img_u8, (tw, th), interpolation=cv2.INTER_AREA if max(img_u8.shape[:2]) > max(tw, th) else cv2.INTER_CUBIC)

        # Highlight zoom ROI on the first (or GT) panel
        if include_zoom and idx in (0, 1):
            sx = float(tw) / float(max(1, rw))
            sy = float(th) / float(max(1, rh))
            rx0, ry0 = int(round(x0 * sx)), int(round(y0 * sy))
            rx1, ry1 = int(round(x1 * sx)), int(round(y1 * sy))
            cv2.rectangle(disp, (rx0, ry0), (rx1, ry1), (70, 245, 165), 2)

        cv2.rectangle(canvas, (cx0, y_hdr), (cx0 + tw, y_img), (30, 34, 42), -1)
        cv2.putText(
            canvas,
            label[:34],
            (cx0 + 5, y_hdr + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            col_font,
            (238, 242, 248),
            1,
            cv2.LINE_AA,
        )

        canvas[y_img : y_img + th, cx0 : cx0 + tw] = disp

        cv2.rectangle(canvas, (cx0, y_foot), (cx0 + tw, y_foot + foot_h), (24, 28, 35), -1)
        if f1:
            cv2.putText(
                canvas,
                f1[:42],
                (cx0 + 5, y_foot + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                sub_font,
                (170, 220, 255),
                1,
                cv2.LINE_AA,
            )
        if f2:
            cv2.putText(
                canvas,
                f2[:42],
                (cx0 + 5, y_foot + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                sub_font,
                (155, 235, 185),
                1,
                cv2.LINE_AA,
            )

        if include_zoom:
            ih, iw = img_u8.shape[:2]
            if (ih, iw) != (rh, rw):
                src_for_zoom = cv2.resize(img_u8, (rw, rh), interpolation=cv2.INTER_LINEAR)
            else:
                src_for_zoom = img_u8
            crop = src_for_zoom[y0:y1, x0:x1]
            zoom_disp = cv2.resize(crop, (tw, zoom_h), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(canvas, (cx0, y_zhdr), (cx0 + tw, y_zimg), (28, 36, 36), -1)
            cv2.putText(
                canvas,
                f"Zoom Detail ({x1 - x0}x{y1 - y0})",
                (cx0 + 5, y_zhdr + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                sub_font,
                (140, 235, 195),
                1,
                cv2.LINE_AA,
            )
            canvas[y_zimg : y_zimg + zoom_h, cx0 : cx0 + tw] = zoom_disp

    return canvas


def render_2d_visual_matrix(
    title: str,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    grid_imgs: Sequence[Sequence[np.ndarray]],
    grid_footers: Sequence[Sequence[str]],
    cell_size: int = 224,
) -> np.ndarray:
    """Render an R x C visual matrix (e.g., strength x lock or pnp_lock x corrector_strength)."""
    n_rows = len(row_labels)
    n_cols = len(col_labels)
    if n_rows == 0 or n_cols == 0:
        return np.zeros((64, 256, 3), dtype=np.uint8)

    pad = 8
    top_h = 38
    col_hdr_h = 26
    row_lbl_w = 110
    foot_h = 22
    cw = ch = int(cell_size)

    sheet_w = row_lbl_w + n_cols * (cw + pad) + pad
    sheet_h = top_h + col_hdr_h + n_rows * (ch + foot_h + pad) + pad
    canvas = np.full((sheet_h, sheet_w, 3), 18, dtype=np.uint8)

    cv2.rectangle(canvas, (0, 0), (sheet_w, top_h - 2), (28, 34, 44), -1)
    cv2.putText(
        canvas,
        title[:130],
        (pad + 4, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 246, 252),
        1,
        cv2.LINE_AA,
    )

    for c_idx, c_lbl in enumerate(col_labels):
        cx0 = row_lbl_w + pad + c_idx * (cw + pad)
        cv2.rectangle(canvas, (cx0, top_h), (cx0 + cw, top_h + col_hdr_h), (32, 38, 48), -1)
        cv2.putText(
            canvas,
            str(c_lbl)[:24],
            (cx0 + 6, top_h + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (235, 240, 248),
            1,
            cv2.LINE_AA,
        )

    for r_idx, r_lbl in enumerate(row_labels):
        ry0 = top_h + col_hdr_h + pad + r_idx * (ch + foot_h + pad)
        cv2.rectangle(canvas, (pad, ry0), (row_lbl_w - 4, ry0 + ch + foot_h), (28, 34, 40), -1)
        cv2.putText(
            canvas,
            str(r_lbl)[:14],
            (pad + 6, ry0 + ch // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (150, 235, 195),
            1,
            cv2.LINE_AA,
        )
        for c_idx in range(n_cols):
            cx0 = row_lbl_w + pad + c_idx * (cw + pad)
            im = grid_imgs[r_idx][c_idx]
            disp = cv2.resize(im, (cw, ch), interpolation=cv2.INTER_AREA if max(im.shape[:2]) > cw else cv2.INTER_CUBIC)
            canvas[ry0 : ry0 + ch, cx0 : cx0 + cw] = disp
            cv2.rectangle(canvas, (cx0, ry0 + ch), (cx0 + cw, ry0 + ch + foot_h), (24, 28, 35), -1)
            cv2.putText(
                canvas,
                str(grid_footers[r_idx][c_idx])[:32],
                (cx0 + 4, ry0 + ch + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (175, 220, 255),
                1,
                cv2.LINE_AA,
            )

    return canvas


# =============================================================================
# 2. CSV / Aggregation / Pareto / Sweet-Spot Analysis
# =============================================================================


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool) and math.isfinite(float(v))


def append_csv_rows(csv_path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    """Append rows to a CSV file, expanding header columns cleanly if new keys appear."""
    if not rows:
        return
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    existing_rows: List[Dict[str, Any]] = []
    fieldnames: List[str] = []
    if csv_path.exists() and csv_path.stat().st_size > 0:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                fieldnames = list(reader.fieldnames)
                existing_rows = list(reader)

    new_keys = []
    seen = set(fieldnames)
    for row in rows:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                new_keys.append(k)

    if new_keys and existing_rows:
        fieldnames.extend(new_keys)
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(existing_rows)
            writer.writerows(rows)
    elif not fieldnames:
        fieldnames = new_keys
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writerows(rows)


def load_csv_rows(csv_path: Path) -> List[Dict[str, Any]]:
    """Read CSV rows, converting numeric strings back to float where applicable."""
    csv_path = Path(csv_path)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return []
    out: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            parsed: Dict[str, Any] = {}
            for k, v in row.items():
                if v is None or v == "":
                    parsed[k] = ""
                    continue
                try:
                    fv = float(v)
                    parsed[k] = fv if math.isfinite(fv) else ""
                except ValueError:
                    parsed[k] = v
            out.append(parsed)
    return out


def load_existing_csv_keys(csv_path: Path, key_fields: Sequence[str]) -> set:
    """Return set of tuple keys already recorded in CSV for crash-safe `--resume`."""
    rows = load_csv_rows(csv_path)
    return {tuple(str(r.get(k, "")) for k in key_fields) for r in rows}


def aggregate_metrics(
    per_image_rows: Sequence[Dict[str, Any]],
    group_keys: Sequence[str],
    metric_keys: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Aggregate numeric metrics (mean and std) grouped by `group_keys`."""
    buckets: Dict[Tuple[str, ...], List[Dict[str, Any]]] = {}
    for row in per_image_rows:
        gkey = tuple(str(row.get(k, "")) for k in group_keys)
        buckets.setdefault(gkey, []).append(row)

    if metric_keys is None:
        mset = set()
        exclude = set(group_keys) | {
            "image_id",
            "image_path",
            "blur_bucket",
            "noise_bucket",
            "lighting_bucket",
            "texture_bucket",
            "action_mode",
            "action_spec",
            "preset_family",
        }
        for row in per_image_rows:
            for k, v in row.items():
                if k not in exclude and _is_finite_num(v):
                    mset.add(k)
        metric_keys = sorted(mset)

    agg: List[Dict[str, Any]] = []
    for gkey in sorted(buckets.keys()):
        grp = buckets[gkey]
        rec: Dict[str, Any] = {k: v for k, v in zip(group_keys, gkey)}
        rec["n"] = len(grp)
        # Preserve preset_family if uniform in group
        fams = {str(r.get("preset_family", "")) for r in grp if r.get("preset_family")}
        if len(fams) == 1:
            rec["preset_family"] = next(iter(fams))
        for mk in metric_keys:
            vals = [float(r[mk]) for r in grp if mk in r and _is_finite_num(r[mk])]
            if vals:
                rec[mk] = round(float(np.mean(vals)), 5)
                rec[f"{mk}_std"] = round(float(np.std(vals)), 5)
        agg.append(rec)
    return agg


def find_pareto_front(
    records: Sequence[Dict[str, Any]],
    x_key: str,
    y_key: str,
    name_key: str = "preset",
    x_higher: bool = True,
    y_higher: bool = False,
) -> List[str]:
    """Return non-dominated record names along `(x_key, y_key)`."""
    valid = [r for r in records if _is_finite_num(r.get(x_key)) and _is_finite_num(r.get(y_key))]
    front: List[Tuple[float, str]] = []
    for i, a in enumerate(valid):
        ax, ay = float(a[x_key]), float(a[y_key])
        dominated = False
        for j, b in enumerate(valid):
            if i == j:
                continue
            bx, by = float(b[x_key]), float(b[y_key])
            x_ge = (bx >= ax) if x_higher else (bx <= ax)
            y_ge = (by >= ay) if y_higher else (by <= ay)
            x_gt = (bx > ax) if x_higher else (bx < ax)
            y_gt = (by > ay) if y_higher else (by < ay)
            if x_ge and y_ge and (x_gt or y_gt):
                dominated = True
                break
        if not dominated:
            front.append((ax, str(a.get(name_key, i))))
    front.sort(key=lambda t: t[0], reverse=x_higher)
    return [name for _x, name in front]


def _min_max_norm(values: Dict[str, float], higher_better: bool = True) -> Dict[str, float]:
    if not values:
        return {}
    lo = min(values.values())
    hi = max(values.values())
    span = hi - lo
    if span <= 1e-9:
        return {k: 0.5 for k in values}
    if higher_better:
        return {k: (v - lo) / span for k, v in values.items()}
    return {k: (hi - v) / span for k, v in values.items()}


def compute_balanced_scores(records: Sequence[Dict[str, Any]], name_key: str = "preset") -> Dict[str, float]:
    """Compute normalized composite sweet-spot score in [0, 1] across FR or NR records."""
    if not records:
        return {}

    has_psnr = any(_is_finite_num(r.get("psnr_y")) for r in records)
    has_lpips = any(_is_finite_num(r.get("lpips")) for r in records)
    dists_k = "dists" if any(_is_finite_num(r.get("dists")) for r in records) else (
        "vgg_dists" if any(_is_finite_num(r.get("vgg_dists")) for r in records) else None
    )
    has_musiq = any(_is_finite_num(r.get("musiq")) for r in records)
    has_clipiqa = any(_is_finite_num(r.get("clipiqa")) for r in records)
    has_niqe = any(_is_finite_num(r.get("niqe")) for r in records)

    components: List[Tuple[float, Dict[str, float]]] = []

    def _collect(key: str, higher_better: bool, weight: float, transform=None):
        vals = {}
        for r in records:
            if _is_finite_num(r.get(key)):
                v = float(r[key])
                vals[str(r[name_key])] = transform(v) if transform is not None else v
        if vals:
            components.append((weight, _min_max_norm(vals, higher_better=higher_better)))

    if has_psnr:
        if has_lpips:
            _collect("psnr_y", True, 0.30)
            _collect("lpips", False, 0.35)
            if dists_k:
                _collect(dists_k, False, 0.15)
            else:
                _collect("ssim_y", True, 0.15)
            _collect("color_delta_e", False, 0.10)
            _collect("sharpness_ratio_vs_gt", False, 0.10, transform=lambda v: abs(v - 1.0))
            if has_musiq:
                _collect("musiq", True, 0.15)
        else:
            # Torch-free / offline fallback weights
            _collect("psnr_y", True, 0.35)
            _collect("ssim_y", True, 0.25)
            _collect("edge_grad_l1", False, 0.20)
            _collect("color_delta_e", False, 0.10)
            _collect("sharpness_ratio_vs_gt", False, 0.10, transform=lambda v: abs(v - 1.0))
    else:
        # No-reference (wild photos) scoring
        if has_musiq:
            _collect("musiq", True, 0.45)
        if has_clipiqa:
            _collect("clipiqa", True, 0.30)
        if has_niqe:
            _collect("niqe", False, 0.15)
        _collect("sharpness_ratio_vs_src", False, 0.10, transform=lambda v: abs(v - 1.15))

    if not components:
        return {str(r[name_key]): 0.0 for r in records}

    total_w = sum(w for w, _ in components)
    scores: Dict[str, float] = {}
    for r in records:
        name = str(r[name_key])
        s = 0.0
        w_acc = 0.0
        for w, cmap in components:
            if name in cmap:
                s += w * cmap[name]
                w_acc += w
        scores[name] = round(s / max(1e-8, w_acc if w_acc > 0 else total_w), 5)
    return scores


def _pick_group_winners(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pick best fidelity, perceptual, balanced, NR-IQA, fast 1-step, and Pareto front for a group."""
    # Exclude degraded input baseline from winners
    cands = [r for r in records if str(r.get("preset", "")) != "Degraded_Input"]
    if not cands:
        return {}

    bal_scores = compute_balanced_scores(cands)
    out: Dict[str, Any] = {"balanced_scores": bal_scores}

    def _best(key: str, higher: bool = True, subset: Optional[Sequence[Dict[str, Any]]] = None):
        pool = [r for r in (subset if subset is not None else cands) if _is_finite_num(r.get(key))]
        if not pool:
            return None
        best_r = max(pool, key=lambda r: float(r[key])) if higher else min(pool, key=lambda r: float(r[key]))
        return {"preset": str(best_r["preset"]), key: round(float(best_r[key]), 4)}

    bf = _best("psnr_y", True)
    if bf:
        out["best_fidelity"] = bf
    bp = _best("lpips", False)
    if bp:
        out["best_perceptual"] = bp
    elif _best("edge_grad_l1", False):
        out["best_perceptual"] = _best("edge_grad_l1", False)
    bnr = _best("musiq", True)
    if bnr:
        out["best_nr_iqa"] = bnr

    if bal_scores:
        best_bal_name = max(bal_scores.keys(), key=lambda k: bal_scores[k])
        best_bal_row = next((r for r in cands if str(r["preset"]) == best_bal_name), {})
        out["best_balanced"] = {
            "preset": best_bal_name,
            "balanced_score": bal_scores[best_bal_name],
            "psnr_y": best_bal_row.get("psnr_y"),
            "lpips": best_bal_row.get("lpips"),
            "musiq": best_bal_row.get("musiq"),
            "runtime_ms": best_bal_row.get("runtime_ms"),
        }

    s1_only = [r for r in cands if str(r.get("preset_family", "")) == "stage1" or str(r.get("preset", "")).startswith("S1_")]
    if s1_only:
        s1_bal = compute_balanced_scores(s1_only)
        best_s1 = max(s1_bal.keys(), key=lambda k: s1_bal[k])
        out["best_fast_1step"] = {"preset": best_s1, "balanced_score": s1_bal[best_s1]}

    if any(_is_finite_num(r.get("lpips")) for r in cands) and any(_is_finite_num(r.get("psnr_y")) for r in cands):
        out["pareto_frontier_psnr_lpips"] = find_pareto_front(cands, "psnr_y", "lpips", x_higher=True, y_higher=False)
    elif any(_is_finite_num(r.get("edge_grad_l1")) for r in cands) and any(_is_finite_num(r.get("psnr_y")) for r in cands):
        out["pareto_frontier_psnr_edge"] = find_pareto_front(
            cands, "psnr_y", "edge_grad_l1", x_higher=True, y_higher=False
        )
    if any(_is_finite_num(r.get("musiq")) for r in cands) and any(_is_finite_num(r.get("psnr_y")) for r in cands):
        out["pareto_frontier_psnr_musiq"] = find_pareto_front(cands, "psnr_y", "musiq", x_higher=True, y_higher=True)

    return out


def analyze_sweet_spots(
    per_image_rows: Sequence[Dict[str, Any]],
    agg_by_regime: Sequence[Dict[str, Any]],
    sweep_2d_rows: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Produce automated optimal preset recommendations by regime, paired dataset, and image characteristics."""
    by_regime: Dict[str, Any] = {}
    grouped_reg: Dict[str, List[Dict[str, Any]]] = {}
    for r in agg_by_regime:
        if str(r.get("action_mode", "targeted")) not in ("targeted", "wild", ""):
            continue
        key = f"{r.get('suite', '')}:{r.get('dataset', '')}:{r.get('regime', '')}"
        grouped_reg.setdefault(key, []).append(r)

    for gkey, recs in sorted(grouped_reg.items()):
        by_regime[gkey] = _pick_group_winners(recs)

    # Stratify by input image characteristics across all FR (synthetic + paired) targeted evaluations
    fr_rows = [
        r
        for r in per_image_rows
        if str(r.get("suite", "")) in ("synthetic", "paired")
        and str(r.get("action_mode", "targeted")) == "targeted"
        and _is_finite_num(r.get("psnr_y"))
    ]
    by_characteristic: Dict[str, Dict[str, Any]] = {}
    for dim in ("blur_bucket", "noise_bucket", "lighting_bucket", "texture_bucket"):
        dim_map: Dict[str, Any] = {}
        sub_agg = aggregate_metrics(fr_rows, group_keys=[dim, "preset"])
        by_val: Dict[str, List[Dict[str, Any]]] = {}
        for rec in sub_agg:
            val = str(rec.get(dim, ""))
            if val:
                by_val.setdefault(val, []).append(rec)
        for val, recs in sorted(by_val.items()):
            dim_map[val] = _pick_group_winners(recs)
        if dim_map:
            by_characteristic[dim] = dim_map

    # Targeted vs Blind-"all" delta
    targeted_idx: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    blind_deltas: Dict[str, List[Tuple[float, Optional[float]]]] = {}
    for r in agg_by_regime:
        k = (str(r.get("suite", "")), str(r.get("dataset", "")), str(r.get("regime", "")), str(r.get("preset", "")))
        if str(r.get("action_mode", "")) == "targeted":
            targeted_idx[k] = r
    for r in agg_by_regime:
        if str(r.get("action_mode", "")) != "blind_all":
            continue
        k = (str(r.get("suite", "")), str(r.get("dataset", "")), str(r.get("regime", "")), str(r.get("preset", "")))
        t_rec = targeted_idx.get(k)
        if t_rec and _is_finite_num(r.get("psnr_y")) and _is_finite_num(t_rec.get("psnr_y")):
            d_psnr = float(r["psnr_y"]) - float(t_rec["psnr_y"])
            d_lpips = (
                float(r["lpips"]) - float(t_rec["lpips"])
                if (_is_finite_num(r.get("lpips")) and _is_finite_num(t_rec.get("lpips")))
                else None
            )
            blind_deltas.setdefault(f"{k[1]}:{k[2]}", []).append((d_psnr, d_lpips))

    targeted_vs_blind: Dict[str, Dict[str, Any]] = {}
    for reg_key, pairs in sorted(blind_deltas.items()):
        dp = [p[0] for p in pairs]
        dl = [p[1] for p in pairs if p[1] is not None]
        targeted_vs_blind[reg_key] = {
            "mean_delta_psnr_y_blind_minus_targeted": round(float(np.mean(dp)), 4),
            "mean_delta_lpips_blind_minus_targeted": round(float(np.mean(dl)), 5) if dl else None,
        }

    # 2D sweep optima
    sweep_2d_optima: Dict[str, Any] = {}
    if sweep_2d_rows:
        by_sw: Dict[str, List[Dict[str, Any]]] = {}
        for r in sweep_2d_rows:
            by_sw.setdefault(str(r.get("sweep_name", "sweep_2d")), []).append(r)
        for sw_name, recs in sorted(by_sw.items()):
            agg_sw = aggregate_metrics(recs, group_keys=["row_val", "col_val"])
            for item in agg_sw:
                item["preset"] = f"({item['row_val']}, {item['col_val']})"
            sweep_2d_optima[sw_name] = _pick_group_winners(agg_sw)

    return {
        "by_regime": by_regime,
        "by_image_characteristic": by_characteristic,
        "targeted_vs_blind_all": targeted_vs_blind,
        "sweep_2d_optima": sweep_2d_optima,
    }


# =============================================================================
# 3. Matplotlib Charts
# =============================================================================


def _style_ax(ax) -> None:
    ax.grid(True, linestyle="--", alpha=0.30)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_pareto_frontier(
    agg_rows: Sequence[Dict[str, Any]],
    out_path: Path,
    y_metric: str = "lpips",
    title: str = "Fidelity vs. Perceptual Pareto Frontier",
) -> Optional[Path]:
    """Plot PSNR-Y vs LPIPS (or MUSIQ / edge_grad_l1) averaged across regimes with Pareto front."""
    cands = [
        r
        for r in agg_rows
        if str(r.get("action_mode", "targeted")) == "targeted"
        and str(r.get("preset", "")) != "Degraded_Input"
        and _is_finite_num(r.get("psnr_y"))
        and _is_finite_num(r.get(y_metric))
    ]
    if not cands:
        return None

    # Average across regimes per preset
    by_preset = aggregate_metrics(cands, group_keys=["preset"], metric_keys=["psnr_y", y_metric])
    y_higher = y_metric in ("musiq", "clipiqa", "maniqa", "ssim_y")
    front_names = set(find_pareto_front(by_preset, "psnr_y", y_metric, x_higher=True, y_higher=y_higher))

    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    _style_ax(ax)

    front_pts = []
    for rec in by_preset:
        x = float(rec["psnr_y"])
        y = float(rec[y_metric])
        name = str(rec["preset"])
        is_front = name in front_names
        color = "#d62728" if is_front else "#1f77b4"
        marker = "*" if is_front else "o"
        size = 150 if is_front else 65
        ax.scatter(x, y, c=color, marker=marker, s=size, zorder=4 if is_front else 3, edgecolors="black", linewidths=0.6)
        ax.annotate(name, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7.5, alpha=0.92)
        if is_front:
            front_pts.append((x, y))

    if len(front_pts) >= 2:
        front_pts.sort(key=lambda t: t[0])
        ax.plot([p[0] for p in front_pts], [p[1] for p in front_pts], linestyle="--", color="#d62728", alpha=0.75, linewidth=1.6, label="Pareto Frontier")
        ax.legend(loc="best", fontsize=8.5)

    ax.set_xlabel("PSNR-Y (dB)  [Higher = More Pixel-Faithful]", fontsize=10)
    dir_txt = "Higher = Better" if y_higher else "Lower = Better"
    ax.set_ylabel(f"{y_metric.upper()}  [{dir_txt}]", fontsize=10)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    return out_path


def plot_detail_scale_curves(sweep_rows: Sequence[Dict[str, Any]], out_path: Path) -> Optional[Path]:
    """Plot 1D `detail_scale` sweep (0.0 -> 1.0) across regimes for PSNR-Y, LPIPS/Edge, and Sharpness."""
    if not sweep_rows:
        return None
    agg = aggregate_metrics(sweep_rows, group_keys=["regime", "detail_scale"])
    regimes = sorted({str(r["regime"]) for r in agg})
    if not regimes:
        return None

    has_lpips = any(_is_finite_num(r.get("lpips")) for r in agg)
    mid_metric = "lpips" if has_lpips else "edge_grad_l1"
    metrics = [
        ("psnr_y", "PSNR-Y (dB) ↑"),
        (mid_metric, "LPIPS ↓" if has_lpips else "Edge Grad L1 ↓"),
        ("sharpness_ratio_vs_gt", "Sharpness Ratio vs GT (1.0 = Ideal)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150)
    for ax, (mkey, ylabel) in zip(axes, metrics):
        _style_ax(ax)
        for reg in regimes:
            pts = [
                (float(r["detail_scale"]), float(r[mkey]))
                for r in agg
                if str(r["regime"]) == reg and _is_finite_num(r.get(mkey))
            ]
            pts.sort(key=lambda t: t[0])
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", linewidth=1.8, markersize=5, label=reg)
        if mkey == "sharpness_ratio_vs_gt":
            ax.axhline(1.0, linestyle=":", color="gray", linewidth=1.2)
        ax.set_xlabel("detail_scale (0 = Fidelity → 1 = Detail)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.legend(fontsize=7.5, loc="best")

    fig.suptitle("Stage-1 Continuous Fidelity-to-Detail Dial Sweep (`detail_scale`)", fontsize=12, fontweight="bold")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    return out_path


def plot_2d_heatmap(
    sweep_rows: Sequence[Dict[str, Any]],
    row_label: str,
    col_label: str,
    title: str,
    out_path: Path,
) -> Optional[Path]:
    """Plot annotated 2D heatmaps for PSNR-Y, LPIPS/Edge, Sharpness Ratio, and optional MUSIQ."""
    if not sweep_rows:
        return None
    agg = aggregate_metrics(sweep_rows, group_keys=["row_val", "col_val"])
    r_vals = sorted({float(r["row_val"]) for r in agg})
    c_vals = sorted({float(r["col_val"]) for r in agg})
    if not r_vals or not c_vals:
        return None

    has_lpips = any(_is_finite_num(r.get("lpips")) for r in agg)
    has_musiq = any(_is_finite_num(r.get("musiq")) for r in agg)
    specs = [
        ("psnr_y", "PSNR-Y (dB) ↑", "viridis", True),
        ("lpips" if has_lpips else "edge_grad_l1", "LPIPS ↓" if has_lpips else "Edge L1 ↓", "viridis_r", False),
        ("sharpness_ratio_vs_gt", "Sharpness / GT (1.0=Ideal)", "coolwarm", None),
    ]
    if has_musiq:
        specs.append(("musiq", "MUSIQ ↑", "plasma", True))

    lookup = {(float(r["row_val"]), float(r["col_val"])): r for r in agg}
    fig, axes = plt.subplots(1, len(specs), figsize=(4.8 * len(specs), 4.3), dpi=150)
    if len(specs) == 1:
        axes = [axes]

    for ax, (mkey, mtitle, cmap, higher_better) in zip(axes, specs):
        mat = np.full((len(r_vals), len(c_vals)), np.nan, dtype=np.float32)
        for ri, rv in enumerate(r_vals):
            for ci, cv in enumerate(c_vals):
                rec = lookup.get((rv, cv))
                if rec and _is_finite_num(rec.get(mkey)):
                    mat[ri, ci] = float(rec[mkey])

        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(c_vals)))
        ax.set_xticklabels([f"{v:.2f}" for v in c_vals], fontsize=8.5)
        ax.set_yticks(range(len(r_vals)))
        ax.set_yticklabels([f"{v:.2f}" for v in r_vals], fontsize=8.5)
        ax.set_xlabel(col_label, fontsize=9.5)
        ax.set_ylabel(row_label, fontsize=9.5)
        ax.set_title(mtitle, fontsize=10, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        finite_vals = mat[np.isfinite(mat)]
        best_pos = None
        if finite_vals.size > 0:
            if higher_better is True:
                best_pos = np.unravel_index(int(np.nanargmax(mat)), mat.shape)
            elif higher_better is False:
                best_pos = np.unravel_index(int(np.nanargmin(mat)), mat.shape)
            else:
                best_pos = np.unravel_index(int(np.nanargmin(np.abs(mat - 1.0))), mat.shape)

        for ri in range(len(r_vals)):
            for ci in range(len(c_vals)):
                val = mat[ri, ci]
                if not np.isfinite(val):
                    continue
                txt = f"{val:.2f}" if mkey in ("psnr_y", "musiq", "sharpness_ratio_vs_gt") else f"{val:.3f}"
                is_best = best_pos == (ri, ci)
                ax.text(
                    ci,
                    ri,
                    f"*{txt}*" if is_best else txt,
                    ha="center",
                    va="center",
                    color="white" if is_best else "black",
                    fontsize=8,
                    fontweight="bold" if is_best else "normal",
                    bbox=dict(boxstyle="round,pad=0.18", fc="black", alpha=0.55) if is_best else dict(boxstyle="round,pad=0.12", fc="white", alpha=0.55),
                )

    fig.suptitle(title, fontsize=11.5, fontweight="bold")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    return out_path


def plot_ablation_bars(agg_rows: Sequence[Dict[str, Any]], out_path: Path) -> Optional[Path]:
    """Grouped bar chart comparing presets across regimes (PSNR-Y and LPIPS/Edge)."""
    cands = [r for r in agg_rows if str(r.get("action_mode", "targeted")) == "targeted" and _is_finite_num(r.get("psnr_y"))]
    if not cands:
        return None
    by_preset = aggregate_metrics(cands, group_keys=["preset"])
    if not by_preset:
        return None

    # Sort presets: Degraded_Input first, then alphabetical by family/name
    by_preset.sort(key=lambda r: (0 if r["preset"] == "Degraded_Input" else 1, str(r["preset"])))
    names = [str(r["preset"]) for r in by_preset]
    psnrs = [float(r["psnr_y"]) for r in by_preset]
    has_lpips = any(_is_finite_num(r.get("lpips")) for r in by_preset)
    sec_key = "lpips" if has_lpips else "edge_grad_l1"
    secs = [float(r.get(sec_key, 0.0)) if _is_finite_num(r.get(sec_key)) else 0.0 for r in by_preset]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(9, 0.72 * len(names)), 7.5), dpi=150, sharex=True)
    x = np.arange(len(names))
    colors = ["#7f7f7f" if n == "Degraded_Input" else ("#2ca02c" if n.startswith("S1_") else "#1f77b4") for n in names]

    _style_ax(ax1)
    ax1.bar(x, psnrs, color=colors, edgecolor="black", linewidth=0.5)
    ax1.set_ylabel("Mean PSNR-Y (dB) ↑", fontsize=9.5)
    ax1.set_title("Preset Ablation Comparison (Averaged Across Targeted Regimes)", fontsize=11.5, fontweight="bold")
    for xi, pv in zip(x, psnrs):
        ax1.text(xi, pv + 0.15, f"{pv:.1f}", ha="center", va="bottom", fontsize=7.5)

    _style_ax(ax2)
    ax2.bar(x, secs, color=colors, edgecolor="black", linewidth=0.5)
    ax2.set_ylabel("Mean LPIPS ↓" if has_lpips else "Mean Edge Grad L1 ↓", fontsize=9.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=32, ha="right", fontsize=8)
    for xi, sv in zip(x, secs):
        ax2.text(xi, sv + (0.005 if has_lpips else 0.001), f"{sv:.3f}", ha="center", va="bottom", fontsize=7.5)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    return out_path


def plot_partial_monotonicity(partial_rows: Sequence[Dict[str, Any]], out_path: Path) -> Optional[Path]:
    """Plot smooth partial-slider control curves for alpha in [0, 0.25, 0.5, 0.75, 1.0]."""
    if not partial_rows:
        return None
    agg = aggregate_metrics(partial_rows, group_keys=["regime", "slider_alpha"])
    regimes = sorted({str(r["regime"]) for r in agg})
    if not regimes:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150)
    _style_ax(ax1)
    _style_ax(ax2)
    for reg in regimes:
        pts_t = [
            (float(r["slider_alpha"]), float(r["psnr_vs_partial_target"]))
            for r in agg
            if str(r["regime"]) == reg and _is_finite_num(r.get("psnr_vs_partial_target"))
        ]
        pts_d = [
            (float(r["slider_alpha"]), float(r["mae_vs_degraded"]))
            for r in agg
            if str(r["regime"]) == reg and _is_finite_num(r.get("mae_vs_degraded"))
        ]
        pts_t.sort(key=lambda t: t[0])
        pts_d.sort(key=lambda t: t[0])
        if pts_t:
            ax1.plot([p[0] for p in pts_t], [p[1] for p in pts_t], marker="o", linewidth=1.8, label=reg)
        if pts_d:
            ax2.plot([p[0] for p in pts_d], [p[1] for p in pts_d], marker="s", linewidth=1.8, label=reg)

    ax1.set_title("Accuracy vs. Exact Intermediate Ground Truth", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Slider Strength α")
    ax1.set_ylabel("PSNR vs Exact Partial Target (dB) ↑")
    ax1.legend(fontsize=8)

    ax2.set_title("Monotonic Departure from Degraded Input", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Slider Strength α")
    ax2.set_ylabel("Mean |Pred - Degraded| (0-255) ↑ Monotonic")
    ax2.legend(fontsize=8)

    fig.suptitle("Continuous Partial-Slider Monotonicity Verification", fontsize=11.5, fontweight="bold")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    return out_path


def plot_runtime_vs_quality(agg_rows: Sequence[Dict[str, Any]], out_path: Path) -> Optional[Path]:
    """Scatter plot of per-image latency (ms) vs LPIPS (or PSNR-Y)."""
    cands = [
        r
        for r in agg_rows
        if str(r.get("action_mode", "targeted")) == "targeted"
        and str(r.get("preset", "")) != "Degraded_Input"
        and _is_finite_num(r.get("runtime_ms"))
        and _is_finite_num(r.get("psnr_y"))
    ]
    if not cands:
        return None
    has_lpips = any(_is_finite_num(r.get("lpips")) for r in cands)
    y_key = "lpips" if has_lpips else "psnr_y"
    by_preset = aggregate_metrics(cands, group_keys=["preset"], metric_keys=["runtime_ms", y_key])

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
    _style_ax(ax)
    for rec in by_preset:
        x = float(rec["runtime_ms"])
        y = float(rec[y_key])
        name = str(rec["preset"])
        c = "#2ca02c" if name.startswith("S1_") else "#1f77b4"
        ax.scatter(x, y, c=c, s=75, edgecolors="black", linewidths=0.6)
        ax.annotate(name, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7.5)

    ax.set_xlabel("Mean Inference Latency (ms / image)  [Lower = Faster]", fontsize=10)
    ax.set_ylabel("Mean LPIPS ↓" if has_lpips else "Mean PSNR-Y (dB) ↑", fontsize=10)
    ax.set_title("Speed vs. Quality Trade-Off Across Presets", fontsize=11.5, fontweight="bold")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    return out_path


# =============================================================================
# 4. Markdown Report Generator (`REPORT.md`)
# =============================================================================


def _fmt(v: Any, digits: int = 3, default: str = "—") -> str:
    if not _is_finite_num(v):
        return default
    return f"{float(v):.{digits}f}"


def write_markdown_report(report_path: Path, summary: Dict[str, Any]) -> Path:
    """Write a comprehensive, self-contained `REPORT.md` summarizing all suites & sweet spots."""
    lines: List[str] = []
    meta = summary.get("metadata", {})
    sweet = summary.get("sweet_spots", {})

    lines.append("# Controllable Image Restoration — Comprehensive Evaluation & Sweet-Spot Report\n")
    lines.append("## 1. Run Configuration & Inventory\n")
    lines.append(f"- **Primary Model:** `{meta.get('model_path', 'none')}` (`{meta.get('backbone', 'sd-turbo')}`)")
    if meta.get("extra_models"):
        lines.append(f"- **Extra Models Compared:** `{meta['extra_models']}`")
    lines.append(f"- **Feature Corrector (`up_1+up_2`):** `{meta.get('feature_corrector_path', 'not loaded')}`")
    lines.append(f"- **Visual Projector (DINOv2→CLIP):** `{meta.get('visual_projector_path', 'not loaded')}`")
    lines.append(
        f"- **Sweep Tier:** `{meta.get('sweep_tier', 'standard')}` | "
        f"**Eval Size:** `{meta.get('eval_size', 512)}px` | "
        f"**Active Presets:** `{len(meta.get('active_presets', []))}`"
    )
    lines.append(
        f"- **Active Perceptual Metrics:** `{meta.get('available_perceptual', [])}` | "
        f"**NR-IQA Metrics:** `{meta.get('available_nr', [])}`"
    )
    lines.append(f"- **Total Wall Time:** `{_fmt(meta.get('total_elapsed_sec'), 1)}s`\n")

    # Section 2: Quick-Reference Sweet-Spot Cheat Sheet
    lines.append("## 2. Quick-Reference Cheat Sheet — Optimal Preset by Regime & Dataset\n")
    by_reg = sweet.get("by_regime", {})
    if by_reg:
        lines.append(
            "| Suite : Dataset : Regime | Best Fidelity (PSNR-Y) | Best Perceptual (LPIPS/Edge) | "
            "Best Balanced Sweet Spot | Best Fast 1-Step | Pareto Frontier |"
        )
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
        for reg_key, info in sorted(by_reg.items()):
            bf = info.get("best_fidelity") or {}
            bp = info.get("best_perceptual") or {}
            bb = info.get("best_balanced") or {}
            b1 = info.get("best_fast_1step") or {}
            pf = info.get("pareto_frontier_psnr_lpips") or info.get("pareto_frontier_psnr_edge") or []

            bf_s = f"`{bf.get('preset', '—')}` ({_fmt(bf.get('psnr_y'), 2)} dB)" if bf else "—"
            bp_metric = "lpips" if "lpips" in bp else "edge_grad_l1"
            bp_s = f"`{bp.get('preset', '—')}` ({_fmt(bp.get(bp_metric), 4)})" if bp else "—"
            bb_s = (
                f"**`{bb.get('preset', '—')}`** (score={_fmt(bb.get('balanced_score'), 2)}, "
                f"{_fmt(bb.get('psnr_y'), 2)} dB)"
                if bb
                else "—"
            )
            b1_s = f"`{b1.get('preset', '—')}`" if b1 else "—"
            pf_s = ", ".join(f"`{n}`" for n in pf[:4]) if pf else "—"
            lines.append(f"| `{reg_key}` | {bf_s} | {bp_s} | {bb_s} | {b1_s} | {pf_s} |")
        lines.append("")
    else:
        lines.append("_No regime-level comparisons recorded._\n")

    # Section 3: Image-Characteristic Stratification
    by_char = sweet.get("by_image_characteristic", {})
    if by_char:
        lines.append("## 3. Optimal Preset Depending on Input Image Characteristics\n")
        lines.append("| Image Dimension | Bucket | Best Fidelity | Best Perceptual | Best Balanced Sweet Spot |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for dim, bmap in by_char.items():
            for bucket_val, info in sorted(bmap.items()):
                bf = info.get("best_fidelity") or {}
                bp = info.get("best_perceptual") or {}
                bb = info.get("best_balanced") or {}
                bp_k = "lpips" if "lpips" in bp else "edge_grad_l1"
                lines.append(
                    f"| `{dim}` | `{bucket_val}` | "
                    f"`{bf.get('preset', '—')}` ({_fmt(bf.get('psnr_y'), 2)} dB) | "
                    f"`{bp.get('preset', '—')}` ({_fmt(bp.get(bp_k), 4)}) | "
                    f"**`{bb.get('preset', '—')}`** ({_fmt(bb.get('balanced_score'), 2)}) |"
                )
        lines.append("")

    # Section 4: Targeted vs Blind-"all" Delta
    tvb = sweet.get("targeted_vs_blind_all", {})
    if tvb:
        lines.append("## 4. Targeted Action vs. Blind `\"all\"` Preset Gap\n")
        lines.append("| Dataset : Regime | ΔPSNR-Y (`all` − Targeted) | ΔLPIPS (`all` − Targeted) |")
        lines.append("| :--- | :---: | :---: |")
        for k, vals in sorted(tvb.items()):
            lines.append(
                f"| `{k}` | {_fmt(vals.get('mean_delta_psnr_y_blind_minus_targeted'), 2)} dB | "
                f"{_fmt(vals.get('mean_delta_lpips_blind_minus_targeted'), 4)} |"
            )
        lines.append("")

    # Section 5: Aggregated Tables per Suite (Synthetic & Paired)
    agg_rows = summary.get("aggregated_by_regime", [])
    for suite_name, header in (("synthetic", "5. Synthetic Degradation Regimes"), ("paired", "6. Real Paired Datasets")):
        s_rows = [r for r in agg_rows if str(r.get("suite", "")) == suite_name and str(r.get("action_mode", "targeted")) == "targeted"]
        if not s_rows:
            continue
        lines.append(f"## {header}\n")
        has_lpips = any(_is_finite_num(r.get("lpips")) for r in s_rows)
        has_musiq = any(_is_finite_num(r.get("musiq")) for r in s_rows)
        hdr = "| Dataset | Regime | Preset | N | PSNR-Y ↑ | SSIM-Y ↑ | " + (
            "LPIPS ↓ | " if has_lpips else "EdgeL1 ↓ | "
        ) + ("MUSIQ ↑ | " if has_musiq else "") + "ΔE76 ↓ | Shp/GT | Latency |"
        sep = "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | " + (":---: | " if has_musiq else "") + ":---: | :---: | :---: |"
        lines.append(hdr)
        lines.append(sep)
        for r in s_rows:
            sec_v = _fmt(r.get("lpips"), 4) if has_lpips else _fmt(r.get("edge_grad_l1"), 4)
            mus_c = f" {_fmt(r.get('musiq'), 2)} |" if has_musiq else ""
            lines.append(
                f"| `{r.get('dataset', '')}` | `{r.get('regime', '')}` | `{r.get('preset', '')}` | "
                f"{int(r.get('n', 0))} | {_fmt(r.get('psnr_y'), 2)} | {_fmt(r.get('ssim_y'), 4)} | "
                f"{sec_v} |{mus_c} {_fmt(r.get('color_delta_e'), 2)} | {_fmt(r.get('sharpness_ratio_vs_gt'), 2)}x | "
                f"{_fmt(r.get('runtime_ms'), 0)} ms |"
            )
        lines.append("")

    # Section 7: Controllability & Orthogonality Audit
    ctrl_rows = summary.get("controllability_summary", [])
    if ctrl_rows:
        lines.append("## 7. Controllability, Orthogonality & Spatial Masking Audit\n")
        lines.append("| Test Category | Scenario | Key Metric(s) |")
        lines.append("| :--- | :--- | :--- |")
        for c in ctrl_rows:
            cat = str(c.get("test_type", ""))
            scen = str(c.get("scenario", ""))
            details = []
            for k in (
                "identity_max_diff_u8",
                "identity_mean_diff_u8",
                "psnr_vs_clean",
                "psnr_vs_selective_target",
                "selectivity_margin_db",
                "fg_psnr_gain_db",
                "bg_leakage_mean_u8",
                "bg_leakage_max_u8",
                "monotonicity_spearman",
            ):
                if _is_finite_num(c.get(k)):
                    details.append(f"`{k}={_fmt(c[k], 3)}`")
            lines.append(f"| `{cat}` | `{scen}` | {', '.join(details)} |")
        lines.append("")

    # Section 8: 2D Sweep Optima
    sw2d = sweet.get("sweep_2d_optima", {})
    if sw2d:
        lines.append("## 8. 2D Hyperparameter Sweet-Spot Sweeps\n")
        for sw_name, info in sorted(sw2d.items()):
            bb = info.get("best_balanced") or {}
            bf = info.get("best_fidelity") or {}
            bp = info.get("best_perceptual") or {}
            lines.append(
                f"- **`{sw_name}`**: Best Balanced=`{bb.get('preset', '—')}` "
                f"(PSNR-Y={_fmt(bb.get('psnr_y'), 2)} dB, LPIPS={_fmt(bb.get('lpips'), 4)}) | "
                f"Best Fidelity=`{bf.get('preset', '—')}` | Best Perceptual=`{bp.get('preset', '—')}`"
            )
        lines.append("")

    # Section 9: Unpaired Wild Photos
    wild_rows = [r for r in agg_rows if str(r.get("suite", "")) == "wild"]
    if wild_rows:
        lines.append("## 9. Unpaired In-the-Wild Photos (No-Reference IQA)\n")
        lines.append("| Preset | N | MUSIQ ↑ | CLIPIQA ↑ | NIQE ↓ | Shp / Input | Mean `|d|` (px) | Latency |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in wild_rows:
            lines.append(
                f"| `{r.get('preset', '')}` | {int(r.get('n', 0))} | {_fmt(r.get('musiq'), 2)} | "
                f"{_fmt(r.get('clipiqa'), 3)} | {_fmt(r.get('niqe'), 2)} | "
                f"{_fmt(r.get('sharpness_ratio_vs_src'), 2)}x | {_fmt(r.get('diff_from_src_u8'), 2)} | "
                f"{_fmt(r.get('runtime_ms'), 0)} ms |"
            )
        lines.append("")

    # Section 10: Literature Reference Benchmarks (Context Only)
    lines.append("## 10. Published Literature Reference Ranges (Context)\n")
    lines.append(
        "> **Methodological Note:** Published numbers below use their respective standardized 512×512 "
        "4× Real-ISR or full-frame deblurring splits. Compare trends (fidelity vs. perceptual balance, "
        "MUSIQ/LPIPS regime, latency) rather than raw apples-to-oranges dB unless evaluated on the exact same split.\n"
    )
    lines.append("| Method | Venue | Steps | Typical Real-ISR (DIV2K-Val / RealSR) | Typical Deblur (GoPro / RealBlur-J) | Controllability |")
    lines.append("| :--- | :---: | :---: | :--- | :--- | :--- |")
    lines.append("| **OSEDiff** | NeurIPS 2024 | 1 | PSNR-Y ~23.7 / 25.1 dB, LPIPS ~0.29, MUSIQ ~67–69 | — (SR only) | None (fixed) |")
    lines.append("| **S3Diff** | arXiv 2024 | 1 | PSNR-Y ~23.5 / 25.2 dB, LPIPS ~0.27, MUSIQ ~68–70 | — (SR only) | Degradation-guided |")
    lines.append("| **PiSA-SR** | CVPR 2025 | 1 | Adjustable Dual-LoRA: PSNR ~23.8–25.6 dB, MUSIQ ~66–70 | — (SR only) | Global fidelity↔realism |")
    lines.append("| **TSD-SR** | CVPR 2025 | 1 | PSNR-Y ~23.0 / 24.8 dB, LPIPS ~0.26, MUSIQ ~71+ | — (SR only) | None (fixed) |")
    lines.append("| **FaithDiff** | CVPR 2025 | Multi | High-fidelity SDXL SR, MUSIQ ~70+, strong structure | — (SR only) | Prompt-guided |")
    lines.append("| **NAFNet / Restormer** | ECCV/CVPR 22 | 1 (CNN/ViT) | — (task-specific) | GoPro ~32.9–33.7 dB, RealBlur-J ~28.3–29.0 dB | None |")
    lines.append("| **InstructIR** | ECCV 2024 | 1 | All-in-one (5–7 tasks) | GoPro ~29.7 dB (all-in-one) | Text instructions |")
    lines.append("| **InstructRestore** | NeurIPS 2025 | Multi | Region-customized diffusion restoration | — | Region masks + text |")
    lines.append("| **CURE** | arXiv 2026 | 1 | Composite degradations | — | Continuous per-task ratios |")
    lines.append("")

    # Section 11: Artifacts Index
    plots = summary.get("plots", [])
    if plots:
        lines.append("## 11. Generated Plots & Visual Artifacts\n")
        for p in plots:
            lines.append(f"- `{p}`")
        lines.append("")

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
