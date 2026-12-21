"""Thread-safe Switchable Shared+Specialist LoRA-MoE for Generator UNet and VAE Encoder.

Provides:
1. Device-scoped `generator_lora_context(lambda_pix, lambda_sem, spatial_action_map=...)`
   with O(1) cached spatial routing maps. Turning `lambda_pix=0, lambda_sem=0` exposes
   the exact frozen base UNet/VAE for target encoding and Stage-2 CSD.
2. Clean `DualLoRALinear` & `DualLoRAConv2d` combining:
   - An always-active shared base branch (`shared_branch`, e.g. `r=20`)
   - Additive slider-routed standard specialist branches (`pix_experts`, e.g. `r=8` each)
   - An optional semantic-detail branch (`sem_branch`, Stage 2)
"""

from contextlib import contextmanager
import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


_LORA_FUSED = os.environ.get("LORA_FUSED", "1") != "0"
_LORA_MULTI_EXPERT_NORM = True
_LORA_MULTI_EXPERT_BETA = 0.35


def set_lora_fusion(enabled: bool) -> None:
    """Toggle fused (concatenated) LoRA-MoE branch execution (identical math, far fewer kernels)."""
    global _LORA_FUSED
    _LORA_FUSED = bool(enabled)


def set_lora_multi_expert_norm(enabled: bool, beta: float = 0.35) -> None:
    """Toggle sub-linear multi-expert gain normalization (1 + beta * ln(sum_r)) / sum_r for sum_r > 1."""
    global _LORA_MULTI_EXPERT_NORM, _LORA_MULTI_EXPERT_BETA
    _LORA_MULTI_EXPERT_NORM = bool(enabled)
    _LORA_MULTI_EXPERT_BETA = max(0.0, float(beta))


def infer_module_dtype(mod: nn.Module, fallback: torch.dtype = torch.float32) -> torch.dtype:
    """Safe dtype lookup across wrapped UNet / VAE modules."""
    conv_in = getattr(mod, "conv_in", None)
    if conv_in is not None and getattr(conv_in, "weight", None) is not None:
        return conv_in.weight.dtype
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor):
        return w.dtype
    try:
        return next(mod.parameters()).dtype
    except StopIteration:
        pass
    try:
        return next(mod.buffers()).dtype
    except StopIteration:
        return fallback


def infer_module_device(mod: nn.Module) -> torch.device:
    """Safe device lookup across wrapped UNet / VAE modules."""
    conv_in = getattr(mod, "conv_in", None)
    if conv_in is not None and getattr(conv_in, "weight", None) is not None:
        return conv_in.weight.device
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor):
        return w.device
    try:
        return next(mod.parameters()).device
    except StopIteration:
        pass
    try:
        return next(mod.buffers()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


_LoRAStateTuple = Tuple[float, float, Optional[torch.Tensor]]
_DEFAULT_LORA_STATE: _LoRAStateTuple = (1.0, 0.65, None)
_LORA_STATE_BY_DEVICE: Dict[str, _LoRAStateTuple] = {}
_DEFAULT_LORA_BUNDLE: Optional[Dict] = None
_LORA_BUNDLE_BY_DEVICE: Dict[str, Optional[Dict]] = {}
_INFERENCE_ACTIVE_CACHE_BY_DEVICE: Dict[str, Dict[Tuple[int, ...], bool]] = {}


def _is_compiling() -> bool:
    """True while TorchDynamo is tracing a compiled graph (compile-time constant, zero runtime overhead)."""
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and hasattr(compiler, "is_compiling"):
        return bool(compiler.is_compiling())
    dynamo = getattr(torch, "_dynamo", None)
    if dynamo is not None and hasattr(dynamo, "is_compiling"):
        return bool(dynamo.is_compiling())
    return False


def _is_autocast_active(device_type: str) -> bool:
    """True when torch.amp.autocast is active for `cuda`, `xla` (TPU), or `cpu`."""
    if device_type in ("cuda", "xla", "cpu"):
        try:
            return bool(torch.is_autocast_enabled(device_type))
        except TypeError:
            pass
    return bool(torch.is_autocast_enabled())


def _resolve_device_key(
    device: Optional[torch.device] = None,
    tensor: Optional[torch.Tensor] = None,
) -> Optional[str]:
    """Normalize a torch.device (e.g. 'cuda' -> 'cuda:0', 'xla:0') so forward and autograd threads match."""
    dev = device if device is not None else (tensor.device if tensor is not None else None)
    if dev is None:
        return None
    if isinstance(dev, str):
        dev = torch.device(dev)
    if dev.type == "cuda":
        idx = torch.cuda.current_device() if dev.index is None else dev.index
        return f"cuda:{idx}"
    if dev.type == "xla":
        return f"xla:{dev.index}" if dev.index is not None else "xla"
    return dev.type


def _build_lora_runtime_bundle(
    lambda_pix: float,
    lambda_sem: float,
    spatial_action_map: Optional[torch.Tensor],
    device: Optional[torch.device] = None,
    prev_state: Optional[_LoRAStateTuple] = None,
    prev_bundle: Optional[Dict] = None,
) -> Dict:
    """Eagerly precompute 1D scale tensors + multiscale 2D action pyramid outside compiled UNet/VAE graphs.

    Uses only plain Python dicts/tuples/tensors so TorchDynamo lifts pyramid tensors as clean graph inputs
    with zero graph breaks, zero raw-pointer guards, and zero recompilations across continuous `detail_scale`.
    """
    dev = None
    if spatial_action_map is not None:
        dev = spatial_action_map.device
    if device is not None:
        dev = torch.device(device) if isinstance(device, str) else device
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())

    lp_f = float(lambda_pix)
    ls_f = float(lambda_sem)
    pix_active = bool(abs(lp_f) >= 1e-6)
    sem_active = bool(abs(ls_f) >= 1e-6)
    lam_pix_t = torch.tensor([lp_f], device=dev, dtype=torch.float32) if dev is not None else None
    lam_sem_t = torch.tensor([ls_f], device=dev, dtype=torch.float32) if dev is not None else None

    if spatial_action_map is None:
        reuse_cache = (
            prev_state is not None
            and prev_bundle is not None
            and prev_state[2] is None
            and prev_state[0] == lp_f
            and prev_state[1] == ls_f
        )
        return {
            "pix_active": pix_active,
            "sem_active": sem_active,
            "lam_pix_t": lam_pix_t,
            "lam_sem_t": lam_sem_t,
            "h_img": 0,
            "w_img": 0,
            "a_abs": None,
            "a_peak": None,
            "levels": None,
            "rank_scale_cache": prev_bundle["rank_scale_cache"] if reuse_cache else {},
        }

    if (
        prev_state is not None
        and prev_bundle is not None
        and prev_state[2] is spatial_action_map
        and prev_bundle.get("levels") is not None
        and (dev is None or prev_bundle["a_abs"].device == dev)
    ):
        same_scales = (prev_state[0] == lp_f) and (prev_state[1] == ls_f)
        return {
            "pix_active": pix_active,
            "sem_active": sem_active,
            "lam_pix_t": lam_pix_t,
            "lam_sem_t": lam_sem_t,
            "h_img": prev_bundle["h_img"],
            "w_img": prev_bundle["w_img"],
            "a_abs": prev_bundle["a_abs"],
            "a_peak": prev_bundle["a_peak"],
            "levels": prev_bundle["levels"],
            "rank_scale_cache": prev_bundle["rank_scale_cache"] if same_scales else {},
        }

    a_map = spatial_action_map.detach().float()
    if dev is not None and a_map.device != dev:
        a_map = a_map.to(dev)
    a_abs = a_map.abs().clamp_(0.0, 1.0)
    a_peak = a_abs.amax(dim=(2, 3))
    h_img, w_img = int(a_abs.shape[-2]), int(a_abs.shape[-1])
    levels: Dict[Tuple[int, int], torch.Tensor] = {(h_img, w_img): a_abs}

    starts = [(h_img, w_img)]
    if h_img >= 8 and w_img >= 8:
        starts.append((h_img // 8, w_img // 8))
        starts.append(((h_img + 7) // 8, (w_img + 7) // 8))

    for sh, sw in starts:
        ch, cw = sh, sw
        for _ in range(7):
            if (ch, cw) not in levels and ch >= 1 and cw >= 1:
                levels[(ch, cw)] = F.interpolate(a_abs, size=(ch, cw), mode="area")
            if ch <= 2 and cw <= 2:
                break
            ch = (ch + 1) // 2
            cw = (cw + 1) // 2

        fh, fw = sh, sw
        for _ in range(7):
            if (fh, fw) not in levels and fh >= 1 and fw >= 1:
                levels[(fh, fw)] = F.interpolate(a_abs, size=(fh, fw), mode="area")
            if fh <= 2 and fw <= 2:
                break
            fh = max(1, fh // 2)
            fw = max(1, fw // 2)

    return {
        "pix_active": pix_active,
        "sem_active": sem_active,
        "lam_pix_t": lam_pix_t,
        "lam_sem_t": lam_sem_t,
        "h_img": h_img,
        "w_img": w_img,
        "a_abs": a_abs,
        "a_peak": a_peak,
        "levels": levels,
        "rank_scale_cache": {},
    }


def _get_generator_lora_state(device: Optional[torch.device] = None) -> _LoRAStateTuple:
    if device is not None:
        key = _resolve_device_key(device=device)
        if key is not None and key in _LORA_STATE_BY_DEVICE:
            return _LORA_STATE_BY_DEVICE[key]
    return _DEFAULT_LORA_STATE


def _get_lora_runtime_bundle(device: Optional[torch.device] = None) -> Optional[Dict]:
    if device is not None:
        key = _resolve_device_key(device=device)
        if key is not None and key in _LORA_BUNDLE_BY_DEVICE:
            return _LORA_BUNDLE_BY_DEVICE[key]
    return _DEFAULT_LORA_BUNDLE


def set_generator_lora_state(
    lambda_pix: float = 1.0,
    lambda_sem: float = 0.65,
    device: Optional[torch.device] = None,
    spatial_action_map: Optional[torch.Tensor] = None,
) -> None:
    """Persist device-scoped Dual-LoRA scales & precomputed spatial slider pyramid across forward + autograd."""
    global _DEFAULT_LORA_STATE, _DEFAULT_LORA_BUNDLE
    state: _LoRAStateTuple = (float(lambda_pix), float(lambda_sem), spatial_action_map)
    key = _resolve_device_key(device=device, tensor=spatial_action_map)
    if key is not None:
        prev_st = _LORA_STATE_BY_DEVICE.get(key)
        prev_bd = _LORA_BUNDLE_BY_DEVICE.get(key)
        bundle = _build_lora_runtime_bundle(
            lambda_pix, lambda_sem, spatial_action_map, device=device, prev_state=prev_st, prev_bundle=prev_bd
        )
        _LORA_STATE_BY_DEVICE[key] = state
        _LORA_BUNDLE_BY_DEVICE[key] = bundle
        if prev_st is None or prev_st[2] is not spatial_action_map:
            _INFERENCE_ACTIVE_CACHE_BY_DEVICE.pop(key, None)
    else:
        bundle = _build_lora_runtime_bundle(
            lambda_pix,
            lambda_sem,
            spatial_action_map,
            device=device,
            prev_state=_DEFAULT_LORA_STATE,
            prev_bundle=_DEFAULT_LORA_BUNDLE,
        )
        _DEFAULT_LORA_STATE = state
        _DEFAULT_LORA_BUNDLE = bundle
        _INFERENCE_ACTIVE_CACHE_BY_DEVICE.clear()


def clear_generator_lora_state(device: Optional[torch.device] = None) -> None:
    """Release device-scoped Dual-LoRA state and precomputed pyramids after backward completes."""
    global _DEFAULT_LORA_STATE, _DEFAULT_LORA_BUNDLE
    if device is not None:
        key = _resolve_device_key(device=device)
        if key is not None:
            _LORA_STATE_BY_DEVICE.pop(key, None)
            _LORA_BUNDLE_BY_DEVICE.pop(key, None)
            _INFERENCE_ACTIVE_CACHE_BY_DEVICE.pop(key, None)
            return
    _LORA_STATE_BY_DEVICE.clear()
    _LORA_BUNDLE_BY_DEVICE.clear()
    _INFERENCE_ACTIVE_CACHE_BY_DEVICE.clear()
    _DEFAULT_LORA_STATE = (1.0, 0.65, None)
    _DEFAULT_LORA_BUNDLE = None


@contextmanager
def generator_lora_context(
    lambda_pix: float = 1.0,
    lambda_sem: float = 0.65,
    device: Optional[torch.device] = None,
    spatial_action_map: Optional[torch.Tensor] = None,
):
    """Scoped context manager setting device-scoped Dual-LoRA scales and precomputed spatial routing pyramid."""
    global _DEFAULT_LORA_STATE, _DEFAULT_LORA_BUNDLE
    state: _LoRAStateTuple = (float(lambda_pix), float(lambda_sem), spatial_action_map)
    key = _resolve_device_key(device=device, tensor=spatial_action_map)
    if key is not None:
        had_key = key in _LORA_STATE_BY_DEVICE
        prev_val = _LORA_STATE_BY_DEVICE.get(key)
        prev_bundle = _LORA_BUNDLE_BY_DEVICE.get(key)
        same_map = prev_val is not None and prev_val[2] is spatial_action_map
        prev_act_cache = _INFERENCE_ACTIVE_CACHE_BY_DEVICE.get(key) if same_map else _INFERENCE_ACTIVE_CACHE_BY_DEVICE.pop(key, None)
        bundle = _build_lora_runtime_bundle(
            lambda_pix, lambda_sem, spatial_action_map, device=device, prev_state=prev_val, prev_bundle=prev_bundle
        )
        _LORA_STATE_BY_DEVICE[key] = state
        _LORA_BUNDLE_BY_DEVICE[key] = bundle
        try:
            yield
        finally:
            if not same_map:
                _INFERENCE_ACTIVE_CACHE_BY_DEVICE.pop(key, None)
                if prev_act_cache is not None:
                    _INFERENCE_ACTIVE_CACHE_BY_DEVICE[key] = prev_act_cache
            if had_key and prev_val is not None:
                _LORA_STATE_BY_DEVICE[key] = prev_val
                _LORA_BUNDLE_BY_DEVICE[key] = prev_bundle
            else:
                _LORA_STATE_BY_DEVICE.pop(key, None)
                _LORA_BUNDLE_BY_DEVICE.pop(key, None)
    else:
        prev_default = _DEFAULT_LORA_STATE
        prev_def_bundle = _DEFAULT_LORA_BUNDLE
        prev_map = dict(_LORA_STATE_BY_DEVICE)
        prev_bmap = dict(_LORA_BUNDLE_BY_DEVICE)
        prev_all_act = dict(_INFERENCE_ACTIVE_CACHE_BY_DEVICE)
        bundle = _build_lora_runtime_bundle(
            lambda_pix,
            lambda_sem,
            spatial_action_map,
            device=device,
            prev_state=prev_default,
            prev_bundle=prev_def_bundle,
        )
        _LORA_STATE_BY_DEVICE.clear()
        _LORA_BUNDLE_BY_DEVICE.clear()
        _INFERENCE_ACTIVE_CACHE_BY_DEVICE.clear()
        _DEFAULT_LORA_STATE = state
        _DEFAULT_LORA_BUNDLE = bundle
        try:
            yield
        finally:
            _LORA_STATE_BY_DEVICE.clear()
            _LORA_STATE_BY_DEVICE.update(prev_map)
            _LORA_BUNDLE_BY_DEVICE.clear()
            _LORA_BUNDLE_BY_DEVICE.update(prev_bmap)
            _INFERENCE_ACTIVE_CACHE_BY_DEVICE.clear()
            _INFERENCE_ACTIVE_CACHE_BY_DEVICE.update(prev_all_act)
            _DEFAULT_LORA_STATE = prev_default
            _DEFAULT_LORA_BUNDLE = prev_def_bundle


def resolve_expert_specs(
    expert_specs: Optional[Sequence[Dict]],
    degradation_types: Optional[Sequence[str]],
    signed_types: Optional[Sequence[str]] = ("exposure", "warmth"),
    default_rank: int = 8,
) -> List[Dict]:
    """Resolve `LORA_EXPERT_SPECS` into concrete `[{"name", "indices", "rank"}]` specs."""
    if not expert_specs or not degradation_types:
        return []
    deg_list = list(degradation_types)
    signed_set = set(signed_types or ())
    name_to_idx = {n: i for i, n in enumerate(deg_list)}

    resolved: List[Dict] = []
    covered_indices = set()
    for raw in expert_specs:
        exp_name = str(raw.get("name", f"expert_{len(resolved)}"))
        sliders = list(raw.get("sliders", []))
        indices = [name_to_idx[s] for s in sliders if s in name_to_idx]
        if not indices:
            continue
        covered_indices.update(indices)
        erank = max(2, int(raw.get("rank", default_rank)))
        resolved.append({"name": exp_name, "indices": indices, "rank": erank})

    unassigned = [
        i for i, n in enumerate(deg_list) if (n not in signed_set) and (i not in covered_indices)
    ]
    if unassigned:
        resolved.append({"name": "extra_specialist", "indices": unassigned, "rank": max(2, int(default_rank))})
    return resolved


def _select_action_channels_max(t: torch.Tensor, indices: Tuple[int, ...]) -> torch.Tensor:
    """Max-reduce action channels `indices` along dim=1 (`keepdim=True`) with zero host-device syncs."""
    n_idx = len(indices)
    if n_idx == 1:
        i0 = indices[0]
        return t[:, i0 : i0 + 1]
    if indices[-1] - indices[0] + 1 == n_idx and all(indices[k] == indices[0] + k for k in range(n_idx)):
        return t[:, indices[0] : indices[-1] + 1].amax(dim=1, keepdim=True)
    out = t[:, indices[0] : indices[0] + 1]
    for idx_c in indices[1:]:
        out = torch.maximum(out, t[:, idx_c : idx_c + 1])
    return out


def _get_pyramid_action_level(
    spatial_action_map: torch.Tensor,
    target_hw: Tuple[int, int],
    batch_size: int,
    device: torch.device,
    bundle: Optional[Dict] = None,
) -> Optional[torch.Tensor]:
    """Read `(B, K, H_f, W_f)` level from the precomputed pyramid (zero dict mutation under `torch.compile`)."""
    a_local = None
    if bundle is not None:
        levels = bundle.get("levels")
        if levels is not None:
            a_local = levels.get(target_hw)
        if a_local is None and bundle.get("a_abs") is not None:
            a_abs = bundle["a_abs"]
            if a_abs.device != device:
                a_abs = a_abs.to(device)
            a_local = F.interpolate(a_abs, size=target_hw, mode="area") if a_abs.shape[-2:] != target_hw else a_abs
            if levels is not None and not _is_compiling():
                levels[target_hw] = a_local

    if a_local is None:
        a_map = spatial_action_map.detach().float()
        if a_map.device != device:
            a_map = a_map.to(device)
        a_abs = a_map.abs().clamp(0.0, 1.0)
        a_local = F.interpolate(a_abs, size=target_hw, mode="area") if a_abs.shape[-2:] != target_hw else a_abs

    if a_local.device != device:
        a_local = a_local.to(device)
    if a_local.shape[0] != batch_size:
        if batch_size % max(1, a_local.shape[0]) == 0:
            a_local = a_local.repeat_interleave(batch_size // a_local.shape[0], dim=0)
        else:
            return None
    return a_local


def _compute_conv_expert_route(
    spatial_action_map: Optional[torch.Tensor],
    indices: Tuple[int, ...],
    target_hw: Tuple[int, int],
    batch_size: int,
    device: torch.device,
    bundle: Optional[Dict] = None,
) -> torch.Tensor:
    """Compute [B, 1, H_f, W_f] continuous slider routing weight (100% Dynamo-traceable, zero graph breaks)."""
    if spatial_action_map is None or not indices:
        return torch.ones((batch_size, 1, 1, 1), device=device, dtype=torch.float32)

    a_local = _get_pyramid_action_level(spatial_action_map, target_hw, batch_size, device, bundle=bundle)
    if a_local is None:
        return torch.ones((batch_size, 1, 1, 1), device=device, dtype=torch.float32)
    return _select_action_channels_max(a_local, indices)


def _route_is_active(
    spatial_action_map: Optional[torch.Tensor],
    indices: Tuple[int, ...],
    device: torch.device,
) -> bool:
    """True if any slider in `indices` is non-zero anywhere in the map (used only in eager eval mode)."""
    if spatial_action_map is None or not indices:
        return True
    dev_key = _resolve_device_key(device=device) or "default"
    idx_key = tuple(indices)
    bundle = _get_lora_runtime_bundle(device)
    state = _get_generator_lora_state(device)
    use_ctx_cache = bundle is not None and state[2] is spatial_action_map
    if use_ctx_cache:
        act_cache = _INFERENCE_ACTIVE_CACHE_BY_DEVICE.setdefault(dev_key, {})
        cached = act_cache.get(idx_key)
        if cached is not None:
            return bool(cached)
        a_peak = bundle.get("a_peak")
        if a_peak is not None:
            peak_val = float(_select_action_channels_max(a_peak, idx_key).amax().item())
            active = bool(peak_val >= 1e-6)
            act_cache[idx_key] = active
            return active

    a_abs = spatial_action_map.detach().float().abs()
    active = bool(float(_select_action_channels_max(a_abs, idx_key).amax().item()) >= 1e-6)
    if use_ctx_cache:
        _INFERENCE_ACTIVE_CACHE_BY_DEVICE.setdefault(dev_key, {})[idx_key] = active
    return active


def resolve_2d_token_grid(h_img: int, w_img: int, seq_len: int) -> Optional[Tuple[int, int]]:
    """Resolve exact 2D (H_tok, W_tok) spatial grid for UNet/VAE self-attention & FFN sequences.

    Traces exact ceil-halving (`Downsample2D(stride=2)`) and floor-halving spatial pyramids
    from both `(H_img, W_img)` and `(H_img // 8, W_img // 8)` across square and non-square
    aspect ratios. Returns `None` when `seq_len` does not belong to the image's 2D pyramid.
    """
    if seq_len <= 1 or h_img <= 0 or w_img <= 0:
        return None

    # 1. Exact ceil-halving & floor-halving pyramids from image (H, W) and f8 latent base (H//8, W//8)
    starts = [(h_img, w_img)]
    if h_img >= 8 and w_img >= 8:
        starts.append((h_img // 8, w_img // 8))
        starts.append(((h_img + 7) // 8, (w_img + 7) // 8))

    for sh, sw in starts:
        ch, cw = sh, sw
        for _ in range(8):
            if ch * cw == seq_len:
                return (ch, cw)
            if ch <= 1 and cw <= 1:
                break
            ch = (ch + 1) // 2
            cw = (cw + 1) // 2

        fh, fw = sh, sw
        for _ in range(8):
            if fh * fw == seq_len:
                return (fh, fw)
            if fh <= 1 and fw <= 1:
                break
            fh = max(1, fh // 2)
            fw = max(1, fw // 2)

    # 2. Exact uniform integer downsampling ratio
    if (h_img * w_img) % seq_len == 0:
        ratio = int(round(math.sqrt((h_img * w_img) / float(seq_len))))
        if ratio >= 1 and (h_img // ratio) * (w_img // ratio) == seq_len:
            return (h_img // ratio, w_img // ratio)

    return None


def _normalize_multi_expert_routes(routes: List[torch.Tensor]) -> List[torch.Tensor]:
    """Apply smooth sub-linear gain normalization when >1 specialist sliders fire simultaneously.

    Preserves exact 1.0x gain whenever `sum_r <= 1.0` (all single-slider & non-overlapping spatial masks),
    and scales total gain to `1 + beta * ln(sum_r)` when `sum_r > 1.0` so compound/blind-'all' combos
    never blow up UNet activation norms.
    """
    if (not _LORA_MULTI_EXPERT_NORM) or len(routes) <= 1:
        return routes
    sum_r = routes[0]
    for r in routes[1:]:
        sum_r = sum_r + r
    gain = torch.where(
        sum_r > 1.0,
        (1.0 + _LORA_MULTI_EXPERT_BETA * torch.log(sum_r.clamp(min=1.0))) / sum_r.clamp(min=1e-6),
        torch.ones_like(sum_r),
    )
    return [r * gain for r in routes]


def _compute_linear_expert_route(
    spatial_action_map: Optional[torch.Tensor],
    indices: Tuple[int, ...],
    x_shape: Tuple[int, ...],
    device: torch.device,
    allow_2d_spatial: bool = True,
    bundle: Optional[Dict] = None,
) -> torch.Tensor:
    """Compute spatial token [B, N, 1] or non-spatial peak [B, 1, 1] slider routing weight (zero graph breaks)."""
    bsz = x_shape[0]
    ndim = len(x_shape)
    ones_shape = (bsz, 1) if ndim == 2 else (bsz, 1, 1)
    if spatial_action_map is None or not indices:
        return torch.ones(ones_shape, device=device, dtype=torch.float32)

    seq_len = x_shape[1] if ndim == 3 else 0
    h_img = bundle["h_img"] if (bundle is not None and bundle.get("h_img")) else int(spatial_action_map.shape[-2])
    w_img = bundle["w_img"] if (bundle is not None and bundle.get("w_img")) else int(spatial_action_map.shape[-1])
    if allow_2d_spatial and ndim == 3 and seq_len > 1:
        grid_hw = resolve_2d_token_grid(h_img, w_img, seq_len)
        if grid_hw is not None:
            r_2d = _compute_conv_expert_route(
                spatial_action_map, indices, grid_hw, bsz, device, bundle=bundle
            )
            return r_2d.flatten(2).transpose(1, 2).contiguous()

    # Non-spatial sequences (e.g. 77-token cross-attention to_k / to_v): use spatial peak without mask-area dilution
    a_peak = bundle.get("a_peak") if bundle is not None else None
    if a_peak is not None:
        if a_peak.device != device:
            a_peak = a_peak.to(device)
        if a_peak.shape[0] != bsz:
            if bsz % max(1, a_peak.shape[0]) == 0:
                a_peak = a_peak.repeat_interleave(bsz // a_peak.shape[0], dim=0)
            else:
                return torch.ones(ones_shape, device=device, dtype=torch.float32)
        glob_w = _select_action_channels_max(a_peak, indices).clamp(0.0, 1.0)
    else:
        a_full = _get_pyramid_action_level(spatial_action_map, (h_img, w_img), bsz, device, bundle=bundle)
        if a_full is None:
            return torch.ones(ones_shape, device=device, dtype=torch.float32)
        glob_w = _select_action_channels_max(a_full, indices).amax(dim=(2, 3)).clamp(0.0, 1.0)
    return glob_w if ndim == 2 else glob_w.unsqueeze(1)


class _LoRABranch(nn.Module):
    """Standard low-rank LoRA branch supporting both Linear and Conv2d layers."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        rank: int,
        alpha: float,
        is_conv: bool = False,
        kernel_size=1,
        padding=0,
        stride=1,
        dilation=1,
        device=None,
    ):
        super().__init__()
        self.rank = max(1, int(rank))
        self.scaling = float(alpha) / float(self.rank)
        if is_conv:
            self.down = nn.Conv2d(
                in_dim,
                self.rank,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
                device=device,
                dtype=torch.float32,
            )
            self.up = nn.Conv2d(
                self.rank,
                out_dim,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
                device=device,
                dtype=torch.float32,
            )
        else:
            self.down = nn.Linear(in_dim, self.rank, bias=False, device=device, dtype=torch.float32)
            self.up = nn.Linear(self.rank, out_dim, bias=False, device=device, dtype=torch.float32)

        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x if _is_autocast_active(x.device.type) else x.to(self.down.weight.dtype)
        return self.up(self.down(x_in)) * self.scaling


def _build_linear_rank_scale(
    sig: Tuple[Tuple[int, float, Tuple[int, ...], bool], ...],
    x_shape: Tuple[int, ...],
    allow_2d: bool,
    spatial_map: Optional[torch.Tensor],
    lp_scale,
    ls_scale,
    device: torch.device,
    target_dtype: torch.dtype,
    bundle: Optional[Dict] = None,
) -> torch.Tensor:
    """Build ONE pre-normalized `[B, N_eff, R_tot]` (or `[B, R_tot]`) rank-scale tensor cached per resolution."""
    bsz = x_shape[0]
    ndim = len(x_shape)
    pix_exp_slots = [i for i, (_r, _s, idx, is_sem) in enumerate(sig) if (not is_sem and idx)]
    raw_routes = [
        _compute_linear_expert_route(
            spatial_map, sig[i][2], x_shape, device, allow_2d_spatial=allow_2d, bundle=bundle
        )
        for i in pix_exp_slots
    ]
    norm_routes = _normalize_multi_expert_routes(raw_routes)
    pix_route_map = {slot_i: r for slot_i, r in zip(pix_exp_slots, norm_routes)}

    branch_coefs = []
    max_seq = 1
    for i, (_r, scaling, idx, is_sem) in enumerate(sig):
        base_s = ls_scale if is_sem else lp_scale
        if not is_sem and idx:
            c = pix_route_map[i] * (base_s * scaling)
        elif is_sem and idx and spatial_map is not None:
            sem_r = _compute_linear_expert_route(
                spatial_map, idx, x_shape, device, allow_2d_spatial=allow_2d, bundle=bundle
            )
            c = sem_r * (base_s * scaling)
        else:
            if isinstance(base_s, torch.Tensor):
                c = base_s * scaling
            else:
                c = torch.full((1,), float(base_s) * float(scaling), device=device, dtype=torch.float32)
        if ndim == 3 and isinstance(c, torch.Tensor) and c.ndim == 3 and c.shape[1] > max_seq:
            max_seq = int(c.shape[1])
        branch_coefs.append(c)

    parts = []
    if ndim == 2:
        for (rank, _s, _idx, _is_sem), c in zip(sig, branch_coefs):
            if c.ndim == 1:
                c = c.view(1, 1)
            parts.append(c.expand(bsz, rank))
        return torch.cat(parts, dim=-1).to(dtype=target_dtype)

    for (rank, _s, _idx, _is_sem), c in zip(sig, branch_coefs):
        if c.ndim == 1:
            c = c.view(1, 1, 1)
        elif c.ndim == 2:
            c = c.unsqueeze(1)
        parts.append(c.expand(bsz, max_seq, rank))
    return torch.cat(parts, dim=-1).to(dtype=target_dtype)


def _build_conv_rank_scale(
    sig: Tuple[Tuple[int, float, Tuple[int, ...], bool], ...],
    bsz: int,
    target_hw: Tuple[int, int],
    spatial_map: Optional[torch.Tensor],
    lp_scale,
    ls_scale,
    device: torch.device,
    target_dtype: torch.dtype,
    channels_last: bool = False,
    bundle: Optional[Dict] = None,
) -> torch.Tensor:
    """Build ONE pre-normalized `[B, R_tot, H_eff, W_eff]` rank-scale tensor cached per resolution."""
    pix_exp_slots = [i for i, (_r, _s, idx, is_sem) in enumerate(sig) if (not is_sem and idx)]
    raw_routes = [
        _compute_conv_expert_route(spatial_map, sig[i][2], target_hw, bsz, device, bundle=bundle)
        for i in pix_exp_slots
    ]
    norm_routes = _normalize_multi_expert_routes(raw_routes)
    pix_route_map = {slot_i: r for slot_i, r in zip(pix_exp_slots, norm_routes)}

    branch_coefs = []
    eff_h, eff_w = 1, 1
    for i, (_r, scaling, idx, is_sem) in enumerate(sig):
        base_s = ls_scale if is_sem else lp_scale
        if not is_sem and idx:
            c = pix_route_map[i] * (base_s * scaling)
        elif is_sem and idx and spatial_map is not None:
            sem_r = _compute_conv_expert_route(spatial_map, idx, target_hw, bsz, device, bundle=bundle)
            c = sem_r * (base_s * scaling)
        else:
            if isinstance(base_s, torch.Tensor):
                c = base_s * scaling
            else:
                c = torch.full((1, 1, 1, 1), float(base_s) * float(scaling), device=device, dtype=torch.float32)
        if c.ndim == 4:
            if c.shape[2] > eff_h:
                eff_h = int(c.shape[2])
            if c.shape[3] > eff_w:
                eff_w = int(c.shape[3])
        branch_coefs.append(c)

    parts = []
    for (rank, _s, _idx, _is_sem), c in zip(sig, branch_coefs):
        if c.ndim == 1:
            c = c.view(1, 1, 1, 1)
        parts.append(c.expand(bsz, rank, eff_h, eff_w))
    scale_t = torch.cat(parts, dim=1).to(dtype=target_dtype)
    if channels_last and eff_h > 1 and eff_w > 1:
        scale_t = scale_t.to(memory_format=torch.channels_last)
    return scale_t


def _fused_linear_lora(x: torch.Tensor, branches) -> torch.Tensor:
    """Fused multi-branch linear LoRA: one down matmul, per-branch scaling, one up matmul."""
    if len(branches) == 1:
        w_down = branches[0][0].down.weight
        w_up = branches[0][0].up.weight
    else:
        w_down = torch.cat([b.down.weight for b, _ in branches], dim=0)
        w_up = torch.cat([b.up.weight for b, _ in branches], dim=1)
    x_in = x if _is_autocast_active(x.device.type) else x.to(w_down.dtype)
    h = F.linear(x_in, w_down)
    ranks = [b.rank for b, _ in branches]
    chunks = h.split(ranks, dim=-1)
    scaled = [
        c * (coef if isinstance(coef, float) else coef.to(c.dtype))
        for c, (_, coef) in zip(chunks, branches)
    ]
    h = scaled[0] if len(scaled) == 1 else torch.cat(scaled, dim=-1)
    return F.linear(h, w_up)


def _fused_conv_lora(x: torch.Tensor, branches, target_hw) -> torch.Tensor:
    """Fused multi-branch Conv2d LoRA: one down conv, per-branch scaling, one 1x1 up conv."""
    d0 = branches[0][0].down
    if len(branches) == 1:
        w_down = d0.weight
        w_up = branches[0][0].up.weight
    else:
        w_down = torch.cat([b.down.weight for b, _ in branches], dim=0)
        w_up = torch.cat([b.up.weight for b, _ in branches], dim=1)
    x_in = x if _is_autocast_active(x.device.type) else x.to(w_down.dtype)
    h = F.conv2d(x_in, w_down, None, d0.stride, d0.padding, d0.dilation)
    if h.shape[-2:] != tuple(target_hw):
        h = F.interpolate(h, size=target_hw, mode="bilinear", align_corners=False)
    ranks = [b.rank for b, _ in branches]
    chunks = h.split(ranks, dim=1)
    scaled = [
        c * (coef if isinstance(coef, float) else coef.to(c.dtype))
        for c, (_, coef) in zip(chunks, branches)
    ]
    h = scaled[0] if len(scaled) == 1 else torch.cat(scaled, dim=1)
    return F.conv2d(h, w_up)


class DualLoRALinear(nn.Module):
    """Frozen nn.Linear wrapped with Shared Base LoRA + optional Specialists + Task-Routed Semantic LoRA."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 16,
        alpha: float = 16.0,
        expert_specs: Optional[Sequence[Dict]] = None,
        sem_rank: int = 0,
        sem_alpha: float = 0.0,
        sem_indices: Optional[Sequence[int]] = None,
        is_cross_kv: bool = False,
    ):
        super().__init__()
        self.base = base_linear
        self.is_cross_kv = bool(is_cross_kv)
        for p in self.base.parameters():
            p.requires_grad = False

        device = base_linear.weight.device
        in_f, out_f = base_linear.in_features, base_linear.out_features
        if int(rank) > 0:
            self.shared_branch: Optional[_LoRABranch] = _LoRABranch(
                in_f, out_f, rank=int(rank), alpha=alpha, is_conv=False, device=device
            )
        else:
            self.shared_branch = None

        self.expert_indices: Dict[str, Tuple[int, ...]] = {}
        self.pix_experts = nn.ModuleDict()
        for sp in expert_specs or ():
            ename = str(sp["name"])
            erank = max(2, int(sp.get("rank", 8)))
            self.expert_indices[ename] = tuple(int(i) for i in sp.get("indices", []))
            self.pix_experts[ename] = _LoRABranch(
                in_f, out_f, rank=erank, alpha=float(erank), is_conv=False, device=device
            )

        self.sem_indices: Tuple[int, ...] = tuple(int(i) for i in sem_indices) if sem_indices else ()
        if int(sem_rank) > 0:
            self.sem_branch: Optional[_LoRABranch] = _LoRABranch(
                in_f, out_f, rank=int(sem_rank), alpha=float(sem_alpha), is_conv=False, device=device
            )
        else:
            self.sem_branch = None
        self._expert_list: Tuple[Tuple[str, _LoRABranch, Tuple[int, ...]], ...] = tuple(
            (ename, self.pix_experts[ename], self.expert_indices[ename]) for ename in self.pix_experts
        )

    def pixel_parameters(self) -> List[nn.Parameter]:
        shared_p = list(self.shared_branch.parameters()) if self.shared_branch is not None else []
        return shared_p + list(self.pix_experts.parameters())

    def semantic_parameters(self) -> List[nn.Parameter]:
        return list(self.sem_branch.parameters()) if self.sem_branch is not None else []

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    def _forward_unfused(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        lam_pix: float,
        lam_sem: float,
        spatial_map: Optional[torch.Tensor],
        bundle: Optional[Dict] = None,
    ) -> torch.Tensor:
        skip_zero_branches = (
            (not (self.training and torch.is_grad_enabled()))
            and (not _is_compiling())
            and (x.device.type != "xla")
        )
        delta = None
        allow_2d = not self.is_cross_kv
        if abs(lam_pix) >= 1e-6 and (self.shared_branch is not None or len(self.pix_experts) > 0):
            pix_sum = self.shared_branch(x) if self.shared_branch is not None else None
            active_exps = []
            raw_routes = []
            for ename, expert in self.pix_experts.items():
                if skip_zero_branches and not _route_is_active(spatial_map, self.expert_indices[ename], x.device):
                    continue
                route_w = _compute_linear_expert_route(
                    spatial_map,
                    self.expert_indices[ename],
                    tuple(x.shape),
                    x.device,
                    allow_2d_spatial=allow_2d,
                    bundle=bundle,
                )
                active_exps.append(expert)
                raw_routes.append(route_w)
            norm_routes = _normalize_multi_expert_routes(raw_routes)
            for expert, route_w in zip(active_exps, norm_routes):
                exp_out = expert(x)
                exp_term = exp_out * route_w.to(exp_out.dtype)
                pix_sum = exp_term if pix_sum is None else (pix_sum + exp_term)
            if pix_sum is not None:
                delta = float(lam_pix) * pix_sum

        sem_grad_active = (
            self.sem_branch is not None
            and not skip_zero_branches
            and self.sem_branch.down.weight.requires_grad
        )
        if self.sem_branch is not None and (abs(lam_sem) >= 1e-6 or sem_grad_active):
            if self.sem_indices and spatial_map is not None:
                sem_route = _compute_linear_expert_route(
                    spatial_map,
                    self.sem_indices,
                    tuple(x.shape),
                    x.device,
                    allow_2d_spatial=allow_2d,
                    bundle=bundle,
                )
                if not (skip_zero_branches and not _route_is_active(spatial_map, self.sem_indices, x.device)):
                    sem_out = self.sem_branch(x)
                    sem_d = float(lam_sem) * sem_out * sem_route.to(sem_out.dtype)
                    delta = sem_d if delta is None else (delta + sem_d)
            else:
                sem_d = float(lam_sem) * self.sem_branch(x)
                delta = sem_d if delta is None else (delta + sem_d)
        return out if delta is None else (out + delta.to(out.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        lam_pix, lam_sem, spatial_map = _get_generator_lora_state(x.device)
        bundle = _get_lora_runtime_bundle(x.device)
        pix_active = bundle["pix_active"] if bundle is not None else (abs(lam_pix) >= 1e-6)
        sem_active = bundle["sem_active"] if bundle is not None else (abs(lam_sem) >= 1e-6)
        sem_grad_active = (
            self.sem_branch is not None
            and self.training
            and torch.is_grad_enabled()
            and self.sem_branch.down.weight.requires_grad
        )
        if not pix_active and not sem_active and not sem_grad_active:
            return out
        if not _LORA_FUSED:
            return self._forward_unfused(x, out, lam_pix, lam_sem, spatial_map, bundle=bundle)

        skip_zero_branches = (
            (not (self.training and torch.is_grad_enabled()))
            and (not _is_compiling())
            and (x.device.type != "xla")
        )
        allow_2d = not self.is_cross_kv
        lp_scale = (
            bundle["lam_pix_t"]
            if (bundle is not None and bundle.get("lam_pix_t") is not None and bundle["lam_pix_t"].device == x.device)
            else float(lam_pix)
        )
        ls_scale = (
            bundle["lam_sem_t"]
            if (bundle is not None and bundle.get("lam_sem_t") is not None and bundle["lam_sem_t"].device == x.device)
            else float(lam_sem)
        )

        active_branches: List[_LoRABranch] = []
        sig_list: List[Tuple[int, float, Tuple[int, ...], bool]] = []
        if pix_active:
            if self.shared_branch is not None:
                active_branches.append(self.shared_branch)
                sig_list.append((self.shared_branch.rank, self.shared_branch.scaling, (), False))
            for _ename, expert, e_idx in self._expert_list:
                if skip_zero_branches and not _route_is_active(spatial_map, e_idx, x.device):
                    continue
                active_branches.append(expert)
                sig_list.append((expert.rank, expert.scaling, e_idx, False))

        if self.sem_branch is not None and (sem_active or sem_grad_active):
            if self.sem_indices and spatial_map is not None:
                if not (skip_zero_branches and not _route_is_active(spatial_map, self.sem_indices, x.device)):
                    active_branches.append(self.sem_branch)
                    sig_list.append((self.sem_branch.rank, self.sem_branch.scaling, self.sem_indices, True))
            else:
                active_branches.append(self.sem_branch)
                sig_list.append((self.sem_branch.rank, self.sem_branch.scaling, (), True))

        if not active_branches:
            return out

        if len(active_branches) == 1:
            w_down = active_branches[0].down.weight
            w_up = active_branches[0].up.weight
        else:
            w_down = torch.cat([b.down.weight for b in active_branches], dim=0)
            w_up = torch.cat([b.up.weight for b in active_branches], dim=1)
        x_in = x if _is_autocast_active(x.device.type) else x.to(w_down.dtype)
        h = F.linear(x_in, w_down)

        sig = tuple(sig_list)
        rs_cache = bundle.get("rank_scale_cache") if (bundle is not None and not _is_compiling()) else None
        cache_key = (
            "lin",
            x.shape[0],
            x.ndim,
            x.shape[1] if x.ndim == 3 else 0,
            allow_2d,
            h.dtype,
            sig,
        )
        rank_scale = rs_cache.get(cache_key) if rs_cache is not None else None
        if rank_scale is None:
            rank_scale = _build_linear_rank_scale(
                sig=sig,
                x_shape=tuple(x.shape),
                allow_2d=allow_2d,
                spatial_map=spatial_map,
                lp_scale=lp_scale,
                ls_scale=ls_scale,
                device=x.device,
                target_dtype=h.dtype,
                bundle=bundle,
            )
            if rs_cache is not None:
                rs_cache[cache_key] = rank_scale
        return out + F.linear(h * rank_scale, w_up).to(out.dtype)


class DualLoRAConv2d(nn.Module):
    """Frozen nn.Conv2d wrapped with Shared Base LoRA + optional Specialists + Task-Routed Semantic LoRA."""

    def __init__(
        self,
        base_conv: nn.Conv2d,
        rank: int = 8,
        alpha: float = 8.0,
        expert_specs: Optional[Sequence[Dict]] = None,
        sem_rank: int = 0,
        sem_alpha: float = 0.0,
        sem_indices: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        self.base = base_conv
        for p in self.base.parameters():
            p.requires_grad = False

        device = base_conv.weight.device
        conv_kwargs = dict(
            is_conv=True,
            kernel_size=base_conv.kernel_size,
            padding=base_conv.padding,
            stride=base_conv.stride,
            dilation=base_conv.dilation,
            device=device,
        )
        if int(rank) > 0:
            self.shared_branch: Optional[_LoRABranch] = _LoRABranch(
                base_conv.in_channels, base_conv.out_channels, rank=int(rank), alpha=alpha, **conv_kwargs
            )
        else:
            self.shared_branch = None

        self.expert_indices: Dict[str, Tuple[int, ...]] = {}
        self.pix_experts = nn.ModuleDict()
        for sp in expert_specs or ():
            ename = str(sp["name"])
            erank = max(2, int(sp.get("rank", 8)))
            self.expert_indices[ename] = tuple(int(i) for i in sp.get("indices", []))
            self.pix_experts[ename] = _LoRABranch(
                base_conv.in_channels,
                base_conv.out_channels,
                rank=erank,
                alpha=float(erank),
                **conv_kwargs,
            )

        self.sem_indices: Tuple[int, ...] = tuple(int(i) for i in sem_indices) if sem_indices else ()
        if int(sem_rank) > 0:
            self.sem_branch: Optional[_LoRABranch] = _LoRABranch(
                base_conv.in_channels,
                base_conv.out_channels,
                rank=int(sem_rank),
                alpha=float(sem_alpha),
                **conv_kwargs,
            )
        else:
            self.sem_branch = None
        self._expert_list: Tuple[Tuple[str, _LoRABranch, Tuple[int, ...]], ...] = tuple(
            (ename, self.pix_experts[ename], self.expert_indices[ename]) for ename in self.pix_experts
        )

    def pixel_parameters(self) -> List[nn.Parameter]:
        shared_p = list(self.shared_branch.parameters()) if self.shared_branch is not None else []
        return shared_p + list(self.pix_experts.parameters())

    def semantic_parameters(self) -> List[nn.Parameter]:
        return list(self.sem_branch.parameters()) if self.sem_branch is not None else []

    @property
    def in_channels(self) -> int:
        return self.base.in_channels

    @property
    def out_channels(self) -> int:
        return self.base.out_channels

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    def _forward_unfused(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        lam_pix: float,
        lam_sem: float,
        spatial_map: Optional[torch.Tensor],
        bundle: Optional[Dict] = None,
    ) -> torch.Tensor:
        skip_zero_branches = (
            (not (self.training and torch.is_grad_enabled()))
            and (not _is_compiling())
            and (x.device.type != "xla")
        )
        target_hw = (out.shape[-2], out.shape[-1])
        bsz = out.shape[0]
        delta = None
        if abs(lam_pix) >= 1e-6 and (self.shared_branch is not None or len(self.pix_experts) > 0):
            pix_sum = self.shared_branch(x) if self.shared_branch is not None else None
            active_exps = []
            raw_routes = []
            for ename, expert in self.pix_experts.items():
                if skip_zero_branches and not _route_is_active(spatial_map, self.expert_indices[ename], x.device):
                    continue
                route_2d = _compute_conv_expert_route(
                    spatial_map, self.expert_indices[ename], target_hw, bsz, out.device, bundle=bundle
                )
                active_exps.append(expert)
                raw_routes.append(route_2d)
            for expert, route_2d in zip(active_exps, _normalize_multi_expert_routes(raw_routes)):
                exp_out = expert(x)
                if exp_out.shape[-2:] != target_hw:
                    exp_out = F.interpolate(exp_out, size=target_hw, mode="bilinear", align_corners=False)
                exp_term = exp_out * route_2d.to(exp_out.dtype)
                pix_sum = exp_term if pix_sum is None else (pix_sum + exp_term)
            if pix_sum is not None:
                delta = float(lam_pix) * pix_sum

        sem_grad_active = (
            self.sem_branch is not None
            and not skip_zero_branches
            and self.sem_branch.down.weight.requires_grad
        )
        if self.sem_branch is not None and (abs(lam_sem) >= 1e-6 or sem_grad_active):
            if self.sem_indices and spatial_map is not None:
                sem_route = _compute_conv_expert_route(
                    spatial_map, self.sem_indices, target_hw, bsz, out.device, bundle=bundle
                )
                if not (skip_zero_branches and not _route_is_active(spatial_map, self.sem_indices, x.device)):
                    sem_out = self.sem_branch(x)
                    if sem_out.shape[-2:] != target_hw:
                        sem_out = F.interpolate(sem_out, size=target_hw, mode="bilinear", align_corners=False)
                    sem_d = float(lam_sem) * sem_out * sem_route.to(sem_out.dtype)
                    delta = sem_d if delta is None else (delta + sem_d)
            else:
                sem_d = float(lam_sem) * self.sem_branch(x)
                delta = sem_d if delta is None else (delta + sem_d)
        return out if delta is None else (out + delta.to(out.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        lam_pix, lam_sem, spatial_map = _get_generator_lora_state(x.device)
        bundle = _get_lora_runtime_bundle(x.device)
        pix_active = bundle["pix_active"] if bundle is not None else (abs(lam_pix) >= 1e-6)
        sem_active = bundle["sem_active"] if bundle is not None else (abs(lam_sem) >= 1e-6)
        sem_grad_active = (
            self.sem_branch is not None
            and self.training
            and torch.is_grad_enabled()
            and self.sem_branch.down.weight.requires_grad
        )
        if not pix_active and not sem_active and not sem_grad_active:
            return out
        if not _LORA_FUSED:
            return self._forward_unfused(x, out, lam_pix, lam_sem, spatial_map, bundle=bundle)

        skip_zero_branches = (
            (not (self.training and torch.is_grad_enabled()))
            and (not _is_compiling())
            and (x.device.type != "xla")
        )
        target_hw = (out.shape[-2], out.shape[-1])
        bsz = out.shape[0]
        lp_scale = (
            bundle["lam_pix_t"].view(1, 1, 1, 1)
            if (bundle is not None and bundle.get("lam_pix_t") is not None and bundle["lam_pix_t"].device == x.device)
            else float(lam_pix)
        )
        ls_scale = (
            bundle["lam_sem_t"].view(1, 1, 1, 1)
            if (bundle is not None and bundle.get("lam_sem_t") is not None and bundle["lam_sem_t"].device == x.device)
            else float(lam_sem)
        )

        active_branches: List[_LoRABranch] = []
        sig_list: List[Tuple[int, float, Tuple[int, ...], bool]] = []
        if pix_active:
            if self.shared_branch is not None:
                active_branches.append(self.shared_branch)
                sig_list.append((self.shared_branch.rank, self.shared_branch.scaling, (), False))
            for _ename, expert, e_idx in self._expert_list:
                if skip_zero_branches and not _route_is_active(spatial_map, e_idx, x.device):
                    continue
                active_branches.append(expert)
                sig_list.append((expert.rank, expert.scaling, e_idx, False))

        if self.sem_branch is not None and (sem_active or sem_grad_active):
            if self.sem_indices and spatial_map is not None:
                if not (skip_zero_branches and not _route_is_active(spatial_map, self.sem_indices, x.device)):
                    active_branches.append(self.sem_branch)
                    sig_list.append((self.sem_branch.rank, self.sem_branch.scaling, self.sem_indices, True))
            else:
                active_branches.append(self.sem_branch)
                sig_list.append((self.sem_branch.rank, self.sem_branch.scaling, (), True))

        if not active_branches:
            return out

        d0 = active_branches[0].down
        if len(active_branches) == 1:
            w_down = d0.weight
            w_up = active_branches[0].up.weight
        else:
            w_down = torch.cat([b.down.weight for b in active_branches], dim=0)
            w_up = torch.cat([b.up.weight for b in active_branches], dim=1)
        x_in = x if _is_autocast_active(x.device.type) else x.to(w_down.dtype)
        h = F.conv2d(x_in, w_down, None, d0.stride, d0.padding, d0.dilation)
        if h.shape[-2:] != target_hw:
            h = F.interpolate(h, size=target_hw, mode="bilinear", align_corners=False)

        sig = tuple(sig_list)
        is_cl = bool(h.is_contiguous(memory_format=torch.channels_last))
        rs_cache = bundle.get("rank_scale_cache") if (bundle is not None and not _is_compiling()) else None
        cache_key = ("conv", bsz, target_hw[0], target_hw[1], h.dtype, is_cl, sig)
        rank_scale = rs_cache.get(cache_key) if rs_cache is not None else None
        if rank_scale is None:
            rank_scale = _build_conv_rank_scale(
                sig=sig,
                bsz=bsz,
                target_hw=target_hw,
                spatial_map=spatial_map,
                lp_scale=lp_scale,
                ls_scale=ls_scale,
                device=out.device,
                target_dtype=h.dtype,
                channels_last=is_cl,
                bundle=bundle,
            )
            if rs_cache is not None:
                rs_cache[cache_key] = rank_scale
        return out + F.conv2d(h * rank_scale, w_up).to(out.dtype)


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module):
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def inject_generator_dual_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 16.0,
    conv_rank: Optional[int] = None,
    conv_alpha: Optional[float] = None,
    expert_specs: Optional[Sequence[Dict]] = None,
    sem_rank: int = 0,
    sem_alpha: float = 0.0,
    sem_conv_rank: Optional[int] = None,
    sem_conv_alpha: Optional[float] = None,
    sem_indices: Optional[Sequence[int]] = None,
    include_conv: bool = True,
    linear_keywords: Iterable[str] = ("to_q", "to_k", "to_v", "to_out", "proj_in", "proj_out", "ff.net"),
    conv_keywords: Iterable[str] = (
        "conv_in",
        "conv_out",
        "conv_shortcut",
        "conv1",
        "conv2",
        "downsamplers",
        "upsamplers",
        "proj_in",
        "proj_out",
    ),
) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """Freeze `model` and inject DualLoRALinear / DualLoRAConv2d layers.

    Supports decoupled linear vs. conv ranks and task-routed `sem_branch` gating.

    Returns:
        (pix_lora_params, sem_lora_params) for decoupled 2-stage optimization.
    """
    for p in model.parameters():
        p.requires_grad = False

    c_rank = int(rank) if conv_rank is None else int(conv_rank)
    c_alpha = float(alpha) if conv_alpha is None else float(conv_alpha)
    sc_rank = int(sem_rank) if sem_conv_rank is None else int(sem_conv_rank)
    sc_alpha = float(sem_alpha) if sem_conv_alpha is None else float(sem_conv_alpha)

    linear_targets = []
    conv_targets = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(kw in name for kw in linear_keywords):
            linear_targets.append((name, mod))
        elif (
            include_conv
            and isinstance(mod, nn.Conv2d)
            and mod.groups == 1
            and any(kw in name for kw in conv_keywords)
        ):
            conv_targets.append((name, mod))

    pix_params: List[nn.Parameter] = []
    sem_params: List[nn.Parameter] = []

    for name, mod in linear_targets:
        is_cross_kv = ("attn2.to_k" in name) or ("attn2.to_v" in name) or (
            name.endswith((".to_k", ".to_v")) and ("attn1." not in name) and (mod.in_features != mod.out_features)
        )
        wrapped = DualLoRALinear(
            mod,
            rank=rank,
            alpha=alpha,
            expert_specs=expert_specs,
            sem_rank=sem_rank,
            sem_alpha=sem_alpha,
            sem_indices=sem_indices,
            is_cross_kv=is_cross_kv,
        )
        _set_submodule(model, name, wrapped)
        pix_params.extend(wrapped.pixel_parameters())
        sem_params.extend(wrapped.semantic_parameters())

    for name, mod in conv_targets:
        wrapped = DualLoRAConv2d(
            mod,
            rank=c_rank,
            alpha=c_alpha,
            expert_specs=expert_specs,
            sem_rank=sc_rank,
            sem_alpha=sc_alpha,
            sem_indices=sem_indices,
        )
        _set_submodule(model, name, wrapped)
        pix_params.extend(wrapped.pixel_parameters())
        sem_params.extend(wrapped.semantic_parameters())

    return pix_params, sem_params
