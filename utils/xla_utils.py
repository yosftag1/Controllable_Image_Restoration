"""PyTorch/XLA (Kaggle TPU v5e-8 / v3-8 PJRT) runtime compatibility layer.

Safe to import in pure-CUDA or CPU-only environments where `torch_xla` is not installed.
Handles cross-version APIs across `torch_xla` 2.2 - 2.6+ (PJRT runtime).
"""

from contextlib import nullcontext
import os
from typing import Any, Dict, Optional

import torch

try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.distributed.parallel_loader as pl
    import torch_xla.distributed.xla_multiprocessing as xmp

    try:
        import torch_xla.runtime as xr
    except Exception:
        xr = None
    _HAS_TORCH_XLA = True
except Exception:
    torch_xla = None
    xm = None
    pl = None
    xmp = None
    xr = None
    _HAS_TORCH_XLA = False


def has_torch_xla() -> bool:
    return _HAS_TORCH_XLA


def is_tpu_available() -> bool:
    """Detect whether a Google Cloud / Kaggle TPU runtime is attached (without initializing PJRT)."""
    if not _HAS_TORCH_XLA:
        return False
    if os.environ.get("PJRT_DEVICE", "").upper() == "TPU":
        return True
    if any(os.environ.get(k) for k in ("TPU_NAME", "COLAB_TPU_ADDR", "KAGGLE_TPU_NAME", "TPU_WORKER_ID")):
        return True
    if os.path.exists("/dev/accel0") or os.path.exists("/dev/vfio/0"):
        return True
    return False


def init_xla_cache(cache_dir: str = "/tmp/xla_cache") -> None:
    """Enable persistent XLA HLO executable caching so restarts reuse compiled TPU graphs."""
    if not _HAS_TORCH_XLA:
        return
    try:
        os.makedirs(cache_dir, exist_ok=True)
        os.environ.setdefault("XLA_PERSISTENT_CACHE_PATH", cache_dir)
        if xr is not None and hasattr(xr, "initialize_cache"):
            xr.initialize_cache(cache_dir, readonly=False)
    except Exception:
        pass


def is_xla_device(device: Optional[torch.device]) -> bool:
    return device is not None and getattr(device, "type", "") == "xla"


def get_xla_device() -> torch.device:
    if not _HAS_TORCH_XLA:
        raise RuntimeError("torch_xla is not installed in this environment.")
    if hasattr(torch_xla, "device"):
        return torch_xla.device()
    return xm.xla_device()


def xla_world_size() -> int:
    if not _HAS_TORCH_XLA:
        return 1
    if xr is not None and hasattr(xr, "world_size"):
        try:
            return max(1, int(xr.world_size()))
        except Exception:
            pass
    return max(1, int(xm.xrt_world_size()))


def xla_ordinal() -> int:
    if not _HAS_TORCH_XLA:
        return 0
    if xr is not None and hasattr(xr, "global_ordinal"):
        try:
            return int(xr.global_ordinal())
        except Exception:
            pass
    return int(xm.get_ordinal())


def xla_is_master() -> bool:
    return xla_ordinal() == 0


def xla_sync() -> None:
    """Trigger asynchronous XLA HLO compilation/execution for the accumulated step graph."""
    if not _HAS_TORCH_XLA:
        return
    if hasattr(torch_xla, "sync"):
        torch_xla.sync()
    else:
        xm.mark_step()


def xla_rendezvous(tag: str) -> None:
    if _HAS_TORCH_XLA:
        xm.rendezvous(tag)


def xla_broadcast_master_param(model: torch.nn.Module) -> None:
    if _HAS_TORCH_XLA and xla_world_size() > 1:
        xm.broadcast_master_param(model)


def xla_reduce_gradients(optimizer: torch.optim.Optimizer) -> None:
    if _HAS_TORCH_XLA and xla_world_size() > 1:
        xm.reduce_gradients(optimizer)


def xla_mesh_reduce_avg(metrics: Dict[str, float], tag: str = "epoch_avg") -> Dict[str, float]:
    """Average a scalar float dictionary across all XLA/TPU replicas."""
    if not _HAS_TORCH_XLA or xla_world_size() <= 1 or not metrics:
        return dict(metrics)
    out: Dict[str, float] = {}
    for k in sorted(metrics.keys()):
        v = float(metrics[k])
        out[k] = float(xm.mesh_reduce(f"{tag}_{k}", v, lambda vals: sum(vals) / max(1, len(vals))))
    return out


def wrap_xla_loader(loader, device: torch.device):
    """Wrap DataLoader with PyTorch/XLA MpDeviceLoader for overlapped host->TPU HBM transfers."""
    if _HAS_TORCH_XLA and is_xla_device(device) and pl is not None:
        return pl.MpDeviceLoader(loader, device)
    return loader


def xla_launch(worker_fn, args: tuple = ()) -> None:
    """Spawn 1 PJRT worker process per attached TPU chip (8 workers on Kaggle TPU v5e-8 / v3-8)."""
    if not _HAS_TORCH_XLA:
        raise RuntimeError("torch_xla is not installed; cannot launch TPU workers.")
    os.environ.setdefault("PJRT_DEVICE", "TPU")
    if hasattr(torch_xla, "launch"):
        try:
            torch_xla.launch(worker_fn, args=args)
            return
        except TypeError:
            pass
    try:
        xmp.spawn(worker_fn, args=args, nprocs=None)
    except TypeError:
        xmp.spawn(worker_fn, args=args)


def amp_autocast(device: torch.device, enabled: bool, dtype: torch.dtype):
    """Cross-accelerator autocast context supporting CUDA (BF16/FP16) and XLA TPU (BF16)."""
    if not enabled or device is None:
        return nullcontext()
    dev_type = getattr(device, "type", "cpu")
    if dev_type == "cuda":
        return torch.amp.autocast("cuda", enabled=True, dtype=dtype)
    if dev_type == "xla":
        try:
            return torch.amp.autocast("xla", enabled=True, dtype=torch.bfloat16)
        except Exception:
            return torch.autocast("xla", dtype=torch.bfloat16)
    return nullcontext()


def amp_autocast_disabled(device: Optional[torch.device]):
    """Safely disable autocast on CUDA, XLA TPU, or CPU across PyTorch 2.2 - 2.6+."""
    dev_type = getattr(device, "type", "cpu") if device is not None else "cpu"
    if dev_type in ("cuda", "xla", "cpu"):
        try:
            return torch.amp.autocast(device_type=dev_type, enabled=False)
        except Exception:
            try:
                return torch.autocast(device_type=dev_type, enabled=False)
            except Exception:
                return nullcontext()
    return nullcontext()


def resolve_accelerator_device(requested: Optional[str] = "auto") -> torch.device:
    """Resolve `auto`/`cuda`/`tpu`/`xla`/`cpu` into an active `torch.device` (with TPU auto-fallback)."""
    req = str(requested or "auto").strip().lower()
    if req == "cpu":
        return torch.device("cpu")
    if req in ("tpu", "xla") or req.startswith("xla:"):
        if has_torch_xla():
            return get_xla_device()
        raise RuntimeError(f"Requested TPU/XLA device '{requested}' but `torch_xla` is not installed.")
    if req.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(req)
        if is_tpu_available():
            return get_xla_device()
        return torch.device("cpu")
    # "auto" or unknown
    if torch.cuda.is_available():
        return torch.device("cuda")
    if is_tpu_available():
        return get_xla_device()
    return torch.device("cpu")


def sync_device(device: Optional[torch.device]) -> None:
    """Synchronize CUDA stream or XLA TPU lazy graph before host timing or readback."""
    if device is None:
        return
    dev_type = getattr(device, "type", str(device))
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif dev_type == "xla":
        xla_sync()


def empty_device_cache(device: Optional[torch.device]) -> None:
    """Release cached allocator memory on CUDA (safe no-op on XLA TPU / CPU)."""
    if device is not None and getattr(device, "type", "") == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_autocast_active(device_type: str) -> bool:
    """Check whether torch.amp.autocast is active for the given device type (`cuda`, `xla`, or `cpu`)."""
    if device_type in ("cuda", "xla", "cpu"):
        try:
            return bool(torch.is_autocast_enabled(device_type))
        except TypeError:
            pass
    return bool(torch.is_autocast_enabled())


def is_bf16_autocast_active(device_type: str) -> bool:
    """True when BF16 autocast is active on CUDA or XLA TPU."""
    if not is_autocast_active(device_type):
        return False
    if device_type == "xla":
        return True
    try:
        if hasattr(torch, "get_autocast_dtype"):
            return torch.get_autocast_dtype(device_type) == torch.bfloat16
        return torch.get_autocast_gpu_dtype() == torch.bfloat16
    except Exception:
        return False


def move_state_to_cpu(obj: Any) -> Any:
    """Recursively detach and move nested state_dict tensors (e.g. optimizer state) from XLA/CUDA to CPU."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: move_state_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_state_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_state_to_cpu(v) for v in obj)
    return obj
