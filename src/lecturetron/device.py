"""Hardware detection and device / dtype resolution.

LECTURETRON targets a 4 GB VRAM consumer GPU first, so the resolver is biased
towards *fitting the model on the GPU* (reduced batch, smaller window, dtype
change, layer offload) before it falls back to CPU.
"""

from __future__ import annotations

import dataclasses
import os
import platform
import shutil
import subprocess
from functools import lru_cache

from lecturetron.errors import ConfigError
from lecturetron.logging_setup import get_logger
from lecturetron.types import DeviceSpec, ModelRequirements

__all__ = [
    "DevicePreference",
    "describe_environment",
    "has_cuda",
    "query_nvidia_smi",
    "resolve_device",
    "vram_gb",
]

log = get_logger(__name__)

_DTYPES = {
    "float32": "float32",
    "fp32": "float32",
    "float16": "float16",
    "fp16": "float16",
    "half": "float16",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "auto": "auto",
}

DTYPE_ALIASES = _DTYPES


class DevicePreference(str):
    """Accepted values for the ``--device`` flag."""

    AUTO = "auto"
    CUDA = "cuda"
    CPU = "cpu"


def vram_gb(value_mib: int) -> float:
    return round(value_mib / 1024.0, 2)


@lru_cache(maxsize=1)
def has_cuda() -> bool:
    """True when a usable CUDA build of torch is importable."""
    try:
        import torch
    except ImportError:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - driver mismatch
        return False


@lru_cache(maxsize=4)
def query_nvidia_smi() -> list[dict[str, object]]:
    """Parse ``nvidia-smi`` for GPU names and VRAM. Empty list when absent."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    query = "name,memory.total,memory.free,driver_version,compute_cap"
    cmd = [exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return []
    if proc.returncode != 0:
        return []

    gpus: list[dict[str, object]] = []
    for idx, line in enumerate(proc.stdout.strip().splitlines()):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        total, free = parts[1], parts[2]
        gpus.append(
            {
                "index": idx,
                "name": parts[0],
                "total_mib": int(float(total)) if total.replace(".", "").isdigit() else 0,
                "free_mib": int(float(free)) if free.replace(".", "").isdigit() else 0,
                "driver": parts[3] if len(parts) > 3 else "unknown",
                "compute_capability": parts[4] if len(parts) > 4 else "unknown",
            }
        )
    return gpus


def _cpu_device() -> DeviceSpec:
    """CPU device spec. Deliberately does not import torch."""
    return DeviceSpec(
        kind="cpu",
        name=platform.processor() or platform.machine(),
        index=0,
        total_vram_gb=None,
        free_vram_gb=None,
        dtype="float32",
    )


def _torch_device(kind: str, index: int, reqs: ModelRequirements) -> DeviceSpec:
    if kind == "cpu":
        return _cpu_device()

    import torch

    if kind == "cuda":
        props = torch.cuda.get_device_properties(index)
        free_bytes, _total_bytes = torch.cuda.mem_get_info(index)
        cap = f"{props.major}.{props.minor}"
        # Ada/Hopper/Blackwell handle fp16 fine; older consumer parts (Pascal,
        # Volta) are only stable in fp32.
        dtype = "float16" if props.major >= 7 else "float32"
        if cap.startswith(("7.0", "7.2")):
            dtype = "float32"
        return DeviceSpec(
            kind="cuda",
            name=props.name,
            index=index,
            total_vram_gb=vram_gb(props.total_memory // (1024 * 1024)),
            free_vram_gb=round(free_bytes / (1024**3), 2),
            dtype=dtype,
            compute_capability=cap,
        )

    return _cpu_device()  # pragma: no cover - resolve_device validates the kind


def resolve_device(
    preference: str = "auto",
    requirements: ModelRequirements | None = None,
    dtype: str = "auto",
    index: int | None = None,
    allow_cpu_fallback: bool = True,
) -> DeviceSpec:
    """Pick the best device that can run ``requirements``.

    ``auto``  -> CUDA if it exists and the model nominally fits, else CPU.
    ``cuda``  -> CUDA, raising if it is not available.
    ``cpu``   -> CPU always.
    """
    reqs = requirements or ModelRequirements()
    pref = (preference or "auto").lower()

    if pref not in {"auto", "cuda", "cpu"}:
        msg = f"unknown device preference {preference!r}; use auto, cuda or cpu"
        raise ConfigError(msg)

    if pref == "cpu":
        return _cpu_device()

    if not has_cuda():
        if pref == "cuda":
            msg = "CUDA requested but no CUDA-enabled PyTorch build was found"
            raise ConfigError(msg)
        log.warning("no CUDA device detected, falling back to CPU")
        return _cpu_device()

    gpu_index = index if index is not None else _default_cuda_index()
    try:
        spec = _torch_device("cuda", gpu_index, reqs)
    except Exception as exc:  # pragma: no cover - unusual driver state
        if not allow_cpu_fallback:
            raise
        log.warning("could not query CUDA device %s (%s), falling back to CPU", gpu_index, exc)
        return _cpu_device()

    if dtype and dtype != "auto":
        spec = dataclasses.replace(spec, dtype=_DTYPES[dtype])

    if pref == "auto" and _too_small(spec, reqs):
        if not allow_cpu_fallback:
            msg = f"{spec.name} has {spec.free_vram_gb} GiB free, {reqs.min_vram_gb} GiB required"
            raise ConfigError(msg)
        log.info(
            "%s has %s GiB free but %s GiB is required; will try reduced-memory "
            "inference on GPU and fall back to CPU if needed",
            spec.name,
            spec.free_vram_gb,
            reqs.min_vram_gb,
        )

    return spec


def _too_small(spec: DeviceSpec, reqs: ModelRequirements) -> bool:
    if not spec.is_cuda or reqs.min_vram_gb <= 0:
        return False
    free = spec.free_vram_gb if spec.free_vram_gb is not None else spec.total_vram_gb
    return free is not None and free < reqs.min_vram_gb


def _default_cuda_index() -> int:
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env:
        first = env.split(",")[0].strip()
        if first.isdigit():
            return int(first)
    return 0


def describe_environment() -> dict[str, object]:
    """Snapshot used by ``lecturetron doctor`` and bug reports."""
    import sys

    info: dict[str, object] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cuda_available": has_cuda(),
        "gpus": query_nvidia_smi(),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "torch": None,
        "torch_cuda": None,
        "torch_devices": 0,
    }

    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda"] = getattr(torch.version, "cuda", None)
        info["torch_devices"] = torch.cuda.device_count() if has_cuda() else 0
    except ImportError:
        pass

    for module in ("numpy", "soundfile", "librosa", "faster_whisper", "transformers"):
        info[module] = _module_version(module)

    return info


def _module_version(module: str) -> str | None:
    try:
        import importlib.metadata as md

        return md.version(module.replace("_", "-"))
    except Exception:
        try:
            mod = __import__(module)
        except Exception:
            return None
        return str(getattr(mod, "__version__", "unknown"))
