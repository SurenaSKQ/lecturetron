"""Hardware detection and device / dtype resolution.

LECTURETRON targets a 4 GB VRAM consumer GPU first, so the resolver tries to fit
the model on the GPU (reduced batch, smaller window, dtype change, layer
offload) before it falls back to CPU.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import platform
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from lecturetron.errors import ConfigError
from lecturetron.logging_setup import get_logger
from lecturetron.types import DeviceSpec, ModelRequirements

__all__ = [
    "DevicePreference",
    "ctranslate2_cuda_status",
    "cuda_dll_dirs",
    "describe_environment",
    "ensure_cuda_runtime_on_path",
    "has_cuda",
    "query_nvidia_smi",
    "query_vulkan",
    "resolve_device",
    "system_ram_gb",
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
    """Accepted values for the --device flag."""

    AUTO = "auto"
    CUDA = "cuda"
    CPU = "cpu"


def vram_gb(value_mib: int) -> float:
    return round(value_mib / 1024.0, 2)


def torch_cuda_status() -> dict[str, object]:
    """CUDA availability as torch sees it."""
    try:
        import torch
    except ImportError:
        return {"installed": False, "available": False, "devices": 0}
    try:
        available = bool(torch.cuda.is_available())
        count = torch.cuda.device_count() if available else 0
    except Exception:
        return {"installed": True, "available": False, "devices": 0}
    return {
        "installed": True,
        "available": available,
        "devices": count,
        "version": getattr(torch.version, "cuda", None),
    }


@lru_cache(maxsize=1)
def cuda_runtimes() -> tuple[str, ...]:
    """Installed runtimes that can use the GPU.

    The list covers more than torch. CTranslate2 (faster-whisper) and ggml never
    load torch, and requiring a CUDA-enabled torch build to decide whether a
    CTranslate2 model may sit on the GPU is both wrong and unhelpful: the two
    often ship mismatched CUDA versions, so plenty of machines can run
    faster-whisper on the GPU with no torch installed whatsoever.
    """
    found: list[str] = []
    if torch_cuda_status()["available"]:
        found.append("torch")

    try:
        import ctranslate2
    except ImportError:
        pass
    else:
        try:
            if ctranslate2.get_cuda_device_count() > 0:
                found.append("ctranslate2")
        except Exception:
            pass

    return tuple(found)


@lru_cache(maxsize=1)
def has_cuda() -> bool:
    """True when at least one installed runtime can use a CUDA device."""
    return bool(cuda_runtimes())


@lru_cache(maxsize=4)
def query_nvidia_smi() -> list[dict[str, object]]:
    """Parse nvidia-smi for GPU names and VRAM. Empty list when absent."""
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


@lru_cache(maxsize=1)
def query_vulkan() -> list[dict[str, object]]:
    """Vulkan/AMD GPUs visible through sysfs and lspci. Empty list when none.

    The Python process never holds the GPU on this route: whisper.cpp does, in
    another process. This read only describes the card so doctor and the run
    summary can name it.
    """
    import glob as _glob

    gpus: list[dict[str, object]] = []
    for card_path in sorted(_glob.glob("/sys/class/drm/card[0-9]*")):
        uevent_path = os.path.join(card_path, "device", "uevent")
        try:
            uevent = open(uevent_path).read()
        except OSError:
            continue
        slot = ""
        for line in uevent.splitlines():
            if line.startswith("PCI_SLOT_NAME="):
                slot = line.split("=", 1)[1].strip()
        if not slot:
            continue
        # Only VGA/3D controllers.
        try:
            import subprocess as _sp

            proc = _sp.run(
                ["lspci", "-s", slot],
                capture_output=True, text=True, timeout=5, check=False,
            )
            name = proc.stdout.strip()
            if "VGA" not in name and "3D" not in name and "Display" not in name:
                continue
            # Strip the leading "0b:00.0 " prefix.
            if " " in name:
                name = name.split(" ", 1)[1]
            # Drop the trailing revision tag for a cleaner label.
            name = name.split(" (rev ")[0].strip()
        except (OSError, subprocess.SubprocessError):
            name = slot
        total_path = os.path.join(card_path, "device", "mem_info_vram_total")
        used_path = os.path.join(card_path, "device", "mem_info_vram_used")
        try:
            total = int(open(total_path).read().strip())
            used = int(open(used_path).read().strip())
        except (OSError, ValueError):
            total = 0
            used = 0
        gpus.append(
            {
                "index": len(gpus),
                "slot": slot,
                "name": name,
                "total_mib": total // (1024 * 1024),
                "used_mib": used // (1024 * 1024),
            }
        )
    return gpus


def _cpu_device() -> DeviceSpec:
    """CPU device spec. It never imports torch."""
    return DeviceSpec(
        kind="cpu",
        name=platform.processor() or platform.machine(),
        index=0,
        total_vram_gb=None,
        free_vram_gb=None,
        dtype="float32",
    )


def _cuda_device(index: int) -> DeviceSpec:
    """Describe CUDA device index, with or without torch installed."""
    try:
        import torch

        props = torch.cuda.get_device_properties(index)
        free_bytes, _total = torch.cuda.mem_get_info(index)
        cap = f"{props.major}.{props.minor}"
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
    except ImportError:
        pass
    except Exception:
        pass

    gpus = query_nvidia_smi()
    if index < len(gpus):
        gpu = gpus[index]
        return DeviceSpec(
            kind="cuda",
            name=str(gpu["name"]),
            index=index,
            total_vram_gb=vram_gb(int(str(gpu["total_mib"]))),
            free_vram_gb=vram_gb(int(str(gpu["free_mib"]))),
            dtype="float16",
            compute_capability=str(gpu["compute_capability"]),
        )
    return DeviceSpec(kind="cuda", name="cuda", index=index, dtype="float16")


def _torch_device(kind: str, index: int, reqs: ModelRequirements) -> DeviceSpec:
    if kind == "cpu":
        return _cpu_device()

    if kind == "cuda":
        return _cuda_device(index)

    return _cpu_device()  # pragma: no cover - resolve_device validates the kind


def resolve_device(
    preference: str = "auto",
    requirements: ModelRequirements | None = None,
    dtype: str = "auto",
    index: int | None = None,
    allow_cpu_fallback: bool = True,
) -> DeviceSpec:
    """Pick the best device that can run requirements.

    auto  -> CUDA if it exists and the model nominally fits, else CPU.
    cuda  -> CUDA, raising if it is not available.
    cpu   -> CPU always.
    """
    reqs = requirements or ModelRequirements()
    pref = (preference or "auto").lower()

    if pref not in {"auto", "cuda", "cpu"}:
        msg = f"unknown device preference {preference!r}; use auto, cuda or cpu"
        raise ConfigError(msg)

    if pref == "cpu":
        return _with_dtype(_cpu_device(), dtype)

    if not has_cuda():
        if pref == "cuda":
            msg = "CUDA requested but no CUDA-enabled PyTorch build was found"
            raise ConfigError(msg)
        log.warning("no CUDA device detected, falling back to CPU")
        return _with_dtype(_cpu_device(), dtype)

    gpu_index = index if index is not None else _default_cuda_index()
    try:
        spec = _torch_device("cuda", gpu_index, reqs)
    except Exception as exc:  # pragma: no cover - unusual driver state
        if not allow_cpu_fallback:
            raise
        log.warning("could not query CUDA device %s (%s), falling back to CPU", gpu_index, exc)
        return _with_dtype(_cpu_device(), dtype)

    spec = _with_dtype(spec, dtype)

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


def _with_dtype(spec: DeviceSpec, dtype: str | None) -> DeviceSpec:
    """The device with the requested dtype.

    The dtype of the configuration reached the device here. The option sat
    in the profiles and in the config file and no code read it.
    """
    if not dtype or dtype == "auto":
        return spec
    if dtype not in _DTYPES:
        msg = f"unknown dtype {dtype!r}; use auto, float32, float16 or bfloat16"
        raise ConfigError(msg)
    return dataclasses.replace(spec, dtype=_DTYPES[dtype])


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


def system_ram_gb() -> float:
    """Physical RAM, or a conservative guess when the platform will not say."""
    try:
        import os

        pages = os.sysconf("SC_PHYS_PAGES")  # type: ignore[attr-defined]
        page_size = os.sysconf("SC_PAGE_SIZE")  # type: ignore[attr-defined]
        return max(1.0, pages * page_size / (1024**3))
    except (AttributeError, ValueError, OSError, ImportError):
        pass
    try:  # pragma: no cover - Windows
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return max(1.0, status.ullTotalPhys / (1024**3))
    except Exception:
        pass
    return 16.0


def cuda_dll_dirs() -> list[Path]:
    """The directories holding pip-installed NVIDIA runtime DLLs, when present."""
    import sysconfig

    roots: list[Path] = []
    for key in ("purelib", "platlib"):
        try:
            root = Path(sysconfig.get_paths()[key]) / "nvidia"
        except KeyError:  # pragma: no cover
            continue
        if root.is_dir():
            roots.append(root)

    found: set[Path] = set()
    for root in roots:
        for lib in root.rglob("*"):
            if lib.suffix.lower() not in {".dll", ".so", ".dylib"}:
                continue
            found.add(lib.parent)
    return sorted(found)


#: Handles returned by os.add_dll_directory must outlive the process entry,
#: otherwise the directory drops out of the search path as soon as they are
#: garbage collected. Keeping them at module scope is the whole trick.
_DLL_HANDLES: list[object] = []


def ensure_cuda_runtime_on_path() -> list[Path]:
    """Make nvidia-cublas-cu12 and nvidia-cudnn-cu12 loadable.

    CTranslate2 sees the GPU through the driver but cannot run without the CUDA
    runtime libraries, which the PyPI ctranslate2 wheel does not bundle on
    Windows. Installing the NVIDIA pip packages is enough: they have to sit on
    the DLL search path before the first CUDA call.

    On Linux and macOS this is a no-op: the loader consults LD_LIBRARY_PATH and
    DYLD_LIBRARY_PATH, and the manylinux wheels bundle what they need.
    """
    if sys.platform != "win32":
        return []

    dirs = cuda_dll_dirs()
    if not dirs:
        return []

    add_dll_directory = getattr(os, "add_dll_directory", None)
    for path in dirs:
        text = str(path)
        if text not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = text + os.pathsep + os.environ.get("PATH", "")
        if add_dll_directory is not None and not any(
            getattr(h, "_lecturetron_path", None) == text for h in _DLL_HANDLES
        ):
            try:
                handle = add_dll_directory(text)
            except OSError:  # pragma: no cover - already registered
                continue
            with contextlib.suppress(AttributeError):  # pragma: no cover
                handle._lecturetron_path = text  # type: ignore[attr-defined]
            _DLL_HANDLES.append(handle)
    return dirs


def ctranslate2_cuda_status() -> dict[str, object]:
    """CTranslate2's runnable hardware here, next to the devices it can see."""
    info: dict[str, object] = {"installed": False, "devices": 0, "compute_types": []}
    try:
        import ctranslate2
    except ImportError:
        return info

    info["installed"] = True
    info["version"] = getattr(ctranslate2, "__version__", None)
    try:
        info["devices"] = ctranslate2.get_cuda_device_count()
    except Exception:
        info["devices"] = 0
    if info["devices"]:
        try:
            info["compute_types"] = sorted(ctranslate2.get_supported_compute_types("cuda"))
        except Exception:  # pragma: no cover
            info["compute_types"] = []
    info["dll_dirs"] = [str(p) for p in cuda_dll_dirs()]
    info["dll_dirs_on_path"] = any(str(p) in os.environ.get("PATH", "") for p in cuda_dll_dirs())
    return info


def describe_environment() -> dict[str, object]:
    """Snapshot used by lecturetron doctor and bug reports."""
    import sys

    info: dict[str, object] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cuda_available": has_cuda(),
        "gpus": query_nvidia_smi(),
        "vulkan_gpus": query_vulkan(),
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

    for module in ("numpy", "soundfile", "librosa", "faster_whisper", "ctranslate2", "qwen_asr"):
        info[module] = _module_version(module)

    info["ctranslate2_cuda"] = ctranslate2_cuda_status()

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
