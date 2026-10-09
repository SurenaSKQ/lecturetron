#!/usr/bin/env python
"""Report what is configured, installed and reachable, in one shot.

    python scripts/check_env.py
    python scripts/check_env.py --json

Complements lecturetron doctor: this one is aimed at developers, so it also
lists which optional extras are importable and which catalog entries would run
on the available VRAM.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

EXTRAS = {
    "audio": ["numpy", "soundfile"],
    "dsp": ["scipy", "librosa", "noisereduce", "pyloudnorm"],
    "faster-whisper": ["faster_whisper", "ctranslate2", "onnxruntime"],
    "torch": ["torch", "torchaudio"],
    "transformers": ["transformers", "accelerate"],
    "llm": ["httpx"],
    "export": ["docx"],
    "tui": ["textual"],
    "gui": ["PyQt6"],
    "live": ["sounddevice"],
    "dev": ["pytest", "ruff", "mypy"],
}


def probe(modules: list[str]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception:
            out[name] = None
            continue
        try:
            import importlib.metadata as md

            out[name] = md.version(name.replace("_", "-"))
        except Exception:
            module = sys.modules[name]
            out[name] = str(getattr(module, "__version__", "unknown"))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    from lecturetron.backends.registry import REGISTRY, ensure_loaded
    from lecturetron.device import describe_environment, vram_gb
    from lecturetron.types.model import CATALOG

    ensure_loaded()
    env = describe_environment()
    gpus = env.get("gpus") or []
    free = vram_gb(gpus[0]["total_mib"]) if gpus else 0.0

    extras = {name: probe(modules) for name, modules in EXTRAS.items()}
    models = [
        {
            "id": spec.id,
            "repo": spec.repo,
            "usable": spec.usable,
            "implemented": spec.id in REGISTRY,
            "min_vram_gb": spec.requirements.min_vram_gb,
            "fits": spec.usable
            and ((not spec.requirements.min_vram_gb) or spec.requirements.min_vram_gb <= free),
        }
        for spec in CATALOG
    ]

    report = {
        "python": env["python"],
        "platform": env["platform"],
        "cuda": env["cuda_available"],
        "torch": env["torch"],
        "torch_cuda": env["torch_cuda"],
        "gpus": gpus,
        "ffmpeg": env["ffmpeg"],
        "extras": extras,
        "models": models,
    }

    if args.json:
        print(json.dumps(report, indent=2, default=str))
        return 0

    print(f"python        {env['python']}")
    print(f"platform      {env['platform']}")
    print(f"ffmpeg        {env['ffmpeg'] or 'MISSING (needed for non-wav input)'}")
    print(f"torch         {env['torch'] or 'not installed'}  cuda={env['torch_cuda'] or '-'}")
    for gpu in gpus:
        print(
            f"gpu {gpu['index']}         {gpu['name']}  "
            f"{gpu['total_mib'] / 1024:.1f} GiB total, {gpu['free_mib'] / 1024:.1f} GiB free, "
            f"cc {gpu['compute_capability']}, driver {gpu['driver']}"
        )
    if not gpus:
        print("gpu           none detected")

    print("\nextras")
    for name, modules in extras.items():
        missing = [m for m, version in modules.items() if version is None]
        status = "ok" if not missing else f"missing: {', '.join(missing)}"
        print(f"  {name:<16} {status}")

    print(f"\nmodels (free VRAM ~{free:.1f} GiB)")
    for model in models:
        flags = []
        if model["implemented"]:
            flags.append("implemented")
        if model["usable"]:
            flags.append("usable")
        if model["fits"]:
            flags.append("fits")
        state = ", ".join(flags) or "blocked"
        print(f"  {model['id']:<28} {state}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
