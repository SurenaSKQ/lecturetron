#!/usr/bin/env python
"""Compare transcription engines on a real project.

Runs the full pipeline once per model and reports realtime factor, peak VRAM and,
if a reference transcript is available, character error rate.

    python scripts/bench.py --project my-lecture
    python scripts/bench.py --project my-lecture --models whisper-large-v3-turbo nezamisafa-whisper-fa-v4
    python scripts/bench.py --project my-lecture --reference reference.txt
    python scripts/bench.py --project my-lecture --limit-minutes 5 --dry-run

CER (character error rate) is the default metric on purpose: Persian orthography
makes word-level error rates noisy, because a single ZWNJ difference changes the
word count without changing the meaning.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lecturetron.config import apply_profile, load_settings
from lecturetron.device import describe_environment
from lecturetron.pipeline.project import Project
from lecturetron.pipeline.runner import PipelineRunner


@dataclass
class BenchResult:
    model: str
    device: str
    chunks: int = 0
    cached: int = 0
    segments: int = 0
    words: int = 0
    audio_s: float = 0.0
    elapsed_s: float = 0.0
    peak_vram_gb: float | None = None
    cer: float | None = None
    error: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def realtime_factor(self) -> float | None:
        return round(self.audio_s / self.elapsed_s, 2) if self.elapsed_s > 0 else None

    def row(self) -> list[str]:
        return [
            self.model,
            self.device,
            f"{self.chunks} ({self.cached} cached)",
            f"{self.realtime_factor:.2f}x" if self.realtime_factor else "-",
            f"{self.peak_vram_gb:.2f}" if self.peak_vram_gb else "-",
            f"{self.cer * 100:.1f}%" if self.cer is not None else "-",
            f"{self.elapsed_s / 60:.1f}m",
            self.error or "",
        ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--project", required=True, help="Project name or path.")
    parser.add_argument("--models", nargs="*", default=None, help="Model ids to bench.")
    parser.add_argument("--profile", default=None, help="Settings profile (default: balanced).")
    parser.add_argument(
        "--limit-minutes", type=float, default=None, help="Only bench the first N minutes."
    )
    parser.add_argument(
        "--reference", type=Path, default=None, help="Hand-corrected reference transcript."
    )
    parser.add_argument("--dry-run", action="store_true", help="Use the echo backend (no weights).")
    parser.add_argument("--device", default=None, help="auto | cuda | cpu")
    parser.add_argument("--keep-cache", action="store_true", help="Keep each model's chunk cache.")
    parser.add_argument("--json", type=Path, default=None, help="Write results as JSON.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    env = describe_environment()
    print(f"python {env['python']}  cuda={env['cuda_available']}")
    for gpu in env["gpus"] or []:
        print(
            f"gpu {gpu['index']} {gpu['name']}  {gpu['total_mib'] / 1024:.1f} GiB  driver {gpu['driver']}"
        )
    print(f"ffmpeg: {env['ffmpeg'] or 'MISSING'}")
    print()

    base = load_settings()
    settings = apply_profile(base, args.profile) if args.profile else base
    if args.device:
        settings = settings.with_overrides(model={"device": args.device})

    root = Path(args.project)
    if not (root / "project.json").is_file():
        root = settings.paths.projects_dir / args.project
    project = Project.open(root)

    models = args.models
    if not models:
        if args.dry_run:
            models = ["echo"]
        else:
            from lecturetron.backends.registry import REGISTRY, ensure_loaded
            from lecturetron.types.model import get_spec

            ensure_loaded()
            models = []
            for model_id in REGISTRY:
                try:
                    spec = get_spec(model_id)
                except KeyError:
                    continue
                if spec.kind != "llm" and spec.usable:
                    models.append(model_id)
            models.sort()

    if not models:
        print("no usable models in the catalog - see docs/research/")
        return 1

    reference = load_reference(args.reference) if args.reference else None
    results: list[BenchResult] = []

    for model in models:
        result = BenchResult(model=model, device="")
        print(f"==> {model}", flush=True)
        model_settings = settings.with_overrides(
            model={"model_id": "echo" if args.dry_run else model}
        )
        if not args.keep_cache:
            model_settings = model_settings.with_overrides(runtime={"use_cache": True})

        started = time.perf_counter()
        try:
            runner = PipelineRunner(project, model_settings)
            summary = runner.run(export=True)
            elapsed = time.perf_counter() - started
            result.device = summary.device
            result.chunks = summary.chunks_total
            result.cached = summary.chunks_cached
            result.segments = summary.segments
            result.words = summary.words
            result.audio_s = summary.audio_seconds
            result.elapsed_s = elapsed
            result.peak_vram_gb = peak_vram()
            if reference:
                final = project.final_transcript()
                if final.is_file():
                    result.cer = character_error_rate(reference, flatten(final))
            result.notes.append(summary.line())
        except Exception as exc:
            result.error = f"{type(exc).__name__}: {exc}"
            print(f"    FAILED: {result.error}", flush=True)
        results.append(result)
        print(
            f"    {result.realtime_factor}x realtime, {result.elapsed_s / 60:.1f} min", flush=True
        )

    print()
    header = ["model", "device", "chunks", "rtf", "peak GiB", "CER", "elapsed", "error"]
    widths = [
        max(len(header[i]), max((len(r.row()[i]) for r in results), default=0))
        for i in range(len(header))
    ]
    print("  ".join(h.ljust(widths[i]) for i, h in enumerate(header)))
    print("  ".join("-" * w for w in widths))
    for result in results:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(result.row())))

    if args.json:
        payload = [
            {
                "model": r.model,
                "device": r.device,
                "chunks": r.chunks,
                "cached": r.cached,
                "segments": r.segments,
                "words": r.words,
                "audio_seconds": r.audio_s,
                "elapsed_seconds": r.elapsed_s,
                "realtime_factor": r.realtime_factor,
                "peak_vram_gb": r.peak_vram_gb,
                "cer": r.cer,
                "error": r.error,
            }
            for r in results
        ]
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")

    return 0 if any(r.error is None for r in results) else 1


def peak_vram() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    except Exception:
        pass
    return None


def flatten(transcript: Path) -> str:
    payload = json.loads(transcript.read_text(encoding="utf-8"))
    return " ".join(segment["text"] for segment in payload.get("segments", []))


def load_reference(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def normalise(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text)
    table = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "‌": " ", " ": " ", "\t": " "})
    text = text.translate(table)
    return [ch for ch in text.lower() if not ch.isspace() and ch not in "،؛؟.,!?()[]\u200c"]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Levenshtein distance over characters, normalised by reference length."""
    ref = normalise(reference)
    hyp = normalise(hypothesis)
    if not ref:
        return 0.0
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        current = [i]
        for j, h in enumerate(hyp, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
        previous = current
    return previous[-1] / len(ref)


if __name__ == "__main__":
    raise SystemExit(main())
