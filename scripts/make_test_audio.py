#!/usr/bin/env python
"""Generate a synthetic lecture recording for testing the pipeline.

Speech-like signal: harmonic stacks with formant-ish modulation, syllable-rate
envelope, sentence-length pauses, room-tone noise and light clipping. It is not
intelligible speech, but it exercises VAD, chunking, denoise and the exporters
without needing a real recording.

    python scripts/make_test_audio.py out.wav --minutes 30
    python scripts/make_test_audio.py out.wav --minutes 3 --noise 0.08 --voice
    python scripts/make_test_audio.py out.wav --minutes 10 --output-flavac
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

SAMPLE_RATE = 16_000


def build(minutes: float, noise: float, voice: bool, seed: int) -> list[float]:
    import numpy as np

    rng = np.random.default_rng(seed)
    total = int(SAMPLE_RATE * minutes * 60)
    samples = np.zeros(total, dtype="float32")
    room = rng.normal(0, noise * 0.25, total).astype("float32")

    # low hum + HVAC rumble
    t_all = np.arange(total) / SAMPLE_RATE
    room += (0.02 * noise * np.sin(2 * math.pi * 50 * t_all)).astype("float32")
    room += (0.015 * noise * np.sin(2 * math.pi * 100 * t_all)).astype("float32")

    f0 = 110.0 if voice else 180.0
    position = 0
    sentence = 0
    while position < total:
        length = int(SAMPLE_RATE * rng.uniform(4.0, 14.0))
        end = min(total, position + length)
        span = end - position
        if span < SAMPLE_RATE // 2:
            break

        block_t = np.arange(span) / SAMPLE_RATE
        pitch = f0 * (1.0 + 0.12 * np.sin(2 * math.pi * 0.7 * block_t))
        phase = 2 * np.pi * np.cumsum(pitch) / SAMPLE_RATE
        voiced = np.zeros(span, dtype="float32")
        for harmonic, gain in enumerate((1.0, 0.55, 0.32, 0.18, 0.1, 0.06), start=1):
            voiced += (gain * np.sin(harmonic * phase)).astype("float32")

        # syllable rate ~4 Hz, phrase envelope, micro pauses
        syllable = 0.35 + 0.65 * (np.sin(2 * math.pi * 4.0 * block_t - math.pi / 2) > 0)
        phrase = np.clip(
            np.sin(np.pi * np.clip(block_t / max(1e-6, span / SAMPLE_RATE), 0, 1)), 0, 1
        )
        dropouts = (rng.random(span) > 0.004).astype("float32")
        envelope = (syllable * phrase * dropouts).astype("float32")

        level = rng.uniform(0.15, 0.4)
        samples[position:end] += (level * voiced * envelope).astype("float32")
        position = end + int(SAMPLE_RATE * rng.uniform(0.25, 1.6))  # inter-sentence pause
        sentence += 1

    out = np.clip(samples + room, -1.0, 1.0)
    print(f"generated {sentence} sentences, {minutes:.1f} min", file=sys.stderr)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--minutes", type=float, default=3.0)
    parser.add_argument("--noise", type=float, default=0.02, help="Room-tone level, 0..0.3")
    parser.add_argument(
        "--voice", action="store_true", help="Lower pitch, more harmonics (voice-like)"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subtype", default="PCM_16", choices=["PCM_16", "PCM_24", "FLOAT"])
    args = parser.parse_args()

    try:
        import soundfile as sf
    except ImportError:
        print("needs `pip install 'lecturetron[audio]'`", file=sys.stderr)
        return 1

    samples = build(args.minutes, args.noise, args.voice, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output), samples, SAMPLE_RATE, subtype=args.subtype)
    print(f"wrote {args.output} ({args.minutes:.1f} min, {args.subtype})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
