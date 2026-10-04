#!/usr/bin/env python
"""Prove the faster-whisper path works on this machine, then through our backend.

python scripts/probe_whisper.py                # raw faster-whisper
python scripts/probe_whisper.py --backend      # through lecturetron
python scripts/probe_whisper.py --model tiny --device cuda
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

SAMPLE_URL = "https://cdn-media.huggingface.co/speech_samples/sample1.flac"
CACHE = Path(__file__).resolve().parents[1] / ".probe"


def fetch_sample() -> Path:
    import urllib.request

    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "sample1.flac"
    if not path.is_file():
        print(f"downloading {SAMPLE_URL}")
        urllib.request.urlretrieve(SAMPLE_URL, path)
    return path


def probe_raw(model: str, device: str, compute_type: str) -> int:
    import ctranslate2
    import soundfile as sf
    from faster_whisper import WhisperModel

    audio_path = fetch_sample()
    info = sf.info(str(audio_path))
    print(f"sample: {info.duration:.1f}s {info.samplerate} Hz {info.channels}ch")
    print(f"cuda devices visible to ctranslate2: {ctranslate2.get_cuda_device_count()}")

    t0 = time.perf_counter()
    m = WhisperModel(
        model,
        device=device,
        compute_type=compute_type,
        device_index=0,
        download_root=str(CACHE / "models"),
        num_workers=1,
    )
    print(f"loaded {model} on {device}/{compute_type} in {time.perf_counter() - t0:.1f}s")

    # faster-whisper 1.2.1 + PyAV 19 cannot decode a *path* (av.open lost
    # metadata_errors), so feed it the decoded array, which is what our backend
    # does anyway.
    audio, _rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)

    t0 = time.perf_counter()
    segments, info_out = m.transcribe(
        audio,
        beam_size=5,
        word_timestamps=True,
        vad_filter=False,
        language="en",
        hotwords="Hugging Face, PyTorch, Transformers",
    )
    segments = list(segments)
    elapsed = time.perf_counter() - t0

    print(f"\ndetected language: {info_out.language} p={info_out.language_probability:.2f}")
    print(
        f"transcribed {info_out.duration:.1f}s in {elapsed:.1f}s "
        f"({info_out.duration / elapsed:.1f}x realtime)\n"
    )
    for s in segments:
        words = len(s.words or [])
        print(f"  [{s.start:6.2f} -> {s.end:6.2f}] {s.text.strip()}   ({words} words)")
    return 0


def probe_backend(model: str, device: str, quantization: str) -> int:
    from lecturetron.backends.registry import create_backend
    from lecturetron.config import Settings

    audio_path = fetch_sample()
    cfg = Settings()
    cfg.model.model_id = model
    cfg.model.quantization = quantization
    cfg.model.device = device
    cfg.model.language = "en"
    cfg.model.word_timestamps = True

    backend = create_backend(cfg)
    backend.load()
    print("backend info:", backend.info())

    import soundfile as sf

    audio, rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)

    from lecturetron.transcribe.request import build_request

    request = build_request(cfg, audio, rate, backend)
    print(
        f"\nrequest: {request.duration:.1f}s @ {request.sample_rate} Hz, "
        f"hotwords={len(request.hotwords)}, max_new_tokens={request.max_new_tokens}"
    )

    t0 = time.perf_counter()
    result = backend.transcribe(request)
    elapsed = time.perf_counter() - t0

    print(f"\n{len(result.segments)} segments, {elapsed:.1f}s, rtf={result.realtime_factor}")
    for s in result.segments:
        print(f"  [{s.start:6.2f} -> {s.end:6.2f}] {s.text.strip()} ({len(s.words)} words)")
    print("\nfirst 5 words:", [w.word for s in result.segments for w in s.words][:5])
    backend.unload()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="tiny", help="faster-whisper size or CTranslate2 repo")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--compute-type", default="default")
    parser.add_argument("--quantization", default="none", help="catalog variant id")
    parser.add_argument("--backend", action="store_true", help="go through lecturetron")
    args = parser.parse_args()

    try:
        if args.backend:
            return probe_backend(args.model, args.device, args.quantization)
        return probe_raw(args.model, args.device, args.compute_type)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"\nFAILED: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
