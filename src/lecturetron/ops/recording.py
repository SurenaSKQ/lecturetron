"""Live microphone capture and checkpoint conversion."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lecturetron.errors import LectureTronError
from lecturetron.logging_setup import get_logger

log = get_logger(__name__)

__all__ = ["ConvertResult", "RecordResult", "convert_model", "record_audio"]


@dataclass(slots=True)
class RecordResult:
    """The wav a recording wrote and how long it ran."""

    path: Path
    elapsed_s: float


@dataclass(slots=True)
class ConvertResult:
    """A conversion, or the dry-run plan for one."""

    source: str
    output: Path
    quantization: str
    compute_type: str
    path: Path | None = None
    dry_run: bool = False


def record_audio(
    output: Path,
    *,
    device: int | None = None,
    sample_rate: int = 16_000,
    channels: int = 1,
    duration: float | None = None,
    on_progress: Callable[[float], None] | None = None,
    stop_event: threading.Event | None = None,
) -> RecordResult:
    """Record from a microphone into a wav that a project accepts.

    A duration stops the capture on its own. Without one, the caller sets
    stop_event or presses Ctrl+C, and either way the frames captured so far
    are written: a partial recording beats a lost one.
    """
    try:
        import sounddevice as sd
    except ImportError as exc:
        msg = "recording needs `pip install 'lecturetron[live]'`"
        raise LectureTronError(msg) from exc

    import numpy as np

    from lecturetron.audio.io import write_wav

    frames: list[Any] = []
    lock = threading.Lock()
    seconds = float(duration or 0.0)
    started = time.perf_counter()

    def callback(indata: Any, frames_count: int, _time: Any, status: Any) -> None:
        with lock:
            frames.append(indata.copy())
        if on_progress is not None:
            on_progress(time.perf_counter() - started)

    try:
        with sd.InputStream(
            samplerate=sample_rate,
            channels=channels,
            device=device,
            callback=callback,
        ):
            if seconds:
                deadline = started + seconds
                while time.perf_counter() < deadline:
                    if stop_event is not None and stop_event.is_set():
                        break
                    time.sleep(0.05)
            else:
                if stop_event is None:
                    # Without a stop event the recording runs until the
                    # interrupt arrives. The sleep is the pause, and the
                    # loop used to spin at full speed.
                    while True:
                        time.sleep(0.1)
                else:
                    while not stop_event.wait(timeout=0.1):
                        pass
    except KeyboardInterrupt:
        pass

    elapsed = time.perf_counter() - started
    with lock:
        captured = list(frames)
    audio = (
        np.concatenate(captured, axis=0) if captured else np.zeros((1, channels), dtype="float32")
    )
    path = write_wav(output, audio, sample_rate, subtype="PCM_16")
    return RecordResult(path=path, elapsed_s=elapsed)


def convert_model(
    repo: str,
    out: Path,
    *,
    quantization: str = "int8",
    compute_type: str = "int8_float16",
    force: bool = False,
    dry_run: bool = False,
    on_progress: Callable[[str], None] | None = None,
) -> ConvertResult:
    """Convert a Whisper finetune into CTranslate2 format.

    faster-whisper reads model.bin, which only a converted build has. A plain
    transformers checkpoint ships model.safetensors and will not load
    directly, so this bridges that gap. CPU only; no GPU needed.
    """
    if dry_run:
        return ConvertResult(
            source=repo,
            output=out,
            quantization=quantization,
            compute_type=compute_type,
            dry_run=True,
        )

    from lecturetron.backends.whisper import convert_to_ctranslate2

    if on_progress is not None:
        on_progress(f"converting {repo} into {out}")
    try:
        path = convert_to_ctranslate2(
            repo,
            out,
            quantization=quantization,
            compute_type=compute_type,
            force=force,
        )
    except LectureTronError:
        raise
    except Exception as exc:
        msg = f"conversion failed: {exc}"
        raise LectureTronError(msg) from exc
    return ConvertResult(
        source=repo,
        output=out,
        quantization=quantization,
        compute_type=compute_type,
        path=path,
    )
