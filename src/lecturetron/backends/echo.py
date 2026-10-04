"""Echo backend: deterministic, dependency-free fake ASR.

Used by:

* ``lecturetron run --dry-run`` to validate a plan end to end without weights,
* the test suite, so the pipeline (chunk -> merge -> postprocess -> export) can
  be exercised on any machine in milliseconds,
* ``lecturetron bench --dry-run`` to measure plan overhead.

It produces deterministic pseudo-words on a fixed seed derived from the audio,
so the same input always yields the same transcript and cache tests stay stable.
"""

from __future__ import annotations

import hashlib
from typing import Any

from lecturetron.backends.base import (
    ASRBackend,
    BackendCapabilities,
    TranscribeRequest,
    TranscribeResult,
    normalize_segments,
)
from lecturetron.backends.registry import register
from lecturetron.types import DeviceSpec, Segment, Word

__all__ = ["EchoBackend"]

_VOCAB = (
    " lecture",
    " lecture",
    " and",
    " the",
    " Persian",
    " transcript",
    " sample",
    " audio",
    " chunk",
    " segment",
    " timestamp",
    " output",
)


@register
class EchoBackend(ASRBackend):
    family = "echo"
    model_id = "echo"
    capabilities = BackendCapabilities(
        word_timestamps=True,
        streaming=False,
        batch=True,
        temperature_ladder=False,
        task_translate=False,
        prompt=False,
        long_form=True,
        max_audio_seconds=3600.0,
        languages=("multilingual",),
        persian="unknown",
        notes="Deterministic fake backend for dry runs and tests.",
    )

    def __init__(self, settings: Any, device: Any = None) -> None:
        super().__init__(settings, device or DeviceSpec(kind="cpu", name="echo", dtype="float32"))

    def _load(self) -> Any:
        return {"loaded": True}

    def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:
        seed = hashlib.sha256(
            request.audio.tobytes()[:4096] + str(request.sample_rate).encode()
        ).digest()
        words_per_second = 2.5
        count = max(1, int(request.duration * words_per_second))

        words: list[Word] = []
        cursor = 0.0
        for i in range(count):
            token = _VOCAB[(seed[i % len(seed)] + i) % len(_VOCAB)].strip()
            duration = 1.0 / words_per_second
            words.append(
                Word(start=cursor, end=min(request.duration, cursor + duration), word=token)
            )
            cursor += duration

        segments = [
            Segment(
                start=block[0].start,
                end=block[-1].end,
                text=" ".join(w.word for w in block).strip(),
                words=list(block),
            )
            for block in [words[i : i + 12] for i in range(0, len(words), 12)]
            if block
        ]
        return TranscribeResult(
            segments=normalize_segments(segments, model_id=self.model_id),
            language=request.language or "fa",
            meta={"echo": True},
        )

    def info(self) -> dict[str, Any]:
        base = super().info()
        base["implemented"] = True
        base["dry_run"] = True
        return base
