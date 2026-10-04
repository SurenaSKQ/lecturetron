"""HTTP ASR backend: any OpenAI-compatible audio endpoint.

Why this exists
---------------
GGUF is a delivery format, not a model feature. The Hub search in
``docs/research/gguf-ecosystem.md`` turned up **five** runtimes that load ASR
checkpoints (``transcribe.cpp``, ``ggml``, ``crispasr``, ``audio.cpp``,
``parakeet.cpp``, plus ``llama.cpp``), and most of them expose an
OpenAI-compatible HTTP surface. So instead of writing one loader per GGUF
checkpoint, LECTURETRON writes one transport and lets the catalog name the
runtime.

That means the same code path serves:

- ``llama-server`` with a Qwen3-ASR GGUF
- a ggml or audio.cpp server with a VibeVoice GGUF
- ``faster-whisper``'s own OpenAI-compatible server
- vLLM, and anything else that speaks ``POST /v1/audio/transcriptions``

Enable it with ``model.runtime = "http"`` and point ``model.base_url`` at the
server. The model id selects *what* the server is running; this backend only
speaks HTTP.

Timestamps
----------
``POST /v1/audio/transcriptions`` returns ``{"text": ...}`` — no timings. Whisper.cpp
style servers add ``response_format=verbose_json`` with segments; whether the
GGUF ASR servers do is **unverified**. This backend requests ``verbose_json``
opportunistically, uses segments when they come back, and otherwise returns a
single untimed segment flagged ``no-timestamps`` so the subtitle path falls back
to estimated word boundaries instead of inventing them.
"""

from __future__ import annotations

import io
import json
import os
from typing import Any

from lecturetron.backends.base import (
    ASRBackend,
    BackendCapabilities,
    TranscribeRequest,
    TranscribeResult,
    normalize_segments,
)
from lecturetron.backends.registry import register
from lecturetron.errors import BackendError, NonRetryableError
from lecturetron.logging_setup import get_logger
from lecturetron.types import Segment, Word

__all__ = ["RUNTIME_ROUTES_HERE", "HttpAsrBackend", "is_available"]

log = get_logger(__name__)

#: Runtimes whose checkpoints are normally reached over an HTTP server rather
#: than an in-process binding. Kept here so the catalog and the CLI can explain
#: why a variant routes to this backend.
RUNTIME_ROUTES_HERE = frozenset(
    {
        "llama.cpp",
        "ggml",
        "transcribe.cpp",
        "parakeet.cpp",
        "audio.cpp",
        "crispasr",
        "sherpa-onnx",
        "http",
    }
)


def is_available() -> bool:
    try:
        import httpx  # noqa: F401
    except ImportError:
        return False
    return True


@register
class HttpAsrBackend(ASRBackend):
    """Transcribe by calling an OpenAI-compatible ``/v1/audio/transcriptions``."""

    family = "http"
    model_id = "http-asr"
    capabilities = BackendCapabilities(
        word_timestamps=False,
        diarization=False,
        hotwords=True,
        streaming=False,
        batch=False,
        temperature_ladder=False,
        task_translate=False,
        prompt=True,
        long_form=True,
        # unknown: whatever the server does. A long-form server may accept far
        # more than 30 s, a whisper.cpp proxy exactly 30 s.
        max_audio_seconds=3600.0,
        native_sample_rate=16_000,
        languages=(),
        persian="unknown",
        notes="Transport for any OpenAI-compatible ASR server, including GGUF runtimes.",
    )

    #: Ask for segments even though the spec does not promise them.
    ask_verbose_json = True

    def _load(self) -> Any:
        try:
            import httpx
        except ImportError as exc:
            msg = "the HTTP backend needs `pip install 'lecturetron[llm]'` (httpx)"
            raise BackendError(msg) from exc

        base_url = (self.model_config.base_url or "").rstrip("/")
        if not base_url:
            msg = "model.base_url is required for the HTTP backend, e.g. http://127.0.0.1:8080/v1"
            raise BackendError(msg)

        variant = self.variant
        served = variant.repo if variant is not None else (self.spec.repo or self.model_id)
        log.info(
            "http-asr: endpoint=%s serving=%s (client and server may differ)",
            base_url,
            served,
        )

        timeout = self.settings.llm.request_timeout_s
        try:
            probe = httpx.Client(timeout=min(10.0, timeout))
            probe.get(f"{base_url}/models")
            probe.close()
        except Exception as exc:
            log.warning("could not reach %s (%s); it may not be running yet", base_url, exc)
        return {"base_url": base_url, "model": served}

    # -- inference ---------------------------------------------------------
    def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:
        bundle = self._handle
        if bundle is None:  # pragma: no cover - guarded by load()
            msg = "backend used before load()"
            raise BackendError(msg)

        try:
            import httpx
        except ImportError as exc:  # pragma: no cover
            msg = "the HTTP backend needs httpx"
            raise BackendError(msg) from exc

        audio_bytes = self._encode_wav(request)
        data: dict[str, Any] = {"model": bundle["model"]}
        if request.language:
            data["language"] = request.language
        if request.task and request.task != "transcribe":
            data["task"] = request.task
        if request.temperature:
            data["temperature"] = str(request.temperature)
        if self.ask_verbose_json:
            data["response_format"] = "verbose_json"
        hotwords = [t.strip() for t in request.hotwords if t.strip()]
        if hotwords:
            # No OpenAI-standard field carries hotwords, but both the VibeVoice
            # vLLM docs and whisper.cpp servers accept a plain string. Sending it
            # is harmless to servers that ignore unknown fields.
            data["hotwords"] = ", ".join(hotwords)
            data["prompt"] = request.prompt or ", ".join(hotwords)

        headers = {"Authorization": f"Bearer {self._api_key()}"} if self._api_key() else {}
        url = f"{bundle['base_url']}/audio/transcriptions"
        timeout = self.settings.llm.request_timeout_s

        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(
                    url,
                    files={"file": ("chunk.wav", audio_bytes, "audio/wav")},
                    data=data,
                    headers=headers,
                )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            err_response = getattr(exc, "response", None)
            status = getattr(err_response, "status_code", None)
            detail = getattr(err_response, "text", "") or str(exc)
            msg = f"HTTP transcription failed ({status or type(exc).__name__}): {detail[:300]}"
            # A 4xx will not fix itself; a 5xx or a dead socket might.
            if isinstance(status, int) and 400 <= status < 500:
                raise NonRetryableError(msg) from exc
            raise BackendError(msg) from exc

        segments, has_timing = self._parse(payload)
        if segments and not has_timing:
            log.debug("server returned text without timestamps; subtitles will be estimated")

        return TranscribeResult(
            segments=normalize_segments(
                segments, model_id=self.model_id, language=request.language
            ),
            language=self._language(payload) or request.language,
            duration=request.duration,
            meta={
                "base_url": bundle["base_url"],
                "served_model": bundle["model"],
                "hotwords": len(hotwords),
                "timings": "segments" if has_timing else "none",
            },
        )

    # -- helpers -----------------------------------------------------------
    def _api_key(self) -> str:
        return os.environ.get(self.settings.model.api_key_env, "")

    def _encode_wav(self, request: TranscribeRequest) -> bytes:
        """Most of these servers accept a wav upload; that is the common shape."""
        try:
            import soundfile as sf
        except ImportError as exc:  # pragma: no cover
            msg = "encoding audio for the HTTP backend needs soundfile"
            raise BackendError(msg) from exc

        buffer = io.BytesIO()
        sf.write(buffer, request.audio, request.sample_rate, format="WAV", subtype="PCM_16")
        return buffer.getvalue()

    def _language(self, payload: dict[str, Any]) -> str | None:
        value = payload.get("language")
        return str(value) if value else None

    def _parse(self, payload: Any) -> tuple[list[Segment], bool]:
        """Return (segments, whether real timings came back).

        Handles the two documented response shapes:
        ``{"text": ...}`` and ``{"segments": [{"start","end","text"}]}``, plus
        the text-key variants whisper.cpp uses.
        """
        if not isinstance(payload, dict):
            text = str(payload or "").strip()
            return ([Segment(start=0.0, end=0.0, text=text)] if text else []), False

        # Some servers answer 200 with an error object. Treat that as a failure
        # rather than silently producing an empty transcript.
        error = payload.get("error")
        if error and not (payload.get("text") or payload.get("segments") or payload.get("chunks")):
            detail = error.get("message") if isinstance(error, dict) else error
            msg = f"server returned an error: {str(detail)[:300]}"
            raise NonRetryableError(msg)

        raw_segments = (
            payload.get("segments") or payload.get("chunks") or payload.get("results") or []
        )
        segments: list[Segment] = []
        timed = False

        for row in raw_segments:
            if not isinstance(row, dict):
                continue
            start = _number(row.get("start"))
            end = _number(row.get("end"))
            text = str(row.get("text") or row.get("Content") or "").strip()
            if not text:
                continue
            words = _words(row.get("words"))
            if start is not None and end is not None:
                timed = True
            else:
                start = start or 0.0
                end = end or 0.0
            segments.append(
                Segment(
                    start=max(0.0, start),
                    end=max(0.0, end),
                    text=text,
                    words=words,
                    model=self.model_id,
                    flags=[] if (start is not None and end is not None) else ["no-timestamps"],
                )
            )

        if segments:
            return segments, timed

        text = str(payload.get("text") or "").strip()
        if not text:
            return [], False
        return [Segment(start=0.0, end=0.0, text=text, flags=["no-timestamps"])], False

    def info(self) -> dict[str, Any]:
        base = super().info()
        base["base_url"] = self.model_config.base_url
        base["served_model"] = self.variant.repo if self.variant else self.spec.repo
        return base


def _number(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _words(raw: Any) -> list[Word]:
    out: list[Word] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("word") or item.get("text") or "").strip()
        start = _number(item.get("start"))
        end = _number(item.get("end"))
        if not text or start is None or end is None:
            continue
        out.append(Word(start=max(0.0, start), end=max(0.0, end), word=text))
    return out


def server_hint(base_url: str, model: str) -> str:
    """One-line hint for `doctor` when the endpoint is unreachable."""
    return (
        f"no ASR server at {base_url} serving {model}. "
        "For a GGUF checkpoint start one, e.g. `llama-server -m <file>.gguf --port 8080`, "
        "or run faster-whisper with its OpenAI-compatible server."
    )


def dump(payload: dict[str, Any]) -> str:  # pragma: no cover - debugging aid
    return json.dumps(payload, ensure_ascii=False, indent=2)
