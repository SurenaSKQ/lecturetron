"""HTTP ASR backend: any OpenAI-compatible audio endpoint.

Why this exists
---------------
GGUF is a delivery format. The model features live in the checkpoint. The Hub
search in docs/research/gguf-ecosystem.txt turned up five runtimes that load
ASR checkpoints (transcribe.cpp, ggml, crispasr, audio.cpp, parakeet.cpp, plus
llama.cpp), and most of them expose an OpenAI-compatible HTTP surface.
LECTURETRON writes one transport and lets the catalog name the runtime, which
covers every GGUF checkpoint without one loader each.

That means the same code path serves:

- llama-server with a Qwen3-ASR GGUF
- a ggml or audio.cpp server with a VibeVoice GGUF
- faster-whisper's own OpenAI-compatible server
- vLLM, and anything else that speaks POST /v1/audio/transcriptions

Enable it with model.runtime = "http" and point model.base_url at the server.
The model id selects what the server runs; this backend only speaks HTTP.

Timestamps
----------
POST /v1/audio/transcriptions returns {"text": ...} with no timings. Whisper.cpp
style servers add response_format=verbose_json with segments; whether the GGUF
ASR servers do is unverified. This backend asks for verbose_json on every
call, uses segments when they come back, and otherwise returns a single untimed
segment flagged no-timestamps so the subtitle path falls back to estimated word
boundaries instead of inventing them.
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

#: Runtimes whose checkpoints are reached over an HTTP server rather than an
#: in-process binding. Kept here so the catalog and the CLI can explain why a
#: variant routes to this backend.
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
    """Transcribe by calling an OpenAI-compatible /v1/audio/transcriptions."""

    family = "http"
    model_id = "http-asr"
    capabilities = BackendCapabilities(
        word_timestamps=True,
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

    def __init__(self, settings, device=None):
        # The Vulkan/CUDA device lives in the server process, not here. Do not
        # run the local CUDA probe, which would only print "no CUDA device".
        from lecturetron.types import DeviceSpec

        super().__init__(settings, device=device or DeviceSpec(kind="http", name=settings.model.base_url))

    @property
    def window_seconds(self) -> float | None:
        return self.settings.model.max_audio_seconds

    @property
    def accepts_whole_lecture(self) -> bool:
        limit = self.window_seconds
        return bool(self.capabilities.long_form and limit and limit > 0)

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
        # The models route is the one an OpenAI-compatible server serves. A
        # whisper.cpp server serves no such route and answers the health
        # route instead, so the probe tries both.
        last_error: Exception | None = None
        for route in ("/health", "/models"):
            try:
                with httpx.Client(timeout=min(10.0, timeout)) as probe:
                    response = probe.get(f"{base_url}{route}")
                if response.status_code < 400:
                    break
                last_error = Exception(f"HTTP {response.status_code} on {route}")
            except Exception as exc:
                last_error = exc
                log.debug("no answer on %s%s (%s)", base_url, route, exc)
        else:
            # The reason belongs in the warning. The reader sees the message
            # and not the debug line.
            log.warning(
                "could not reach %s; it may not be running yet (%s)",
                base_url,
                last_error,
            )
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
        # The temperature is sent whenever the request names one. A zero is
        # the deterministic setting and it is what a server should use, but
        # the value used to be dropped because zero is falsy.
        if request.temperature is not None:
            data["temperature"] = str(request.temperature)
        # whisper.cpp does its own entropy-based fallback using temperature_inc,
        # so a single request carries both. Lecturetron's per-chunk ladder is
        # not re-run on top of it.
        data["temperature_inc"] = "0.2"
        if request.beam_size is not None and request.beam_size > 1:
            data["beam_size"] = str(request.beam_size)
        if self.ask_verbose_json:
            data["response_format"] = "verbose_json"
            data["token_timestamps"] = "true"
        hotwords = [t.strip() for t in request.hotwords if t.strip()]
        if hotwords:
            # No OpenAI-standard field carries hotwords, but both the VibeVoice
            # vLLM docs and whisper.cpp servers accept a plain string. Sending it
            # is harmless to servers that ignore unknown fields.
            data["hotwords"] = ", ".join(hotwords)
        # The prompt goes out on its own. It sat inside the hotwords branch,
        # so a run without a glossary sent no prompt at all, and the prompt
        # is the largest accuracy lever a quantised model has.
        if request.prompt:
            data["prompt"] = request.prompt
        elif hotwords:
            data["prompt"] = ", ".join(hotwords)

        headers = {"Authorization": f"Bearer {self._api_key()}"} if self._api_key() else {}
        url = f"{bundle['base_url']}/audio/transcriptions"
        # A single chunk can run for minutes on a large model; the LLM default
        # of 120 s is not enough. Floor at 10 minutes.
        timeout = max(self.settings.llm.request_timeout_s, 600.0)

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

        segments, has_timing = self._parse(payload, language=request.language)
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

    def _parse(self, payload: Any, language: str | None = None) -> tuple[list[Segment], bool]:
        """Return (segments, whether real timings came back).

        Handles the two documented response shapes: {"text": ...} and
        {"segments": [{"start","end","text"}]}, plus the text-key variants
        whisper.cpp uses.
        """
        if not isinstance(payload, dict):
            text = str(payload or "").strip()
            return ([Segment(start=0.0, end=0.0, text=text)] if text else []), False

        # Some servers answer 200 with an error object. Treat that as a failure
        # rather than returning an empty transcript.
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
            words = _words(row.get("words"), language=language)
            # The flag is decided before the values are replaced. The old
            # check ran after, and by then both held a float, so a server
            # that answered without timings produced segments that looked
            # measured.
            if start is None or end is None:
                measured = False
                start = start or 0.0
                end = end or 0.0
            else:
                measured = True
                timed = True
            segments.append(
                Segment(
                    start=max(0.0, start),
                    end=max(0.0, end),
                    text=text,
                    words=words,
                    model=self.model_id,
                    flags=[] if measured else ["no-timestamps"],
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


# Languages whose script has no inter-word spaces. Merging tokens there would
# collapse a whole segment into one word, so those stay token-level.
_NO_SPACE_LANGS = frozenset({"zh", "ja", "th", "lo", "my", "km", "zh-cn", "zh-tw", "ja-jp"})


def _merge_token_words(raw: Any, language: str | None) -> list[Word]:
    """Merge whisper.cpp BPE token timings into word timings.

    whisper.cpp emits one entry per token, with a leading space marking the
    start of a new word (" б", "ра", "ی"). Joining those into words keeps the
    subtitle track and the transcript spelling the same line.
    """
    merge = (language or "").lower() not in _NO_SPACE_LANGS
    out: list[Word] = []
    current: dict[str, Any] | None = None

    def flush(item: dict[str, Any]) -> Word | None:
        text = "".join(item["parts"]).strip()
        if not text:
            return None
        probs = item["probs"]
        probability = sum(probs) / len(probs) if probs else None
        return Word(
            start=max(0.0, item["start"]),
            end=max(0.0, item["end"]),
            word=text,
            probability=probability,
        )

    for entry in raw or []:
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("word") or entry.get("text") or "")
        start = _number(entry.get("start"))
        end = _number(entry.get("end"))
        if start is None or end is None:
            continue
        prob = _number(entry.get("probability"))
        begins = (not merge) or (not text) or text[0].isspace()
        if current is None or begins:
            if current is not None:
                word = flush(current)
                if word is not None:
                    out.append(word)
            current = {
                "parts": [text],
                "start": start,
                "end": end,
                "probs": [prob] if prob is not None else [],
            }
        else:
            current["parts"].append(text)
            current["end"] = end
            if prob is not None:
                current["probs"].append(prob)
    if current is not None:
        word = flush(current)
        if word is not None:
            out.append(word)

    # Guard: a single giant word means merging went wrong; fall back to tokens.
    if merge and len(out) == 1 and len(out[0].word) > 80:
        return _token_words(raw)
    if not out:
        return _token_words(raw)
    return out


def _token_words(raw: Any) -> list[Word]:
    out: list[Word] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("word") or item.get("text") or "").strip()
        start = _number(item.get("start"))
        end = _number(item.get("end"))
        if not text or start is None or end is None:
            continue
        out.append(
            Word(
                start=max(0.0, start),
                end=max(0.0, end),
                word=text,
                probability=_number(item.get("probability")),
            )
        )
    return out


def _words(raw: Any, language: str | None = None) -> list[Word]:
    # whisper.cpp emits token pieces with a leading space; OpenAI-style servers
    # emit real words without one. Only merge in the token case.
    token_level = any(
        isinstance(item, dict)
        and str(item.get("word") or item.get("text") or "").startswith((" ", "\t", "\n", "\r"))
        for item in (raw or [])
    )
    if token_level:
        return _merge_token_words(raw, language)
    return _token_words(raw)


def server_hint(base_url: str, model: str) -> str:
    """One-line hint for doctor when the endpoint is unreachable."""
    return (
        f"no ASR server at {base_url} serving {model}. "
        "For a GGUF checkpoint start one, e.g. `llama-server -m <file>.gguf --port 8080`, "
        "or run faster-whisper with its OpenAI-compatible server. A whisper.cpp "
        "server wants --request-path /v1 --inference-path /audio/transcriptions."
    )


def dump(payload: dict[str, Any]) -> str:  # pragma: no cover - debugging aid
    return json.dumps(payload, ensure_ascii=False, indent=2)
