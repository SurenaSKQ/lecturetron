"""The runtime-agnostic HTTP ASR transport, against a real local HTTP server.

This is the piece that makes GGUF a delivery format rather than a per-model
loader: one transport, any OpenAI-compatible server. It runs without weights, so
this file exercises it where the VibeVoice and Qwen paths get no coverage.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from lecturetron.backends.http_asr import (
    RUNTIME_ROUTES_HERE,
    HttpAsrBackend,
    server_hint,
)
from lecturetron.backends.registry import create_backend
from lecturetron.config import Settings
from lecturetron.errors import BackendError, NonRetryableError
from lecturetron.types import CATALOG, Segment, get_spec

httpx = pytest.importorskip("httpx")
soundfile = pytest.importorskip("soundfile")
numpy = pytest.importorskip("numpy")


# ---------------------------------------------------------------------------
# a stub server that records what it was sent
# ---------------------------------------------------------------------------
class _Stub(BaseHTTPRequestHandler):
    payload: ClassVar[dict] = {}
    received: ClassVar[dict] = {}
    calls: ClassVar[int] = 0
    status: ClassVar[int] = 200
    #: The paths the stub answers. None answers every path.
    routes: ClassVar[set[str] | None] = None

    def log_message(self, *args: object) -> None:
        return

    def _read(self) -> tuple[dict, bytes]:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        fields: dict[str, str] = {}
        audio = b""
        for part in raw.split(b"--"):
            if b"\r\n\r\n" not in part:
                continue
            head, _, body = part.partition(b"\r\n\r\n")
            if b'name="' not in head:
                continue
            label = head.split(b'name="')[1].split(b'"')[0].decode()
            value = body.rstrip(b"\r\n-")
            if b'filename="' in head:
                audio = value
            else:
                fields[label] = value.decode("utf-8", "ignore").strip()
        return fields, audio

    def do_GET(self) -> None:
        routes = type(self).routes
        if routes is not None and self.path not in routes:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(type(self).status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"data":[]}')

    def do_POST(self) -> None:
        fields, audio = self._read()
        type(self).calls = getattr(type(self), "calls", 0) + 1
        type(self).received = {
            "fields": fields,
            "audio_bytes": len(audio),
            "is_riff": audio[:4] == b"RIFF",
        }
        body = json.dumps(type(self).payload).encode("utf-8")
        self.send_response(type(self).status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def stub_server():
    server = HTTPServer(("127.0.0.1", 0), _Stub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[0], server.server_address[1]
    _Stub.payload = {}
    _Stub.received = {}
    _Stub.calls = 0
    _Stub.status = 200
    _Stub.routes = None
    try:
        yield f"http://{host}:{port}/v1", _Stub
    finally:
        server.shutdown()
        server.server_close()


def _audio(seconds: float = 1.0) -> numpy.ndarray:
    t = numpy.arange(int(seconds * 16_000)) / 16_000
    return (0.2 * numpy.sin(2 * 3.14159 * 220 * t)).astype("float32")


def _backend(base_url: str, model_id: str = "echo") -> HttpAsrBackend:
    cfg = Settings()
    cfg.model.runtime = "http"
    cfg.model.base_url = base_url
    cfg.model.retry_backoff_s = 0.0
    cfg.model.retries = 0
    return create_backend(cfg, model_id=model_id)  # type: ignore[return-value]


def _request(seconds: float = 1.0, hotwords: tuple[str, ...] = ()):
    from lecturetron.backends.base import TranscribeRequest

    return TranscribeRequest(
        audio=_audio(seconds),
        sample_rate=16_000,
        language="fa",
        hotwords=hotwords,
    )


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------
def test_http_asr_is_a_catalog_entry() -> None:
    spec = get_spec("http-asr")
    assert spec.stack == "http"
    assert spec.long_form is True
    assert spec.docs == "docs/research/gguf-ecosystem.txt"


def test_http_served_runtimes_are_enumerated() -> None:
    assert {"llama.cpp", "ggml", "transcribe.cpp", "sherpa-onnx"} <= RUNTIME_ROUTES_HERE


def test_gguf_variants_declare_a_runtime() -> None:
    """Every GGUF variant must name the runtime that can load it."""
    for spec in CATALOG:
        for variant in spec.quantizations:
            if variant.format == "gguf":
                assert variant.runtime in RUNTIME_ROUTES_HERE, f"{spec.id}@{variant.id}"


def test_vibevoice_has_a_small_gguf_path() -> None:
    """A 1.5B conversion is what makes VibeVoice plausible on 4 GB."""
    spec = get_spec("vibevoice-asr")
    small = spec.variant("gguf-streaming-1.5b")
    assert small.approx_weights_gb < 2.0
    assert small.runtime in RUNTIME_ROUTES_HERE


# ---------------------------------------------------------------------------
# routing
# ---------------------------------------------------------------------------
def test_runtime_http_routes_any_model_to_the_transport(stub_server) -> None:
    base_url, _ = stub_server
    backend = _backend(base_url, model_id="vibevoice-asr")
    assert isinstance(backend, HttpAsrBackend)
    assert backend.model_id == "http-asr"


def test_runtime_http_carries_the_variant_as_the_served_model(stub_server) -> None:
    base_url, _ = stub_server
    cfg = Settings()
    cfg.model.runtime = "http"
    cfg.model.base_url = base_url
    cfg.model.model_id = "qwen3-asr-1.7b"
    cfg.model.quantization = "gguf-q6_k_xl"
    backend = create_backend(cfg)
    assert backend.variant is not None
    assert backend.variant.id == "gguf-q6_k_xl"
    assert backend.info()["served_model"] == "ggml-org/Qwen3-ASR-1.7B-GGUF"


def test_runtime_auto_keeps_the_native_backend(stub_server) -> None:
    base_url, _ = stub_server
    cfg = Settings()
    cfg.model.base_url = base_url
    cfg.model.model_id = "qwen3-asr-0.6b"
    backend = create_backend(cfg)
    assert backend.model_id == "qwen3-asr-0.6b"
    assert backend.variant is None
    assert not isinstance(backend, HttpAsrBackend)


def test_missing_base_url_is_refused(stub_server) -> None:
    """load() normalises failures to ModelLoadError; the message must survive."""
    from lecturetron.errors import ModelLoadError

    _ = stub_server
    cfg = Settings()
    cfg.model.runtime = "http"
    cfg.model.base_url = ""
    with pytest.raises(ModelLoadError) as exc:
        create_backend(cfg, model_id="echo").load()
    assert "model.base_url is required" in str(exc.value)


# ---------------------------------------------------------------------------
# transcription
# ---------------------------------------------------------------------------
def test_text_only_response(stub_server) -> None:
    base_url, stub = stub_server
    stub.payload = {"text": "سلام دنیا"}
    backend = _backend(base_url)
    result = backend.transcribe(_request())
    assert len(result.segments) == 1
    assert result.segments[0].text == "سلام دنیا"
    assert result.segments[0].end == pytest.approx(1.0)
    assert "no-timestamps" in result.segments[0].flags
    assert result.meta["timings"] == "none"


def test_segment_response_keeps_real_timings(stub_server) -> None:
    base_url, stub = stub_server
    stub.payload = {
        "text": "one two three",
        "language": "en",
        "segments": [
            {"start": 0.0, "end": 1.5, "text": "one two"},
            {"start": 1.5, "end": 3.0, "text": "three"},
        ],
    }
    backend = _backend(base_url)
    result = backend.transcribe(_request(3.0))
    assert result.meta["timings"] == "segments"
    assert [s.text for s in result.segments] == ["one two", "three"]
    assert result.segments[0].start == 0.0
    assert result.segments[1].end == 3.0
    assert all("no-timestamps" not in s.flags for s in result.segments)


def test_word_timings_are_used_when_offered(stub_server) -> None:
    base_url, stub = stub_server
    stub.payload = {
        "text": "hi there",
        "segments": [
            {
                "start": 0.0,
                "end": 1.0,
                "text": "hi there",
                "words": [
                    {"start": 0.0, "end": 0.4, "word": "hi"},
                    {"start": 0.4, "end": 1.0, "word": "there"},
                ],
            }
        ],
    }
    backend = _backend(base_url)
    result = backend.transcribe(_request())
    words = result.segments[0].words
    assert [w.word for w in words] == ["hi", "there"]
    assert words[1].start == pytest.approx(0.4)


def test_whisper_cpp_style_chunks_key(stub_server) -> None:
    base_url, stub = stub_server
    stub.payload = {"text": "x", "chunks": [{"start": 0.0, "end": 1.0, "text": "x"}]}
    backend = _backend(base_url)
    result = backend.transcribe(_request())
    assert result.meta["timings"] == "segments"


def test_vibevoice_style_content_key(stub_server) -> None:
    base_url, stub = stub_server
    stub.payload = {"segments": [{"Start": 0, "End": 2.0, "Content": "متن"}]}
    backend = _backend(base_url)
    result = backend.transcribe(_request())
    assert result.segments[0].text == "متن"


def test_request_carries_language_task_and_hotwords(stub_server) -> None:
    base_url, stub = stub_server
    stub.payload = {"text": "ok"}
    backend = _backend(base_url)
    backend.transcribe(_request(hotwords=("همبستگی", "CTransform2")))
    fields = stub.received["fields"]
    assert fields["language"] == "fa"
    assert "همبستگی" in fields["hotwords"]
    assert "CTransform2" in fields["hotwords"]
    assert fields["response_format"] == "verbose_json"


def test_the_prompt_goes_out_without_hotwords(stub_server) -> None:
    """H6: the prompt sat inside the hotwords branch.

    A run without a glossary sent no prompt at all, and the prompt is the
    largest accuracy lever a quantised model has.
    """
    base_url, stub = stub_server
    stub.payload = {"text": "ok"}
    backend = _backend(base_url)
    request = _request()
    request.prompt = "این یک سخنرانی دانشگاهی به زبان فارسی است."
    backend.transcribe(request)
    assert stub.received["fields"]["prompt"] == "این یک سخنرانی دانشگاهی به زبان فارسی است."


def test_a_temperature_of_zero_goes_out(stub_server) -> None:
    """H6: zero is falsy, so the deterministic setting never reached the
    server."""
    base_url, stub = stub_server
    stub.payload = {"text": "ok"}
    backend = _backend(base_url)
    request = _request()
    request.temperature = 0.0
    backend.transcribe(request)
    assert stub.received["fields"]["temperature"] == "0.0"


def test_an_untimed_segment_is_flagged(stub_server) -> None:
    """H5: the flag was decided after the values were replaced.

    Both held a float by then, so a server that answered without timings
    produced segments that looked measured.
    """
    base_url, stub = stub_server
    stub.payload = {"segments": [{"text": "بدون زمان"}]}
    backend = _backend(base_url)
    result = backend.transcribe(_request())
    assert "no-timestamps" in result.segments[0].flags
    assert result.meta["timings"] == "none"


def test_audio_is_uploaded_as_a_wav(stub_server) -> None:
    base_url, stub = stub_server
    stub.payload = {"text": "ok"}
    backend = _backend(base_url)
    backend.transcribe(_request(seconds=0.5))
    assert stub.received["audio_bytes"] > 1000
    assert stub.received["is_riff"], "the upload should be a real wav payload"


def test_an_error_body_is_not_mistaken_for_an_empty_transcript(stub_server) -> None:
    """Some servers answer HTTP 200 with an error object. It must not be retried."""
    from lecturetron.errors import NonRetryableError

    base_url, stub = stub_server
    stub.payload = {"error": {"message": "model not loaded"}}
    backend = _backend(base_url)
    with pytest.raises(NonRetryableError) as exc:
        backend.transcribe(_request())
    assert "model not loaded" in str(exc.value)


def test_unreachable_server_reports_clearly() -> None:
    from lecturetron.errors import BackendError

    cfg = Settings()
    cfg.model.runtime = "http"
    cfg.model.base_url = "http://127.0.0.1:9/v1"  # discard port
    cfg.llm.request_timeout_s = 1.0
    cfg.model.retries = 0
    backend = create_backend(cfg, model_id="echo")
    with pytest.raises(BackendError) as exc:
        backend.transcribe(_request())
    assert "HTTP transcription failed" in str(exc.value)


def test_server_hint_is_actionable() -> None:
    hint = server_hint("http://127.0.0.1:8080/v1", "cstr/vibevoice-asr-GGUF")
    assert "llama-server" in hint
    assert "8080" in hint


# ---------------------------------------------------------------------------
# captioning with estimated timings
# ---------------------------------------------------------------------------
def test_http_text_only_output_still_makes_subtitles() -> None:
    from lecturetron.config import ExportConfig
    from lecturetron.export import build_cues

    segments = parse_for_captions()
    cues = build_cues(segments, ExportConfig())
    assert cues
    assert all(cue.estimated for cue in cues)


def parse_for_captions() -> list[Segment]:
    from lecturetron.backends.vibevoice import parse_transcription

    return parse_transcription(
        [{"Start": 0, "End": 5, "Content": "این یک متن آزمایشی است که باید شکسته شود"}]
    )


def test_no_python_file_is_written_into_the_repo(tmp_path: Path) -> None:
    """The stub must not leave artefacts where the tests run."""
    assert not list(Path("src").rglob("*.wav"))
    _ = tmp_path


def _doctor_check(env: dict[str, str], name: str) -> dict[str, object]:
    """One doctor check, read from the JSON output.

    The table rendering wraps its detail column at the console width, so an
    assertion on the rendered text depends on the terminal. The JSON payload
    carries the same fact without the wrapping.
    """
    from typer.testing import CliRunner

    from lecturetron.cli.main import app

    result = CliRunner().invoke(app, ["doctor", "--json"], env=env)
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    for check in payload["checks"]:
        if check["check"] == name:
            return check
    raise AssertionError(f"doctor reported no {name!r} check")


def test_doctor_reports_a_reachable_server(stub_server) -> None:
    """doctor must tell the truth about the endpoint the transport will use."""
    base_url, _ = stub_server
    env = {
        "LECTURETRON_MODEL__RUNTIME": "http",
        "LECTURETRON_MODEL__BASE_URL": base_url,
        "LECTURETRON_MODEL__MODEL_ID": "echo",
    }
    check = _doctor_check(env, "ASR server")
    assert check["ok"] is True
    assert "(reachable)" in check["detail"]
    assert "(not reachable)" not in check["detail"]


def test_doctor_flags_an_unreachable_server() -> None:
    env = {
        "LECTURETRON_MODEL__RUNTIME": "http",
        "LECTURETRON_MODEL__BASE_URL": "http://127.0.0.1:9/v1",
        "LECTURETRON_MODEL__MODEL_ID": "echo",
    }
    check = _doctor_check(env, "ASR server")
    assert check["ok"] is False
    assert "(not reachable)" in check["detail"]


def test_doctor_finds_a_server_that_serves_only_the_health_route(stub_server) -> None:
    """A whisper.cpp server serves no models route and answers the health
    route instead, and the AMD path runs on that server."""
    base_url, stub = stub_server
    stub.routes = {"/v1/health"}
    env = {
        "LECTURETRON_MODEL__RUNTIME": "http",
        "LECTURETRON_MODEL__BASE_URL": base_url,
        "LECTURETRON_MODEL__MODEL_ID": "echo",
    }
    check = _doctor_check(env, "ASR server")
    assert check["ok"] is True
    assert "(reachable)" in check["detail"]


def test_the_non_retryable_error_short_circuits_the_retry_loop(stub_server) -> None:
    """One 400 must cost one request, not three."""
    base_url, stub = stub_server
    stub.payload = {"detail": "bad request"}
    stub.status = 400
    cfg = Settings()
    cfg.model.runtime = "http"
    cfg.model.base_url = base_url
    cfg.model.retries = 2
    cfg.model.retry_backoff_s = 0.0
    backend = create_backend(cfg, model_id="echo")
    with pytest.raises(BackendError) as exc:
        backend.transcribe(_request())
    assert isinstance(exc.value, NonRetryableError)
    assert stub.calls == 1
