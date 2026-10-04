"""What we verified about faster-whisper 1.2.1 / CTranslate2 4.8.2 on real hardware.

These are not guesses: every assertion here corresponds to something observed
while running ``scripts/probe_whisper.py`` on an RTX 2050 with Windows, or read
directly out of the installed library's source.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lecturetron.device import (
    ctranslate2_cuda_status,
    cuda_dll_dirs,
    ensure_cuda_runtime_on_path,
)

faster_whisper = pytest.importorskip("faster_whisper")

MODEL_BIN = "model.bin"


# ---------------------------------------------------------------------------
# the finetune question
# ---------------------------------------------------------------------------
def test_download_model_only_fetches_ctranslate2_files() -> None:
    """A repo id is used verbatim, but only CTranslate2 files are fetched.

    This is the whole answer to "can faster-whisper load a finetune": the weights
    file it looks for is `model.bin`, which only a converted build has. A plain
    `transformers` checkpoint ships `model.safetensors`.
    """
    import inspect

    from faster_whisper import utils

    source = inspect.getsource(utils.download_model)
    assert MODEL_BIN in source
    assert "safetensors" not in source
    for required in ("config.json", "tokenizer.json", "preprocessor_config.json"):
        assert required in source


def test_repo_ids_are_used_verbatim() -> None:
    from faster_whisper import utils

    # no "/" -> looked up in the size table and mapped to a converted repo
    assert utils._MODELS["large-v3"] != "openai/whisper-large-v3"
    assert "Systran" in utils._MODELS["large-v3"]
    assert "Systran" in utils._MODELS["small"]


def test_a_directory_is_loaded_as_is() -> None:
    """`os.path.isdir(...)` short-circuits the download, so a local build works."""
    import inspect

    from faster_whisper import WhisperModel

    source = inspect.getsource(WhisperModel.__init__)
    assert "os.path.isdir(model_size_or_path)" in source


# ---------------------------------------------------------------------------
# constructor / transcribe signatures
# ---------------------------------------------------------------------------
def test_device_index_is_a_constructor_argument() -> None:
    import inspect

    from faster_whisper import WhisperModel

    params = inspect.signature(WhisperModel.__init__).parameters
    assert "device_index" in params
    assert "download_root" in params
    assert "compute_type" in params
    assert "offload_directory" not in params  # arrives via **model_kwargs


def test_transcribe_has_no_cuda_device_index() -> None:
    """The bug this file exists to prevent: passing it raises at inference time."""
    import inspect

    from faster_whisper import WhisperModel

    params = inspect.signature(WhisperModel.transcribe).parameters
    assert "cuda_device_index" not in params
    for expected in (
        "word_timestamps",
        "vad_filter",
        "initial_prompt",
        "hotwords",
        "max_new_tokens",
        "condition_on_previous_text",
        "hallucination_silence_threshold",
    ):
        assert expected in params


def test_hotwords_is_native_in_this_version() -> None:
    import inspect

    from faster_whisper import WhisperModel

    assert "hotwords" in inspect.signature(WhisperModel.transcribe).parameters


def test_detect_language_exists() -> None:
    from faster_whisper import WhisperModel

    assert hasattr(WhisperModel, "detect_language")


# ---------------------------------------------------------------------------
# catalog must point at what actually loads
# ---------------------------------------------------------------------------
def test_whisper_repos_are_ctranslate2_builds() -> None:
    from lecturetron.types.model import get_spec

    for spec_id in ("whisper-large-v3", "whisper-large-v3-turbo", "whisper-small"):
        spec = get_spec(spec_id)
        assert spec.repo is not None
        assert "Systran" in spec.repo, f"{spec_id} must load a CTranslate2 build"
        assert spec.upstream_repo is not None
        assert spec.upstream_repo.startswith("openai/")


def test_whisper_licenses_are_recorded_separately() -> None:
    from lecturetron.types.model import get_spec

    spec = get_spec("whisper-large-v3")
    assert spec.license == "mit"  # the Systran build we ship
    assert spec.upstream_license == "apache-2.0"  # the OpenAI weights


def test_compute_type_passes_through_only_when_supported(settings) -> None:
    from lecturetron.backends.registry import create_backend

    settings.model.model_id = "whisper-small"
    settings.model.device = "cpu"
    backend = create_backend(settings)
    supported = backend._supported_compute_types()

    settings.model.quantization = "int8"
    assert backend._compute_type() == "int8"

    settings.model.quantization = "gguf-q6_k_xl"
    assert backend._compute_type() in supported
    assert backend._compute_type() != "gguf-q6_k_xl"

    settings.model.quantization = "none"
    assert backend._compute_type() in supported


# ---------------------------------------------------------------------------
# runtime helpers we had to add because of what we found
# ---------------------------------------------------------------------------
def test_avg_logprob_becomes_a_bounded_probability() -> None:
    """Whisper's avg_logprob is negative; it must never land in `confidence`."""
    from lecturetron.backends.whisper import _logprob_to_prob, _prob
    from lecturetron.types import Segment

    # a log probability is exponentiated, not clamped
    assert _logprob_to_prob(-0.16) == pytest.approx(0.85, abs=0.01)
    assert _logprob_to_prob(0.0) == pytest.approx(1.0)
    assert _logprob_to_prob(-50.0) == pytest.approx(0.0, abs=1e-9)
    assert _logprob_to_prob(None) is None
    Segment(start=0.0, end=1.0, text="x", confidence=_logprob_to_prob(-0.16))

    # a real probability is only clamped
    assert _prob(0.42) == pytest.approx(0.42)
    assert _prob(2.0) == 1.0


def test_conversion_reports_missing_torch_clearly(settings) -> None:
    from lecturetron.backends.whisper import convert_to_ctranslate2
    from lecturetron.errors import BackendError

    pytest.importorskip("ctranslate2")
    try:
        import torch  # noqa: F401

        pytest.skip("torch is installed, the missing-torch path cannot be exercised")
    except ImportError:
        pass

    with pytest.raises(BackendError) as exc:
        convert_to_ctranslate2("openai/whisper-tiny", Path("unused-ct2-dir"))
    message = str(exc.value)
    assert "torch" in message
    assert "download.pytorch.org/whl/cpu" in message


def test_conversion_does_not_precreate_the_output_dir(tmp_path: Path) -> None:
    """TransformersConverter refuses a pre-existing directory; we must not create it."""
    from lecturetron.backends.whisper import convert_to_ctranslate2
    from lecturetron.errors import BackendError

    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        pytest.skip("needs torch + transformers to reach the converter")

    out = tmp_path / "ct2"
    try:
        convert_to_ctranslate2("openai/whisper-tiny", out)
    except BackendError as exc:
        # A download or conversion failure is fine; a pre-created dir is not.
        assert "already exists" not in str(exc)
    assert not out.exists() or (out / "model.bin").is_file()


# ---------------------------------------------------------------------------
# CUDA runtime plumbing
# ---------------------------------------------------------------------------
def test_ct2_status_shape() -> None:
    status = ctranslate2_cuda_status()
    assert "installed" in status
    assert "devices" in status
    if status["installed"]:
        assert isinstance(status["devices"], int)


def test_dll_directories_are_absolute_and_exist() -> None:
    for path in cuda_dll_dirs():
        assert path.is_absolute()
        assert path.is_dir()


def test_ensure_cuda_runtime_is_idempotent() -> None:
    first = ensure_cuda_runtime_on_path()
    second = ensure_cuda_runtime_on_path()
    assert first == second


def test_device_resolution_does_not_require_torch() -> None:
    """CTranslate2 can use the GPU on a machine with no torch at all.

    This is the bug that made `--device cuda` fail on a machine that runs
    faster-whisper perfectly well: `has_cuda()` used to mean "torch sees CUDA".
    """
    from lecturetron.device import cuda_runtimes, has_cuda

    runtimes = cuda_runtimes()
    if not runtimes:
        pytest.skip("no CUDA-capable runtime installed")

    assert has_cuda() is True
    assert "torch" in runtimes or "ctranslate2" in runtimes

    from lecturetron.device import resolve_device

    device = resolve_device("cuda")
    assert device.is_cuda
    assert device.total_vram_gb is None or device.total_vram_gb > 0
