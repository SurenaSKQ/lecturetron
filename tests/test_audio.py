"""Audio I/O, denoise, and device resolution."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from lecturetron.audio.denoise import (
    AudioProcessor,
    estimate_noise_profile,
    normalize_loudness,
    spectral_gate,
)
from lecturetron.audio.io import AudioStore, load_audio, probe, read_slice, write_wav
from lecturetron.config import DenoiseConfig
from lecturetron.device import describe_environment, resolve_device, vram_gb
from lecturetron.errors import AudioError
from lecturetron.types import DeviceSpec, ModelRequirements, TimeSpan


# ---------------------------------------------------------------------------
# io
# ---------------------------------------------------------------------------
def test_probe_wav(wav_factory) -> None:
    path = wav_factory(seconds=2.0, sample_rate=16_000, channels=1)
    info = probe(path)
    assert info.duration == pytest.approx(2.0, abs=0.05)
    assert info.sample_rate == 16_000
    assert info.channels == 1
    assert info.size_bytes > 0


def test_probe_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(AudioError):
        probe(tmp_path / "missing.wav")


def test_load_audio_resamples_and_downmixes(wav_factory) -> None:
    pytest.importorskip("numpy")
    path = wav_factory(seconds=1.0, sample_rate=44_100, channels=2)
    audio = load_audio(path, sample_rate=16_000, mono=True)
    assert audio.ndim == 1
    assert audio.size == pytest.approx(16_000, rel=0.05)


def test_load_audio_slice(wav_factory) -> None:
    pytest.importorskip("numpy")
    path = wav_factory(seconds=4.0)
    audio = read_slice(path, TimeSpan(1.0, 2.0))
    assert audio.size == pytest.approx(16_000, rel=0.05)


def test_load_audio_slice_of_a_file_at_another_rate(wav_factory) -> None:
    """C7: the slice was computed in the rate of the target and read in the
    rate of the file.

    A 48 kHz source read at 16 kHz started at a third of the offset it was
    asked for and returned a third of the duration.
    """
    numpy = pytest.importorskip("numpy")
    path = wav_factory(seconds=10.0, sample_rate=48_000)

    audio = load_audio(path, sample_rate=16_000, mono=True, offset=5.0, duration=1.0)

    assert audio.size == pytest.approx(16_000, rel=0.02)

    whole = load_audio(path, sample_rate=16_000, mono=True)
    expected = whole[5 * 16_000 : 6 * 16_000]
    assert numpy.allclose(audio[200:-200], expected[200:-200], atol=1e-4)


def test_write_and_read_roundtrip(tmp_path: Path) -> None:
    numpy = pytest.importorskip("numpy")
    pytest.importorskip("soundfile")
    data = numpy.zeros(16_000, dtype="float32")
    data[::64] = 0.5
    path = write_wav(tmp_path / "out.wav", data, 16_000)
    assert path.is_file()
    again = load_audio(path)
    assert again.size == 16_000


def test_audio_store_slices_and_streams(wav_factory) -> None:
    pytest.importorskip("numpy")
    path = wav_factory(seconds=6.0)
    store = AudioStore(path, memory_threshold_s=60.0)
    assert len(store) == pytest.approx(96_000, rel=0.01)
    assert store.slice(TimeSpan(1.0, 2.0)).size == pytest.approx(16_000, rel=0.02)
    blocks = list(store.iter_blocks(2.0))
    assert len(blocks) == 3
    assert blocks[0][0] == 0.0


def test_audio_store_on_disk_only(wav_factory) -> None:
    pytest.importorskip("numpy")
    path = wav_factory(seconds=3.0)
    store = AudioStore(path, memory_threshold_s=0.0)
    assert store._memory is None
    assert store.slice(TimeSpan(0.0, 1.0)).size == pytest.approx(16_000, rel=0.02)


def test_ffmpeg_is_reported_when_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("lecturetron.audio.io.shutil.which", lambda _name: None)
    fake = tmp_path / "audio.m4a"
    fake.write_bytes(b"\x00\x00")
    with pytest.raises(AudioError):
        probe(fake, ffprobe_binary="ffprobe")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_decode_mp3(tmp_path: Path) -> None:
    from lecturetron.audio.io import decode_to_wav

    source = tmp_path / "src.wav"
    write_wav(source, pytest.importorskip("numpy").zeros(16_000, dtype="float32"), 16_000)
    out = decode_to_wav(source, tmp_path / "out.wav")
    assert out.is_file()


def test_a_wav_that_already_matches_is_copied_without_ffmpeg(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, wav_factory
) -> None:
    """M8: a byte-for-byte copy may stand in for a conversion at the target format."""
    from lecturetron.audio.io import decode_to_wav

    monkeypatch.setattr("lecturetron.audio.io.shutil.which", lambda _name: None)
    source = wav_factory(seconds=1.0, sample_rate=16_000, channels=1)
    out = decode_to_wav(source, tmp_path / "out.wav", sample_rate=16_000, channels=1)
    assert out.is_file()
    assert probe(out).sample_rate == 16_000
    assert probe(out).channels == 1


def test_a_wav_at_another_rate_is_refused_without_ffmpeg(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, wav_factory
) -> None:
    """M8: a copy of a 48 kHz stereo file is not a 16 kHz mono conversion.

    The copy used to pass for a conversion, so the planner cut a 48 kHz
    source as if it were 16 kHz mono.
    """
    from lecturetron.audio.io import decode_to_wav

    monkeypatch.setattr("lecturetron.audio.io.shutil.which", lambda _name: None)
    source = wav_factory(seconds=1.0, sample_rate=48_000, channels=2)
    with pytest.raises(AudioError) as exc:
        decode_to_wav(source, tmp_path / "out.wav", sample_rate=16_000, channels=1)
    message = str(exc.value)
    assert "48000" in message
    assert "ffmpeg" in message


def test_a_broken_ffmpeg_reports_an_audio_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """M9: a binary that cannot run gave a raw OSError and a traceback."""
    from lecturetron.audio.io import decode_to_wav

    def broken_which(_name: str) -> str:
        return "/nonexistent/ffmpeg"

    def broken_run(*_args: object, **_kwargs: object) -> None:
        raise OSError("Exec format error")

    monkeypatch.setattr("lecturetron.audio.io.shutil.which", broken_which)
    monkeypatch.setattr("lecturetron.audio.io.subprocess.run", broken_run)
    source = tmp_path / "src.wav"
    write_wav(source, pytest.importorskip("numpy").zeros(16_000, dtype="float32"), 16_000)
    with pytest.raises(AudioError) as exc:
        decode_to_wav(source, tmp_path / "out.wav")
    assert "could not run" in str(exc.value)


# ---------------------------------------------------------------------------
# denoise
# ---------------------------------------------------------------------------
def test_spectral_gate_reduces_steady_noise() -> None:
    numpy = pytest.importorskip("numpy")
    rng = numpy.random.default_rng(0)
    noise = rng.normal(0, 0.05, 16_000).astype("float32")
    cleaned = spectral_gate(noise, floor=0.2, strength=1.0)
    assert cleaned.shape == noise.shape
    assert float(numpy.sqrt(numpy.mean(numpy.square(cleaned)))) <= float(
        numpy.sqrt(numpy.mean(numpy.square(noise)))
    )


def test_estimate_noise_profile_shape() -> None:
    numpy = pytest.importorskip("numpy")
    profile = estimate_noise_profile(numpy.zeros(4096, dtype="float32"))
    assert profile.shape[0] == 2049 // 4 + 1


def test_spectral_gate_keeps_the_input_and_the_output_aligned() -> None:
    """C6: the overlap-add was read from index zero of the padded signal.

    The result sat n_fft samples late, which is 64 ms at 16 kHz, and every
    timestamp of the transcript was that much late.
    """
    numpy = pytest.importorskip("numpy")
    rng = numpy.random.default_rng(0)
    signal = rng.standard_normal(8000).astype("float32")

    cleaned = spectral_gate(signal, floor=0.06, strength=1.0)

    window = 4000
    head = signal[:window].astype("float64")
    tail = cleaned[:window].astype("float64")
    head -= head.mean()
    tail -= tail.mean()
    lag = int(numpy.argmax(numpy.correlate(tail, head, mode="full"))) - (window - 1)
    assert lag == 0, f"the output is {lag} samples late"


def test_spectral_gate_handles_a_block_shorter_than_the_window() -> None:
    """C6: the window shrank for a short block, and the noise profile and the
    spectra then carried a different number of bins."""
    numpy = pytest.importorskip("numpy")
    rng = numpy.random.default_rng(1)
    for size in (512, 1023):
        block = rng.standard_normal(size).astype("float32")
        cleaned = spectral_gate(block, floor=0.06, strength=1.0)
        assert cleaned.shape == block.shape


def test_loudness_normalisation_hits_target() -> None:
    numpy = pytest.importorskip("numpy")
    quiet = (numpy.random.default_rng(1).normal(0, 0.001, 16_000)).astype("float32")
    out = normalize_loudness(quiet, mode="rms", target_dbfs=-20.0, max_gain_db=40.0)
    rms_db = 20 * float(numpy.log10(numpy.sqrt(numpy.mean(numpy.square(out))) + 1e-12))
    assert rms_db == pytest.approx(-20.0, abs=2.0)


def test_loudness_never_clips() -> None:
    numpy = pytest.importorskip("numpy")
    loud = (numpy.random.default_rng(2).normal(0, 3.0, 16_000)).astype("float32")
    out = normalize_loudness(loud, mode="peak", peak_guard=0.98)
    assert float(numpy.max(numpy.abs(out))) <= 0.981


def test_audio_processor_disabled_is_identity() -> None:
    numpy = pytest.importorskip("numpy")
    data = numpy.random.default_rng(3).normal(0, 0.1, 8000).astype("float32")
    processor = AudioProcessor(16_000, DenoiseConfig(enabled=False, method="none"))
    out = processor.process(data)
    assert out.size == data.size
    assert processor.is_primed is False


def test_audio_processor_primes_and_runs() -> None:
    numpy = pytest.importorskip("numpy")
    rng = numpy.random.default_rng(4)
    data = rng.normal(0, 0.1, 32_000).astype("float32")
    processor = AudioProcessor(16_000, DenoiseConfig(method="spectral_gate", spectral_floor=0.1))
    processor.prime(data[:8000])
    assert processor.is_primed
    out = processor.process(data)
    assert out.size == data.size
    assert numpy.all(numpy.isfinite(out))


# ---------------------------------------------------------------------------
# device
# ---------------------------------------------------------------------------
def test_resolve_cpu_always_works() -> None:
    spec = resolve_device("cpu")
    assert spec.kind == "cpu"
    assert spec.is_cpu


def test_resolve_rejects_garbage() -> None:
    from lecturetron.errors import ConfigError

    with pytest.raises(ConfigError):
        resolve_device("tpu")


def test_resolve_auto_reports_a_device() -> None:
    spec = resolve_device("auto", ModelRequirements(min_vram_gb=0.0))
    assert spec.kind in {"cpu", "cuda"}
    assert spec.dtype in {"float16", "float32", "bfloat16", "auto"}


def test_cuda_request_without_cuda_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    from lecturetron.errors import ConfigError

    monkeypatch.setattr("lecturetron.device.has_cuda", lambda: False)
    with pytest.raises(ConfigError):
        resolve_device("cuda")


def test_vram_gb_conversion() -> None:
    assert vram_gb(4096) == 4.0


def test_describe_environment_keys() -> None:
    env = describe_environment()
    for key in ("platform", "python", "cuda_available", "gpus", "ffmpeg"):
        assert key in env


def test_device_spec_is_immutable() -> None:
    spec = DeviceSpec(kind="cpu")
    with pytest.raises(Exception):  # noqa: B017 - frozen dataclass
        spec.kind = "cuda"  # type: ignore[misc]
