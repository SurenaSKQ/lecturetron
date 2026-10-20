"""Noise handling for bad lecture recordings.

The stages run in order, and DenoiseConfig switches each one on its own:
highpass, preemphasis, spectral gate, loudness, clip guard.

The default spectral gate runs on plain numpy FFT, so it needs no noisereduce
install. Setting method to "noisereduce" uses that library's stationary and
non-stationary reducers.

Lecture hall audio sits under broadband HVAC noise and low-frequency rumble.
Whisper-family decoders hallucinate on long stretches of low-energy noise, and
Persian models suffer more because vowel information rides on low-energy
formants. A gentle gate plus consistent loudness recovers more than a bigger
model does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lecturetron.config.settings import DenoiseConfig
from lecturetron.logging_setup import get_logger

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

__all__ = [
    "AudioProcessor",
    "apply_denoise",
    "estimate_noise_profile",
    "normalize_loudness",
    "spectral_gate",
]

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# filters
# ---------------------------------------------------------------------------
def _highpass(x: np.ndarray, sample_rate: int, cutoff: float) -> np.ndarray:
    """First-order highpass, built in the frequency domain."""
    import numpy as np

    if cutoff <= 0 or x.size == 0:
        return x
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)
    spectrum = np.fft.rfft(x)
    gain = 1.0 / (1.0 + (cutoff / np.maximum(freqs, 1e-6)) ** 2)
    return np.fft.irfft(spectrum * gain, n=x.size).astype("float32")


def _lowpass(x: np.ndarray, sample_rate: int, cutoff: float) -> np.ndarray:
    import numpy as np

    if cutoff <= 0 or cutoff >= sample_rate / 2 or x.size == 0:
        return x
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)
    spectrum = np.fft.rfft(x)
    gain = 1.0 / (1.0 + (np.maximum(freqs, 1e-6) / cutoff) ** 4)
    return np.fft.irfft(spectrum * gain, n=x.size).astype("float32")


def _preemphasis(x: np.ndarray, coeff: float) -> np.ndarray:
    if coeff <= 0 or x.size == 1:
        return x
    out = x.copy()
    out[1:] -= coeff * x[:-1]
    return out


# ---------------------------------------------------------------------------
# spectral gate
# ---------------------------------------------------------------------------
def estimate_noise_profile(
    x: np.ndarray, *, percentile: float = 15.0, frame_len: int = 1024
) -> np.ndarray:
    """Per-bin noise magnitude estimated from the quietest frames."""
    import numpy as np

    if x.size < frame_len:
        return np.abs(np.fft.rfft(x, n=frame_len))

    count = x.size // frame_len
    frames = x[: count * frame_len].reshape(count, frame_len)
    window = np.hanning(frame_len).astype("float32")
    spectra = np.abs(np.fft.rfft(frames * window, axis=1))
    return np.percentile(spectra, percentile, axis=0).astype("float32")


def _fit_bins(noise: np.ndarray, bins: int) -> np.ndarray:
    """Fit a noise profile onto the bin count of the window."""
    import numpy as np

    if noise.size == bins:
        return noise
    if noise.size == 0:
        return np.zeros(bins, dtype="float32")
    source = np.linspace(0.0, 1.0, num=noise.size)
    target = np.linspace(0.0, 1.0, num=bins)
    return np.interp(target, source, noise).astype("float32")


def spectral_gate(
    x: np.ndarray,
    *,
    n_fft: int = 1024,
    hop: int = 256,
    floor: float = 0.06,
    strength: float = 1.0,
    noise: np.ndarray | None = None,
    window: np.ndarray | None = None,
) -> np.ndarray:
    """Attenuate bins that sit far below the estimated noise floor."""
    import numpy as np

    if x.size == 0 or floor <= 0:
        return x

    if window is None:
        window = np.hanning(n_fft + 1)[:n_fft].astype("float32")
    bins = n_fft // 2 + 1
    if noise is None:
        noise = estimate_noise_profile(x, frame_len=n_fft)
    else:
        noise = _fit_bins(noise, bins)

    # The window keeps the same size for every block, so the noise profile and
    # the spectra always carry the same number of bins. Shrinking the window
    # for a short block broke that, and the two could not be broadcast
    # together.
    pad = n_fft
    padded = np.pad(x, (pad, pad), mode="reflect")
    count = 1 + (padded.size - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(count, n_fft),
        strides=(padded.strides[0] * hop, padded.strides[0]),
        writeable=False,
    )
    spectra = np.fft.rfft(frames * window, axis=1)

    threshold = np.maximum(noise[None, :] * floor, 1e-8)
    mask = np.clip((np.abs(spectra) - threshold) / (threshold + 1e-8), 0.0, 1.0) ** strength
    cleaned = np.fft.irfft(spectra * mask, n=n_fft, axis=1) * window

    idx = (
        np.arange(count, dtype="int64")[:, None] * hop + np.arange(n_fft, dtype="int64")[None, :]
    ).ravel()
    length = int(idx.max()) + 1
    acc = np.bincount(idx, weights=cleaned.ravel(), minlength=length)
    counts = np.bincount(idx, minlength=length).astype("float64")

    overlap = np.zeros(length, dtype="float64")
    np.divide(acc, counts, out=overlap, where=counts > 0)

    # The overlap-add reconstructs the signal in the padded domain, and the
    # padding sits in front of the first real sample. Reading the result from
    # index zero delayed the output by n_fft samples, which is 64 ms at
    # 16 kHz, and every timestamp of the transcript was that much late.
    start = min(pad, max(0, length - x.size))
    out = overlap[start : start + x.size]
    if out.size < x.size:
        out = np.pad(out, (0, x.size - out.size))
    out = out.astype("float32")

    # normalise the gain to unity so loudness does not drift
    in_rms = float(np.sqrt(np.mean(np.square(x))) + 1e-9)
    out_rms = float(np.sqrt(np.mean(np.square(out))) + 1e-9)
    if out_rms > 0:
        out = np.clip(out * (in_rms / out_rms), -1.0, 1.0).astype("float32")
    return out


# ---------------------------------------------------------------------------
# loudness
# ---------------------------------------------------------------------------
def normalize_loudness(
    x: np.ndarray,
    *,
    mode: str = "rms",
    target_dbfs: float = -20.0,
    max_gain_db: float = 18.0,
    peak_guard: float = 0.98,
) -> np.ndarray:
    """Bring a block to a consistent level without clipping."""
    import numpy as np

    if mode == "none" or x.size == 0:
        return x

    if mode == "peak":
        peak = float(np.max(np.abs(x))) + 1e-9
        gain_db = 20.0 * np.log10(peak_guard / peak)
    elif mode == "ebu":
        try:  # pragma: no cover - optional extra
            import pyloudnorm as pyln

            meter = pyln.Meter(_sample_rate_guess(x))
            gain_db = target_dbfs - 20.0 * np.log10(meter.integrated_loudness(x) + 1e-9)
        except Exception:
            rms = float(np.sqrt(np.mean(np.square(x))) + 1e-9)
            gain_db = target_dbfs - 20.0 * np.log10(rms)
    else:
        rms = float(np.sqrt(np.mean(np.square(x))) + 1e-9)
        gain_db = target_dbfs - 20.0 * np.log10(rms)

    gain_db = float(np.clip(gain_db, -max_gain_db, max_gain_db))
    out = x * (10.0 ** (gain_db / 20.0))
    peak = float(np.max(np.abs(out)))
    if peak > peak_guard:
        out = out * (peak_guard / peak)
    return out.astype("float32")


def _sample_rate_guess(x: np.ndarray) -> int:
    return 16_000


# ---------------------------------------------------------------------------
# public entry points
# ---------------------------------------------------------------------------
def apply_denoise(
    x: np.ndarray,
    sample_rate: int,
    cfg: DenoiseConfig,
    *,
    noise: np.ndarray | None = None,
) -> np.ndarray:
    """Run the full chain over one block. Returns float32, same length."""
    import numpy as np

    if x.size == 0:
        return x
    out = np.asarray(x, dtype="float32").reshape(-1).copy()

    if cfg.highpass_hz > 0:
        out = _highpass(out, sample_rate, cfg.highpass_hz)
    if cfg.lowpass_hz:
        out = _lowpass(out, sample_rate, cfg.lowpass_hz)
    if cfg.preemphasis > 0:
        out = _preemphasis(out, cfg.preemphasis)

    if cfg.method == "spectral_gate" and cfg.spectral_floor > 0:
        out = spectral_gate(
            out,
            floor=cfg.spectral_floor,
            strength=cfg.noise_reduction_strength,
            noise=noise,
        )
    elif cfg.method == "noisereduce":
        out = _noisereduce(out, sample_rate, cfg.noise_reduction_strength, stationary=False)
    elif cfg.method == "afftdn":  # pragma: no cover - needs ffmpeg
        out = _noisereduce(out, sample_rate, cfg.noise_reduction_strength, stationary=True)

    out = normalize_loudness(
        out,
        mode=cfg.loudness,
        target_dbfs=cfg.target_dbfs,
        max_gain_db=cfg.max_gain_db,
    )
    return out.astype("float32")


def _noisereduce(
    x: np.ndarray, sample_rate: int, strength: float, stationary: bool
) -> np.ndarray:  # pragma: no cover - optional extra
    try:
        import noisereduce as nr

        algo = nr.reduce_noise(y=x, sr=sample_rate, stationary=stationary)
        return np.asarray(algo, dtype="float32")
    except Exception as exc:
        log.warning("noisereduce failed (%s); falling back to spectral gate", exc)
        return spectral_gate(x, strength=strength)


class AudioProcessor:
    """Stateful wrapper so the noise profile is estimated once per project.

    Estimation reads the quietest frames of the first block. In a lecture
    recording those frames hold the room tone between sentences.
    """

    def __init__(self, sample_rate: int, cfg: DenoiseConfig) -> None:
        self.sample_rate = sample_rate
        self.cfg = cfg
        self._noise: np.ndarray | None = None
        self._noise_seen_s = 0.0

    @property
    def is_primed(self) -> bool:
        return self._noise is not None

    def prime(self, block: np.ndarray) -> None:
        """Estimate the noise profile from a block of audio."""
        if not self.cfg.active or block.size == 0:
            return
        take = max(1, int(self.cfg.noise_sample_seconds * self.sample_rate))
        head = block[:take] if block.size > take else block
        self._noise = estimate_noise_profile(head, percentile=self.cfg.noise_percentile)
        log.debug("noise profile estimated from %s s of audio", head.size / self.sample_rate)

    def process(self, block: np.ndarray) -> np.ndarray:
        import numpy as np

        if not self.cfg.active:
            return np.asarray(block, dtype="float32").reshape(-1)
        return apply_denoise(block, self.sample_rate, self.cfg, noise=self._noise)

    def process_stream(self, blocks: Any) -> Any:
        """Generator form: primes on the first block, then processes each one."""
        first = True
        for block in blocks:
            if first:
                self.prime(block)
                first = False
            yield self.process(block)
