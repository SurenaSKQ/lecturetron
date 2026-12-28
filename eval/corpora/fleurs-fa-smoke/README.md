# Persian FLEURS-R smoke subset

This directory describes an eight-utterance Persian ASR smoke set. Run
`python scripts/prepare_fleurs_smoke.py` to stream the selected WAV files from
the pinned source and regenerate the references and manifest. The audio files
are ignored by Git; the original archive is not retained. The helper selects
the first eight WAV entries in source archive order, so this is a stable smoke
subset rather than a representative random sample.

The source is the `fa_ir` test split from the `google/fleurs-r` dataset at
revision `c621c0b7b569dcebcd50273a187a35d1a1fc895f`. The dataset card declares
CC BY 4.0. Attribution: Google FLEURS-R dataset, Persian (`fa_ir`) test split.
This subset selects eight utterances and preserves their supplied transcript
references. Source: <https://huggingface.co/datasets/google/fleurs-r>.

The same pinned source can prepare another locale. For example, an English
slice can be written to an ignored scratch directory with:

```powershell
python scripts/prepare_fleurs_smoke.py `
  --locale en_us --language en --output-dir tmp/fleurs-en-smoke
```

The locale selects the FLEURS-R archive directory; `--language` sets the
ISO 639-1 language tag consumed by LectureTron's evaluator. Each run writes
matching clean and deterministic synthetic 10 dB noise manifests. Keep
separate output directories for each locale so references and audio remain
paired with their manifests.

These are clean read utterances. This subset helps catch Persian model,
normalization, and evaluation regressions; it does not represent noisy
classroom recordings, long-form lectures, or a quality qualification gate.
The preparation script also writes `manifest-noisy-10db.toml`, which uses
deterministic additive white noise at a target 10 dB SNR. That variant is a
controlled synthetic stress test, not a classroom-noise recording.

## Local smoke results

The following runs used Qwen3-ASR Q8_0 through Wavo on a Windows AMD Radeon
RX 5700 XT with the Vulkan adapter selected explicitly. Scores are
reference-weighted over these eight utterances only.

| Model | Clean CER | Clean WER | Synthetic 10 dB CER | Synthetic 10 dB WER |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-ASR 0.6B Q8_0 | 34.04% | 63.13% | 38.42% | 66.67% |
| Qwen3-ASR 1.7B Q8_0 | 30.04% | 54.55% | 29.79% | 54.55% |

The 1.7B artifact was 2,185,030,624 bytes with SHA-256
`9a0d81792dfea2d5f278b8a63deb3ea6e02139ce42c2301f32ea19c4f77526b7`.
The synthetic-noise aggregate is nearly unchanged from clean audio, but
individual utterances vary substantially; this does not establish noise
robustness. These results are diagnostic smoke evidence, not representative
quality measurements, model rankings, or 4 GB/8 GB VRAM qualification. The
GPU memory observation available for this machine was system-wide and cannot
be attributed precisely to this model.

After preparing the audio and generating hypotheses with `lecturetron eval
transcribe`, score an output directory with:

```powershell
cargo run -p lecturetron-cli -- eval corpus `
  --manifest eval/corpora/fleurs-fa-smoke/manifest.toml `
  --hypothesis-dir tmp/fleurs-fa-smoke/hypotheses/qwen3-vulkan
```
