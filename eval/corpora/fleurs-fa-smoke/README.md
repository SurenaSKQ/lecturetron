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

These are clean read utterances. This subset helps catch Persian model,
normalization, and evaluation regressions; it does not represent noisy
classroom recordings, long-form lectures, or a quality qualification gate.
The preparation script also writes `manifest-noisy-10db.toml`, which uses
deterministic additive white noise at a target 10 dB SNR. That variant is a
controlled synthetic stress test, not a classroom-noise recording.

After preparing the audio and generating hypotheses with `lecturetron eval
transcribe`, score an output directory with:

```powershell
cargo run -p lecturetron-cli -- eval corpus `
  --manifest eval/corpora/fleurs-fa-smoke/manifest.toml `
  --hypothesis-dir tmp/fleurs-fa-smoke/hypotheses/qwen3-vulkan
```
