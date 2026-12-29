# English FLEURS-R smoke subset

This is an eight-utterance English ASR smoke set. The manifest and transcript
references are tracked; WAV files are ignored. Regenerate all local audio and
references from the pinned source with:

```powershell
python scripts/prepare_fleurs_smoke.py `
  --locale en_us --language en `
  --output-dir eval/corpora/fleurs-en-smoke
```

The source is the `en_us` test split of `google/fleurs-r` at revision
`c621c0b7b569dcebcd50273a187a35d1a1fc895f`. The dataset card declares CC BY
4.0. Attribution: Google FLEURS-R dataset, English (`en_us`) test split.
Source: <https://huggingface.co/datasets/google/fleurs-r>.

The paired noisy manifest uses deterministic additive white noise at a target
10 dB SNR. This is a synthetic stress condition, not room or classroom noise.
The small subset does not qualify long-form accuracy or model quality.

## Local smoke result

The following run used `whisper-tiny-q8_0` through the whisper.cpp adapter on
CPU. Scores are weighted over the eight items only.

| Condition | CER | WER |
| --- | ---: | ---: |
| Clean read speech | 18.63% | 24.86% |
| Synthetic white noise, 10 dB SNR | 30.16% | 45.41% |

The model file SHA-256 was
`c2085835d3f50733e2ff6e4b41ae8a2b8d8110461e18821b09a15c40c42d1cca`.
Per-item hypotheses and run journals remain in ignored `tmp/`; the shared
corpus manifests and references let another backend reproduce the comparison.

### Same-artifact Wavo CPU/Vulkan spot check

The first item (`6873447881355850328`, 5.64 seconds) was also run with the
Wavo Whisper tiny Q8_0 GGUF on CPU and on the AMD Radeon RX 5700 XT through
Vulkan. Both Wavo runs produced byte-identical hypothesis files and scored
20.78% CER / 19.05% WER on this item.

| Backend | Recorded run time | Actual device |
| --- | ---: | --- |
| Wavo CPU | 27,101 ms | CPU |
| Wavo Vulkan | 1,118 ms | AMD Radeon RX 5700 XT |

The shared GGUF artifact SHA-256 was
`325b9c7997cd1eff81ef709d55766565e71be696130cc3a3d444713798706834`.
This one-item result checks CPU/Vulkan output parity and execution only; it
does not establish general accuracy or performance. Run records and hypotheses
remain in ignored `tmp/fleurs-en-one/`.

### Parakeet v3 same-artifact CPU/Vulkan spot check

The same first English item was run with the same Wavo Parakeet v3 Q8_0 GGUF
on CPU and on the AMD Radeon RX 5700 XT through Vulkan. Both outputs were
byte-identical, returned word-level timestamps, and scored 12.99% CER / 14.29%
WER for this single clean utterance.

| Backend | Recorded run time | Actual device |
| --- | ---: | --- |
| Wavo CPU | 28,703 ms | CPU |
| Wavo Vulkan | 2,129 ms | AMD Radeon RX 5700 XT |

The artifact SHA-256 was
`5859f77944efcd8eafa23a6350731960b2b55b2203df51f319665c807d802cc7`.

Parakeet detects among its supported languages itself, so the Wavo adapter
must leave its forced-language option unset even when the evaluation manifest
labels the reference language. The adapter now follows Wavo's per-model
`takes_language` capability and reports automatic detection for multilingual
models that cannot accept a hint. This spot check does not qualify accuracy,
noisy speech, long-form behavior, or 4 GB/8 GB memory fit. Its run journals
and transcripts remain in ignored `tmp/fleurs-en-one/`.

### Eight-item backend comparison

Both adapters were also run over the full eight-item clean and synthetic-noise
manifests. The exact GGML and GGUF files differ, despite both being Whisper
tiny Q8_0, so this is a runtime/model-artifact comparison rather than a
same-bytes backend comparison.

| Runtime and device | Clean CER / WER | Synthetic 10 dB CER / WER |
| --- | ---: | ---: |
| whisper.cpp, CPU | 18.63% / 24.86% | 30.16% / 45.41% |
| whisper.cpp, AMD Radeon RX 5700 XT Vulkan | 18.25% / 24.32% | 23.45% / 34.05% |
| Wavo, AMD Radeon RX 5700 XT Vulkan | 19.90% / 25.95% | 24.59% / 36.22% |

Wavo's eight-item recorded run times summed to 13,241 ms clean and 14,628 ms
with synthetic noise. Both runs reported the RX 5700 XT Vulkan adapter for all
items. The whisper.cpp Vulkan run times summed to 17,346 ms clean and 16,536 ms
with synthetic noise; all 16 persisted run records identify Vulkan on the AMD
Radeon RX 5700 XT. It used the same pinned GGML artifact as the CPU row, with
SHA-256 `c2085835d3f50733e2ff6e4b41ae8a2b8d8110461e18821b09a15c40c42d1cca`.
These results are smoke evidence for the runtime matrix; eight short English
read utterances and synthetic white noise cannot qualify general model quality,
Persian quality, classroom noise, long-form behavior, or measured 4 GB/8 GB
hardware fit. Per-item outputs and journals remain under ignored
`tmp/fleurs-en-smoke/`.

To score a fresh run, use `lecturetron eval transcribe` with the
`whisper-cpp` feature and then `lecturetron eval corpus`. For example:

```powershell
cargo run -p lecturetron-cli --features whisper-cpp -- eval transcribe `
  --manifest eval/corpora/fleurs-en-smoke/manifest.toml `
  --model-id whisper-tiny-q8_0 --model-path <path-to-whisper-model> `
  --backend whisper-cpp --cpu `
  --output-dir tmp/fleurs-en-smoke/hypotheses/whisper-cpp-cpu `
  --state-dir tmp/fleurs-en-smoke/runs/whisper-cpp-cpu

cargo run -p lecturetron-cli -- eval corpus `
  --manifest eval/corpora/fleurs-en-smoke/manifest.toml `
  --hypothesis-dir tmp/fleurs-en-smoke/hypotheses/whisper-cpp-cpu
```
