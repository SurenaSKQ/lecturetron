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

The first two rows used Qwen3-ASR Q8_0 through Wavo on a Windows AMD Radeon
RX 5700 XT with the Vulkan adapter selected explicitly. Scores are
reference-weighted over these eight utterances only.

The Wavo Qwen 0.6B row above predates immutable artifact pinning, and its
artifact digest was not recorded. The 1.7B artifact digest is recorded below,
but the earlier run's effective preprocessing configuration was not captured.
Do not attribute score differences in either case to an adapter/runtime
regression without matched artifacts and settings.

| Model | Runtime/device | Clean CER | Clean WER | Synthetic 10 dB CER | Synthetic 10 dB WER |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-ASR 0.6B Q8_0 | Wavo / RX 5700 XT Vulkan | 34.04% | 63.13% | 38.42% | 66.67% |
| Qwen3-ASR 1.7B Q8_0 | Wavo / RX 5700 XT Vulkan | 30.04% | 54.55% | 29.79% | 54.55% |
| Qwen3-ASR 0.6B Q8_0 | transcribe.cpp / CPU | 43.93% | 71.72% | not run | not run |
| Qwen3-ASR 0.6B Q8_0 | transcribe.cpp / RX 5700 XT Vulkan | 42.43% | 69.70% | not run | not run |
| Whisper tiny Q8_0 | whisper.cpp / CPU | 49.56% | 95.96% | 66.71% | 99.49% |
| Whisper tiny Q8_0 | whisper.cpp / RX 5700 XT Vulkan | 56.45% | 98.99% | 84.36% | 140.91% |
| Whisper tiny Q8_0 | Wavo / CPU | 79.60% | 147.98% | 210.39% | 340.91% |
| Whisper tiny Q8_0 | Wavo / RX 5700 XT Vulkan | 79.60% | 147.98% | 172.09% | 302.02% |

The Wavo Whisper tiny rows use the `handy-computer/whisper-tiny-gguf` artifact
at revision `1bd61cda36bbd22c88fc5a33842498a6e1d30f45` (45,981,088 bytes;
SHA-256 `325b9c7997cd1eff81ef709d55766565e71be696130cc3a3d444713798706834`).
All eight items completed and each returned one segment. Summed persisted
inference time was 15,185 ms on CPU and 1,871 ms on Vulkan for 129.92 seconds
of clean audio (0.117 and 0.014 RTF). The same poor clean aggregate score on
both devices points to this Wavo/model tuple's Persian output rather than a
Vulkan-only quality regression. On the paired deterministic 10 dB noise set,
all eight items also completed with one segment each; summed inference time
was 26,536 ms on CPU and 3,840 ms on Vulkan. Both noisy scores are worse, with
WER above 300%. One clean item had a large insertion spike, which raises its
WER above 100%. These results are negative evidence for recommending this
tuple for Persian or noisy-audio profiles; they do not qualify other Wavo
models or the Whisper family.

The transcribe.cpp CPU row uses the same eight clean clips and the pinned
Q8_0 artifact at revision `7e7c69a577fa2725dfedbe34b5e999336e30a19b`
(SHA-256 `f081b2d5e23bd669d92cc331d722a8a0681943b8e6f34b48996fd5c319b5acd8`).
All eight runs reported CPU and returned one segment; combined recorded runtime
was 47,334 ms for 129.92 seconds of audio (0.364 RTF). This is a local CPU
adapter smoke comparison, not a quality qualification or a 4 GB/8 GB memory
measurement.

The transcribe.cpp Vulkan row used that same pinned artifact and the explicit
AMD Radeon RX 5700 XT adapter. All eight runs completed, persisted one segment
each, and recorded `{"api":"vulkan","adapter_id":"AMD Radeon RX 5700 XT"}`
as the resolved device. Combined recorded inference time was 23,455 ms for
129.92 seconds of audio (0.181 RTF). The runtime logged 805.3 MiB of model
weights copied to Vulkan memory. This confirms VkCompute execution for this
model and device; it is not a 4 GB fit result.

A separate 20 ms DXGI sampler benchmarked the same first clip through
transcribe.cpp. Adapter-wide usage was 831,586,432 bytes before model load and
2,164,068,480 bytes at the sampled peak, an observed increase of 1,332,482,048
bytes. Load took 1,224 ms and inference took 3,122 ms. The sampler includes
other adapter users and can miss brief peaks, so the catalog retains both the
baseline and peak and uses their difference only as an advisory estimate.

A matched one-utterance Wavo CPU/Vulkan check used the same Qwen3-ASR 0.6B
Q8_0 artifact (SHA-256 above), source digest, and effective settings apart
from the requested device. Both backends returned identical text. Persisted
inference time was 125,765 ms on CPU and 2,447 ms on the RX 5700 XT Vulkan
adapter (9.98 versus 0.19 RTF for this 12.6-second clip). This single-item
timing is diagnostic only and does not replace a multi-item CPU quality or
performance comparison.

The 1.7B artifact was 2,185,030,624 bytes with SHA-256
`9a0d81792dfea2d5f278b8a63deb3ea6e02139ce42c2301f32ea19c4f77526b7`.
The synthetic-noise aggregate is nearly unchanged from clean audio, but
individual utterances vary substantially; this does not establish noise
robustness. These results are diagnostic smoke evidence, not representative
quality measurements, model rankings, or 4 GB/8 GB VRAM qualification. The
earlier doctor memory reading was adapter-wide and cannot be attributed
precisely to a model.

The Wavo backend benchmark sampled DXGI local-memory usage every 20 ms from
before model load through one 12.6-second clean clip on the RX 5700 XT. The
sampled adapter-usage peaks were 1,312,751,616 bytes with Qwen3-ASR 0.6B Q8_0
and 2,540,027,904 bytes with Qwen3-ASR 1.7B Q8_0. DXGI reports adapter-wide
usage, and interval sampling can miss brief peaks; these readings do not
isolate LectureTron's allocation or establish a 4 GB fit.

The Whisper rows used the same pinned GGML file on CPU and Vulkan, SHA-256
`c2085835d3f50733e2ff6e4b41ae8a2b8d8110461e18821b09a15c40c42d1cca`. All 32
run records completed; all 16 Vulkan records identify the physical AMD Radeon
RX 5700 XT. Summed persisted inference times were 34,832 ms (CPU clean),
61,200 ms (CPU synthetic noise), 44,976 ms (Vulkan clean), and 66,619 ms
(Vulkan synthetic noise). On this small subset, Vulkan was slower and scored
worse than CPU in both conditions. The tiny model's Persian results are poor
on both devices, so this is negative quality evidence for this model/backend
tuple as well as evidence that the Vulkan path executed; it is not a general
Whisper or hardware qualification.

## Pinned Qwen3-ASR 0.6B rerun through the project workflow

On 30 December 2026, the pinned Qwen3-ASR 0.6B Q8_0 artifact at revision
`7e7c69a577fa2725dfedbe34b5e999336e30a19b` (SHA-256
`f081b2d5e23bd669d92cc331d722a8a0681943b8e6f34b48996fd5c319b5acd8`) was
evaluated through the Rust CLI's project workflow on the RX 5700 XT Vulkan
adapter. The same artifact was used for both adapters. Each run processed all
eight items, returned one segment per item, and skipped none. The default
project configuration enabled VAD and denoising. The corpus contains 129.92
seconds of audio, 799 reference characters, and 198 reference words.

Reproduce the four adapter/condition runs with a release CLI built with
`transcribe-vulkan` and the pinned artifact in ignored `tmp/`:

```powershell
.\scripts\eval_qwen_fleurs.ps1 -LectureTronExe target\release\lecturetron.exe
```

The script verifies the model digest and prints aggregate scores and timing
metadata only; full hypotheses, logs, and project databases remain under
ignored `tmp/qwen-fleurs-eval/`.

| Adapter | Clean CER | Clean WER | Clean inference | Synthetic 10 dB CER | Synthetic 10 dB WER | Noisy inference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wavo Vulkan | 43.30% | 70.71% | 4,996 ms | 47.18% | 73.74% | 5,049 ms |
| transcribe.cpp VkCompute | 42.43% | 69.70% | 4,526 ms | 47.06% | 72.22% | 4,098 ms |

Repeating the Wavo clean run produced the same weighted CER and WER. Both
adapters were close on this small subset; neither score supports a Persian
quality recommendation. The difference from the earlier Wavo rows cannot be
attributed to an adapter change because the 0.6B artifact digest and the
earlier 1.7B preprocessing settings were not captured. Full hypothesis text
and project state were written only under ignored `tmp/` during this rerun.

## Pinned Qwen3-ASR 1.7B rerun through the project workflow

The pinned Qwen3-ASR 1.7B Q8_0 artifact at revision
`0e0a596e3959c3f3f2ab7d443a5b6f0f4a4bba6f` (2,185,030,624 bytes; SHA-256
`9a0d81792dfea2d5f278b8a63deb3ea6e02139ce42c2301f32ea19c4f77526b7`) was run
through the same project workflow and 8 GB AMD RX 5700 XT Vulkan adapter. Both
adapters completed all eight items on the clean and synthetic 10 dB subsets,
returned one segment per item, and skipped none. Default project VAD and
denoising were enabled.

| Adapter | Clean CER | Clean WER | Clean inference | Synthetic 10 dB CER | Synthetic 10 dB WER | Noisy inference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wavo Vulkan | 37.30% | 61.62% | 9,618 ms | 38.17% | 59.60% | 9,801 ms |
| transcribe.cpp VkCompute | 36.92% | 60.61% | 5,908 ms | 37.92% | 59.09% | 6,070 ms |

Reproduce the 1.7B matrix with:

```powershell
.\scripts\eval_qwen_fleurs.ps1 -LectureTronExe target\release\lecturetron.exe -ModelSize 1.7b
```

The larger model improved the aggregate scores over the pinned 0.6B rerun,
but its Persian error rates remain too high for a quality recommendation.
Successful execution on this 8 GB card does not establish 4 GB fit. A separate
single-file diagnostic run used a 47.94-second user-provided Persian Opus
message (kept under ignored `tmp/`) with transcribe.cpp VkCompute. DXGI usage
was sampled every 20 ms from before model loading through inference: baseline
was 831,586,432 bytes, peak was 3,559,592,064 bytes, and peak increase was
2,728,005,632 bytes. The output and transcript remain under ignored `tmp/`.
This is adapter-wide usage on one long message, can include other processes,
and interval sampling can miss short peaks. It is useful 8 GB execution
evidence, but it does not qualify a 4 GB card or represent an isolated model
allocation.

## Persian-tuned Whisper large-v3-turbo Q4_K_M

On 30 December 2026, the pinned `givia/whisper-large-v3-turbo-persian-gguf`
Q4_K_M artifact (536,069,888 bytes; SHA-256
`43f7fe2f3b3eb9b1f24274f6c9d720ec54f708143650c1871d547f1b09ddbbb6`) completed
the same eight-item FLEURS-R Persian subset through transcribe.cpp on CPU and
AMD Radeon RX 5700 XT Vulkan. Each run completed all items, skipped none, and
returned one segment per item. The CLI used the same default VAD, denoising,
and post-processing workflow as the Qwen runs above.

| Condition | Device | CER | WER | Inference time |
| --- | --- | ---: | ---: | ---: |
| Clean | CPU | 30.91% | 46.97% | 114,477 ms |
| Clean | RX 5700 XT Vulkan | 31.04% | 46.46% | 8,711 ms |
| Synthetic 10 dB | CPU | 30.66% | 41.92% | 114,763 ms |
| Synthetic 10 dB | RX 5700 XT Vulkan | 31.04% | 42.93% | 8,739 ms |

These local scores are substantially better than the Qwen smoke scores above,
but eight read-speech items are too small to establish a Persian quality
recommendation. Synthetic white noise is not classroom noise. The model card's
own larger WER evaluation is recorded separately in
`docs/research/persian-whisper-turbo-gguf.txt`; it is not a LectureTron result.
The model is CC BY 4.0 and is not bundled; attribution is recorded in
`NOTICE`. A separate 47.94-second user-provided Persian Opus run on the same
RX 5700 XT sampled adapter-wide usage every 20 ms: baseline was 831,586,432
bytes and peak was 1,470,115,968 bytes (638,529,536 bytes growth). This is one
adapter-wide sample that can include other processes and can miss short peaks;
it does not establish fit on a 4 GB card or a general memory bound.

Reproduce clean/noisy CPU and Vulkan runs with a release CLI built using
`transcribe-vulkan`:

```powershell
.\scripts\eval_persian_whisper_fleurs.ps1 -LectureTronExe target\release\lecturetron.exe
```

The script prepares the pinned FLEURS-R subset and stores corpus audio,
hypotheses, project databases, logs, and complete JSON only under ignored
`tmp/`.

After preparing the audio and generating hypotheses with `lecturetron eval
transcribe`, score an output directory with:

```powershell
cargo run -p lecturetron-cli -- eval corpus `
  --manifest eval/corpora/fleurs-fa-smoke/manifest.toml `
  --hypothesis-dir tmp/fleurs-fa-smoke/hypotheses/qwen3-vulkan
```
