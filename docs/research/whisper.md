# Whisper large-v3 / turbo / small

**State: working** via `faster-whisper` (CTranslate2). Implemented in
`src/lecturetron/backends/whisper.py`.

## Repos

| id | repo | params | license |
| --- | --- | --- | --- |
| `whisper-large-v3` | `openai/whisper-large-v3` | 1.55 B | apache-2.0 |
| `whisper-large-v3-turbo` | `openai/whisper-large-v3-turbo` | 809 M | apache-2.0 |
| `whisper-small` | `openai/whisper-small` | 244 M | apache-2.0 |

License taken from the model card YAML (`license: apache-2.0`). Note this differs
from the OpenAI Whisper *GitHub repository*, which is MIT. The weights published
on the Hub are what we ship, so Apache-2.0 is the number that matters here.

## VRAM on the 4 GB target

Weights in fp16, roughly:

| model | fp16 | int8 | fits 4 GB with fp16? | recommended |
| --- | --- | --- | --- | --- |
| large-v3 | ~4.5 GB | ~1.6 GB | no | `int8`, `beam_size=1`, 25 s chunks |
| large-v3-turbo | ~1.6 GB | ~0.8 GB | yes | `int8_float16`, `beam_size=1..5` |
| small | ~0.5 GB | ~0.25 GB | yes | anything |

This is why `--profile tiny-vram` defaults to `whisper-large-v3-turbo` with
`int8_float16`. `large-v3` on a 4 GB card runs but leaves no room for the KV
cache, so expect OOM retries unless quantised.

## Persian notes

Multilingual Whisper handles Persian acceptably but is not specialised for it.
Two things help most:

1. `language="fa"` forced, never auto-detect.
2. The post-processing pass (`postprocess/persian.py`), which is where the real
   quality gain is.

A short `initial_prompt` in Persian also measurably improves formal academic
output from small models — `transcribe/request.py::prompt_for_language` does this.

## Verified behaviour

```bash
lecturetron doctor                       # confirms faster-whisper + CUDA
lecturetron run my-lecture --profile tiny-vram
lecturetron run my-lecture --model whisper-small --beam-size 1   # fastest baseline
```

## Open questions to confirm against current docs

- Does `faster-whisper` still expose `WhisperModel(..., download_root=...)` the
  same way? (It is how weights get pinned under `paths.models_dir`.)
- Is `cuda_device_index` still accepted by `transcribe()`?
- Does `model.detect_language()` exist on all builds, or only some?
- For a **custom finetune** (Nezamisafa): does `faster-whisper` accept a plain HF
  repo, or must it be converted to CTranslate2 first? See `nezamisafa.md`.

## Backends

| model id | class |
| --- | --- |
| `whisper-large-v3` | `WhisperLargeV3` |
| `whisper-large-v3-turbo` | `WhisperTurbo` |
| `whisper-small` | `WhisperSmall` |

`WhisperBackend` is also the base for the Nezamisafa finetune.