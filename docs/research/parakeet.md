# Moondream parakeet-ultra

**State: catalog entry kept, but deprioritised — it does not support Persian.**

The decisive question was language coverage, and the Hub answers it. The
`parakeet-ultra` family is multilingual, but its language list is:

```
bg hr cs da nl en et fi el hu it lv lt mt pl pt ro sk sl sv es uk
```

**No `fa`.** `Nairod785/parakeet-ultra-gguf` (the transcribe.cpp conversion of
`moondream/parakeet-ultra`) carries the same list. For a Persian-first project
this is disqualifying: the model would emit its nearest supported language rather
than Persian, which is worse than a refusal.

Recorded in `ModelSpec.persian_notes` and enforced by
`BackendCapabilities.languages`, so `--language fa` on this backend warns rather
than silently returning English or Bulgarian.

## The GGUF ecosystem (this is the interesting part)

Searching the Hub for parakeet GGUF variants turned up **five distinct GGUF ASR
runtimes**, each a separate program with its own API:

| runtime | example repo | notes |
| --- | --- | --- |
| `transcribe.cpp` | `handy-computer/parakeet-tdt-0.6b-v3-gguf` (586k downloads) | whisper.cpp-style CLI |
| `transcribe.cpp` | `Nairod785/parakeet-ultra-gguf` | the parakeet-ultra conversion |
| `parakeet.cpp` | `mudler/parakeet-cpp-gguf` | speaker diarization via WeSpeaker |
| `ggml` | `cstr/parakeet-tdt-0.6b-v3-GGUF`, `ggml-org/parakeet-GGUF` | |
| `nemo` | `pszemraj/parakeet-tdt-0.6b-v3-gguf` | |

Plus the upstream `nvidia/parakeet-tdt-0.6b-v3` and `nvidia/parakeet-ctc-1.1b`
(cc-by-4.0), both tagged `gguf`.

The same pattern holds across the other engines — see
`docs/research/gguf-ecosystem.md`. The conclusion that shaped the code:

> **GGUF is a delivery format, not a model feature.** Four or five runtimes will
> load a dozen different ASR checkpoints, so the right abstraction is a
> *runtime*, not a per-model loader. See slice 12 of the implementation plan.

## What is still worth knowing

- `handy-computer/multitalker-parakeet-streaming-0.6b-v1-gguf` is streaming *and*
  does speaker diarization, which would be a cheap diarization path if it ever
  supported Persian.
- NVIDIA's Parakeet line is very fast. If a Persian-capable Parakeet appears, it
  becomes the `fast` profile.
- Punctuation and capitalisation: the NVIDIA TDT/CTC models carry these natively,
  which is why the upstream is attractive for read-aloud material.

## Recommendation

Leave the catalog entry registered but do not implement the backend. Revisit if a
Persian-capable Parakeet appears. `docs/research/llm.md`'s forced-alignment
approach is the cheaper path to the same benefit for our actual language.