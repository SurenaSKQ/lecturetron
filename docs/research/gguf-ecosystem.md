# The GGUF ecosystem

## Why this document exists

GGUF is a **delivery format**, not a model feature. One format is loaded by four
or five unrelated runtimes, and each runtime serves a different set of
checkpoints. So the abstraction LECTURETRON needs is the *runtime*, not a
per-model loader.

All of this was established from the Hugging Face API on 2026-10-04.

## Runtimes that load ASR GGUFs

| runtime | what it is | example ASR repo | downloads |
| --- | --- | --- | --- |
| `transcribe.cpp` | whisper.cpp-style CLI for Qwen3-ASR and Parakeet | `handy-computer/parakeet-tdt-0.6b-v3-gguf` | 586k |
| `transcribe.cpp` | " | `handy-computer/Qwen3-ASR-0.6B-gguf` | 144k |
| `transcribe.cpp` | " | `Nairod785/parakeet-ultra-gguf` | 425 |
| `ggml` | ggml / llama.cpp family | `cstr/vibevoice-asr-GGUF` | 3.5k |
| `ggml` | " | `cstr/parakeet-tdt-0.6b-v3-GGUF` | 6k |
| `crispasr` | BitNet builds | `cstr/vibevoice-asr-bitnet-GGUF` | 3.3k |
| `audio.cpp` | multi-speaker, streaming | `audio-cpp/VibeVoice-ASR-Streaming-7B-GGUF` | 74k |
| `parakeet.cpp` | Parakeet + WeSpeaker diarization | `mudler/parakeet-cpp-gguf` | 24k |
| `llama.cpp` | `llama-server` | `ggml-org/Qwen3-ASR-1.7B-GGUF` | 27k |
| `nemo` | NeMo passthrough | `pszemraj/parakeet-tdt-0.6b-v3-gguf` | 161 |
| `gguf-connector` | TTS side, not ASR | `ggml-org/vibevoice-gguf` | — |

## The VibeVoice situation is better than expected

| repo | base | size | tags of interest |
| --- | --- | --- | --- |
| `cstr/vibevoice-asr-streaming-1.5b-GGUF` | streaming 1.5B | ~1.5B | **small enough for a 4 GB card** |
| `audio-cpp/VibeVoice-ASR-Streaming-1.5B-GGUF` | streaming 1.5B | ~1.5B | 28k downloads |
| `cstr/vibevoice-asr-GGUF` | `microsoft/VibeVoice-ASR` | 7B | `fa`, timestamps, hotwords, diarization, long-form |
| `cstr/vibevoice-asr-bitnet-GGUF` | BitNet | ternary | CPU-first |
| `microsoft/VibeVoice-ASR-BitNet` | BitNet | ternary | official |

So there **is** a plausible path to running VibeVoice-quality output on a 4 GB
card: the 1.5B streaming conversions, in GGUF, at roughly 1 GB. That is the single
most promising lead for the Persian long-form goal and it is worth a dedicated
evaluation pass.

## The architectural consequence

Writing one loader per GGUF checkpoint would mean maintaining N×M loaders. Instead:

1. **`QuantSpec.runtime`** names the runtime for a variant. Already in the catalog.
2. **Most of these runtimes expose an OpenAI-compatible HTTP API.**
   `llama-server` definitely does; the ggml and audio.cpp servers generally do.
   So one `HttpAsrBackend` can serve *any* of them, and
   `model.runtime = "http"` routes there.
3. Only a runtime with *no* HTTP surface needs a bespoke loader, and then only
   one, not one per model.

That is the difference between slice 12 being twelve small loaders and one
transport plus a table.

## What is still unverified

- **Whether each runtime actually exposes timestamps.** OpenAI's
  `/v1/audio/transcriptions` returns text only. Whisper.cpp-style servers add
  `verbose_json` with segments; whether the GGUF ASR servers do is unknown.
  Until confirmed, the HTTP backend treats timings as absent and the subtitle
  path uses estimated word boundaries, exactly as for VibeVoice's own output.
- **Whether llama.cpp supports audio input for these checkpoints at all.** The
  Qwen3 GGUF conversion is published by `ggml-org`, which implies yes, but the
  serving path is not documented.
- **Prompt/hotword support over HTTP.** VibeVoice's `prompt=` and the
  `--hotwords` flag seen in the VibeVoice vLLM docs suggest a convention, but no
  OpenAI-standard field carries them. Probably an extra body field; needs a real
  server to pin down.

Until those are settled the catalog records the variants and their runtimes, and
the HTTP backend exists and is tested against a stub, but no GGUF checkpoint is
claimed to work.