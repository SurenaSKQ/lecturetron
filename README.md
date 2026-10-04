# LECTURETRON

**Terminal-first, AI-powered transcription for lectures that run for hours.**

LECTURETRON is built for the case where a plain `whisper` invocation falls over:
a 90-minute university lecture, recorded on a phone in a noisy room, in Persian,
that you want as readable text *and* subtitles — and that you can stop, resume,
and re-run with a different model without losing the work already done.

```
lecturetron project new "CS101 - week 3" lecture-part1.m4a lecture-part2.m4a
lecturetron run cs101-week-3 --profile tiny-vram
lecturetron show cs101-week-3 --start 1800 --end 2400
lecturetron export cs101-week-3 --formats srt md json
```

---

## Why this exists

| Problem | How LECTURETRON handles it |
| --- | --- |
| Hour-long (or multi-hour) input | Chunks are planned around silence, transcribed independently, checkpointed one by one, and merged. Peak memory is one chunk, not one lecture. |
| Interruption | Every chunk result is committed to SQLite. `lecturetron resume` picks up at the chunk boundary. `Ctrl+C` is a normal outcome, not a failure. |
| Small GPU (4 GB VRAM) | The catalog records real VRAM requirements per model; quantization, batch size, chunk length and dtype are all tuned for a 4 GB card first. |
| Model choice | One `ASRBackend` interface and an optional LLM correction pass. Switching is `--model`. |
| Persian quality | A dedicated, idempotent normalizer: letter forms, ZWNJ (نیم‌فاصله), Persian digits, tatweel, fillers, and hallucinated `[Music]`-style tags. |
| Noisy recordings | Spectral-gated denoising, noise-profile estimation from room tone, loudness normalisation, and a temperature ladder to recover from decoder collapse. |

---

## Install

Core CLI (small, fast, no ML stack):

```bash
pip install -e ".[audio]"
```

Everything, including the heavy inference extras:

```bash
pip install -e ".[all,dev]"      # or: make dev
```

Extras are deliberately separate so you only pay for what you use:

| Extra | Brings |
| --- | --- |
| `audio` | `numpy`, `soundfile` |
| `dsp` | `scipy`, `librosa`, `noisereduce`, `pyloudnorm` |
| `faster-whisper` | CTranslate2 Whisper inference (the default backend) |
| `torch`, `transformers` | PyTorch stack for the HF-native backends |
| `llm` | HTTP client for LLM post-processing |
| `export` | `python-docx` |
| `tui` | `textual` terminal UI |
| `live` | `sounddevice` for `lecturetron record` |

**Requirements**: Python 3.10+, and `ffmpeg` on `PATH` for anything that is not
already WAV/FLAC. Check your machine with `lecturetron doctor`.

---

## Quick start

```bash
# 1. see what this machine can do
lecturetron doctor

# 2. what can I run here?
lecturetron models
lecturetron profiles

# 3. create a project (probe only first, to verify the inputs)
lecturetron project new "CS101 - week 3" lecture.m4a --dry-run
lecturetron project new "CS101 - week 3" lecture.m4a

# 4. inspect the chunk plan without loading any model
lecturetron plan cs101-week-3 --chunk-seconds 30

# 5. transcribe (Ctrl+C any time; rerun to resume)
lecturetron run cs101-week-3 --profile tiny-vram

# 6. read, re-export, compare
lecturetron show cs101-week-3 --start 1800 --end 2100
lecturetron status cs101-week-3
lecturetron export cs101-week-3 --formats srt vtt md
```

`lecturetron tui` opens a terminal UI with a project list, the chunk plan, a live
run log, and the transcript.

---

## How a run works

```
source files
    │  decode + resample to 16 kHz mono, join parts, denoise
    ▼
prepared.wav  ───────────────────────────────────────────┐
    │  VAD (energy or Silero)                            │
    ▼                                                    │
chunk plan ── context-padded, silence-aligned chunks     │
    │  transcribe one chunk at a time (cached in SQLite) │
    ▼                                                    │
raw segments ── overlap de-duplicated, rebased           │
    │  Persian normalize → filter → reflow → (optional) LLM correction
    ▼                                                    │
final transcript ── txt / srt / vtt / md / json / csv / docx
```

Each arrow is a checkpoint. The chunk loop is the one that matters for long
input: results are written to `state.sqlite3` after every chunk, so a 3-hour
lecture that dies at chunk 240 resumes at chunk 241.

See [`docs/architecture.md`](docs/architecture.md) for the full design and
[`docs/chunking.md`](docs/chunking.md) for the chunking rules.

---

## Model catalog

| id | family | Persian | window | 4 GB? | state |
| --- | --- | --- | --- | --- | --- |
| `whisper-large-v3` | whisper | strong | 30 s | int8 | verified on GPU |
| `whisper-large-v3-turbo` | whisper | strong | 30 s | yes | verified on GPU, **default** |
| `whisper-small` | whisper | partial | 30 s | yes | verified on GPU |
| `nezamisafa-whisper-fa-v4` | nezamisafa | native | 30 s | — | needs checkpoint id |
| `vibevoice-asr` | vibevoice | strong | **60 min** | only quantised | implemented, not yet run |
| `qwen3-asr-1.7b` | qwen | strong | 20 min | via GGUF | implemented, text path only |
| `qwen3-asr-0.6b` | qwen | strong | 20 min | yes | implemented |
| `qwen3-asr-1.7b-persian` | qwen | native | 20 min | via GGUF | unverified community finetune |
| `parakeet-ultra` | parakeet | ? | ? | — | no documentation yet |
| `audio8-infinite` | audio8 | ? | ? | — | no documentation yet |
| `llm-corrector` | llm | strong | — | — | implemented (HTTP) |

```bash
lecturetron models          # the catalog
lecturetron models --quant  # quantized variants and their sizes
```

## Quantized variants

A model here is **(checkpoint, runtime, quantization)**, not a name. `--model`
accepts `id@variant`:

```bash
lecturetron run my-lecture --model qwen3-asr-1.7b@gguf-q6_k_xl
lecturetron run my-lecture --profile gguf
```

Qwen3-ASR-1.7B is ~3.4 GB as safetensors and ~1.4 GB as GGUF Q6_K_XL, which is
the difference between "does not fit" and "runs on a 4 GB card". VibeVoice's 7B
weights only fit at all as NF4/int4 or via the official BitNet CPU build.
Declared sizes are **estimates**; `scripts/bench.py` records real peak VRAM.

### GGUF over HTTP

GGUF is a delivery format, not a model family, so LECTURETRON does not ship a
loader per runtime. It ships one transport and lets the runtime you already have
do the loading:

```toml
# lecturetron.toml
[model]
model_id = "qwen3-asr-1.7b"
quantization = "gguf-q6_k_xl"
runtime = "http"                        # auto | http
base_url = "http://127.0.0.1:8080/v1"
api_key_env = "OPENAI_API_KEY"          # optional
```

Anything implementing `POST /v1/audio/transcriptions` works — `llama.cpp`,
`whisper.cpp`, `transcribe.cpp`, `parakeet.cpp`, `audio.cpp`, `crispasr`,
`sherpa-onnx`. Because `model_id` is just the `model` field on the wire, the same
config drives a Qwen3 GGUF, a VibeVoice GGUF or a Parakeet GGUF on whichever
server you are running. `lecturetron doctor` pings the endpoint before you commit
to a three-hour lecture.

Timestamps are optional: if the server returns text only, LECTURETRON says so and
the exporter estimates word timings. See
[`docs/research/gguf-ecosystem.md`](docs/research/gguf-ecosystem.md) and
[`docs/configuration.md`](docs/configuration.md#talking-to-a-gguf-server-instead-of-loading-weights-in-process).

## Long-form vs chunked

The window is a property of the engine, not of the config:

- 30 s engines (Whisper, Qwen3) get the silence-aligned chunk plan, context
  padding, and overlap de-duplication.
- 60 min engines (VibeVoice) get **a single chunk** for a whole lecture — no
  seams, no merge, one coherent speaker track. The planner picks this
  automatically from the model's window.

Persian quality also depends on hotwords. `model.glossary_path` feeds Whisper's
`initial_prompt`, VibeVoice's `prompt=`, and the LLM corrector from one file.

See [`docs/implementation-plan.md`](docs/implementation-plan.md) for the current
state and [`docs/research/`](docs/research/) for per-engine findings.

## GPU notes (Windows)

The PyPI `ctranslate2` wheel sees the GPU but cannot run without the CUDA
runtime DLLs. Install them once:

```bash
pip install 'lecturetron[cuda-runtime]'    # nvidia-cublas-cu12 + cudnn
```

LECTURETRON puts them on the DLL search path automatically. Device detection does
**not** require torch: CTranslate2 and ggml can use the GPU on a machine where
torch is absent or built against a different CUDA version.

## Whisper finetunes

faster-whisper loads CTranslate2 builds, which are marked by a `model.bin`. A
plain `transformers` checkpoint will not load. Convert one first:

```bash
pip install 'lecturetron[convert]'                       # needs torch, CPU only
lecturetron convert <finetune-repo> ./my-model-ct2 -q int8
```

Conversion is CPU-only and takes a couple of minutes. Details in
[`docs/research/nezamisafa.md`](docs/research/nezamisafa.md).

---

## Persian support

The normalizer is the reason LECTURETRON output is usable, not just decodable:

```python
>>> from lecturetron.postprocess import PersianNormalizer
>>> PersianNormalizer().normalize("كــتاب هاي نـمي دانم، سال 2024")
'کتاب‌های نمی‌دانم، سال ۲۰۲۴'
```

It handles Arabic/Persian letter unification (`ي ك ى ة أ إ`), ZWNJ rebuild from a
curated affix table, Arabic-Indic → Persian digits, tatweel and zero-width
removal, decoder stutter (`مــوووود` → `مورد`), filler words, and
hallucinated non-speech tags. Every transform is idempotent, which the test
suite asserts. Details in [`docs/persian.md`](docs/persian.md).

---

## Configuration

Four layers, later wins: defaults → user config → project config → env → flags.

```bash
lecturetron config init          # write a commented starter file
lecturetron config show          # effective configuration
lecturetron config set chunking.target_seconds 20
lecturetron config set model.model_id whisper-large-v3-turbo
LECTURETRON_MODEL__DEVICE=cuda lecturetron run my-project
```

Profiles bundle the decisions that matter:

| profile | for |
| --- | --- |
| `balanced` | single mid-range GPU |
| `fast` | greedy decoding, short chunks, rough draft |
| `accurate` | wider beams, longer context, slowest |
| `tiny-vram` | 4 GB cards: int8/fp16, one worker |
| `cpu-only` | no GPU: small quantized model, several workers |
| `noisy` | aggressive denoise, permissive temperature ladder |
| `persian` | Persian-first normalization |
| `verbatim` | keep every filler and repetition |

---

## Layout

```
src/lecturetron/
  cli/           Typer commands + rich progress
  config/        settings tree, named profiles
  types/         Segment, Word, ChunkPlan, ModelSpec
  device.py      CUDA/VRAM detection and device resolution
  audio/         io, denoise, VAD, chunk planner
  backends/      one module per engine family, plus the registry
  transcribe/    request building, overlap merging
  postprocess/   Persian normalizer, cleanup, LLM correction
  export/        txt / srt / vtt / md / json / csv / docx
  pipeline/      project layout, SQLite state, the runner
  tui/           Textual app
docs/
  architecture.md  chunking.md  persian.md  configuration.md
  roadmap.md       adr/          research/   ← model research stubs
tests/
```

---

## Development

```bash
make dev           # install everything
make test-fast     # skip gpu/slow/network
make lint          # ruff check + format check
make typecheck     # mypy
make doctor        # environment report
```

---

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

Model weights are **not** covered by this license; each catalog entry records its
own upstream license once the checkpoint is confirmed.