# LECTURETRON

**Terminal-first, AI-powered transcription for lectures that run for hours.**

LECTURETRON is built for the case where a plain `whisper` invocation falls over:
a 90-minute university lecture, recorded on a phone in a noisy room, in Persian,
that you want as readable text *and* subtitles — and that you can stop, resume,
and re-run with a different model without losing the work already done.

```
lecturetron new "CS101 - week 3" lecture-part1.m4a lecture-part2.m4a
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
| Model choice | One `ASRBackend` interface, six engines, and an optional LLM correction pass. Switching is `--model`. |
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
lecturetron new "CS101 - week 3" lecture.m4a --dry-run
lecturetron new "CS101 - week 3" lecture.m4a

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

| id | family | kind | Persian | min VRAM | state |
| --- | --- | --- | --- | --- | --- |
| `whisper-large-v3` | whisper | asr | strong | 3.2 GB | ready (int8 on 4 GB cards) |
| `whisper-large-v3-turbo` | whisper | asr | strong | 1.8 GB | ready, **default** |
| `whisper-small` | whisper | asr | partial | 0.6 GB | ready, CPU-friendly |
| `nezamisafa-whisper-fa-v4` | nezamisafa | asr | native | 1.8 GB | needs checkpoint id |
| `vibevoice-asr` | vibevoice | asr | ? | 4.0 GB | skeleton |
| `parakeet-ultra` | parakeet | asr | ? | 2.0 GB | skeleton |
| `audio8-infinite` | audio8 | streaming asr | ? | 3.0 GB | skeleton |
| `qwen3-asr-1.7b` | qwen | multimodal asr | ? | 4.0 GB | skeleton |
| `llm-corrector` | llm | post-processor | strong | — | ready (HTTP) |

The Whisper ids are the only ones with confirmed checkpoint ids. The rest are
registered but deliberately **disabled** rather than pointed at a guessed
repository: each has a research stub in [`docs/research/`](docs/research/) with
the exact questions to answer. Fill in `repo` in
`src/lecturetron/types/model.py` and implement `_load`/`_transcribe` in the
matching backend module, and the rest of the pipeline picks it up unchanged.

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