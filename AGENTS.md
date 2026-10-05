# AGENTS.md

Guidance for coding agents working in this repository.

## What this project is

LECTURETRON: terminal-first transcription for very long lectures, first target a
4 GB NVIDIA card, first-class Persian. Read `README.md` and
`docs/architecture.md` before changing anything structural.

## Ground rules

1. **Verify before claiming.** Run `make test-fast`, `make lint`, `make typecheck`
   before reporting work as done. Do not describe behaviour you have not run.
2. **No fabricated identifiers.** Never invent a model repo id, a class name, or a
   library API. If it is not in the code or in `docs/research/`, say it is unknown
   and add the question to the relevant research doc.
3. **Keep the dependency arrows downward.** `types/` imports no ML library.
   `cli/` and `tui/` talk to `pipeline/` and nothing else.
4. **Heavy imports stay lazy.** `torch`, `numpy`, `soundfile`, `transformers` are
   imported inside functions, so `lecturetron doctor` starts instantly with none of
   them installed.
5. **Persian text is first-class.** Add Persian tests alongside English ones.

## Where things go

| change | file |
| --- | --- |
| new config option | `config/settings.py` + `docs/configuration.md` |
| new model | `types/model.py` (catalog) + `backends/<name>.py` + `docs/research/` |
| chunking behaviour | `audio/plan.py` + `tests/test_chunking.py` |
| seam handling | `transcribe/merge.py` + `tests/test_merge.py` |
| Persian text rules | `postprocess/persian.py` + `tests/test_persian.py` |
| output formats | `export/__init__.py` |
| cache/state | `pipeline/store.py` + `tests/test_pipeline.py` |
| orchestration | `pipeline/runner.py` |

## Invariants the tests protect

- Chunk **cores** are ordered and non-overlapping; chunk **audio spans** overlap.
- `ChunkPlan.fingerprint` is deterministic for the same input and config.
- Merging never duplicates a word at a seam and never loses one.
- `PersianNormalizer.normalize` is idempotent.
- `chunk_key` is sensitive to all five of its inputs.
- A second `run` on unchanged inputs reports every chunk as cached.
- The CLI's `--version`, `--help`, `models`, `doctor`, and `config show` /
  `config path` / `config init` always exit 0. Bare `config` prints help and
  exits 2, which is Typer's `no_args_is_help` convention.
- `Segment.text` and `Segment.words` never disagree: whatever trims a word list
  rebuilds the text from the survivors.
- A seam overlap is matched suffix-against-prefix, so a chunk boundary never
  duplicates or loses a word.
- `realtime_factor` is set for any run that transcribed something and left
  `None` for a fully cached one.

## Commands

```bash
make dev          # install all extras
make test-fast    # skip gpu/slow/network
make lint         # ruff check + format --check
make typecheck    # mypy
make doctor       # environment report
make bench ARGS=--project my-lecture
```

## Environment notes

- Python 3.10+, `ffmpeg` on `PATH` for non-wav input.
- Tests must never write to the real user config or data directories; the
  autouse `isolated_config` fixture in `tests/conftest.py` handles this. If you add
  a fixture that touches config, respect it.
- Windows consoles default to cp1252; `cli/common.py::ensure_utf8_console` forces
  UTF-8 because Persian output would otherwise crash.

## Style

- No comments that restate the code. Comments explain *why*; docstrings explain
  the contract.
- Type annotations everywhere (`disallow_untyped_defs` is on).
- Errors inherit from `LectureTronError`; the CLI renders them without a traceback.
- `ruff format` is authoritative for formatting.