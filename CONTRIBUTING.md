# Contributing to LECTURETRON

## Setup

```bash
git clone <your-fork> lecturetron && cd lecturetron
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
make dev                                            # pip install -e ".[all,dev]"
```

## Before you commit

```bash
make test-fast      # pytest, skipping gpu/slow/network
make lint           # ruff check + format --check
make typecheck      # mypy
```

All three are clean on `main`. `make test` runs everything including the slow
end-to-end tests; they take under a minute without a GPU.

## Adding a model backend

1. Answer the questions in `docs/research/<engine>.md`.
2. Fill in the `ModelSpec` in `src/lecturetron/types/model.py` — `repo`,
   `license`, `params`, `languages`, `requirements`. Set `repo_verified=True`.
3. Create `src/lecturetron/backends/<name>.py`:
   ```python
   @register
   class MyBackend(ASRBackend):
       model_id = "my-model"
       capabilities = BackendCapabilities(...)

       def _load(self) -> Any: ...
       def _transcribe(self, request: TranscribeRequest) -> TranscribeResult: ...
   ```
   Import heavy dependencies **inside** the methods, never at module level.
4. Add the module name to `_MODULES` in `backends/registry.py`.
5. Add tests and update the README table.

Rules the base class already handles for you, so do not reimplement them:
device resolution, OOM detection and retry, attempt backoff, and segment
normalisation. Return timestamps **relative to the start of the request audio**.

## Adding an export format

```python
def write_epub(segments, path, ctx) -> Path: ...
EXPORTERS["epub"] = write_epub
SUFFIXES["epub"] = ".epub"
```

Then add it to `ExportConfig.default_formats` if it should be on by default, and
add a case to `tests/test_export.py::test_all_formats_are_written`.

## Adding a post-processing step

Add a toggle to `PostprocessConfig`, do the work in a small function in
`postprocess/persian.py`, and call it from `PersianNormalizer`. Keep it
**idempotent** — `tests/test_persian.py` asserts this and the property matters
because users re-run export on the same transcript.

## Style

- `ruff` and `mypy --strict`-ish: no untyped defs, `disallow_untyped_defs` is on.
- No new runtime dependencies in the base install. Anything ML-heavy goes in an
  optional extra in `pyproject.toml`.
- Comments explain *why*. Docstrings explain the contract.
- Persian text in source is fine (`RUF001`/`RUF002` are disabled deliberately).

## What never goes in the repo

Audio, transcripts of real lectures, model weights, API keys. `.gitignore` covers
the common cases; `git check-ignore` before you commit anything large.

## Pull requests

- One topic per PR.
- Say which model/profile/settings you tested on, and on what hardware.
- If you changed chunking or merging, include the effect on timings (the existing
  tests assert chunk ordering and seam de-duplication, which is the real
  contract).