# Architecture

## The shape of a run

```
              ┌──────────────────────────────────────────────┐
sources ─────►│ prepare: decode → 16 kHz mono → join → denoise│
(m4a, mp3,   └──────────────────────────────────────────────┘
 wav, flac)                        │ prepared.wav
                                    │
              ┌──────────────────────────────────────────────┐
              │ VAD (energy | silero)                        │
              │ → speech regions                             │
              │ chunk planner (silence-aligned, padded)     │
              └──────────────────────────────────────────────┘
                                    │ ChunkPlan
              ┌──────────────────────────────────────────────┐
              │ for each chunk:                              │
              │   cache hit? → reuse                         │
              │   else transcribe → commit to state.sqlite3  │
              └──────────────────────────────────────────────┘
                                    │ dict[chunk_id, list[Segment]]
              ┌──────────────────────────────────────────────┐
              │ merge: clip to core, rebase, de-duplicate    │
              │         the seam, blend split sentences      │
              └──────────────────────────────────────────────┘
                                    │ list[Segment]
              ┌──────────────────────────────────────────────┐
              │ post-process: normalize → filter → reflow    │
              │              → (optional) LLM correction     │
              └──────────────────────────────────────────────┘
                                    │
              ┌──────────────────────────────────────────────┐
              │ export: txt srt vtt md json csv docx         │
              └──────────────────────────────────────────────┘
```

## Layers

| Module | Responsibility | Knows about |
| --- | --- | --- |
| `types/` | `Segment`, `Word`, `ChunkPlan`, `ModelSpec` | nothing |
| `config/` | settings tree, profiles, TOML/env loading | `types`, `platformdirs` |
| `device.py` | CUDA detection, VRAM, dtype choice | `types` |
| `audio/` | decode, resample, denoise, VAD, chunk planning | `config`, `types` |
| `transcribe/` | build requests, merge chunk outputs | `types`, `config` |
| `backends/` | one class per engine + registry | everything above |
| `postprocess/` | Persian normalization, cleanup, LLM | `types`, `config` |
| `export/` | output formats | `types`, `config` |
| `pipeline/` | projects, SQLite state, the runner | everything |
| `cli/`, `tui/` | presentation | `pipeline` only |

The dependency arrows only point downward. `types` imports no ML library, which
is why `lecturetron doctor` and `lecturetron models` start in milliseconds with
no torch installed.

## Key decisions

### Why chunk cores *and* padded audio spans

Each `PlannedChunk` carries two intervals:

- `core` — the part of the recording we want text for
- `audio` — `core` padded by `context_before`/`context_after`, reaching into the
  neighbouring core (up to half its length)

The model sees `audio` and writes timestamps relative to `audio`. The merger
clips back to `core` and de-duplicates the overlap. Without the padding, the
first and last words of every chunk lose their acoustic context and get clipped
or invented; with it, we pay ~8 % extra compute and get clean boundaries.

### Why the plan is deterministic

`ChunkPlan.fingerprint` is a digest of `(source digest, planning config, backend
window, chunk boundaries)`. Chunk ids embed the boundary times. Same audio +
same planning config ⇒ same ids ⇒ cache hits across runs, machines and
re-exports. `parallel_chunks` (execution) and `overlap_dedup_tokens` (merging)
do not change the audio sent to the model and are excluded from this digest.

### Why the cache key has five parts

```
chunk_key = digest(audio_digest, chunk_id, plan_fingerprint, settings_fingerprint, model_id)
```

- `audio_digest` — source files changed
- `chunk_id` + `plan_fingerprint` — the audio slice changed
- `settings_fingerprint` — audio preparation or model decoding settings changed;
  planning settings are accounted for by `plan_fingerprint`
- `model_id` — different engine, different output

`Project.sources_digest()` is computed from each source's name, size and mtime.
It is *not* cached in the manifest, deliberately: a cached value drifts from the
filesystem and silently reuses stale work. (This was a real bug during
development — the first implementation hashed the stored digest, so the cache
never hit.)

### Why SQLite and not a JSON sidecar

The transcript of a 3-hour lecture is a few MB of JSON; 200 chunk results plus a
run journal need atomic appends, keyed lookups and crash safety. WAL mode plus
`synchronous=NORMAL` lets us commit after every chunk without fsync storms.
Payloads are zlib-compressed JSON, which keeps a full project cache around 1 % of
the raw size.

### Why `Ctrl+C` is a first-class outcome

`run()` catches `KeyboardInterrupt`, marks the project `interrupted`, records the
run journal, and exits 130 with a message telling you to rerun. Chunk results
already committed stay committed. Nothing is "lost" — the only thing a stop
costs is the chunk in flight.

### Why backends raise instead of guessing

`ModelSpec.repo` is `None` for every engine whose checkpoint id has not been
confirmed. `ModelSpec.usable` is therefore `False`, `create_backend` refuses with
a pointer to the research doc, and `lecturetron models` shows the state as
`skeleton` / `no repo id`. Pointing a transcription tool at a plausible-looking
but wrong repository produces garbage silently; a refusal is worth more.

### Why the LLM pass refuses its own output

`realign_segments()` re-attaches word timings to LLM-corrected text with a
two-pointer match on normalised keys. If fewer than 55 % of tokens align, the
correction is **discarded** and the ASR draft is kept. Corrupted subtitle
timestamps are much worse than slightly unpolished text.

## Extension points

- **New engine** — subclass `ASRBackend`, implement `_load` and `_transcribe`,
  add a `ModelSpec`, decorate with `@register`.
- **New export format** — write `Callable[[Sequence[Segment], Path, ExportContext], Path]`
  and add it to `EXPORTERS` + `SUFFIXES`.
- **New post-process stage** — add a toggle to `PostprocessConfig` and call it
  from `PostProcessor.run`.
- **Streaming** — no engine currently needs this. `BackendCapabilities.streaming`
  is the flag, and the runner would need a resumable streaming path (one row per
  block in the SQLite cache) before any streaming backend is worth enabling.

## Related documents

- [`chunking.md`](chunking.md) — the chunking algorithm in detail
- [`persian.md`](persian.md) — text normalization rules and rationale
- [`configuration.md`](configuration.md) — every setting
- [`roadmap.md`](roadmap.md) — what is next
- [`adr/`](adr/) — decisions worth remembering
