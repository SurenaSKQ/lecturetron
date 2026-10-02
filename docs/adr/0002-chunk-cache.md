# 0002 — SQLite chunk cache keyed by content, not time

**Status:** accepted

## Context

A 3-hour lecture on a 4 GB GPU is hours of work. Interruption must not cost that
work, and re-running with one changed parameter must not throw away everything
else.

## Decision

Every chunk result is stored in `state.sqlite3` (WAL, `synchronous=NORMAL`) under

```
chunk_key = digest(audio_digest, chunk_id, plan_fingerprint, settings_fingerprint, model_id)
```

and committed immediately after the chunk completes. `Ctrl+C` is a normal outcome.

`audio_digest` comes from `Project.sources_digest()` — the name, size and mtime of
each source file — computed fresh every time, **never cached in the manifest**.

## Consequences

- Resume is automatic: `lecturetron run` again, cached chunks are reused.
- Changing `--beam-size` or the denoise settings invalidates only what it affects.
- Replacing an input file invalidates only its own chunks.
- The cache is portable: copy the project directory to another machine and the
  work comes with it.

## The bug this replaced

The first implementation hashed the *stored* digest and then wrote the new hash
back each run, so the digest changed every time and the cache never hit. Tests
`test_second_run_uses_the_cache` and `test_store_key_is_sensitive_to_every_input`
now pin this behaviour.

## Alternatives considered

- **Per-chunk JSON files.** Simpler to inspect, but no atomic multi-key lookup and
  no run journal. A 200-chunk run means 200 small commits to reason about.
- **A manifest-indexed cache.** Fast to load, but the index and the payloads can
  disagree after a crash.
- **Time-based cache keys.** Trivially wrong the moment a parameter changes.