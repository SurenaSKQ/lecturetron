# 0001 — Chunk cores and padded audio spans

**Status:** accepted

## Context

Fixed-length slicing (`-f segment -segment_time 30`) cuts mid-word. The model
gets no acoustic warm-up, boundary words are dropped or invented, and word
timestamps at the seams are meaningless.

## Decision

Each chunk has two intervals:

- `core` — the slice we want text for. Boundaries land in silence.
- `audio` — `core` padded by `context_before`/`context_after`, reaching up to half
  the neighbouring core's length.

The backend sees `audio`; the merger clips back to `core` and de-duplicates the
overlap with a normalised longest-common-affix match.

## Consequences

- ~8 % extra compute per chunk (the padding is transcribed twice at the seams).
- Boundary words survive.
- Subtitle timestamps are meaningful across the whole timeline.
- The merger needs a seam-aware comparison key (Persian-aware `compare_key`).

## Alternatives considered

- **No overlap, split in silence.** Cheaper, but the model has no warm-up and
  boundary words still suffer.
- **Fixed overlap, no silence alignment.** Simpler, but wastes budget on silence
  and still cuts through speech sometimes.
- **Streaming with model-side context.** Best in principle — a model carrying its
  own context needs no seams at all. Not taken: every streaming-capable engine we
  found was zh+en only, and a rolling KV cache is stateful by definition, which
  collides with resuming from a per-chunk cache. Revisit only alongside an
  engine that does Persian *and* can checkpoint mid-stream.