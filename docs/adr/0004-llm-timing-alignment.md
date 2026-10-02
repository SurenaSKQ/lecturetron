# 0004 — The LLM corrector may reject its own output

**Status:** accepted

## Context

The corrector rewrites text that already has word timings. Subtitles depend on
those timings. A rewrite that cannot be re-aligned to the original word timings
would produce captions that drift out of sync — worse than no correction at all.

## Decision

`realign_segments()` re-attaches timings with a two-pointer match on the
Persian/Arabic-aware `compare_key()`. If fewer than 55 % of corrected tokens
align, the correction is **discarded** and the ASR draft is kept, with a log line
and the ratio recorded in `final.json`.

## Consequences

- Subtitles can never be desynchronised by the correction pass.
- Sometimes a genuinely good correction is thrown away. The 55 % threshold is a
  compromise; it is a single constant and easy to tune.
- `llm_alignment` in the output tells you how often this happens, so the
  threshold can be set from evidence.

## Alternatives considered

- **Trust the LLM and interpolate timings.** Faster, occasionally fine, and
  quietly wrong in a way that is very hard to notice in a subtitle file.
- **Require sentence-level alignment only.** Too loose: a single dropped sentence
  shifts everything after it.
- **No timings for corrected text.** Loses subtitle output entirely.