# 0003 — Refuse unknown checkpoints instead of guessing

**Status:** accepted

## Context

Six candidate engines, most of them with unfamiliar or ambiguous names
("Moondream parakeet-ultra", "Edge0 Audio8-ASR-Infinite"). Guessing a repository
id produces a download of something else, or a 404 at the worst moment, or — worst
of all — a plausible-looking model that quietly transcribes Persian as English.

This ADR earned its keep: Parakeet and Audio8 both turned out to have no `fa`,
and both were dropped rather than shipped. The refusal is what made that a
decision instead of a surprise in someone's finished lecture.

## Decision

`ModelSpec.repo` is `None` until a human confirms it. `ModelSpec.usable` is then
`False`, `create_backend` raises with a pointer to the research doc, and
`lecturetron models` shows the state as `skeleton` / `no repo id` / `not
implemented`. Every research doc is a question list plus a wiring checklist.

## Consequences

- Out of the box, only Whisper (and the HTTP LLM corrector) work. That is honest.
- Nobody loses an afternoon to a wrong `--model`.
- The cost is a visible "incomplete" catalog, which is the point: it is a to-do
  list, not a bug.

## Alternatives considered

- **Best-effort `huggingface_hub` search by name.** Fragile: near-duplicate repos,
  unofficial mirrors, occasionally malware. And a silent wrong answer is worse
  than a refusal.
- **Bundling model ids in docs only.** Same as this, minus the machine-readable
  catalog, so the CLI cannot enforce it.