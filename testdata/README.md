# Shared cross-language fixtures

`chunk-plan-golden-v1.json` records representative chunk boundaries and audio
context from the Python `ChunkPlanner` with single-pass disabled. The Python
test suite and the Rust `lecturetron-audio` suite both consume this file, so
changes to either planner have to preserve the same long-form workflow
semantics for these cases.

`chunk-merge-golden-v1.json` records representative chunk outputs and their
merged transcript. The Python and Rust ops test suites consume the same cases
for Persian spelling variants, punctuation between matched words, timing-based
duplicate rejection, sentence blending, and clipping of timed padding words.

`persian-normalization-golden-v1.json` records expected default Persian text
normalization for Arabic letter variants, digits, punctuation, fillers,
repetitions, mixed scripts, ZWNJ repair, and invisible controls. Both the Python
and Rust language tests consume this file, check idempotence, and exercise
project overrides for filler terms and repeat thresholds.

`sentence-split-golden-v1.json` records Persian and Latin sentence boundaries,
space-based maximum-length splits, and the long-token/empty-input edges. The
Python and Rust language tests consume the same cases.
