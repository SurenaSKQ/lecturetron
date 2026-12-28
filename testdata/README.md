# Shared cross-language fixtures

`chunk-plan-golden-v1.json` records representative chunk boundaries and audio
context from the Python `ChunkPlanner` with single-pass disabled. The Python
test suite and the Rust `lecturetron-audio` suite both consume this file, so
changes to either planner have to preserve the same long-form workflow
semantics for these cases.
