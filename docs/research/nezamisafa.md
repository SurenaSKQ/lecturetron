# Nezamisafa Whisper Persian v4

**State: needs checkpoint id.** Backend class exists and is registered
(`NezamisafaV4` in `src/lecturetron/backends/nezamisafa.py`); loading fails with a
clear message until `repo` is set.

## Why this one matters

A Persian-only Whisper finetune should beat multilingual Whisper on Persian
lecture audio, because it can spend all of its capacity on one language and one
domain (academic speech). If it does, it becomes the default for this project.

## Questions to answer

1. **Exact repo id.** Owner, exact model name, revision. Verify it loads.
2. **License.** Is commercial use allowed? Does it inherit Whisper's MIT, or is
   it different?
3. **Base architecture.** Whisper large-v3? large-v2? small? This decides which
   `ModelRequirements` numbers are right (VRAM, window).
4. **Distribution format.** This is the decisive question, and it is now
   answered by observation rather than inference:

   faster-whisper is CTranslate2, and CTranslate2 identifies weights by
   **`model.bin`**. A plain `transformers` checkpoint ships `model.safetensors`
   and **will not load** — verified, see `docs/research/whisper.md`.

   - If the author ships a CTranslate2 / `faster-whisper` build, set `repo` to it
     and it loads directly.
   - If it is a plain HF checkpoint, convert it first:

     ```bash
     pip install 'lecturetron[convert]'      # ctranslate2 + transformers + torch
     lecturetron convert <repo> ./nezamisafa-ct2 --quantization int8
     ```

     `lecturetron convert` wraps `ctranslate2.converters.TransformersConverter`.
     Conversion is **CPU-only** and takes a couple of minutes for a 1.5 B model.
     Then point `repo` at the output directory; the backend loads a local
     directory as-is when it holds `model.bin`.

   Note the conversion pulls in torch, which the inference path does not need.
   On a machine with 4 GB of RAM pressure, convert elsewhere and copy the
   directory.
5. **Sample rate.** 16 kHz assumed. Confirm.
6. **Language token.** Forced `fa` in the backend. Confirm the finetune did not
   change the token set (some finetunes drop `task`/`language` handling).
7. **Is it verbatim or cleaned?** If the finetune was trained on *cleaned* text
   (punctuation added, fillers removed), then `postprocess` should be gentler and
   the `verbatim` profile may not be meaningful. This is important: if the model
   is trained on cleaned text, forcing verbatim behaviour conflicts with it.
8. **Word timestamps.** Does `output_attentions`/DTW work, or only segments?
9. **Persian orthography in the training data.** Does it use ZWNJ? Persian
   digits? Formal or colloquial registers? A Persian-specific ZWNJ or digit rule
   may be worth adding to `postprocess/persian.py`.

## Implementation

`NezamisafaPersianBackend` extends `WhisperBackend`, so most of the work is
already done:

```python
class NezamisafaPersianBackend(WhisperBackend):
    family = "nezamisafa"
    # language pinned to "fa", task pinned to "transcribe"
    # Persian lecture prompt sent as initial_prompt
```

Fill `repo` in `lecturetron/types/model.py`, set `repo_verified=True`, update
`params`/`license`/`languages`, and adjust `requirements` to the real base model.

## Evaluation

Do not judge on English data. Prepare ~10 minutes of Persian lecture audio with
a hand-corrected reference and compare:

- `whisper-large-v3-turbo` (baseline)
- `nezamisafa-whisper-fa-v4`

Metrics: **CER** (character error rate), plus a manual check on ZWNJ, digits and
technical terms. `scripts/bench.py` reports CER alongside the realtime factor.