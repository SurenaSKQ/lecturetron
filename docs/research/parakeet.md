# Moondream parakeet-ultra

**State: skeleton.** `src/lecturetron/backends/parakeet.py` registers
`ParakeetBackend` with a CTC-shaped implementation sketch.

## Questions to answer

1. **Repo id and license.** "Moondream parakeet-ultra" is a distributable name;
   find the actual checkpoint.
2. **Format.** NeMo export (`.nemo`, needs `nemo_toolkit`) or an HF
   `transformers` port? This decides the whole loading path:
   - `transformers` port → `AutoModelForSpeechSeq2Seq` / `AutoModelForCTC` as
     sketched in `_load`.
   - NeMo → `nemo.collections.asr.models.ASRModel.from_pretrained`, which pulls a
     large dependency; consider converting to `ct2`/`sherpa-onnx` instead.
3. **Sample rate.** Parakeet lineage is typically 16 kHz. Confirm — NVIDIA
   NeMo models sometimes want a specific `window_stride`/`features` config.
4. **Feature extractor id.** Usually a separate `preprocessor_config.json` in the
   same repo (`NeMoFeatureEncoder`). Needed for mel spectrograms.
5. **Languages and Persian.** Parakeet models are often English-only with
   optional multilingual variants. **If Persian is not supported, this backend
   must refuse `--language fa`** rather than producing English text from Persian
   audio. `BackendCapabilities.languages` and `validate_request` exist for exactly
   this.
6. **Punctuation and capitalisation.** NeMo models of this class often ship
   separate punctuation and casing models. If they do, chain them —
   `postprocess` already has the hook points.
7. **Timestamps.** RNN-T alignments are available but not returned by default.
   `max(segment.start, word.start)` style access works when `return_alignments=True`.
   Without alignments, this backend produces text without timing, which breaks
   SRT/VTT — set `capabilities.word_timestamps=False` and require a forced
   alignment stage.
8. **Batching and VRAM.** Recommended batch size for a 4 GB card. Currently
   `min_vram_gb=2.0` is a guess.
9. **Speed.** Parakeet is fast. If it turns out to be both fast *and* handles
   Persian, it becomes the default for the `fast` profile.

## Implementation notes

`parakeet.py::_transcribe` currently decodes logits with `argmax` and returns
`{"raw_text": ..., "needs_alignment": True}` — a placeholder that makes the shape
of the problem visible. The real implementation must either:

- request alignments and produce `Word` objects, or
- emit a single segment spanning the chunk and let `reflow_segments` split it.

The second is acceptable for TXT/MD output and wrong for subtitles. Say which
one you intend in the docstring.