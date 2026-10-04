# Roadmap

Ordered by what unblocks the most. "Skeleton" means the interface exists and the
implementation is a deliberate stub.

## Phase 1 — make one model genuinely good (next)

- [ ] Fill in the checkpoint ids in `docs/research/*.md`.
- [ ] Implement `WhisperBackend` tuning for 4 GB: confirm `compute_type`,
      `beam_size`, window length, and whether OOM recovery actually triggers.
- [ ] Wire the Nezamisafa Persian finetune. Highest expected quality gain.
- [ ] Decide the default model per profile with measured numbers, not guesses.
- [ ] Build a Persian evaluation set: ~30 min of lecture audio with a
      hand-corrected reference, CER as the metric.
- [ ] Implement `lecturetron convert` (CTranslate2 conversion) properly.

## Phase 2 — quality

- [ ] Persian punctuation restoration as a model pass, not just normalisation.
- [ ] Glossary-driven correction as a first-class feature (already supported;
      needs a UI and a term-file template).
- [ ] Forced alignment for engines without timestamps (`vibevoice`): gives
      every engine working subtitles.
- [ ] Number normalisation: `صد و بیست و سه` → decide whether to preserve or
      canonicalise.
- [ ] Cross-chunk prompting: feed the tail of the previous chunk's text as
      `initial_prompt`. The hook exists in `_transcribe_one`; needs care to avoid
      repetition loops.
- [ ] Speaker diarization: prefer a backend that provides it natively
      (VibeVoice), otherwise `pyannote` as an optional extra.

## Phase 3 — models

- [ ] VibeVoice ASR backend.
- [ ] Qwen3-ASR backend, including inline timestamp parsing.
- [ ] ~~Parakeet~~ and ~~Audio8~~ — both dropped, both for the same reason: no
      `fa`. Parakeet's language list excludes it; Audio8 is zh+en only and
      documents no timestamps either, so it could not make subtitles. Both are
      recoverable from git history if upstream adds Persian.
- [ ] Backend auto-selection: pick by VRAM, language and measured quality.

## Phase 4 — interface

- [ ] Live transcription (`lecturetron watch`) reusing the streaming session.
- [ ] TUI: run a project, watch the transcript appear, jump between timestamps.
- [ ] `--watch-dir`: pick up new recordings automatically (the multi-part
      lecture case).
- [ ] Subtitle styling options (font size for Persian, RTL markers).
- [ ] Translation export (`en` from a `fa` lecture) using `model.task=translate`
      plus the LLM corrector.

## Phase 5 — operations

- [ ] `parallel_chunks` on GPU via CUDA streams (currently forced to 1).
- [ ] Batch size auto-tuning from measured free VRAM instead of a static 1.
- [ ] Cost/energy reporting for a full run (GPU seconds, peak memory).
- [ ] Cache pruning and project archiving.
- [ ] Export to PDF (`docx` already exists).

## Explicitly out of scope

- Training or fine-tuning models. LECTURETRON consumes checkpoints.
- A desktop or web GUI. Terminal first, per the project goal; the TUI is the
  ceiling for UI work.
- Speaker-voice separation (source separation). Out of scope for text output.

## Known rough edges

| issue | where |
| --- | --- |
| `--parallel` is ignored on CUDA | `pipeline/runner.py` |
| Multimodal correction only sends the first 64 segments | `PipelineRunner._audio_blocks` |
| Energy VAD is weaker than Silero on noisy halls | `audio/vad.py` |
| `llm-corrector` catalog entry has no backend class (it is a post-processor, not ASR) | `types/model.py` |
| Subtitle cue building ignores reading speed for very long single segments | `export/__init__.py` |
| `_audio_blocks` re-encodes per segment, which is slow for long transcripts | `pipeline/runner.py` |