+==================================================================+
| MODEL RESEARCH                                                   |
+==================================================================+

One file per target engine. Each one holds a question list to answer from
upstream documentation, plus the exact place in the code that gets filled in.

Fill these in before wiring a backend. The catalog entry at
src/lecturetron/types/model.py keeps repo=None until the checkpoint id is
confirmed, so a wrong id can never be downloaded by accident.

  +----------------------------------+----------------+--------------------------------------+
  | engine                           | doc            | state                                |
  +----------------------------------+----------------+--------------------------------------+
  | Whisper large-v3 / turbo / small | whisper.txt    | implemented, verified on the GPU      |
  +----------------------------------+----------------+--------------------------------------+
  | Nezamisafa Whisper Persian v4    | nezamisafa.txt | needs repo id                        |
  +----------------------------------+----------------+--------------------------------------+
  | Microsoft VibeVoice-ASR          | vibevoice.txt  | implemented, never run                |
  +----------------------------------+----------------+--------------------------------------+
  | Qwen3-ASR-1.7B / 0.6B            | qwen3-asr.txt  | implemented against the qwen-asr API |
  +----------------------------------+----------------+--------------------------------------+
  | LLM corrector                    | llm.txt        | working (HTTP)                       |
  +----------------------------------+----------------+--------------------------------------+
  | AMD card without ROCm            | amd-vulkan.txt | route settled, tree needs three      |
  |                                  |                | changes                              |
  +----------------------------------+----------------+--------------------------------------+

The AMD document is not an engine. It records the one acceleration route the
target card takes, the Vulkan build of whisper.cpp behind the HTTP transport.

Raw upstream material lives in models_and_usage_guides/<engine>/README.txt.
Findings pulled out of it sit in the per-engine docs and in
docs/implementation-plan.txt.

Questions every research doc must answer
========================================

1. Exact repository or package identifier. Check that it exists, and check
   the license.
2. How to load it: class name, from_pretrained arguments, required processor
   or feature extractor.
3. Expected audio input: sample rate, channel layout, dtype, raw waveform vs
   pre-computed features.
4. The inference call signature and its return type.
5. Timestamps: word-level, token-level, segment-level, or none.
6. Maximum audio per forward pass.
7. Languages, and specifically Persian.
8. Punctuation and capitalisation: emitted or not.
9. VRAM and RAM footprint, and the recommended quantisation.
10. Whether streaming is supported, and how.

Wiring checklist
================

1. Set repo (and license, params, languages) on the ModelSpec.
2. Set repo_verified=True.
3. Fill in requirements (min_vram_gb, max_audio_seconds, quantization).
4. Implement _load and _transcribe in the backend module.
5. Update capabilities on the backend class.
6. Update min_vram_gb in the docstring table in README.txt.
7. Add a tests/test_backends.py case that at minimum calls validate_request.
8. Run lecturetron doctor --json and confirm the model now shows as ready.

Benchmarking
============

Once a backend works, scripts/bench.py gives comparable numbers:

  python scripts/bench.py --project my-lecture --models whisper-large-v3-turbo nezamisafa-whisper-fa-v4

Report for each model: realtime factor, peak VRAM, WER/CER on a hand-corrected
reference (use CER for Persian, character error rate, because Persian
orthography makes word-level error rates noisy), and how long it took for the
whole lecture.
