# Qwen3-ASR-1.7B

**State: skeleton.** `src/lecturetron/backends/qwen3.py` registers `QwenASRBackend`
with a multimodal `transformers` sketch and optional `bitsandbytes` quantisation.

## Two roles

1. **ASR** — transcribe like any other backend.
2. **Multimodal corrector** — given the audio *and* the draft transcript, fix it.
   `postprocess/llm.py::MultimodalCorrector` already sends base64 WAV blocks in
   the OpenAI-compatible `input_audio` shape, so if the model is served behind an
   OpenAI-compatible server this role needs no new code beyond configuring
   `llm.role="multimodal"`.

The second role is genuinely useful for Persian: a text-only LLM cannot hear that
a lecturer said "همبستگی" and not "هم بستگی", or that a term is a specific Persian
loanword. An audio-aware corrector can.

## Questions to answer

1. **Repo id and license.**
2. **Class name.** Likely `Qwen3ASRForConditionalGeneration` or similar —
   confirm the exact class and the processor class.
3. **Processor input.** `apply_chat_template` with an audio content block, or a
   plain `processor(audio=..., sampling_rate=...)` call? Audio embedding or raw
   waveform?
4. **Sample rate.** Qwen audio towers typically use 16 kHz. Confirm.
5. **Generation.** Decoding parameters for transcription mode. Is there a
   dedicated transcription prompt, and does it change output formatting?
6. **Timestamps.** Does the output contain inline timestamps (e.g.
   `<|0.00|>` tokens or a JSON blob)? If yes, parse them into `Word` objects — the
   current sketch returns `needs_timestamps=True` and no segments.
7. **Long-form.** Can it take more than 30 s? If yes, this is the second engine
   that could beat the chunk-and-merge approach. Measure the quality cliff.
8. **Languages / Persian.** Confirm from the model card.
9. **VRAM.** 1.7 B in bf16 is ~3.5 GB of weights before KV cache — too much for a
   4 GB card in bf16. Needs int8 or 4-bit, or CPU offload. Measure both and record
   the working configuration in `requirements`.

## VRAM plan

| mode | weights | fits 4 GB? |
| --- | --- | --- |
| bf16 | ~3.5 GB | no |
| int8 (`bitsandbytes`) | ~1.8 GB | likely |
| 4-bit | ~1.0 GB | yes |

`qwen3.py::_load_bitsandbytes` already handles the quantisation config; verify it
against the current `transformers` API (`BitsAndBytesConfig` may have moved to
`QuantizationConfig`).

## Priority

Higher than VibeVoice or Parakeet if Persian is supported, because it also unlocks
the multimodal correction role.