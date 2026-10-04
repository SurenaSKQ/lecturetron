# VibeVoice-ASR

**State: fully specified, not yet implemented.** Upstream material:
`docs/research/models_and_usage_guides/VibeVoice-ASR/README.md`, plus the two
documents it links (`github.com/microsoft/VibeVoice/blob/main/docs/vibevoice-asr.md`
and the HF card for `microsoft/VibeVoice-ASR-HF`).

## Confirmed

| Fact | Value |
| --- | --- |
| Checkpoint (Transformers) | `microsoft/VibeVoice-ASR-HF` |
| Checkpoint (original) | `microsoft/VibeVoice-ASR` |
| Checkpoint (streaming) | `microsoft/VibeVoice-ASR-Streaming-7B` |
| Checkpoint (CPU) | `microsoft/VibeVoice-ASR-BitNet` (ggml/GGUF) |
| Class | `VibeVoiceAsrForConditionalGeneration` |
| Requirement | `transformers>=5.3.0` |
| License | MIT |
| Size | 7B |
| Audio rate | **24 kHz** (1440000 samples = 60 s; conv hop 3200) |
| Window | up to **60 minutes** in one pass, 64K token budget |
| Internals | chunks audio at 60 s, caches conv states between segments |
| Timestamps | yes, emitted in the output |
| Diarization | yes, `Speaker` id per utterance |
| Hotwords | yes, via `prompt=` |
| Languages | 50+, `fa` included |
| vLLM | plugin with OpenAI-compatible `/v1/chat/completions` + hotwords |

## The output shape is our `Segment`

```
processor.decode(generated_ids, return_format="parsed")[0]
-> [{'Start': 0, 'End': 15.43, 'Speaker': 0, 'Content': '...'}, ...]
```

`Start`/`End` are float seconds; `Speaker` is an integer id. That maps onto
`Segment(start, end, text, speaker=...)` with no alignment step and no
diarization dependency. This retires the pyannote item on the roadmap.

## Call shape

```python
inputs = processor.apply_transcription_request(audio=..., prompt="hotwords").to(dev, dtype)
output_ids = model.generate(**inputs, tokenizer_chunk_size=64000)
generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
rows = processor.decode(generated_ids, return_format="parsed")[0]
```

Note the prompt slice: `generate` returns prompt + completion, and the completion
starts at `inputs["input_ids"].shape[1]`. Getting this wrong yields a transcript
that begins with the instruction text.

## Fit on a 4 GB card

7B does not fit. Options, in the order we should try them:

| variant | weights | note |
| --- | --- | --- |
| `bitnet` | ? | official, published for CPU inference |
| NF4 (`Dubedo/VibeVoice-ASR-HF-NF4`) | ~3.6 GB | tight; needs offload |
| AWQ/GPTQ int4 | ~3.6 GB | community |
| MLX 4-bit | ~3.6 GB | Apple Silicon only |
| CPU fp32 + `device_map="auto"` | ~28 GB RAM | slow but always works |

On top of the weights, `generate(tokenizer_chunk_size=...)` must be a multiple of
3200 and **defaults to 1440000 (60 s)**. On a small card that has to come down
(64000 = 2 s is the documented example).

## Implementation notes

- `long_form = True`, `max_audio_seconds = 3600`, `native_sample_rate = 24000`.
  With those set, the planner emits a **single chunk** for a lecture under an
  hour — no seams, no overlap merging.
- `diarization = True` populates `Segment.speaker`, which the exporters already
  carry into JSON/CSV.
- Repetition loops are a known failure mode: the vLLM docs ship
  `test_api_auto_recover.py` for exactly this. See slice 4 of the plan.
- The original repo needs `pip install -e .` from GitHub. The `-HF` port needs
  nothing but `transformers`.

## Still to verify

- Whether `Speaker` ids are stable across a 60-minute pass (they should be, since
  diarization is joint with ASR).
- Persian quality specifically. `fa` is advertised, but no Persian numbers are
  published.
- Whether BitNet is 24 kHz too, or if the acoustic tokenizer differs.