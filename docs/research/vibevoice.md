# Microsoft VibeVoice ASR

**State: skeleton.** `src/lecturetron/backends/vibevoice.py` registers
`VibeVoiceBackend`, resolves the device, wires the OOM retry loop, and refuses to
run until `repo` is confirmed. `_load` / `_transcribe` are placeholders.

## Questions to answer

1. **Repo id and license.**
2. **Class name.** VibeVoice's lineage spans TTS and ASR. Is there an
   `AutoModel` that does speech recognition, or a dedicated class
   (`VibeVoiceForSpeechRecognition`, `VibeVoiceASRModel`, …)?
3. **Sample rate.** The TTS lineage works at 24 kHz. The backend currently assumes
   `_TARGET_SAMPLE_RATE = 24_000` and resamples via
   `backends/vibevoice.py::resample_for`. Confirm.
4. **Channel layout.** Mono? Does it accept a batched tensor?
5. **Inference call.** `generate()`? A `transcribe()` method? What are the
   decoding parameters (`max_new_tokens`, temperature, no-repeat-ngram)?
6. **Timestamps.** Does it emit word timings, or only text with sentence
   structure? If only text, this backend cannot feed the subtitle exporters
   directly — it would need forced alignment (see `adr/0003`).
7. **Window length.** Max audio per call. If it is > 30 s, LECTURETRON can use
   longer chunks (`chunking.max_seconds`) for this backend — a real advantage for
   long lectures.
8. **Streaming.** The TTS lineage supports streaming. If ASR does too, wire it to
   `backends/audio8.py::StreamingSession`, which already implements the
   push/pull protocol.
9. **Speaker labels.** If it does multi-speaker attribution, this becomes the
   diarization path (no `pyannote` dependency needed) — worth checking.
10. **VRAM.** `min_vram_gb=4.0` is a placeholder. Measure on the 4 GB card.

## Implementation sketch

```python
def _load(self):
    spec = get_spec(self.model_id)
    if not spec.repo:
        raise BackendError(...)          # already written
    processor = AutoProcessor.from_pretrained(spec.repo, cache_dir=...)
    model = AutoModel.from_pretrained(spec.repo, torch_dtype=dtype, ...)
    return {"processor": processor, "model": model, "sample_rate": 24_000}

def _transcribe(self, request):
    audio = resample_for(request.audio, request.sample_rate, 24_000)
    inputs = processor(audio=audio, sampling_rate=24_000, return_tensors="pt")
    out = model.generate(**inputs.to(device), max_new_tokens=1024)
    text = processor.batch_decode(out, skip_special_tokens=True)[0]
    ...
```

Update `capabilities.max_audio_seconds` and `capabilities.word_timestamps` to
whatever the docs say — the planner reads the catalog and the backend validates
requests against `capabilities`, so getting this right matters more than
anything else in the file.