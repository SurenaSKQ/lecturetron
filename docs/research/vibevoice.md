# VibeVoice-ASR

**State: implemented** in `src/lecturetron/backends/vibevoice.py`, against the
official model card. Not yet executed — 7B does not fit a 4 GB card, so the
transcription call itself is unverified. Everything around it is tested
(`tests/test_vibevoice.py`, 28 cases).

Upstream material: `docs/research/models_and_usage_guides/VibeVoice-ASR/README.md`,
plus `github.com/microsoft/VibeVoice/blob/main/docs/vibevoice-asr.md` and the
Hugging Face card for `microsoft/VibeVoice-ASR-HF`.

## Confirmed facts

| Fact | Value |
| --- | --- |
| Checkpoint (Transformers) | `microsoft/VibeVoice-ASR-HF` |
| Checkpoint (original) | `microsoft/VibeVoice-ASR` |
| Checkpoint (streaming) | `microsoft/VibeVoice-ASR-Streaming-7B` |
| Checkpoint (CPU) | `microsoft/VibeVoice-ASR-BitNet` (ggml/GGUF) |
| Class | `VibeVoiceAsrForConditionalGeneration` |
| Requirement | `transformers>=5.3.0` (checked at load time) |
| License | MIT |
| Size | 7B |
| Audio rate | **24 kHz** (1440000 samples = 60 s; conv hop 3200) |
| Window | **60 minutes** in one pass, 64K token budget |
| Internals | chunks at 60 s, caches conv states between segments |
| Timamps | utterance-level `Start` / `End` only — **no word timings** |
| Diarization | yes, integer `Speaker` per utterance |
| Hotwords | yes, via `prompt=` |
| Languages | 50+, `fa` included |
| vLLM | plugin, OpenAI-compatible `/v1/chat/completions` + hotwords |

## The output shape is our `Segment`

```
processor.decode(generated_ids, return_format="parsed")[0]
-> [{'Start': 0, 'End': 15.43, 'Speaker': 0, 'Content': '...'}, ...]
```

`parse_transcription()` maps that onto `Segment(start, end, text, speaker=...)`.
Speaker ids become `spk0`, `spk1`. **No alignment step and no diarization
dependency** — that retires the pyannote item on the roadmap.

The card is explicit that `return_format="parsed"` *tries* to produce a list of
dicts and that "if they fail, the generated output is returned as-is", so the
parser also accepts a bare string or a list of strings and flags the result
`no-timestamps` rather than dropping text or inventing timings.

## What running it changed in our design

**Word timestamps are not available, so we stopped claiming them.** The catalog
had `word_timestamps=True` from an early guess; the card only gives utterance
`Start`/`End`. Rendering a 40-character utterance as one subtitle cue is
unreadable, so `estimated_words()` distributes the utterance duration across its
tokens by character count. That is an estimate, not a measurement, and cues built
that way carry `Cue.estimated` so nothing downstream mistakes it for ground
truth. (This is what the correction pass calls "realign": a weak-alignment
correction is discarded rather than allowed to invent timings.)

**The prompt slice is a real trap.** `generate()` returns prompt + completion,
so the completion starts at `inputs["input_ids"].shape[1]`. Without that slice the
"transcript" begins with the instruction text.

**`prompt=` is the hotword channel.** The card's own example shows
`prompt="About VibeVoice"` turning "Revevoices" into "VibeVoice". Ours is the
project glossary, so `--config model.glossary_path=terms.txt` feeds this, Whisper's
`initial_prompt` and the LLM corrector from one file.

**bfloat16, not fp16.** The card uses bf16 and a 60K context makes fp16 exposure
questionable. `preferred_dtype = "bfloat16"` on CUDA.

## Fit on this machine

7B does not fit unquantised. In order of preference:

```bash
lecturetron run my-lecture --model vibevoice-asr@nf4            # ~3.6 GB, tight
lecturetron run my-lecture --model vibevoice-asr@bitnet --device cpu
lecturetron run my-lecture --profile long-form                  # nf4 + cpu offload
```

| variant | weights | runtime | notes |
| --- | --- | --- | --- |
| `bitnet` | ? | ggml | official, published for CPU. **Runtime API unverified** |
| `nf4` | ~3.6 GB | transformers + bitsandbytes | `Dubedo/VibeVoice-ASR-HF-NF4` |
| `int8` | ~7.2 GB | transformers + bitsandbytes | needs 8 GB+ |

On top of the weights, `generate(tokenizer_chunk_size=...)` must be a multiple of
3200 and **defaults to 1440000 (60 s)**. On a small card that must come down; set
`model.tokenizer_chunk_size` and the backend warns and rounds if it is not a
multiple of the hop length.

CPU offload uses `system_ram_gb()` (a `GlobalMemoryStatusEx` call on Windows)
minus the GPU's free VRAM, with 2 GB held back for the OS.

## Long form

`long_form=True` with a 3600 s window means the planner emits **a single chunk**
for a lecture under an hour: no seams, no context padding, no overlap
de-duplication, one coherent speaker track. Past an hour it falls back to the
normal chunked plan. This is the whole reason `ChunkPlanner` grew a
`window_seconds`.

## The two places most likely to need adjustment

The 7B checkpoint was not downloaded here, so:

1. **`_audio_input`** — the card only shows a URL and a path for `audio`, so we
   write a temporary 24 kHz wav and pass its path. If the processor accepts a raw
   `(np.ndarray, sr)`, flip `audio_input_as_file = False` and skip the I/O.
2. **`_decode` / the `input_ids` slice** — transcribed carefully from the card,
   but if transcripts come back prefixed with the instruction text, that slice is
   the thing to check.

Both are isolated so either can change without touching the rest.

## Still to verify

- Whether `Speaker` ids stay stable across a full 60-minute pass. They should:
  diarization is joint with ASR.
- Persian quality. `fa` is advertised but no Persian numbers are published.
- Whether the BitNet build is 24 kHz too, or uses a different acoustic tokenizer.
- Repetition loops. The vLLM docs ship `test_api_auto_recover.py` for exactly
  this, so it is a known failure mode of long-form generative ASR rather than a
  hypothetical one.