# Edge0 Audio8-ASR-Infinite

**State: research done from the model card, backend deliberately not implemented.**

Source: `docs/research/models_and_usage_guides/Audio8-ASR-Infinite/README.md`
(the upstream model card, copied into the repo). Everything below is read off
that card; nothing is guessed.

## Verdict

The single most valuable engine in the catalog *for this project's goal*, and
**not usable for Persian**. Those two facts are in tension and both matter.

## What it does that nothing else here does

Every other engine is windowed at ~30 s, which forces chunking plus context
padding plus seam de-duplication. Audio8 carries a **rolling KV cache** over a
30 s window with exact RoPE re-basing, so it decodes unbounded audio at constant
memory and constant latency — 24/7 by the authors' claim. For a three-hour
lecture that is the difference between one coherent transcript and hundreds of
independently-transcribed chunks stitched together.

That is a real, architecturally different answer to our chunking problem, and
`StreamingSession` in `backends/audio8.py` is already built to consume it.

## Facts from the card

| | |
| --- | --- |
| repo | `Edge0/Audio8-ASR-Infinite` |
| license | Apache-2.0 |
| languages | **zh, en** (`language:` list in the card header) |
| release | **preview** — ASR base only; semantic perception is "in progress" |
| weights | 8.17 GB `model.safetensors`, bfloat16, + `semantic_vad_heads.safetensors` |
| audio tower | Voxtral Realtime 4B — 32 layers, hidden 1280, 128 mel bins, sliding window 750 |
| text decoder | Qwen2.5-3B-Instruct — 36 layers, hidden 2048, 16 q heads / 2 KV heads |
| native sample rate | 16 kHz |
| native context | 30 s, extended indefinitely by the rolling KV cache |
| dtype | bfloat16 (stated) |

### The frame grid is the API

One text token is decoded per audio clock step. These three combinations are
post-trained; the others work but are not tuned:

| audio clock | `frame_len` | `raw_audio_samples_per_token` | `streaming_n_left_pad_tokens` | tuned `target_delay_ms` |
| --- | --- | --- | --- | --- |
| 80 ms | 4 | 1280 | 18 | 240 / 320 / 480 / 560 |
| 120 ms | 6 | 1920 | 12 | 240 / 480 |
| 160 ms | 8 | 2560 | 9 | 320 / 480 |

`target_delay_ms` must be an integer multiple of the selected clock. This is a
genuine latency/accuracy knob and a good default user-facing option — worth
exposing as config once the backend exists.

### Semantic VAD

`semantic_vad_heads.safetensors`: 8 classes, horizons 0.5 / 1.0 / 2.0 / 3.0 s.
The card claims it distinguishes thinking pauses and stuttering from a real end
of turn, where acoustic VAD usually fails. That is directly relevant to our
`audio/chunking.py` silence-aligned cuts, which currently use energy. Real
risk: two VADs disagreeing about where a turn ends is worse than one mediocre
one, so this needs a decision before both are active.

### Entry points

Both are remote code, so both need `trust_remote_code=True`:

- Offline: `Audio8ASRInfiniteForConditionalGeneration` plus
  `simulated_streaming_greedy_decode_batch`, with a **duck-typed** `AudioConfig`
  carrying `raw_audio_samples_per_token`, `streaming_n_left_pad_tokens` and
  `sampling_rate`. Greedy decode, EOS suppressed, `max_new_tokens=512`.
- Serving: an adapted vLLM build behind Docker compose, exposing
  `ws://host:18191/v1/realtime`. It requires *their* vLLM fork, so our generic
  `runtime = "http"` transport does not apply here — that endpoint is a
  websocket with a realtime protocol, not `/v1/audio/transcriptions`.

Only a full merged weight directory is supported; adapter-style checkpoints are not.

## Blockers, in the order they matter

1. **Persian.** zh + en only. For a Persian-first project this is disqualifying
   on its own. The catalog now records `persian="unsupported"` so `--language fa`
   is refused instead of silently returning Chinese. Revisit only if upstream
   adds `fa`, or if its semantic VAD becomes a component we can borrow
   independently of the recogniser.
2. **8.17 GB of bf16 weights on a 4 GB card.** Needs `offload_folder`, which
   costs speed. Upstream documents **no quantized checkpoint**, so unlike
   Qwen3 and VibeVoice there is no cheap win here. Assume CPU offload or nothing.
3. **No timestamps and no speaker labels are documented.** The card's eval table
   reports CER/WER on text and says nothing about timing. Our whole export path
   (SRT/VTT) and the seam-merge logic depend on timings. `capabilities` now says
   `word_timestamps=False` rather than claiming otherwise — but until this is
   resolved we do not know whether Audio8 can produce subtitles at all, and
   that is a precondition for it being useful here.
4. **Not resumable, probably.** A rolling KV cache is stateful by definition.
   Our headline feature is resume-after-interruption via a per-chunk SQLite
   cache. A streaming run cannot resume mid-lecture without re-decoding from the
   start, so this path must be opt-in with that stated plainly, not the default.

## Evaluation, for calibration

480 ms delay, 80 ms frame, greedy, EOS suppressed. Error rates in percent.

| test set | metric | Audio8 | Voxtral-Mini-4B-Realtime | nemotron-3.5-asr-streaming-0.6b |
| --- | --- | --- | --- | --- |
| aishell1/test | CER | **1.750** | 16.795 | 12.927@560ms |
| aishell4/test | CER | **2.893** | 16.456 | 14.677@560ms |
| librispeech test.clean | WER | 3.042 | **2.210** | 3.353@560ms |
| librispeech test.other | WER | 6.808 | **5.552** | 7.140@560ms |

The card claims no repetition loops and no dropped trailing words, which is the
failure mode VibeVoice documents a recovery test for. Chinese is where it wins
decisively; on English it loses to a slightly smaller Voxtral model.

## What to do with this

Do **not** implement `_transcribe` yet. It would be 8 GB of remote code for a
model that cannot transcribe Persian and cannot prove it emits timestamps.

Instead, two cheap things first:

1. Ask upstream, or read their repo, the two questions that gate everything:
   do they emit timestamps, and is there any fa in the training data.
2. If the answers are no and no, the honest outcome is that Audio8 is a
   *streaming architecture* worth borrowing — the rolling-KV-cache idea and the
   semantic VAD heads — not a model to ship. That is still a win, because our
   chunk-and-stitch path is the thing we most want to stop needing.

`StreamingSession` stays in `backends/audio8.py` regardless: it is the correct
integration point if any engine ever gains true streaming, and it is
backend-agnostic.