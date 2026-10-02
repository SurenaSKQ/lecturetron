# Edge0 Audio8-ASR-Infinite

**State: skeleton, but the streaming contract is already written.**

`src/lecturetron/backends/audio8.py` contains:

- `Audio8Backend` — registered, resolves the device, wires OOM retry.
- `StreamingSession` — a working push/pull streaming implementation built on top
  of the offline path. It accumulates blocks, re-transcribes a window with a
  small overlap, keeps only segments past the confirmed frontier, and trims the
  buffer. Correct output today with any backend; designed to be replaced by a
  real streaming call once the API is known.

## Why this engine could matter most

The project goal is *hours* of audio. Every other engine here is windowed at
~30 s, which forces chunking plus context padding plus seam de-duplication. A
genuine long-form streaming ASR with cross-window memory would let LECTURETRON
push audio in and get one coherent transcript without seams. If Audio8 does that,
it becomes the primary path and the chunk planner is bypassed for it.

## Questions to answer

1. **Repo id / package and license.**
2. **Streaming API.** How is audio pushed?
   - callback / generator / session object?
   - frame size expected?
   - what does each call return — partial hypotheses, finalised segments, both?
3. **"Infinite".** What does it actually mean?
   - unbounded context? a sliding window? block-wise decoding with carry-over?
   - if there is carry-over, how much state is kept, and is it resumable?
4. **Finalisation.** Is there an explicit end-of-stream call?
5. **Audio format.** Raw 16 kHz mono float32 (Whisper-style), or its own feature
   extraction? If the latter, the streaming session must call it per block.
6. **Timestamps.** Word level? Timestamps relative to the stream start or to the
   block? **Block-relative timestamps need re-basing**, and the session must
   accumulate that offset.
7. **Speaker labels.**
8. **Persian support / training data.**
9. **VRAM.** Does context length drive memory? `min_vram_gb=3.0` is a guess.
10. **Quantisation.** Does it work with int8/4-bit on a 4 GB card?

## Wiring it in

The integration point is `PipelineRunner.transcribe`. Add a branch like:

```python
if backend.capabilities.streaming:
    return self._transcribe_streaming(plan, store, backend)
```

where `_transcribe_streaming` opens `backend.stream(sample_rate=store.sample_rate,
block_seconds=...)`, iterates `store.iter_blocks(...)`, pushes each block, and
collects `StreamingSession.push(...)` output. Chunk results still need to be
checkpointed for resumability — either write one row per block with the block
index as `chunk_id`, or accept that a streaming run is not resumable and say so
in the README.

Decide that deliberately: resumability is a headline feature, so a streaming path
that cannot resume needs to be opt-in, not the default.