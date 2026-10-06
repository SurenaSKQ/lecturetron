# Chunking

This is the part that makes hour-long and multi-hour input tractable. Everything
here lives in `audio/plan.py` (the planner) and `transcribe/merge.py` (the stitch).

## Vocabulary

| Term | Meaning |
| --- | --- |
| **speech region** | an interval the VAD believes contains speech |
| **core** | the slice of the recording we want text for |
| **audio span** | what we actually feed the model: core padded with context |
| **plan** | the ordered list of chunks, plus a deterministic fingerprint |

## Why not fixed-length chunks

Naive `ffmpeg -f segment -segment_time 30` slicing cuts mid-word, so:

- the model has no acoustic warm-up at the start of a chunk,
- the first and last syllables are frequently wrong or dropped,
- word timestamps at boundaries are meaningless,
- duplicates or gaps appear at every seam.

LECTURETRON cuts **between words** instead, then pads.

## The algorithm

`ChunkPlanner.plan(vad, total_duration)`:

1. **Normalise regions.** Clip to `[0, duration)`, merge touching regions, drop
   anything shorter than 50 ms.
2. **Greedy packing toward the target.** Walk the speech regions in order and
   extend the current core while:
   - the silence gap to the next region is `<= max_gap_seconds` (default 6 s), and
   - growing would not exceed `max_seconds`.

   When either fails, close the core. Also close it as soon as it reaches
   `target_seconds` (default 30 s).

   `max_gap_seconds` is the "skip the pause" knob. With 6 s, a lecture's
   inter-lecture silence is dropped entirely; with 60 s, long pauses stay inside
   a chunk so the model keeps its context across a silence.
3. **Split anything over `max_seconds`** into equal pieces. `max_seconds` doubles
   as the model's per-forward window (30 s for the Whisper family), so exceeding
   it is an error, not a preference.
4. **Pad cores by `speech_pad_ms`** (default 200 ms) into any available silence,
   without overlapping neighbouring cores or exceeding the backend window.
5. **Compute the audio span.** `left_pad = min(context_before, 0.5 × previous
   core duration)`, same on the right. The audio span therefore **reaches into
   the neighbouring core** — that is the overlap the merger removes later.
6. **Fingerprint.** `digest(source_digest, planning config, backend window, boundaries)`;
   concurrency and seam-merging settings do not invalidate transcription.

### Worked example

Input: 6 speech bursts, 18 s each, starting every 20 s (2 s gaps),
`target_seconds=20`, `max_seconds=30`, `context_before/after=3`,
`speech_pad_ms=200`.

```
core          0.0-18.2 | 19.8-38.2 | 39.8-58.2 | 59.8-78.2 | 79.8-98.2 | 99.8-118.2
audio span    0.0-21.2 | 16.8-41.2 | 36.8-61.2 | 56.8-81.2 | 76.8-101.2| 96.8-118.2
                    ^^^ overlap                                 ^^^^^^^^^^ overlap
```

The middle 1.6 s of each gap is not in a core. Each chunk still gets 3 s of
the previous chunk's tail so it knows how the sentence ended.

## Merging

`merge_chunk_results(results, plan)`:

1. **Clip** every segment to `core ± tolerance` (tolerance defaults to 0.35 s so a
   word straddling the boundary is not lost).
2. **Rebase** — segment times are shifted from chunk-local to project time.
3. **Sort** by midpoint within each chunk.
4. **De-duplicate the seam** — compare the tail of what we have so far against the
   head of the new chunk using a normalised suffix/prefix match (lowercase,
   Persian letter unification, ZWNJ and punctuation removed). If repeated words
   permit several matching lengths, choose the closest timestamp alignment. For
   untimed utterances, approximate word boundaries while matching but keep their
   subtitle timings marked as estimated. Drop up to `overlap_dedup_tokens` words.
5. **Blend** — if the left side ends in `، ; : -`, join the two segments so a
   sentence split by the boundary reads as one sentence.
6. **Renumber** ids in timeline order.

The de-dup is guarded: if any matched timestamps disagree by more than five
times the clip tolerance (1.75 s by default), that alignment is rejected.
Better a repeated word than missing text.

## Tuning

| Symptom | Setting |
| --- | --- |
| Words cut at boundaries, first words of chunks wrong | raise `context_before/after` to 3–4 |
| Chunks too slow (speed < 1× realtime) | lower `target_seconds` to 15–20, or `beam_size=1` |
| OOM on the GPU | lower `max_seconds` to 25–30, `batch_size=1`, quantise |
| Duplicated phrases at seams | lower `overlap_dedup_tokens`, raise `context_*` |
| Missing text in pauses | raise `max_gap_seconds` |
| CPU-only, want throughput | `parallel_chunks=2..4` with a small model |
| VAD skipping quiet speech | `chunking.vad.backend="silero"`, lower `threshold` |

## Choosing chunk length

The Whisper family is trained on 30 s windows and its `max_audio_seconds` is 30.
`max_seconds` should stay at or below 30 for those models. Larger values only help
engines that genuinely accept longer audio (the catalog records
`requirements.max_audio_seconds`, and backends validate it).

`target_seconds` below `max_seconds` is the useful knob: it trades context
continuity against per-chunk overhead.

## Inspecting a plan

```bash
lecturetron plan my-lecture --chunk-seconds 25
lecturetron run my-lecture --plan
```

Both print the core, the audio span, the padding and the plan fingerprint, with no
model loaded. `lecturetron plan` is the fastest way to sanity-check VAD behaviour
on a particular recording before spending GPU time.
