"""Chunk merging: stitch per-chunk transcripts back into one timeline.

Chunks overlap by design (context_before / context_after), so naive
concatenation duplicates words at every boundary. The merger:

1. rebases each chunk's timestamps onto the project timeline,
2. drops segments that fall inside the context padding of their own chunk, since
   we keep text for the core region only, with a short tolerance so a word
   straddling the boundary survives,
3. de-duplicates the seam with a normalised longest-common-affix match,
4. re-flows words into readable sentences, grouping by pause length.

Matching runs on a comparison key: lowercase, Arabic/Persian letters unified,
diacritics and punctuation dropped. The key absorbs the ZWNJ and digit
differences that models produce between two passes over the same audio.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from lecturetron.logging_setup import get_logger
from lecturetron.transcribe.timing import estimated_words
from lecturetron.types import PlannedChunk, Segment, TimeSpan, Word

__all__ = [
    "MergeReport",
    "compare_key",
    "merge_chunk_results",
    "reassign_ids",
    "segments_from_words",
]

log = get_logger(__name__)

_ZWNJ = "\u200c"
_TATWEEL = "\u0640"
_COMBINING = re.compile(r"[\u064b-\u0652\u0670\u0653-\u0655\u0640]")
_PUNCT = re.compile(r"[^\w\u200c]+", re.UNICODE)
_WS = re.compile(r"\s+")
_LETTER_EQUIV = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ئ": "ی",
        "ك": "ک",
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ة": "ه",
        "ۀ": "ه",
        "ؤ": "و",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
    }
)


def compare_key(text: str) -> str:
    """Normalise text for seam matching (Persian/Arabic aware).

    The ZWNJ, the space and nothing at all are the same to the key. The two
    chunks of a seam transcribe the same audio on their own, and one of them
    put a ZWNJ where the other put a space or nothing. The words are the
    same, and the key has to say so, or the overlap is not found and the word
    sits in the transcript twice.
    """
    out = unicodedata.normalize("NFKC", text).translate(_LETTER_EQUIV)
    out = out.replace(_ZWNJ, "").replace(_TATWEEL, "")
    out = _COMBINING.sub("", out)
    out = _PUNCT.sub(" ", out.lower())
    return _WS.sub("", out)


# ---------------------------------------------------------------------------
# word level helpers
# ---------------------------------------------------------------------------
def _words_of(segment: Segment) -> list[Word]:
    if segment.words:
        return list(segment.words)
    return estimated_words(segment) or [
        Word(start=segment.start, end=segment.end, word=segment.text.strip())
    ]


def _with_words(segment: Segment, words: Sequence[Word]) -> Segment:
    text = " ".join(w.word for w in words).strip()
    if not text:
        return segment.model_copy(update={"text": "", "words": []})
    start = words[0].start
    end = words[-1].end
    return segment.model_copy(
        update={
            "text": text,
            "start": start,
            "end": end,
            # Estimated boundaries let us trim untimed text, but JSON and
            # subtitles read them as measured word timestamps.
            "words": list(words) if segment.words else [],
        }
    )


@dataclass(slots=True)
class MergeReport:
    chunks: int = 0
    segments_in: int = 0
    segments_out: int = 0
    words_in: int = 0
    words_out: int = 0
    dropped_padding: int = 0
    dropped_duplicates: int = 0
    dropped_empty: int = 0

    def summary(self) -> str:
        return (
            f"{self.chunks} chunks -> {self.segments_out} segments, "
            f"{self.words_in} -> {self.words_out} words "
            f"(padding -{self.dropped_padding}, seam -{self.dropped_duplicates}, "
            f"empty -{self.dropped_empty})"
        )


# ---------------------------------------------------------------------------
# padding clip
# ---------------------------------------------------------------------------
def _clip_to_core(segment: Segment, chunk: PlannedChunk, tolerance: float) -> Segment | None:
    """Keep only the part of a segment that lies inside the chunk core."""
    core = chunk.core
    padded = TimeSpan(core.start - tolerance, core.end + tolerance)
    return segment.clip_to(padded)


def _midpoint_weight(segment: Segment) -> float:
    return (segment.start + segment.end) / 2.0


# ---------------------------------------------------------------------------
# seam de-duplication
# ---------------------------------------------------------------------------
def _overlap_len(
    left: Sequence[str],
    right: Sequence[str],
    left_words: Sequence[Word],
    right_words: Sequence[Word],
    *,
    budget: int,
    tolerance: float,
) -> int:
    """Temporally closest suffix/prefix match, preferring longer exact ties.

    A chunk overlap repeats the tail of the finished chunk at the head of the
    next one, so the comparison has to be suffix against prefix. Repeated words
    can make several lengths match textually, and the longest one may swallow
    distinct words. This picks the alignment whose paired timestamps agree
    closest, keeping a shorter match when timing evidence is weak.
    """
    limit = min(budget, len(left), len(right))
    best_size = 0
    best_drift = float("inf")
    window = tolerance * 5.0
    for k in range(1, limit + 1):
        if list(left[-k:]) != list(right[:k]):
            continue
        drifts = [
            abs(lword.start - rword.start)
            for lword, rword in zip(left_words[-k:], right_words[:k], strict=True)
        ]
        if any(drift > window for drift in drifts):
            continue
        drift = sum(drifts) / k
        if drift < best_drift - 1e-6 or (abs(drift - best_drift) <= 1e-6 and k > best_size):
            best_size, best_drift = k, drift
    return best_size


def _keyed(words: Sequence[Word]) -> tuple[list[str], list[Word]]:
    """Normalised keys and their words, index-aligned, blank keys dropped."""
    pairs = [(compare_key(w.word), w) for w in words]
    kept = [(key, word) for key, word in pairs if key]
    return [key for key, _ in kept], [word for _, word in kept]


def _keyed_positions(words: Sequence[Word]) -> tuple[list[str], list[int]]:
    """The comparison keys of the words that carry one, and where they sit.

    A word without a key, a punctuation mark of its own, takes no part in a
    match. The position is what tells the drop loop where the matched run
    ends, so the words between the matched ones go with them.
    """
    keys: list[str] = []
    positions: list[int] = []
    for index, word in enumerate(words):
        key = compare_key(word.word)
        if key:
            keys.append(key)
            positions.append(index)
    return keys, positions


def _dedupe_seam(
    left: list[Segment],
    right: list[Segment],
    *,
    budget: int,
    tolerance: float = 1.0,
) -> tuple[list[Segment], int]:
    """Remove from right any leading words that repeat the tail of left."""
    if budget <= 0 or not left or not right:
        return right, 0

    tail_words: list[Word] = []
    for segment in reversed(left):
        tail_words = _words_of(segment)
        if tail_words:
            break
    head_words: list[Word] = []
    for segment in right:
        head_words = _words_of(segment)
        if head_words:
            break
    if not tail_words or not head_words:
        return right, 0

    lk, left_keyed = _keyed(tail_words)
    hk, right_positions = _keyed_positions(head_words)
    right_keyed = [head_words[index] for index in right_positions]
    if not lk or not hk:
        return right, 0

    overlap = _overlap_len(lk, hk, left_keyed, right_keyed, budget=budget, tolerance=tolerance)
    if overlap <= 0:
        return right, 0

    # The overlap counts the words that carry a comparison key. A token
    # without one, a punctuation mark of its own, sits between the matched
    # words and goes with them, so the drop counts the raw words and stops
    # at the last word of the matched run. Counting the raw words against
    # the overlap instead dropped the wrong ones and left the word that had
    # matched in the transcript twice.
    target = right_positions[overlap - 1] + 1
    consumed = 0
    out = list(right)
    while out and consumed < target:
        words = _words_of(out[0])
        if not words:
            out.pop(0)
            continue
        drop = min(len(words), target - consumed)
        consumed += drop
        if drop >= len(words):
            out.pop(0)
        else:
            out[0] = _with_words(out[0], words[drop:])
            break
    return out, consumed


# ---------------------------------------------------------------------------
# seam blending
# ---------------------------------------------------------------------------
def _blend_seam(left: list[Segment], right: list[Segment]) -> tuple[list[Segment], list[Segment]]:
    """Join a sentence that the chunk boundary split.

    Returns the two sides separately so the caller can still extend left with
    whatever remains of right.
    """
    if not left or not right:
        return left, right
    last, first = left[-1], right[0]
    if bool(last.words) != bool(first.words):
        # Joining timed and untimed segments would leave text and words out of
        # sync, or mislabel estimated timings as measured ones.
        return left, right
    if last.text.strip()[-1:] in {"،", ",", "؛", ";", ":", "-", "–", "—"}:
        joined = last.model_copy(
            update={
                "text": f"{last.text.strip()} {first.text.strip()}",
                "end": max(last.end, first.end),
                # The first segment is dropped from the right-hand side below, so
                # its words have to travel with the text. Otherwise they sit in
                # no segment's words list and vanish from every subtitle export,
                # which captions from words. Same defect C2 fixed in
                # reflow_segments' merge path.
                "words": [*last.words, *first.words],
            }
        )
        return [*left[:-1], joined], right[1:]
    return left, right


# ---------------------------------------------------------------------------
# public entry points
# ---------------------------------------------------------------------------
def merge_chunk_results(
    results: Mapping[str, Sequence[Segment]],
    plan: Iterable[PlannedChunk],
    *,
    overlap_budget: int = 24,
    tolerance: float = 0.35,
    blend_seams: bool = True,
) -> tuple[list[Segment], MergeReport]:
    """Merge per-chunk segment lists into a single ordered transcript."""
    report = MergeReport()
    chunks = list(plan)
    merged: list[Segment] = []
    previous_chunk: PlannedChunk | None = None

    for chunk in chunks:
        segments = list(results.get(chunk.id, []))
        report.chunks += 1
        report.segments_in += len(segments)
        report.words_in += sum(len(_words_of(s)) for s in segments)

        kept: list[Segment] = []
        for segment in segments:
            clipped = _clip_to_core(segment, chunk, tolerance)
            if clipped is None:
                report.dropped_padding += 1
                continue
            if clipped.is_empty:
                report.dropped_empty += 1
                continue
            kept.append(clipped)

        kept.sort(key=_midpoint_weight)
        if not kept:
            continue

        if merged and previous_chunk is not None:
            overlap_context = chunk.core.start - previous_chunk.core.end
            if 0.0 <= overlap_context <= chunk.overlap_before + 0.5:
                deduped, dropped = _dedupe_seam(
                    merged, kept, budget=overlap_budget, tolerance=tolerance
                )
                report.dropped_duplicates += dropped
                kept = deduped
                if blend_seams:
                    merged, kept = _blend_seam(merged, kept)

        merged.extend(kept)
        previous_chunk = chunk

    merged.sort(key=lambda s: (s.start, s.end))
    report.segments_out = len(merged)
    report.words_out = sum(len(_words_of(s)) for s in merged)
    log.debug("merge: %s", report.summary())
    return merged, report


def segments_from_words(words: Sequence[Word], *, max_gap: float = 0.8) -> list[Segment]:
    """Group words into segments by pause length. Used when a model returns only words."""
    if not words:
        return []
    grouped: list[list[Word]] = [[words[0]]]
    for word in words[1:]:
        if word.start - grouped[-1][-1].end > max_gap:
            grouped.append([word])
        else:
            grouped[-1].append(word)

    return [
        Segment(
            start=group[0].start,
            end=group[-1].end,
            text=" ".join(w.word for w in group).strip(),
            words=list(group),
        )
        for group in grouped
        if group
    ]


def reassign_ids(segments: Sequence[Segment], *, prefix: str = "s") -> list[Segment]:
    """Number segments in timeline order; exporters rely on contiguous ids."""
    out: list[Segment] = []
    for i, segment in enumerate(segments, start=1):
        out.append(segment.model_copy(update={"id": f"{prefix}{i:05d}"}))
    return out
