"""The LLM corrector: the alignment, the block packing, and the overlap."""

from __future__ import annotations

import pytest

from lecturetron.config import LLMConfig
from lecturetron.postprocess.llm import TextCorrector, _pack, realign_segments
from lecturetron.types import Segment, Word

#: A sentence long enough to fill a block on its own.
LONG = "این یک جمله نسبتا طولانی است که برای پر کردن یک بلوک کامل نوشته شده است "


def _segment(start: float, end: float, text: str) -> Segment:
    words = text.split()
    built = []
    cursor = start
    step = (end - start) / max(1, len(words))
    for i, word in enumerate(words):
        word_end = cursor + step if i < len(words) - 1 else end
        built.append(Word(start=cursor, end=word_end, word=word))
        cursor = word_end
    return Segment(
        id=f"s{int(start)}",
        start=start,
        end=end,
        text=text,
        words=built,
    )


class _Echo:
    """A client that answers with the draft it was given."""

    def complete(
        self, messages: list[dict[str, str]], *, temperature: float = 0.0, max_tokens: int = 0
    ) -> str:
        content = messages[-1]["content"]
        marker = "متن:"
        if marker in content:
            return content.split(marker, 1)[1].strip()
        return content


def test_pack_reports_the_repeated_tail() -> None:
    segments = [
        _segment(0.0, 10.0, "یک"),
        _segment(10.0, 20.0, "دو"),
        _segment(20.0, 30.0, "سه"),
    ]
    blocks = _pack(segments, max_chars=8, overlap=1)
    assert len(blocks) == 2
    first, repeated_first = blocks[0]
    second, repeated_second = blocks[1]
    assert repeated_first == 0
    assert repeated_second == 1
    assert second[0] is first[-1]


def test_the_corrector_does_not_repeat_the_overlap_sentence() -> None:
    """H10: the overlap went with the block so the corrector had the context,
    and the corrected overlap came back with it.

    The sentence then appeared twice in the transcript.
    """
    cfg = LLMConfig()
    cfg.max_context_chars = 500
    cfg.chunk_overlap_sentences = 1
    cfg.temperature = 0.0

    segments = [
        _segment(0.0, 10.0, f"جمله اول {LONG * 3}"),
        _segment(10.0, 20.0, f"جمله دوم {LONG * 3}"),
        _segment(20.0, 30.0, f"جمله سوم {LONG * 3}"),
    ]
    corrector = TextCorrector(_Echo(), cfg)
    result = corrector.run(segments)

    texts = [s.text for s in result.segments]
    joined = " ".join(texts)
    for marker in ("جمله اول", "جمله دوم", "جمله سوم"):
        assert joined.count(marker) == 1, (marker, texts)


def test_realign_keeps_the_word_timings() -> None:
    original = [_segment(0.0, 2.0, "سلام دنیا")]
    realigned, alignment = realign_segments("سلام دنیا", original)
    assert alignment > 0.9
    assert [w.word for w in realigned[0].words] == ["سلام", "دنیا"]
    assert realigned[0].words[0].start == pytest.approx(0.0)
    assert realigned[0].words[1].start == pytest.approx(1.0)


def test_realign_does_not_match_a_short_key_on_a_prefix() -> None:
    """M18: the tolerant match compared three characters.

    A short word matched a different word that shared the prefix, and the
    wrong word lent its timing to the corrected one.
    """
    original = [_segment(0.0, 2.0, "دریا رود")]
    realigned, alignment = realign_segments("در رود", original)
    assert alignment < 0.55, alignment
    # The correction was too weak, so the original came back.
    assert [w.word for w in realigned[0].words] == ["دریا", "رود"]
