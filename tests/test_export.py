"""Exporters: subtitles, timestamps, and every declared format."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from lecturetron.config import ExportConfig
from lecturetron.errors import ExportError
from lecturetron.export import ExportContext, build_cues, export, format_timestamp, write_all
from lecturetron.types import Segment, Word


def _ctx() -> ExportContext:
    return ExportContext(
        project_name="lecture",
        title="جلسه اول",
        language="fa",
        model="echo",
        duration=120.0,
    )


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.0, "00:00:00,000"),
        (1.5, "00:00:01,500"),
        (61.25, "00:01:01,250"),
        (3661.001, "01:01:01,001"),
        (-5.0, "00:00:00,000"),
    ],
)
def test_format_timestamp(seconds: float, expected: str) -> None:
    assert format_timestamp(seconds) == expected


def test_format_timestamp_vtt_separator() -> None:
    assert format_timestamp(2.5, separator=".") == "00:00:02.500"


def test_format_timestamp_rejects_garbage() -> None:
    with pytest.raises(ExportError):
        format_timestamp("nope")  # type: ignore[arg-type]


def test_cues_respect_line_limits(fake_segments) -> None:
    cfg = ExportConfig(max_chars_per_line=20, max_lines_per_caption=2)
    segments = fake_segments(count=8, step=3.0)
    cues = build_cues(segments, cfg)
    assert cues
    for cue in cues:
        assert len(cue.lines) <= 2
        for line in cue.lines:
            assert len(line) <= 60
        assert cue.end > cue.start


def test_cue_duration_has_a_floor(fake_segments) -> None:
    cfg = ExportConfig(min_caption_duration_s=1.0)
    segments = fake_segments(count=1, step=0.2)
    cues = build_cues(segments, cfg)
    assert cues[0].end - cues[0].start >= 1.0


def test_all_formats_are_written(tmp_path: Path, fake_segments) -> None:
    segments = fake_segments(count=6, step=4.0)
    paths = write_all(segments, tmp_path, _ctx(), ["txt", "srt", "vtt", "md", "json", "csv"])
    names = {p.name for p in paths}
    assert names == {
        "lecture.txt",
        "lecture.srt",
        "lecture.vtt",
        "lecture.md",
        "lecture.json",
        "lecture.csv",
    }
    for path in paths:
        assert path.is_file() and path.stat().st_size > 0


def test_json_export_keeps_word_timings(tmp_path: Path, fake_segments) -> None:
    segments = fake_segments(count=3)
    (path,) = export(segments, tmp_path, ["json"], _ctx())
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["meta"]["title"] == "جلسه اول"
    assert len(payload["segments"]) == 3
    assert payload["segments"][0]["words"]
    assert payload["segments"][0]["words"][0]["word"] == "سلام"


def test_srt_is_well_formed(tmp_path: Path, fake_segments) -> None:
    segments = fake_segments(count=5, step=3.0)
    (path,) = export(segments, tmp_path, ["srt"], _ctx())
    text = path.read_text(encoding="utf-8")
    blocks = [b for b in text.strip().split("\n\n") if b.strip()]
    assert blocks
    for i, block in enumerate(blocks, start=1):
        lines = block.splitlines()
        assert lines[0] == str(i)
        assert "-->" in lines[1]
        assert lines[1].count(":") >= 4


def test_vtt_starts_with_the_header(tmp_path: Path, fake_segments) -> None:
    (path,) = export(fake_segments(count=2), tmp_path, ["vtt"], _ctx())
    text = path.read_text(encoding="utf-8")
    assert text.startswith("WEBVTT")
    assert "Language: fa" in text


def test_markdown_has_minute_headings(tmp_path: Path, fake_segments) -> None:
    segments = fake_segments(count=2, step=300.0)
    (path,) = export(segments, tmp_path, ["md"], _ctx())
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# ")
    assert "### [00:00]" in text


def test_unknown_format_raises(tmp_path: Path, fake_segments) -> None:
    with pytest.raises(ExportError):
        export(fake_segments(count=1), tmp_path, ["pdf"], _ctx())


def test_persian_text_survives_the_round_trip(tmp_path: Path) -> None:
    segments = [
        Segment(
            start=0.0,
            end=2.0,
            text="این یک متن آزمایشی است",
            words=[Word(start=0.0, end=2.0, word="این یک متن آزمایشی است")],
        )
    ]
    (path,) = export(segments, tmp_path, ["txt"], _ctx())
    assert "آزمایشی" in path.read_text(encoding="utf-8")
    assert "﻿" not in path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# regressions: docs/audit-2026-10-05.txt
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (59.9996, "00:01:00,000"),  # millisecond rounding carries into seconds
        (3599.9996, "01:00:00,000"),  # ...and into minutes
        (7199.9999, "02:00:00,000"),
        (0.9996, "00:00:01,000"),
        (59.99949, "00:00:59,999"),  # one step below the carry
    ],
)
def test_millisecond_rounding_never_yields_sixty_seconds(seconds: float, expected: str) -> None:
    """H1: "00:00:60,000" is not a legal SRT/VTT timestamp."""
    assert format_timestamp(seconds) == expected


@pytest.mark.parametrize("seconds", [0.0, 1.5, 59.9996, 61.25, 3599.9996, 3661.001, 7199.9999])
def test_timestamp_fields_stay_in_range(seconds: float) -> None:
    """H1: the seconds field must never reach 60, whatever the input."""
    _hours, minutes, rest = format_timestamp(seconds)[:8].split(":")
    assert int(minutes) < 60
    assert int(rest) < 60


def test_gap_is_applied_once_and_never_inflates_a_cue() -> None:
    """M5: gap_s is the silence between cues, not extra cue duration."""
    segments = [
        Segment(
            start=float(i * 2),
            end=float(i * 2 + 1),
            text=f"w{i}",
            words=[Word(start=float(i * 2), end=float(i * 2 + 1), word=f"w{i}")],
        )
        for i in range(3)
    ]
    cues = build_cues(segments, ExportConfig(gap_s=1.5))
    assert len(cues) == 3
    for previous, cue in itertools.pairwise(cues):
        assert cue.start - previous.end == pytest.approx(1.5)
    assert cues[0].end - cues[0].start == pytest.approx(1.0)


def test_a_lone_cue_is_not_stretched_by_gap() -> None:
    """M5: the last cue has no successor, so gap_s must not extend it."""
    (cue,) = build_cues(
        [Segment(start=0.0, end=2.1, text="x", words=[Word(start=0.0, end=2.1, word="x")])],
        ExportConfig(gap_s=0.5),
    )
    assert cue.end - cue.start == pytest.approx(2.1)


def test_subtitles_keep_every_word_after_reflow(tmp_path: Path) -> None:
    """C2: reflowed segments used to caption only their first fragment's words."""
    from lecturetron.postprocess.persian import reflow_segments

    segments = [
        Segment(start=0.0, end=1.0, text="سلام", words=[Word(start=0.0, end=1.0, word="سلام")]),
        Segment(
            start=1.2,
            end=2.4,
            text="دنیا زیبا",
            words=[Word(start=1.2, end=1.8, word="دنیا"), Word(start=1.8, end=2.4, word="زیبا")],
        ),
    ]
    reflowed = reflow_segments(segments)
    (path,) = export(reflowed, tmp_path, ["srt"], _ctx())
    body = path.read_text(encoding="utf-8")
    for token in ("سلام", "دنیا", "زیبا"):
        assert token in body, f"{token} missing from the subtitle after reflow"


def test_non_finite_timestamps_are_clamped() -> None:
    """The clamp promised by the docstring also has to cover infinity.

    int(inf) raised OverflowError, which surfaced as neither ExportError nor a
    sensible stamp.
    """
    assert format_timestamp(float("inf")) == "00:00:00,000"
    assert format_timestamp(float("-inf")) == "00:00:00,000"
    assert format_timestamp(float("nan")) == "00:00:00,000"
