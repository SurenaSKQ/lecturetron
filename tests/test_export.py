"""Exporters: subtitles, timestamps, and every declared format."""

from __future__ import annotations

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
# regressions: docs/audit-2026-10-05.md
# ---------------------------------------------------------------------------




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


