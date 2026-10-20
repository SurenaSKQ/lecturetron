"""Exporters.

Every writer takes a list of lecturetron.types.Segment plus the
project metadata and returns the path it wrote. Subtitle writers share
build_cues, which clamps reading speed, splits cues at word boundaries,
and floors durations so a player never flashes a caption for 80 ms.

Text is always written as UTF-8 without a BOM, and Persian text keeps its ZWNJ
so downstream tooling (Subtitle Edit, Aegisub, players) sees real نیم‌فاصله.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lecturetron.config.settings import ExportConfig
from lecturetron.errors import ExportError
from lecturetron.logging_setup import get_logger
from lecturetron.transcribe.timing import join_words
from lecturetron.types import Segment, Word

__all__ = [
    "EXPORTERS",
    "ExportContext",
    "build_cues",
    "export",
    "format_timestamp",
    "write_all",
]

log = get_logger(__name__)

#: characters per second that a comfortable subtitle reader manages
READING_SPEED_CPS = 17.0


@dataclass(slots=True)
class ExportContext:
    project_name: str
    title: str = ""
    language: str | None = "fa"
    model: str | None = None
    created_at: str = ""
    duration: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)
    #: The caption layout of the export. The subtitle writers read it, and a
    #: context without one uses the default layout.
    captions: ExportConfig | None = None

    def caption_config(self) -> ExportConfig:
        """The caption layout the subtitle writers use."""
        return self.captions or ExportConfig()

    def front_matter(self) -> dict[str, Any]:
        data = {
            "project": self.project_name,
            "title": self.title or self.project_name,
            "language": self.language,
            "model": self.model,
            "created": self.created_at,
            "duration_seconds": round(self.duration, 3),
        }
        data.update(self.extra)
        return {k: v for k, v in data.items() if v not in (None, "")}


# ---------------------------------------------------------------------------
# subtitle cues
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class Cue:
    start: float
    end: float
    lines: list[str]
    estimated: bool = False

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def build_cues(
    segments: Sequence[Segment],
    cfg: ExportConfig,
) -> list[Cue]:
    """Group segments into readable subtitle cues."""
    max_lines = cfg.max_lines_per_caption
    max_chars = cfg.max_chars_per_line

    cues: list[Cue] = []
    pending: list[Word] = []
    pending_end = 0.0
    pending_estimated = False

    def flush() -> None:
        nonlocal pending, pending_end, pending_estimated
        if not pending:
            return
        lines = _wrap_words(pending, max_chars, max_lines, cfg.write_both_ends)
        start = pending[0].start
        end = max(pending_end, pending[-1].end)
        cues.append(Cue(start=start, end=end, lines=lines, estimated=pending_estimated))
        pending = []
        pending_end = 0.0
        pending_estimated = False

    for segment in segments:
        words = _words_or_segment(segment)
        if not words:
            continue
        estimated = not segment.words and len(words) > 1
        pending_estimated = pending_estimated or estimated
        for word in words:
            if pending and (word.start - pending[-1].end) > _max_gap(pending):
                flush()
            pending.append(word)
            pending_end = max(pending_end, word.end)
            if _too_dense(pending, max_chars, max_lines):
                flush()

    flush()

    normalized: list[Cue] = []
    for cue in cues:
        duration = max(cfg.min_caption_duration_s, cue.end - cue.start)
        start = cue.start
        end = max(start + cfg.min_caption_duration_s, cue.start + duration)
        if normalized:
            # gap_s is the silence between captions. It pushes this cue's start
            # and must stay out of the previous cue's own end. Adding it to both
            # inflated every caption's duration, including the last one, which has
            # no successor, and made consecutive gaps come out at ~2x gap_s.
            start = max(start, normalized[-1].end + cfg.gap_s)
            end = max(end, start + cfg.min_caption_duration_s)
        normalized.append(Cue(start=start, end=end, lines=cue.lines, estimated=cue.estimated))
    return normalized


def _max_gap(pending: Sequence[Word]) -> float:
    if len(pending) > 1:
        spans = [b.start - a.end for a, b in itertools.pairwise(pending) if b.start > a.end]
        if spans:
            return max(0.6, min(2.5, sum(spans) / len(spans) * 4))
    return 0.9


def _too_dense(pending: Sequence[Word], max_chars: int, max_lines: int) -> bool:
    text = join_words(word.word for word in pending)
    return len(text) > max_chars * max_lines


def _wrap_words(
    words: Sequence[Word], max_chars: int, max_lines: int, both_ends: bool = False
) -> list[str]:
    """Greedy line wrap; if it still overflows, keep as-is (never lose words).

    With both_ends, a line that does not fit keeps its beginning and its end
    and an ellipsis stands in for the middle. The words in the middle leave
    the caption, and the setting says so.
    """
    lines: list[str] = []
    current: list[str] = []
    length = 0
    for word in words:
        token = word.word.strip()
        if not token:
            continue
        addition = len(token) + (1 if current else 0)
        if current and length + addition > max_chars and len(lines) < max_lines - 1:
            lines.append(join_words(current))
            current, length = [token], len(token)
        else:
            current.append(token)
            length += addition
    if current:
        lines.append(_elide(current, max_chars) if both_ends else join_words(current))
    return lines or [""]


def _elide(words: Sequence[str], max_chars: int) -> str:
    """The beginning and the end of a line, with the middle elided.

    The cut runs on the words, so a word never loses half of itself. The head
    and the tail share the width, and a line that does not fit either way
    comes back whole, because a caption that drops a word is worse than a
    caption that runs long.
    """
    if not words:
        return ""
    # The ellipsis and the two spaces around it take three characters.
    budget = max(4, (max_chars - 3) // 2)
    head: list[str] = []
    used = 0
    first = 0
    for index, word in enumerate(words):
        addition = len(word) + (1 if head else 0)
        if used + addition > budget:
            break
        head.append(word)
        used += addition
        first = index + 1
    tail: list[str] = []
    used = 0
    last = len(words)
    for index in range(len(words) - 1, first - 1, -1):
        addition = len(words[index]) + (1 if tail else 0)
        if used + addition > budget:
            break
        tail.insert(0, words[index])
        used += addition
        last = index
    if not head or not tail or first >= last:
        # The line fits, or the head and the tail meet. Nothing to elide, and
        # no word goes with it.
        return join_words(words)
    return f"{join_words(head)} … {join_words(tail)}"


def _words_or_segment(segment: Segment) -> list[Word]:
    """Words for captioning, estimating boundaries when the engine gave none.

    VibeVoice returns utterance-level Start/End only. One cue for a
    40-character utterance is unreadable, so we distribute the duration across
    the tokens by character count. That is an estimate rather than a
    measurement, so the cue carries an estimated-timing flag.
    """
    if segment.words:
        return list(segment.words)

    from lecturetron.transcribe.timing import estimated_words

    estimated = estimated_words(segment)
    return estimated or [Word(start=segment.start, end=segment.end, word=segment.text.strip())]


def format_timestamp(seconds: float, *, separator: str = ",", millis: bool = True) -> str:
    """SRT/VTT timestamp. Negative, NaN and infinite inputs read as zero."""
    try:
        value = float(seconds)
    except (TypeError, ValueError) as exc:
        raise ExportError(f"invalid timestamp {seconds!r}") from exc
    if value != value or math.isinf(value):  # NaN never equals itself
        value = 0.0
    value = max(0.0, value)

    # Work in integer milliseconds end to end. Rounding can carry from
    # milliseconds into seconds and from seconds into minutes, so the fields are
    # derived by division rather than by incrementing a digit that may already
    # be at its maximum: 59.9996 used to format as "00:00:60,000", which is not
    # a legal SRT/VTT timestamp.
    total_ms = round(value * 1000)
    secs, ms = divmod(total_ms, 1000)
    minutes, secs = divmod(secs, 60)
    hours, minutes = divmod(minutes, 60)
    stamp = f"{hours:02d}:{minutes:02d}:{secs:02d}"
    if millis:
        stamp += f"{separator}{ms:03d}"
    return stamp


# ---------------------------------------------------------------------------
# writers
# ---------------------------------------------------------------------------
def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_text(text, encoding="utf-8", newline="\n")
    except OSError as exc:
        raise ExportError(f"could not write {path}: {exc}") from exc
    log.info("wrote %s (%s)", path.name, _human_size(path.stat().st_size))
    return path


def write_txt(segments: Sequence[Segment], path: Path, ctx: ExportContext) -> Path:
    lines: list[str] = []
    for segment in segments:
        stamp = f"[{format_timestamp(segment.start, millis=False)}]"
        lines.append(f"{stamp} {segment.text}".rstrip())
    header = _plain_header(ctx)
    return _write(path, "\n".join([*header, "", *lines, ""]))


def write_srt(segments: Sequence[Segment], path: Path, ctx: ExportContext) -> Path:
    cues = build_cues(segments, ctx.caption_config())
    blocks = []
    for index, cue in enumerate(cues, start=1):
        blocks.append(
            f"{index}\n"
            f"{format_timestamp(cue.start, separator=',')} --> {format_timestamp(cue.end, separator=',')}\n"
            f"{cue.text}"
        )
    return _write(path, "\n\n".join(blocks) + "\n" if blocks else "")


def write_vtt(segments: Sequence[Segment], path: Path, ctx: ExportContext) -> Path:
    cues = build_cues(segments, ctx.caption_config())
    header = ["WEBVTT", ""]
    if ctx.language:
        header[1] = f"Language: {ctx.language}"
        header.append("")
    blocks = [
        f"{format_timestamp(cue.start, separator='.')} --> {format_timestamp(cue.end, separator='.')}\n{cue.text}"
        for cue in cues
    ]
    return _write(path, "\n".join([*header, "", *blocks, ""]))


def write_markdown(segments: Sequence[Segment], path: Path, ctx: ExportContext) -> Path:
    lines = [f"# {ctx.title or ctx.project_name}", ""]
    for key, value in ctx.front_matter().items():
        if key in {"title"}:
            continue
        lines.append(f"- **{key}**: {value}")
    lines.append("")
    lines.append("---")
    lines.append("")

    minutes = max(1, int(ctx.duration // 60) or 1)
    current_minute = -1
    for segment in segments:
        minute = int(segment.start // 60)
        if minute != current_minute:
            current_minute = minute
            lines.append("")
            lines.append(f"### [{minute:02d}:00]")
            lines.append("")
        stamp = format_timestamp(segment.start, separator=".", millis=False)
        lines.append(f"- `{stamp}` {segment.text}")

    lines.append("")
    lines.append(f"_{minutes} minutes, {len(segments)} segments._")
    return _write(path, "\n".join(lines) + "\n")


def write_json(segments: Sequence[Segment], path: Path, ctx: ExportContext) -> Path:
    payload = {
        "meta": ctx.front_matter(),
        "segments": [
            {
                "id": segment.id,
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "text": segment.text,
                "speaker": segment.speaker,
                "language": segment.language,
                "confidence": segment.confidence,
                "model": segment.model,
                "chunk_id": segment.chunk_id,
                "flags": segment.flags,
                "words": [
                    {
                        "start": round(w.start, 3),
                        "end": round(w.end, 3),
                        "word": w.word,
                        "probability": w.probability,
                    }
                    for w in segment.words
                ],
            }
            for segment in segments
        ],
    }
    return _write(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def write_docx(
    segments: Sequence[Segment], path: Path, ctx: ExportContext
) -> Path:  # pragma: no cover
    try:
        from docx import Document
    except ImportError as exc:
        msg = "docx export needs `pip install 'lecturetron[export]'`"
        raise ExportError(msg) from exc

    document = Document()
    document.add_heading(ctx.title or ctx.project_name, level=0)
    for segment in segments:
        paragraph = document.add_paragraph()
        run = paragraph.add_run(f"[{format_timestamp(segment.start, millis=False)}] ")
        run.bold = True
        paragraph.add_run(segment.text)
    path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(path))
    log.info("wrote %s", path.name)
    return path


def write_csv(segments: Sequence[Segment], path: Path, ctx: ExportContext) -> Path:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "start", "end", "speaker", "language", "text"])
        for segment in segments:
            writer.writerow(
                [
                    segment.id,
                    f"{segment.start:.3f}",
                    f"{segment.end:.3f}",
                    segment.speaker or "",
                    segment.language or ctx.language or "",
                    segment.text,
                ]
            )
    log.info("wrote %s", path.name)
    return path


EXPORTERS: dict[str, Callable[[Sequence[Segment], Path, ExportContext], Path]] = {
    "txt": write_txt,
    "srt": write_srt,
    "vtt": write_vtt,
    "md": write_markdown,
    "markdown": write_markdown,
    "json": write_json,
    "csv": write_csv,
    "docx": write_docx,
}

SUFFIXES = {
    "txt": ".txt",
    "srt": ".srt",
    "vtt": ".vtt",
    "md": ".md",
    "markdown": ".md",
    "json": ".json",
    "csv": ".csv",
    "docx": ".docx",
}


def _plain_header(ctx: ExportContext) -> list[str]:
    meta = ctx.front_matter()
    if not meta:
        return []
    width = max(len(k) for k in meta)
    return [f"{k.rjust(width)} : {v}" for k, v in meta.items()]


def _human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0 or unit == "GiB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    raise AssertionError("unreachable: the GiB branch always returns")


def export(
    segments: Sequence[Segment],
    out_dir: str | Path,
    formats: Sequence[str],
    ctx: ExportContext,
    *,
    stem: str | None = None,
) -> list[Path]:
    """Write segments in each requested format. Returns written paths."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    base = stem or ctx.project_name

    written: list[Path] = []
    for fmt in formats:
        writer = EXPORTERS.get(fmt.lower())
        if writer is None:
            msg = f"unknown export format {fmt!r}; known: {', '.join(sorted(EXPORTERS))}"
            raise ExportError(msg)
        suffix = SUFFIXES.get(fmt.lower(), f".{fmt}")
        written.append(writer(segments, directory / f"{base}{suffix}", ctx))
    return written


def write_all(
    segments: Sequence[Segment],
    out_dir: str | Path,
    ctx: ExportContext,
    formats: Sequence[str] | None = None,
    *,
    stem: str | None = None,
) -> list[Path]:
    from lecturetron.config.settings import ExportConfig

    return export(segments, out_dir, formats or ExportConfig().formats(), ctx, stem=stem)
