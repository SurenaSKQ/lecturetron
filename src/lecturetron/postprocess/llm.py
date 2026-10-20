"""LLM post-processing: text-only corrector and multimodal corrector.

The client speaks the OpenAI chat-completions wire format, so it works unchanged
against llama.cpp's server, vLLM, Ollama's compat endpoint, LM Studio or a hosted
API. A fully local stack on a 4 GB machine needs nothing else.

Two roles:

  corrector     text in, better text out. Fixes Persian orthography, restores
                punctuation, removes disfluencies, enforces a glossary.
  multimodal    audio and draft text in, better text out. Hears terminology that
                a text-only model cannot.

Both preserve word timestamps: LECTURETRON re-aligns the corrected text to the
original word timings by token matching, and refuses the correction when the
alignment confidence is too low, because an unchanged transcript beats corrupted
subtitles.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from lecturetron.config.settings import LLMConfig, PostprocessConfig
from lecturetron.logging_setup import get_logger
from lecturetron.transcribe.merge import compare_key
from lecturetron.transcribe.timing import words_to_text
from lecturetron.types import Segment, Word

__all__ = [
    "GLOSSARY_PROMPT",
    "CorrectionResult",
    "LLMClient",
    "MultimodalCorrector",
    "OpenAICompatClient",
    "TextCorrector",
    "realign_segments",
]

log = get_logger(__name__)

#: How many characters of a word the tolerant match compares. A shorter stem
#: matched a different word that shared it, and the wrong word then lent its
#: timing to the corrected one.
_STEM_LENGTH = 4


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------
GLOSSARY_PROMPT = """شما یک ویراستار حرفه‌ای متن فارسی هستید.

وظیفه شما اصلاح متن پیاده‌نویسی گفتاری یک سخنرانی دانشگاهی است.

قواعد:
- متن را به فارسی معیار و روان تبدیل کنید.
- نیم‌فاصله‌ها را درست کنید (می‌رود، نمی‌دانم، بازه‌ی زمانی).
- املای اعداد و علائم نگارشی را یکدست کنید.
- تکرارهای بی‌معنا و کلمات پرکننده را حذف کنید.
- اصطلاحات تخصصی، نام‌های خاص و اعداد را تغییر ندهید.
- هرگز معنا را تغییر ندهید و چیزی از خود اضافه نکنید.
- اگر بخشی نامفهوم است، همان متن را با «...» مشخص کنید.

{glossary}

متن:
{text}
"""

_TEXT_ONLY_PROMPT = """You are a professional Persian (Farsi) transcript editor.
Correct this ASR draft of a university lecture.

Rules:
- Fix Persian orthography, including ZWNJ (نیم‌فاصله): می‌رود, نمی‌دانم, بازه‌ی.
- Use Persian digits (۰-۹) and unify punctuation.
- Remove filler words and non-meaningful repetition.
- Do NOT change meaning, numbers, names or technical terms.
- Do NOT add anything that was not said.
- Output only the corrected text, no commentary, no quotes.

Terminology glossary:
{glossary}

Draft:
{text}
"""


# ---------------------------------------------------------------------------
# client
# ---------------------------------------------------------------------------
class LLMClient(Protocol):
    """Minimal chat interface, so any transport can be plugged in."""

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> str: ...


@dataclass(slots=True)
class OpenAICompatClient:
    """Chat-completions client for any OpenAI-compatible endpoint."""

    cfg: LLMConfig
    timeout_s: float = 120.0

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.cfg.api_key_env, "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> str:
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - optional extra
            msg = "LLM post-processing needs `pip install 'lecturetron[llm]'`"
            raise RuntimeError(msg) from exc

        if not self.cfg.model:
            msg = "llm.model is not configured; run `lecturetron config set llm.model ...`"
            raise RuntimeError(msg)

        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": list(messages),
            "temperature": temperature,
            "stream": False,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens

        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        last_error: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    response = client.post(url, json=payload, headers=self._headers())
                response.raise_for_status()
                data = response.json()
                return _first_choice(data)
            except Exception as exc:
                last_error = exc
                if attempt < self.cfg.max_retries:
                    log.warning("LLM request failed (%s); retrying", exc)
                    continue
                raise
        raise RuntimeError(str(last_error))


def _first_choice(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        msg = f"LLM returned no choices: {json.dumps(data)[:300]}"
        raise RuntimeError(msg)
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content)
    return str(content or "")


def _load_glossary(path: Any) -> str:
    try:
        lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    except Exception:
        return "- (none)"
    terms = [line for line in lines if line and not line.startswith("#")]
    return "\n".join(f"- {t}" for t in terms) or "- (none)"


# ---------------------------------------------------------------------------
# result
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class CorrectionResult:
    segments: list[Segment]
    applied: bool = False
    skipped_reason: str | None = None
    alignment: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# alignment
# ---------------------------------------------------------------------------
def realign_segments(
    corrected: str,
    original: Sequence[Segment],
    *,
    min_alignment: float = 0.55,
) -> tuple[list[Segment], float]:
    """Re-attach word timings to corrected text.

    Walks the corrected tokens and the original words with a two-pointer match on
    normalised keys. Words that find a match keep their timing; unmatched
    corrected words inherit the timing of the previous match. If too few tokens
    match, the whole correction is discarded.
    """
    all_original: list[Word] = [w for seg in original for w in seg.words]
    if not all_original:
        return list(original), 0.0

    orig_keys = [compare_key(w.word) for w in all_original]
    cursor = 0
    matched = 0
    timed: list[Word] = []

    for token in corrected.split():
        key = compare_key(token)
        if not key:
            continue
        found = -1
        limit = min(len(orig_keys), cursor + 24)
        for i in range(cursor, limit):
            if orig_keys[i] == key:
                found = i
                break
        if found < 0:
            # Tolerant: a Persian clitic changes the end of a word, so the
            # corrected word and the original one share a beginning. The
            # shared part has to be long enough to name one word, or a short
            # word matches a different word that shares it and the wrong word
            # then lends its timing.
            for i in range(cursor, limit):
                other = orig_keys[i]
                if not other:
                    continue
                shared = 0
                for left, right in zip(key, other, strict=False):
                    if left != right:
                        break
                    shared += 1
                if shared >= _STEM_LENGTH:
                    found = i
                    break
        if found >= 0:
            source = all_original[found]
            timed.append(
                Word(start=source.start, end=source.end, word=token, probability=source.probability)
            )
            matched += 1
            cursor = found + 1
        elif timed:
            prev = timed[-1]
            timed.append(Word(start=prev.start, end=prev.end, word=token))
        else:
            base = all_original[0]
            timed.append(Word(start=base.start, end=base.end, word=token))

    alignment = matched / max(1, len([t for t in corrected.split() if compare_key(t)]))
    if alignment < min_alignment or not timed:
        return list(original), alignment

    segments: list[Segment] = []
    current: list[Word] = []
    for word in timed:
        if current and word.start - current[-1].end > 0.9:
            segments.append(_segment_from(current, original))
            current = []
        current.append(word)
    if current:
        segments.append(_segment_from(current, original))

    for segment, template in zip(segments, _template_cycle(original), strict=False):
        segment.language = template.language
        segment.speaker = template.speaker
    return segments, alignment


def _segment_from(words: Sequence[Word], original: Sequence[Segment]) -> Segment:
    start = words[0].start
    end = max(words[-1].end, start)
    template = next((s for s in original if s.start <= start <= s.end), original[0])
    return Segment(
        start=start,
        end=end,
        text=" ".join(w.word for w in words).strip(),
        words=list(words),
        model="llm-corrector",
        language=template.language,
        speaker=template.speaker,
    )


def _template_cycle(original: Sequence[Segment]) -> Iterable[Segment]:
    for i in range(len(original) * 2):
        yield original[min(i, len(original) - 1)]


# ---------------------------------------------------------------------------
# correctors
# ---------------------------------------------------------------------------
class TextCorrector:
    """Text-only correction pass, chunked to stay inside the context window."""

    def __init__(
        self, client: LLMClient, cfg: LLMConfig, post: PostprocessConfig | None = None
    ) -> None:
        self.client = client
        self.cfg = cfg
        self.post = post or PostprocessConfig()

    def _glossary(self) -> str:
        return _load_glossary(self.cfg.glossary_path) if self.cfg.glossary_path else "- (none)"

    def _prompt_for(self, text: str) -> str:
        glossary = self._glossary()
        if any("؀" <= ch <= "ۿ" for ch in text):
            return GLOSSARY_PROMPT.format(glossary=glossary, text=text)
        return _TEXT_ONLY_PROMPT.format(glossary=glossary, text=text)

    def run(self, segments: Sequence[Segment]) -> CorrectionResult:
        if not segments:
            return CorrectionResult(segments=[], skipped_reason="empty transcript")

        blocks = _pack(segments, self.cfg.max_context_chars, self.cfg.chunk_overlap_sentences)
        corrected: list[Segment] = []
        applied_any = False
        alignments: list[float] = []

        for block, repeated in blocks:
            draft = " ".join(s.text for s in block).strip()
            if not draft:
                continue
            try:
                reply = self.client.complete(
                    [{"role": "user", "content": self._prompt_for(draft)}],
                    temperature=self.cfg.temperature,
                )
            except Exception as exc:
                log.warning("LLM correction failed: %s; keeping draft", exc)
                corrected.extend(block)
                continue

            reply = _strip_wrappers(reply)
            if not reply:
                corrected.extend(block)
                continue

            realigned, alignment = realign_segments(reply, block)
            alignments.append(alignment)
            if self.cfg.preserve_word_timestamps and alignment < 0.55:
                log.info("discarding correction with weak alignment (%.2f)", alignment)
                corrected.extend(block)
                continue
            applied_any = True
            if repeated:
                realigned = _drop_repeated(realigned, block[:repeated])
            corrected.extend(realigned)

        mean_alignment = sum(alignments) / len(alignments) if alignments else 0.0
        return CorrectionResult(
            segments=corrected,
            applied=applied_any,
            alignment=round(mean_alignment, 3),
            meta={"blocks": len(blocks), "role": "corrector"},
        )


class MultimodalCorrector:
    """Audio and draft transcript correction.

    Enabled with llm.role = "multimodal". Audio is sent base64-encoded as a WAV
    payload in the OpenAI-compatible input_audio shape, which llama.cpp, vLLM
    and several hosted providers accept for audio-capable models.
    """

    def __init__(
        self,
        client: LLMClient,
        cfg: LLMConfig,
        post: PostprocessConfig | None = None,
    ) -> None:
        self.client = client
        self.cfg = cfg
        self.post = post or PostprocessConfig()

    def run(
        self,
        segments: Sequence[Segment],
        audio_blocks: Sequence[tuple[float, bytes]],
        sample_rate: int = 16_000,
    ) -> CorrectionResult:
        if not segments or not audio_blocks:
            return CorrectionResult(segments=list(segments), skipped_reason="nothing to correct")

        applied = False
        alignments: list[float] = []
        out: list[Segment] = []

        for (block, repeated), (offset, wav_bytes) in zip(
            _pack(segments, self.cfg.max_context_chars, self.cfg.chunk_overlap_sentences),
            audio_blocks,
            strict=False,
        ):
            draft = " ".join(s.text for s in block).strip()
            if not draft:
                continue
            content: list[dict[str, Any]] = [
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": _b64(wav_bytes),
                        "format": "wav",
                    },
                }
            ]
            messages: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": (
                        "You correct Persian ASR drafts of university lectures. "
                        "Use the audio to resolve names, formulas and loanwords. "
                        "Never add content that was not spoken."
                    ),
                },
                {"role": "user", "content": content},
                {
                    "role": "user",
                    "content": (
                        "Transcript segment starting at "
                        f"{offset:.1f}s:\n{draft}\n\nCorrected text only:"
                    ),
                },
            ]
            try:
                reply = self.client.complete(messages, temperature=self.cfg.temperature)
            except Exception as exc:
                log.warning("multimodal correction failed: %s; keeping draft", exc)
                out.extend(block)
                continue

            reply = _strip_wrappers(reply)
            if not reply:
                out.extend(block)
                continue

            realigned, alignment = realign_segments(reply, block)
            alignments.append(alignment)
            if alignment < 0.55:
                out.extend(block)
                continue
            applied = True
            if repeated:
                realigned = _drop_repeated(realigned, block[:repeated])
            out.extend(realigned)

        mean_alignment = sum(alignments) / len(alignments) if alignments else 0.0
        return CorrectionResult(
            segments=out,
            applied=applied,
            alignment=round(mean_alignment, 3),
            meta={"blocks": len(audio_blocks), "role": "multimodal", "sample_rate": sample_rate},
        )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _b64(data: bytes) -> str:
    import base64

    return base64.b64encode(data).decode("ascii")


def _strip_wrappers(text: str) -> str:
    out = text.strip()
    for prefix in ("متن اصلاح‌شده:", "متن اصلاح شده:", "Corrected text:", "متن:"):
        if out.startswith(prefix):
            out = out[len(prefix) :].strip()
    if len(out) >= 2 and out[0] == out[-1] and out[0] in "\"'":
        out = out[1:-1].strip()
    return out.replace("```", "").strip()


def _pack(
    segments: Sequence[Segment], max_chars: int, overlap: int
) -> list[tuple[list[Segment], int]]:
    """Group segments into blocks under max_chars, with sentence overlap.

    The second number of a pair is the count of leading segments the previous
    block already emitted. They travel with the block so the corrector has the
    context, and they come back out so the transcript does not say the same
    sentence twice.
    """
    blocks: list[tuple[list[Segment], int]] = []
    current: list[Segment] = []
    length = 0
    repeated = 0

    for segment in segments:
        addition = len(segment.text) + 1
        if current and length + addition > max_chars:
            blocks.append((current, repeated))
            tail = current[-overlap:] if overlap else []
            current = list(tail)
            repeated = len(tail)
            length = sum(len(s.text) + 1 for s in current)
        current.append(segment)
        length += addition

    if current:
        blocks.append((current, repeated))
    return blocks


def _drop_repeated(corrected: list[Segment], tail: Sequence[Segment]) -> list[Segment]:
    """Remove the words a previous block already emitted.

    The overlap went with the block so the corrector had the context, and the
    corrected text of the overlap came back with it. The transcript keeps the
    first copy.

    The split runs over the words, because the corrector merges the overlap
    and the new text into one segment when no pause separates them. Every
    word carries the timing of the word it came from, so the words of the
    overlap are the ones that start before the new text does.
    """
    if not tail or not corrected:
        return corrected
    boundary = max(segment.end for segment in tail)
    out: list[Segment] = []
    for segment in corrected:
        words = segment.words
        if not words:
            out.append(segment)
            continue
        kept = [word for word in words if word.start >= boundary - 0.05]
        if not kept:
            continue
        if len(kept) == len(words):
            out.append(segment)
            continue
        out.append(
            segment.model_copy(
                update={
                    "words": kept,
                    "text": words_to_text(kept),
                    "start": kept[0].start,
                    "end": kept[-1].end,
                }
            )
        )
    return out


#: Roles are resolved by the runner; kept here so the mapping is in one place.
ROLE_CLASSES: dict[str, type] = {
    "corrector": TextCorrector,
    "multimodal": MultimodalCorrector,
}
