"""Build a :class:`~lecturetron.backends.base.TranscribeRequest` from settings.

Kept separate from the backends so the mapping from config to inference
parameters lives in exactly one place.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from lecturetron.config.settings import Settings
from lecturetron.logging_setup import get_logger

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

    from lecturetron.backends.base import TranscribeRequest

__all__ = ["build_request", "prompt_for_language"]

log = get_logger(__name__)

_PERSIAN_PROMPT = (
    "این یک سخنرانی دانشگاهی به زبان فارسی است. متن را روان و با نیم‌فاصله‌های درست بنویس."
)
_ENGLISH_PROMPT = "University lecture recording. Transcribe verbatim with correct punctuation."


def prompt_for_language(language: str | None, hotwords: Sequence[str] = ()) -> str | None:
    """A short style prompt, with the glossary folded in.

    Small models drift badly without a prompt, and hotwords (proper nouns,
    course jargon, lecturer names) are where the biggest accuracy wins are.
    Whisper takes this as ``initial_prompt``; VibeVoice takes it as ``prompt=``.
    """
    terms = [t.strip() for t in hotwords if t and t.strip()]
    suffix = f" اصطلاحات و اسامی مهم: {', '.join(terms)}." if terms else ""

    if not language:
        return f"Terms: {', '.join(terms)}." if terms else None
    code = language.lower()
    if code in {"fa", "fas", "per", "prs", "fa-ir"}:
        return f"{_PERSIAN_PROMPT}{suffix}"
    if code.startswith("en"):
        return _ENGLISH_PROMPT + (f" Key terms: {', '.join(terms)}." if terms else "")
    return f"Key terms: {', '.join(terms)}." if terms else None


def build_request(
    settings: Settings,
    audio: np.ndarray,
    sample_rate: int,
    backend: Any = None,
    duration: float | None = None,
) -> TranscribeRequest:
    from lecturetron.backends.base import TranscribeRequest

    model = settings.model
    language = model.language
    if backend is not None:
        caps = getattr(backend, "capabilities", None)
        langs = {lang.lower() for lang in (getattr(caps, "languages", ()) or ())}
        if language and langs and language.lower() not in langs and "multilingual" not in langs:
            log.warning(
                "%s does not support language %r; transcribing anyway",
                getattr(backend, "model_id", "backend"),
                language,
            )

    seconds = duration if duration is not None else len(audio) / max(1, sample_rate)
    hotwords = model.hotword_list()

    return TranscribeRequest(
        audio=audio,
        sample_rate=sample_rate,
        language=language,
        task=model.task,
        prompt=prompt_for_language(language, hotwords=hotwords),
        hotwords=hotwords,
        word_timestamps=model.word_timestamps,
        beam_size=model.beam_size,
        temperature=model.temperature,
        fallback_temperatures=tuple(model.fallback_temperatures),
        max_new_tokens=model.decode_budget(seconds),
        tokenizer_chunk_size=model.tokenizer_chunk_size,
        extra={"chunk_seconds": round(seconds, 2)},
    )
