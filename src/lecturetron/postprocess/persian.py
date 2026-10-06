"""Persian/Farsi text normalization.

This module is deliberately opinionated and dependency-free. Persian ASR output
is noisy in predictable ways, and fixing them deterministically is worth more
than any prompt:

* Arabic vs Persian letter forms: ``ي ك ى ه ة أ إ آ`` -> ``ی ک ه ا``
* ZWNJ (نیم‌فاصله) is invisible and models insert/drop it inconsistently, so we
  rebuild it from a curated affix table: ``می + رود`` -> ``می‌رود``
* Arabic-Indic digits -> Persian digits
* tatweel (kashida) is decoration that breaks search and diffing
* zero-width non-joiners and bidi control characters that break terminals
* repeated-character stutter produced by decoder collapse
* filler words (``یه``, ``اممم``) and non-speech noise tags left by the model

Every transform is idempotent: running the normalizer twice equals running it
once. The test suite asserts that property.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from lecturetron.config.settings import PostprocessConfig
from lecturetron.logging_setup import get_logger
from lecturetron.types import Segment, Word

__all__ = [
    "PersianNormalizer",
    "is_persian",
    "normalize_digits",
    "normalize_letters",
    "persian_ratio",
    "strip_tatweel",
]

log = get_logger(__name__)

ZWNJ = "\u200c"

_PERSIAN_CHARS = re.compile(r"[\u0600-\u06FF\u200c\uFB50-\uFDFF\uFE70-\uFEFF]")
_PERSIAN_LETTERS = re.compile(r"[\u0621-\u063A\u0641-\u064A\u066E-\u06D3\u06FA-\u06FF]")
_ARABIC_LETTER_CHARS = re.compile(r"[\u0621-\u064A\u066E-\u06D3]")
_LATIN_CHARS = re.compile(r"[A-Za-z]")
_DIGIT_CHARS = re.compile(r"[0-9\u06F0-\u06F9\u0660-\u0669]")

# Arabic/Urdu letter forms -> Persian
_LETTER_MAP = {
    "\u064a": "\u06cc",  # ARABIC LETTER YEH -> FARSI YEH
    "\u0649": "\u06cc",  # ALEF MAKSURA -> FARSI YEH
    "\u0629": "\u0647",  # TEH MARBUTA -> HEH
    "\u06c0": "\u0647",  # HEH WITH YEH ABOVE -> HEH
    "\u06d5": "\u0647",  # AE -> HEH
    "\u0643": "\u06a9",  # ARABIC LETTER KAF -> KEHEH
    "\u06af": "\u06a9",  # GAF -> KEHEH
    "\u0623": "\u0627",  # ALEF WITH HAMZA ABOVE -> ALEF
    "\u0625": "\u0627",  # ALEF WITH HAMZA BELOW -> ALEF
    "\u0622": "\u0627",  # ALEF WITH MADDA -> ALEF
    "\u0671": "\u0627",  # ALEF WASLA -> ALEF
    "\u0624": "\u0648",  # WAW WITH HAMZA -> WAW
    "\u0626": "\u06cc",  # YEH WITH HAMZA -> FARSI YEH
}

_DIGIT_MAP = str.maketrans(
    "0123456789\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669",
    "\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9"
    "\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9",
)

_TATWEEL = "\u0640"
_DIACRITICS = re.compile(r"[\u064b-\u0652\u0653-\u0655\u0670]")
_INVISIBLE = re.compile(r"[\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_REPEATED_CHAR = re.compile(r"(.)\1{2,}")
_REPEATED_WORD = re.compile(r"\b(\S+)(\s+\1\b)+", re.UNICODE)
_SPACES = re.compile(r"[ \t\u00a0]{2,}")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([،؛؟!.,:)\]}…])")
_SPACE_AFTER_OPEN = re.compile(r"([(\[{«])\s+")
_LATIN_RUN = re.compile(r"[A-Za-z]+(?:['\-][A-Za-z]+)*|\d+(?:[.,]\d+)*%?")
_NUM = re.compile(r"\d+")

# Pronouns / particles that attach with a space, not ZWNJ.
_KEEP_SPACE_AFTER = {"و", "یا", "که", "را", "با", "از", "تا", "بر", "در"}

_SUFFIX_PRONOUNS = ("های", "ها", "تر", "تری", "ای", "ام", "ات", "اش", "مان", "تان", "شان")
_PLURAL_SUFFIXES = ("های", "ها", "ان", "ات")
_POSSESSIVE = {"ش": "ش", "م": "م", "ت": "ت", "مان": "مان", "تان": "تان", "شان": "شان"}


# ---------------------------------------------------------------------------
# basic transforms
# ---------------------------------------------------------------------------
def is_persian(text: str) -> bool:
    """Cheap script check: enough to decide which post-process path to take."""
    letters = len(_PERSIAN_CHARS.findall(text)) + len(_LATIN_CHARS.findall(text))
    if letters == 0:
        return False
    return len(_ARABIC_LETTER_CHARS.findall(text)) / letters > 0.35


def persian_ratio(text: str) -> float:
    total = len(_PERSIAN_CHARS.findall(text)) + len(_LATIN_CHARS.findall(text))
    if total == 0:
        return 0.0
    return len(_ARABIC_LETTER_CHARS.findall(text)) / total


def strip_tatweel(text: str) -> str:
    return text.replace(_TATWEEL, "")


def normalize_letters(text: str) -> str:
    return "".join(_LETTER_MAP.get(ch, ch) for ch in text)


def normalize_digits(text: str) -> str:
    return text.translate(_DIGIT_MAP)


def strip_invisible(text: str) -> str:
    return _INVISIBLE.sub("", text)


def normalize_unicode(text: str) -> str:
    """NFC, with ZWNJ preserved (NFC would otherwise drop it)."""
    return unicodedata.normalize("NFC", text)


def collapse_spaces(text: str) -> str:
    out = _SPACES.sub(" ", text)
    out = _SPACE_BEFORE_PUNCT.sub(r"\1", out)
    out = _SPACE_AFTER_OPEN.sub(r"\1", out)
    return out.strip()


# ---------------------------------------------------------------------------
# ZWNJ repair
# ---------------------------------------------------------------------------
def _protect_runs(text: str) -> tuple[str, list[str]]:
    """Replace Latin/number runs with sentinels so affix logic ignores them."""
    saved: list[str] = []

    def stash(match: re.Match[str]) -> str:
        saved.append(match.group(0))
        return f"\x00{len(saved) - 1}\x00"

    return _LATIN_RUN.sub(stash, text), saved


def _restore_runs(text: str, saved: list[str]) -> str:
    out = text
    for i, value in enumerate(saved):
        out = out.replace(f"\x00{i}\x00", value)
    return out


def _tokenize(text: str) -> list[str]:
    return [t for t in text.split(" ") if t]


def _strip_edges(token: str) -> tuple[str, str, str]:
    match = re.match(r"^([^\w\u0600-\u06FF\u200c]*)(.*?)([^\w\u0600-\u06FF\u200c]*)$", token)
    if not match:
        return "", token, ""
    return match.group(1), match.group(2), match.group(3)


def fix_half_space(token: str) -> str:
    """Rebuild the ZWNJ inside a single token.

    At most one ZWNJ is inserted per token: a word like ``میهای`` matches both
    the ``می`` prefix and the ``های`` suffix, and inserting for both produced
    ``می‌ه‌ای``, which is not a word. The second pass therefore re-reads the
    string it just rewrote and refuses to abut another ZWNJ.
    """
    if not token or ZWNJ in token:
        return token
    prefix, core, suffix = _strip_edges(token)
    if not core:
        return token

    for affix in ("نمی", "می", "همی", "بی", "نم"):
        if core.startswith(affix) and len(core) > len(affix) + 1:
            core = f"{affix}{ZWNJ}{core[len(affix) :]}"
            break

    for suffix_word in _SUFFIX_PRONOUNS:
        if not core.endswith(suffix_word) or len(core) <= len(suffix_word) + 2:
            continue
        if core.endswith(ZWNJ) or core[-len(suffix_word) - 1] == ZWNJ:
            break
        core = f"{core[: -len(suffix_word)]}{ZWNJ}{suffix_word}"
        break

    return f"{prefix}{core}{suffix}"


def fix_half_space_text(text: str) -> str:
    """Token-wise ZWNJ repair, Persian-only tokens, preserving spacing."""
    protected, saved = _protect_runs(text)
    tokens = _tokenize(protected)
    out: list[str] = []
    for index, token in enumerate(tokens):
        previous = tokens[index - 1] if index > 0 else ""
        if previous and _strip_edges(previous)[1] in _KEEP_SPACE_AFTER:
            out.append(token)
            continue
        if ZWNJ in token:
            out.append(token)
            continue
        out.append(fix_half_space(token))
    return _restore_runs(" ".join(out), saved)


def normalize_punctuation(text: str) -> str:
    replacements = {
        ",": "،",
        ";": "؛",
        "?": "؟",
        "%": "٪",
        "...": "…",
        # Fullwidth forms are folded back to ASCII rather than produced: the
        # sentence splitter and the space-before-punctuation rule both key on
        # ASCII, and the fullwidth exclamation mark is not Persian typography.
        "！": "!",
        "？": "؟",
        "。": ".",
        "，": ",",
    }
    out = text
    for src, dst in replacements.items():
        if src in out:
            out = out.replace(src, dst)
    out = re.sub(r"(\u060c){2,}", "\u060c", out)
    out = re.sub(r"([!?؟])\1+", r"\1", out)
    return out


# ---------------------------------------------------------------------------
# noise removal
# ---------------------------------------------------------------------------
def remove_fillers(text: str, fillers: tuple[str, ...]) -> str:
    """Strip standalone filler tokens.

    Persian fillers are frequently emitted glued to the following word with a
    ZWNJ (``یه‌کتاب``), so a trailing ZWNJ is accepted as a token boundary. The
    Persian and non-Persian branches used to be byte-identical, which made the
    special case do nothing.
    """
    out = text
    for filler in fillers:
        token = filler.strip()
        if not token:
            continue
        # Either a standalone token, or one the model glued to the next word with
        # a ZWNJ - in which case the ZWNJ is consumed too, so no orphan is left
        # at the start of the segment.
        out = re.sub(
            rf"(?:(?<=\s)|^){re.escape(token)}(?:{ZWNJ}(?=[\w\u0600-\u06FF])|(?=\s|$))",
            " ",
            out,
        )
    return collapse_spaces(out)


def collapse_repeats(text: str, max_repeat: int = 3) -> str:
    """Fix decoder stutter: ``مـوووود`` -> ``مورد`` and ``من من من`` -> ``من``."""
    out = _REPEATED_CHAR.sub(r"\1", text)
    out = _REPEATED_WORD.sub(lambda m: m.group(1), out)
    words = out.split(" ")
    deduped: list[str] = []
    run = 1
    for i, word in enumerate(words):
        if i > 0 and word == deduped[-1]:
            run += 1
            if run > max_repeat:
                continue
        else:
            run = 1
        deduped.append(word)
    return " ".join(deduped)


def matches_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.match(p, text.strip(), re.IGNORECASE) for p in patterns)


# ---------------------------------------------------------------------------
# the normalizer
# ---------------------------------------------------------------------------
class PersianNormalizer:
    """Deterministic, idempotent Persian/Arabic text cleanup."""

    def __init__(self, cfg: PostprocessConfig | None = None) -> None:
        self.cfg = cfg or PostprocessConfig()

    # -- text level --------------------------------------------------------
    def normalize(self, text: str) -> str:
        if not text:
            return ""
        cfg = self.cfg
        out = normalize_unicode(text)
        if cfg.strip_tatweel:
            out = strip_tatweel(out)
        if cfg.normalize_arabic_letters:
            out = normalize_letters(out)
        if cfg.persian_digits:
            out = normalize_digits(out)
        out = strip_invisible(out)
        out = _DIACRITICS.sub("", out)
        # Punctuation runs before the repeat collapse: `_REPEATED_CHAR` folds
        # "..." into "." , which made the ellipsis mapping below unreachable.
        if cfg.persian_normalize:
            out = normalize_punctuation(out)
        # Fillers go before the repeat collapse: a stuttered "اممم" used to be
        # folded to "ام" first, which is no longer a filler and so survived.
        if cfg.remove_fillers:
            out = remove_fillers(out, cfg.filler_words)
        # ZWNJ repair goes before the repeat collapse too, for the same reason.
        # The collapse compares tokens for exact equality, and ZWNJ is category
        # Cf so `\w` does not match it: "میرود" and "می‌رود" are unequal while
        # the collapse runs, and only become equal once the repair below makes
        # them so. Collapsing first therefore shipped a duplicated word --
        # "میرود می‌رود" came out as "می‌رود می‌رود" -- and only a second pass
        # removed it.
        if cfg.fix_half_space:
            out = fix_half_space_text(out)
        if cfg.collapse_repeats:
            out = collapse_repeats(out, cfg.max_word_repeat)
        return collapse_spaces(out)

    # -- segment level -----------------------------------------------------
    def should_drop(self, segment: Segment) -> bool:
        """Filter hallucinated / non-speech segments."""
        cfg = self.cfg
        text = segment.text.strip()
        if not text:
            return True
        if cfg.drop_music_tags and matches_any(text, cfg.music_tag_patterns):
            return True
        if cfg.drop_hallucinations and matches_any(text, cfg.hallucination_patterns):
            return True
        if len(_PERSIAN_LETTERS.findall(text)) + len(_LATIN_CHARS.findall(text)) == 0:
            return True
        return cfg.min_segment_chars > 0 and len(text) < cfg.min_segment_chars

    def process_segment(self, segment: Segment) -> Segment | None:
        text = self.normalize(segment.text)
        if not text:
            return None
        return segment.model_copy(update={"text": text})

    def process(self, segments: list[Segment]) -> list[Segment]:
        out: list[Segment] = []
        for segment in segments:
            cleaned = self.process_segment(segment)
            if cleaned is None or self.should_drop(cleaned):
                continue
            out.append(cleaned)
        return out


# ---------------------------------------------------------------------------
# sentence flow (shared with the exporters)
# ---------------------------------------------------------------------------
_SENTENCE_END = re.compile(r"(?<=[.!?؟۔…])\s+(?=[^\s])")


def split_sentences(text: str, max_chars: int = 180) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_END.split(text.strip()) if p.strip()]
    out: list[str] = []
    for part in parts:
        while len(part) > max_chars:
            cut = part.rfind(" ", 0, max_chars)
            if cut <= 0:
                break
            out.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            out.append(part)
    return out


def _distribute_words(words: Sequence[Word], pieces: Sequence[str]) -> list[list[Word]]:
    """Assign ``words`` to text ``pieces`` so ``text`` and ``words`` stay in step.

    Word-timed output maps one word onto one whitespace-separated token, so a
    running token count places every word exactly. When the counts disagree
    (partial or estimated timings) the words are shared out by character weight
    instead. Either way each word lands in exactly one piece: a piece that kept
    the whole word list would be captioned in full while its neighbours repeated
    it, and a piece that kept none would lose its text from the subtitle.
    """
    if not words:
        return [[] for _ in pieces]
    counts = [len(piece.split()) for piece in pieces]
    if sum(counts) == len(words):
        out: list[list[Word]] = []
        cursor = 0
        for count in counts:
            out.append(list(words[cursor : cursor + count]))
            cursor += count
        return out

    total = sum(len(piece) for piece in pieces) or 1
    edges: list[float] = []
    consumed = 0
    for piece in pieces:
        consumed += len(piece)
        edges.append(consumed / total)
    edges[-1] = 1.0

    out = []
    cursor = 0
    previous = 0.0
    for edge in edges:
        take = round(edge * len(words)) - round(previous * len(words))
        out.append(list(words[cursor : cursor + take]))
        cursor += take
        previous = edge
    return out


def reflow_segments(
    segments: list[Segment], *, max_chars: int = 180, max_gap: float = 1.2
) -> list[Segment]:
    """Merge adjacent fragments and split long ones, keeping timestamps.

    ``words`` is carried along with ``text`` on both paths. Exporters caption
    from ``words`` when it is present, so dropping it here would delete merged
    text from the subtitle files.
    """
    if not segments:
        return []
    out: list[Segment] = []
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        if (
            out
            and segment.start - out[-1].end <= max_gap
            and len(out[-1].text) + 1 + len(text) <= max_chars
        ):
            previous = out[-1]
            merged_text = f"{previous.text} {text}".strip()
            out[-1] = previous.model_copy(
                update={
                    "text": merged_text,
                    "end": max(previous.end, segment.end),
                    "words": [*previous.words, *segment.words],
                }
            )
            continue
        out.append(segment)

    result: list[Segment] = []
    for segment in out:
        if len(segment.text) <= max_chars:
            result.append(segment)
            continue
        pieces = split_sentences(segment.text, max_chars)
        if len(pieces) <= 1:
            result.append(segment)
            continue
        share = _distribute_words(segment.words, pieces)
        span = max(1e-6, segment.end - segment.start)
        step = span / len(pieces)
        for i, piece in enumerate(pieces):
            result.append(
                segment.model_copy(
                    update={
                        "text": piece,
                        "words": share[i],
                        "start": segment.start + i * step,
                        "end": segment.end
                        if i == len(pieces) - 1
                        else segment.start + (i + 1) * step,
                    }
                )
            )
    return result
