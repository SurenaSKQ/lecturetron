"""Persian/Farsi text normalization.

This module makes its own choices and reaches for one shared helper. Persian
ASR output is noisy in predictable ways, and the fixes below are deterministic:

- Arabic vs Persian letter forms: ي ك ى ه ة أ إ -> ی ک ه ا
- ZWNJ (نیم‌فاصله) is invisible and models insert and drop it without a
  consistent rule, so we rebuild it from a curated affix table: می + رود -> می‌رود
- Arabic-Indic digits -> Persian digits
- tatweel (kashida) is decoration that breaks search and diffing
- zero-width non-joiners and bidi control characters that break terminals
- repeated-character stutter produced by decoder collapse
- filler words (یه, اممم) and non-speech noise tags left by the model

Every transform is idempotent: running the normalizer twice equals running it
once. The test suite asserts that property.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from lecturetron.config.settings import PostprocessConfig
from lecturetron.logging_setup import get_logger
from lecturetron.transcribe.timing import words_to_text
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

#: The mark that stands in for a Latin run while the affix table works. A
#: core that holds one is not a word, and the table leaves it alone.
_SENTINEL = "\x00"

#: The characters a ZWNJ may join. A ZWNJ between two of them is part of a
#: word. A ZWNJ anywhere else is an artefact of the decoder, and a text that
#: carries it shows the mark in the export.
#: The Arabic block holds the marks as well as the letters, so the class
#: names the letters and not the block.
_JOINABLE = r"\w\u0621-\u063A\u0641-\u064A\u066E-\u06D3\u06F0-\u06FF"
_ZWNJ_RUN = re.compile(f"{ZWNJ}{{2,}}")
_ORPHAN_ZWNJ = re.compile(f"(?<![{_JOINABLE}]){ZWNJ}|{ZWNJ}(?![{_JOINABLE}])")

#: A ZWNJ next to a number becomes a space. A number is not a letter, and
#: Persian writing does not join a number to a word with a ZWNJ.
_ZWNJ_BEFORE_NUMBER = re.compile(rf"{ZWNJ}(?=\d)")
_ZWNJ_AFTER_NUMBER = re.compile(rf"(?<=\d){ZWNJ}")

_ARABIC_LETTER_CHARS = re.compile(r"[\u0621-\u064A\u066E-\u06D3]")
_LATIN_CHARS = re.compile(r"[A-Za-z]")
_DIGIT_CHARS = re.compile(r"[0-9\u06F0-\u06F9\u0660-\u0669]")

#: Compounds that Persian writes as one word. The conjunction and the
#: compound have the same shape, so only the lexicon tells them apart:
#: "من و تو" is two words and "گفت‌و‌گو" is one.
_COMPOUND_PARTS: tuple[tuple[str, ...], ...] = (
    ("گفت", "و", "گو"),
    ("رفت", "و", "آمد"),
    ("باز", "و", "خرد"),
    ("داد", "و", "ستان"),
    ("گیر", "و", "دار"),
    ("شست", "و", "شکن"),
)

#: The pattern of every compound: the parts with a ZWNJ or a space between
#: them, and the word it becomes.
_COMPOUNDS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (
        re.compile(r"(?<![\w])(?:" + r"[\u200c\s]*".join(re.escape(part) for part in parts) + ")"),
        ZWNJ.join(parts),
    )
    for parts in _COMPOUND_PARTS
)

# Arabic/Urdu letter forms -> Persian
_LETTER_MAP = {
    "\u064a": "\u06cc",  # ARABIC LETTER YEH -> FARSI YEH
    "\u0649": "\u06cc",  # ALEF MAKSURA -> FARSI YEH
    "\u0629": "\u0647",  # TEH MARBUTA -> HEH
    "\u06c0": "\u0647",  # HEH WITH YEH ABOVE -> HEH
    "\u06d5": "\u0647",  # AE -> HEH
    "\u0643": "\u06a9",  # ARABIC LETTER KAF -> KEHEH
    # U+06AF is the Persian gaf. It is a different letter from the keheh,
    # and an earlier version of this map folded the two together, which
    # turned بزرگ into برک in every transcript.
    "\u0623": "\u0627",  # ALEF WITH HAMZA ABOVE -> ALEF
    "\u0625": "\u0627",  # ALEF WITH HAMZA BELOW -> ALEF
    # U+0622 is the Persian alef with madda. It is a letter of its own, not
    # an Arabic form of the alef, and folding it turned آب into اب, آمد into
    # امد and آموزش into اموزش.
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
_SPACES = re.compile(r"[ \t\r\n\u00a0]+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([،؛؟!.,:)\]}…])")
_SPACE_AFTER_OPEN = re.compile(r"([(\[{«])\s+")
_LATIN_RUN = re.compile(r"[A-Za-z]+(?:['\-][A-Za-z]+)*|\d+(?:[.,]\d+)*%?")
_NUM = re.compile(r"\d+")

# Pronouns / particles that attach with a space, not ZWNJ.
_KEEP_SPACE_AFTER = {"و", "یا", "که", "را", "با", "از", "تا", "بر", "در"}

#: Prefixes that take a ZWNJ in Persian.
_PREFIXES = ("نمی", "می", "همی", "بی")

#: Suffixes that take a ZWNJ in Persian. The Arabic forms ام, ات and اش are
#: not in the list, because the Persian possessive forms are م, ت and ش and
#: they take a space.
_SUFFIX_PRONOUNS = ("های", "ها", "تر", "تری", "ای", "مان", "تان", "شان")

#: Words the prefix table must leave alone. The prefixes are a heuristic, and
#: these words begin with one without taking one.
_PREFIX_EXCEPTIONS: dict[str, frozenset[str]] = {
    "می": frozenset({"میان", "میوه", "مینا", "میدان", "میراث", "میکروب"}),
    "بی": frozenset({"بیمار", "بیان", "بینا", "بیرون", "بیشتر", "بینش", "بیایید"}),
}

#: Words the suffix table must leave alone. The suffixes are a heuristic, and
#: these words end with one without taking one.
_SUFFIX_EXCEPTIONS: dict[str, frozenset[str]] = {
    "تر": frozenset({"بیشتر", "کمتر", "بهتر"}),
}

_NO_EXCEPTIONS: frozenset[str] = frozenset()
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
    # Removing the space before a mark can leave two marks next to each
    # other. The run collapses here as well, or the next pass folds them and
    # the transform is not idempotent.
    out = _collapse_punct_runs(out)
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


def _clean_zwnj(token: str) -> str:
    """Drop the ZWNJ that joins nothing.

    A ZWNJ between two letters is part of a word. A run of them folds into
    one, a ZWNJ at the edge of a word joins nothing, and a ZWNJ next to a
    mark joins nothing either. The decoder emits all three, and a text that
    carries them shows the mark in the export.
    """
    if ZWNJ not in token:
        return token
    # A number stands on its own, and the mark that joined it to a word
    # becomes a space.
    out = _ZWNJ_BEFORE_NUMBER.sub(" ", token)
    out = _ZWNJ_AFTER_NUMBER.sub(" ", out)
    out = _ZWNJ_RUN.sub(ZWNJ, out)
    return _ORPHAN_ZWNJ.sub("", out)


def _strip_edges(token: str) -> tuple[str, str, str]:
    match = re.match(r"^([^\w\u0600-\u06FF\u200c]*)(.*?)([^\w\u0600-\u06FF\u200c]*)$", token)
    if not match:
        return "", token, ""
    return match.group(1), match.group(2), match.group(3)


def fix_half_space(token: str) -> str:
    """Rebuild the ZWNJ inside a single token.

    At most one ZWNJ is inserted per token: a word like میهای matches both the می
    prefix and the های suffix, and inserting for both produced می‌ه‌ای, which is
    not a word. The second pass therefore re-reads the string it just rewrote and
    leaves a second ZWNJ alone.
    """
    if not token or ZWNJ in token:
        return token
    prefix, core, suffix = _strip_edges(token)
    if not core:
        return token
    if _SENTINEL in core:
        # A Latin run or a number stands where the word is. The table put
        # the ZWNJ in front of it, and a ZWNJ inside a Latin word means
        # nothing: "میABC" came out as "می‌ABC".
        return token

    for affix in _PREFIXES:
        if not core.startswith(affix) or len(core) <= len(affix) + 1:
            continue
        if core in _PREFIX_EXCEPTIONS.get(affix, _NO_EXCEPTIONS):
            continue
        core = f"{affix}{ZWNJ}{core[len(affix) :]}"
        break

    # A token carries at most one ZWNJ. The prefix took it, so the suffix
    # gives the word up, and a word that took neither keeps the shape it had.
    if ZWNJ not in core:
        for suffix_word in _SUFFIX_PRONOUNS:
            if not core.endswith(suffix_word) or len(core) <= len(suffix_word) + 2:
                continue
            if core in _SUFFIX_EXCEPTIONS.get(suffix_word, _NO_EXCEPTIONS):
                continue
            core = f"{core[: -len(suffix_word)]}{ZWNJ}{suffix_word}"
            break

    return f"{prefix}{core}{suffix}"


def fix_half_space_text(text: str) -> str:
    """Token-wise ZWNJ repair, Persian-only tokens, preserving spacing."""
    # The stray ZWNJ goes first, on the text as it stands. The Latin runs
    # are stashed after it, so a ZWNJ between a word and a number keeps.
    protected, saved = _protect_runs(_clean_zwnj(text))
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
    return _restore_runs(_join_compounds(" ".join(out)), saved)


def _join_compounds(text: str) -> str:
    """Join the compounds that Persian writes as one word.

    A compound and a conjunction have the same shape, so only the table
    tells them apart. The parts may come with a ZWNJ or with a space, and
    the word they become carries a ZWNJ between them.
    """
    for pattern, replacement in _COMPOUNDS:
        text = pattern.sub(replacement, text)
    return text


def normalize_punctuation(text: str) -> str:
    replacements = {
        ",": "،",
        ";": "؛",
        "?": "؟",
        "%": "٪",
        "...": "…",
        # Fullwidth forms fold back to ASCII: the sentence splitter and the
        # space-before-punctuation rule both key on ASCII, and the fullwidth
        # exclamation mark is not Persian typography.
        "！": "!",
        "？": "؟",
        "。": ".",
        # The fullwidth comma becomes the Persian comma. It became the ASCII
        # one before, and the ASCII comma had already turned into the Persian
        # one, so a fullwidth comma ended up as a Latin comma among Persian
        # ones. The filler list holds a Persian comma, and the filler could
        # never match.
        "，": "،",
    }
    out = text
    for src, dst in replacements.items():
        if src in out:
            out = out.replace(src, dst)
    return _collapse_punct_runs(out)


def _collapse_punct_runs(text: str) -> str:
    """Fold a run of the same mark into one."""
    out = re.sub(r"(،){2,}", "،", text)
    return re.sub(r"([!?؟])\1+", r"\1", out)


# ---------------------------------------------------------------------------
# noise removal
# ---------------------------------------------------------------------------
def remove_fillers(text: str, fillers: tuple[str, ...]) -> str:
    """Strip standalone filler tokens.

    Persian fillers are frequently emitted glued to the following word with a
    ZWNJ (یه‌کتاب), so a trailing ZWNJ is accepted as a token boundary. The
    Persian and non-Persian branches used to be byte-identical, which left the
    special case with nothing to do.
    """
    out = text
    for filler in fillers:
        token = filler.strip()
        if not token:
            continue
        # Either a standalone token, or one the model glued to the next word with
        # a ZWNJ - in which case the ZWNJ is consumed too, so no orphan is left
        # at the start of the segment.
        # The ZWNJ goes with the filler whatever follows it. The lookahead
        # asked for a word after the mark, so a ZWNJ before a space or at the
        # end of the text kept the filler, and the mark with it.
        out = re.sub(
            rf"(?:(?<=\s)|^){re.escape(token)}(?:{ZWNJ}|(?=\s|$))",
            " ",
            out,
        )
    return collapse_spaces(out)


def collapse_repeats(text: str, max_repeat: int = 3) -> str:
    """Fix decoder stutter: مـوووود -> مورد and من من من -> من.

    A character that repeats more than max_repeat - 1 times folds into one,
    and a run of the same word folds into a single copy. The threshold is the
    count at which the decoder stutter starts.
    """
    limit = max(1, max_repeat - 1)
    out = re.sub(rf"(.)\1{{{limit},}}", r"\1", text)
    return _REPEATED_WORD.sub(lambda m: m.group(1), out)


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
        # Punctuation before the fillers: the filler list holds a Persian
        # comma, and the comma has to be Persian before the filler matches.
        if cfg.persian_normalize:
            out = normalize_punctuation(out)
        # Fillers before the diacritics: a filler may hold one, and the
        # diacritic pass took it away before the filler could match.
        if cfg.remove_fillers:
            out = remove_fillers(out, cfg.filler_words)
        out = _DIACRITICS.sub("", out)
        # ZWNJ repair goes before the repeat collapse too, for the same reason.
        # The collapse compares tokens for exact equality, and ZWNJ is category
        # Cf so \w does not match it: "میرود" and "می‌رود" compare unequal while
        # the collapse runs, and only the repair below makes them equal.
        # Collapsing first therefore shipped a duplicated word: "میرود می‌رود"
        # came out as "می‌رود می‌رود", and a second pass removed it.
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
        words = self._normalize_words(segment.words)
        if words:
            # The words decide the text, so the subtitle track and the text
            # formats spell the same line. The exporters caption from the
            # words, and a text that no word spells out reaches the reader
            # twice in two shapes.
            text = words_to_text(words)
        return segment.model_copy(update={"text": text, "words": words})

    def _normalize_words(self, words: Sequence[Word]) -> list[Word]:
        """The word list with every token normalised the way the text pass would.

        The whole-text pass reads the token before the one it repairs, so a
        word is normalised beside its predecessor and the two agree. A word the
        pass removes comes back empty and leaves the list, which is how a
        filler and a repeated word disappear from the subtitles as well as from
        the text.
        """
        out: list[Word] = []
        context = ""
        for word in words:
            source = word.word.strip()
            if not source:
                continue
            token = self._normalize_word(source, context)
            if not token:
                continue
            out.append(word.model_copy(update={"word": token}))
            context = token
        return out

    def _normalize_word(self, source: str, context: str) -> str:
        """One word normalised the way the whole-text pass would leave it.

        The pair carries the context the text pass reads: the ZWNJ repair
        leaves a word alone when the token before it stands on its own, and the
        repeat collapse drops a word that repeats the one before it.
        """
        if not context:
            return self.normalize(source).strip()

        combined = self.normalize(f"{context} {source}")
        prefix = self.normalize(context)
        if prefix and combined.startswith(prefix):
            return combined[len(prefix) :].strip()
        pieces = combined.split()
        return pieces[-1] if pieces else ""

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
    """Assign words to text pieces so text and words stay in step.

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

    Both paths carry words alongside text. Exporters caption from words when it is
    present, so dropping it here would delete merged text from the subtitle files.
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
