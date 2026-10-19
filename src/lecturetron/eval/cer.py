"""The character error rate for Persian transcripts.

The metric is the standard one: the edit distance between a reference and a
hypothesis, counted over characters, divided by the length of the reference.
The alignment splits the distance into substitutions, deletions and
insertions, so a report can say which one grew.

Persian uses this rather than a word error rate because the word boundaries
in a transcription are noisy, and a word error rate counts a wrong boundary
as a whole word wrong.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from lecturetron.postprocess.persian import (
    ZWNJ,
    normalize_digits,
    normalize_letters,
    strip_invisible,
    strip_tatweel,
)

__all__ = [
    "CerScore",
    "character_error_rate",
    "normalize_for_scoring",
]


#: The harakat, the other combining marks and the Quranic annotations.
_DIACRITICS = re.compile(r"[ً-ٰٟۖ-ۭ]")

#: Everything that is not a letter or a digit.
_NOT_WORD = re.compile(r"[^\w]", re.UNICODE)


def normalize_for_scoring(text: str) -> str:
    """Normalise a text for the character error rate.

    The comparison drops what carries no linguistic content: the letter
    form, the digit form, the punctuation, the diacritics, the tatweel, the
    invisible characters and the spaces.

    The compatibility fold comes first, so an Arabic presentation form and
    its plain letter score the same.

    The ZWNJ goes too. It marks where a word joins rather than a sound, and
    a metric that counted it would measure the reference writer's typing as
    much as the engine's accuracy.
    """
    out = unicodedata.normalize("NFKC", text)
    out = strip_invisible(out)
    out = strip_tatweel(out)
    out = normalize_letters(out)
    out = normalize_digits(out)
    out = _DIACRITICS.sub("", out)
    out = out.replace(ZWNJ, "")
    out = _NOT_WORD.sub("", out)
    return out.casefold()


@dataclass(slots=True)
class CerScore:
    """The character error rate of one hypothesis against one reference."""

    substitutions: int
    deletions: int
    insertions: int
    reference_chars: int
    hypothesis_chars: int
    cer: float

    @property
    def distance(self) -> int:
        """The number of edits the alignment needed."""
        return self.substitutions + self.deletions + self.insertions

    def line(self) -> str:
        """One line for a report."""
        return (
            f"CER {self.cer * 100:.2f}%  "
            f"S {self.substitutions}  D {self.deletions}  I {self.insertions}  "
            f"ref {self.reference_chars} chars  hyp {self.hypothesis_chars} chars"
        )


def character_error_rate(reference: str, hypothesis: str) -> CerScore:
    """Score a hypothesis against a reference, after normalisation.

    An empty reference scores zero when the hypothesis is empty and one
    otherwise, because every hypothesis character is an insertion.
    """
    ref = normalize_for_scoring(reference)
    hyp = normalize_for_scoring(hypothesis)

    operations: list[str] = []
    _align(ref, hyp, operations)

    substitutions = operations.count("s")
    deletions = operations.count("d")
    insertions = operations.count("i")
    distance = substitutions + deletions + insertions
    cer = distance / len(ref) if ref else (0.0 if not hyp else 1.0)
    return CerScore(
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        reference_chars=len(ref),
        hypothesis_chars=len(hyp),
        cer=cer,
    )


# ---------------------------------------------------------------------------
# the alignment
# ---------------------------------------------------------------------------
def _forward_row(ref: str, hyp: str, upto: int) -> list[int]:
    """The cost of aligning ref[:upto] with hyp[:j], for every j."""
    width = len(hyp)
    current = list(range(width + 1))
    for i in range(1, upto + 1):
        previous = current
        ref_char = ref[i - 1]
        # The cost of aligning ref[:i] with an empty hypothesis is i.
        row = [i]
        append = row.append
        left = i
        diagonal = previous[0]
        for above, hyp_char in zip(previous[1:], hyp, strict=False):
            cost = 0 if ref_char == hyp_char else 1
            best = diagonal + cost
            deletion = above + 1
            if deletion < best:
                best = deletion
            insertion = left + 1
            if insertion < best:
                best = insertion
            append(best)
            left = best
            diagonal = above
        current = row
    return current


def _backward_row(ref: str, hyp: str, start: int) -> list[int]:
    """The cost of aligning ref[start:] with hyp[j:], for every j."""
    width = len(hyp)
    current = [width - j for j in range(width + 1)]
    for i in range(len(ref) - 1, start - 1, -1):
        previous = current
        ref_char = ref[i]
        row = [0] * (width + 1)
        row[width] = len(ref) - i
        right = row[width]
        diagonal = previous[width]
        for j in range(width - 1, -1, -1):
            cost = 0 if ref_char == hyp[j] else 1
            best = diagonal + cost
            deletion = previous[j] + 1
            if deletion < best:
                best = deletion
            insertion = right + 1
            if insertion < best:
                best = insertion
            row[j] = best
            right = best
            diagonal = previous[j]
        current = row
    return current


def _align(ref: str, hyp: str, out: list[str]) -> None:
    """Append the optimal alignment of ref against hyp to out.

    The alignment is the one with the fewest edits, split at the point where
    the two halves of the reference meet. Recursing on the halves keeps the
    memory flat, which matters for a thirty minute reference.
    """
    n, m = len(ref), len(hyp)
    if n == 0:
        out.extend("i" * m)
        return
    if m == 0:
        out.extend("d" * n)
        return
    if n == 1:
        # One reference character against the hypothesis. A match costs
        # nothing, and everything else is an insertion.
        target = ref[0]
        position = hyp.find(target)
        if position < 0:
            position = 0
        out.extend("i" * position)
        out.append("=" if target == hyp[position] else "s")
        out.extend("i" * (m - position - 1))
        return
    if m == 1:
        target = hyp[0]
        position = ref.find(target)
        if position < 0:
            position = 0
        out.extend("d" * position)
        out.append("=" if target == ref[position] else "s")
        out.extend("d" * (n - position - 1))
        return

    half = n // 2
    forward = _forward_row(ref, hyp, half)
    backward = _backward_row(ref, hyp, half)
    split = min(range(m + 1), key=lambda j: forward[j] + backward[j])
    _align(ref[:half], hyp[:split], out)
    _align(ref[half:], hyp[split:], out)
