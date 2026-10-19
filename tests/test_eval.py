"""The character error rate, and the corpus it reads.

The metric is what the roadmap names as the gate on every model decision,
so the numbers it reports have to mean what they say.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lecturetron.errors import LectureTronError
from lecturetron.eval import (
    character_error_rate,
    load_eval_set,
    normalize_for_scoring,
    read_reference,
)


# ---------------------------------------------------------------------------
# normalisation
# ---------------------------------------------------------------------------
def test_the_letter_form_does_not_change_the_score() -> None:
    """Arabic ی and Persian ی are the same letter to a Persian reader."""
    reference = "کتاب خوبی است"
    hypothesis = "کتاب خوبی است"
    assert normalize_for_scoring(reference) == normalize_for_scoring(hypothesis)
    assert character_error_rate(reference, hypothesis).cer == 0.0


def test_the_arabic_yeh_and_the_persian_yeh_score_the_same() -> None:
    assert normalize_for_scoring("مي رود") == normalize_for_scoring("می رود")
    assert normalize_for_scoring("كتاب") == normalize_for_scoring("کتاب")


def test_the_zwnj_does_not_count_as_an_error() -> None:
    """The ZWNJ marks where a word joins rather than a sound."""
    assert normalize_for_scoring("می‌رود") == normalize_for_scoring("میرود")
    assert character_error_rate("می‌رود", "میرود").cer == 0.0


def test_the_punctuation_and_the_spaces_do_not_count() -> None:
    assert normalize_for_scoring("سلام، دنیا!") == normalize_for_scoring("سلام دنیا")


def test_the_diacritics_do_not_count() -> None:
    assert normalize_for_scoring("مُدَرّس") == normalize_for_scoring("مدرس")


def test_the_digits_score_the_same_in_either_form() -> None:
    assert normalize_for_scoring("سال 2024") == normalize_for_scoring("سال ۲۰۲۴")


def test_the_presentation_forms_score_the_same() -> None:
    """An Arabic presentation form and its plain letter are one letter."""
    assert normalize_for_scoring("ﻙ") == normalize_for_scoring("ک")


# ---------------------------------------------------------------------------
# the metric
# ---------------------------------------------------------------------------
def test_an_identical_transcript_scores_zero() -> None:
    score = character_error_rate("این یک جمله است", "این یک جمله است")
    assert score.cer == 0.0
    assert score.substitutions == 0
    assert score.deletions == 0
    assert score.insertions == 0
    assert score.distance == 0


def test_a_wrong_character_counts_as_a_substitution() -> None:
    score = character_error_rate("سلام", "سلاا")
    assert score.substitutions == 1
    assert score.deletions == 0
    assert score.insertions == 0
    assert score.cer == pytest.approx(1 / 4)


def test_a_missing_character_counts_as_a_deletion() -> None:
    score = character_error_rate("سلام", "سلا")
    assert score.substitutions == 0
    assert score.deletions == 1
    assert score.insertions == 0
    assert score.cer == pytest.approx(1 / 4)


def test_an_extra_character_counts_as_an_insertion() -> None:
    score = character_error_rate("سلام", "سلامم")
    assert score.substitutions == 0
    assert score.deletions == 0
    assert score.insertions == 1
    assert score.cer == pytest.approx(1 / 4)


def test_the_counts_add_up_to_the_distance() -> None:
    reference = "این یک جمله آزمایشی است"
    hypothesis = "این یک جمله آزمایشی بود"
    score = character_error_rate(reference, hypothesis)
    assert score.distance == score.substitutions + score.deletions + score.insertions
    # The last word differs in three characters: است against بود.
    assert score.substitutions == 3
    assert score.deletions == 0
    assert score.insertions == 0


def test_an_empty_hypothesis_deletes_everything() -> None:
    score = character_error_rate("سلام دنیا", "")
    assert score.deletions == score.reference_chars
    assert score.cer == pytest.approx(1.0)


def test_an_empty_reference_scores_one() -> None:
    score = character_error_rate("", "سلام")
    assert score.insertions == score.hypothesis_chars
    assert score.cer == pytest.approx(1.0)


def test_both_empty_score_zero() -> None:
    assert character_error_rate("", "").cer == 0.0


def test_the_score_does_not_depend_on_the_length_of_the_alignment() -> None:
    """A repeated word must not be matched against the wrong copy.

    A seam of identical words is ordinary in Persian, and an alignment that
    matched the wrong copy would report a clean score for a wrong text.
    """
    reference = "در وجود وجود وجود وجود با می‌بینم"
    hypothesis = "در وجود وجود وجود وجود با می‌بینم"
    assert character_error_rate(reference, hypothesis).cer == 0.0

    dropped = "در وجود وجود وجود با می‌بینم"
    score = character_error_rate(reference, dropped)
    # The metric counts characters, and وجود is four of them.
    assert score.deletions == 4
    assert score.substitutions == 0


def test_the_score_of_a_long_text_matches_the_edit_distance() -> None:
    """The alignment is the one with the fewest edits."""
    reference = "این متن برای بررسی دقت الگوریتم نوشته شده است"
    hypothesis = "این متن برای بررسی دقت الگوریتم نوشته شده است"
    assert character_error_rate(reference, hypothesis).cer == 0.0

    short = "این متن برای بررسی دقت نوشته شده است"
    score = character_error_rate(reference, short)
    # The metric drops the spaces, so the missing word is eight characters.
    assert score.deletions == len("الگوریتم")
    assert score.cer == pytest.approx(len("الگوریتم") / score.reference_chars)


def test_the_line_of_a_score_reads() -> None:
    score = character_error_rate("سلام", "سلاا")
    line = score.line()
    assert "CER 25.00%" in line
    assert "S 1" in line


def _brute_force_distance(reference: str, hypothesis: str) -> int:
    """The edit distance, computed the slow and obvious way."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ref_char != hyp_char))
            )
        previous = current
    return previous[-1]


def test_the_alignment_is_the_one_with_the_fewest_edits() -> None:
    """The split-and-recurse alignment must match the plain matrix.

    A metric that reported more edits than necessary would make an engine
    look worse than it is, and the number is what the model decisions rest
    on.
    """
    import random

    rng = random.Random(20261019)
    alphabet = "ابپتثجحخدذرزژسشصضطظعغفقلکگمنوهی"
    for _ in range(200):
        reference = normalize_for_scoring(
            "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        )
        hypothesis = normalize_for_scoring(
            "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        )
        score = character_error_rate(reference, hypothesis)
        assert score.distance == _brute_force_distance(reference, hypothesis), (
            reference,
            hypothesis,
        )
        assert score.distance == score.substitutions + score.deletions + score.insertions


# ---------------------------------------------------------------------------
# the corpus
# ---------------------------------------------------------------------------
def test_a_manifest_names_its_items(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(
        'name = "demo"\n'
        "\n"
        "[[item]]\n"
        'id = "lecture-01"\n'
        'audio = "items/lecture-01/audio.wav"\n'
        'reference = "items/lecture-01/reference.txt"\n'
        'language = "fa"\n'
        "seconds = 1800.0\n"
        "\n"
        "[[item]]\n"
        'id = "lecture-02"\n'
        'audio = "items/lecture-02/audio.wav"\n'
        'reference = "items/lecture-02/reference.txt"\n',
        encoding="utf-8",
    )
    corpus = load_eval_set(manifest)
    assert corpus.name == "demo"
    assert [entry.id for entry in corpus.items] == ["lecture-01", "lecture-02"]
    assert corpus.items[0].seconds == 1800.0
    assert corpus.items[0].audio == tmp_path / "items" / "lecture-01" / "audio.wav"
    assert corpus.item("lecture-02").language == "fa"


def test_an_unknown_item_is_reported(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(
        'name = "demo"\n\n[[item]]\nid = "lecture-01"\naudio = "a.wav"\nreference = "r.txt"\n',
        encoding="utf-8",
    )
    corpus = load_eval_set(manifest)
    with pytest.raises(LectureTronError, match="lecture-01"):
        corpus.item("lecture-99")


def test_a_manifest_with_no_items_is_reported(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.toml"
    manifest.write_text('name = "demo"\n', encoding="utf-8")
    with pytest.raises(LectureTronError, match="no items"):
        load_eval_set(manifest)


def test_a_missing_manifest_is_reported(tmp_path: Path) -> None:
    with pytest.raises(LectureTronError, match="not found"):
        load_eval_set(tmp_path / "absent.toml")


def test_a_reference_drops_the_blank_lines_and_the_comments(tmp_path: Path) -> None:
    path = tmp_path / "reference.txt"
    path.write_text(
        "# recorded in a lecture hall\n\nاین یک جمله است\nو این یکی دیگر\n",
        encoding="utf-8",
    )
    assert read_reference(path) == "این یک جمله است\nو این یکی دیگر"


def test_a_missing_reference_is_reported(tmp_path: Path) -> None:
    with pytest.raises(LectureTronError, match="not found"):
        read_reference(tmp_path / "absent.txt")
