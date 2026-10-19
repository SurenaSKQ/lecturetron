"""Persian normalization: correctness, idempotence, and non-regression."""

from __future__ import annotations

from lecturetron.config import PostprocessConfig
from lecturetron.postprocess import PersianNormalizer
from lecturetron.postprocess.persian import (
    fix_half_space,
    is_persian,
    normalize_digits,
    normalize_letters,
    persian_ratio,
    reflow_segments,
    split_sentences,
    strip_tatweel,
)
from lecturetron.types import Segment, Word

ZWNJ = "\u200c"


def _norm(text: str) -> str:
    return PersianNormalizer(PostprocessConfig()).normalize(text)


def test_arabic_letters_become_persian() -> None:
    assert normalize_letters("كتاب كبير") == "کتاب کبیر"
    assert normalize_letters("مكة") == "مکه"
    assert normalize_letters("أحمد") == "احمد"
    assert normalize_letters("ة") == "ه"


def test_the_persian_letters_stay_apart() -> None:
    """The gaf and the keheh are different letters.

    An earlier version of the letter map folded them together, so every
    transcript came out with بزرگ as برک and گربه as کربه.
    """
    assert normalize_letters("بزرگ") == "بزرگ"
    assert normalize_letters("گربه") == "گربه"
    assert normalize_letters("بازیگر") == "بازیگر"
    assert normalize_letters("کتاب") == "کتاب"
    # The Arabic ghain is a third letter, and it stays as it is.
    assert normalize_letters("غبار") == "غبار"
    assert _norm("بزرگ") == "بزرگ"


def test_the_half_space_repair_sees_the_gaf() -> None:
    """The ZWNJ repair runs after the letter map, so the gaf reaches it.

    میگردد used to come out as می‌کردد, with the ZWNJ in the wrong place.
    """
    assert _norm("میگردد") == f"می{ZWNJ}گردد"
    assert _norm("نمیگویم") == f"نمی{ZWNJ}گویم"


def test_digits_become_persian() -> None:
    assert normalize_digits("سال ۱۴۰۳ و 2024") == "سال ۱۴۰۳ و ۲۰۲۴"
    assert normalize_digits("0 1 9") == "۰ ۱ ۹"


def test_tatweel_is_removed() -> None:
    assert strip_tatweel("مــدرسه") == "مدرسه"
    assert "\u0640" not in _norm("کــتاب")


def test_half_space_is_rebuilt() -> None:
    assert fix_half_space("میرود") == f"می{ZWNJ}رود"
    assert fix_half_space("کتابها") == f"کتاب{ZWNJ}ها"
    assert fix_half_space("normal_word") == "normal_word"
    assert fix_half_space("و") == "و"


def test_idempotent_samples() -> None:
    normalizer = PersianNormalizer(PostprocessConfig())
    samples = [
        "مي روم به خانة ك",
        "سال 2024 يكnumber 12",
        "كــتاب هاي من",
        "سلام  دنيا",
        "اِ یه اممم",
    ]
    for sample in samples:
        once = normalizer.normalize(sample)
        twice = normalizer.normalize(once)
        assert once == twice, f"not idempotent for {sample!r}: {once!r} != {twice!r}"


def test_mixed_zwnj_repetition_collapses_in_one_pass() -> None:
    """H4: the repeat collapse ran before the ZWNJ repair that makes twins equal.

    collapse_repeats compares tokens for exact equality and ZWNJ is category
    Cf, so the pattern \\w does not match it: "میرود" and "می‌رود" were unequal while
    the collapse ran, and only became equal once fix_half_space ran
    afterwards. The shipped transcript therefore carried a duplicated word and
    only a second pass removed it.
    """
    for bare, repaired in (
        ("میرود", f"می{ZWNJ}رود"),
        ("کتابها", f"کتاب{ZWNJ}ها"),
        ("نمیکنیم", f"نمی{ZWNJ}کنیم"),
        ("میام", f"می{ZWNJ}ام"),
    ):
        once = _norm(f"{bare} {repaired}")
        assert once == repaired, f"{bare} {repaired} -> {once!r}"
        assert _norm(once) == once


def test_normalize_is_idempotent_over_generated_inputs() -> None:
    """H4: the five fixed samples in test_idempotent_samples never pair a bare
    word with its ZWNJ-repaired twin, so the property was untested."""
    import random

    normalizer = PersianNormalizer(PostprocessConfig())
    stems = [
        f"می{ZWNJ}رود",
        "میرود",
        f"کتاب{ZWNJ}ها",
        "کتابها",
        f"نمی{ZWNJ}کنیم",
        "همی",
        "بیهای",
    ]
    tails = ["", "،", ".", "!", "؟"]
    rng = random.Random(20261006)
    for _ in range(4000):
        sample = " ".join(rng.choice(stems) + rng.choice(tails) for _ in range(rng.randint(1, 4)))
        once = normalizer.normalize(sample)
        twice = normalizer.normalize(once)
        assert once == twice, f"not idempotent for {sample!r}: {once!r} != {twice!r}"


def test_invisible_and_control_characters_are_dropped() -> None:
    out = _norm("سلام\u200b دنیا\u202e")
    assert "\u200b" not in out
    assert "\u202e" not in out


def test_repeated_characters_collapse() -> None:
    assert _norm("موووود") == "مود"
    assert _norm("بللللل") == "بل"
    assert _norm("خوب خوب خوب خوب") == "خوب"


def test_punctuation_is_persianised() -> None:
    out = _norm("سلام, خوب؟")
    assert "،" in out
    assert "؟" in out
    assert "," not in out


def test_script_detection() -> None:
    assert is_persian("این یک متن فارسی است")
    assert not is_persian("this is english")
    assert 0.0 <= persian_ratio("سلام") <= 1.0


def test_noise_segments_are_dropped() -> None:
    normalizer = PersianNormalizer(PostprocessConfig())
    for text in ("[Music]", "(موسیقی)", "...", "  ", "!!!", "،،،"):
        segment = Segment(start=0.0, end=1.0, text=text)
        assert normalizer.process([segment]) == []


def test_fillers_are_removed() -> None:
    assert "یه" not in _norm("یه این کتاب را خواندم").split()
    assert "اممم" not in _norm("اممم این کتاب را خواندم").split()


def test_process_keeps_good_segments() -> None:
    normalizer = PersianNormalizer(PostprocessConfig())
    segments = [
        Segment(start=0.0, end=2.0, text="كـتاب ي خوب است"),
        Segment(start=2.0, end=3.0, text="[Music]"),
    ]
    out = normalizer.process(segments)
    assert len(out) == 1
    assert "کتاب" in out[0].text


def test_disabled_config_is_a_noop() -> None:
    cfg = PostprocessConfig(
        strip_tatweel=False,
        normalize_arabic_letters=False,
        persian_digits=False,
        fix_half_space=False,
        remove_fillers=False,
        collapse_repeats=False,
        persian_normalize=False,
    )
    assert PersianNormalizer(cfg).normalize("كتاب") == "كتاب"


def test_sentence_splitting() -> None:
    parts = split_sentences("سلام. خوبی؟ بله.", max_chars=100)
    assert parts == ["سلام.", "خوبی؟", "بله."]


def test_reflow_merges_close_segments(fake_segments) -> None:
    segments = fake_segments(count=3, step=0.5)
    reflowed = reflow_segments(segments, max_chars=500)
    assert len(reflowed) < len(segments)
    assert reflowed[0].end >= segments[-1].start


# ---------------------------------------------------------------------------
# regressions: docs/audit-2026-10-05.txt
# ---------------------------------------------------------------------------
def test_half_space_is_inserted_at_most_once() -> None:
    """H2: "میهای" matched both the می prefix and the های suffix.

    The suffix pass tested a string captured before the prefix pass rewrote it,
    then appended to text that already ended in a ZWNJ, producing "می‌ه‌ای" -
    two ZWNJs and not a word. The output was idempotent, so
    test_idempotent_samples could not see it.
    """
    assert fix_half_space("میهای") == f"می{ZWNJ}های"
    assert fix_half_space("بیهای") == f"بی{ZWNJ}های"
    for token in ("میهای", "بیهای", "میرود", "کتابها", "دریاها", "مردای"):
        assert _norm(token).count(ZWNJ) <= 1, token


def test_ellipsis_survives_normalization() -> None:
    """H4: collapse_repeats folded "..." to "." before the mapping could see it."""
    assert _norm("سلام... خوبم") == "سلام… خوبم"
    assert "…" in _norm("wait... what")
    assert _norm("او ادامه داد…") == "او ادامه داد…"


def test_exclamation_mark_stays_ascii_and_splits_sentences() -> None:
    """H5: "!" was mapped to fullwidth "！", which nothing else handles.

    _SENTENCE_END and _SPACE_BEFORE_PUNCT both key on ASCII, so a bang
    sentence never split and kept its trailing space.
    """
    normalized = _norm("بله! راستی.")
    assert "！" not in normalized
    assert normalized == "بله! راستی."
    assert split_sentences(normalized, max_chars=100) == ["بله!", "راستی."]
    assert split_sentences(_norm("he said! ok"), max_chars=100) == ["he said!", "ok"]


def test_fullwidth_punctuation_is_folded_to_ascii() -> None:
    """H5: text that already contains fullwidth forms is normalised back."""
    assert _norm("بله！ راستی。") == "بله! راستی."
    assert _norm("بله؟ بله") == "بله؟ بله"


def test_zwnj_glued_filler_is_removed_without_leaving_an_orphan() -> None:
    """M6: the Persian branch was byte-identical to the fallback."""
    assert _norm("یه این کتاب را خواندم") == "این کتاب را خواندم"
    glued = _norm(f"یه{ZWNJ}کتاب را خواندم")
    assert glued == "کتاب را خواندم"
    assert not glued.startswith(ZWNJ)


def test_filler_removal_is_not_defeated_by_the_repeat_collapse() -> None:
    """M8: fillers ran after collapse_repeats, so a stuttered one survived."""
    normalizer = PersianNormalizer(PostprocessConfig(filler_words=("اممم", "یه")))
    assert "اممم" not in normalizer.normalize("اممم این کتاب را خواندم").split()


def test_reflow_keeps_words_in_step_with_merged_text() -> None:
    """C2: merging kept only the first segment's words, so text vanished from SRT."""
    segments = [
        Segment(start=0.0, end=1.0, text="سلام", words=[Word(start=0.0, end=1.0, word="سلام")]),
        Segment(
            start=1.2,
            end=2.4,
            text="دنیا زیبا",
            words=[Word(start=1.2, end=1.8, word="دنیا"), Word(start=1.8, end=2.4, word="زیبا")],
        ),
    ]
    (merged,) = reflow_segments(segments, max_chars=500)
    assert merged.text == "سلام دنیا زیبا"
    assert [w.word for w in merged.words] == ["سلام", "دنیا", "زیبا"]
    assert merged.text.split() == [w.word for w in merged.words]


def test_reflow_split_shares_words_across_pieces() -> None:
    """C2: every piece used to keep the whole word list, so cues repeated text."""
    words = [Word(start=float(i), end=float(i + 1), word=f"w{i}") for i in range(8)]
    text = " ".join(f"w{i}" for i in range(8))
    segment = Segment(start=0.0, end=8.0, text=text, words=words)
    pieces = reflow_segments([segment], max_chars=10)

    assert len(pieces) > 1
    for piece in pieces:
        assert piece.text.split() == [w.word for w in piece.words], piece.text
    assert [w.word for p in pieces for w in p.words] == [f"w{i}" for i in range(8)]


def test_reflow_split_without_words_loses_nothing() -> None:
    """C2: the proportional fallback still covers every word exactly once."""
    words = [Word(start=0.0, end=1.0, word="یک"), Word(start=1.0, end=2.0, word="دو")]
    segment = Segment(start=0.0, end=2.0, text="یک دو سه چهار", words=words)
    pieces = reflow_segments([segment], max_chars=5)
    assert len(pieces) > 1
    assert [w.word for piece in pieces for w in piece.words] == ["یک", "دو"]
    assert "".join(piece.text for piece in pieces).replace(" ", "") == "یکدوسهچهار"
