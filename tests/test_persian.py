"""Persian normalization: correctness, idempotence, and non-regression."""

from __future__ import annotations

import json
from pathlib import Path

from lecturetron.config import PostprocessConfig
from lecturetron.postprocess import PersianNormalizer
from lecturetron.postprocess.persian import (
    fix_half_space,
    fix_half_space_text,
    is_persian,
    normalize_digits,
    normalize_letters,
    persian_ratio,
    reflow_segments,
    split_sentences,
    strip_tatweel,
)
from lecturetron.transcribe.timing import join_words
from lecturetron.types import Segment, Word

ZWNJ = "\u200c"


def test_shared_persian_normalization_goldens_match_python() -> None:
    fixture_path = (
        Path(__file__).resolve().parents[1]
        / "testdata"
        / "persian-normalization-golden-v1.json"
    )
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert fixture["schema_version"] == 1

    for case in fixture["cases"]:
        config = PostprocessConfig(**case.get("settings", {}))
        actual = PersianNormalizer(config).normalize(case["input"])
        assert actual == case["expected"], case["name"]
        assert PersianNormalizer(config).normalize(actual) == actual, case["name"]


def test_shared_sentence_split_goldens_match_python() -> None:
    fixture_path = (
        Path(__file__).resolve().parents[1]
        / "testdata"
        / "sentence-split-golden-v1.json"
    )
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert fixture["schema_version"] == 1

    for case in fixture["cases"]:
        actual = split_sentences(case["input"], case["max_chars"])
        assert actual == case["expected"], case["name"]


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


def _segment_with_words(words: list[str]) -> Segment:
    return Segment(
        start=0.0,
        end=float(len(words)),
        text=" ".join(words),
        words=[Word(start=float(i), end=float(i + 1), word=w) for i, w in enumerate(words)],
    )


def test_the_words_carry_the_normalised_text() -> None:
    """C2: the normaliser rewrote the text and left the words alone, so the
    subtitles spelled the line the way the model spelled it."""
    normalizer = PersianNormalizer(PostprocessConfig())
    segment = _segment_with_words(["كتاب", "مي‌رود", "سال", "2024"])

    cleaned = normalizer.process_segment(segment)

    assert cleaned is not None
    assert [w.word for w in cleaned.words] == ["کتاب", "می‌رود", "سال", "۲۰۲۴"]
    assert cleaned.text == "کتاب می‌رود سال ۲۰۲۴"


def test_the_text_and_the_words_agree_after_normalisation() -> None:
    """C2: the exporters caption from the words, so the two must spell the same
    line."""
    normalizer = PersianNormalizer(PostprocessConfig())
    cases = [
        ["كـتاب", "ي", "خوب", "است"],
        ["خوب", "خوب", "خوب", "خوب"],
        ["سلام", "،", "دنیا"],
        ["در", "میرود", "خانه"],
        ["یه", "این", "کتاب", "را", "خواندم"],
        ["این", "است", "،", "خوب"],
    ]
    for words in cases:
        cleaned = normalizer.process_segment(_segment_with_words(words))
        assert cleaned is not None, words
        assert cleaned.text == join_words(w.word for w in cleaned.words), words
        assert cleaned.text == normalizer.normalize(cleaned.text), words


def test_a_punctuation_token_takes_no_space_before_it() -> None:
    """C2: a Persian comma carries no space before it, and the caption and the
    text have to agree on that."""
    assert join_words(["سلام", "،", "دنیا"]) == "سلام، دنیا"
    assert join_words(["این", "است", "،", "خوب"]) == "این است، خوب"
    assert join_words(["در", "میرود", "خانه"]) == "در میرود خانه"


def test_the_persian_alef_with_madda_stays_itself() -> None:
    """H7: the letter map folded آ into the plain alef.

    The fold turned آب into اب and آموزش into اموزش, and the words are
    everywhere in a Persian lecture.
    """
    assert _norm("آب") == "آب"
    assert _norm("آمد") == "آمد"
    assert _norm("آقا") == "آقا"
    assert _norm("آسان") == "آسان"
    assert _norm("آغاز") == "آغاز"
    assert _norm("آموزش") == "آموزش"
    assert normalize_letters("آب") == "آب"


def test_the_fullwidth_comma_becomes_a_persian_comma() -> None:
    """H8: the fullwidth comma became an ASCII comma.

    The ASCII comma had already turned into the Persian one, so a fullwidth
    comma ended up as a Latin comma among Persian ones.
    """
    assert _norm("，مساء") == "،مساء"
    assert _norm("سلام،دنیا") == "سلام،دنیا"


def test_the_fillers_reach_the_text() -> None:
    """H8: two of the six default fillers could never match.

    The diacritic pass took the kasra out of اِ before the filler pass ran,
    and the fullwidth comma of ،嗯 had already become an ASCII comma.
    """
    assert "اِ" not in _norm("اِ یک متن").split()
    assert "،嗯" not in _norm("،嗯 یک متن").split()


def test_the_affix_table_leaves_the_common_words_alone() -> None:
    """H9: the table split words that carry no affix.

    The prefixes and the suffixes are a heuristic, and the table has to know
    the words that begin or end with one and take no ZWNJ.
    """
    for word in (
        "نماز",
        "نمونه",
        "بیمار",
        "بیان",
        "بینا",
        "بیرون",
        "بیشتر",
        "بینش",
        "میان",
        "میوه",
        "مینا",
        "میدان",
        "احترام",
        "کلمات",
    ):
        assert _norm(word) == word, word


def test_the_affix_table_still_repairs_the_words_it_should() -> None:
    """H9: the table is a repair, and the repair has to keep working."""
    assert _norm("میرود") == f"می{ZWNJ}رود"
    assert _norm("نمیکنیم") == f"نمی{ZWNJ}کنیم"
    assert _norm("میهای") == f"می{ZWNJ}های"
    assert _norm("کتابها") == f"کتاب{ZWNJ}ها"
    assert _norm("کتابهای") == f"کتاب{ZWNJ}های"
    assert _norm("بزرگتر") == f"بزرگ{ZWNJ}تر"
    assert _norm("زیباتر") == f"زیبا{ZWNJ}تر"


def test_a_token_carries_at_most_one_zwnj() -> None:
    """H9: the prefix and the suffix both fired on one token.

    بیشتر came out as بی‌ش‌تر, with two ZWNJ in a word that carries none.
    """
    for word in ("بیشتر", "میهای", "کتابهای"):
        assert _norm(word).count(ZWNJ) <= 1, word


def test_the_filler_takes_its_zwnj_with_it() -> None:
    """M14 of the 2026-10-06 audit: the filler survived with its ZWNJ.

    The lookahead of the filler asked for a word after the mark, so a ZWNJ
    before a space or at the end of the text kept the filler, and the mark
    with it.
    """
    assert _norm(f"یه{ZWNJ} کتاب") == "کتاب"
    assert _norm(f"یه{ZWNJ}") == ""
    assert _norm(f"ما یه{ZWNJ} کتاب") == "ما کتاب"
    assert _norm(f"اِ{ZWNJ} کتاب") == "کتاب"
    # The glued form still works.
    assert _norm(f"یه{ZWNJ}کتاب") == "کتاب"


def test_a_doubled_zwnj_becomes_one() -> None:
    """M14 of the 2026-10-06 audit: two marks in a row survived.

    Persian has one ZWNJ between two letters, and the second one is an
    artefact of the decoder.
    """
    assert _norm(f"می{ZWNJ}{ZWNJ}رود") == f"می{ZWNJ}رود"
    assert _norm(f"کتاب{ZWNJ}{ZWNJ}ها") == f"کتاب{ZWNJ}ها"
    assert _norm(f"می{ZWNJ}{ZWNJ}{ZWNJ}رود") == f"می{ZWNJ}رود"


def test_an_orphan_zwnj_goes() -> None:
    """M14 of the 2026-10-06 audit: a ZWNJ that joins nothing survived.

    A ZWNJ at the edge of a word or next to a mark joins nothing, and the
    export shows it.
    """
    assert _norm(f"{ZWNJ}کتاب") == "کتاب"
    assert _norm(f"کتاب{ZWNJ}") == "کتاب"
    assert _norm(f"کتاب{ZWNJ}،") == "کتاب،"
    assert _norm(f"،{ZWNJ} کتاب") == "، کتاب"
    assert _norm(ZWNJ) == ""


def test_the_affix_table_leaves_a_latin_run_alone() -> None:
    """A ZWNJ in the middle of a Latin word means nothing.

    The Latin run is stashed while the affix table works, and the mark that
    stands in for it looked like a word. The table put the ZWNJ in front of
    it, and "میABC" came out as "می‌ABC".
    """
    assert fix_half_space_text("میABC") == "میABC"
    assert fix_half_space_text("میIEEE") == "میIEEE"
    assert fix_half_space_text("می2024") == "می2024"


def test_a_zwnj_next_to_a_number_becomes_a_space() -> None:
    """A number stands on its own, and Persian writing does not join a number
    to a word with a ZWNJ.

    کووید‌۱۹ came out with the mark, and the export showed it.
    """
    assert _norm(f"کووید{ZWNJ}۱۹") == "کووید ۱۹"
    assert _norm(f"کتاب{ZWNJ}۲") == "کتاب ۲"
    # The digits become Persian ones on the way.
    assert _norm(f"کتاب{ZWNJ}2") == "کتاب ۲"
    assert _norm(f"۲۰۲۴{ZWNJ}سال") == "۲۰۲۴ سال"
    assert _norm(f"۲۰۲۴{ZWNJ}۲۰۲۵") == "۲۰۲۴ ۲۰۲۵"


def test_the_compounds_persian_writes_as_one_word_are_joined() -> None:
    """A compound and a conjunction have the same shape.

    Only the table tells them apart: "من و تو" is two words, and "گفت‌و‌گو"
    is one.
    """
    assert _norm("گفت و گو") == f"گفت{ZWNJ}و{ZWNJ}گو"
    assert _norm(f"گفت{ZWNJ}و{ZWNJ}گو") == f"گفت{ZWNJ}و{ZWNJ}گو"
    assert _norm("گفت و گو کرد") == f"گفت{ZWNJ}و{ZWNJ}گو کرد"
    assert _norm("رفت و آمد") == f"رفت{ZWNJ}و{ZWNJ}آمد"
    assert _norm("باز و خرید") == "باز و خرید"
    assert _norm("من و تو") == "من و تو"
    assert _norm("او و من") == "او و من"


def test_the_zwnj_shapes_are_idempotent() -> None:
    """Every shape the cleanup touches has to settle in one pass."""
    shapes = (
        f"یه{ZWNJ} کتاب",
        f"یه{ZWNJ}",
        f"می{ZWNJ}{ZWNJ}رود",
        f"{ZWNJ}کتاب",
        f"کتاب{ZWNJ}",
        f"کتاب{ZWNJ}،",
        f"کووید{ZWNJ}۱۹",
    )
    for text in shapes:
        once = _norm(text)
        assert _norm(once) == once, (text, once)
