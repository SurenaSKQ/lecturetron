//! Deterministic multilingual text cleanup shared by transcription workflows.
//! Persian normalization follows the Python implementation's operation order
//! so combining repairs remain idempotent.

use lecturetron_config::{EffectiveConfig, PostprocessSettings};
use regex::{Regex, RegexBuilder};
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;

const ZWNJ: char = '\u{200c}';

/// Persian-focused normalization policy, including project-configured noise rules.
#[derive(Clone, Debug)]
pub struct PersianNormalizer {
    pub settings: PostprocessSettings,
    music_tag_patterns: Vec<Regex>,
    hallucination_patterns: Vec<Regex>,
}

impl Default for PersianNormalizer {
    fn default() -> Self {
        Self::with_settings(EffectiveConfig::default().postprocess)
    }
}

impl PersianNormalizer {
    pub fn with_settings(settings: PostprocessSettings) -> Self {
        let music_tag_patterns = compile_patterns(&settings.music_tag_patterns);
        let hallucination_patterns = compile_patterns(&settings.hallucination_patterns);
        Self {
            settings,
            music_tag_patterns,
            hallucination_patterns,
        }
    }

    /// Normalize text in the same sequence as the established Python path.
    pub fn normalize(&self, text: &str) -> String {
        if !self.settings.enabled || text.is_empty() {
            return text.to_owned();
        }
        let mut out: String = text.nfc().collect();
        if self.settings.strip_tatweel {
            out.retain(|ch| ch != '\u{0640}');
        }
        if self.settings.normalize_arabic_letters {
            out = normalize_letters(&out);
        }
        if self.settings.persian_digits {
            out = normalize_digits(&out);
        }
        out.retain(|ch| !is_invisible(ch));
        if self.settings.persian_normalize {
            out = normalize_punctuation(&out);
        }
        if self.settings.remove_fillers {
            for filler in &self.settings.filler_words {
                out = remove_filler(&out, filler);
            }
        }
        out.retain(|ch| !is_diacritic(ch));
        if self.settings.fix_half_space {
            out = fix_half_space_text(&out);
        }
        if self.settings.collapse_repeats {
            out = collapse_repeats(&out, self.settings.max_word_repeat as usize);
        }
        collapse_spaces(&out)
    }

    /// Filters empty, non-speech, and configured hallucination segments.
    pub fn should_drop(&self, text: &str) -> bool {
        let text = text.trim();
        if text.is_empty() {
            return true;
        }
        if self.settings.drop_music_tags && matches_any(text, &self.music_tag_patterns) {
            return true;
        }
        if self.settings.drop_hallucinations && matches_any(text, &self.hallucination_patterns) {
            return true;
        }
        if !text.chars().any(char::is_alphabetic) {
            return true;
        }
        self.settings.min_segment_chars > 0
            && text.chars().count() < self.settings.min_segment_chars as usize
    }
}

/// Splits sentence runs and long text at spaces, matching the Python export policy.
pub fn split_sentences(text: &str, max_chars: usize) -> Vec<String> {
    let chars: Vec<char> = text.trim().chars().collect();
    if chars.is_empty() {
        return Vec::new();
    }

    let mut parts = Vec::new();
    let mut current = String::new();
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        if ch.is_whitespace() {
            let sentence_ended = current
                .trim_end()
                .chars()
                .last()
                .is_some_and(|last| matches!(last, '.' | '!' | '?' | '؟' | '۔' | '…'));
            let mut next = index;
            while next < chars.len() && chars[next].is_whitespace() {
                next += 1;
            }
            if sentence_ended && next < chars.len() {
                let part = current.trim();
                if !part.is_empty() {
                    parts.push(part.to_owned());
                }
                current.clear();
                index = next;
                continue;
            }
        }
        current.push(ch);
        index += 1;
    }
    let part = current.trim();
    if !part.is_empty() {
        parts.push(part.to_owned());
    }

    let max_chars = max_chars.max(1);
    let mut result = Vec::new();
    for part in parts {
        let mut remaining = part;
        while remaining.chars().count() > max_chars {
            let cut = remaining
                .char_indices()
                .take(max_chars)
                .filter_map(|(byte_index, ch)| (ch == ' ').then_some(byte_index))
                .last();
            let Some(cut) = cut.filter(|cut| *cut > 0) else {
                break;
            };
            let left = remaining[..cut].trim();
            if !left.is_empty() {
                result.push(left.to_owned());
            }
            remaining = remaining[cut..].trim().to_owned();
        }
        if !remaining.is_empty() {
            result.push(remaining);
        }
    }
    result
}

fn compile_patterns(patterns: &[String]) -> Vec<Regex> {
    patterns
        .iter()
        .filter_map(|pattern| {
            RegexBuilder::new(pattern)
                .case_insensitive(true)
                .build()
                .ok()
        })
        .collect()
}

fn matches_any(text: &str, patterns: &[Regex]) -> bool {
    patterns.iter().any(|pattern| pattern.is_match(text))
}

pub fn normalize_letters(text: &str) -> String {
    text.chars()
        .map(|ch| match ch {
            '\u{064a}' | '\u{0649}' | '\u{0626}' => 'ی',
            '\u{0629}' | '\u{06c0}' | '\u{06d5}' => 'ه',
            '\u{0643}' => 'ک',
            '\u{0623}' | '\u{0625}' | '\u{0671}' => 'ا',
            '\u{0624}' => 'و',
            other => other,
        })
        .collect()
}

pub fn normalize_digits(text: &str) -> String {
    text.chars()
        .map(|ch| match ch {
            '0'..='9' => char::from_u32('۰' as u32 + (ch as u32 - '0' as u32)).unwrap_or(ch),
            '\u{0660}'..='\u{0669}' => {
                char::from_u32('۰' as u32 + (ch as u32 - '\u{0660}' as u32)).unwrap_or(ch)
            }
            other => other,
        })
        .collect()
}

pub fn strip_tatweel(text: &str) -> String {
    text.chars().filter(|&ch| ch != '\u{0640}').collect()
}

pub fn persian_ratio(text: &str) -> f64 {
    let persian = text.chars().filter(|&ch| is_arabic_letter(ch)).count();
    let total = text.chars().filter(|ch| ch.is_alphabetic()).count();
    if total == 0 {
        0.0
    } else {
        persian as f64 / total as f64
    }
}

pub fn is_persian(text: &str) -> bool {
    persian_ratio(text) > 0.35
}

pub fn fix_half_space(token: &str) -> String {
    if token.is_empty() || token.contains(ZWNJ) {
        return token.to_owned();
    }
    let chars: Vec<char> = token.chars().collect();
    let mut start = 0;
    while start < chars.len() && !is_token_char(chars[start]) {
        start += 1;
    }
    let mut end = chars.len();
    while end > start && !is_token_char(chars[end - 1]) {
        end -= 1;
    }
    let prefix: String = chars[..start].iter().collect();
    let mut core: String = chars[start..end].iter().collect();
    let suffix: String = chars[end..].iter().collect();
    if core.is_empty() || core.chars().any(|c| c.is_ascii_alphanumeric() || c == '_') {
        return token.to_owned();
    }
    for affix in ["نمی", "می", "همی", "بی"] {
        if core.starts_with(affix) && core.chars().count() > affix.chars().count() + 1 {
            let exceptions: &[&str] = match affix {
                "می" => &["میان", "میوه", "مینا", "میدان", "میراث", "میکروب"],
                "بی" => &["بیمار", "بیان", "بینا", "بیرون", "بیشتر", "بینش", "بیایید"],
                _ => &[],
            };
            if !exceptions.contains(&core.as_str()) {
                core.insert(affix.len(), ZWNJ);
                return format!("{prefix}{core}{suffix}");
            }
        }
    }
    for affix in ["های", "ها", "تر", "تری", "ای", "مان", "تان", "شان"] {
        if core.ends_with(affix)
            && core.chars().count() > affix.chars().count() + 2
            && !(affix == "تر" && ["بیشتر", "کمتر", "بهتر"].contains(&core.as_str()))
        {
            let at = core.len() - affix.len();
            core.insert(at, ZWNJ);
            break;
        }
    }
    format!("{prefix}{core}{suffix}")
}

pub fn fix_half_space_text(text: &str) -> String {
    let mut out = clean_zwnj(text);
    let tokens: Vec<&str> = out.split(' ').filter(|t| !t.is_empty()).collect();
    let mut fixed = Vec::with_capacity(tokens.len());
    for (i, token) in tokens.iter().enumerate() {
        let previous = i
            .checked_sub(1)
            .and_then(|idx| tokens.get(idx))
            .copied()
            .unwrap_or("");
        if ["و", "یا", "که", "را", "با", "از", "تا", "بر", "در"].contains(&edge_core(previous))
            || token.contains(ZWNJ)
        {
            fixed.push((*token).to_owned());
        } else {
            fixed.push(fix_half_space(token));
        }
    }
    out = fixed.join(" ");
    for (pattern, replacement) in compound_patterns().iter() {
        out = pattern
            .replace_all(&out, |captures: &regex::Captures<'_>| {
                let boundary = captures.get(1).map_or("", |matched| matched.as_str());
                format!("{boundary}{replacement}")
            })
            .into_owned();
    }
    out
}

fn compound_patterns() -> &'static [(Regex, &'static str)] {
    static PATTERNS: LazyLock<Vec<(Regex, &'static str)>> = LazyLock::new(|| {
        [
            ("گفت", "و", "گو", "گفت‌و‌گو"),
            ("رفت", "و", "آمد", "رفت‌و‌آمد"),
            ("باز", "و", "خرد", "باز‌و‌خرد"),
            ("داد", "و", "ستان", "داد‌و‌ستان"),
            ("گیر", "و", "دار", "گیر‌و‌دار"),
            ("شست", "و", "شکن", "شست‌و‌شکن"),
        ]
        .into_iter()
        .map(|(first, conjunction, last, replacement)| {
            let phrase = [first, conjunction, last].join(r"[\x{200c}\s]*");
            let pattern = format!(r"(^|[^\w])({phrase})");
            (
                Regex::new(&pattern).expect("compound regex is a valid static pattern"),
                replacement,
            )
        })
        .collect()
    });
    PATTERNS.as_slice()
}

fn edge_core(token: &str) -> &str {
    token.trim_matches(|ch: char| !(ch.is_alphanumeric() || is_persian_char(ch) || ch == ZWNJ))
}

fn clean_zwnj(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    for (index, &ch) in chars.iter().enumerate() {
        if ch != ZWNJ {
            out.push(ch);
            continue;
        }
        let prev = index.checked_sub(1).and_then(|i| chars.get(i)).copied();
        let next = chars.get(index + 1).copied();
        if prev.is_some_and(|c| c.is_ascii_digit() || ('۰'..='۹').contains(&c))
            || next.is_some_and(|c| c.is_ascii_digit() || ('۰'..='۹').contains(&c))
        {
            out.push(' ');
        } else if prev.is_some_and(is_joinable)
            && next.is_some_and(is_joinable)
            && !out.ends_with(ZWNJ)
        {
            out.push(ZWNJ);
        }
    }
    out
}

fn normalize_punctuation(text: &str) -> String {
    let mut out = text.replace("...", "…");
    out = out
        .chars()
        .map(|c| match c {
            ',' | '，' => '،',
            ';' => '؛',
            '?' | '？' => '؟',
            '%' => '٪',
            '！' => '!',
            '。' => '.',
            other => other,
        })
        .collect();
    collapse_punctuation(&out)
}

fn collapse_punctuation(text: &str) -> String {
    let mut out = String::new();
    for ch in text.chars() {
        if matches!(ch, '،' | '!' | '?' | '؟') && out.ends_with(ch) {
            continue;
        }
        out.push(ch);
    }
    out
}

fn remove_filler(text: &str, filler: &str) -> String {
    if filler.trim().is_empty() {
        return text.to_owned();
    }
    let filler = filler.trim();
    text.split_whitespace()
        .filter_map(|token| {
            if token == filler {
                None
            } else if let Some(rest) = token
                .strip_prefix(filler)
                .and_then(|rest| rest.strip_prefix(ZWNJ))
            {
                (!rest.is_empty()).then_some(rest)
            } else {
                Some(token)
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn collapse_repeats(text: &str, max_repeat: usize) -> String {
    let threshold = max_repeat.saturating_sub(1).max(1);
    let chars: Vec<char> = text.chars().collect();
    let mut folded = String::with_capacity(text.len());
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        let mut end = index + 1;
        while end < chars.len() && chars[end] == ch {
            end += 1;
        }
        let count = end - index;
        let keep = if count > threshold { 1 } else { count };
        folded.extend(std::iter::repeat_n(ch, keep));
        index = end;
    }
    let mut result = Vec::new();
    for token in folded.split_whitespace() {
        if result.last().copied() != Some(token) {
            result.push(token);
        }
    }
    result.join(" ")
}

fn collapse_spaces(text: &str) -> String {
    let mut out = String::new();
    let mut whitespace = false;
    for ch in text.chars() {
        if matches!(ch, ' ' | '\t' | '\r' | '\n' | '\u{00a0}') {
            whitespace = true;
        } else {
            if whitespace
                && !out.is_empty()
                && !is_punctuation(ch)
                && !matches!(out.chars().last(), Some('(' | '[' | '{' | '«'))
            {
                out.push(' ');
            }
            whitespace = false;
            out.push(ch);
        }
    }
    collapse_punctuation(&out).trim().to_owned()
}

fn is_punctuation(ch: char) -> bool {
    matches!(
        ch,
        '،' | '؛' | '؟' | '!' | '.' | ',' | ':' | ')' | ']' | '}' | '…'
    )
}
fn is_invisible(ch: char) -> bool {
    matches!(ch, '\u{200b}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' | '\u{feff}')
}
fn is_diacritic(ch: char) -> bool {
    matches!(ch as u32, 0x064b..=0x0655 | 0x0670)
}
fn is_arabic_letter(ch: char) -> bool {
    matches!(ch as u32, 0x0621..=0x063a | 0x0641..=0x064a | 0x066e..=0x06d3 | 0x06fa..=0x06ff)
}
fn is_persian_char(ch: char) -> bool {
    matches!(ch as u32, 0x0600..=0x06ff | 0xfb50..=0xfdff | 0xfe70..=0xfeff | 0x200c)
}
fn is_joinable(ch: char) -> bool {
    ch.is_alphanumeric()
        || matches!(ch as u32, 0x0621..=0x063a | 0x0641..=0x064a | 0x066e..=0x06d3 | 0x06f0..=0x06ff)
}
fn is_token_char(ch: char) -> bool {
    ch.is_alphanumeric() || is_persian_char(ch) || ch == '_'
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_and_digits_match_python_golden_cases() {
        assert_eq!(
            normalize_letters("كتاب كبير مكة أحمد ة"),
            "کتاب کبیر مکه احمد ه"
        );
        assert_eq!(normalize_letters("بزرگ گربه غبار"), "بزرگ گربه غبار");
        assert_eq!(
            normalize_digits("سال ۱۴۰۳ و 2024 ٠١٢"),
            "سال ۱۴۰۳ و ۲۰۲۴ ۰۱۲"
        );
    }

    #[test]
    fn shared_python_normalization_goldens_match_rust() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../testdata/persian-normalization-golden-v1.json"
        ))
        .expect("shared Persian normalization fixture is valid JSON");
        assert_eq!(fixture["schema_version"].as_u64(), Some(1));
        for case in fixture["cases"].as_array().expect("fixture cases") {
            let name = case["name"].as_str().expect("case name");
            let input = case["input"].as_str().expect("case input");
            let expected = case["expected"].as_str().expect("expected output");
            let mut settings = serde_json::to_value(EffectiveConfig::default().postprocess)
                .expect("default settings serialize");
            if let Some(overrides) = case.get("settings").and_then(serde_json::Value::as_object) {
                settings
                    .as_object_mut()
                    .expect("settings are an object")
                    .extend(overrides.clone());
            }
            let settings = serde_json::from_value(settings).expect("case settings are valid");
            let normalizer = PersianNormalizer::with_settings(settings);
            let actual = normalizer.normalize(input);
            assert_eq!(actual, expected, "{name}");
            assert_eq!(
                normalizer.normalize(&actual),
                actual,
                "{name} is idempotent"
            );
        }
    }

    #[test]
    fn repairs_half_spaces_without_touching_latin_or_exceptions() {
        assert_eq!(fix_half_space("میرود"), "می‌رود");
        assert_eq!(fix_half_space("کتابها"), "کتاب‌ها");
        assert_eq!(fix_half_space("میهای"), "می‌های");
        assert_eq!(fix_half_space("میان"), "میان");
        assert_eq!(fix_half_space("normal_word"), "normal_word");
    }

    #[test]
    fn normalizes_mixed_persian_text_and_is_idempotent() {
        let normalizer = PersianNormalizer::default();
        for (input, expected) in [
            ("مي روم به خانة ك", "می روم به خانه ک"),
            ("سلام, خوب؟", "سلام، خوب؟"),
            ("سلام... خوبم", "سلام… خوبم"),
            ("یه این کتاب را خواندم", "این کتاب را خواندم"),
            ("یه‌کتاب را خواندم", "کتاب را خواندم"),
            ("موووود خوب خوب خوب خوب", "مود خوب"),
            ("بله！ راستی。", "بله! راستی."),
        ] {
            let actual = normalizer.normalize(input);
            assert_eq!(actual, expected, "input {input:?}");
            assert_eq!(
                normalizer.normalize(&actual),
                actual,
                "not idempotent: {input:?}"
            );
        }
    }

    #[test]
    fn matches_python_zwnj_and_mixed_script_regressions() {
        let normalizer = PersianNormalizer::default();
        let zwnj = ZWNJ;
        for (input, expected) in [
            ("میگردد", format!("می{zwnj}گردد")),
            ("نمیگویم", format!("نمی{zwnj}گویم")),
            ("میرود می‌رود", format!("می{zwnj}رود")),
            ("کتابها کتاب‌ها", format!("کتاب{zwnj}ها")),
            ("نمیکنیم نمی‌کنیم", format!("نمی{zwnj}کنیم")),
            ("میهای", format!("می{zwnj}های")),
            ("بیهای", format!("بی{zwnj}های")),
            ("میABC", "میABC".to_owned()),
            ("کووید‌۱۹", "کووید ۱۹".to_owned()),
            ("۲۰۲۴‌سال", "۲۰۲۴ سال".to_owned()),
            ("یه‌کتاب را خواندم", "کتاب را خواندم".to_owned()),
            ("یه‌ کتاب را خواندم", "کتاب را خواندم".to_owned()),
            ("می‌‌رود", format!("می{zwnj}رود")),
            ("‌کتاب", "کتاب".to_owned()),
            ("کتاب‌،", "کتاب،".to_owned()),
            ("گفت و گو", format!("گفت{zwnj}و{zwnj}گو")),
            ("رفت و آمد", format!("رفت{zwnj}و{zwnj}آمد")),
            ("من و تو", "من و تو".to_owned()),
            ("بله！ راستی。", "بله! راستی.".to_owned()),
            ("wait... what", "wait… what".to_owned()),
        ] {
            let actual = normalizer.normalize(input);
            assert_eq!(actual, expected, "input {input:?}");
            assert_eq!(normalizer.normalize(&actual), actual, "input {input:?}");
        }
        assert_eq!(fix_half_space_text("می2024"), "می2024");
    }

    #[test]
    fn normalization_is_idempotent_for_generated_zwnj_shapes() {
        let normalizer = PersianNormalizer::default();
        let stems = [
            "می‌رود",
            "میرود",
            "کتاب‌ها",
            "کتابها",
            "نمی‌کنیم",
            "همی",
            "بیهای",
            "می‌‌رود",
            "کووید‌۱۹",
            "میABC",
        ];
        let tails = ["", "،", ".", "!", "؟"];
        for length in 1..=4 {
            for seed in 0..400 {
                let mut words = Vec::with_capacity(length);
                for index in 0..length {
                    let stem = stems[(seed * 7 + index * 3) % stems.len()];
                    let punctuation = tails[(seed + index * 2) % tails.len()];
                    words.push(format!("{stem}{punctuation}"));
                }
                let input = words.join(" ");
                let once = normalizer.normalize(&input);
                assert_eq!(normalizer.normalize(&once), once, "input {input:?}");
            }
        }
    }

    #[test]
    fn detects_persian_by_letter_ratio() {
        assert!(is_persian("این یک متن فارسی است"));
        assert!(!is_persian("this is english"));
        assert!(!is_persian("فارسی это русский язык"));
        assert!(!is_persian("فارسی école européenne"));
        assert_eq!(persian_ratio("123 …"), 0.0);
    }

    #[test]
    fn disabled_normalization_preserves_original_text() {
        let mut config = PersianNormalizer::default();
        config.settings.enabled = false;
        assert_eq!(config.normalize("كتاب 2024"), "كتاب 2024");
    }

    #[test]
    fn drops_non_speech_tags_punctuation_and_too_short_segments() {
        let normalizer = PersianNormalizer::default();
        assert!(normalizer.should_drop(""));
        assert!(normalizer.should_drop("[silence]"));
        assert!(normalizer.should_drop("[MUSIC]"));
        assert!(normalizer.should_drop("!!!"));
        assert!(normalizer.should_drop("123"));
        assert!(!normalizer.should_drop("درس"));
        assert!(!normalizer.should_drop("добрый"));
        assert!(!normalizer.should_drop("école"));
        assert!(!normalizer.should_drop("你好"));

        let mut settings = EffectiveConfig::default().postprocess;
        settings.min_segment_chars = 4;
        let normalizer = PersianNormalizer::with_settings(settings);
        assert!(normalizer.should_drop("Hi"));
        assert!(!normalizer.should_drop("Hello"));
    }

    #[test]
    fn shared_python_sentence_split_goldens_match_rust() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../testdata/sentence-split-golden-v1.json"
        ))
        .expect("shared sentence split fixture is valid JSON");
        assert_eq!(fixture["schema_version"].as_u64(), Some(1));

        for case in fixture["cases"].as_array().expect("fixture cases") {
            let name = case["name"].as_str().expect("case name");
            let input = case["input"].as_str().expect("case input");
            let max_chars = case["max_chars"].as_u64().expect("maximum length") as usize;
            let expected: Vec<String> =
                serde_json::from_value(case["expected"].clone()).expect("expected sentence pieces");
            assert_eq!(split_sentences(input, max_chars), expected, "{name}");
        }
    }
}
