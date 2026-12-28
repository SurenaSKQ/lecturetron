//! Memory-bounded multilingual transcript scoring for model evaluation.

use lecturetron_language::{normalize_digits, normalize_letters};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use thiserror::Error;
use unicode_normalization::UnicodeNormalization;

/// Errors while loading an evaluation corpus or its score files.
#[derive(Debug, Error)]
pub enum EvalError {
    #[error("could not read {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("could not parse evaluation manifest {path}: {source}")]
    Manifest {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("evaluation manifest {0} names no items")]
    NoItems(PathBuf),
    #[error("evaluation manifest item {index} {reason}")]
    InvalidItem { index: usize, reason: &'static str },
    #[error("evaluation manifest has duplicate item id {0:?}")]
    DuplicateItemId(String),
    #[error("no evaluation item was scored")]
    NoScores,
}

/// One corpus recording and its hand-corrected transcript.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalItem {
    pub id: String,
    pub audio: PathBuf,
    pub reference: PathBuf,
    pub language: String,
    pub seconds: f64,
    pub notes: String,
}

/// A corpus manifest and the paths it names.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalSet {
    pub name: String,
    pub root: PathBuf,
    pub items: Vec<EvalItem>,
}

/// One scored corpus item.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ItemScore {
    pub substitutions: usize,
    pub deletions: usize,
    pub insertions: usize,
    pub reference_chars: usize,
    pub hypothesis_chars: usize,
    pub cer: f64,
}

impl ItemScore {
    /// Total character-level edits in this item.
    pub fn distance(self) -> usize {
        self.substitutions + self.deletions + self.insertions
    }
}

/// Scores for available corpus hypotheses and their reference-weighted mean.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CorpusScore {
    pub name: String,
    pub items: Vec<NamedItemScore>,
    pub skipped_items: Vec<String>,
    pub language_scores: Vec<LanguageScore>,
    pub mean_cer: f64,
    pub mean_wer: f64,
}

/// Reference-weighted aggregate for one language in a corpus.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LanguageScore {
    pub language: String,
    pub items: usize,
    pub reference_chars: usize,
    pub reference_words: usize,
    pub mean_cer: f64,
    pub mean_wer: f64,
}

/// A corpus item identifier and its score.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NamedItemScore {
    pub item: String,
    pub language: String,
    pub seconds: f64,
    pub notes: String,
    #[serde(flatten)]
    pub score: ItemScore,
    pub word_score: WordErrorScore,
}

/// Word edit counts and normalized lengths for one reference/hypothesis pair.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct WordErrorScore {
    pub substitutions: usize,
    pub deletions: usize,
    pub insertions: usize,
    pub reference_words: usize,
    pub hypothesis_words: usize,
    pub wer: f64,
}

impl WordErrorScore {
    /// Total number of word edits in the selected optimal alignment.
    pub fn distance(self) -> usize {
        self.substitutions + self.deletions + self.insertions
    }
}

#[derive(Deserialize)]
struct Manifest {
    name: Option<String>,
    #[serde(default)]
    item: Vec<ManifestItem>,
}

#[derive(Deserialize)]
struct ManifestItem {
    id: String,
    audio: String,
    reference: String,
    #[serde(default = "default_language")]
    language: String,
    #[serde(default)]
    seconds: f64,
    #[serde(default)]
    notes: String,
}

fn default_language() -> String {
    "fa".to_owned()
}

/// Loads a TOML evaluation manifest; item paths are relative to the manifest.
pub fn load_eval_set(manifest_path: impl AsRef<Path>) -> Result<EvalSet, EvalError> {
    let path = manifest_path.as_ref();
    let text = fs::read_to_string(path).map_err(|source| EvalError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let manifest: Manifest = toml::from_str(&text).map_err(|source| EvalError::Manifest {
        path: path.to_path_buf(),
        source,
    })?;
    if manifest.item.is_empty() {
        return Err(EvalError::NoItems(path.to_path_buf()));
    }
    let root = path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let mut ids = HashSet::with_capacity(manifest.item.len());
    let mut items = Vec::with_capacity(manifest.item.len());
    for (index, item) in manifest.item.into_iter().enumerate() {
        let id = item.id.trim();
        if id.is_empty() {
            return Err(EvalError::InvalidItem {
                index: index + 1,
                reason: "has an empty id",
            });
        }
        if id == "."
            || id == ".."
            || id.ends_with('.')
            || !id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
        {
            return Err(EvalError::InvalidItem {
                index: index + 1,
                reason: "id must contain only letters, digits, dot, dash, or underscore",
            });
        }
        if !ids.insert(id.to_owned()) {
            return Err(EvalError::DuplicateItemId(id.to_owned()));
        }
        if item.audio.trim().is_empty() || item.reference.trim().is_empty() {
            return Err(EvalError::InvalidItem {
                index: index + 1,
                reason: "needs both audio and reference paths",
            });
        }
        items.push(EvalItem {
            id: id.to_owned(),
            audio: root.join(item.audio),
            reference: root.join(item.reference),
            language: item.language,
            seconds: item.seconds,
            notes: item.notes,
        });
    }
    Ok(EvalSet {
        name: manifest.name.unwrap_or_else(|| {
            root.file_name()
                .and_then(|value| value.to_str())
                .unwrap_or("evaluation")
                .to_owned()
        }),
        root,
        items,
    })
}

/// Reads a reference, dropping blank lines and comment lines beginning with `#`.
pub fn read_reference(path: impl AsRef<Path>) -> Result<String, EvalError> {
    let path = path.as_ref();
    let text = fs::read_to_string(path).map_err(|source| EvalError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n"))
}

/// Scores named corpus items, skipping hypotheses that are not present.
pub fn score_corpus(
    corpus: &EvalSet,
    hypothesis_dir: impl AsRef<Path>,
    only_item: Option<&str>,
) -> Result<CorpusScore, EvalError> {
    let hypothesis_dir = hypothesis_dir.as_ref();
    let mut items = Vec::new();
    let mut skipped_items = Vec::new();
    for item in &corpus.items {
        if only_item.is_some_and(|selected| selected != item.id) {
            continue;
        }
        let hypothesis_path = hypothesis_dir.join(format!("{}.txt", item.id));
        if !hypothesis_path.is_file() {
            skipped_items.push(item.id.clone());
            continue;
        }
        let reference = read_reference(&item.reference)?;
        let hypothesis = fs::read_to_string(&hypothesis_path).map_err(|source| EvalError::Io {
            path: hypothesis_path,
            source,
        })?;
        let score = character_error_rate(&reference, &hypothesis);
        let word_score = word_error_rate(&reference, &hypothesis);
        items.push(NamedItemScore {
            item: item.id.clone(),
            language: item.language.clone(),
            seconds: item.seconds,
            notes: item.notes.clone(),
            score: ItemScore {
                substitutions: score.substitutions,
                deletions: score.deletions,
                insertions: score.insertions,
                reference_chars: score.reference_chars,
                hypothesis_chars: score.hypothesis_chars,
                cer: score.cer,
            },
            word_score,
        });
    }
    if items.is_empty() {
        return Err(EvalError::NoScores);
    }
    let mut by_language: BTreeMap<String, Vec<&NamedItemScore>> = BTreeMap::new();
    for item in &items {
        by_language
            .entry(item.language.clone())
            .or_default()
            .push(item);
    }
    let language_scores: Vec<LanguageScore> = by_language
        .iter()
        .map(|(language, language_items)| {
            let (reference_chars, character_distance, reference_words, word_distance) =
                aggregate_counts(language_items);
            LanguageScore {
                language: language.clone(),
                items: language_items.len(),
                reference_chars,
                reference_words,
                mean_cer: rate(character_distance, reference_chars),
                mean_wer: rate(word_distance, reference_words),
            }
        })
        .collect();
    let all_items: Vec<&NamedItemScore> = items.iter().collect();
    let (reference_chars, character_distance, reference_words, word_distance) =
        aggregate_counts(&all_items);
    Ok(CorpusScore {
        name: corpus.name.clone(),
        items,
        skipped_items,
        language_scores,
        mean_cer: rate(character_distance, reference_chars),
        mean_wer: rate(word_distance, reference_words),
    })
}

fn aggregate_counts(items: &[&NamedItemScore]) -> (usize, usize, usize, usize) {
    items.iter().fold((0, 0, 0, 0), |totals, item| {
        (
            totals.0 + item.score.reference_chars,
            totals.1 + item.score.distance(),
            totals.2 + item.word_score.reference_words,
            totals.3 + item.word_score.distance(),
        )
    })
}

fn rate(distance: usize, reference: usize) -> f64 {
    if reference == 0 {
        0.0
    } else {
        distance as f64 / reference as f64
    }
}

/// Character edit counts and normalized lengths for one reference/hypothesis pair.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct CerScore {
    pub substitutions: usize,
    pub deletions: usize,
    pub insertions: usize,
    pub reference_chars: usize,
    pub hypothesis_chars: usize,
    pub cer: f64,
}

impl CerScore {
    /// Total number of character edits in the selected optimal alignment.
    pub fn distance(self) -> usize {
        self.substitutions + self.deletions + self.insertions
    }
}

/// Applies the shared multilingual scoring rules without editing transcript output.
///
/// Compatibility forms are folded first. Arabic/Persian letter and digit
/// variants, diacritics, punctuation, spaces, invisible controls, tatweel,
/// and ZWNJ are excluded from comparison.
pub fn normalize_for_scoring(text: &str) -> String {
    let compatible: String = text.nfkc().collect();
    let visible: String = compatible
        .chars()
        .filter(|ch| !is_invisible(*ch) && *ch != '\u{0640}')
        .collect();
    let letters = normalize_letters(&visible);
    let digits = normalize_digits(&letters);
    let mut normalized = String::with_capacity(digits.len());
    for ch in digits.chars() {
        if ch == '\u{200c}' || is_diacritic(ch) {
            continue;
        }
        if ch.is_alphanumeric() || ch == '_' {
            append_casefold(ch, &mut normalized);
        }
    }
    normalized
}

/// Scores a hypothesis against a reference using a linear-space alignment.
pub fn character_error_rate(reference: &str, hypothesis: &str) -> CerScore {
    let reference: Vec<char> = normalize_for_scoring(reference).chars().collect();
    let hypothesis: Vec<char> = normalize_for_scoring(hypothesis).chars().collect();
    let mut counts = EditCounts::default();
    align(&reference, &hypothesis, &mut counts);
    let cer = if reference.is_empty() {
        f64::from(!hypothesis.is_empty())
    } else {
        counts.distance() as f64 / reference.len() as f64
    };
    CerScore {
        substitutions: counts.substitutions,
        deletions: counts.deletions,
        insertions: counts.insertions,
        reference_chars: reference.len(),
        hypothesis_chars: hypothesis.len(),
        cer,
    }
}

/// Scores word-level edits after applying the shared Persian scoring rules.
/// Whitespace separates tokens; punctuation and script variants are normalized
/// within each token using the same policy as character error rate.
pub fn word_error_rate(reference: &str, hypothesis: &str) -> WordErrorScore {
    let reference = scoring_words(reference);
    let hypothesis = scoring_words(hypothesis);
    let mut counts = EditCounts::default();
    align(&reference, &hypothesis, &mut counts);
    let wer = if reference.is_empty() {
        f64::from(!hypothesis.is_empty())
    } else {
        counts.distance() as f64 / reference.len() as f64
    };
    WordErrorScore {
        substitutions: counts.substitutions,
        deletions: counts.deletions,
        insertions: counts.insertions,
        reference_words: reference.len(),
        hypothesis_words: hypothesis.len(),
        wer,
    }
}

fn scoring_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(normalize_for_scoring)
        .filter(|word| !word.is_empty())
        .collect()
}

#[derive(Default)]
struct EditCounts {
    substitutions: usize,
    deletions: usize,
    insertions: usize,
}

impl EditCounts {
    fn distance(&self) -> usize {
        self.substitutions + self.deletions + self.insertions
    }
}

fn append_casefold(ch: char, output: &mut String) {
    match ch {
        'ß' | 'ẞ' => output.push_str("ss"),
        'ς' => output.push('σ'),
        other => output.extend(other.to_lowercase()),
    }
}

fn is_invisible(ch: char) -> bool {
    matches!(
        ch,
        '\u{200b}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}'
            | '\u{2066}'..='\u{2069}' | '\u{feff}'
    )
}

fn is_diacritic(ch: char) -> bool {
    matches!(ch, '\u{064b}'..='\u{0655}' | '\u{0670}')
}

fn align<T: PartialEq>(reference: &[T], hypothesis: &[T], counts: &mut EditCounts) {
    match (reference.len(), hypothesis.len()) {
        (0, _) => counts.insertions += hypothesis.len(),
        (_, 0) => counts.deletions += reference.len(),
        (1, _) => {
            let target = &reference[0];
            let position = hypothesis.iter().position(|ch| ch == target).unwrap_or(0);
            if &hypothesis[position] == target {
                counts.insertions += hypothesis.len() - 1;
            } else {
                counts.substitutions += 1;
                counts.insertions += hypothesis.len() - 1;
            }
        }
        (_, 1) => {
            let target = &hypothesis[0];
            let position = reference.iter().position(|ch| ch == target).unwrap_or(0);
            if &reference[position] == target {
                counts.deletions += reference.len() - 1;
            } else {
                counts.substitutions += 1;
                counts.deletions += reference.len() - 1;
            }
        }
        _ => {
            let half = reference.len() / 2;
            let forward = forward_row(&reference[..half], hypothesis);
            let backward = backward_row(&reference[half..], hypothesis);
            let split = (0..=hypothesis.len())
                .min_by_key(|index| forward[*index] + backward[*index])
                .unwrap_or(0);
            drop(forward);
            drop(backward);
            align(&reference[..half], &hypothesis[..split], counts);
            align(&reference[half..], &hypothesis[split..], counts);
        }
    }
}

fn forward_row<T: PartialEq>(reference: &[T], hypothesis: &[T]) -> Vec<usize> {
    let mut row: Vec<usize> = (0..=hypothesis.len()).collect();
    for (row_index, ref_char) in reference.iter().enumerate() {
        let mut next = Vec::with_capacity(hypothesis.len() + 1);
        next.push(row_index + 1);
        for (column, hyp_char) in hypothesis.iter().enumerate() {
            let substitution = row[column] + usize::from(ref_char != hyp_char);
            let deletion = row[column + 1] + 1;
            let insertion = next[column] + 1;
            next.push(substitution.min(deletion).min(insertion));
        }
        row = next;
    }
    row
}

fn backward_row<T: PartialEq>(reference: &[T], hypothesis: &[T]) -> Vec<usize> {
    let mut row: Vec<usize> = (0..=hypothesis.len()).rev().collect();
    for (offset, ref_char) in reference.iter().rev().enumerate() {
        let mut next = vec![0; hypothesis.len() + 1];
        next[hypothesis.len()] = offset + 1;
        for column in (0..hypothesis.len()).rev() {
            let substitution = row[column + 1] + usize::from(ref_char != &hypothesis[column]);
            let deletion = row[column] + 1;
            let insertion = next[column + 1] + 1;
            next[column] = substitution.min(deletion).min(insertion);
        }
        row = next;
    }
    row
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignores_persian_spelling_and_formatting_variants() {
        assert_eq!(
            normalize_for_scoring("كِتاب ۲۰۲۴‌، ي‏"),
            normalize_for_scoring("کتاب2024ی")
        );
    }

    #[test]
    fn reports_substitutions_deletions_and_insertions() {
        let score = character_error_rate("سلام", "سلم!ا");

        assert_eq!(score.substitutions, 0);
        assert_eq!(score.deletions, 1);
        assert_eq!(score.insertions, 1);
        assert_eq!(score.reference_chars, 4);
        assert_eq!(score.hypothesis_chars, 4);
        assert_eq!(score.cer, 0.5);
    }

    #[test]
    fn word_error_rate_normalizes_persian_variants_and_counts_token_edits() {
        let equivalent = word_error_rate("كِتاب‌ها ٢٠٢٤", "کتاب‌ها 2024!");
        assert_eq!(equivalent.wer, 0.0);
        assert_eq!(equivalent.reference_words, 2);

        let edited = word_error_rate("سلام به همه", "سلام جهان");
        assert_eq!(edited.substitutions, 1);
        assert_eq!(edited.deletions, 1);
        assert_eq!(edited.insertions, 0);
        assert_eq!(edited.reference_words, 3);
        assert_eq!(edited.hypothesis_words, 2);
        assert!((edited.wer - (2.0 / 3.0)).abs() < f64::EPSILON);
    }

    #[test]
    fn returns_the_expected_empty_reference_scores() {
        assert_eq!(character_error_rate("", "").cer, 0.0);
        assert_eq!(character_error_rate("", "سلام").cer, 1.0);
    }

    #[test]
    fn alignment_distance_matches_dynamic_programming_for_small_inputs() {
        let samples = ["", "a", "b", "aa", "ab", "ba", "bb", "aba", "bab"];
        for reference in samples {
            for hypothesis in samples {
                let score = character_error_rate(reference, hypothesis);
                assert_eq!(score.distance(), oracle_distance(reference, hypothesis));
            }
        }
    }

    #[test]
    fn loads_manifest_paths_relative_to_manifest_and_scores_available_items() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let manifest = directory.path().join("manifest.toml");
        let references = directory.path().join("items");
        let hypotheses = directory.path().join("hypotheses");
        fs::create_dir_all(&references).expect("reference directory");
        fs::create_dir_all(&hypotheses).expect("hypothesis directory");
        fs::write(
            &manifest,
            r#"name = "fixture"
[[item]]
id = "one"
audio = "items/audio.wav"
reference = "items/reference.txt"
language = "fa"
seconds = 12.0
[[item]]
id = "two"
audio = "items/other.wav"
reference = "items/other-reference.txt"
"#,
        )
        .expect("write manifest");
        fs::write(references.join("reference.txt"), "# notes\nسلام\n").expect("write reference");
        fs::write(hypotheses.join("one.txt"), "سلام").expect("write hypothesis");

        let corpus = load_eval_set(&manifest).expect("load fixture manifest");
        let scores = score_corpus(&corpus, &hypotheses, None).expect("score fixture corpus");

        assert_eq!(corpus.items[0].audio, references.join("audio.wav"));
        assert_eq!(scores.items.len(), 1);
        assert_eq!(scores.skipped_items, vec!["two"]);
        assert_eq!(scores.mean_cer, 0.0);
    }

    #[test]
    fn reports_reference_weighted_scores_per_language() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let manifest = directory.path().join("manifest.toml");
        let references = directory.path().join("references");
        let hypotheses = directory.path().join("hypotheses");
        fs::create_dir_all(&references).expect("reference directory");
        fs::create_dir_all(&hypotheses).expect("hypothesis directory");
        fs::write(
            &manifest,
            r#"name = "mixed-language"
[[item]]
id = "fa-item"
audio = "fa.wav"
reference = "references/fa.txt"
language = "fa"
[[item]]
id = "en-item"
audio = "en.wav"
reference = "references/en.txt"
language = "en"
"#,
        )
        .expect("write mixed-language manifest");
        fs::write(references.join("fa.txt"), "سلام").expect("write Persian reference");
        fs::write(references.join("en.txt"), "cat").expect("write English reference");
        fs::write(hypotheses.join("fa-item.txt"), "سلا").expect("write Persian hypothesis");
        fs::write(hypotheses.join("en-item.txt"), "cat").expect("write English hypothesis");

        let corpus = load_eval_set(&manifest).expect("load mixed-language manifest");
        let scores = score_corpus(&corpus, &hypotheses, None).expect("score mixed-language items");

        assert_eq!(scores.language_scores.len(), 2);
        assert_eq!(scores.language_scores[0].language, "en");
        assert_eq!(scores.language_scores[0].mean_cer, 0.0);
        assert_eq!(scores.language_scores[0].mean_wer, 0.0);
        assert_eq!(scores.language_scores[1].language, "fa");
        assert_eq!(scores.language_scores[1].mean_cer, 0.25);
        assert_eq!(scores.language_scores[1].mean_wer, 1.0);
        assert_eq!(scores.mean_cer, 1.0 / 7.0);
        assert_eq!(scores.mean_wer, 0.5);
    }

    #[test]
    fn rejects_duplicate_manifest_item_ids() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let manifest = directory.path().join("manifest.toml");
        fs::write(
            &manifest,
            r#"[[item]]
id = "same"
audio = "a.wav"
reference = "a.txt"
[[item]]
id = "same"
audio = "b.wav"
reference = "b.txt"
"#,
        )
        .expect("write manifest");

        assert!(matches!(
            load_eval_set(manifest),
            Err(EvalError::DuplicateItemId(id)) if id == "same"
        ));
    }

    #[test]
    fn rejects_item_ids_that_could_escape_the_hypothesis_directory() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let manifest = directory.path().join("manifest.toml");
        fs::write(
            &manifest,
            r#"[[item]]
id = "../outside"
audio = "a.wav"
reference = "a.txt"
"#,
        )
        .expect("write manifest");

        assert!(matches!(
            load_eval_set(manifest),
            Err(EvalError::InvalidItem { index: 1, .. })
        ));
    }

    fn oracle_distance(reference: &str, hypothesis: &str) -> usize {
        let reference: Vec<char> = normalize_for_scoring(reference).chars().collect();
        let hypothesis: Vec<char> = normalize_for_scoring(hypothesis).chars().collect();
        let mut row: Vec<usize> = (0..=hypothesis.len()).collect();
        for (index, ref_char) in reference.iter().enumerate() {
            let mut next = Vec::with_capacity(hypothesis.len() + 1);
            next.push(index + 1);
            for (column, hyp_char) in hypothesis.iter().enumerate() {
                next.push(
                    (row[column] + usize::from(ref_char != hyp_char))
                        .min(row[column + 1] + 1)
                        .min(next[column] + 1),
                );
            }
            row = next;
        }
        *row.last().unwrap_or(&0)
    }
}
