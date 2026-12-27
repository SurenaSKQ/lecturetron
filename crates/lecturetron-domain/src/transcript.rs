use serde::{Deserialize, Serialize};
use thiserror::Error;

/// A stable identifier for a segment across immutable transcript revisions.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SegmentId(String);

impl SegmentId {
    /// Creates an identifier from a stable, non-empty value.
    pub fn new(value: impl Into<String>) -> Option<Self> {
        let value = value.into();
        (!value.trim().is_empty()).then_some(Self(value))
    }

    /// Returns the serialized identifier value.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// One recognized token with absolute recording times.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Word {
    pub text: String,
    pub start_seconds: f64,
    pub end_seconds: f64,
    pub confidence: Option<f32>,
}

/// A transcript segment with optional engine-provided word detail.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub id: SegmentId,
    pub start_seconds: f64,
    pub end_seconds: f64,
    pub text: String,
    pub language_tag: Option<String>,
    pub speaker: Option<String>,
    pub confidence: Option<f32>,
    pub words: Vec<Word>,
}

impl Segment {
    /// Checks time, confidence, and word ordering before persistence or export.
    pub fn validate(&self) -> Result<(), DomainError> {
        validate_interval(self.start_seconds, self.end_seconds, "segment")?;
        validate_confidence(self.confidence, "segment")?;

        let mut previous_start = self.start_seconds;
        for (index, word) in self.words.iter().enumerate() {
            validate_interval(word.start_seconds, word.end_seconds, "word")?;
            validate_confidence(word.confidence, "word")?;
            if word.start_seconds < self.start_seconds || word.end_seconds > self.end_seconds {
                return Err(DomainError::WordOutsideSegment { index });
            }
            if word.start_seconds < previous_start {
                return Err(DomainError::WordsOutOfOrder { index });
            }
            previous_start = word.start_seconds;
        }

        Ok(())
    }
}

fn validate_interval(start: f64, end: f64, kind: &'static str) -> Result<(), DomainError> {
    if !start.is_finite() || !end.is_finite() || start < 0.0 || end < start {
        return Err(DomainError::InvalidInterval { kind, start, end });
    }
    Ok(())
}

fn validate_confidence(value: Option<f32>, kind: &'static str) -> Result<(), DomainError> {
    if let Some(value) = value
        && (!value.is_finite() || !(0.0..=1.0).contains(&value))
    {
        return Err(DomainError::InvalidConfidence { kind, value });
    }
    Ok(())
}

/// Invalid transcript data rejected before it reaches project storage.
#[derive(Debug, Error, PartialEq)]
pub enum DomainError {
    #[error("{kind} interval is invalid: {start} to {end} seconds")]
    InvalidInterval {
        kind: &'static str,
        start: f64,
        end: f64,
    },
    #[error("{kind} confidence must be between zero and one, received {value}")]
    InvalidConfidence { kind: &'static str, value: f32 },
    #[error("word {index} falls outside its segment")]
    WordOutsideSegment { index: usize },
    #[error("word {index} starts before the previous word")]
    WordsOutOfOrder { index: usize },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(words: Vec<Word>) -> Segment {
        Segment {
            id: SegmentId::new("seg-0001").expect("test ID is non-empty"),
            start_seconds: 1.0,
            end_seconds: 3.0,
            text: "درس lecture".to_owned(),
            language_tag: Some("fa".to_owned()),
            speaker: None,
            confidence: Some(0.92),
            words,
        }
    }

    #[test]
    fn accepts_ordered_mixed_script_word_timings() {
        let value = segment(vec![
            Word {
                text: "درس".to_owned(),
                start_seconds: 1.1,
                end_seconds: 1.5,
                confidence: Some(0.94),
            },
            Word {
                text: "lecture".to_owned(),
                start_seconds: 1.6,
                end_seconds: 2.1,
                confidence: Some(0.83),
            },
        ]);

        assert_eq!(value.validate(), Ok(()));
    }

    #[test]
    fn rejects_words_outside_the_segment() {
        let value = segment(vec![Word {
            text: "later".to_owned(),
            start_seconds: 2.8,
            end_seconds: 3.1,
            confidence: None,
        }]);

        assert_eq!(
            value.validate(),
            Err(DomainError::WordOutsideSegment { index: 0 })
        );
    }

    #[test]
    fn rejects_non_finite_confidence() {
        let value = segment(vec![Word {
            text: "bad".to_owned(),
            start_seconds: 1.2,
            end_seconds: 1.4,
            confidence: Some(f32::NAN),
        }]);

        assert!(matches!(
            value.validate(),
            Err(DomainError::InvalidConfidence { kind: "word", .. })
        ));
    }
}
