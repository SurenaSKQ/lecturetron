//! Stable inference boundary for local and remote ASR adapters.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use lecturetron_domain::{EngineDescriptor, Segment};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// JSON response shape requested from a compatible HTTP transcription server.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseFormat {
    /// Returns text with optional model-specific details and no required timing.
    Json,
    /// Requests segment and word timing where the server/model supports it.
    #[default]
    VerboseJson,
}

/// A bounded mono audio block after conversion to LectureTron's canonical format.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioBlock {
    pub block_id: String,
    pub start_seconds: f64,
    pub sample_rate_hz: u32,
    pub samples: Vec<f32>,
}

impl AudioBlock {
    /// Checks identity, sample rate, origin, and sample values.
    pub fn validate(&self) -> Result<(), InferenceError> {
        if self.block_id.trim().is_empty() {
            return Err(InferenceError::InvalidAudioBlock(
                "block identifier is empty".to_owned(),
            ));
        }
        if !self.start_seconds.is_finite() || self.start_seconds < 0.0 {
            return Err(InferenceError::InvalidAudioBlock(
                "block start time must be finite and non-negative".to_owned(),
            ));
        }
        if self.sample_rate_hz != 16_000 {
            return Err(InferenceError::UnsupportedSampleRate(self.sample_rate_hz));
        }
        if self.samples.iter().any(|sample| !sample.is_finite()) {
            return Err(InferenceError::InvalidAudioBlock(
                "audio contains a non-finite sample".to_owned(),
            ));
        }
        Ok(())
    }

    /// Returns the block duration in seconds.
    pub fn duration_seconds(&self) -> f64 {
        self.samples.len() as f64 / f64::from(self.sample_rate_hz)
    }
}

/// Shared decode controls that adapters can map to their native options.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecodeOptions {
    pub language_hint: Option<String>,
    pub translate_to_english: bool,
    pub hotwords: Vec<String>,
    /// Requests word-level times from adapters that can provide them for this model.
    pub word_timestamps: bool,
    /// Sampling temperature for adapters whose API exposes this control.
    pub temperature: Option<f32>,
    /// Ordered retry temperatures where an adapter supports fallback decoding.
    pub fallback_temperatures: Vec<f32>,
    pub beam_size: u32,
    pub best_of: u32,
}

/// Health information from an adapter after loading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineHealth {
    pub ready: bool,
    pub detail: Option<String>,
}

/// Cloneable cancellation signal that adapters can safely observe from native
/// inference callbacks and worker threads.
#[derive(Clone, Default)]
pub struct CancellationToken(Arc<AtomicBool>);

impl CancellationToken {
    /// Requests cancellation for all clones of this token.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Reports whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// Adapter interface used by workflow orchestration.
pub trait AsrEngine: Send {
    /// Returns the resolved engine and model identity.
    fn descriptor(&self) -> Option<&EngineDescriptor>;

    /// Loads model resources from the selected artifact path.
    fn load(&mut self, model_path: &Path) -> Result<(), InferenceError>;

    /// Transcribes one canonical block and returns absolute-time segments.
    fn transcribe(
        &mut self,
        audio: &AudioBlock,
        options: &DecodeOptions,
    ) -> Result<Vec<Segment>, InferenceError>;

    /// Transcribes a block with a cooperative cancellation predicate.
    ///
    /// Adapters that cannot interrupt an active model call may keep using
    /// [`AsrEngine::transcribe`]; the workflow will still stop at the next
    /// durable chunk boundary. Adapters with native cancellation can override
    /// this method to stop the active call.
    fn transcribe_with_cancellation(
        &mut self,
        audio: &AudioBlock,
        options: &DecodeOptions,
        cancellation: &CancellationToken,
    ) -> Result<Vec<Segment>, InferenceError> {
        if cancellation.is_cancelled() {
            return Err(InferenceError::Cancelled);
        }
        self.transcribe(audio, options)
    }

    /// Releases runtime resources held by the adapter.
    fn unload(&mut self) -> Result<(), InferenceError>;

    /// Reports whether this adapter can accept a transcription request.
    fn health(&self) -> EngineHealth;
}

/// Errors returned at the adapter boundary.
#[derive(Debug, Error)]
pub enum InferenceError {
    #[error("invalid audio block: {0}")]
    InvalidAudioBlock(String),
    #[error("unsupported sample rate: {0} Hz; expected 16000 Hz")]
    UnsupportedSampleRate(u32),
    #[error("model artifact was not found: {0}")]
    ModelNotFound(String),
    #[error("requested language is not supported: {0}")]
    UnsupportedLanguage(String),
    #[error("requested device is not supported by this adapter: {0}")]
    UnsupportedDevice(String),
    #[error("requested transcription task is not supported: {0}")]
    UnsupportedTask(String),
    #[error("engine is not loaded")]
    NotLoaded,
    #[error("inference was cancelled")]
    Cancelled,
    #[error(
        "inference ran out of memory: {0}. Reduce chunk size or other supported memory settings, select a smaller model, or retry on CPU"
    )]
    OutOfMemory(String),
    #[error("inference adapter failed: {0}")]
    Adapter(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn audio(samples: Vec<f32>) -> AudioBlock {
        AudioBlock {
            block_id: "chunk-0001".to_owned(),
            start_seconds: 15.0,
            sample_rate_hz: 16_000,
            samples,
        }
    }

    #[test]
    fn accepts_finite_canonical_audio_and_reports_duration() {
        let value = audio(vec![0.0; 32_000]);

        assert!(value.validate().is_ok());
        assert_eq!(value.duration_seconds(), 2.0);
    }

    #[test]
    fn cancellation_token_clones_share_the_cancellation_state() {
        let token = CancellationToken::default();
        let observer = token.clone();

        assert!(!observer.is_cancelled());
        token.cancel();
        assert!(observer.is_cancelled());
    }

    #[test]
    fn rejects_non_finite_audio_samples() {
        let value = audio(vec![0.0, f32::INFINITY]);

        assert!(matches!(
            value.validate(),
            Err(InferenceError::InvalidAudioBlock(_))
        ));
    }

    #[test]
    fn rejects_noncanonical_sample_rates() {
        let mut value = audio(vec![0.0]);
        value.sample_rate_hz = 48_000;

        assert_eq!(
            value.validate().err().map(|error| error.to_string()),
            Some("unsupported sample rate: 48000 Hz; expected 16000 Hz".to_owned())
        );
    }
}
