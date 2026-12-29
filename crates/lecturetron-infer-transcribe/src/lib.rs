//! Adapter for the multi-family transcribe.cpp GGUF runtime.

use std::path::Path;
#[cfg(feature = "native")]
use std::sync::OnceLock;

use lecturetron_domain::{DevicePreference, EngineDescriptor, ModelId, Segment};
use lecturetron_inference::{AsrEngine, AudioBlock, DecodeOptions, EngineHealth, InferenceError};

#[cfg(feature = "native")]
use lecturetron_domain::{
    ComputeApi, ComputeDevice, DeviceKind, EngineCapabilities, EngineId, LanguageSupport,
    SegmentId, TimingSupport, Word,
};
#[cfg(feature = "native")]
use transcribe_cpp::{
    Backend, Device, DeviceType, Model, ModelOptions, RunOptions, Session, Task, TimestampKind,
};

#[cfg(all(feature = "cuda", not(feature = "native")))]
compile_error!("transcribe-cpp CUDA support requires the native adapter feature");

#[cfg(all(feature = "vulkan", not(feature = "native")))]
compile_error!("transcribe-cpp Vulkan support requires the native adapter feature");

/// Adapter for GGUF model families supported by transcribe.cpp.
pub struct TranscribeCppEngine {
    model_id: ModelId,
    preference: DevicePreference,
    descriptor: Option<EngineDescriptor>,
    #[cfg(feature = "native")]
    model: Option<Model>,
    #[cfg(feature = "native")]
    session: Option<Session>,
}

impl TranscribeCppEngine {
    /// Creates an unloaded transcribe.cpp adapter for the selected model.
    pub fn new(model_id: ModelId, preference: DevicePreference) -> Self {
        Self {
            model_id,
            preference,
            descriptor: None,
            #[cfg(feature = "native")]
            model: None,
            #[cfg(feature = "native")]
            session: None,
        }
    }
}

impl AsrEngine for TranscribeCppEngine {
    fn descriptor(&self) -> Option<&EngineDescriptor> {
        self.descriptor.as_ref()
    }

    fn load(&mut self, model_path: &Path) -> Result<(), InferenceError> {
        #[cfg(feature = "native")]
        {
            if !model_path.is_file() {
                return Err(InferenceError::ModelNotFound(
                    model_path.display().to_string(),
                ));
            }
            initialize_backends()?;
            let devices = transcribe_cpp::devices();
            let (backend, device) = select_backend(&self.preference, &devices)?;
            let model = Model::load_with(
                model_path,
                &ModelOptions {
                    backend,
                    device,
                    ..ModelOptions::default()
                },
            )
            .map_err(adapter_error)?;
            let model_capabilities = model.capabilities().map_err(adapter_error)?;
            let device = model.device().map_err(adapter_error)?;
            let actual_compute_api = resolved_api(&model.backend(), &device);
            if !api_matches_preference(&self.preference, &actual_compute_api, &device) {
                return Err(InferenceError::UnsupportedDevice(format!(
                    "transcribe.cpp resolved {actual_compute_api:?} after a different device was requested"
                )));
            }
            let timing = timing_support(model_capabilities.max_timestamp_kind);
            let compute_apis = vec![actual_compute_api.clone()];
            self.descriptor = Some(EngineDescriptor {
                engine_id: EngineId::new("transcribe.cpp").ok_or_else(|| {
                    InferenceError::Adapter("empty transcribe.cpp engine identifier".to_owned())
                })?,
                engine_version: transcribe_cpp::compiled_version().to_owned(),
                model_id: self.model_id.clone(),
                model_revision: None,
                artifact_digest: None,
                quantization: None,
                actual_compute_api,
                capabilities: EngineCapabilities {
                    compute_apis,
                    language: LanguageSupport {
                        multilingual: model_capabilities.languages.len() > 1,
                        detection: model_capabilities.supports_language_detect,
                        language_tags: model_capabilities.languages,
                    },
                    timing,
                    max_window_seconds: (model_capabilities.max_audio_ms > 0).then(|| {
                        u32::try_from(model_capabilities.max_audio_ms.saturating_add(999) / 1000)
                            .unwrap_or(u32::MAX)
                    }),
                    hotwords: model.supports(transcribe_cpp::Feature::Vocabulary),
                    streaming: model_capabilities.supports_streaming,
                },
            });
            self.session = Some(model.session().map_err(adapter_error)?);
            self.model = Some(model);
            Ok(())
        }
        #[cfg(not(feature = "native"))]
        {
            let _ = model_path;
            Err(InferenceError::UnsupportedDevice(
                "transcribe.cpp support was not compiled into this build".to_owned(),
            ))
        }
    }

    fn transcribe(
        &mut self,
        audio: &AudioBlock,
        options: &DecodeOptions,
    ) -> Result<Vec<Segment>, InferenceError> {
        audio.validate()?;
        #[cfg(feature = "native")]
        {
            let model = self.model.as_ref().ok_or(InferenceError::NotLoaded)?;
            let session = self.session.as_mut().ok_or(InferenceError::NotLoaded)?;
            let capabilities = model.capabilities().map_err(adapter_error)?;
            if options.translate_to_english && !capabilities.supports_translate {
                return Err(InferenceError::UnsupportedTask(
                    "this transcribe.cpp model does not support translation".to_owned(),
                ));
            }
            let timestamps =
                requested_timestamps(options.word_timestamps, capabilities.max_timestamp_kind);
            let transcript = session
                .run(
                    &audio.samples,
                    &RunOptions {
                        task: if options.translate_to_english {
                            Task::Translate
                        } else {
                            Task::Transcribe
                        },
                        timestamps,
                        language: options.language_hint.clone(),
                        target_language: options.translate_to_english.then(|| "en".to_owned()),
                        vocabulary: options.hotwords.clone(),
                        ..RunOptions::default()
                    },
                )
                .map_err(adapter_error)?;
            Ok(transcript_segments(
                audio,
                transcript,
                options.language_hint.as_deref(),
            ))
        }
        #[cfg(not(feature = "native"))]
        {
            let _ = options;
            Err(InferenceError::UnsupportedDevice(
                "transcribe.cpp support was not compiled into this build".to_owned(),
            ))
        }
    }

    fn unload(&mut self) -> Result<(), InferenceError> {
        #[cfg(feature = "native")]
        {
            self.session = None;
            self.model = None;
        }
        self.descriptor = None;
        Ok(())
    }

    fn health(&self) -> EngineHealth {
        EngineHealth {
            ready: self.descriptor.is_some(),
            detail: Some(self.descriptor.as_ref().map_or_else(
                || {
                    format!(
                        "{} is not loaded; requested {:?}",
                        self.model_id.as_str(),
                        self.preference
                    )
                },
                |descriptor| {
                    format!(
                        "{} on {:?}",
                        descriptor.model_id.as_str(),
                        descriptor.actual_compute_api
                    )
                },
            )),
        }
    }
}

/// Enumerates devices registered by this adapter's compiled transcribe.cpp runtime.
#[cfg(feature = "native")]
pub fn available_devices() -> Result<Vec<ComputeDevice>, InferenceError> {
    initialize_backends()?;
    Ok(transcribe_cpp::devices()
        .iter()
        .map(compute_device)
        .collect())
}

/// Returns no native devices when this build excludes transcribe.cpp.
#[cfg(not(feature = "native"))]
pub fn available_devices() -> Result<Vec<lecturetron_domain::ComputeDevice>, InferenceError> {
    Ok(Vec::new())
}

#[cfg(feature = "native")]
static BACKENDS_INITIALIZED: OnceLock<Result<(), String>> = OnceLock::new();

#[cfg(feature = "native")]
fn initialize_backends() -> Result<(), InferenceError> {
    BACKENDS_INITIALIZED
        .get_or_init(|| transcribe_cpp::init_backends_default().map_err(|error| error.to_string()))
        .as_ref()
        .map(|_| ())
        .map_err(|error| {
            InferenceError::Adapter(format!(
                "transcribe.cpp backend initialization failed: {error}"
            ))
        })
}

#[cfg(feature = "native")]
fn adapter_error(error: impl std::fmt::Display) -> InferenceError {
    InferenceError::Adapter(error.to_string())
}

#[cfg(feature = "native")]
fn select_backend(
    preference: &DevicePreference,
    devices: &[Device],
) -> Result<(Backend, Option<Device>), InferenceError> {
    match preference {
        DevicePreference::Cpu => Ok((Backend::Cpu, None)),
        DevicePreference::Auto => {
            let preferred = devices
                .iter()
                .filter_map(|device| {
                    let rank = match device.kind.to_ascii_lowercase().as_str() {
                        "cuda" if cfg!(feature = "cuda") => 0,
                        "vulkan" if cfg!(feature = "vulkan") => 1,
                        _ => return None,
                    };
                    matches!(device.device_type, DeviceType::Gpu | DeviceType::Igpu)
                        .then_some((rank, device))
                })
                .min_by(|(left_rank, left), (right_rank, right)| {
                    left_rank
                        .cmp(right_rank)
                        .then_with(|| right.memory_total.cmp(&left.memory_total))
                        .then_with(|| left.description.cmp(&right.description))
                })
                .map(|(_, device)| device);
            if let Some(device) = preferred {
                Ok((backend_for_kind(&device.kind)?, Some(device.clone())))
            } else {
                Ok((Backend::Cpu, None))
            }
        }
        DevicePreference::Cuda { device_index } => {
            if !cfg!(feature = "cuda") {
                return Err(InferenceError::UnsupportedDevice(
                    "transcribe.cpp CUDA support was not compiled into this build".to_owned(),
                ));
            }
            let device = devices
                .iter()
                .find(|device| {
                    device.kind.eq_ignore_ascii_case("cuda")
                        && device.index.and_then(|index| u32::try_from(index).ok())
                            == Some(*device_index)
                })
                .ok_or_else(|| {
                    InferenceError::UnsupportedDevice(format!(
                        "CUDA device {device_index} was not found by transcribe.cpp"
                    ))
                })?;
            Ok((Backend::Cuda, Some(device.clone())))
        }
        DevicePreference::Vulkan { adapter_id } => {
            if !cfg!(feature = "vulkan") {
                return Err(InferenceError::UnsupportedDevice(
                    "transcribe.cpp Vulkan support was not compiled into this build".to_owned(),
                ));
            }
            let device = devices
                .iter()
                .filter(|device| device.kind.eq_ignore_ascii_case("vulkan"))
                .find(|device| {
                    adapter_id.as_ref().is_none_or(|requested| {
                        device.name == *requested
                            || device.description == *requested
                            || device.device_id.as_deref() == Some(requested.as_str())
                    })
                })
                .ok_or_else(|| {
                    InferenceError::UnsupportedDevice(match adapter_id {
                        Some(name) => {
                            format!("Vulkan adapter {name} was not found by transcribe.cpp")
                        }
                        None => "no Vulkan adapter was found by transcribe.cpp".to_owned(),
                    })
                })?;
            Ok((Backend::Vulkan, Some(device.clone())))
        }
    }
}

#[cfg(feature = "native")]
fn backend_for_kind(kind: &str) -> Result<Backend, InferenceError> {
    match kind.to_ascii_lowercase().as_str() {
        "cuda" if cfg!(feature = "cuda") => Ok(Backend::Cuda),
        "vulkan" if cfg!(feature = "vulkan") => Ok(Backend::Vulkan),
        _ => Err(InferenceError::UnsupportedDevice(format!(
            "transcribe.cpp backend {kind} was not compiled into this build"
        ))),
    }
}

#[cfg(feature = "native")]
fn resolved_api(backend: &str, device: &Device) -> ComputeApi {
    match backend.to_ascii_lowercase().as_str() {
        "cpu" => ComputeApi::Cpu,
        "cuda" => device
            .index
            .and_then(|index| u32::try_from(index).ok())
            .map_or_else(
                || ComputeApi::Other {
                    name: "CUDA device index unavailable".to_owned(),
                },
                |device_index| ComputeApi::Cuda { device_index },
            ),
        "vulkan" => ComputeApi::Vulkan {
            adapter_id: Some(device.description.clone()),
        },
        other => ComputeApi::Other {
            name: other.to_owned(),
        },
    }
}

#[cfg(feature = "native")]
fn api_matches_preference(
    preference: &DevicePreference,
    actual: &ComputeApi,
    device: &Device,
) -> bool {
    match (preference, actual) {
        (
            DevicePreference::Auto,
            ComputeApi::Cpu | ComputeApi::Cuda { .. } | ComputeApi::Vulkan { .. },
        ) => true,
        (DevicePreference::Cpu, ComputeApi::Cpu) => true,
        (
            DevicePreference::Cuda { device_index },
            ComputeApi::Cuda {
                device_index: actual,
            },
        ) => device_index == actual,
        (DevicePreference::Vulkan { adapter_id }, ComputeApi::Vulkan { adapter_id: actual }) => {
            adapter_id.as_ref().is_none_or(|requested| {
                actual.as_ref() == Some(requested)
                    || device.name == *requested
                    || device.device_id.as_deref() == Some(requested.as_str())
            })
        }
        _ => false,
    }
}

#[cfg(feature = "native")]
fn compute_device(device: &Device) -> ComputeDevice {
    let index = device.index.and_then(|index| u32::try_from(index).ok());
    let api = match device.kind.to_ascii_lowercase().as_str() {
        "cpu" => ComputeApi::Cpu,
        "cuda" => index.map_or_else(
            || ComputeApi::Other {
                name: "CUDA device index unavailable".to_owned(),
            },
            |device_index| ComputeApi::Cuda { device_index },
        ),
        "vulkan" => ComputeApi::Vulkan {
            adapter_id: Some(device.description.clone()),
        },
        other => ComputeApi::Other {
            name: other.to_owned(),
        },
    };
    let kind = match device.device_type {
        DeviceType::Cpu => DeviceKind::Cpu,
        DeviceType::Gpu => DeviceKind::DiscreteGpu,
        DeviceType::Igpu => DeviceKind::IntegratedGpu,
        DeviceType::Accel => DeviceKind::NeuralEngine,
        _ => DeviceKind::Unknown,
    };
    ComputeDevice {
        name: device.description.clone(),
        api,
        kind,
        driver: device.kind.clone(),
        total_memory_bytes: (device.memory_total > 0).then_some(device.memory_total),
        free_memory_bytes: (device.memory_free > 0).then_some(device.memory_free),
    }
}

#[cfg(feature = "native")]
fn timing_support(timestamp: TimestampKind) -> TimingSupport {
    match timestamp {
        TimestampKind::Word | TimestampKind::Token => TimingSupport::Word,
        TimestampKind::Segment => TimingSupport::Segment,
        TimestampKind::None => TimingSupport::None,
        _ => TimingSupport::None,
    }
}

#[cfg(feature = "native")]
fn requested_timestamps(request_words: bool, maximum: TimestampKind) -> TimestampKind {
    match (request_words, maximum) {
        (true, TimestampKind::Word | TimestampKind::Token) => TimestampKind::Word,
        (_, TimestampKind::Auto) => TimestampKind::Auto,
        (_, TimestampKind::Segment | TimestampKind::Word | TimestampKind::Token) => {
            TimestampKind::Segment
        }
        _ => TimestampKind::None,
    }
}

#[cfg(feature = "native")]
fn transcript_segments(
    audio: &AudioBlock,
    transcript: transcribe_cpp::Transcript,
    language_hint: Option<&str>,
) -> Vec<Segment> {
    let block_start = audio.start_seconds;
    let block_end = block_start + audio.duration_seconds();
    let transcribe_cpp::Transcript {
        text,
        language,
        segments,
        words: source_words,
        tokens,
        ..
    } = transcript;
    let language = language
        .filter(|language| !language.trim().is_empty())
        .or_else(|| language_hint.map(str::to_owned));
    let converted: Vec<_> = segments
        .into_iter()
        .enumerate()
        .map(|(index, source)| {
            let start_seconds = absolute_time(source.t0_ms, block_start, block_end);
            let end_seconds = absolute_time(source.t1_ms.max(source.t0_ms), block_start, block_end)
                .max(start_seconds);
            let first_word = usize::try_from(source.first_word).unwrap_or(0);
            let word_count = usize::try_from(source.n_words).unwrap_or(0);
            let words = source_words
                .get(first_word..first_word.saturating_add(word_count))
                .unwrap_or_default()
                .iter()
                .map(|word| {
                    let start = absolute_time(word.t0_ms, block_start, block_end);
                    let end = absolute_time(word.t1_ms.max(word.t0_ms), block_start, block_end)
                        .max(start);
                    Word {
                        text: word.text.clone(),
                        start_seconds: start.max(start_seconds),
                        end_seconds: end.min(end_seconds).max(start.max(start_seconds)),
                        confidence: token_confidence(&tokens, word.first_token, word.n_tokens),
                    }
                })
                .collect();
            Segment {
                id: SegmentId::new(format!("{}-{index:06}", audio.block_id))
                    .expect("audio block id is validated"),
                start_seconds,
                end_seconds,
                text: source.text,
                language_tag: language.clone(),
                speaker: (source.speaker_id >= 0).then(|| source.speaker_id.to_string()),
                confidence: token_confidence(&tokens, source.first_token, source.n_tokens),
                words,
            }
        })
        .collect();
    if converted.is_empty() {
        if text.trim().is_empty() {
            return converted;
        }
        return vec![Segment {
            id: SegmentId::new(format!("{}-000000", audio.block_id))
                .expect("audio block id is validated"),
            start_seconds: block_start,
            end_seconds: block_end,
            text,
            language_tag: language,
            speaker: None,
            confidence: None,
            words: Vec::new(),
        }];
    }
    converted
}

#[cfg(feature = "native")]
fn absolute_time(milliseconds: i64, offset: f64, block_end: f64) -> f64 {
    (offset + milliseconds.max(0) as f64 / 1000.0).clamp(offset, block_end)
}

#[cfg(feature = "native")]
fn token_confidence(tokens: &[transcribe_cpp::Token], first_token: i32, count: i32) -> Option<f32> {
    let start = usize::try_from(first_token).ok()?;
    let count = usize::try_from(count).ok()?;
    let end = start.checked_add(count)?;
    let probabilities: Vec<_> = tokens
        .get(start..end)?
        .iter()
        .filter_map(|token| {
            (token.p.is_finite() && (0.0..=1.0).contains(&token.p)).then_some(token.p)
        })
        .collect();
    (!probabilities.is_empty())
        .then(|| probabilities.iter().sum::<f32>() / probabilities.len() as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unloaded_adapter_reports_model_and_requested_device_without_claiming_readiness() {
        let model_id = ModelId::new("qwen3-asr-0.6b").expect("test model id");
        let engine =
            TranscribeCppEngine::new(model_id, DevicePreference::Vulkan { adapter_id: None });

        assert!(engine.descriptor().is_none());
        assert!(!engine.health().ready);
        assert!(engine.health().detail.unwrap().contains("qwen3-asr-0.6b"));
    }

    #[cfg(not(feature = "native"))]
    #[test]
    fn disabled_native_adapter_does_not_claim_available_devices_or_inference() {
        let model_id = ModelId::new("qwen3-asr-0.6b").expect("test model id");
        let mut engine = TranscribeCppEngine::new(model_id, DevicePreference::Cpu);
        let audio = AudioBlock {
            block_id: "chunk-0001".to_owned(),
            start_seconds: 0.0,
            sample_rate_hz: 16_000,
            samples: vec![0.0; 16],
        };

        assert!(available_devices().expect("device enumeration").is_empty());
        assert!(matches!(
            engine.transcribe(&audio, &DecodeOptions::default()),
            Err(InferenceError::UnsupportedDevice(_))
        ));
    }
}
