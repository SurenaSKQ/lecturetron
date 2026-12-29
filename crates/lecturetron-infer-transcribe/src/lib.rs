//! Adapter for the multi-family transcribe.cpp GGUF runtime.

use std::path::Path;
#[cfg(feature = "native")]
use std::sync::OnceLock;
#[cfg(feature = "native")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "native")]
use std::time::Duration;

use lecturetron_domain::{DevicePreference, EngineDescriptor, ModelId, Segment};
use lecturetron_inference::{
    AsrEngine, AudioBlock, CancellationToken, DecodeOptions, EngineHealth, InferenceError,
};

#[cfg(feature = "native")]
use lecturetron_domain::{
    ComputeApi, ComputeDevice, DeviceKind, EngineCapabilities, EngineId, EngineSetting,
    LanguageSupport, SegmentId, TimingSupport, Word,
};
#[cfg(feature = "native")]
use transcribe_cpp::{
    Backend, Device, DeviceType, ExtSlot, Model, ModelOptions, RunExtension, RunOptions, Session,
    Task, TimestampKind, WhisperRunOptions,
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

    #[cfg(feature = "native")]
    fn transcribe_native(
        &mut self,
        audio: &AudioBlock,
        options: &DecodeOptions,
        cancellation: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<Vec<Segment>, InferenceError> {
        audio.validate()?;
        if cancellation.is_some_and(|is_cancelled| is_cancelled()) {
            return Err(InferenceError::Cancelled);
        }
        let model = self.model.as_ref().ok_or(InferenceError::NotLoaded)?;
        let session = self.session.as_mut().ok_or(InferenceError::NotLoaded)?;
        let capabilities = model.capabilities().map_err(adapter_error)?;
        if let Some(language) = options.language_hint.as_deref()
            && !language_is_supported(language, &capabilities.languages)
        {
            return Err(InferenceError::UnsupportedLanguage(language.to_owned()));
        }
        if options.translate_to_english && !capabilities.supports_translate {
            return Err(InferenceError::UnsupportedTask(
                "this transcribe.cpp model does not support translation".to_owned(),
            ));
        }
        let run_options = RunOptions {
            task: if options.translate_to_english {
                Task::Translate
            } else {
                Task::Transcribe
            },
            timestamps: requested_timestamps(
                options.word_timestamps,
                capabilities.max_timestamp_kind,
            ),
            language: options.language_hint.clone(),
            target_language: options.translate_to_english.then(|| "en".to_owned()),
            family: whisper_run_extension(model, options),
            vocabulary: options.hotwords.clone(),
            ..RunOptions::default()
        };
        let transcript = if let Some(is_cancelled) = cancellation {
            let native_token = transcribe_cpp::CancelToken::new();
            session.set_cancel_token(&native_token);
            let result = run_with_native_cancellation(&native_token, is_cancelled, || {
                session
                    .run(&audio.samples, &run_options)
                    .map_err(adapter_error)
            });
            let aborted = native_token.is_cancelled() || session.was_aborted();
            session.clear_cancel_token();
            if aborted {
                return Err(InferenceError::Cancelled);
            }
            result?
        } else {
            session
                .run(&audio.samples, &run_options)
                .map_err(adapter_error)?
        };
        transcript_segments(audio, transcript, options.language_hint.as_deref())
    }
}

#[cfg(feature = "native")]
fn whisper_run_extension(model: &Model, options: &DecodeOptions) -> Option<RunExtension> {
    let supported = model.accepts_ext(
        ExtSlot::Run,
        transcribe_cpp::sys::TRANSCRIBE_EXT_KIND_WHISPER_RUN,
    );
    whisper_run_extension_if_supported(options, supported)
}

#[cfg(feature = "native")]
fn whisper_run_extension_if_supported(
    options: &DecodeOptions,
    supported: bool,
) -> Option<RunExtension> {
    if !supported {
        return None;
    }
    Some(RunExtension::Whisper(WhisperRunOptions {
        temperature: options.temperature,
        temperature_inc: fallback_temperature_increment(
            options.temperature,
            &options.fallback_temperatures,
        ),
        ..WhisperRunOptions::default()
    }))
}

#[cfg(feature = "native")]
fn fallback_temperature_increment(base: Option<f32>, values: &[f32]) -> Option<f32> {
    let base = base?;
    let [first, second, rest @ ..] = values else {
        return None;
    };
    if !base.is_finite() || !first.is_finite() || !second.is_finite() {
        return None;
    }
    let tolerance = 0.0001_f32;
    if (base - first).abs() > tolerance {
        return None;
    }
    let increment = second - first;
    if increment <= 0.0 {
        return None;
    }
    let mut previous = *second;
    for value in rest {
        if !value.is_finite() || ((*value - previous) - increment).abs() > tolerance {
            return None;
        }
        previous = *value;
    }
    Some(increment)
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
                    supports_translation: Some(model_capabilities.supports_translate),
                    timing,
                    max_window_seconds: (model_capabilities.max_audio_ms > 0).then(|| {
                        u32::try_from(model_capabilities.max_audio_ms.saturating_add(999) / 1000)
                            .unwrap_or(u32::MAX)
                    }),
                    hotwords: model.supports(transcribe_cpp::Feature::Vocabulary),
                    streaming: model_capabilities.supports_streaming,
                    settings: if model.accepts_ext(
                        ExtSlot::Run,
                        transcribe_cpp::sys::TRANSCRIBE_EXT_KIND_WHISPER_RUN,
                    ) {
                        vec![
                            EngineSetting::Temperature,
                            EngineSetting::FallbackTemperatures,
                        ]
                    } else {
                        Vec::new()
                    },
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
        #[cfg(feature = "native")]
        {
            self.transcribe_native(audio, options, None)
        }
        #[cfg(not(feature = "native"))]
        {
            let _ = audio;
            let _ = options;
            Err(InferenceError::UnsupportedDevice(
                "transcribe.cpp support was not compiled into this build".to_owned(),
            ))
        }
    }

    fn transcribe_with_cancellation(
        &mut self,
        audio: &AudioBlock,
        options: &DecodeOptions,
        cancellation: &CancellationToken,
    ) -> Result<Vec<Segment>, InferenceError> {
        #[cfg(feature = "native")]
        {
            let is_cancelled = || cancellation.is_cancelled();
            self.transcribe_native(audio, options, Some(&is_cancelled))
        }
        #[cfg(not(feature = "native"))]
        {
            if cancellation.is_cancelled() {
                Err(InferenceError::Cancelled)
            } else {
                self.transcribe(audio, options)
            }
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
fn adapter_error(error: transcribe_cpp::Error) -> InferenceError {
    match error {
        transcribe_cpp::Error::OutOfMemory(message) => InferenceError::OutOfMemory(message),
        other => InferenceError::Adapter(other.to_string()),
    }
}

#[cfg(feature = "native")]
fn language_is_supported(requested: &str, supported: &[String]) -> bool {
    if supported.is_empty() {
        return true;
    }
    let requested = requested.trim();
    let requested_base = requested.split(['-', '_']).next().unwrap_or_default();
    supported.iter().any(|candidate| {
        let candidate_base = candidate.split(['-', '_']).next().unwrap_or_default();
        candidate.eq_ignore_ascii_case(requested)
            || candidate_base.eq_ignore_ascii_case(requested_base)
    })
}

#[cfg(feature = "native")]
fn run_with_native_cancellation<T>(
    native_token: &transcribe_cpp::CancelToken,
    is_cancelled: &(dyn Fn() -> bool + Sync),
    run: impl FnOnce() -> Result<T, InferenceError>,
) -> Result<T, InferenceError> {
    let finished = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let watcher_token = native_token.clone();
        let finished_ref = &finished;
        let watcher = scope.spawn(move || {
            while !finished_ref.load(Ordering::Acquire) {
                if is_cancelled() {
                    watcher_token.cancel();
                    return;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        });
        let result = run();
        finished.store(true, Ordering::Release);
        watcher.join().map_err(|_| {
            InferenceError::Adapter(
                "transcribe.cpp cancellation watcher stopped unexpectedly".to_owned(),
            )
        })?;
        result
    })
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
    match normalized_backend_kind(backend).as_str() {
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
fn normalized_backend_kind(backend: &str) -> String {
    backend
        .trim()
        .to_ascii_lowercase()
        .trim_end_matches(|character: char| character.is_ascii_digit())
        .to_owned()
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
        used_memory_bytes: device.memory_total.checked_sub(device.memory_free),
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
) -> Result<Vec<Segment>, InferenceError> {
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
            Ok(Segment {
                id: segment_id(&audio.block_id, index)?,
                start_seconds,
                end_seconds,
                text: source.text,
                language_tag: language.clone(),
                speaker: (source.speaker_id >= 0).then(|| source.speaker_id.to_string()),
                confidence: token_confidence(&tokens, source.first_token, source.n_tokens),
                words,
            })
        })
        .collect::<Result<Vec<_>, InferenceError>>()?;
    if converted.is_empty() {
        if text.trim().is_empty() {
            return Ok(converted);
        }
        return Ok(vec![Segment {
            id: segment_id(&audio.block_id, 0)?,
            start_seconds: block_start,
            end_seconds: block_end,
            text,
            language_tag: language,
            speaker: None,
            confidence: None,
            words: Vec::new(),
        }]);
    }
    Ok(converted)
}

#[cfg(feature = "native")]
fn segment_id(block_id: &str, index: usize) -> Result<SegmentId, InferenceError> {
    SegmentId::new(format!("{block_id}-{index:06}")).ok_or_else(|| {
        InferenceError::InvalidAudioBlock("segment identifier could not be created".to_owned())
    })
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
    let (sum, count) = tokens
        .get(start..end)?
        .iter()
        .filter_map(|token| {
            (token.p.is_finite() && (0.0..=1.0).contains(&token.p)).then_some(token.p)
        })
        .fold((0.0_f32, 0_usize), |(sum, count), probability| {
            (sum + probability, count + 1)
        });
    (count > 0).then(|| sum / count as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "native")]
    #[test]
    fn numbered_backend_names_keep_their_compute_api() {
        assert_eq!(normalized_backend_kind("Vulkan0"), "vulkan");
        assert_eq!(normalized_backend_kind("CUDA12"), "cuda");
        assert_eq!(normalized_backend_kind(" CPU "), "cpu");
        assert_eq!(normalized_backend_kind("other-backend"), "other-backend");
    }

    #[cfg(feature = "native")]
    #[test]
    fn native_out_of_memory_errors_keep_their_recovery_category() {
        let error = adapter_error(transcribe_cpp::Error::OutOfMemory(
            "Vulkan allocation failed".to_owned(),
        ));

        assert!(matches!(&error, InferenceError::OutOfMemory(_)));
        assert!(error.to_string().contains("Reduce chunk size"));
    }

    #[cfg(feature = "native")]
    #[test]
    fn fallback_temperature_schedule_maps_only_regular_ascending_steps() {
        assert_eq!(
            fallback_temperature_increment(Some(0.0), &[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
            Some(0.2)
        );
        assert_eq!(fallback_temperature_increment(Some(0.0), &[0.0]), None);
        assert_eq!(
            fallback_temperature_increment(Some(0.1), &[0.0, 0.2, 0.4]),
            None
        );
        assert_eq!(
            fallback_temperature_increment(Some(0.0), &[0.0, 0.2, 0.5]),
            None
        );
        assert_eq!(
            fallback_temperature_increment(Some(f32::NAN), &[0.0, 0.2]),
            None
        );
    }

    #[cfg(feature = "native")]
    #[test]
    fn whisper_temperature_extension_is_only_attached_when_model_accepts_it() {
        let options = DecodeOptions {
            temperature: Some(0.0),
            fallback_temperatures: vec![0.0, 0.2, 0.4],
            ..DecodeOptions::default()
        };
        assert!(whisper_run_extension_if_supported(&options, false).is_none());
        let Some(RunExtension::Whisper(whisper)) =
            whisper_run_extension_if_supported(&options, true)
        else {
            panic!("supported model receives Whisper run options");
        };
        assert_eq!(whisper.temperature, Some(0.0));
        assert_eq!(whisper.temperature_inc, Some(0.2));
    }

    #[cfg(feature = "native")]
    fn audio_block(block_id: &str) -> AudioBlock {
        AudioBlock {
            block_id: block_id.to_owned(),
            start_seconds: 10.0,
            sample_rate_hz: 16_000,
            samples: vec![0.0; 32_000],
        }
    }

    #[cfg(feature = "native")]
    #[test]
    fn native_cancel_token_tracks_external_cancellation_during_a_running_call() {
        let external_cancel = AtomicBool::new(false);
        let native_token = transcribe_cpp::CancelToken::new();
        let observer = native_token.clone();
        let acknowledged = run_with_native_cancellation(
            &native_token,
            &|| external_cancel.load(Ordering::Acquire),
            || {
                external_cancel.store(true, Ordering::Release);
                let deadline = std::time::Instant::now() + Duration::from_secs(1);
                while !observer.is_cancelled() && std::time::Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Ok(observer.is_cancelled())
            },
        )
        .expect("cancellation watcher completes");

        assert!(acknowledged);
        assert!(native_token.is_cancelled());
    }

    #[cfg(feature = "native")]
    #[test]
    fn language_hints_follow_model_capabilities_and_allow_regional_tags() {
        let qwen_languages = vec!["fa".to_owned(), "en".to_owned()];
        let parakeet_languages = vec!["en".to_owned(), "pt".to_owned()];

        assert!(language_is_supported("fa", &qwen_languages));
        assert!(language_is_supported("pt-BR", &parakeet_languages));
        assert!(!language_is_supported("fa", &parakeet_languages));
        assert!(language_is_supported("fa", &[]));
    }

    #[test]
    fn unloaded_adapter_reports_model_and_requested_device_without_claiming_readiness() {
        let model_id = ModelId::new("qwen3-asr-0.6b").expect("test model id");
        let engine =
            TranscribeCppEngine::new(model_id, DevicePreference::Vulkan { adapter_id: None });

        assert!(engine.descriptor().is_none());
        assert!(!engine.health().ready);
        assert!(engine.health().detail.unwrap().contains("qwen3-asr-0.6b"));
    }

    #[cfg(feature = "native")]
    #[test]
    fn transcript_conversion_offsets_segment_times_and_preserves_block_identity() {
        let transcript = transcribe_cpp::Transcript {
            segments: vec![transcribe_cpp::Segment {
                t0_ms: 500,
                t1_ms: 1_500,
                text: "spoken text".to_owned(),
                ..transcribe_cpp::Segment::default()
            }],
            language: Some("en".to_owned()),
            ..transcribe_cpp::Transcript::default()
        };

        let segments = transcript_segments(&audio_block("chunk-0007"), transcript, None)
            .expect("valid transcript conversion");

        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].id.as_str(), "chunk-0007-000000");
        assert_eq!(segments[0].start_seconds, 10.5);
        assert_eq!(segments[0].end_seconds, 11.5);
        assert_eq!(segments[0].text, "spoken text");
        assert_eq!(segments[0].language_tag.as_deref(), Some("en"));
    }

    #[cfg(feature = "native")]
    #[test]
    fn transcript_conversion_preserves_text_when_engine_omits_segment_records() {
        let transcript = transcribe_cpp::Transcript {
            text: "complete fallback text".to_owned(),
            language: Some("fa".to_owned()),
            ..transcribe_cpp::Transcript::default()
        };

        let segments = transcript_segments(&audio_block("chunk-0008"), transcript, None)
            .expect("valid fallback conversion");

        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, "complete fallback text");
        assert_eq!(segments[0].start_seconds, 10.0);
        assert_eq!(segments[0].end_seconds, 12.0);
        assert_eq!(segments[0].language_tag.as_deref(), Some("fa"));
    }

    #[cfg(feature = "native")]
    #[test]
    fn confidence_averaging_skips_invalid_token_probabilities() {
        let tokens = [
            transcribe_cpp::Token {
                p: 0.6,
                ..transcribe_cpp::Token::default()
            },
            transcribe_cpp::Token {
                p: f32::NAN,
                ..transcribe_cpp::Token::default()
            },
            transcribe_cpp::Token {
                p: 0.8,
                ..transcribe_cpp::Token::default()
            },
        ];

        let confidence = token_confidence(&tokens, 0, 3).expect("valid probabilities");
        assert!((confidence - 0.7).abs() < f32::EPSILON);
        assert_eq!(token_confidence(&tokens, 3, 0), None);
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
