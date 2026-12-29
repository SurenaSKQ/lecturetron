//! wavo adapter for CPU and explicitly selected Vulkan devices.

#[cfg(windows)]
mod windows_memory;

#[cfg(feature = "hub")]
use std::ops::ControlFlow;
use std::path::Path;
#[cfg(feature = "hub")]
use std::path::PathBuf;

use lecturetron_domain::{
    ComputeApi, ComputeDevice, DeviceKind, DevicePreference, EngineCapabilities, EngineDescriptor,
    EngineId, EngineSetting, LanguageSupport, ModelId, Segment, SegmentId, TimingSupport, Word,
};
use lecturetron_inference::{AsrEngine, AudioBlock, DecodeOptions, EngineHealth, InferenceError};
#[cfg(feature = "hub")]
use serde::Serialize;
use wavo::{Api, Backend, Model, Options};

/// Model metadata exposed by wavo's pinned local catalog.
#[cfg(feature = "hub")]
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "hub", derive(Serialize))]
pub struct WavoModelSummary {
    pub id: String,
    pub family: String,
    pub maker: String,
    pub languages: String,
    pub language_tags: Vec<String>,
    pub artifact_bytes: u64,
    pub supports_persian: bool,
    pub word_timing: bool,
    pub hotwords: bool,
    pub qualified: bool,
    pub repository: String,
    pub file_name: String,
    pub source_card: String,
}

/// Enumerates devices through the same runtime used by this adapter.
pub fn available_devices() -> Result<Vec<ComputeDevice>, InferenceError> {
    wavo::devices()
        .map(|devices| {
            #[cfg(windows)]
            let memory_by_name = windows_memory::snapshot();
            devices
                .into_iter()
                .map(|device| {
                    #[cfg(windows)]
                    let (total_memory_bytes, free_memory_bytes, used_memory_bytes) = memory_by_name
                        .get(&windows_memory::normalize_name(&device.name))
                        .map(|snapshot| {
                            (
                                snapshot.total_bytes,
                                snapshot.free_bytes,
                                snapshot.used_bytes,
                            )
                        })
                        .unwrap_or((None, None, None));
                    #[cfg(not(windows))]
                    let (total_memory_bytes, free_memory_bytes, used_memory_bytes) =
                        (None, None, None);
                    ComputeDevice {
                        name: device.name,
                        api: match device.api {
                            Api::Cpu => ComputeApi::Cpu,
                            Api::Vulkan => ComputeApi::Vulkan { adapter_id: None },
                            Api::Dx12 => ComputeApi::Dx12 { adapter_id: None },
                            Api::Metal => ComputeApi::Metal { adapter_id: None },
                            Api::CoreMl => ComputeApi::CoreMl,
                            _ => ComputeApi::Other {
                                name: format!("{:?}", device.api),
                            },
                        },
                        kind: match device.kind {
                            wavo::DeviceKind::DiscreteGpu => DeviceKind::DiscreteGpu,
                            wavo::DeviceKind::IntegratedGpu => DeviceKind::IntegratedGpu,
                            wavo::DeviceKind::SoftwareGpu => DeviceKind::SoftwareGpu,
                            wavo::DeviceKind::OtherGpu => DeviceKind::OtherGpu,
                            wavo::DeviceKind::Cpu => DeviceKind::Cpu,
                            wavo::DeviceKind::NeuralEngine => DeviceKind::NeuralEngine,
                            _ => DeviceKind::Unknown,
                        },
                        driver: device.driver,
                        total_memory_bytes,
                        free_memory_bytes,
                        used_memory_bytes,
                    }
                })
                .collect()
        })
        .map_err(adapter_error)
}

/// Lists wavo model entries without downloading their artifacts.
#[cfg(feature = "hub")]
pub fn available_models() -> Vec<WavoModelSummary> {
    wavo::hub::MODELS
        .iter()
        .filter(|model| !model.diarization() && !model.vad())
        .map(|model| WavoModelSummary {
            id: model.name.to_owned(),
            family: model.family.to_owned(),
            maker: model.maker.to_owned(),
            languages: model.languages.to_owned(),
            language_tags: model.langs.iter().map(|tag| (*tag).to_owned()).collect(),
            artifact_bytes: model.size,
            supports_persian: model.langs.contains(&"fa"),
            word_timing: model.word_times(),
            hotwords: model.hotwords(),
            qualified: false,
            repository: model.repo(),
            file_name: model.file(),
            source_card: model.card.to_owned(),
        })
        .collect()
}

/// Pulls one pinned catalog model into wavo's Hugging Face-compatible cache.
#[cfg(feature = "hub")]
pub fn fetch_model_artifact(
    model_id: &str,
    cache_dir: impl AsRef<Path>,
) -> Result<PathBuf, InferenceError> {
    fetch_model_artifact_with_progress(model_id, cache_dir, |_, _| {})
}

/// Pulls one pinned catalog model and reports its transfer progress in bytes.
#[cfg(feature = "hub")]
pub fn fetch_model_artifact_with_progress(
    model_id: &str,
    cache_dir: impl AsRef<Path>,
    mut progress: impl FnMut(u64, u64),
) -> Result<PathBuf, InferenceError> {
    fetch_model_artifact_with_control(model_id, cache_dir, |done, total| {
        progress(done, total);
        true
    })
}

/// Pulls one pinned catalog model and stops when the callback returns `false`.
#[cfg(feature = "hub")]
pub fn fetch_model_artifact_with_control(
    model_id: &str,
    cache_dir: impl AsRef<Path>,
    mut progress: impl FnMut(u64, u64) -> bool,
) -> Result<PathBuf, InferenceError> {
    wavo::hub::Hub::at(cache_dir.as_ref().to_path_buf())
        .prepare(false)
        .pull(model_id, |state| {
            if progress(state.done, state.total) {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            }
        })
        .map_err(adapter_error)
}

/// Runs GGUF speech models through wavo's CPU or wgpu-backed GPU implementation.
pub struct WavoEngine {
    model_id: ModelId,
    preference: DevicePreference,
    model: Option<Model>,
    descriptor: Option<EngineDescriptor>,
}

impl WavoEngine {
    /// Creates an unloaded adapter for a known model catalog identifier.
    pub fn new(model_id: ModelId, preference: DevicePreference) -> Self {
        Self {
            model_id,
            preference,
            model: None,
            descriptor: None,
        }
    }

    fn requested_backend(&self) -> Result<Backend, InferenceError> {
        match &self.preference {
            DevicePreference::Auto => {
                let devices = wavo::devices().map_err(adapter_error)?;
                let candidates: Vec<_> = devices
                    .iter()
                    .enumerate()
                    .filter_map(|(index, device)| {
                        (device.api == Api::Vulkan)
                            .then_some((index, wavo_device_kind(device.kind)))
                    })
                    .collect();
                match preferred_vulkan_index(&candidates) {
                    Some(index) => Ok(Backend::GpuAt(index)),
                    None => Ok(Backend::Cpu),
                }
            }
            DevicePreference::Cpu => Ok(Backend::Cpu),
            DevicePreference::Cuda { device_index } => Err(InferenceError::UnsupportedDevice(
                format!("wavo does not provide CUDA device {device_index}"),
            )),
            DevicePreference::Vulkan { adapter_id } => {
                let devices = wavo::devices().map_err(adapter_error)?;
                let candidate = devices
                    .iter()
                    .enumerate()
                    .filter(|(_, device)| device.api == Api::Vulkan)
                    .find(|(_, device)| {
                        adapter_id
                            .as_ref()
                            .is_none_or(|requested| device.name == *requested)
                    });
                let Some((index, _)) = candidate else {
                    return Err(InferenceError::UnsupportedDevice(match adapter_id {
                        Some(name) => format!("Vulkan adapter {name} was not found"),
                        None => "no Vulkan adapter was found".to_owned(),
                    }));
                };
                Ok(Backend::GpuAt(index))
            }
        }
    }
}

fn wavo_device_kind(kind: wavo::DeviceKind) -> DeviceKind {
    match kind {
        wavo::DeviceKind::DiscreteGpu => DeviceKind::DiscreteGpu,
        wavo::DeviceKind::IntegratedGpu => DeviceKind::IntegratedGpu,
        wavo::DeviceKind::SoftwareGpu => DeviceKind::SoftwareGpu,
        wavo::DeviceKind::OtherGpu => DeviceKind::OtherGpu,
        wavo::DeviceKind::Cpu => DeviceKind::Cpu,
        wavo::DeviceKind::NeuralEngine => DeviceKind::NeuralEngine,
        _ => DeviceKind::Unknown,
    }
}

fn preferred_vulkan_index(candidates: &[(usize, DeviceKind)]) -> Option<usize> {
    candidates
        .iter()
        .filter_map(|(index, kind)| {
            let rank = match kind {
                DeviceKind::DiscreteGpu => 0,
                DeviceKind::IntegratedGpu => 1,
                DeviceKind::OtherGpu => 2,
                DeviceKind::SoftwareGpu
                | DeviceKind::Cpu
                | DeviceKind::NeuralEngine
                | DeviceKind::Unknown => return None,
            };
            Some((rank, *index))
        })
        .min()
        .map(|(_, index)| index)
}

impl AsrEngine for WavoEngine {
    fn descriptor(&self) -> Option<&EngineDescriptor> {
        self.descriptor.as_ref()
    }

    fn load(&mut self, model_path: &Path) -> Result<(), InferenceError> {
        if !model_path.is_file() {
            return Err(InferenceError::ModelNotFound(
                model_path.display().to_string(),
            ));
        }

        let model =
            Model::load_with(model_path, self.requested_backend()?).map_err(adapter_error)?;
        let device = model.device();
        let actual_compute_api = match device.api {
            Api::Cpu => ComputeApi::Cpu,
            Api::Vulkan => ComputeApi::Vulkan {
                adapter_id: Some(device.name.clone()),
            },
            Api::Dx12 => {
                return Err(InferenceError::UnsupportedDevice(
                    "wavo selected DX12, which is outside this adapter's declared device set"
                        .to_owned(),
                ));
            }
            Api::Metal | Api::CoreMl => {
                return Err(InferenceError::UnsupportedDevice(format!(
                    "wavo selected {:?} on this platform",
                    device.api
                )));
            }
            _ => {
                return Err(InferenceError::UnsupportedDevice(format!(
                    "wavo selected unsupported API {:?}",
                    device.api
                )));
            }
        };
        let capabilities = EngineCapabilities {
            compute_apis: vec![actual_compute_api.clone()],
            language: LanguageSupport {
                multilingual: model.languages().len() > 1,
                detection: model.languages().len() > 1 && !model.takes_language(),
                language_tags: model.languages().to_vec(),
            },
            supports_translation: Some(false),
            timing: model_timing_support(self.model_id.as_str()),
            max_window_seconds: model
                .max_audio_ms()
                .map(|milliseconds| milliseconds.div_ceil(1000)),
            hotwords: false,
            streaming: false,
            settings: Vec::<EngineSetting>::new(),
        };
        self.descriptor = Some(EngineDescriptor {
            engine_id: EngineId::new("wavo").ok_or_else(|| {
                InferenceError::Adapter("wavo returned an empty engine identifier".to_owned())
            })?,
            engine_version: "0.10.0".to_owned(),
            model_id: self.model_id.clone(),
            model_revision: None,
            artifact_digest: None,
            quantization: None,
            actual_compute_api,
            capabilities,
        });
        self.model = Some(model);
        Ok(())
    }

    fn transcribe(
        &mut self,
        audio: &AudioBlock,
        options: &DecodeOptions,
    ) -> Result<Vec<Segment>, InferenceError> {
        audio.validate()?;
        if options.translate_to_english {
            return Err(InferenceError::UnsupportedTask(
                "translation to English".to_owned(),
            ));
        }
        let model = self.model.as_ref().ok_or(InferenceError::NotLoaded)?;
        let mut runtime_options = Options::default();
        runtime_options.language =
            applicable_language_hint(options.language_hint.as_deref(), model.takes_language());
        runtime_options.hotwords.clone_from(&options.hotwords);
        let transcript = model
            .transcribe_with(&audio.samples, &runtime_options)
            .map_err(adapter_error)?;
        if transcript.text.is_empty() {
            return Ok(Vec::new());
        }

        let id = SegmentId::new(format!("{}:wavo:0", audio.block_id)).ok_or_else(|| {
            InferenceError::InvalidAudioBlock("block identifier is empty".to_owned())
        })?;
        let words = if options.word_timestamps
            && self
                .descriptor
                .as_ref()
                .is_some_and(|descriptor| descriptor.capabilities.timing == TimingSupport::Word)
        {
            timed_words(&transcript, audio)
        } else {
            Vec::new()
        };
        Ok(vec![Segment {
            id,
            start_seconds: audio.start_seconds,
            end_seconds: audio.start_seconds + audio.duration_seconds(),
            text: transcript.text,
            language_tag: transcript.language,
            speaker: None,
            confidence: None,
            words,
        }])
    }

    fn unload(&mut self) -> Result<(), InferenceError> {
        self.model = None;
        self.descriptor = None;
        Ok(())
    }

    fn health(&self) -> EngineHealth {
        EngineHealth {
            ready: self.model.is_some(),
            detail: self
                .descriptor
                .as_ref()
                .map(|descriptor| format!("loaded on {:?}", descriptor.actual_compute_api)),
        }
    }
}

fn applicable_language_hint(language_hint: Option<&str>, takes_language: bool) -> Option<String> {
    if takes_language {
        language_hint.map(str::to_owned)
    } else {
        None
    }
}

fn adapter_error(error: wavo::Error) -> InferenceError {
    let message = error.to_string();
    let is_gpu_allocation_failure = matches!(error, wavo::Error::Gpu(_) | wavo::Error::Device(_))
        && is_out_of_memory_message(&message);
    if is_gpu_allocation_failure {
        InferenceError::OutOfMemory(message)
    } else {
        InferenceError::Adapter(message)
    }
}

fn is_out_of_memory_message(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    [
        "out of memory",
        "out-of-memory",
        "out of device memory",
        "allocation failed",
    ]
    .iter()
    .any(|marker| message.contains(marker))
}

fn model_timing_support(model_id: &str) -> TimingSupport {
    #[cfg(feature = "hub")]
    if let Some(model) = wavo::hub::MODELS
        .iter()
        .find(|model| model.name == model_id)
        && model.word_times()
    {
        return TimingSupport::Word;
    }

    let _ = model_id;
    TimingSupport::None
}

fn timed_words(transcript: &wavo::Transcript, audio: &AudioBlock) -> Vec<Word> {
    let duration = audio.duration_seconds();
    transcript
        .words()
        .into_iter()
        .map(|word| {
            let start = (f64::from(word.start_ms) / 1000.0).min(duration);
            let end = (f64::from(word.end_ms) / 1000.0).min(duration).max(start);
            Word {
                text: word.text,
                start_seconds: audio.start_seconds + start,
                end_seconds: audio.start_seconds + end,
                confidence: None,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_allocation_failures_are_classified_without_relabeling_other_gpu_errors() {
        assert!(matches!(
            adapter_error(wavo::Error::Gpu("out of memory".to_owned())),
            InferenceError::OutOfMemory(_)
        ));
        assert!(matches!(
            adapter_error(wavo::Error::Gpu("device lost".to_owned())),
            InferenceError::Adapter(_)
        ));
    }

    fn model_id() -> ModelId {
        ModelId::new("whisper-multilingual-test").expect("test model ID is non-empty")
    }

    #[test]
    fn unloaded_engine_has_no_resolved_descriptor() {
        let engine = WavoEngine::new(model_id(), DevicePreference::Cpu);

        assert!(engine.descriptor().is_none());
        assert!(!engine.health().ready);
    }

    #[test]
    fn cuda_request_is_rejected_instead_of_substituted() {
        let engine = WavoEngine::new(model_id(), DevicePreference::Cuda { device_index: 0 });

        assert!(matches!(
            engine.requested_backend(),
            Err(InferenceError::UnsupportedDevice(_))
        ));
    }

    #[test]
    fn automatic_vulkan_selection_prefers_physical_gpu_over_software() {
        let candidates = [
            (0, DeviceKind::SoftwareGpu),
            (1, DeviceKind::IntegratedGpu),
            (2, DeviceKind::DiscreteGpu),
            (3, DeviceKind::OtherGpu),
        ];

        assert_eq!(preferred_vulkan_index(&candidates), Some(2));
    }

    #[test]
    fn automatic_vulkan_selection_uses_cpu_when_only_software_exists() {
        let candidates = [(0, DeviceKind::SoftwareGpu), (1, DeviceKind::SoftwareGpu)];

        assert_eq!(preferred_vulkan_index(&candidates), None);
    }

    #[test]
    fn reports_missing_model_artifacts() {
        let mut engine = WavoEngine::new(model_id(), DevicePreference::Cpu);
        let result = engine.load(Path::new("models/not-present.gguf"));

        assert!(matches!(result, Err(InferenceError::ModelNotFound(_))));
    }

    #[test]
    fn language_detecting_models_ignore_hints_while_selectable_models_keep_them() {
        assert_eq!(applicable_language_hint(Some("en"), false), None);
        assert_eq!(
            applicable_language_hint(Some("fa"), true),
            Some("fa".to_owned())
        );
        assert_eq!(applicable_language_hint(None, true), None);
    }

    #[test]
    fn converts_wavo_word_times_to_absolute_bounded_project_times() {
        let mut transcript = wavo::Transcript::default();
        let mut first = wavo::Token::default();
        first.piece = "▁salam".to_owned();
        first.start_ms = 500;
        let mut second = wavo::Token::default();
        second.piece = "▁donya".to_owned();
        second.start_ms = 1_200;
        transcript.tokens = vec![first, second];
        let audio = AudioBlock {
            block_id: "timed-words".to_owned(),
            start_seconds: 10.0,
            sample_rate_hz: 16_000,
            samples: vec![0.0; 32_000],
        };

        let words = timed_words(&transcript, &audio);

        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "salam");
        assert!((words[0].start_seconds - 10.5).abs() < 1e-9);
        assert!((words[0].end_seconds - 10.7).abs() < 1e-9);
        assert_eq!(words[1].text, "donya");
        assert!((words[1].start_seconds - 11.2).abs() < 1e-9);
        assert!((words[1].end_seconds - 11.4).abs() < 1e-9);
    }

    #[cfg(feature = "hub")]
    #[test]
    fn timing_capabilities_follow_the_pinned_wavo_model_catalog() {
        let word_timed = wavo::hub::MODELS
            .iter()
            .find(|model| model.word_times())
            .expect("catalog has a word-timed model");
        let untimed = wavo::hub::MODELS
            .iter()
            .find(|model| !model.word_times())
            .expect("catalog has a model without word timing");

        assert_eq!(model_timing_support(word_timed.name), TimingSupport::Word);
        assert_eq!(model_timing_support(untimed.name), TimingSupport::None);
    }

    #[test]
    fn rejects_translation_requests_explicitly() {
        let mut engine = WavoEngine::new(model_id(), DevicePreference::Cpu);
        let audio = AudioBlock {
            block_id: "translation-check".to_owned(),
            start_seconds: 0.0,
            sample_rate_hz: 16_000,
            samples: vec![0.0; 160],
        };
        let result = engine.transcribe(
            &audio,
            &DecodeOptions {
                translate_to_english: true,
                ..DecodeOptions::default()
            },
        );

        assert!(matches!(result, Err(InferenceError::UnsupportedTask(_))));
    }
}
