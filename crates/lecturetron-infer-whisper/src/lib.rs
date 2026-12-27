//! Whisper.cpp adapter with compile-time CPU or NVIDIA CUDA availability.

use std::path::Path;

#[cfg(feature = "whisper-cpp")]
use lecturetron_domain::{
    ComputeApi, EngineCapabilities, EngineId, LanguageSupport, SegmentId, TimingSupport,
};
use lecturetron_domain::{DevicePreference, EngineDescriptor, ModelId, Segment};
use lecturetron_inference::{AsrEngine, AudioBlock, DecodeOptions, EngineHealth, InferenceError};

#[cfg(all(feature = "whisper-cuda", not(feature = "whisper-cpp")))]
compile_error!("whisper-cuda requires whisper-cpp");

/// whisper.cpp model wrapper. GPU use is enabled only when the CUDA feature is
/// present and a CUDA device is explicitly selected or resolved by `Auto`.
pub struct WhisperCppEngine {
    model_id: ModelId,
    preference: DevicePreference,
    descriptor: Option<EngineDescriptor>,
    #[cfg(feature = "whisper-cpp")]
    model: Option<transcribe_rs::whisper_cpp::WhisperEngine>,
}

impl WhisperCppEngine {
    pub fn new(model_id: ModelId, preference: DevicePreference) -> Self {
        Self {
            model_id,
            preference,
            descriptor: None,
            #[cfg(feature = "whisper-cpp")]
            model: None,
        }
    }

    #[cfg(feature = "whisper-cpp")]
    fn resolve_device(&self) -> Result<(bool, u32, ComputeApi), InferenceError> {
        use transcribe_rs::whisper_cpp::gpu::list_gpu_devices;

        let gpu_api = if cfg!(feature = "whisper-cuda") {
            Some("CUDA")
        } else {
            None
        };
        match &self.preference {
            DevicePreference::Cpu => Ok((false, 0, ComputeApi::Cpu)),
            DevicePreference::Auto => {
                #[cfg(feature = "whisper-cuda")]
                if let Some(device) = list_gpu_devices()
                    .into_iter()
                    .max_by_key(|item| item.total_vram)
                {
                    let index = u32::try_from(device.id).map_err(|_| {
                        InferenceError::Adapter(
                            "whisper.cpp reported a negative GPU index".to_owned(),
                        )
                    })?;
                    return Ok((
                        true,
                        index,
                        ComputeApi::Cuda {
                            device_index: index,
                        },
                    ));
                }
                Ok((false, 0, ComputeApi::Cpu))
            }
            DevicePreference::Cuda { device_index } => {
                if gpu_api.is_none() {
                    return Err(InferenceError::UnsupportedDevice(
                        "whisper.cpp CUDA support was not compiled into this build".to_owned(),
                    ));
                }
                let device = list_gpu_devices()
                    .into_iter()
                    .find(|device| u32::try_from(device.id).ok() == Some(*device_index))
                    .ok_or_else(|| {
                        InferenceError::UnsupportedDevice(format!(
                            "CUDA device {device_index} was not found by whisper.cpp"
                        ))
                    })?;
                let index = u32::try_from(device.id).map_err(|_| {
                    InferenceError::Adapter("whisper.cpp reported a negative GPU index".to_owned())
                })?;
                Ok((
                    true,
                    index,
                    ComputeApi::Cuda {
                        device_index: index,
                    },
                ))
            }
            DevicePreference::Vulkan { .. } => Err(InferenceError::UnsupportedDevice(
                "whisper.cpp adapter is built for CPU/CUDA; use wavo for Vulkan".to_owned(),
            )),
        }
    }
}

impl AsrEngine for WhisperCppEngine {
    fn descriptor(&self) -> Option<&EngineDescriptor> {
        self.descriptor.as_ref()
    }

    fn load(&mut self, model_path: &Path) -> Result<(), InferenceError> {
        #[cfg(feature = "whisper-cpp")]
        {
            let (use_gpu, device_index, actual_compute_api) = self.resolve_device()?;
            if !model_path.is_file() {
                return Err(InferenceError::ModelNotFound(
                    model_path.display().to_string(),
                ));
            }
            if model_path.to_str().is_none() {
                return Err(InferenceError::Adapter(
                    "whisper.cpp requires a model path representable as UTF-8".to_owned(),
                ));
            }
            let model = transcribe_rs::whisper_cpp::WhisperEngine::load_with_params(
                model_path,
                transcribe_rs::whisper_cpp::WhisperLoadParams {
                    use_gpu,
                    flash_attn: false,
                    gpu_device: i32::try_from(device_index).map_err(|_| {
                        InferenceError::UnsupportedDevice("GPU index is too large".to_owned())
                    })?,
                },
            )
            .map_err(adapter_error)?;
            let capabilities = transcribe_rs::SpeechModel::capabilities(&model);
            let language_tags = capabilities
                .languages
                .iter()
                .map(|language| (*language).to_owned())
                .collect::<Vec<_>>();
            self.descriptor = Some(EngineDescriptor {
                engine_id: EngineId::new("whisper.cpp").ok_or_else(|| {
                    InferenceError::Adapter("engine identifier cannot be empty".to_owned())
                })?,
                engine_version: "transcribe-rs/0.3.12+whisper.cpp".to_owned(),
                model_id: self.model_id.clone(),
                model_revision: None,
                artifact_digest: None,
                quantization: None,
                actual_compute_api: actual_compute_api.clone(),
                capabilities: EngineCapabilities {
                    compute_apis: vec![actual_compute_api],
                    language: LanguageSupport {
                        multilingual: language_tags.len() > 1,
                        detection: language_tags.len() > 1,
                        language_tags,
                    },
                    timing: TimingSupport::Segment,
                    max_window_seconds: Some(30),
                    hotwords: true,
                    streaming: false,
                },
            });
            self.model = Some(model);
            Ok(())
        }
        #[cfg(not(feature = "whisper-cpp"))]
        {
            let _ = model_path;
            Err(InferenceError::UnsupportedDevice(format!(
                "whisper.cpp support was not compiled into this build for model {} and device {:?}",
                self.model_id.as_str(),
                self.preference
            )))
        }
    }

    fn transcribe(
        &mut self,
        audio: &AudioBlock,
        options: &DecodeOptions,
    ) -> Result<Vec<Segment>, InferenceError> {
        audio.validate()?;
        if options.translate_to_english
            && self
                .descriptor
                .as_ref()
                .is_some_and(|descriptor| !descriptor.capabilities.language.multilingual)
        {
            return Err(InferenceError::UnsupportedTask(
                "translation requires a multilingual Whisper model".to_owned(),
            ));
        }
        #[cfg(feature = "whisper-cpp")]
        {
            let model = self.model.as_mut().ok_or(InferenceError::NotLoaded)?;
            let prompt = (!options.hotwords.is_empty()).then(|| options.hotwords.join(", "));
            let result = model
                .transcribe_with(
                    &audio.samples,
                    &transcribe_rs::whisper_cpp::WhisperInferenceParams {
                        language: options.language_hint.clone(),
                        translate: options.translate_to_english,
                        initial_prompt: prompt,
                        ..Default::default()
                    },
                )
                .map_err(adapter_error)?;
            let segments = result.segments.unwrap_or_default();
            segments
                .into_iter()
                .enumerate()
                .map(|(index, segment)| {
                    let id = SegmentId::new(format!("{}:whisper:{index}", audio.block_id))
                        .ok_or_else(|| {
                            InferenceError::InvalidAudioBlock(
                                "block identifier is empty".to_owned(),
                            )
                        })?;
                    Ok(Segment {
                        id,
                        start_seconds: audio.start_seconds + f64::from(segment.start),
                        end_seconds: audio.start_seconds + f64::from(segment.end),
                        text: segment.text,
                        language_tag: result_language_tag(
                            options.language_hint.as_deref(),
                            options.translate_to_english,
                        ),
                        speaker: None,
                        confidence: None,
                        words: Vec::new(),
                    })
                })
                .collect()
        }
        #[cfg(not(feature = "whisper-cpp"))]
        {
            let _ = options;
            Err(InferenceError::UnsupportedDevice(
                "whisper.cpp support was not compiled into this build".to_owned(),
            ))
        }
    }

    fn unload(&mut self) -> Result<(), InferenceError> {
        #[cfg(feature = "whisper-cpp")]
        {
            self.model = None;
        }
        self.descriptor = None;
        Ok(())
    }

    fn health(&self) -> EngineHealth {
        EngineHealth {
            ready: self.descriptor.is_some(),
            detail: self
                .descriptor
                .as_ref()
                .map(|descriptor| format!("loaded on {:?}", descriptor.actual_compute_api)),
        }
    }
}

#[cfg(feature = "whisper-cpp")]
fn result_language_tag(language_hint: Option<&str>, translate_to_english: bool) -> Option<String> {
    if translate_to_english {
        Some("en".to_owned())
    } else {
        language_hint.map(str::to_owned)
    }
}

#[cfg(feature = "whisper-cpp")]
fn adapter_error(error: impl std::fmt::Display) -> InferenceError {
    InferenceError::Adapter(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_id() -> ModelId {
        ModelId::new("whisper-multilingual").expect("non-empty model ID")
    }

    #[test]
    fn reports_unloaded_state_without_touching_model_files() {
        let engine = WhisperCppEngine::new(model_id(), DevicePreference::Cpu);

        assert!(engine.descriptor().is_none());
        assert!(!engine.health().ready);
    }

    #[test]
    fn rejects_vulkan_instead_of_substituting_another_backend() {
        let mut engine =
            WhisperCppEngine::new(model_id(), DevicePreference::Vulkan { adapter_id: None });

        assert!(matches!(
            engine.load(Path::new("missing-model.bin")),
            Err(InferenceError::UnsupportedDevice(_))
        ));
    }

    #[cfg(feature = "whisper-cpp")]
    #[test]
    fn translated_segments_are_labeled_as_english() {
        assert_eq!(result_language_tag(Some("fa"), true).as_deref(), Some("en"));
        assert_eq!(
            result_language_tag(Some("fa"), false).as_deref(),
            Some("fa")
        );
        assert_eq!(result_language_tag(None, false), None);
    }

    #[cfg(not(feature = "whisper-cpp"))]
    #[test]
    fn reports_when_whisper_cpp_was_not_compiled() {
        let mut engine = WhisperCppEngine::new(model_id(), DevicePreference::Cpu);

        assert!(matches!(
            engine.load(Path::new("missing-model.bin")),
            Err(InferenceError::UnsupportedDevice(_))
        ));
    }
}
