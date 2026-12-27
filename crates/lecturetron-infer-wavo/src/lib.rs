//! wavo adapter for CPU and explicitly selected Vulkan devices.

use std::path::Path;

use lecturetron_domain::{
    ComputeApi, DevicePreference, EngineCapabilities, EngineDescriptor, EngineId, LanguageSupport,
    ModelId, Segment, SegmentId, TimingSupport,
};
use lecturetron_inference::{AsrEngine, AudioBlock, DecodeOptions, EngineHealth, InferenceError};
use wavo::{Api, Backend, Model, Options};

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
                match devices.iter().position(|device| device.api == Api::Vulkan) {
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
                detection: false,
                language_tags: model.languages().to_vec(),
            },
            timing: TimingSupport::None,
            max_window_seconds: model
                .max_audio_ms()
                .map(|milliseconds| milliseconds.div_ceil(1000)),
            hotwords: false,
            streaming: false,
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
        runtime_options.language.clone_from(&options.language_hint);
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
        Ok(vec![Segment {
            id,
            start_seconds: audio.start_seconds,
            end_seconds: audio.start_seconds + audio.duration_seconds(),
            text: transcript.text,
            language_tag: transcript.language,
            speaker: None,
            confidence: None,
            words: Vec::new(),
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

fn adapter_error(error: impl std::fmt::Display) -> InferenceError {
    InferenceError::Adapter(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn reports_missing_model_artifacts() {
        let mut engine = WavoEngine::new(model_id(), DevicePreference::Cpu);
        let result = engine.load(Path::new("models/not-present.gguf"));

        assert!(matches!(result, Err(InferenceError::ModelNotFound(_))));
    }
}
