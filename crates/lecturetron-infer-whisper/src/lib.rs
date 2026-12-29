//! Whisper.cpp adapter with compile-time CPU or NVIDIA CUDA availability.

use std::path::Path;

#[cfg(any(feature = "whisper-cpp", test))]
use lecturetron_domain::SegmentId;
#[cfg(feature = "whisper-cpp")]
use lecturetron_domain::{
    ComputeApi, ComputeDevice, DeviceKind, EngineCapabilities, EngineId, EngineSetting,
    LanguageSupport, TimingSupport,
};
use lecturetron_domain::{DevicePreference, EngineDescriptor, ModelId, Segment};
use lecturetron_inference::{
    AsrEngine, AudioBlock, CancellationToken, DecodeOptions, EngineHealth, InferenceError,
};
#[cfg(feature = "whisper-cpp")]
use std::ffi::CStr;
#[cfg(feature = "whisper-cpp")]
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

#[cfg(all(feature = "whisper-cuda", not(feature = "whisper-cpp")))]
compile_error!("whisper-cuda requires whisper-cpp");

/// whisper.cpp model wrapper with build-time CPU, CUDA, and Vulkan paths.
pub struct WhisperCppEngine {
    model_id: ModelId,
    preference: DevicePreference,
    descriptor: Option<EngineDescriptor>,
    #[cfg(feature = "whisper-cpp")]
    model: Option<WhisperRuntime>,
}

#[cfg(feature = "whisper-cpp")]
struct WhisperRuntime {
    _context: WhisperContext,
    state: WhisperState,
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

    #[cfg(not(feature = "whisper-cpp"))]
    fn transcribe_inner(
        &mut self,
        _audio: &AudioBlock,
        _options: &DecodeOptions,
        _cancellation: Option<&CancellationToken>,
    ) -> Result<Vec<Segment>, InferenceError> {
        Err(InferenceError::UnsupportedDevice(
            "whisper.cpp support was not compiled into this build".to_owned(),
        ))
    }

    #[cfg(feature = "whisper-cpp")]
    fn resolve_device(&self) -> Result<(bool, u32, ComputeApi), InferenceError> {
        let devices = whisper_gpu_devices();
        match &self.preference {
            DevicePreference::Cpu => Ok((false, 0, ComputeApi::Cpu)),
            DevicePreference::Auto => {
                for api in ["CUDA", "Vulkan"] {
                    if let Some(device) = best_gpu(&devices, api) {
                        return device_selection(device, api);
                    }
                }
                Ok((false, 0, ComputeApi::Cpu))
            }
            DevicePreference::Cuda { device_index } => {
                if !cfg!(feature = "whisper-cuda") {
                    return Err(InferenceError::UnsupportedDevice(
                        "whisper.cpp CUDA support was not compiled into this build".to_owned(),
                    ));
                }
                let device = devices
                    .into_iter()
                    .find(|device| {
                        device.api.eq_ignore_ascii_case("CUDA")
                            && u32::try_from(device.id).ok() == Some(*device_index)
                    })
                    .ok_or_else(|| {
                        InferenceError::UnsupportedDevice(format!(
                            "CUDA device {device_index} was not found by whisper.cpp"
                        ))
                    })?;
                device_selection(device, "CUDA")
            }
            DevicePreference::Vulkan { adapter_id } => {
                if !cfg!(feature = "whisper-vulkan") {
                    return Err(InferenceError::UnsupportedDevice(
                        "whisper.cpp Vulkan support was not compiled into this build".to_owned(),
                    ));
                }
                let device = devices
                    .into_iter()
                    .filter(|device| device.api.eq_ignore_ascii_case("Vulkan"))
                    .find(|device| {
                        adapter_id
                            .as_ref()
                            .is_none_or(|requested| device.name == *requested)
                    })
                    .ok_or_else(|| {
                        InferenceError::UnsupportedDevice(match adapter_id {
                            Some(name) => format!("Vulkan adapter {name} was not found"),
                            None => "no Vulkan adapter was found by whisper.cpp".to_owned(),
                        })
                    })?;
                device_selection(device, "Vulkan")
            }
        }
    }

    #[cfg(feature = "whisper-cpp")]
    fn transcribe_inner(
        &mut self,
        audio: &AudioBlock,
        options: &DecodeOptions,
        cancellation: Option<&CancellationToken>,
    ) -> Result<Vec<Segment>, InferenceError> {
        let model = self.model.as_mut().ok_or(InferenceError::NotLoaded)?;
        if cancellation.is_some_and(CancellationToken::is_cancelled) {
            return Err(InferenceError::Cancelled);
        }
        let mut params = FullParams::new(decode_sampling_strategy(options));
        params.set_language(options.language_hint.as_deref());
        params.set_translate(options.translate_to_english);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_suppress_blank(true);
        params.set_suppress_nst(true);
        params.set_no_speech_thold(0.2);
        params.set_no_context(true);
        params.set_temperature(options.temperature.unwrap_or(0.0));
        if let Some(increment) =
            fallback_temperature_increment(options.temperature, &options.fallback_temperatures)
        {
            params.set_temperature_inc(increment);
        }
        if !options.hotwords.is_empty() {
            params.set_initial_prompt(&options.hotwords.join(", "));
        }
        if let Some(cancellation) = cancellation {
            params.set_abort_callback_safe(whisper_abort_callback(cancellation.clone()));
        }
        if let Err(error) = model.state.full(params, &audio.samples) {
            if cancellation.is_some_and(CancellationToken::is_cancelled) {
                return Err(InferenceError::Cancelled);
            }
            return Err(adapter_error(error));
        }
        if cancellation.is_some_and(CancellationToken::is_cancelled) {
            return Err(InferenceError::Cancelled);
        }
        let detected_language =
            whisper_rs::get_lang_str(model.state.full_lang_id_from_state()).map(str::to_owned);
        let language_tag = result_language_tag(
            options.language_hint.as_deref(),
            options.translate_to_english,
            detected_language.as_deref(),
        );
        model
            .state
            .as_iter()
            .enumerate()
            .map(|(index, segment)| {
                let text = segment.to_str().map_err(adapter_error)?.to_owned();
                materialize_whisper_segment(
                    audio,
                    index,
                    segment.start_timestamp(),
                    segment.end_timestamp(),
                    text,
                    language_tag.clone(),
                )
            })
            .collect()
    }
}

/// Reports GPU devices visible to the compiled whisper.cpp backends, including
/// memory values when ggml can query them.
#[cfg(feature = "whisper-cpp")]
pub fn available_devices() -> Vec<ComputeDevice> {
    whisper_gpu_devices()
        .into_iter()
        .map(|device| {
            let device_index = u32::try_from(device.id).ok();
            let api = if device.api.eq_ignore_ascii_case("CUDA") {
                if let Some(device_index) = device_index {
                    ComputeApi::Cuda { device_index }
                } else {
                    ComputeApi::Other {
                        name: "CUDA device index overflow".to_owned(),
                    }
                }
            } else if device.api.eq_ignore_ascii_case("Vulkan") {
                ComputeApi::Vulkan {
                    adapter_id: Some(device.name.clone()),
                }
            } else {
                ComputeApi::Other {
                    name: device.api.clone(),
                }
            };
            ComputeDevice {
                name: device.name,
                api,
                kind: device.kind,
                driver: String::new(),
                total_memory_bytes: u64::try_from(device.total_vram).ok().filter(|v| *v > 0),
                free_memory_bytes: u64::try_from(device.free_vram).ok().filter(|v| *v > 0),
                used_memory_bytes: device
                    .total_vram
                    .checked_sub(device.free_vram)
                    .and_then(|bytes| u64::try_from(bytes).ok()),
            }
        })
        .collect()
}

#[cfg(feature = "whisper-cpp")]
#[derive(Clone, Debug, PartialEq, Eq)]
struct WhisperGpuDevice {
    id: i32,
    name: String,
    api: String,
    kind: DeviceKind,
    total_vram: usize,
    free_vram: usize,
}

#[cfg(feature = "whisper-cpp")]
fn whisper_gpu_devices() -> Vec<WhisperGpuDevice> {
    use whisper_rs::whisper_rs_sys as sys;

    let gpu_type = sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU;
    let igpu_type = sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU;
    let mut gpu_id = 0_i32;
    let mut devices = Vec::new();
    // SAFETY: the ggml API owns the device registry and returns borrowed pointers
    // that remain valid while the process keeps the compiled backend loaded.
    unsafe {
        for index in 0..sys::ggml_backend_dev_count() {
            let device = sys::ggml_backend_dev_get(index);
            if device.is_null() {
                continue;
            }
            let device_type = sys::ggml_backend_dev_type(device) as i32;
            if device_type != gpu_type && device_type != igpu_type {
                continue;
            }
            let name_ptr = sys::ggml_backend_dev_description(device);
            let name = if name_ptr.is_null() {
                format!("GPU {gpu_id}")
            } else {
                CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
            };
            let registry = sys::ggml_backend_dev_backend_reg(device);
            let api_ptr = if registry.is_null() {
                std::ptr::null()
            } else {
                sys::ggml_backend_reg_name(registry)
            };
            let api = if api_ptr.is_null() {
                String::new()
            } else {
                CStr::from_ptr(api_ptr).to_string_lossy().into_owned()
            };
            let (mut free_vram, mut total_vram) = (0_usize, 0_usize);
            sys::ggml_backend_dev_memory(device, &mut free_vram, &mut total_vram);
            devices.push(WhisperGpuDevice {
                id: gpu_id,
                name,
                api,
                kind: if device_type == gpu_type {
                    DeviceKind::DiscreteGpu
                } else {
                    DeviceKind::IntegratedGpu
                },
                total_vram,
                free_vram,
            });
            gpu_id += 1;
        }
    }
    devices
}

#[cfg(feature = "whisper-cpp")]
fn best_gpu(devices: &[WhisperGpuDevice], api: &str) -> Option<WhisperGpuDevice> {
    devices
        .iter()
        .filter(|device| device.api.eq_ignore_ascii_case(api))
        .max_by(|left, right| {
            left.total_vram
                .cmp(&right.total_vram)
                .then_with(|| right.name.cmp(&left.name))
        })
        .cloned()
}

#[cfg(feature = "whisper-cpp")]
fn device_selection(
    device: WhisperGpuDevice,
    api: &str,
) -> Result<(bool, u32, ComputeApi), InferenceError> {
    let index = u32::try_from(device.id).map_err(|_| {
        InferenceError::Adapter("whisper.cpp reported a negative GPU index".to_owned())
    })?;
    let compute_api = match api {
        "CUDA" => ComputeApi::Cuda {
            device_index: index,
        },
        "Vulkan" => ComputeApi::Vulkan {
            adapter_id: Some(device.name),
        },
        _ => {
            return Err(InferenceError::UnsupportedDevice(format!(
                "whisper.cpp backend {api} is not supported by this adapter"
            )));
        }
    };
    Ok((true, index, compute_api))
}

impl AsrEngine for WhisperCppEngine {
    fn descriptor(&self) -> Option<&EngineDescriptor> {
        self.descriptor.as_ref()
    }

    fn load(&mut self, model_path: &Path) -> Result<(), InferenceError> {
        #[cfg(feature = "whisper-cpp")]
        {
            // whisper.cpp defaults to printing native model and token logs
            // directly to stderr. Route them through whisper-rs; with no
            // logging backend enabled this keeps workflow CLI output usable.
            whisper_rs::install_logging_hooks();
            let (use_gpu, device_index, actual_compute_api) = self.resolve_device()?;
            if !model_path.is_file() {
                return Err(InferenceError::ModelNotFound(
                    model_path.display().to_string(),
                ));
            }
            let gpu_device = i32::try_from(device_index).map_err(|_| {
                InferenceError::UnsupportedDevice("GPU index is too large".to_owned())
            })?;
            let context_parameters = WhisperContextParameters {
                use_gpu,
                flash_attn: false,
                gpu_device,
                ..WhisperContextParameters::default()
            };
            let context = WhisperContext::new_with_params(model_path, context_parameters)
                .map_err(adapter_error)?;
            let is_multilingual = context.is_multilingual();
            let state = context.create_state().map_err(adapter_error)?;
            let model = WhisperRuntime {
                _context: context,
                state,
            };
            let language_tags = whisper_language_tags(is_multilingual);
            self.descriptor = Some(EngineDescriptor {
                engine_id: EngineId::new("whisper.cpp").ok_or_else(|| {
                    InferenceError::Adapter("engine identifier cannot be empty".to_owned())
                })?,
                engine_version: "whisper-rs/0.16.0".to_owned(),
                model_id: self.model_id.clone(),
                model_revision: None,
                artifact_digest: None,
                quantization: None,
                actual_compute_api: actual_compute_api.clone(),
                capabilities: EngineCapabilities {
                    compute_apis: vec![actual_compute_api],
                    language: LanguageSupport {
                        multilingual: is_multilingual,
                        detection: is_multilingual,
                        language_tags,
                    },
                    supports_translation: Some(is_multilingual),
                    timing: TimingSupport::Segment,
                    max_window_seconds: Some(30),
                    hotwords: true,
                    streaming: false,
                    settings: vec![
                        EngineSetting::Temperature,
                        EngineSetting::FallbackTemperatures,
                        EngineSetting::BeamSize,
                        EngineSetting::BestOf,
                    ],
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
        self.transcribe_inner(audio, options, None)
    }

    fn transcribe_with_cancellation(
        &mut self,
        audio: &AudioBlock,
        options: &DecodeOptions,
        cancellation: &CancellationToken,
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
            self.transcribe_inner(audio, options, Some(cancellation))
        }
        #[cfg(not(feature = "whisper-cpp"))]
        {
            if cancellation.is_cancelled() {
                Err(InferenceError::Cancelled)
            } else {
                self.transcribe_inner(audio, options, None)
            }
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
fn whisper_abort_callback(cancellation: CancellationToken) -> Box<dyn FnMut() -> bool> {
    Box::new(move || cancellation.is_cancelled())
}

#[cfg(feature = "whisper-cpp")]
fn result_language_tag(
    language_hint: Option<&str>,
    translate_to_english: bool,
    detected_language: Option<&str>,
) -> Option<String> {
    if translate_to_english {
        Some("en".to_owned())
    } else {
        language_hint.or(detected_language).map(str::to_owned)
    }
}

#[cfg(any(feature = "whisper-cpp", test))]
fn materialize_whisper_segment(
    audio: &AudioBlock,
    index: usize,
    start_centiseconds: i64,
    end_centiseconds: i64,
    text: String,
    language_tag: Option<String>,
) -> Result<Segment, InferenceError> {
    if end_centiseconds < start_centiseconds {
        return Err(InferenceError::Adapter(
            "whisper.cpp returned an invalid segment interval".to_owned(),
        ));
    }
    let duration = audio.duration_seconds();
    let relative_start = (start_centiseconds as f64 / 100.0).clamp(0.0, duration);
    let relative_end = (end_centiseconds as f64 / 100.0).clamp(relative_start, duration);
    let id = SegmentId::new(format!("{}:whisper:{index}", audio.block_id))
        .ok_or_else(|| InferenceError::InvalidAudioBlock("block identifier is empty".to_owned()))?;
    Ok(Segment {
        id,
        start_seconds: audio.start_seconds + relative_start,
        end_seconds: audio.start_seconds + relative_end,
        text,
        language_tag,
        speaker: None,
        confidence: None,
        words: Vec::new(),
    })
}

#[cfg(feature = "whisper-cpp")]
fn whisper_language_tags(is_multilingual: bool) -> Vec<String> {
    if !is_multilingual {
        return vec!["en".to_owned()];
    }
    (0..=whisper_rs::get_lang_max_id())
        .filter_map(whisper_rs::get_lang_str)
        .map(str::to_owned)
        .collect()
}

#[cfg(feature = "whisper-cpp")]
fn decode_sampling_strategy(options: &DecodeOptions) -> SamplingStrategy {
    let temperature = options.temperature.unwrap_or(0.0);
    if temperature > 0.0 {
        SamplingStrategy::Greedy {
            best_of: i32::try_from(options.best_of).unwrap_or(i32::MAX).max(1),
        }
    } else {
        SamplingStrategy::BeamSearch {
            beam_size: i32::try_from(options.beam_size).unwrap_or(i32::MAX).max(1),
            patience: -1.0,
        }
    }
}

#[cfg(feature = "whisper-cpp")]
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

#[cfg(feature = "whisper-cpp")]
fn adapter_error(error: impl std::fmt::Display) -> InferenceError {
    InferenceError::Adapter(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn materializes_segment_times_with_absolute_offsets_and_block_bounds() {
        let audio = AudioBlock {
            block_id: "source:chunk:2".to_owned(),
            start_seconds: 12.0,
            sample_rate_hz: 16_000,
            samples: vec![0.0; 32_000],
        };
        let segment = materialize_whisper_segment(
            &audio,
            0,
            30,
            230,
            "سلام".to_owned(),
            Some("fa".to_owned()),
        )
        .expect("segment materializes");

        assert_eq!(segment.id.as_str(), "source:chunk:2:whisper:0");
        assert_eq!(segment.start_seconds, 12.3);
        assert_eq!(segment.end_seconds, 14.0);
        assert_eq!(segment.text, "سلام");
        assert_eq!(segment.language_tag.as_deref(), Some("fa"));
        assert!(matches!(
            materialize_whisper_segment(&audio, 1, 200, 100, "bad timing".to_owned(), None,),
            Err(InferenceError::Adapter(_))
        ));
    }

    #[cfg(feature = "whisper-cpp")]
    #[test]
    fn chooses_devices_by_backend_when_cuda_and_vulkan_are_both_present() {
        let devices = vec![
            WhisperGpuDevice {
                id: 0,
                name: "NVIDIA test adapter".to_owned(),
                api: "CUDA".to_owned(),
                kind: DeviceKind::DiscreteGpu,
                total_vram: 8,
                free_vram: 7,
            },
            WhisperGpuDevice {
                id: 1,
                name: "AMD test adapter".to_owned(),
                api: "Vulkan".to_owned(),
                kind: DeviceKind::DiscreteGpu,
                total_vram: 4,
                free_vram: 3,
            },
        ];

        let vulkan = best_gpu(&devices, "Vulkan").expect("Vulkan adapter");
        let selection = device_selection(vulkan, "Vulkan").expect("explicit Vulkan selection");
        assert!(selection.0);
        assert_eq!(selection.1, 1);
        assert_eq!(
            selection.2,
            ComputeApi::Vulkan {
                adapter_id: Some("AMD test adapter".to_owned())
            }
        );
        assert_eq!(best_gpu(&devices, "Metal"), None);
    }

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
        #[cfg(feature = "whisper-cpp")]
        let engine =
            WhisperCppEngine::new(model_id(), DevicePreference::Vulkan { adapter_id: None });
        #[cfg(not(feature = "whisper-cpp"))]
        let mut engine =
            WhisperCppEngine::new(model_id(), DevicePreference::Vulkan { adapter_id: None });

        #[cfg(feature = "whisper-cpp")]
        {
            // A GPU-enabled build may run on hardware with a Vulkan adapter.
            // Resolve the requested backend directly so the test never loads a
            // model or assumes the machine has no GPU.
            assert!(matches!(
                engine.resolve_device(),
                Ok((true, _, ComputeApi::Vulkan { .. }))
                    | Err(InferenceError::UnsupportedDevice(_))
            ));
        }

        #[cfg(not(feature = "whisper-cpp"))]
        assert!(matches!(
            engine.load(Path::new("missing-model.bin")),
            Err(InferenceError::UnsupportedDevice(_))
        ));
    }

    #[cfg(feature = "whisper-cpp")]
    #[test]
    fn translated_segments_are_labeled_as_english() {
        assert_eq!(
            result_language_tag(Some("fa"), true, Some("fa")).as_deref(),
            Some("en")
        );
        assert_eq!(
            result_language_tag(Some("fa"), false, Some("en")).as_deref(),
            Some("fa")
        );
        assert_eq!(
            result_language_tag(None, false, Some("fa")).as_deref(),
            Some("fa")
        );
    }

    #[cfg(feature = "whisper-cpp")]
    #[test]
    fn native_abort_callback_observes_external_run_cancellation() {
        let cancellation = CancellationToken::default();
        let mut abort = whisper_abort_callback(cancellation.clone());

        assert!(!abort());
        cancellation.cancel();
        assert!(abort());
    }

    #[cfg(feature = "whisper-cpp")]
    #[test]
    fn decode_settings_select_beam_or_best_of_and_map_temperature_fallbacks() {
        let mut options = DecodeOptions {
            beam_size: 7,
            best_of: 4,
            temperature: Some(0.0),
            fallback_temperatures: vec![0.0, 0.2, 0.4],
            ..DecodeOptions::default()
        };
        assert!(matches!(
            decode_sampling_strategy(&options),
            SamplingStrategy::BeamSearch { beam_size: 7, .. }
        ));
        assert_eq!(
            fallback_temperature_increment(options.temperature, &options.fallback_temperatures),
            Some(0.2)
        );

        options.temperature = Some(0.3);
        assert!(matches!(
            decode_sampling_strategy(&options),
            SamplingStrategy::Greedy { best_of: 4 }
        ));
        assert_eq!(
            fallback_temperature_increment(options.temperature, &options.fallback_temperatures),
            None
        );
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
