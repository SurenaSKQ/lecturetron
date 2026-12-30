//! Model artifact inspection and adapter/backend compatibility checks.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use lecturetron_domain::DevicePreference;
use serde::Serialize;
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Inference adapter that can consume a model artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelAdapter {
    Wavo,
    WhisperCpp,
    TranscribeCpp,
}

impl ModelAdapter {
    /// Stable adapter key used in reports and configuration.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wavo => "wavo",
            Self::WhisperCpp => "whisper_cpp",
            Self::TranscribeCpp => "transcribe_cpp",
        }
    }
}

/// Container/header family recognized without loading model weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelArtifactFormat {
    Gguf,
    Ggml,
    Unknown,
}

/// Small local-file metadata snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ModelArtifactInfo {
    pub format: ModelArtifactFormat,
    pub size_bytes: u64,
}

/// Build and backend support for an adapter. Qualification is tracked separately
/// from build availability so an unbenchmarked path is never presented as vetted.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RuntimeCapability {
    pub adapter: ModelAdapter,
    pub accepted_formats: Vec<ModelArtifactFormat>,
    pub compute_apis: Vec<String>,
    pub build_enabled: bool,
    pub hardware_qualified: bool,
}

/// Evidence level attached to one model/backend artifact pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelQualification {
    Candidate,
    BackendSmoke,
    QualityQualified,
}

/// Result of comparing a measured model peak with current free device memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryFit {
    Fits,
    Tight,
    DoesNotFit,
    Unknown,
}

/// Model memory evidence from a concrete model/backend/device benchmark.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ModelMemoryMeasurement {
    pub adapter: ModelAdapter,
    pub device_name: String,
    pub compute_api: String,
    /// Adapter-wide usage before loading the model, when the sampler reported it.
    pub baseline_vram_bytes: Option<u64>,
    pub measured_peak_vram_bytes: u64,
    pub fixture_id: String,
}

impl ModelMemoryMeasurement {
    /// Returns sampled growth above baseline, or the sampled peak when no
    /// baseline was recorded. Adapter-wide samples can include other processes.
    pub fn measured_incremental_vram_bytes(&self) -> u64 {
        self.baseline_vram_bytes
            .map_or(self.measured_peak_vram_bytes, |baseline| {
                self.measured_peak_vram_bytes.saturating_sub(baseline)
            })
    }
}

/// Adapter-specific artifact for one model variant in the shared catalog.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ModelVariant {
    pub id: String,
    pub family: String,
    pub maker: String,
    /// Declared license for this exact model artifact, when cataloged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    pub adapter: ModelAdapter,
    pub artifact_format: ModelArtifactFormat,
    pub file_name: String,
    pub repository: String,
    /// Upstream artifact quantization, when the catalog can identify it.
    pub quantization: Option<String>,
    /// Upstream revision containing these exact artifact bytes, when pinned.
    pub source_revision: Option<String>,
    /// Upstream SHA-256 for verifying downloaded artifact bytes, when available.
    pub source_sha256: Option<String>,
    pub language_tags: Vec<String>,
    pub artifact_bytes: u64,
    pub word_timing: bool,
    pub hotwords: bool,
    /// `None` means the runtime determines task support after loading this model.
    pub supports_translation: Option<bool>,
    pub qualification: ModelQualification,
    pub memory_measurements: Vec<ModelMemoryMeasurement>,
}

/// Returns pinned upstream Whisper GGML variants used by whisper.cpp.
/// Disk size is not used as a VRAM-fit estimate.
pub fn whisper_cpp_variants() -> Vec<ModelVariant> {
    const REVISION: &str = "5359861c739e955e79d9a303bcbc70fb988958b1";
    const VARIANTS: &[(&str, &str, u64, &str, &str)] = &[
        (
            "whisper-cpp-tiny-q8_0",
            "ggml-tiny-q8_0.bin",
            43_537_433,
            "q8_0",
            "c2085835d3f50733e2ff6e4b41ae8a2b8d8110461e18821b09a15c40c42d1cca",
        ),
        (
            "whisper-cpp-base-q8_0",
            "ggml-base-q8_0.bin",
            81_768_585,
            "q8_0",
            "c577b9a86e7e048a0b7eada054f4dd79a56bbfa911fbdacf900ac5b567cbb7d9",
        ),
        (
            "whisper-cpp-small-q5_1",
            "ggml-small-q5_1.bin",
            190_085_487,
            "q5_1",
            "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb",
        ),
        (
            "whisper-cpp-small-q8_0",
            "ggml-small-q8_0.bin",
            264_464_607,
            "q8_0",
            "49c8fb02b65e6049d5fa6c04f81f53b867b5ec9540406812c643f177317f779f",
        ),
        (
            "whisper-cpp-medium-q5_0",
            "ggml-medium-q5_0.bin",
            539_212_467,
            "q5_0",
            "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f",
        ),
        (
            "whisper-cpp-large-v3-q5_0",
            "ggml-large-v3-q5_0.bin",
            1_081_140_203,
            "q5_0",
            "d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1",
        ),
        (
            "whisper-cpp-large-v3-turbo-q5_0",
            "ggml-large-v3-turbo-q5_0.bin",
            574_041_195,
            "q5_0",
            "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
        ),
        (
            "whisper-cpp-large-v3-turbo-q8_0",
            "ggml-large-v3-turbo-q8_0.bin",
            874_188_075,
            "q8_0",
            "317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1",
        ),
    ];

    VARIANTS
        .iter()
        .map(
            |(id, file_name, artifact_bytes, quantization, sha256)| ModelVariant {
                id: (*id).to_owned(),
                family: "whisper".to_owned(),
                maker: "OpenAI / ggml-org".to_owned(),
                license: Some("MIT".to_owned()),
                adapter: ModelAdapter::WhisperCpp,
                artifact_format: ModelArtifactFormat::Ggml,
                file_name: (*file_name).to_owned(),
                repository: "ggerganov/whisper.cpp".to_owned(),
                quantization: Some((*quantization).to_owned()),
                source_revision: Some(REVISION.to_owned()),
                source_sha256: Some((*sha256).to_owned()),
                language_tags: vec!["multilingual".to_owned(), "fa".to_owned()],
                artifact_bytes: *artifact_bytes,
                word_timing: false,
                hotwords: true,
                supports_translation: Some(true),
                qualification: ModelQualification::Candidate,
                memory_measurements: Vec::new(),
            },
        )
        .collect()
}

/// Pinned transcribe.cpp GGUF candidates used to exercise multilingual and
/// token-timing model families through the shared adapter contract.
pub fn transcribe_cpp_variants() -> Vec<ModelVariant> {
    const QWEN_REVISION: &str = "7e7c69a577fa2725dfedbe34b5e999336e30a19b";
    const QWEN_LARGE_REVISION: &str = "0e0a596e3959c3f3f2ab7d443a5b6f0f4a4bba6f";
    const PARAKEET_REVISION: &str = "d8d8c32cb2017c57e5307767343e97870f8a7f53";
    vec![
        ModelVariant {
            id: "transcribe-qwen3-asr-0.6b-q8_0".to_owned(),
            family: "qwen3-asr".to_owned(),
            maker: "Qwen / handy-computer".to_owned(),
            license: None,
            adapter: ModelAdapter::TranscribeCpp,
            artifact_format: ModelArtifactFormat::Gguf,
            file_name: "Qwen3-ASR-0.6B-Q8_0.gguf".to_owned(),
            repository: "handy-computer/Qwen3-ASR-0.6B-gguf".to_owned(),
            quantization: Some("q8_0".to_owned()),
            source_revision: Some(QWEN_REVISION.to_owned()),
            source_sha256: Some(
                "f081b2d5e23bd669d92cc331d722a8a0681943b8e6f34b48996fd5c319b5acd8".to_owned(),
            ),
            language_tags: [
                "zh", "en", "yue", "ar", "de", "fr", "es", "pt", "id", "it", "ko", "ru", "th",
                "vi", "ja", "tr", "hi", "ms", "nl", "sv", "da", "fi", "pl", "cs", "fil", "fa",
                "el", "ro", "hu", "mk",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            artifact_bytes: 850_423_456,
            word_timing: false,
            hotwords: false,
            supports_translation: None,
            qualification: ModelQualification::Candidate,
            memory_measurements: vec![ModelMemoryMeasurement {
                adapter: ModelAdapter::TranscribeCpp,
                device_name: "AMD Radeon RX 5700 XT".to_owned(),
                compute_api: "vulkan".to_owned(),
                baseline_vram_bytes: Some(831_586_432),
                measured_peak_vram_bytes: 2_164_068_480,
                fixture_id: "fleurs-fa-smoke-1-clip-q8_0-20ms-dxgi-adapter-usage".to_owned(),
            }],
        },
        ModelVariant {
            id: "transcribe-qwen3-asr-1.7b-q8_0".to_owned(),
            family: "qwen3-asr".to_owned(),
            maker: "Qwen / handy-computer".to_owned(),
            license: None,
            adapter: ModelAdapter::TranscribeCpp,
            artifact_format: ModelArtifactFormat::Gguf,
            file_name: "Qwen3-ASR-1.7B-Q8_0.gguf".to_owned(),
            repository: "handy-computer/Qwen3-ASR-1.7B-gguf".to_owned(),
            quantization: Some("q8_0".to_owned()),
            source_revision: Some(QWEN_LARGE_REVISION.to_owned()),
            source_sha256: Some(
                "9a0d81792dfea2d5f278b8a63deb3ea6e02139ce42c2301f32ea19c4f77526b7".to_owned(),
            ),
            language_tags: [
                "zh", "en", "yue", "ar", "de", "fr", "es", "pt", "id", "it", "ko", "ru", "th",
                "vi", "ja", "tr", "hi", "ms", "nl", "sv", "da", "fi", "pl", "cs", "fil", "fa",
                "el", "ro", "hu", "mk",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            artifact_bytes: 2_185_030_624,
            word_timing: false,
            hotwords: false,
            supports_translation: None,
            qualification: ModelQualification::Candidate,
            memory_measurements: vec![ModelMemoryMeasurement {
                adapter: ModelAdapter::TranscribeCpp,
                device_name: "AMD Radeon RX 5700 XT".to_owned(),
                compute_api: "vulkan".to_owned(),
                baseline_vram_bytes: Some(831_586_432),
                measured_peak_vram_bytes: 3_559_592_064,
                fixture_id: "user-provided-fa-opus-47.94s-20ms-dxgi-adapter-usage".to_owned(),
            }],
        },
        ModelVariant {
            id: "transcribe-whisper-large-v3-turbo-persian-q4_k_m".to_owned(),
            family: "whisper-large-v3-turbo-persian".to_owned(),
            maker: "givia".to_owned(),
            license: Some("CC-BY-4.0".to_owned()),
            adapter: ModelAdapter::TranscribeCpp,
            artifact_format: ModelArtifactFormat::Gguf,
            file_name: "whisper-large-v3-turbo-persian-Q4_K_M.gguf".to_owned(),
            repository: "givia/whisper-large-v3-turbo-persian-gguf".to_owned(),
            quantization: Some("q4_k_m".to_owned()),
            source_revision: Some("2016bfae1540e1bcd3bc97aab53bbf02a91b1760".to_owned()),
            source_sha256: Some(
                "43f7fe2f3b3eb9b1f24274f6c9d720ec54f708143650c1871d547f1b09ddbbb6".to_owned(),
            ),
            language_tags: vec!["fa".to_owned()],
            artifact_bytes: 536_069_888,
            word_timing: false,
            hotwords: true,
            supports_translation: Some(false),
            qualification: ModelQualification::Candidate,
            memory_measurements: vec![ModelMemoryMeasurement {
                adapter: ModelAdapter::TranscribeCpp,
                device_name: "AMD Radeon RX 5700 XT".to_owned(),
                compute_api: "vulkan".to_owned(),
                baseline_vram_bytes: Some(831_586_432),
                measured_peak_vram_bytes: 1_470_115_968,
                fixture_id: "user-provided-fa-opus-47.94s-20ms-dxgi-adapter-usage".to_owned(),
            }],
        },
        ModelVariant {
            id: "transcribe-parakeet-tdt-0.6b-v3-q8_0".to_owned(),
            family: "parakeet-tdt".to_owned(),
            maker: "NVIDIA / handy-computer".to_owned(),
            license: None,
            adapter: ModelAdapter::TranscribeCpp,
            artifact_format: ModelArtifactFormat::Gguf,
            file_name: "parakeet-tdt-0.6b-v3-Q8_0.gguf".to_owned(),
            repository: "handy-computer/parakeet-tdt-0.6b-v3-gguf".to_owned(),
            quantization: Some("q8_0".to_owned()),
            source_revision: Some(PARAKEET_REVISION.to_owned()),
            source_sha256: Some(
                "5859f77944efcd8eafa23a6350731960b2b55b2203df51f319665c807d802cc7".to_owned(),
            ),
            language_tags: [
                "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv",
                "lt", "mt", "pl", "pt", "ro", "ru", "sk", "sl", "es", "sv", "uk",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            artifact_bytes: 739_508_576,
            word_timing: true,
            hotwords: false,
            supports_translation: None,
            qualification: ModelQualification::Candidate,
            memory_measurements: Vec::new(),
        },
    ]
}

/// Compares measured model peak and current free VRAM without inferring usage
/// from model file size. Callers choose a reserve that accounts for the display
/// driver, context, and other processes.
pub fn assess_memory_fit(
    measured_peak_vram_bytes: Option<u64>,
    current_free_vram_bytes: Option<u64>,
    reserve_bytes: u64,
) -> MemoryFit {
    let (Some(peak), Some(free)) = (measured_peak_vram_bytes, current_free_vram_bytes) else {
        return MemoryFit::Unknown;
    };
    if peak == 0 {
        return MemoryFit::Unknown;
    }
    let Some(remaining) = free.checked_sub(peak) else {
        return MemoryFit::DoesNotFit;
    };
    if remaining < reserve_bytes {
        MemoryFit::Tight
    } else {
        MemoryFit::Fits
    }
}

/// Checks a variant only against measurements collected for the named adapter
/// and compute API. A different GPU or backend remains unknown until measured.
pub fn variant_memory_fit(
    variant: &ModelVariant,
    device_name: &str,
    compute_api: &str,
    current_free_vram_bytes: Option<u64>,
    reserve_bytes: u64,
) -> MemoryFit {
    let measurement = variant.memory_measurements.iter().find(|measurement| {
        measurement.adapter == variant.adapter
            && measurement.device_name == device_name
            && measurement.compute_api.eq_ignore_ascii_case(compute_api)
    });
    assess_memory_fit(
        measurement.map(ModelMemoryMeasurement::measured_incremental_vram_bytes),
        current_free_vram_bytes,
        reserve_bytes,
    )
}

/// Compatibility or artifact error found before inference begins.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ModelError {
    #[error("model artifact does not exist: {0}")]
    MissingArtifact(String),
    #[error("model artifact has an unrecognized header: {0}")]
    UnknownFormat(String),
    #[error("model artifact checksum mismatch: expected {expected}, got {actual}")]
    DigestMismatch { expected: String, actual: String },
    #[error("{adapter} cannot load {format:?} model artifacts")]
    UnsupportedFormat {
        adapter: &'static str,
        format: ModelArtifactFormat,
    },
    #[error("{adapter} runtime is not enabled in this build")]
    RuntimeDisabled { adapter: &'static str },
    #[error("{adapter} does not support the requested {device} device")]
    UnsupportedDevice {
        adapter: &'static str,
        device: &'static str,
    },
    #[error("model {model} does not declare support for language {language}")]
    UnsupportedLanguage { model: String, language: String },
    #[error("model {model} does not support translation to English")]
    UnsupportedTask { model: String },
}

/// Verifies a local artifact against the checksum pinned by its catalog variant.
/// Custom and runtime-managed artifacts without an upstream checksum pass through.
pub fn verify_variant_artifact(
    path: impl AsRef<Path>,
    variant: &ModelVariant,
) -> Result<(), ModelError> {
    let Some(expected) = variant.source_sha256.as_deref() else {
        return Ok(());
    };
    let path = path.as_ref();
    let mut file = File::open(path)
        .map_err(|error| ModelError::MissingArtifact(format!("{} ({error})", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(|error| {
            ModelError::MissingArtifact(format!("{} ({error})", path.display()))
        })?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    let actual = format!("{:x}", hasher.finalize());
    if actual == expected {
        Ok(())
    } else {
        Err(ModelError::DigestMismatch {
            expected: expected.to_owned(),
            actual,
        })
    }
}

/// Describes runtimes compiled into this build and their currently qualified status.
pub fn runtime_capabilities(
    whisper_cpp_enabled: bool,
    whisper_cuda_enabled: bool,
    whisper_vulkan_enabled: bool,
) -> Vec<RuntimeCapability> {
    runtime_capabilities_with_transcribe(
        whisper_cpp_enabled,
        whisper_cuda_enabled,
        whisper_vulkan_enabled,
        false,
        false,
        false,
    )
}

/// Includes transcribe.cpp's independent native and compute-backend build flags.
pub fn runtime_capabilities_with_transcribe(
    whisper_cpp_enabled: bool,
    whisper_cuda_enabled: bool,
    whisper_vulkan_enabled: bool,
    transcribe_cpp_enabled: bool,
    transcribe_cuda_enabled: bool,
    transcribe_vulkan_enabled: bool,
) -> Vec<RuntimeCapability> {
    let mut whisper_compute = vec!["cpu".to_owned()];
    if whisper_cuda_enabled {
        whisper_compute.push("cuda".to_owned());
    }
    if whisper_vulkan_enabled {
        whisper_compute.push("vulkan".to_owned());
    }
    let mut transcribe_compute = Vec::new();
    if transcribe_cpp_enabled {
        transcribe_compute.push("cpu".to_owned());
        if transcribe_cuda_enabled {
            transcribe_compute.push("cuda".to_owned());
        }
        if transcribe_vulkan_enabled {
            transcribe_compute.push("vulkan".to_owned());
        }
    }
    vec![
        RuntimeCapability {
            adapter: ModelAdapter::Wavo,
            accepted_formats: vec![ModelArtifactFormat::Gguf],
            compute_apis: vec!["cpu".to_owned(), "vulkan".to_owned()],
            build_enabled: true,
            hardware_qualified: false,
        },
        RuntimeCapability {
            adapter: ModelAdapter::WhisperCpp,
            accepted_formats: vec![ModelArtifactFormat::Ggml],
            compute_apis: whisper_compute,
            build_enabled: whisper_cpp_enabled,
            hardware_qualified: false,
        },
        RuntimeCapability {
            adapter: ModelAdapter::TranscribeCpp,
            accepted_formats: vec![ModelArtifactFormat::Gguf, ModelArtifactFormat::Ggml],
            compute_apis: transcribe_compute,
            build_enabled: transcribe_cpp_enabled,
            hardware_qualified: false,
        },
    ]
}

/// Filters variants to adapters and artifact formats available in this build.
/// `Auto` includes every build-enabled candidate; explicit device preferences
/// require the corresponding compute API on that adapter.
pub fn compatible_variants<'a>(
    variants: &'a [ModelVariant],
    runtimes: &[RuntimeCapability],
    device: &DevicePreference,
) -> Vec<&'a ModelVariant> {
    let requested_api = match device {
        DevicePreference::Auto => None,
        DevicePreference::Cpu => Some("cpu"),
        DevicePreference::Cuda { .. } => Some("cuda"),
        DevicePreference::Vulkan { .. } => Some("vulkan"),
    };
    variants
        .iter()
        .filter(|variant| {
            runtimes.iter().any(|runtime| {
                runtime.adapter == variant.adapter
                    && runtime.build_enabled
                    && runtime.accepted_formats.contains(&variant.artifact_format)
                    && requested_api.is_none_or(|api| runtime.compute_apis.iter().any(|v| v == api))
            })
        })
        .collect()
}

/// Returns whether a catalog variant is declared to support the requested
/// language. `None`, `auto`, and `multilingual` leave language selection open.
pub fn supports_language(variant: &ModelVariant, requested: Option<&str>) -> bool {
    let Some(requested) = requested
        .map(str::trim)
        .filter(|language| !language.is_empty())
    else {
        return true;
    };
    if requested.eq_ignore_ascii_case("auto") || requested.eq_ignore_ascii_case("multilingual") {
        return true;
    }
    let requested = requested
        .split(['-', '_'])
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase();
    variant.language_tags.iter().any(|tag| {
        tag.eq_ignore_ascii_case("multilingual")
            || tag
                .split(['-', '_'])
                .next()
                .is_some_and(|language| language.eq_ignore_ascii_case(&requested))
    })
}

/// Returns whether a catalog variant declares translation to English support.
pub fn supports_translation(variant: &ModelVariant) -> Option<bool> {
    variant.supports_translation
}

/// Returns whether the catalog can rule out a requested translation task.
/// Unknown model-specific support is left for the runtime to inspect on load.
pub fn supports_requested_task(variant: &ModelVariant, translate_to_english: bool) -> bool {
    !translate_to_english || variant.supports_translation != Some(false)
}

/// Filters build/device-compatible variants by their declared language tags.
pub fn compatible_variants_for_language<'a>(
    variants: &'a [ModelVariant],
    runtimes: &[RuntimeCapability],
    device: &DevicePreference,
    language: Option<&str>,
) -> Vec<&'a ModelVariant> {
    compatible_variants(variants, runtimes, device)
        .into_iter()
        .filter(|variant| supports_language(variant, language))
        .collect()
}

/// Filters by device, declared language support, and known translation support.
pub fn compatible_variants_for_request<'a>(
    variants: &'a [ModelVariant],
    runtimes: &[RuntimeCapability],
    device: &DevicePreference,
    language: Option<&str>,
    translate_to_english: bool,
) -> Vec<&'a ModelVariant> {
    compatible_variants_for_language(variants, runtimes, device, language)
        .into_iter()
        .filter(|variant| supports_requested_task(variant, translate_to_english))
        .collect()
}

/// Reads the artifact header and size without loading model weights.
pub fn inspect_artifact(path: impl AsRef<Path>) -> Result<ModelArtifactInfo, ModelError> {
    let path = path.as_ref();
    let mut file = File::open(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            ModelError::MissingArtifact(path.display().to_string())
        } else {
            ModelError::MissingArtifact(format!("{} ({error})", path.display()))
        }
    })?;
    let size_bytes = file
        .metadata()
        .map_err(|error| ModelError::MissingArtifact(format!("{} ({error})", path.display())))?
        .len();
    let mut magic = [0_u8; 4];
    let count = file
        .read(&mut magic)
        .map_err(|error| ModelError::UnknownFormat(format!("{} ({error})", path.display())))?;
    let format = match &magic[..count] {
        b"GGUF" => ModelArtifactFormat::Gguf,
        // The little-endian GGML magic (0x67676d6c) appears as these bytes.
        b"lmgg" => ModelArtifactFormat::Ggml,
        _ => ModelArtifactFormat::Unknown,
    };
    if format == ModelArtifactFormat::Unknown {
        return Err(ModelError::UnknownFormat(path.display().to_string()));
    }
    Ok(ModelArtifactInfo { format, size_bytes })
}

/// Checks artifact and selected adapter/device compatibility before model loading.
pub fn validate_selection(
    path: impl AsRef<Path>,
    adapter: ModelAdapter,
    device: &DevicePreference,
    whisper_cpp_enabled: bool,
    whisper_cuda_enabled: bool,
    whisper_vulkan_enabled: bool,
) -> Result<ModelArtifactInfo, ModelError> {
    validate_selection_with_transcribe(
        path,
        adapter,
        device,
        whisper_cpp_enabled,
        whisper_cuda_enabled,
        whisper_vulkan_enabled,
        false,
        false,
        false,
    )
}

/// Checks model compatibility across whisper.cpp and transcribe.cpp build features.
#[allow(clippy::too_many_arguments)]
pub fn validate_selection_with_transcribe(
    path: impl AsRef<Path>,
    adapter: ModelAdapter,
    device: &DevicePreference,
    whisper_cpp_enabled: bool,
    whisper_cuda_enabled: bool,
    whisper_vulkan_enabled: bool,
    transcribe_cpp_enabled: bool,
    transcribe_cuda_enabled: bool,
    transcribe_vulkan_enabled: bool,
) -> Result<ModelArtifactInfo, ModelError> {
    let artifact = inspect_artifact(path)?;
    let format_supported = match adapter {
        ModelAdapter::Wavo => artifact.format == ModelArtifactFormat::Gguf,
        ModelAdapter::WhisperCpp => artifact.format == ModelArtifactFormat::Ggml,
        ModelAdapter::TranscribeCpp => {
            matches!(
                artifact.format,
                ModelArtifactFormat::Gguf | ModelArtifactFormat::Ggml
            )
        }
    };
    if !format_supported {
        return Err(ModelError::UnsupportedFormat {
            adapter: adapter.as_str(),
            format: artifact.format,
        });
    }
    if adapter == ModelAdapter::WhisperCpp && !whisper_cpp_enabled {
        return Err(ModelError::RuntimeDisabled {
            adapter: adapter.as_str(),
        });
    }
    if adapter == ModelAdapter::TranscribeCpp && !transcribe_cpp_enabled {
        return Err(ModelError::RuntimeDisabled {
            adapter: adapter.as_str(),
        });
    }
    match (adapter, device) {
        (ModelAdapter::Wavo, DevicePreference::Cuda { .. }) => {
            return Err(ModelError::UnsupportedDevice {
                adapter: "wavo",
                device: "CUDA",
            });
        }
        (ModelAdapter::WhisperCpp, DevicePreference::Vulkan { .. }) if !whisper_vulkan_enabled => {
            return Err(ModelError::UnsupportedDevice {
                adapter: "whisper.cpp",
                device: "Vulkan (not enabled in this build)",
            });
        }
        (ModelAdapter::WhisperCpp, DevicePreference::Cuda { .. }) if !whisper_cuda_enabled => {
            return Err(ModelError::UnsupportedDevice {
                adapter: "whisper.cpp",
                device: "CUDA (not enabled in this build)",
            });
        }
        (ModelAdapter::TranscribeCpp, DevicePreference::Vulkan { .. })
            if !transcribe_vulkan_enabled =>
        {
            return Err(ModelError::UnsupportedDevice {
                adapter: "transcribe.cpp",
                device: "Vulkan (not enabled in this build)",
            });
        }
        (ModelAdapter::TranscribeCpp, DevicePreference::Cuda { .. })
            if !transcribe_cuda_enabled =>
        {
            return Err(ModelError::UnsupportedDevice {
                adapter: "transcribe.cpp",
                device: "CUDA (not enabled in this build)",
            });
        }
        _ => {}
    }
    Ok(artifact)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn variant(adapter: ModelAdapter, format: ModelArtifactFormat, id: &str) -> ModelVariant {
        ModelVariant {
            id: id.to_owned(),
            family: "whisper".to_owned(),
            maker: "community".to_owned(),
            license: None,
            adapter,
            artifact_format: format,
            file_name: format!("{id}.bin"),
            repository: "local".to_owned(),
            quantization: None,
            source_revision: None,
            source_sha256: None,
            language_tags: vec!["fa".to_owned(), "en".to_owned()],
            artifact_bytes: 1024,
            word_timing: true,
            hotwords: true,
            supports_translation: None,
            qualification: ModelQualification::Candidate,
            memory_measurements: Vec::new(),
        }
    }

    #[test]
    fn recognizes_headers_and_reports_size() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let gguf = directory.path().join("candidate.bin");
        fs::write(&gguf, b"GGUFweights").expect("write GGUF fixture");
        assert_eq!(
            inspect_artifact(&gguf).expect("inspect GGUF"),
            ModelArtifactInfo {
                format: ModelArtifactFormat::Gguf,
                size_bytes: 11,
            }
        );
        let ggml = directory.path().join("legacy.bin");
        fs::write(&ggml, b"lmggweights").expect("write GGML fixture");
        assert_eq!(
            inspect_artifact(ggml).expect("inspect GGML").format,
            ModelArtifactFormat::Ggml
        );
    }

    #[test]
    fn selection_rejects_wrong_artifact_runtime_and_backend() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let gguf = directory.path().join("model");
        fs::write(&gguf, b"GGUF").expect("write fixture");
        assert!(matches!(
            validate_selection(
                &gguf,
                ModelAdapter::WhisperCpp,
                &DevicePreference::Cpu,
                true,
                false,
                false
            ),
            Err(ModelError::UnsupportedFormat { .. })
        ));
        assert!(matches!(
            validate_selection(
                &gguf,
                ModelAdapter::Wavo,
                &DevicePreference::Cuda { device_index: 0 },
                true,
                false,
                false
            ),
            Err(ModelError::UnsupportedDevice { .. })
        ));
        assert!(
            validate_selection(
                &gguf,
                ModelAdapter::Wavo,
                &DevicePreference::Vulkan { adapter_id: None },
                false,
                false,
                false
            )
            .is_ok()
        );

        let ggml = directory.path().join("whisper");
        fs::write(&ggml, b"lmgg").expect("write fixture");
        assert!(matches!(
            validate_selection(
                &ggml,
                ModelAdapter::WhisperCpp,
                &DevicePreference::Vulkan { adapter_id: None },
                true,
                false,
                false
            ),
            Err(ModelError::UnsupportedDevice { .. })
        ));
        assert!(
            validate_selection(
                &ggml,
                ModelAdapter::WhisperCpp,
                &DevicePreference::Vulkan { adapter_id: None },
                true,
                false,
                true
            )
            .is_ok()
        );
        assert!(matches!(
            validate_selection(
                &ggml,
                ModelAdapter::WhisperCpp,
                &DevicePreference::Cpu,
                false,
                false,
                false
            ),
            Err(ModelError::RuntimeDisabled { .. })
        ));
        assert!(matches!(
            validate_selection(
                &ggml,
                ModelAdapter::WhisperCpp,
                &DevicePreference::Cuda { device_index: 0 },
                true,
                false,
                false
            ),
            Err(ModelError::UnsupportedDevice { .. })
        ));
        assert!(
            validate_selection(
                &ggml,
                ModelAdapter::WhisperCpp,
                &DevicePreference::Cuda { device_index: 0 },
                true,
                true,
                false
            )
            .is_ok()
        );
    }

    #[test]
    fn transcribe_selection_accepts_gguf_and_requires_its_own_backend_flags() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let gguf = directory.path().join("qwen.gguf");
        fs::write(&gguf, b"GGUF").expect("write fixture");

        assert!(
            validate_selection_with_transcribe(
                &gguf,
                ModelAdapter::TranscribeCpp,
                &DevicePreference::Cpu,
                false,
                false,
                false,
                true,
                false,
                false,
            )
            .is_ok()
        );
        assert!(matches!(
            validate_selection_with_transcribe(
                &gguf,
                ModelAdapter::TranscribeCpp,
                &DevicePreference::Vulkan { adapter_id: None },
                false,
                false,
                false,
                true,
                false,
                false,
            ),
            Err(ModelError::UnsupportedDevice { .. })
        ));
        assert!(
            validate_selection_with_transcribe(
                &gguf,
                ModelAdapter::TranscribeCpp,
                &DevicePreference::Vulkan { adapter_id: None },
                false,
                false,
                false,
                true,
                false,
                true,
            )
            .is_ok()
        );
    }

    #[test]
    fn capability_matrix_keeps_qualification_distinct_from_build_availability() {
        let capabilities = runtime_capabilities(false, false, true);
        assert!(capabilities[0].build_enabled);
        assert!(capabilities[0].compute_apis.contains(&"vulkan".to_owned()));
        assert!(!capabilities[0].hardware_qualified);
        assert!(!capabilities[1].build_enabled);
        assert!(capabilities[1].compute_apis.contains(&"vulkan".to_owned()));

        let gpu_build = runtime_capabilities(true, true, true);
        assert!(gpu_build[1].build_enabled);
        assert_eq!(gpu_build[1].compute_apis, ["cpu", "cuda", "vulkan"]);
        assert!(!gpu_build[1].hardware_qualified);
    }

    #[test]
    fn transcribe_cpp_has_an_independent_build_and_device_capability_row() {
        let runtimes = runtime_capabilities_with_transcribe(false, false, false, true, true, true);
        let transcribe = runtimes
            .iter()
            .find(|runtime| runtime.adapter == ModelAdapter::TranscribeCpp)
            .expect("transcribe.cpp capability row");

        assert!(transcribe.build_enabled);
        assert_eq!(transcribe.compute_apis, ["cpu", "cuda", "vulkan"]);
        assert!(!transcribe.hardware_qualified);
    }

    #[test]
    fn shared_catalog_filters_by_build_adapter_format_and_device() {
        let variants = vec![
            variant(
                ModelAdapter::Wavo,
                ModelArtifactFormat::Gguf,
                "wavo-whisper",
            ),
            variant(
                ModelAdapter::WhisperCpp,
                ModelArtifactFormat::Ggml,
                "whisper-cpp-small",
            ),
            variant(
                ModelAdapter::WhisperCpp,
                ModelArtifactFormat::Gguf,
                "invalid-whisper-format",
            ),
        ];
        let runtimes = runtime_capabilities(true, true, false);

        let automatic = compatible_variants(&variants, &runtimes, &DevicePreference::Auto);
        assert_eq!(automatic.len(), 2);
        let cpu = compatible_variants(&variants, &runtimes, &DevicePreference::Cpu);
        assert_eq!(cpu.len(), 2);
        let cuda = compatible_variants(
            &variants,
            &runtimes,
            &DevicePreference::Cuda { device_index: 0 },
        );
        assert_eq!(cuda.len(), 1);
        assert_eq!(cuda[0].adapter, ModelAdapter::WhisperCpp);
        let vulkan = compatible_variants(
            &variants,
            &runtimes,
            &DevicePreference::Vulkan { adapter_id: None },
        );
        assert_eq!(vulkan.len(), 1);
        assert_eq!(vulkan[0].adapter, ModelAdapter::Wavo);
    }

    #[test]
    fn language_filter_matches_locale_codes_and_keeps_auto_open() {
        let persian = variant(ModelAdapter::Wavo, ModelArtifactFormat::Gguf, "persian");
        let english_only = ModelVariant {
            language_tags: vec!["en".to_owned()],
            ..variant(ModelAdapter::Wavo, ModelArtifactFormat::Gguf, "english")
        };

        assert!(supports_language(&persian, Some("fa-IR")));
        assert!(supports_language(&persian, Some("FA_ir")));
        assert!(supports_language(&persian, Some("auto")));
        assert!(supports_language(&persian, None));
        assert!(!supports_language(&english_only, Some("fa")));
        assert!(supports_language(&english_only, Some("en-US")));
    }

    #[test]
    fn compatible_language_filter_composes_with_device_and_build_support() {
        let variants = vec![
            variant(ModelAdapter::Wavo, ModelArtifactFormat::Gguf, "persian"),
            ModelVariant {
                language_tags: vec!["en".to_owned()],
                ..variant(ModelAdapter::Wavo, ModelArtifactFormat::Gguf, "english")
            },
        ];
        let runtimes = runtime_capabilities(false, false, false);
        let filtered = compatible_variants_for_language(
            &variants,
            &runtimes,
            &DevicePreference::Cpu,
            Some("fa-IR"),
        );

        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].id, "persian");
        assert!(
            compatible_variants_for_language(
                &variants,
                &runtimes,
                &DevicePreference::Cuda { device_index: 0 },
                Some("fa"),
            )
            .is_empty()
        );
    }

    #[test]
    fn translation_filter_excludes_known_unsupported_models_and_keeps_dynamic_models() {
        let variants = vec![
            ModelVariant {
                supports_translation: Some(false),
                ..variant(ModelAdapter::Wavo, ModelArtifactFormat::Gguf, "wavo-asr")
            },
            ModelVariant {
                supports_translation: Some(true),
                ..variant(
                    ModelAdapter::WhisperCpp,
                    ModelArtifactFormat::Ggml,
                    "whisper",
                )
            },
            variant(
                ModelAdapter::TranscribeCpp,
                ModelArtifactFormat::Gguf,
                "runtime-probed",
            ),
        ];
        let runtimes = runtime_capabilities_with_transcribe(true, false, false, true, false, false);
        let filtered = compatible_variants_for_request(
            &variants,
            &runtimes,
            &DevicePreference::Cpu,
            None,
            true,
        );

        assert_eq!(
            filtered
                .iter()
                .map(|variant| variant.id.as_str())
                .collect::<Vec<_>>(),
            ["whisper", "runtime-probed"]
        );
    }

    #[test]
    fn whisper_cpp_catalog_has_pinned_quantized_persian_capable_variants() {
        let variants = whisper_cpp_variants();

        assert_eq!(variants.len(), 8);
        assert!(variants.iter().all(|variant| {
            variant.adapter == ModelAdapter::WhisperCpp
                && variant.artifact_format == ModelArtifactFormat::Ggml
                && variant.language_tags.contains(&"fa".to_owned())
                && variant.quantization.is_some()
                && variant
                    .source_sha256
                    .as_ref()
                    .is_some_and(|digest| digest.len() == 64)
                && variant
                    .source_revision
                    .as_ref()
                    .is_some_and(|revision| revision.len() == 40)
                && variant.qualification == ModelQualification::Candidate
                && variant.memory_measurements.is_empty()
                && variant.supports_translation == Some(true)
        }));
        assert!(variants.iter().any(|variant| {
            variant.id == "whisper-cpp-large-v3-turbo-q5_0"
                && variant.file_name == "ggml-large-v3-turbo-q5_0.bin"
        }));
    }

    #[test]
    fn transcribe_catalog_pins_multilingual_and_word_timing_candidates() {
        let variants = transcribe_cpp_variants();
        let qwen = variants
            .iter()
            .find(|variant| variant.id == "transcribe-qwen3-asr-0.6b-q8_0")
            .expect("Qwen candidate");
        let qwen_large = variants
            .iter()
            .find(|variant| variant.id == "transcribe-qwen3-asr-1.7b-q8_0")
            .expect("large Qwen candidate");
        let persian_whisper = variants
            .iter()
            .find(|variant| variant.id == "transcribe-whisper-large-v3-turbo-persian-q4_k_m")
            .expect("Persian Whisper Q4 candidate");
        let parakeet = variants
            .iter()
            .find(|variant| variant.family == "parakeet-tdt")
            .expect("Parakeet candidate");

        assert!(qwen.language_tags.iter().any(|language| language == "fa"));
        assert!(!qwen.word_timing);
        assert_eq!(qwen.supports_translation, None);
        assert_eq!(qwen.memory_measurements.len(), 1);
        assert_eq!(
            qwen.memory_measurements[0].measured_incremental_vram_bytes(),
            1_332_482_048
        );
        assert_eq!(qwen_large.file_name, "Qwen3-ASR-1.7B-Q8_0.gguf");
        assert_eq!(qwen_large.artifact_bytes, 2_185_030_624);
        assert_eq!(
            qwen_large.source_revision.as_deref(),
            Some("0e0a596e3959c3f3f2ab7d443a5b6f0f4a4bba6f")
        );
        assert_eq!(
            qwen_large.source_sha256.as_deref(),
            Some("9a0d81792dfea2d5f278b8a63deb3ea6e02139ce42c2301f32ea19c4f77526b7")
        );
        assert!(
            qwen_large
                .language_tags
                .iter()
                .any(|language| language == "fa")
        );
        assert!(!qwen_large.word_timing);
        assert_eq!(qwen_large.memory_measurements.len(), 1);
        assert_eq!(
            qwen_large.memory_measurements[0].measured_incremental_vram_bytes(),
            2_728_005_632
        );
        assert_eq!(
            qwen_large.memory_measurements[0].fixture_id,
            "user-provided-fa-opus-47.94s-20ms-dxgi-adapter-usage"
        );
        assert_eq!(
            persian_whisper.repository,
            "givia/whisper-large-v3-turbo-persian-gguf"
        );
        assert_eq!(persian_whisper.artifact_bytes, 536_069_888);
        assert_eq!(
            persian_whisper.source_revision.as_deref(),
            Some("2016bfae1540e1bcd3bc97aab53bbf02a91b1760")
        );
        assert_eq!(
            persian_whisper.source_sha256.as_deref(),
            Some("43f7fe2f3b3eb9b1f24274f6c9d720ec54f708143650c1871d547f1b09ddbbb6")
        );
        assert_eq!(persian_whisper.license.as_deref(), Some("CC-BY-4.0"));
        assert_eq!(persian_whisper.language_tags, ["fa"]);
        assert!(!persian_whisper.word_timing);
        assert!(persian_whisper.hotwords);
        assert_eq!(persian_whisper.supports_translation, Some(false));
        assert_eq!(persian_whisper.memory_measurements.len(), 1);
        assert_eq!(
            persian_whisper.memory_measurements[0].measured_incremental_vram_bytes(),
            638_529_536
        );
        assert_eq!(
            persian_whisper.memory_measurements[0].fixture_id,
            "user-provided-fa-opus-47.94s-20ms-dxgi-adapter-usage"
        );
        assert!(parakeet.word_timing);
        assert_eq!(parakeet.supports_translation, None);
        assert!(
            !parakeet
                .language_tags
                .iter()
                .any(|language| language == "fa")
        );
        assert!(variants.iter().all(|variant| {
            variant.adapter == ModelAdapter::TranscribeCpp
                && variant
                    .source_sha256
                    .as_ref()
                    .is_some_and(|digest| digest.len() == 64)
                && variant
                    .source_revision
                    .as_ref()
                    .is_some_and(|revision| revision.len() == 40)
        }));
    }

    #[test]
    fn verifies_catalog_artifact_sha256_without_loading_weights() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let artifact = directory.path().join("whisper.bin");
        let bytes = b"GGUF deterministic fixture";
        fs::write(&artifact, bytes).expect("write artifact");
        let mut model = variant(
            ModelAdapter::WhisperCpp,
            ModelArtifactFormat::Ggml,
            "fixture",
        );
        model.source_sha256 = Some(format!("{:x}", Sha256::digest(bytes)));

        assert!(verify_variant_artifact(&artifact, &model).is_ok());
        fs::write(&artifact, b"different artifact").expect("replace artifact");
        assert!(matches!(
            verify_variant_artifact(&artifact, &model),
            Err(ModelError::DigestMismatch { .. })
        ));
    }

    #[test]
    fn memory_fit_requires_a_measured_peak_and_uses_current_free_memory() {
        let reserve = 512 * 1024 * 1024;
        assert_eq!(
            assess_memory_fit(None, Some(4_000_000_000), reserve),
            MemoryFit::Unknown
        );
        assert_eq!(
            assess_memory_fit(Some(0), Some(4_000_000_000), reserve),
            MemoryFit::Unknown
        );
        assert_eq!(
            assess_memory_fit(Some(2_500_000_000), Some(3_200_000_000), 500_000_000),
            MemoryFit::Fits
        );
        assert_eq!(
            assess_memory_fit(Some(2_500_000_000), Some(3_000_000_000), 600_000_000),
            MemoryFit::Tight
        );
        assert_eq!(
            assess_memory_fit(Some(4_100_000_000), Some(4_000_000_000), reserve),
            MemoryFit::DoesNotFit
        );

        let mut model = variant(ModelAdapter::Wavo, ModelArtifactFormat::Gguf, "fixture");
        assert_eq!(
            variant_memory_fit(&model, "AMD Radeon", "vulkan", Some(4_000_000_000), reserve),
            MemoryFit::Unknown
        );
        model.memory_measurements.push(ModelMemoryMeasurement {
            adapter: ModelAdapter::Wavo,
            device_name: "AMD Radeon".to_owned(),
            compute_api: "Vulkan".to_owned(),
            baseline_vram_bytes: Some(1_000_000_000),
            measured_peak_vram_bytes: 2_500_000_000,
            fixture_id: "fa-noisy-lecture-v1".to_owned(),
        });
        assert_eq!(
            variant_memory_fit(&model, "AMD Radeon", "vulkan", Some(4_000_000_000), reserve),
            MemoryFit::Fits
        );
        assert_eq!(
            variant_memory_fit(
                &model,
                "AMD Radeon",
                "vulkan",
                Some(2_000_000_000),
                500_000_000
            ),
            MemoryFit::Fits
        );
        assert_eq!(
            variant_memory_fit(&model, "other GPU", "vulkan", Some(4_000_000_000), reserve),
            MemoryFit::Unknown
        );
    }
}
