//! Model artifact inspection and adapter/backend compatibility checks.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use lecturetron_domain::DevicePreference;
use serde::Serialize;
use thiserror::Error;

/// Inference adapter that can consume a model artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelAdapter {
    Wavo,
    WhisperCpp,
}

impl ModelAdapter {
    /// Stable adapter key used in reports and configuration.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wavo => "wavo",
            Self::WhisperCpp => "whisper_cpp",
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

/// Adapter-specific artifact for one model variant in the shared catalog.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ModelVariant {
    pub id: String,
    pub family: String,
    pub maker: String,
    pub adapter: ModelAdapter,
    pub artifact_format: ModelArtifactFormat,
    pub file_name: String,
    pub repository: String,
    pub language_tags: Vec<String>,
    pub artifact_bytes: u64,
    pub word_timing: bool,
    pub hotwords: bool,
    pub qualification: ModelQualification,
}

/// Compatibility or artifact error found before inference begins.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ModelError {
    #[error("model artifact does not exist: {0}")]
    MissingArtifact(String),
    #[error("model artifact has an unrecognized header: {0}")]
    UnknownFormat(String),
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
}

/// Describes runtimes compiled into this build and their currently qualified status.
pub fn runtime_capabilities(
    whisper_cpp_enabled: bool,
    whisper_cuda_enabled: bool,
    whisper_vulkan_enabled: bool,
) -> Vec<RuntimeCapability> {
    let mut whisper_compute = vec!["cpu".to_owned()];
    if whisper_cuda_enabled {
        whisper_compute.push("cuda".to_owned());
    }
    if whisper_vulkan_enabled {
        whisper_compute.push("vulkan".to_owned());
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
        // whisper.cpp's legacy ggml model header uses the little-endian "ggml" magic.
        b"ggml" => ModelArtifactFormat::Ggml,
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
    let artifact = inspect_artifact(path)?;
    let expected = match adapter {
        ModelAdapter::Wavo => ModelArtifactFormat::Gguf,
        ModelAdapter::WhisperCpp => ModelArtifactFormat::Ggml,
    };
    if artifact.format != expected {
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
            adapter,
            artifact_format: format,
            file_name: format!("{id}.bin"),
            repository: "local".to_owned(),
            language_tags: vec!["fa".to_owned(), "en".to_owned()],
            artifact_bytes: 1024,
            word_timing: true,
            hotwords: true,
            qualification: ModelQualification::Candidate,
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
        fs::write(&ggml, b"ggmlweights").expect("write GGML fixture");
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
        fs::write(&ggml, b"ggml").expect("write fixture");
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
}
