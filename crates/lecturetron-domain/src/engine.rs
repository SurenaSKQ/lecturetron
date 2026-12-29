use serde::{Deserialize, Serialize};

/// Identifies an inference implementation without coupling the domain to it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EngineId(String);

impl EngineId {
    /// Creates an identifier from a stable, non-empty engine name.
    pub fn new(value: impl Into<String>) -> Option<Self> {
        let value = value.into();
        (!value.trim().is_empty()).then_some(Self(value))
    }

    /// Returns the stable engine name.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Identifies a model independently of its runtime or artifact format.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelId(String);

impl ModelId {
    /// Creates an identifier from a stable, non-empty model name.
    pub fn new(value: impl Into<String>) -> Option<Self> {
        let value = value.into();
        (!value.trim().is_empty()).then_some(Self(value))
    }

    /// Returns the stable model name.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The compute API requested by the caller or reported by a loaded engine.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "api", rename_all = "snake_case")]
pub enum ComputeApi {
    Cpu,
    Cuda { device_index: u32 },
    Vulkan { adapter_id: Option<String> },
    Dx12 { adapter_id: Option<String> },
    DirectMl { adapter_id: Option<String> },
    Metal { adapter_id: Option<String> },
    CoreMl,
    Other { name: String },
}

/// Classifies a compute device reported by a runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceKind {
    DiscreteGpu,
    IntegratedGpu,
    SoftwareGpu,
    OtherGpu,
    Cpu,
    NeuralEngine,
    Unknown,
}

/// Hardware identity reported by an inference runtime.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputeDevice {
    pub name: String,
    pub api: ComputeApi,
    pub kind: DeviceKind,
    pub driver: String,
    /// Total memory reported by the runtime, when available.
    #[serde(default)]
    pub total_memory_bytes: Option<u64>,
    /// Free memory reported by the runtime, when available.
    #[serde(default)]
    pub free_memory_bytes: Option<u64>,
    /// Current memory usage reported by the runtime, when available.
    #[serde(default)]
    pub used_memory_bytes: Option<u64>,
}

/// A user's requested device. The resolved device is reported separately.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "preference", rename_all = "snake_case")]
pub enum DevicePreference {
    #[default]
    Auto,
    Cpu,
    Cuda {
        device_index: u32,
    },
    Vulkan {
        adapter_id: Option<String>,
    },
}

/// Indicates whether the engine can return word-level or segment-level timing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimingSupport {
    None,
    Segment,
    Word,
}

/// Describes an engine's language behavior without prescribing normalization.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageSupport {
    pub multilingual: bool,
    pub detection: bool,
    /// Language tags reported by the engine, such as `fa` or `en`.
    pub language_tags: Vec<String>,
}

/// Runtime setting that a loaded adapter and model can honor for a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineSetting {
    Temperature,
    FallbackTemperatures,
    BatchSize,
    BeamSize,
    BestOf,
    Dtype,
    VramLimit,
}

/// Capabilities supplied by a specific engine and model combination.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineCapabilities {
    pub compute_apis: Vec<ComputeApi>,
    pub language: LanguageSupport,
    /// Whether the loaded model can translate recognized speech to English.
    #[serde(default)]
    pub supports_translation: Option<bool>,
    pub timing: TimingSupport,
    pub max_window_seconds: Option<u32>,
    pub hotwords: bool,
    pub streaming: bool,
    /// Model and adapter controls accepted by this runtime.
    #[serde(default)]
    pub settings: Vec<EngineSetting>,
}

/// Resolved identity and capabilities of the engine actually loaded for a run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineDescriptor {
    pub engine_id: EngineId,
    pub engine_version: String,
    pub model_id: ModelId,
    pub model_revision: Option<String>,
    pub artifact_digest: Option<String>,
    pub quantization: Option<String>,
    pub actual_compute_api: ComputeApi,
    pub capabilities: EngineCapabilities,
}
