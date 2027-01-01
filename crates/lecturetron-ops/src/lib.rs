//! Shared workflow operations used by all LectureTron surfaces.

mod events;
mod exports;
mod jobs;
mod legacy_import;
mod merge;
mod model_fetch;
mod revisions;
mod workspace;
pub(crate) use events::publish_workspace_event;
pub use events::{WorkspaceEvent, WorkspaceEventKind, subscribe_workspace_events};
pub use exports::{
    ExportError, ExportExecutionSummary, ExportFormat, ExportRequest, export_history,
    export_revision, export_revisions, recover_interrupted_exports, reexport,
};
pub use jobs::{
    RunChunkSnapshot, RunDetailSnapshot, list_runs, run_detail_snapshot,
    transcribe_range_with_control, transcribe_source, transcribe_source_with_control,
};
pub use lecturetron_models::ModelVariant;
pub use lecturetron_project::{ReviewItemSummary, RevisionEditHistoryState};
pub use legacy_import::{LegacyImportSummary, import_python_project};
pub use model_fetch::{
    ModelFetchError, ModelFetchPhase, ModelFetchProgress, ModelFetchSummary,
    default_models_directory, fetch_model_variant, fetch_model_variant_with_control,
    fetch_model_variant_with_progress, find_local_model_artifact, install_model_variant,
    recover_interrupted_model_downloads,
};
pub use revisions::{
    RevisionChangeKind, RevisionDiff, SegmentRevisionChange, add_revision_review_item,
    cancel_revision, compare_revisions, create_draft_revision, create_normalized_revision,
    delete_revision_segment, edit_revision_segment, merge_revision_segments, publish_revision,
    redo_revision_edit, resolve_revision_review_item, restore_engine_segment, revision_catalog,
    revision_edit_history_state, revision_review_items, revision_snapshot, split_revision_segment,
    undo_revision_edit,
};
pub use workspace::{
    WorkspaceActivity, WorkspaceActivityKind, WorkspaceNextAction, WorkspaceSnapshot,
    workspace_snapshot,
};

use lecturetron_audio::{
    AudioDenoiser, AudioError, DEFAULT_BLOCK_SECONDS, EnergyVad, EnergyVadConfig, PlannedChunk,
    SpeechRegion, WaveformBucket, plan_chunks, stream_audio, stream_waveform,
};
use lecturetron_config::{
    ChunkingSettings, ConfigError, DenoiseSettings, EffectiveConfig, ResponseFormat, Runtime, Task,
    VadBackend, apply_profile, profiles, validate,
};
use lecturetron_domain::RunId;
use lecturetron_domain::{ComputeApi, ComputeDevice, DevicePreference, ModelId, Segment, SourceId};
use lecturetron_infer_http::{
    HttpAsrConfig, HttpAsrEngine, discover_models as discover_http_models,
};
use lecturetron_infer_tinyasr::TinyAsrEngine;
use lecturetron_infer_transcribe::TranscribeCppEngine;
#[cfg(feature = "transcribe-cpp")]
use lecturetron_infer_transcribe::available_devices as transcribe_available_devices;
use lecturetron_infer_wavo::WavoEngine;
use lecturetron_infer_wavo::{
    WavoModelSummary, available_devices as wavo_available_devices, available_models,
};
use lecturetron_infer_whisper::WhisperCppEngine;
use lecturetron_inference::{
    AsrEngine, AudioBlock, CancellationToken, DecodeOptions, InferenceError,
};
use lecturetron_models::{
    ModelAdapter, ModelError, ModelMemoryMeasurement, ModelQualification, RuntimeCapability,
    compatible_variants, compatible_variants_for_language, compatible_variants_for_request,
    runtime_capabilities_with_transcribe, supports_language, supports_requested_task,
    validate_selection_with_transcribe, verify_variant_artifact, whisper_cpp_variants,
};
use lecturetron_project::{
    ChunkSave, ProjectError, ProjectStore, ProjectSummary, RunResume, RunStart, RunSummary,
    SourceSummary,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;
use thiserror::Error;

/// A versioned report of the local inference and platform environment.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DoctorReport {
    pub schema_version: u32,
    pub operating_system: String,
    pub architecture: String,
    pub cpu_available: bool,
    pub devices: Vec<ComputeDevice>,
    pub device_probe_error: Option<String>,
}

/// A short profile record for a terminal or desktop list.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProfileSummary {
    pub name: String,
    pub description: String,
}

/// A versioned snapshot of model metadata provided by the wavo catalog.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ModelCatalogReport {
    pub schema_version: u32,
    pub engine: String,
    pub models: Vec<WavoModelSummary>,
    pub runtimes: Vec<RuntimeCapability>,
    pub variants: Vec<ModelVariant>,
}

/// Errors from shared settings operations.
#[derive(Debug, Error)]
pub enum OpsError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Project(#[from] ProjectError),
    #[error(transparent)]
    Audio(#[from] AudioError),
    #[error(transparent)]
    Inference(#[from] InferenceError),
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error("run failed: {0}")]
    Run(String),
    #[error("an identifier cannot be empty")]
    EmptyIdentifier,
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("legacy state database could not be read: {0}")]
    LegacyStateDatabase(#[from] rusqlite::Error),
}

/// Inputs for one local wavo transcription run.
pub struct RunRequest<'a> {
    pub project_path: &'a Path,
    pub source_id: Option<&'a str>,
    pub model_path: &'a Path,
    pub model_id: &'a str,
    pub backend: AsrBackend,
    /// Optional runtime override. `Auto` keeps the explicit backend supplied
    /// by the caller while ignoring a project's saved HTTP preference.
    pub runtime_override: Option<Runtime>,
    pub profile: Option<&'a str>,
    /// Per-source language hint applied after the selected profile.
    pub language_override: Option<&'a str>,
    pub device: DevicePreference,
    pub resume_run_id: Option<&'a str>,
}

/// Concrete inference adapter selected for a transcription run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AsrBackend {
    #[default]
    Wavo,
    WhisperCpp,
    TranscribeCpp,
    TinyAsr,
    Http,
}

/// Result of one persisted transcription run.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RunExecutionSummary {
    pub run: RunSummary,
    pub segment_count: usize,
}

/// Cooperative pause/cancellation token for a transcription job. Pause takes
/// effect after the active chunk is saved. Cancellation is checked at audio and
/// chunk boundaries, and adapters that support in-call cancellation may stop
/// the active inference early. An interrupted chunk remains retryable; chunks
/// already committed to the project stay available for resume.
#[derive(Clone, Default)]
pub struct RunControl {
    directive: Arc<AtomicU8>,
    cancellation: CancellationToken,
}

impl RunControl {
    /// Requests a pause after the current model call and durable chunk save.
    pub fn pause(&self) {
        let _ = self
            .directive
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire);
    }

    /// Requests cancellation of a running job.
    pub fn cancel(&self) {
        self.directive.store(2, Ordering::Release);
        self.cancellation.cancel();
    }

    /// Reports whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.directive.load(Ordering::Acquire) == 2
    }

    /// Reports whether either pause or cancellation has been requested.
    pub fn is_stopped(&self) -> bool {
        self.directive.load(Ordering::Acquire) != 0
    }

    fn cancellation_token(&self) -> CancellationToken {
        self.cancellation.clone()
    }

    fn stop_marker(&self) -> Option<&'static str> {
        match self.directive.load(Ordering::Acquire) {
            1 => Some(RUN_PAUSED_MARKER),
            2 => Some(RUN_CANCELLED_MARKER),
            _ => None,
        }
    }
}

const RUN_CANCELLED_MARKER: &str = "lecturetron-run-cancelled-at-durable-boundary";
const RUN_PAUSED_MARKER: &str = "lecturetron-run-paused-at-durable-boundary";

/// Bounded waveform data for an audio timeline, ready for GUI or CLI rendering.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WaveformSnapshot {
    pub schema_version: u32,
    pub bucket_ms: u32,
    pub duration_seconds: f64,
    pub buckets: Vec<WaveformBucket>,
}

/// One chunk in the no-model planning preview.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PlannedChunkSummary {
    pub ordinal: u32,
    pub core_start_seconds: f64,
    pub core_end_seconds: f64,
    pub audio_start_seconds: f64,
    pub audio_end_seconds: f64,
}

/// Shared ops preview of the effective long-form chunk plan.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SourcePlanSummary {
    pub schema_version: u32,
    pub source_id: String,
    pub source_name: String,
    pub profile: Option<String>,
    pub duration_seconds: f64,
    /// `None` means speech detection was disabled for this plan.
    pub speech_ratio: Option<f64>,
    pub effective_config: EffectiveConfig,
    pub chunks: Vec<PlannedChunkSummary>,
}

/// Returns the machine and available runtime device snapshot.
pub fn doctor_report() -> DoctorReport {
    let (wavo_devices, device_probe_error) = match wavo_available_devices() {
        Ok(devices) => (devices, None),
        Err(error) => (Vec::new(), Some(error.to_string())),
    };
    #[allow(unused_mut)]
    let mut devices = wavo_devices;
    #[cfg(feature = "transcribe-cpp")]
    devices.extend(transcribe_available_devices().unwrap_or_default());
    #[cfg(feature = "whisper-cpp")]
    devices.extend(lecturetron_infer_whisper::available_devices());
    merge_device_memory_snapshots(&mut devices);
    DoctorReport {
        schema_version: 2,
        operating_system: std::env::consts::OS.to_owned(),
        architecture: std::env::consts::ARCH.to_owned(),
        cpu_available: true,
        devices,
        device_probe_error,
    }
}

#[derive(Clone, Copy)]
struct DeviceMemorySnapshot {
    total_bytes: Option<u64>,
    free_bytes: Option<u64>,
    used_bytes: Option<u64>,
}

fn merge_device_memory_snapshots(devices: &mut [ComputeDevice]) {
    let memory_by_name: BTreeMap<String, DeviceMemorySnapshot> = devices
        .iter()
        .filter(|device| {
            device.total_memory_bytes.is_some()
                || device.free_memory_bytes.is_some()
                || device.used_memory_bytes.is_some()
        })
        .map(|device| {
            (
                device.name.trim().to_lowercase(),
                DeviceMemorySnapshot {
                    total_bytes: device.total_memory_bytes,
                    free_bytes: device.free_memory_bytes,
                    used_bytes: device.used_memory_bytes,
                },
            )
        })
        .collect();
    for device in devices {
        if let Some(snapshot) = memory_by_name.get(&device.name.trim().to_lowercase()) {
            device.total_memory_bytes = device.total_memory_bytes.or(snapshot.total_bytes);
            device.free_memory_bytes = device.free_memory_bytes.or(snapshot.free_bytes);
            device.used_memory_bytes = device.used_memory_bytes.or(snapshot.used_bytes);
        }
    }
}

/// Returns the named profile catalog.
pub fn profile_catalog() -> Vec<ProfileSummary> {
    profiles()
        .into_iter()
        .map(|profile| ProfileSummary {
            name: profile.name.to_owned(),
            description: profile.description.to_owned(),
        })
        .collect()
}

/// Resolves and validates the effective configuration for a profile.
pub fn effective_config(profile_name: Option<&str>) -> Result<EffectiveConfig, OpsError> {
    let mut config = EffectiveConfig::default();
    if let Some(name) = profile_name {
        apply_profile(&mut config, name)?;
    } else {
        validate(&config)?;
    }
    Ok(config)
}

/// Loads and validates the effective project configuration after applying a profile.
pub fn project_effective_config(
    project_path: impl AsRef<Path>,
    profile_name: Option<&str>,
) -> Result<EffectiveConfig, OpsError> {
    let project = ProjectStore::open(project_path)?;
    let stored = project.project_config_json()?;
    let mut config = if stored.trim() == "{}" {
        EffectiveConfig::default()
    } else {
        serde_json::from_str(&stored).map_err(|error| {
            OpsError::Run(format!("saved project configuration is invalid: {error}"))
        })?
    };
    if let Some(name) = profile_name {
        apply_profile(&mut config, name)?;
    }
    validate(&config)?;
    Ok(config)
}

/// Validates and saves complete project-level configuration overrides.
pub fn set_project_config(
    project_path: impl AsRef<Path>,
    config: &EffectiveConfig,
) -> Result<(), OpsError> {
    let project_path = project_path.as_ref();
    validate(config)?;
    let serialized = serde_json::to_string(config)
        .map_err(|error| OpsError::Run(format!("could not serialize project config: {error}")))?;
    ProjectStore::open(project_path)?.set_project_config_json(&serialized)?;
    publish_workspace_event(project_path, WorkspaceEventKind::Project, None);
    Ok(())
}

/// Configures an OpenAI-compatible ASR endpoint for a project and returns the
/// validated effective settings that the next run will use.
pub fn validate_http_asr_settings(
    base_url: &str,
    model_id: &str,
    request_timeout_seconds: u64,
) -> Result<(), OpsError> {
    if model_id.trim().is_empty() {
        return Err(OpsError::Run(
            "remote ASR model name cannot be empty".to_owned(),
        ));
    }
    let mut config = EffectiveConfig::default();
    config.model.runtime = Runtime::Http;
    config.model.base_url = base_url.trim_end_matches('/').to_owned();
    config.model.request_timeout_seconds = request_timeout_seconds;
    validate(&config)?;
    Ok(())
}

pub fn configure_http_asr(
    project_path: impl AsRef<Path>,
    base_url: &str,
    model_id: &str,
    api_key_env: &str,
    request_timeout_seconds: u64,
    response_format: ResponseFormat,
) -> Result<EffectiveConfig, OpsError> {
    validate_http_asr_settings(base_url, model_id, request_timeout_seconds)?;
    let mut config = project_effective_config(&project_path, None)?;
    config.model.runtime = Runtime::Http;
    config.model.base_url = base_url.trim_end_matches('/').to_owned();
    config.model.model_id = Some(model_id.to_owned());
    config.model.api_key_env = api_key_env.to_owned();
    config.model.request_timeout_seconds = request_timeout_seconds;
    config.model.response_format = response_format;
    set_project_config(&project_path, &config)?;
    Ok(config)
}

/// Lists models exposed by an OpenAI-compatible ASR endpoint.
///
/// This is a read-only setup operation and does not change project settings.
pub fn discover_http_asr_models(
    base_url: &str,
    api_key_env: &str,
    request_timeout_seconds: u64,
) -> Result<Vec<String>, OpsError> {
    discover_http_models(&HttpAsrConfig {
        base_url: base_url.trim_end_matches('/').to_owned(),
        model: String::new(),
        api_key_env: (!api_key_env.trim().is_empty()).then(|| api_key_env.trim().to_owned()),
        timeout_seconds: request_timeout_seconds,
        response_format: ResponseFormat::default(),
    })
    .map_err(|error| OpsError::Run(error.to_string()))
}

/// Returns model metadata without downloading any model files.
pub fn model_catalog() -> ModelCatalogReport {
    let models = available_models();
    let mut variants: Vec<_> = models
        .iter()
        .map(|model| {
            let (source_revision, source_sha256) = wavo_artifact_provenance(&model.id);
            ModelVariant {
                id: model.id.clone(),
                family: model.family.clone(),
                maker: model.maker.clone(),
                license: None,
                adapter: ModelAdapter::Wavo,
                artifact_format: lecturetron_models::ModelArtifactFormat::Gguf,
                file_name: model.file_name.clone(),
                repository: model.repository.clone(),
                quantization: None,
                source_revision: source_revision.map(str::to_owned),
                source_sha256: source_sha256.map(str::to_owned),
                language_tags: model.language_tags.clone(),
                artifact_bytes: model.artifact_bytes,
                word_timing: model.word_timing,
                hotwords: model.hotwords,
                supports_translation: Some(false),
                qualification: ModelQualification::Candidate,
                memory_measurements: match model.id.as_str() {
                    "qwen3-asr-0.6b" => vec![ModelMemoryMeasurement {
                        adapter: ModelAdapter::Wavo,
                        device_name: "AMD Radeon RX 5700 XT".to_owned(),
                        compute_api: "vulkan".to_owned(),
                        baseline_vram_bytes: Some(0),
                        measured_peak_vram_bytes: 1_312_751_616,
                        fixture_id: "fleurs-fa-smoke-1-clip-q8_0-20ms-dxgi-adapter-usage"
                            .to_owned(),
                    }],
                    "qwen3-asr-1.7b" => vec![ModelMemoryMeasurement {
                        adapter: ModelAdapter::Wavo,
                        device_name: "AMD Radeon RX 5700 XT".to_owned(),
                        compute_api: "vulkan".to_owned(),
                        baseline_vram_bytes: Some(0),
                        measured_peak_vram_bytes: 2_621_243_392,
                        fixture_id: "fleurs-fa-smoke-8-clip-q8_0-20ms-dxgi-adapter-usage"
                            .to_owned(),
                    }],
                    _ => Vec::new(),
                },
            }
        })
        .collect();
    variants.extend(whisper_cpp_variants());
    variants.extend(lecturetron_models::transcribe_cpp_variants());
    variants.extend(lecturetron_models::tinyasr_variants());
    ModelCatalogReport {
        schema_version: 6,
        engine: "shared".to_owned(),
        models,
        runtimes: runtime_capabilities_with_transcribe(
            cfg!(feature = "whisper-cpp"),
            cfg!(feature = "whisper-cuda"),
            cfg!(feature = "whisper-vulkan"),
            cfg!(feature = "transcribe-cpp"),
            cfg!(feature = "transcribe-cuda"),
            cfg!(feature = "transcribe-vulkan"),
        ),
        variants,
    }
}

fn wavo_artifact_provenance(model_id: &str) -> (Option<&'static str>, Option<&'static str>) {
    match model_id {
        "whisper-tiny" => (
            Some("1bd61cda36bbd22c88fc5a33842498a6e1d30f45"),
            Some("325b9c7997cd1eff81ef709d55766565e71be696130cc3a3d444713798706834"),
        ),
        "qwen3-asr-0.6b" => (
            Some("7e7c69a577fa2725dfedbe34b5e999336e30a19b"),
            Some("f081b2d5e23bd669d92cc331d722a8a0681943b8e6f34b48996fd5c319b5acd8"),
        ),
        "qwen3-asr-1.7b" => (
            Some("0e0a596e3959c3f3f2ab7d443a5b6f0f4a4bba6f"),
            Some("9a0d81792dfea2d5f278b8a63deb3ea6e02139ce42c2301f32ea19c4f77526b7"),
        ),
        _ => (None, None),
    }
}

/// Resolves a known model variant from its artifact filename and selected adapter.
/// Unknown local artifacts remain available to callers as custom models.
pub fn model_id_for_artifact_path(
    model_path: impl AsRef<Path>,
    backend: AsrBackend,
) -> Option<String> {
    let file_name = model_path.as_ref().file_name()?.to_str()?;
    let adapter = match backend {
        AsrBackend::Wavo => ModelAdapter::Wavo,
        AsrBackend::WhisperCpp => ModelAdapter::WhisperCpp,
        AsrBackend::TranscribeCpp => ModelAdapter::TranscribeCpp,
        AsrBackend::TinyAsr => ModelAdapter::TinyAsr,
        AsrBackend::Http => return None,
    };
    model_catalog()
        .variants
        .into_iter()
        .find(|variant| variant.adapter == adapter && variant.file_name == file_name)
        .map(|variant| variant.id)
}

/// Returns model variants that the current build can use with a device choice.
/// Both CLI and GUI model pickers use this query to avoid duplicating runtime rules.
pub fn model_variants_for_device(device: &DevicePreference) -> Vec<ModelVariant> {
    let report = model_catalog();
    compatible_variants(&report.variants, &report.runtimes, device)
        .into_iter()
        .cloned()
        .collect()
}

/// Returns build/device-compatible model variants declared for a project
/// language. Automatic language detection keeps all variants available.
pub fn model_variants_for_device_and_language(
    device: &DevicePreference,
    language: Option<&str>,
) -> Vec<ModelVariant> {
    let report = model_catalog();
    compatible_variants_for_language(&report.variants, &report.runtimes, device, language)
        .into_iter()
        .cloned()
        .collect()
}

/// Returns model variants compatible with the selected device, language, and
/// transcription or English-translation task.
pub fn model_variants_for_request(
    device: &DevicePreference,
    language: Option<&str>,
    translate_to_english: bool,
) -> Vec<ModelVariant> {
    let report = model_catalog();
    compatible_variants_for_request(
        &report.variants,
        &report.runtimes,
        device,
        language,
        translate_to_english,
    )
    .into_iter()
    .cloned()
    .collect()
}

/// Builds a bounded timeline snapshot through the shared audio workflow.
pub fn waveform_snapshot(
    source_path: impl AsRef<Path>,
    bucket_ms: u32,
) -> Result<WaveformSnapshot, OpsError> {
    let buckets = stream_waveform(source_path, bucket_ms)?;
    let duration_seconds = buckets
        .last()
        .map(|bucket| bucket.start_seconds + bucket.duration_seconds)
        .unwrap_or(0.0);
    Ok(WaveformSnapshot {
        schema_version: 1,
        bucket_ms,
        duration_seconds,
        buckets,
    })
}

/// Loads a project's source and builds its bounded waveform timeline snapshot.
/// Relative source paths are resolved against the project directory here so
/// GUI callers never need to know the project's storage layout.
pub fn project_waveform_snapshot(
    project_path: impl AsRef<Path>,
    source_id: Option<&str>,
    bucket_ms: u32,
) -> Result<WaveformSnapshot, OpsError> {
    waveform_snapshot(project_source_path(project_path, source_id)?, bucket_ms)
}

/// Resolves a project source path while keeping project storage details in ops.
pub fn project_source_path(
    project_path: impl AsRef<Path>,
    source_id: Option<&str>,
) -> Result<PathBuf, OpsError> {
    let project = ProjectStore::open(project_path)?;
    let sources = project.sources()?;
    let source = match source_id {
        Some(id) => sources.iter().find(|source| source.id.as_str() == id),
        None => sources.first(),
    }
    .ok_or_else(|| OpsError::Run("requested audio source was not found".to_owned()))?;
    let source_path = PathBuf::from(&source.path);
    let source_path = if source_path.is_absolute() {
        source_path
    } else {
        project.path().join(source_path)
    };
    if !source_path.is_file() {
        return Err(OpsError::Run(format!(
            "audio source file does not exist: {}",
            source_path.display()
        )));
    }
    Ok(source_path)
}

/// Analyzes a project source and previews the same VAD/chunking logic used by
/// transcription, without loading a model or creating a run. The measured source
/// duration is saved as derived project metadata for workspace read models.
pub fn preview_source_plan(
    project_path: impl AsRef<Path>,
    source_id: Option<&str>,
    profile: Option<&str>,
) -> Result<SourcePlanSummary, OpsError> {
    let project_path = project_path.as_ref();
    let mut project = ProjectStore::open(project_path)?;
    let sources = project.sources()?;
    let source = match source_id {
        Some(id) => sources.iter().find(|source| source.id.as_str() == id),
        None => sources.first(),
    }
    .ok_or_else(|| OpsError::Run("requested audio source was not found".to_owned()))?;
    let source_path = PathBuf::from(&source.path);
    let source_path = if source_path.is_absolute() {
        source_path
    } else {
        project.path().join(source_path)
    };
    let config = project_effective_config(project.path(), profile)?;
    validate_vad_backend(&config)?;
    let block_seconds = config
        .chunking
        .target_seconds
        .round()
        .clamp(1.0, f64::from(DEFAULT_BLOCK_SECONDS)) as u32;
    let (duration_seconds, regions) = analyze_audio_source(
        &source_path,
        block_seconds,
        config.model.vad_filter,
        &config.denoise,
        &config.chunking,
        &RunControl::default(),
    )?;
    persist_source_duration(&mut project, &source.id, duration_seconds)?;
    let plan = plan_chunks(
        &regions,
        duration_seconds,
        &config.chunking,
        f64::from(DEFAULT_BLOCK_SECONDS),
    )
    .map_err(|error| OpsError::Run(error.to_string()))?;
    Ok(SourcePlanSummary {
        schema_version: 1,
        source_id: source.id.as_str().to_owned(),
        source_name: source.original_name.clone(),
        profile: profile.map(str::to_owned),
        duration_seconds,
        speech_ratio: (config.model.vad_filter
            && config.chunking.vad_backend == VadBackend::Energy)
            .then_some(plan.speech_ratio),
        effective_config: config,
        chunks: plan
            .chunks
            .into_iter()
            .map(|chunk| PlannedChunkSummary {
                ordinal: chunk.ordinal,
                core_start_seconds: chunk.core_start_seconds,
                core_end_seconds: chunk.core_end_seconds,
                audio_start_seconds: chunk.audio_start_seconds,
                audio_end_seconds: chunk.audio_end_seconds,
            })
            .collect(),
    })
}

/// Creates a local project through the versioned project store.
pub fn create_project(
    projects_dir: impl AsRef<Path>,
    name: &str,
) -> Result<ProjectSummary, OpsError> {
    let projects_dir = projects_dir.as_ref();
    let project = ProjectStore::create(projects_dir, name)?;
    publish_workspace_event(
        projects_dir.join(format!("project-{}", project.id.as_str())),
        WorkspaceEventKind::Project,
        Some(project.id.as_str().to_owned()),
    );
    Ok(project)
}

/// Lists local Rust projects through the versioned project store.
pub fn list_projects(projects_dir: impl AsRef<Path>) -> Result<Vec<ProjectSummary>, OpsError> {
    Ok(ProjectStore::list(projects_dir)?)
}

/// Adds one audio source with either a project copy or a path reference.
pub fn add_audio_source(
    project_path: impl AsRef<Path>,
    audio_path: impl AsRef<Path>,
    copy_into_project: bool,
) -> Result<SourceSummary, OpsError> {
    let project_path = project_path.as_ref();
    let mut project = ProjectStore::open(project_path)?;
    let source = project.add_source(audio_path, copy_into_project)?;
    publish_workspace_event(
        project_path,
        WorkspaceEventKind::Source,
        Some(source.id.as_str().to_owned()),
    );
    Ok(source)
}

/// Relinks a missing source to byte-identical audio through the project store.
pub fn relink_audio_source(
    project_path: impl AsRef<Path>,
    source_id: &str,
    replacement_path: impl AsRef<Path>,
) -> Result<SourceSummary, OpsError> {
    let project_path = project_path.as_ref();
    let source_id = SourceId::new(source_id.to_owned()).ok_or(OpsError::EmptyIdentifier)?;
    let mut project = ProjectStore::open(project_path)?;
    let source = project.relink_source(&source_id, replacement_path)?;
    publish_workspace_event(
        project_path,
        WorkspaceEventKind::Source,
        Some(source.id.as_str().to_owned()),
    );
    Ok(source)
}

/// Checks model format, adapter build, requested device, and any catalog digest
/// before a workflow creates a run or project-side output.
pub fn validate_model_selection(
    model_path: impl AsRef<Path>,
    backend: AsrBackend,
    device: &DevicePreference,
    model_id: &str,
    language: Option<&str>,
    translate_to_english: bool,
) -> Result<(), OpsError> {
    if ModelId::new(model_id).is_none() {
        return Err(OpsError::Run("model identifier cannot be empty".to_owned()));
    }
    if backend == AsrBackend::Http {
        return Ok(());
    }
    let adapter = match backend {
        AsrBackend::Wavo => Some(ModelAdapter::Wavo),
        AsrBackend::WhisperCpp => Some(ModelAdapter::WhisperCpp),
        AsrBackend::TranscribeCpp => Some(ModelAdapter::TranscribeCpp),
        AsrBackend::TinyAsr => Some(ModelAdapter::TinyAsr),
        AsrBackend::Http => None,
    };
    let Some(adapter) = adapter else {
        return Ok(());
    };
    if translate_to_english && adapter == ModelAdapter::Wavo {
        return Err(OpsError::Model(ModelError::UnsupportedTask {
            model: model_id.to_owned(),
        }));
    }
    let model_path = model_path.as_ref();
    validate_selection_with_transcribe(
        model_path,
        adapter,
        device,
        cfg!(feature = "whisper-cpp"),
        cfg!(feature = "whisper-cuda"),
        cfg!(feature = "whisper-vulkan"),
        cfg!(feature = "transcribe-cpp"),
        cfg!(feature = "transcribe-cuda"),
        cfg!(feature = "transcribe-vulkan"),
    )?;
    if let Some(variant) = model_catalog()
        .variants
        .into_iter()
        .find(|variant| variant.adapter == adapter && variant.id == model_id)
    {
        if !supports_language(&variant, language) {
            return Err(OpsError::Model(ModelError::UnsupportedLanguage {
                model: variant.id,
                language: language.unwrap_or_default().to_owned(),
            }));
        }
        if !supports_requested_task(&variant, translate_to_english) {
            return Err(OpsError::Model(ModelError::UnsupportedTask {
                model: variant.id,
            }));
        }
        verify_variant_artifact(model_path, &variant)?;
    }
    Ok(())
}

fn terminal_run_state<T>(
    result: Result<T, AudioError>,
) -> (&'static str, Option<String>, Option<T>) {
    match result {
        Ok(value) => ("complete", None, Some(value)),
        Err(AudioError::Consumer(detail)) if has_control_marker(&detail, RUN_CANCELLED_MARKER) => {
            ("cancelled", None, None)
        }
        Err(AudioError::Consumer(detail)) if has_control_marker(&detail, RUN_PAUSED_MARKER) => {
            ("paused", None, None)
        }
        Err(error) => ("failed", Some(error.to_string()), None),
    }
}

fn has_control_marker(detail: &str, marker: &str) -> bool {
    detail == marker || detail.trim_end().ends_with(marker)
}

fn decode_options(config: &EffectiveConfig) -> DecodeOptions {
    DecodeOptions {
        language_hint: config.model.language.clone(),
        translate_to_english: config.model.task == Task::TranslateToEnglish,
        hotwords: config.model.hotwords.clone(),
        word_timestamps: config.model.word_timestamps,
        temperature: Some(config.model.temperature),
        fallback_temperatures: config.model.fallback_temperatures.clone(),
        beam_size: config.model.beam_size,
        best_of: config.model.best_of,
    }
}

fn apply_run_overrides(
    config: &mut EffectiveConfig,
    model_id: &str,
    device: &DevicePreference,
    language: Option<&str>,
) {
    config.model.model_id = Some(model_id.to_owned());
    config.model.device = device.clone();
    if let Some(language) = language {
        config.model.language = Some(language.to_owned());
    }
}

fn resolve_run_config(
    project_path: &Path,
    profile: Option<&str>,
    model_id: &str,
    device: &DevicePreference,
    language: Option<&str>,
    saved_effective_config_json: Option<&str>,
) -> Result<EffectiveConfig, OpsError> {
    if let Some(saved) = saved_effective_config_json {
        return serde_json::from_str(saved).map_err(|error| {
            OpsError::Run(format!("saved run configuration is invalid: {error}"))
        });
    }

    let mut config = project_effective_config(project_path, profile)?;
    apply_run_overrides(&mut config, model_id, device, language);
    Ok(config)
}

fn validate_vad_backend(config: &EffectiveConfig) -> Result<(), OpsError> {
    if config.model.vad_filter && config.chunking.vad_backend == VadBackend::Silero {
        return Err(OpsError::Run(
            "Silero VAD is not available in this build; select energy VAD or disable VAD"
                .to_owned(),
        ));
    }
    Ok(())
}

fn build_engine(
    backend: AsrBackend,
    model_id: ModelId,
    device: DevicePreference,
) -> Result<Box<dyn AsrEngine>, OpsError> {
    let engine: Box<dyn AsrEngine> = match backend {
        AsrBackend::Wavo => Box::new(WavoEngine::new(model_id, device)),
        AsrBackend::WhisperCpp => Box::new(WhisperCppEngine::new(model_id, device)),
        AsrBackend::TranscribeCpp => Box::new(TranscribeCppEngine::new(model_id, device)),
        AsrBackend::TinyAsr => Box::new(TinyAsrEngine::new(model_id, device)),
        AsrBackend::Http => {
            return Err(OpsError::Run(
                "HTTP engines require endpoint configuration".to_owned(),
            ));
        }
    };
    Ok(engine)
}

fn saved_run_backend(engine_id: Option<&str>) -> Option<AsrBackend> {
    match engine_id {
        Some("whisper.cpp") => Some(AsrBackend::WhisperCpp),
        Some("wavo") => Some(AsrBackend::Wavo),
        Some("transcribe.cpp") => Some(AsrBackend::TranscribeCpp),
        Some("tinyasr") => Some(AsrBackend::TinyAsr),
        Some("http-asr") => Some(AsrBackend::Http),
        _ => None,
    }
}

fn saved_run_device_preference(actual_device_json: Option<&str>) -> Option<DevicePreference> {
    let api: ComputeApi = serde_json::from_str(actual_device_json?).ok()?;
    Some(match api {
        ComputeApi::Cpu => DevicePreference::Cpu,
        ComputeApi::Cuda { device_index } => DevicePreference::Cuda { device_index },
        ComputeApi::Vulkan { adapter_id } => DevicePreference::Vulkan { adapter_id },
        _ => DevicePreference::Auto,
    })
}

fn digest_file(path: &Path) -> Result<String, OpsError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn fingerprint(parts: &[&str]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part.as_bytes());
        hasher.update([0]);
    }
    format!("{:x}", hasher.finalize())
}

fn chunk_cache_key(plan_fingerprint: &str, ordinal: u32, start: f64, end: f64) -> String {
    let ordinal = ordinal.to_string();
    let start = start.to_bits().to_string();
    let end = end.to_bits().to_string();
    fingerprint(&[plan_fingerprint, &ordinal, &start, &end])
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn transcribe_speech_regions(
    source_path: &Path,
    block_seconds: u32,
    plan_fingerprint: &str,
    run_id: &RunId,
    decode_options: &DecodeOptions,
    vad_filter: bool,
    denoise_settings: &DenoiseSettings,
    chunking: &ChunkingSettings,
    engine: &mut dyn AsrEngine,
    project: &mut ProjectStore,
    control: &RunControl,
) -> Result<(), AudioError> {
    let source_id = project
        .sources()
        .map_err(|error| AudioError::Consumer(error.to_string()))?
        .into_iter()
        .find(|source| {
            let stored_path = PathBuf::from(&source.path);
            let stored_path = if stored_path.is_absolute() {
                stored_path
            } else {
                project.path().join(stored_path)
            };
            stored_path == source_path
        })
        .map(|source| source.id);
    transcribe_speech_regions_in_range(
        source_path,
        source_id.as_ref(),
        block_seconds,
        plan_fingerprint,
        run_id,
        decode_options,
        vad_filter,
        denoise_settings,
        chunking,
        None,
        engine,
        project,
        control,
    )
    .map(|_| ())
}

#[allow(clippy::too_many_arguments)]
fn transcribe_speech_regions_in_range(
    source_path: &Path,
    source_id: Option<&SourceId>,
    block_seconds: u32,
    plan_fingerprint: &str,
    run_id: &RunId,
    decode_options: &DecodeOptions,
    vad_filter: bool,
    denoise_settings: &DenoiseSettings,
    chunking: &ChunkingSettings,
    range_ms: Option<(i64, i64)>,
    engine: &mut dyn AsrEngine,
    project: &mut ProjectStore,
    control: &RunControl,
) -> Result<Vec<Segment>, AudioError> {
    let (duration, regions) = analyze_audio_source(
        source_path,
        block_seconds,
        vad_filter,
        denoise_settings,
        chunking,
        control,
    )?;
    if let Some(source_id) = source_id {
        persist_source_duration(project, source_id, duration)?;
    }
    if duration <= 0.0 {
        return Ok(Vec::new());
    }
    let model_window_seconds = engine
        .descriptor()
        .and_then(|descriptor| descriptor.capabilities.max_window_seconds)
        .map(f64::from)
        .unwrap_or(f64::from(DEFAULT_BLOCK_SECONDS));
    let mut plan = plan_chunks(&regions, duration, chunking, model_window_seconds)
        .map_err(|error| AudioError::Consumer(error.to_string()))?;
    if let Some((range_start_ms, range_end_ms)) = range_ms {
        let range_start = range_start_ms as f64 / 1000.0;
        let range_end = (range_end_ms as f64 / 1000.0).min(duration);
        if range_start >= range_end {
            return Err(AudioError::Consumer(
                "transcription range does not overlap the source duration".to_owned(),
            ));
        }
        plan.chunks.retain(|chunk| {
            chunk.core_end_seconds > range_start && chunk.core_start_seconds < range_end
        });
    }

    let mut denoiser = AudioDenoiser::new(denoise_settings.clone(), 16_000)
        .map_err(|error| AudioError::Consumer(error.to_string()))?;
    // Denoising state must be primed exactly as in the analysis pass before
    // chunk audio is streamed a second time.
    let mut next_region = 0usize;
    let mut region_audio = Vec::new();
    stream_audio(source_path, block_seconds, |block| {
        if let Some(marker) = control.stop_marker() {
            return Err(marker.to_owned());
        }
        if denoiser.is_active() && !denoiser.is_primed() {
            denoiser
                .prime(&block.samples)
                .map_err(|error| error.to_string())?;
        }
        let block_start = block.start_seconds;
        let block_end = block_start + block.duration_seconds();
        while let Some(chunk) = plan.chunks.get(next_region).copied() {
            if let Some(marker) = control.stop_marker() {
                return Err(marker.to_owned());
            }
            if chunk.audio_start_seconds >= block_end - 1e-9 {
                break;
            }
            if chunk.audio_end_seconds <= block_start + 1e-9 {
                next_region += 1;
                continue;
            }
            let rate = f64::from(block.sample_rate_hz);
            let from = ((chunk.audio_start_seconds - block_start).max(0.0) * rate).round() as usize;
            let to = ((chunk.audio_end_seconds - block_start).min(block.duration_seconds()) * rate)
                .round()
                .clamp(0.0, block.samples.len() as f64) as usize;
            if from < to {
                region_audio.extend_from_slice(&block.samples[from.min(to)..to]);
            }
            if chunk.audio_end_seconds <= block_end + 1e-9 {
                let samples = std::mem::take(&mut region_audio);
                let samples = if denoiser.is_active() {
                    denoiser
                        .process(&samples)
                        .map_err(|error| error.to_string())?
                } else {
                    samples
                };
                transcribe_chunk(
                    engine,
                    project,
                    run_id,
                    plan_fingerprint,
                    chunk.ordinal,
                    chunk.audio_start_seconds,
                    chunk.audio_end_seconds,
                    samples,
                    decode_options,
                    control,
                )
                .map_err(|error| error.to_string())?;
                next_region += 1;
            } else {
                break;
            }
        }
        Ok(())
    })?;
    if next_region != plan.chunks.len() || !region_audio.is_empty() {
        return Err(AudioError::Consumer(
            "audio stream ended before all speech regions were read".to_owned(),
        ));
    }
    let chunk_results: BTreeMap<_, _> = project
        .chunk_transcripts(run_id)
        .map_err(|error| AudioError::Consumer(error.to_string()))?
        .into_iter()
        .map(|chunk| (chunk.ordinal, chunk.segments))
        .collect();
    let (merged, _report) = merge::merge_chunk_results(
        &chunk_results,
        &plan.chunks,
        chunking.overlap_dedup_tokens as usize,
    );
    Ok(merged)
}

fn persist_source_duration(
    project: &mut ProjectStore,
    source_id: &SourceId,
    duration_seconds: f64,
) -> Result<(), AudioError> {
    if !duration_seconds.is_finite() || duration_seconds <= 0.0 {
        return Ok(());
    }
    let milliseconds = duration_seconds * 1000.0;
    if milliseconds > i64::MAX as f64 {
        return Err(AudioError::Consumer(
            "source duration exceeds the project metadata range".to_owned(),
        ));
    }
    let changed = project
        .set_source_duration_ms(source_id, milliseconds.round() as i64)
        .map_err(|error| AudioError::Consumer(error.to_string()))?;
    if changed {
        publish_workspace_event(
            project.path().to_path_buf(),
            WorkspaceEventKind::Source,
            Some(source_id.as_str().to_owned()),
        );
    }
    Ok(())
}

fn analyze_audio_source(
    source_path: &Path,
    block_seconds: u32,
    vad_filter: bool,
    denoise_settings: &DenoiseSettings,
    chunking: &ChunkingSettings,
    control: &RunControl,
) -> Result<(f64, Vec<SpeechRegion>), AudioError> {
    let vad_config = EnergyVadConfig {
        energy_floor_db: chunking.vad_energy_floor_db,
        energy_relative_db: chunking.vad_energy_relative_db,
        min_speech_ms: chunking.vad_min_speech_ms,
        min_silence_ms: chunking.vad_min_silence_ms,
        speech_pad_ms: chunking.vad_speech_pad_ms,
        max_speech_seconds: (f64::from(block_seconds) - 0.4).max(0.1),
        ..EnergyVadConfig::default()
    };
    let mut vad = if vad_filter && chunking.vad_backend == VadBackend::Energy {
        Some(EnergyVad::new(vad_config).map_err(|error| AudioError::Consumer(error.to_string()))?)
    } else {
        None
    };
    let mut denoiser = AudioDenoiser::new(denoise_settings.clone(), 16_000)
        .map_err(|error| AudioError::Consumer(error.to_string()))?;
    let sample_count = stream_audio(source_path, block_seconds, |block| {
        if let Some(marker) = control.stop_marker() {
            return Err(marker.to_owned());
        }
        let mut block = block;
        if denoiser.is_active() && !denoiser.is_primed() {
            denoiser
                .prime(&block.samples)
                .map_err(|error| error.to_string())?;
        }
        if let Some(vad) = &mut vad {
            if denoiser.is_active() {
                block.samples = denoiser
                    .process(&block.samples)
                    .map_err(|error| error.to_string())?;
            }
            vad.push(&block).map_err(|error| error.to_string())?;
        }
        Ok(())
    })?;
    let regions = vad
        .map(EnergyVad::finish)
        .transpose()
        .map_err(|error| AudioError::Consumer(error.to_string()))?;
    let regions = regions.unwrap_or_default();
    Ok((sample_count as f64 / 16_000.0, regions))
}

#[allow(clippy::too_many_arguments)]
fn transcribe_chunk(
    engine: &mut dyn AsrEngine,
    project: &mut ProjectStore,
    run_id: &RunId,
    plan_fingerprint: &str,
    ordinal: u32,
    start_seconds: f64,
    end_seconds: f64,
    samples: Vec<f32>,
    decode_options: &DecodeOptions,
    control: &RunControl,
) -> Result<(), AudioError> {
    let cache_key = chunk_cache_key(plan_fingerprint, ordinal, start_seconds, end_seconds);
    if project
        .reuse_chunk_if_match(run_id, ordinal, &cache_key)
        .map_err(|error| AudioError::Consumer(error.to_string()))?
    {
        return Ok(());
    }
    let block = AudioBlock {
        block_id: format!("vad-{ordinal:08}"),
        start_seconds,
        sample_rate_hz: 16_000,
        samples,
    };
    let started = Instant::now();
    let result = transcribe_with_oom_recovery(engine, &block, decode_options, control, 0);
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    match result {
        Ok((segments, oom_retry_count)) => project
            .save_chunk_with_oom_retries(
                run_id,
                ChunkSave {
                    ordinal,
                    start_seconds,
                    end_seconds,
                    segments: &segments,
                    elapsed_ms,
                    error: None,
                    cache_key: &cache_key,
                },
                oom_retry_count,
            )
            .map_err(|error| AudioError::Consumer(error.to_string())),
        Err((error, oom_retry_count)) => {
            let cancelled = matches!(&error, InferenceError::Cancelled) && control.is_cancelled();
            let detail = error.to_string();
            project
                .save_chunk_with_oom_retries(
                    run_id,
                    ChunkSave {
                        ordinal,
                        start_seconds,
                        end_seconds,
                        segments: &[],
                        elapsed_ms,
                        error: Some(&detail),
                        cache_key: &cache_key,
                    },
                    oom_retry_count,
                )
                .map_err(|save_error| AudioError::Consumer(save_error.to_string()))?;
            Err(AudioError::Consumer(if cancelled {
                RUN_CANCELLED_MARKER.to_owned()
            } else {
                detail
            }))
        }
    }
}

const OOM_RETRY_MAX_DEPTH: u8 = 4;
const OOM_RETRY_MIN_SAMPLES: usize = 2 * 16_000;
const OOM_RETRY_OVERLAP_SECONDS: f64 = 0.3;

/// Retries typed allocation failures on smaller overlapping audio windows.
/// The retry tree is bounded, and all leaves are merged back into one durable
/// planned chunk so resume/cache identity stays tied to the original plan.
fn transcribe_with_oom_recovery(
    engine: &mut dyn AsrEngine,
    audio: &AudioBlock,
    options: &DecodeOptions,
    control: &RunControl,
    depth: u8,
) -> Result<(Vec<Segment>, u32), (InferenceError, u32)> {
    let cancellation = control.cancellation_token();
    match engine.transcribe_with_cancellation(audio, options, &cancellation) {
        Ok(segments) => Ok((segments, 0)),
        Err(InferenceError::OutOfMemory(_))
            if depth < OOM_RETRY_MAX_DEPTH && audio.samples.len() >= OOM_RETRY_MIN_SAMPLES =>
        {
            let midpoint_sample = audio.samples.len() / 2;
            let rate = usize::try_from(audio.sample_rate_hz)
                .unwrap_or(16_000)
                .max(1);
            let overlap_samples = ((rate as f64 * OOM_RETRY_OVERLAP_SECONDS).round() as usize)
                .min(midpoint_sample / 2);
            let left_end = midpoint_sample.saturating_add(overlap_samples);
            let right_start = midpoint_sample.saturating_sub(overlap_samples);
            let midpoint_seconds = audio.start_seconds + midpoint_sample as f64 / rate as f64;
            let left_audio_end = audio.start_seconds + left_end as f64 / rate as f64;
            let left_result = {
                let left = AudioBlock {
                    block_id: format!("{}:oom:{}:left", audio.block_id, depth + 1),
                    start_seconds: audio.start_seconds,
                    sample_rate_hz: audio.sample_rate_hz,
                    samples: audio.samples[..left_end].to_vec(),
                };
                transcribe_with_oom_recovery(engine, &left, options, control, depth + 1)
            };
            let (left_segments, left_retries) = match left_result {
                Ok(result) => result,
                Err((error, retries)) => {
                    return Err((error, retries.saturating_add(1)));
                }
            };
            let right_audio_start = audio.start_seconds + right_start as f64 / rate as f64;
            let right_result = {
                let right = AudioBlock {
                    block_id: format!("{}:oom:{}:right", audio.block_id, depth + 1),
                    start_seconds: right_audio_start,
                    sample_rate_hz: audio.sample_rate_hz,
                    samples: audio.samples[right_start..].to_vec(),
                };
                transcribe_with_oom_recovery(engine, &right, options, control, depth + 1)
            };
            let (right_segments, right_retries) = match right_result {
                Ok(result) => result,
                Err((error, retries)) => {
                    return Err((
                        error,
                        left_retries.saturating_add(retries).saturating_add(2),
                    ));
                }
            };
            let plan = [
                PlannedChunk {
                    ordinal: 0,
                    core_start_seconds: audio.start_seconds,
                    core_end_seconds: midpoint_seconds,
                    audio_start_seconds: audio.start_seconds,
                    audio_end_seconds: left_audio_end,
                },
                PlannedChunk {
                    ordinal: 1,
                    core_start_seconds: midpoint_seconds,
                    core_end_seconds: audio.start_seconds + audio.duration_seconds(),
                    audio_start_seconds: right_audio_start,
                    audio_end_seconds: audio.start_seconds + audio.duration_seconds(),
                },
            ];
            let results = BTreeMap::from([(0, left_segments), (1, right_segments)]);
            let (segments, _) = merge::merge_chunk_results(&results, &plan, 8);
            Ok((
                segments,
                left_retries.saturating_add(right_retries).saturating_add(2),
            ))
        }
        Err(error) => Err((error, 0)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lecturetron_domain::{Segment, SegmentId, Word};
    use lecturetron_inference::{EngineHealth, InferenceError};
    use std::io::Write;
    use std::net::TcpListener;

    #[derive(Default)]
    struct RecordingEngine {
        blocks: Vec<AudioBlock>,
        cancel_after_transcribe: Option<RunControl>,
        cancel_during_inference: bool,
    }

    impl AsrEngine for RecordingEngine {
        fn descriptor(&self) -> Option<&lecturetron_domain::EngineDescriptor> {
            None
        }

        fn load(&mut self, _model_path: &Path) -> Result<(), InferenceError> {
            Ok(())
        }

        fn transcribe(
            &mut self,
            audio: &AudioBlock,
            _options: &DecodeOptions,
        ) -> Result<Vec<Segment>, InferenceError> {
            self.blocks.push(audio.clone());
            if let Some(control) = self.cancel_after_transcribe.take() {
                control.cancel();
            }
            Ok(Vec::new())
        }

        fn transcribe_with_cancellation(
            &mut self,
            audio: &AudioBlock,
            options: &DecodeOptions,
            cancellation: &CancellationToken,
        ) -> Result<Vec<Segment>, InferenceError> {
            if self.cancel_during_inference {
                self.blocks.push(audio.clone());
                if let Some(control) = self.cancel_after_transcribe.take() {
                    control.cancel();
                }
                if cancellation.is_cancelled() {
                    return Err(InferenceError::Cancelled);
                }
            }
            self.transcribe(audio, options)
        }

        fn unload(&mut self) -> Result<(), InferenceError> {
            Ok(())
        }

        fn health(&self) -> EngineHealth {
            EngineHealth {
                ready: true,
                detail: None,
            }
        }
    }

    struct MemoryLimitedEngine {
        max_samples: usize,
        successful_windows: Vec<usize>,
    }

    impl AsrEngine for MemoryLimitedEngine {
        fn descriptor(&self) -> Option<&lecturetron_domain::EngineDescriptor> {
            None
        }

        fn load(&mut self, _model_path: &Path) -> Result<(), InferenceError> {
            Ok(())
        }

        fn transcribe(
            &mut self,
            audio: &AudioBlock,
            _options: &DecodeOptions,
        ) -> Result<Vec<Segment>, InferenceError> {
            if audio.samples.len() > self.max_samples {
                return Err(InferenceError::OutOfMemory(
                    "test budget exceeded".to_owned(),
                ));
            }
            self.successful_windows.push(audio.samples.len());
            Ok(vec![Segment {
                id: SegmentId::new(format!("{}:segment", audio.block_id))
                    .expect("test segment ID is valid"),
                start_seconds: audio.start_seconds,
                end_seconds: audio.start_seconds + audio.duration_seconds(),
                text: "speech tokens".to_owned(),
                language_tag: Some("en".to_owned()),
                speaker: None,
                confidence: None,
                words: Vec::new(),
            }])
        }

        fn unload(&mut self) -> Result<(), InferenceError> {
            Ok(())
        }

        fn health(&self) -> EngineHealth {
            EngineHealth {
                ready: true,
                detail: None,
            }
        }
    }

    #[test]
    fn oom_recovery_retries_smaller_overlapping_windows_and_merges_them() {
        let mut engine = MemoryLimitedEngine {
            max_samples: 3 * 16_000,
            successful_windows: Vec::new(),
        };
        let audio = AudioBlock {
            block_id: "planned-chunk".to_owned(),
            start_seconds: 10.0,
            sample_rate_hz: 16_000,
            samples: vec![0.0; 8 * 16_000],
        };

        let (segments, retry_count) = transcribe_with_oom_recovery(
            &mut engine,
            &audio,
            &DecodeOptions::default(),
            &RunControl::default(),
            0,
        )
        .expect("smaller windows fit the fake engine budget");

        assert_eq!(retry_count, 6);
        assert_eq!(engine.successful_windows.len(), 4);
        assert!(
            engine
                .successful_windows
                .iter()
                .all(|samples| *samples <= 3 * 16_000)
        );
        assert!(!segments.is_empty());
        assert!(segments.iter().all(|segment| segment.start_seconds >= 10.0));
        assert!(segments.iter().all(|segment| segment.end_seconds <= 18.0));
    }

    #[test]
    fn reports_all_profiles_through_the_shared_operation() {
        let catalog = profile_catalog();

        assert_eq!(catalog.len(), 12);
        assert!(catalog.iter().any(|profile| profile.name == "tiny-vram"));
        assert!(catalog.iter().any(|profile| profile.name == "vram-8gb"));
    }

    #[test]
    fn project_creation_publishes_a_typed_workspace_event() {
        let events = subscribe_workspace_events();
        let root = tempfile::tempdir().expect("temporary root");
        let project = create_project(root.path(), "Event stream").expect("project creation");

        let event = loop {
            let event = events
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("project event arrives");
            if event.project_path == project.path {
                break event;
            }
        };
        assert_eq!(event.kind, WorkspaceEventKind::Project);
        assert_eq!(event.entity_id.as_deref(), Some(project.id.as_str()));
    }

    #[test]
    fn per_source_language_override_takes_precedence_over_profile_language() {
        let mut config = effective_config(Some("persian")).expect("Persian profile is valid");
        let device = DevicePreference::Cpu;

        apply_run_overrides(&mut config, "model-1", &device, Some("en"));

        assert_eq!(config.model.language.as_deref(), Some("en"));
        assert_eq!(config.model.model_id.as_deref(), Some("model-1"));
        assert_eq!(config.model.device, DevicePreference::Cpu);
    }

    #[test]
    fn project_config_persists_and_profiles_overlay_project_values() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = create_project(root.path(), "Config overrides").expect("project creation");
        let mut config = EffectiveConfig::default();
        config.model.language = Some("en".to_owned());
        config.model.vad_filter = false;
        config.chunking.target_seconds = 24.0;
        config.chunking.vad_backend = lecturetron_config::VadBackend::None;
        config.denoise.noise_reduction_strength = 0.65;
        config.denoise.loudness = lecturetron_config::Loudness::Peak;
        config.postprocess.persian_digits = true;
        config.postprocess.remove_fillers = true;
        set_project_config(&project.path, &config).expect("project config saves");

        let effective = project_effective_config(&project.path, Some("noisy"))
            .expect("profile overlays saved project config");
        assert_eq!(effective.model.language.as_deref(), Some("en"));
        assert_eq!(effective.chunking.target_seconds, 24.0);
        assert!(effective.denoise.enabled);

        let reopened =
            project_effective_config(&project.path, None).expect("saved project config reloads");
        assert_eq!(reopened.model.language.as_deref(), Some("en"));
        assert!(!reopened.model.vad_filter);
        assert_eq!(reopened.chunking.target_seconds, 24.0);
        assert_eq!(
            reopened.chunking.vad_backend,
            lecturetron_config::VadBackend::None
        );
        assert_eq!(reopened.denoise.noise_reduction_strength, 0.65);
        assert_eq!(
            reopened.denoise.loudness,
            lecturetron_config::Loudness::Peak
        );
        assert!(reopened.postprocess.persian_digits);
        assert!(reopened.postprocess.remove_fillers);
    }

    #[test]
    fn run_control_markers_map_to_persisted_terminal_states() {
        assert_eq!(terminal_run_state(Ok(())), ("complete", None, Some(())));
        assert_eq!(
            terminal_run_state::<()>(Err(AudioError::Consumer(RUN_PAUSED_MARKER.to_owned()))),
            ("paused", None, None)
        );
        assert_eq!(
            terminal_run_state::<()>(Err(AudioError::Consumer(RUN_CANCELLED_MARKER.to_owned()))),
            ("cancelled", None, None)
        );
        assert_eq!(
            terminal_run_state::<()>(Err(AudioError::Consumer(format!(
                "audio stream consumer failed: {RUN_CANCELLED_MARKER}"
            )))),
            ("cancelled", None, None)
        );
        assert_eq!(
            terminal_run_state::<()>(Err(AudioError::Consumer("decoder failed".to_owned()))),
            (
                "failed",
                Some("audio stream consumer failed: decoder failed".to_owned()),
                None
            )
        );
    }

    #[test]
    fn resolves_portable_small_memory_settings() {
        let config = effective_config(Some("tiny-vram")).expect("profile is valid");

        assert_eq!(config.model.max_vram_gb, Some(4.0));
        assert_eq!(
            config.model.device,
            lecturetron_domain::DevicePreference::Auto
        );
    }

    #[test]
    fn run_resume_uses_its_saved_effective_configuration() {
        let mut saved = EffectiveConfig::default();
        saved.model.beam_size = 2;
        saved.chunking.target_seconds = 17.0;
        saved.model.language = Some("en".to_owned());
        let saved_json = serde_json::to_string(&saved).expect("saved config serializes");

        let resolved = resolve_run_config(
            Path::new("project-no-longer-needed"),
            Some("accurate"),
            "new-model-selection",
            &DevicePreference::Vulkan {
                adapter_id: Some("different-gpu".to_owned()),
            },
            Some("fa"),
            Some(&saved_json),
        )
        .expect("run configuration restores");

        assert_eq!(resolved, saved);
    }

    #[test]
    fn maps_configured_translation_task_to_engine_options() {
        let mut config = EffectiveConfig::default();
        config.model.task = Task::TranslateToEnglish;
        config.model.language = Some("fa".to_owned());
        config.model.hotwords = vec!["lecturetron".to_owned()];

        let options = decode_options(&config);

        assert!(options.translate_to_english);
        assert_eq!(options.language_hint.as_deref(), Some("fa"));
        assert_eq!(options.hotwords, ["lecturetron"]);
        assert!(options.word_timestamps);
        assert_eq!(options.temperature, Some(config.model.temperature));
        assert_eq!(
            options.fallback_temperatures,
            config.model.fallback_temperatures
        );
        assert_eq!(options.beam_size, config.model.beam_size);
        assert_eq!(options.best_of, config.model.best_of);
        config.model.word_timestamps = false;
        assert!(!decode_options(&config).word_timestamps);
    }

    #[test]
    fn rejects_silero_when_vad_is_enabled_instead_of_substituting_energy_vad() {
        let mut config = EffectiveConfig::default();
        config.chunking.vad_backend = VadBackend::Silero;

        assert!(matches!(
            validate_vad_backend(&config),
            Err(OpsError::Run(detail)) if detail.contains("Silero VAD is not available")
        ));
        config.model.vad_filter = false;
        assert!(validate_vad_backend(&config).is_ok());
    }

    #[cfg(not(feature = "whisper-cpp"))]
    #[test]
    fn explicit_whisper_backend_does_not_fall_back_when_not_compiled() {
        let mut engine = build_engine(
            AsrBackend::WhisperCpp,
            ModelId::new("whisper-small").expect("model ID"),
            DevicePreference::Cpu,
        )
        .expect("local Whisper backend can be constructed");

        assert!(matches!(
            engine.load(Path::new("models/whisper-small.bin")),
            Err(InferenceError::UnsupportedDevice(_))
        ));
    }

    #[cfg(feature = "whisper-vulkan")]
    #[test]
    fn whisper_vulkan_feature_enables_whisper_runtime_preflight() {
        let report = model_catalog();
        let whisper = report
            .runtimes
            .iter()
            .find(|runtime| runtime.adapter == ModelAdapter::WhisperCpp)
            .expect("whisper runtime is listed");

        assert!(whisper.build_enabled);
        assert!(whisper.compute_apis.iter().any(|api| api == "vulkan"));
        assert!(
            model_variants_for_device(&DevicePreference::Vulkan { adapter_id: None })
                .iter()
                .any(|variant| variant.adapter == ModelAdapter::WhisperCpp)
        );
    }

    #[test]
    fn doctor_report_includes_platform_and_cpu_fields() {
        let report = doctor_report();

        assert_eq!(report.schema_version, 2);
        assert!(report.cpu_available);
    }

    #[test]
    fn doctor_memory_snapshot_is_shared_across_runtime_rows_for_the_same_gpu() {
        let mut devices = vec![
            ComputeDevice {
                name: "AMD Radeon RX 5700 XT".to_owned(),
                api: ComputeApi::Vulkan { adapter_id: None },
                kind: lecturetron_domain::DeviceKind::DiscreteGpu,
                driver: "wavo".to_owned(),
                total_memory_bytes: Some(8_000_000_000),
                free_memory_bytes: Some(7_000_000_000),
                used_memory_bytes: Some(1_000_000_000),
            },
            ComputeDevice {
                name: "amd radeon rx 5700 xt".to_owned(),
                api: ComputeApi::Vulkan { adapter_id: None },
                kind: lecturetron_domain::DeviceKind::DiscreteGpu,
                driver: "whisper.cpp".to_owned(),
                total_memory_bytes: None,
                free_memory_bytes: None,
                used_memory_bytes: None,
            },
        ];

        merge_device_memory_snapshots(&mut devices);

        assert_eq!(devices[1].total_memory_bytes, Some(8_000_000_000));
        assert_eq!(devices[1].used_memory_bytes, Some(1_000_000_000));
        assert_eq!(devices[1].free_memory_bytes, Some(7_000_000_000));
    }

    #[test]
    fn model_catalog_includes_whisper_tiny_without_network_access() {
        let report = model_catalog();

        assert_eq!(report.schema_version, 6);
        assert_eq!(report.engine, "shared");
        assert!(report.variants.iter().any(|model| {
            model.id == "whisper-tiny"
                && model.adapter == ModelAdapter::Wavo
                && model.artifact_format == lecturetron_models::ModelArtifactFormat::Gguf
                && model.qualification == ModelQualification::Candidate
                && model.source_revision.as_deref()
                    == Some("1bd61cda36bbd22c88fc5a33842498a6e1d30f45")
                && model.source_sha256.as_deref()
                    == Some("325b9c7997cd1eff81ef709d55766565e71be696130cc3a3d444713798706834")
        }));
        assert!(report.runtimes.iter().any(|runtime| {
            runtime.adapter == ModelAdapter::Wavo
                && runtime.compute_apis.contains(&"vulkan".to_owned())
        }));
        assert!(report.variants.iter().any(|variant| {
            variant.id == "whisper-cpp-large-v3-turbo-q5_0"
                && variant.adapter == ModelAdapter::WhisperCpp
                && variant.source_sha256.is_some()
        }));
        assert!(report.variants.iter().any(|variant| {
            variant.id == "qwen3-asr-0.6b"
                && variant.adapter == ModelAdapter::Wavo
                && variant.source_revision.as_deref()
                    == Some("7e7c69a577fa2725dfedbe34b5e999336e30a19b")
                && variant.source_sha256.as_deref()
                    == Some("f081b2d5e23bd669d92cc331d722a8a0681943b8e6f34b48996fd5c319b5acd8")
                && variant.memory_measurements.iter().any(|measurement| {
                    measurement.adapter == ModelAdapter::Wavo
                        && measurement.device_name == "AMD Radeon RX 5700 XT"
                        && measurement.compute_api == "vulkan"
                        && measurement.measured_peak_vram_bytes == 1_312_751_616
                        && measurement.fixture_id
                            == "fleurs-fa-smoke-1-clip-q8_0-20ms-dxgi-adapter-usage"
                })
        }));
        assert!(report.variants.iter().any(|variant| {
            variant.id == "qwen3-asr-1.7b"
                && variant.adapter == ModelAdapter::Wavo
                && variant.supports_translation == Some(false)
                && variant.source_revision.as_deref()
                    == Some("0e0a596e3959c3f3f2ab7d443a5b6f0f4a4bba6f")
                && variant.source_sha256.as_deref()
                    == Some("9a0d81792dfea2d5f278b8a63deb3ea6e02139ce42c2301f32ea19c4f77526b7")
                && variant.memory_measurements.iter().any(|measurement| {
                    measurement.adapter == ModelAdapter::Wavo
                        && measurement.device_name == "AMD Radeon RX 5700 XT"
                        && measurement.compute_api == "vulkan"
                        && measurement.measured_peak_vram_bytes == 2_621_243_392
                        && measurement.fixture_id
                            == "fleurs-fa-smoke-8-clip-q8_0-20ms-dxgi-adapter-usage"
                })
        }));
        assert!(report.variants.iter().any(|variant| {
            variant.id == "transcribe-qwen3-asr-0.6b-q8_0"
                && variant.adapter == ModelAdapter::TranscribeCpp
                && variant
                    .language_tags
                    .iter()
                    .any(|language| language == "fa")
                && variant.memory_measurements.iter().any(|measurement| {
                    measurement.adapter == ModelAdapter::TranscribeCpp
                        && measurement.device_name == "AMD Radeon RX 5700 XT"
                        && measurement.compute_api == "vulkan"
                        && measurement.baseline_vram_bytes == Some(831_586_432)
                        && measurement.measured_peak_vram_bytes == 2_164_068_480
                        && measurement.measured_incremental_vram_bytes() == 1_332_482_048
                })
        }));
        assert!(report.variants.iter().any(|variant| {
            variant.id == "transcribe-qwen3-asr-1.7b-q8_0"
                && variant.adapter == ModelAdapter::TranscribeCpp
                && variant.source_revision.as_deref()
                    == Some("0e0a596e3959c3f3f2ab7d443a5b6f0f4a4bba6f")
                && variant.source_sha256.as_deref()
                    == Some("9a0d81792dfea2d5f278b8a63deb3ea6e02139ce42c2301f32ea19c4f77526b7")
                && variant
                    .language_tags
                    .iter()
                    .any(|language| language == "fa")
        }));
        assert!(report.variants.iter().any(|variant| {
            variant.id == "transcribe-whisper-large-v3-turbo-persian-q4_k_m"
                && variant.adapter == ModelAdapter::TranscribeCpp
                && variant.license.as_deref() == Some("CC-BY-4.0")
                && variant.language_tags == ["fa"]
                && variant.artifact_bytes == 536_069_888
                && variant.supports_translation == Some(false)
                && variant.source_revision.as_deref()
                    == Some("2016bfae1540e1bcd3bc97aab53bbf02a91b1760")
        }));
        let transcribe_runtime = report
            .runtimes
            .iter()
            .find(|runtime| runtime.adapter == ModelAdapter::TranscribeCpp)
            .expect("transcribe.cpp runtime row");
        assert_eq!(
            transcribe_runtime.build_enabled,
            cfg!(feature = "transcribe-cpp")
        );
        assert_eq!(
            transcribe_runtime
                .compute_apis
                .contains(&"vulkan".to_owned()),
            cfg!(feature = "transcribe-vulkan")
        );
        let vulkan_variants =
            model_variants_for_device(&DevicePreference::Vulkan { adapter_id: None });
        assert!(vulkan_variants.iter().all(|variant| {
            variant.adapter == ModelAdapter::Wavo
                || (cfg!(feature = "whisper-vulkan") && variant.adapter == ModelAdapter::WhisperCpp)
                || (cfg!(feature = "transcribe-vulkan")
                    && variant.adapter == ModelAdapter::TranscribeCpp)
        }));
        assert!(model_variants_for_device(&DevicePreference::Cuda { device_index: 0 }).is_empty());
        let persian_vulkan = model_variants_for_device_and_language(
            &DevicePreference::Vulkan { adapter_id: None },
            Some("fa-IR"),
        );
        assert!(
            persian_vulkan
                .iter()
                .any(|variant| variant.id == "qwen3-asr-1.7b")
        );
        assert!(
            !persian_vulkan
                .iter()
                .any(|variant| variant.id == "parakeet-v2")
        );
        assert_eq!(
            model_variants_for_device_and_language(
                &DevicePreference::Vulkan { adapter_id: None },
                None,
            )
            .len(),
            vulkan_variants.len()
        );
        let translation_vulkan =
            model_variants_for_request(&DevicePreference::Vulkan { adapter_id: None }, None, true);
        assert_eq!(
            translation_vulkan
                .iter()
                .any(|variant| variant.adapter == ModelAdapter::WhisperCpp),
            cfg!(feature = "whisper-vulkan")
        );
    }

    #[test]
    fn resolves_catalog_model_ids_by_artifact_filename_and_adapter() {
        assert_eq!(
            model_id_for_artifact_path("models/whisper-tiny-Q8_0.gguf", AsrBackend::Wavo)
                .as_deref(),
            Some("whisper-tiny")
        );
        assert_eq!(
            model_id_for_artifact_path("models/ggml-tiny-q8_0.bin", AsrBackend::WhisperCpp)
                .as_deref(),
            Some("whisper-cpp-tiny-q8_0")
        );
        assert_eq!(
            model_id_for_artifact_path("models/whisper-tiny-Q8_0.gguf", AsrBackend::WhisperCpp),
            None
        );
        assert_eq!(
            model_id_for_artifact_path(
                "models/Qwen3-ASR-0.6B-Q8_0.gguf",
                AsrBackend::TranscribeCpp
            )
            .as_deref(),
            Some("transcribe-qwen3-asr-0.6b-q8_0")
        );
        assert_eq!(
            model_id_for_artifact_path(
                "models/Qwen3-ASR-1.7B-Q8_0.gguf",
                AsrBackend::TranscribeCpp
            )
            .as_deref(),
            Some("transcribe-qwen3-asr-1.7b-q8_0")
        );
        assert_eq!(
            model_id_for_artifact_path(
                "models/whisper-large-v3-turbo-persian-Q4_K_M.gguf",
                AsrBackend::TranscribeCpp
            )
            .as_deref(),
            Some("transcribe-whisper-large-v3-turbo-persian-q4_k_m")
        );
        assert_eq!(
            saved_run_backend(Some("transcribe.cpp")),
            Some(AsrBackend::TranscribeCpp)
        );
        assert_eq!(saved_run_backend(Some("http-asr")), Some(AsrBackend::Http));
        assert_eq!(
            model_id_for_artifact_path("server-model", AsrBackend::Http),
            None
        );
        assert!(
            validate_model_selection(
                "no-local-artifact",
                AsrBackend::Http,
                &DevicePreference::Auto,
                "server-model",
                None,
                false,
            )
            .is_ok()
        );
    }

    #[test]
    fn configures_http_asr_through_the_project_workflow_service() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = create_project(root.path(), "Configure HTTP ASR").expect("project created");
        let mut project_config = EffectiveConfig::default();
        project_config.chunking.target_seconds = 37.0;
        set_project_config(&project.path, &project_config).expect("initial settings save");

        let configured = configure_http_asr(
            &project.path,
            "http://127.0.0.1:8080/v1/",
            "lecture-model",
            "LECTURETRON_TEST_ASR_KEY",
            720,
            ResponseFormat::Json,
        )
        .expect("remote settings save");

        assert_eq!(configured.model.runtime, Runtime::Http);
        assert_eq!(configured.model.base_url, "http://127.0.0.1:8080/v1");
        assert_eq!(configured.model.model_id.as_deref(), Some("lecture-model"));
        assert_eq!(configured.model.api_key_env, "LECTURETRON_TEST_ASR_KEY");
        assert_eq!(configured.model.request_timeout_seconds, 720);
        assert_eq!(configured.model.response_format, ResponseFormat::Json);
        assert_eq!(configured.chunking.target_seconds, 37.0);
        assert_eq!(
            project_effective_config(&project.path, None)
                .expect("configured project reloads")
                .model
                .runtime,
            Runtime::Http
        );
    }

    #[test]
    fn http_run_resume_review_edit_and_export_without_a_local_model() {
        let control = RunControl::default();
        let server_control = control.clone();
        let listener = TcpListener::bind("127.0.0.1:0").expect("local ASR server binds");
        let endpoint = format!(
            "http://{}/v1",
            listener.local_addr().expect("server address")
        );
        let server = std::thread::spawn(move || {
            for request_index in 0..2 {
                let (mut stream, _) = listener.accept().expect("ASR request arrives");
                stream
                    .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                    .expect("read timeout applies");
                let mut request = Vec::new();
                let mut buffer = [0_u8; 4096];
                let expected_len = loop {
                    let count =
                        std::io::Read::read(&mut stream, &mut buffer).expect("request body reads");
                    assert_ne!(count, 0, "request ends before headers complete");
                    request.extend_from_slice(&buffer[..count]);
                    if let Some(header_end) =
                        request.windows(4).position(|window| window == b"\r\n\r\n")
                    {
                        let headers = String::from_utf8_lossy(&request[..header_end]);
                        let content_len = headers
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .expect("multipart request has a content length");
                        let total = header_end + 4 + content_len;
                        while request.len() < total {
                            let count = std::io::Read::read(&mut stream, &mut buffer)
                                .expect("multipart body reads");
                            assert_ne!(count, 0, "request ends before multipart body");
                            request.extend_from_slice(&buffer[..count]);
                        }
                        break total;
                    }
                };
                assert!(
                    String::from_utf8_lossy(&request[..expected_len])
                        .contains("audio/transcriptions")
                );
                let payload = br#"{"text":"remote lecture","language":"en"}"#;
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    payload.len()
                )
                .expect("response headers write");
                stream.write_all(payload).expect("response body writes");
                if request_index == 0 {
                    server_control.pause();
                }
            }
        });

        let root = tempfile::tempdir().expect("temporary root");
        let audio_path = root.path().join("source.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(&audio_path, spec).expect("WAV writer");
        for index in 0..64_000 {
            let angle = std::f32::consts::TAU * 220.0 * index as f32 / 16_000.0;
            writer
                .write_sample(0.4 * angle.sin())
                .expect("audio sample writes");
        }
        writer.finalize().expect("WAV finalizes");
        let project =
            create_project(root.path().join("projects"), "Remote run").expect("project creation");
        add_audio_source(&project.path, &audio_path, true).expect("audio source imports");
        let mut config = EffectiveConfig::default();
        config.model.runtime = Runtime::Http;
        config.model.model_id = Some("remote-whisper".to_owned());
        config.model.base_url = endpoint.clone();
        config.model.vad_filter = false;
        config.denoise.enabled = false;
        config.chunking.target_seconds = 2.0;
        config.chunking.min_seconds = 1.0;
        config.chunking.max_seconds = 2.0;
        config.chunking.context_before_seconds = 0.0;
        config.chunking.context_after_seconds = 0.0;
        set_project_config(&project.path, &config).expect("remote config persists");

        let result = transcribe_source_with_control(
            RunRequest {
                project_path: Path::new(&project.path),
                source_id: None,
                model_path: Path::new("missing-local-model"),
                model_id: "remote-whisper",
                backend: AsrBackend::Wavo,
                runtime_override: None,
                profile: None,
                language_override: None,
                device: DevicePreference::Cpu,
                resume_run_id: None,
            },
            &control,
        )
        .expect("remote transcription pauses at a durable chunk boundary");

        assert_eq!(result.run.state, "paused");
        assert_eq!(result.run.engine_id.as_deref(), Some("http-asr"));
        let capabilities: lecturetron_domain::EngineCapabilities = serde_json::from_str(
            result
                .run
                .engine_capabilities_json
                .as_deref()
                .expect("loaded HTTP capabilities are persisted"),
        )
        .expect("persisted runtime capabilities decode");
        assert!(
            capabilities
                .settings
                .contains(&lecturetron_domain::EngineSetting::Temperature)
        );
        assert_eq!(
            result.run.model_artifact_path.as_deref(),
            Some(endpoint.as_str())
        );
        assert!(result.run.model_artifact_digest.is_some());

        let resumed = transcribe_source(RunRequest {
            project_path: Path::new(&project.path),
            source_id: None,
            model_path: Path::new("still-missing-local-model"),
            model_id: "changed-request-model",
            backend: AsrBackend::Wavo,
            runtime_override: None,
            profile: None,
            language_override: None,
            device: DevicePreference::Auto,
            resume_run_id: Some(result.run.id.as_str()),
        })
        .expect("remote run resumes without contacting the server or loading local weights");

        assert_eq!(resumed.run.state, "complete");
        assert_eq!(resumed.run.model_id.as_deref(), Some("remote-whisper"));
        assert!(resumed.run.cache_reused > 0);
        let revision_id = resumed
            .run
            .output_revision_id
            .as_ref()
            .expect("resumed remote transcript revision persists");
        let revision = revision_snapshot(&project.path, revision_id.as_str())
            .expect("resumed remote transcript loads");
        assert_eq!(revision.segments[0].text, "remote lecture");

        let draft_id = create_draft_revision(
            &project.path,
            revision_id.as_str(),
            "Reviewed lecture",
            "test reviewer",
        )
        .expect("engine transcript opens as an editable draft");
        let segment_id = revision.segments[0].id.as_str();
        edit_revision_segment(
            &project.path,
            draft_id.as_str(),
            segment_id,
            "remote lecture, corrected",
        )
        .expect("draft segment edit persists");
        publish_revision(&project.path, draft_id.as_str()).expect("reviewed draft publishes");

        assert_eq!(
            revision_snapshot(&project.path, revision_id.as_str())
                .expect("engine output remains recoverable")
                .segments[0]
                .text,
            "remote lecture"
        );
        assert_eq!(
            revision_snapshot(&project.path, draft_id.as_str())
                .expect("published revision loads")
                .segments[0]
                .text,
            "remote lecture, corrected"
        );

        let output_dir = root.path().join("reviewed-exports");
        let formats = [ExportFormat::Text, ExportFormat::Json];
        let exported = export_revision(ExportRequest {
            project_path: Path::new(&project.path),
            revision_id: draft_id.as_str(),
            output_dir: &output_dir,
            formats: &formats,
            range_ms: None,
            captions: lecturetron_config::ExportSettings::default(),
        })
        .expect("selected reviewed revision exports");
        assert_eq!(exported.export.revision_id, draft_id);
        assert_eq!(exported.export.state, "complete");
        assert!(exported.files.iter().any(|path| {
            path.extension().is_some_and(|extension| extension == "txt")
                && std::fs::read_to_string(path)
                    .is_ok_and(|text| text.contains("remote lecture, corrected"))
        }));
        assert_eq!(
            export_history(&project.path)
                .expect("export history reloads")
                .first()
                .map(|export| export.revision_id.as_str()),
            Some(draft_id.as_str())
        );

        server
            .join()
            .expect("mock ASR server completes both requests");
    }

    #[test]
    fn rejects_unavailable_or_incompatible_model_before_creating_a_run() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "preflight").expect("project creation");
        let model_path = root.path().join("wrong-format.gguf");
        std::fs::write(&model_path, b"GGUFfixture").expect("write model fixture");

        let result = transcribe_source(RunRequest {
            project_path: Path::new(&project.path),
            source_id: None,
            model_path: &model_path,
            model_id: "whisper-small",
            backend: AsrBackend::WhisperCpp,
            runtime_override: None,
            profile: None,
            language_override: None,
            device: DevicePreference::Cpu,
            resume_run_id: None,
        });
        assert!(result.is_err());
        assert!(
            list_runs(&project.path)
                .expect("read run history")
                .is_empty()
        );
    }

    #[test]
    fn rejects_catalog_model_without_declared_language_support() {
        let root = tempfile::tempdir().expect("temporary root");
        let model_path = root.path().join("parakeet.gguf");
        std::fs::write(&model_path, b"GGUFfixture").expect("write model fixture");

        let result = validate_model_selection(
            &model_path,
            AsrBackend::Wavo,
            &DevicePreference::Cpu,
            "parakeet-v2",
            Some("fa-IR"),
            false,
        );

        assert!(matches!(
            result,
            Err(OpsError::Model(ModelError::UnsupportedLanguage { .. }))
        ));
        assert!(
            validate_model_selection(
                &model_path,
                AsrBackend::Wavo,
                &DevicePreference::Cpu,
                "parakeet-v2",
                Some("en-US"),
                false,
            )
            .is_ok()
        );
        assert!(
            validate_model_selection(
                &model_path,
                AsrBackend::Wavo,
                &DevicePreference::Cpu,
                "custom-model",
                Some("fa"),
                false,
            )
            .is_ok()
        );
    }

    #[test]
    fn translation_preflight_rejects_wavo_before_loading_custom_models() {
        let root = tempfile::tempdir().expect("temporary root");
        let model_path = root.path().join("custom.gguf");
        std::fs::write(&model_path, b"GGUFfixture").expect("write model fixture");

        let result = validate_model_selection(
            &model_path,
            AsrBackend::Wavo,
            &DevicePreference::Cpu,
            "custom-model",
            Some("fa"),
            true,
        );

        assert!(matches!(
            result,
            Err(OpsError::Model(ModelError::UnsupportedTask { .. }))
        ));
    }

    #[test]
    fn normalized_revision_preserves_engine_output_and_marks_word_alignment_stale() {
        let root = tempfile::tempdir().expect("temporary root");
        let project =
            ProjectStore::create(root.path(), "Persian revision").expect("project creation");
        let mut project_config = EffectiveConfig::default();
        project_config.postprocess.filler_words = vec!["خب".to_owned()];
        project_config.postprocess.max_word_repeat = 4;
        set_project_config(&project.path, &project_config).expect("custom postprocess saves");
        let mut store = ProjectStore::open(&project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: Some("persian"),
                model_id: Some("whisper-tiny"),
                model_artifact_path: None,
                engine_id: Some("test"),
                actual_device_json: Some("{\"kind\":\"cpu\"}"),
                effective_config_json: "{}",
                source_digest: "source-digest",
                plan_fingerprint: "plan-fingerprint",
            })
            .expect("run starts");
        let segments = [
            Segment {
                id: SegmentId::new("engine-segment-1").expect("segment identifier"),
                start_seconds: 0.0,
                end_seconds: 2.0,
                text: "كتابها".to_owned(),
                language_tag: Some("fa".to_owned()),
                speaker: None,
                confidence: Some(0.9),
                words: vec![Word {
                    text: "كتابها".to_owned(),
                    start_seconds: 0.0,
                    end_seconds: 2.0,
                    confidence: Some(0.9),
                }],
            },
            Segment {
                id: SegmentId::new("engine-segment-2").expect("segment identifier"),
                start_seconds: 2.1,
                end_seconds: 3.0,
                text: "خب درس".to_owned(),
                language_tag: Some("fa".to_owned()),
                speaker: None,
                confidence: None,
                words: Vec::new(),
            },
            Segment {
                id: SegmentId::new("engine-segment-3").expect("segment identifier"),
                start_seconds: 3.1,
                end_seconds: 3.8,
                text: "مووود".to_owned(),
                language_tag: Some("fa".to_owned()),
                speaker: None,
                confidence: None,
                words: Vec::new(),
            },
            Segment {
                id: SegmentId::new("engine-segment-4").expect("segment identifier"),
                start_seconds: 4.1,
                end_seconds: 4.8,
                text: "[silence]".to_owned(),
                language_tag: Some("fa".to_owned()),
                speaker: None,
                confidence: None,
                words: Vec::new(),
            },
        ];
        store
            .save_chunk(
                &run_id,
                ChunkSave {
                    ordinal: 0,
                    start_seconds: 0.0,
                    end_seconds: 5.0,
                    segments: &segments,
                    elapsed_ms: 500,
                    error: None,
                    cache_key: "chunk-key-0",
                },
            )
            .expect("chunk saves");
        store
            .finish_run(&run_id, "complete", 500, None)
            .expect("run completes");
        let engine_revision = store.runs().expect("run history")[0]
            .output_revision_id
            .clone()
            .expect("engine revision exists");
        drop(store);

        let normalized_revision = create_normalized_revision(
            &project.path,
            engine_revision.as_str(),
            "Persian cleanup",
            "test",
        )
        .expect("normalized draft is created");
        let store = ProjectStore::open(&project.path).expect("project reopens");
        let raw = store
            .revision_snapshot(&engine_revision)
            .expect("engine snapshot");
        let draft = store
            .revision_snapshot(&normalized_revision)
            .expect("normalized snapshot");

        assert_eq!(raw.segments[0].text, "كتابها");
        assert_eq!(draft.segments[0].text, "کتاب‌ها");
        assert!(draft.segments[0].words.is_empty());
        assert_eq!(draft.segments[1].text, "درس");
        assert_eq!(draft.segments[2].text, "مووود");
        assert_eq!(draft.segments.len(), 3);
        let diff = compare_revisions(
            &project.path,
            engine_revision.as_str(),
            normalized_revision.as_str(),
        )
        .expect("revision comparison succeeds");
        assert_eq!(diff.edited, 2);
        assert_eq!(diff.added, 0);
        assert_eq!(diff.removed, 1);
        let first_change = diff
            .changes
            .iter()
            .find(|change| change.segment_id == raw.segments[0].id.as_str())
            .expect("first segment has a normalization change");
        assert_eq!(first_change.segment_id, raw.segments[0].id.as_str());
        assert!(!first_change.timing_changed);
        assert!(first_change.word_alignment_changed);
        assert_eq!(first_change.before_text.as_deref(), Some("كتابها"));
        assert_eq!(first_change.after_text.as_deref(), Some("کتاب‌ها"));
        assert!(
            revision_edit_history_state(&project.path, normalized_revision.as_str())
                .expect("normalized edit history loads")
                .can_undo
        );
        assert_eq!(
            undo_revision_edit(&project.path, normalized_revision.as_str())
                .expect("normalization can be undone")
                .as_ref(),
            Some(&raw.segments[1].id)
        );
        let undone = revision_snapshot(&project.path, normalized_revision.as_str())
            .expect("undo restores prior segment text");
        assert_eq!(undone.segments[0].text, "کتاب‌ها");
        assert_eq!(undone.segments[1].text, "خب درس");
        assert_eq!(
            redo_revision_edit(&project.path, normalized_revision.as_str())
                .expect("normalization can be redone")
                .as_ref(),
            Some(&raw.segments[1].id)
        );

        let right_id = split_revision_segment(
            &project.path,
            normalized_revision.as_str(),
            raw.segments[0].id.as_str(),
            1.0,
            "کتاب",
            "ها",
        )
        .expect("draft segment splits");
        assert_eq!(
            revision_snapshot(&project.path, normalized_revision.as_str())
                .expect("split revision loads")
                .segments
                .len(),
            4
        );
        merge_revision_segments(
            &project.path,
            normalized_revision.as_str(),
            raw.segments[0].id.as_str(),
            right_id.as_str(),
        )
        .expect("adjacent segments merge");
        let review_item_id = add_revision_review_item(
            &project.path,
            normalized_revision.as_str(),
            raw.segments[0].id.as_str(),
            "flag",
            "Verify this word against audio",
        )
        .expect("review flag is added");
        assert_eq!(
            revision_review_items(&project.path, normalized_revision.as_str())
                .expect("review items list")
                .len(),
            1
        );
        resolve_revision_review_item(&project.path, &review_item_id, true)
            .expect("review flag resolves");
        assert!(
            revision_review_items(&project.path, normalized_revision.as_str())
                .expect("resolved review items list")[0]
                .resolved
        );
        let workspace = workspace_snapshot(&project.path).expect("review workspace snapshot");
        assert_eq!(workspace.next_action, WorkspaceNextAction::ReviewTranscript);
        assert!(workspace.unresolved_review_items.is_empty());
        assert_eq!(workspace.doubtful_segments, 0);
        assert_eq!(workspace.low_confidence_words, 0);
        restore_engine_segment(
            &project.path,
            normalized_revision.as_str(),
            raw.segments[0].id.as_str(),
        )
        .expect("engine text restores");
        assert_eq!(
            revision_snapshot(&project.path, normalized_revision.as_str())
                .expect("restored revision loads")
                .segments[0]
                .text,
            "كتابها"
        );
        delete_revision_segment(
            &project.path,
            normalized_revision.as_str(),
            raw.segments[0].id.as_str(),
        )
        .expect("draft segment deletes");
        let after_delete = revision_snapshot(&project.path, normalized_revision.as_str())
            .expect("deleted revision loads");
        assert_eq!(after_delete.segments.len(), 2);
        assert!(
            after_delete
                .segments
                .iter()
                .all(|segment| segment.id != raw.segments[0].id)
        );
    }

    #[test]
    fn normalized_revision_splits_long_text_and_preserves_total_timing() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "Sentence splitting").expect("project");
        let mut config = EffectiveConfig::default();
        config.postprocess.sentence_max_chars = 20;
        set_project_config(&project.path, &config).expect("sentence settings save");
        let mut store = ProjectStore::open(&project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: None,
                model_id: Some("whisper-tiny"),
                model_artifact_path: None,
                engine_id: Some("test"),
                actual_device_json: Some("{\"kind\":\"cpu\"}"),
                effective_config_json: "{}",
                source_digest: "source-digest",
                plan_fingerprint: "plan-fingerprint",
            })
            .expect("run starts");
        let source = Segment {
            id: SegmentId::new("long-segment").expect("segment identifier"),
            start_seconds: 5.0,
            end_seconds: 11.0,
            text: "Hello world. This sentence is long enough to split".to_owned(),
            language_tag: Some("en".to_owned()),
            speaker: None,
            confidence: Some(0.9),
            words: vec![Word {
                text: "Hello".to_owned(),
                start_seconds: 5.0,
                end_seconds: 5.4,
                confidence: Some(0.9),
            }],
        };
        store
            .save_chunk(
                &run_id,
                ChunkSave {
                    ordinal: 0,
                    start_seconds: 5.0,
                    end_seconds: 11.0,
                    segments: std::slice::from_ref(&source),
                    elapsed_ms: 500,
                    error: None,
                    cache_key: "chunk-key-split",
                },
            )
            .expect("chunk saves");
        store
            .finish_run(&run_id, "complete", 500, None)
            .expect("run completes");
        let engine_revision = store.runs().expect("run history")[0]
            .output_revision_id
            .clone()
            .expect("engine revision exists");
        drop(store);

        let draft_id = create_normalized_revision(
            &project.path,
            engine_revision.as_str(),
            "Split transcript",
            "test",
        )
        .expect("normalized revision is created");
        let store = ProjectStore::open(&project.path).expect("project reopens");
        let raw = store
            .revision_snapshot(&engine_revision)
            .expect("engine output remains");
        let draft = store
            .revision_snapshot(&draft_id)
            .expect("split draft loads");
        assert_eq!(raw.segments, vec![source]);
        assert_eq!(draft.segments.len(), 3);
        assert_eq!(
            draft
                .segments
                .iter()
                .map(|segment| segment.text.as_str())
                .collect::<Vec<_>>(),
            vec!["Hello world.", "This sentence is", "long enough to split"]
        );
        assert_eq!(draft.segments[0].start_seconds, 5.0);
        assert_eq!(draft.segments[0].end_seconds, 7.0);
        assert_eq!(draft.segments[1].start_seconds, 7.0);
        assert_eq!(draft.segments[1].end_seconds, 9.0);
        assert_eq!(draft.segments[2].start_seconds, 9.0);
        assert_eq!(draft.segments[2].end_seconds, 11.0);
        assert!(
            draft
                .segments
                .iter()
                .all(|segment| segment.words.is_empty())
        );
    }

    #[test]
    fn transcription_sends_only_detected_speech_to_the_engine() {
        let root = tempfile::tempdir().expect("temporary root");
        let audio_path = root.path().join("speech.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(&audio_path, spec).expect("WAV writer");
        for _ in 0..16_000 {
            writer.write_sample(0.0_f32).expect("leading silence");
        }
        for index in 0..9_600 {
            let angle = std::f32::consts::TAU * 220.0 * index as f32 / 16_000.0;
            writer.write_sample(0.4 * angle.sin()).expect("speech tone");
        }
        for _ in 0..16_000 {
            writer.write_sample(0.0_f32).expect("trailing silence");
        }
        writer.finalize().expect("WAV finalized");

        let project = ProjectStore::create(root.path().join("projects"), "VAD run")
            .expect("project creation");
        let mut store = ProjectStore::open(&project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: Some("balanced"),
                model_id: Some("fake"),
                model_artifact_path: None,
                engine_id: Some("fake"),
                actual_device_json: Some("{\"api\":\"cpu\"}"),
                effective_config_json: "{}",
                source_digest: "audio",
                plan_fingerprint: "vad-plan",
            })
            .expect("run starts");
        let mut engine = RecordingEngine::default();
        let effective = EffectiveConfig::default();
        let denoise = effective.denoise.clone();
        let mut chunking = effective.chunking;
        chunking.context_before_seconds = 0.1;
        chunking.context_after_seconds = 0.1;
        transcribe_speech_regions(
            &audio_path,
            2,
            "vad-plan",
            &run_id,
            &DecodeOptions::default(),
            effective.model.vad_filter,
            &denoise,
            &chunking,
            &mut engine,
            &mut store,
            &RunControl::default(),
        )
        .expect("speech is transcribed");

        assert_eq!(engine.blocks.len(), 1);
        assert!(engine.blocks[0].start_seconds > 0.3);
        assert!(engine.blocks[0].duration_seconds() < 1.6);

        let mut no_vad_config = EffectiveConfig::default();
        no_vad_config.model.vad_filter = false;
        no_vad_config.denoise.enabled = false;
        no_vad_config.chunking.target_seconds = 10.0;
        no_vad_config.chunking.min_seconds = 1.0;
        no_vad_config.chunking.max_seconds = 12.0;
        no_vad_config.chunking.context_before_seconds = 0.0;
        no_vad_config.chunking.context_after_seconds = 0.0;
        let before_no_vad = engine.blocks.len();
        transcribe_speech_regions(
            &audio_path,
            2,
            "no-vad-plan",
            &run_id,
            &DecodeOptions::default(),
            false,
            &no_vad_config.denoise,
            &no_vad_config.chunking,
            &mut engine,
            &mut store,
            &RunControl::default(),
        )
        .expect("uniform planning runs when VAD is disabled");
        assert_eq!(engine.blocks.len(), before_no_vad + 1);
        assert_eq!(engine.blocks[before_no_vad].start_seconds, 0.0);
        assert!((engine.blocks[before_no_vad].duration_seconds() - 2.6).abs() < 1e-4);

        let run = store
            .runs()
            .expect("run history")
            .into_iter()
            .find(|run| run.id == run_id)
            .expect("run exists");
        assert_eq!(run.chunks_done, 1);

        let range_run = store
            .start_run_with_range(
                RunStart {
                    profile: Some("balanced"),
                    model_id: Some("fake"),
                    model_artifact_path: None,
                    engine_id: Some("fake"),
                    actual_device_json: Some("{\"api\":\"cpu\"}"),
                    effective_config_json: "{}",
                    source_digest: "audio",
                    plan_fingerprint: "range-plan",
                },
                Some((0, 1_000)),
            )
            .expect("range run starts");
        let mut ranged_engine = RecordingEngine::default();
        let mut range_chunking = no_vad_config.chunking.clone();
        range_chunking.target_seconds = 1.0;
        range_chunking.min_seconds = 0.5;
        range_chunking.max_seconds = 1.0;
        transcribe_speech_regions_in_range(
            &audio_path,
            None,
            2,
            "range-plan",
            &range_run,
            &DecodeOptions::default(),
            false,
            &no_vad_config.denoise,
            &range_chunking,
            Some((0, 1_000)),
            &mut ranged_engine,
            &mut store,
            &RunControl::default(),
        )
        .expect("selected range is transcribed");
        assert_eq!(ranged_engine.blocks.len(), 1);
        assert_eq!(ranged_engine.blocks[0].start_seconds, 0.0);
        assert!(ranged_engine.blocks[0].duration_seconds() <= 1.0);
    }

    #[test]
    fn source_plan_preview_uses_audio_analysis_without_starting_a_run() {
        let root = tempfile::tempdir().expect("temporary root");
        let audio_path = root.path().join("lecture.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(&audio_path, spec).expect("WAV writer");
        for _ in 0..16_000 {
            writer.write_sample(0.0_f32).expect("leading silence");
        }
        for index in 0..9_600 {
            let angle = std::f32::consts::TAU * 220.0 * index as f32 / 16_000.0;
            writer.write_sample(0.4 * angle.sin()).expect("speech tone");
        }
        for _ in 0..16_000 {
            writer.write_sample(0.0_f32).expect("trailing silence");
        }
        writer.finalize().expect("WAV finalized");

        let project =
            create_project(root.path().join("projects"), "Plan preview").expect("project creation");
        assert_eq!(
            workspace_snapshot(&project.path)
                .expect("empty workspace snapshot")
                .next_action,
            WorkspaceNextAction::ImportAudio
        );
        let source = add_audio_source(&project.path, &audio_path, true).expect("source added");
        let events = subscribe_workspace_events();
        let workspace = workspace_snapshot(&project.path).expect("workspace snapshot");
        assert_eq!(workspace.next_action, WorkspaceNextAction::ConfigureRun);
        assert_eq!(workspace.sources.len(), 1);
        let plan = preview_source_plan(&project.path, Some(source.id.as_str()), Some("balanced"))
            .expect("plan preview succeeds");

        assert_eq!(plan.source_id, source.id.as_str());
        assert_eq!(plan.profile.as_deref(), Some("balanced"));
        assert!((plan.duration_seconds - 2.6).abs() < 0.01);
        let saved_sources = ProjectStore::open(&project.path)
            .expect("project opens after analysis")
            .sources()
            .expect("source metadata loads");
        assert_eq!(saved_sources[0].duration_ms, Some(2_600));
        assert_eq!(
            workspace_snapshot(&project.path)
                .expect("updated workspace snapshot")
                .sources[0]
                .duration_ms,
            Some(2_600)
        );
        assert!(events.try_iter().any(|event| {
            event.project_path == project.path
                && event.kind == WorkspaceEventKind::Source
                && event.entity_id.as_deref() == Some(source.id.as_str())
        }));
        assert!(
            plan.speech_ratio
                .is_some_and(|ratio| ratio > 0.0 && ratio < 1.0)
        );
        assert!(!plan.chunks.is_empty());
        assert!(plan.chunks.windows(2).all(|pair| {
            pair[0].ordinal < pair[1].ordinal
                && pair[0].core_end_seconds <= pair[1].core_start_seconds + 1e-9
        }));
        assert!(
            list_runs(&project.path)
                .expect("read run history")
                .is_empty()
        );
    }

    #[test]
    fn cancellation_commits_the_active_chunk_and_resume_reuses_it() {
        let root = tempfile::tempdir().expect("temporary root");
        let audio_path = root.path().join("longer.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(&audio_path, spec).expect("WAV writer");
        const FIXTURE_SECONDS: usize = 128;
        for index in 0..(FIXTURE_SECONDS * 16_000) {
            let angle = std::f32::consts::TAU * 180.0 * index as f32 / 16_000.0;
            writer
                .write_sample(0.3 * angle.sin())
                .expect("write deterministic fixture");
        }
        writer.finalize().expect("WAV finalized");

        let project = ProjectStore::create(root.path().join("projects"), "Cancellable run")
            .expect("project creation");
        let mut store = ProjectStore::open(&project.path).expect("project opens");
        let config_json = "{}";
        let device_json = "{\"api\":\"cpu\"}";
        let source_digest = "fixture-audio";
        let plan_fingerprint = "cancel-resume-plan";
        let run_id = store
            .start_run(RunStart {
                profile: Some("balanced"),
                model_id: Some("fake"),
                model_artifact_path: None,
                engine_id: Some("fake"),
                actual_device_json: Some(device_json),
                effective_config_json: config_json,
                source_digest,
                plan_fingerprint,
            })
            .expect("run starts");

        let mut config = EffectiveConfig::default();
        config.model.vad_filter = false;
        config.denoise.enabled = false;
        config.chunking.target_seconds = 1.0;
        config.chunking.min_seconds = 0.5;
        config.chunking.max_seconds = 1.0;
        config.chunking.context_before_seconds = 0.0;
        config.chunking.context_after_seconds = 0.0;
        let control = RunControl::default();
        let mut cancelling_engine = RecordingEngine {
            blocks: Vec::new(),
            cancel_after_transcribe: Some(control.clone()),
            cancel_during_inference: false,
        };
        let cancelled = transcribe_speech_regions(
            &audio_path,
            1,
            plan_fingerprint,
            &run_id,
            &DecodeOptions::default(),
            false,
            &config.denoise,
            &config.chunking,
            &mut cancelling_engine,
            &mut store,
            &control,
        );
        assert!(matches!(
            cancelled,
            Err(AudioError::Consumer(detail)) if detail == RUN_CANCELLED_MARKER
        ));
        assert_eq!(cancelling_engine.blocks.len(), 1);
        assert_eq!(store.chunks(&run_id).expect("saved chunks").len(), 1);
        store
            .finish_run(&run_id, "cancelled", 25, None)
            .expect("cancellation is persisted");

        store
            .resume_run(
                &run_id,
                RunResume {
                    model_id: "fake",
                    model_artifact_path: None,
                    engine_id: "fake",
                    actual_device_json: device_json,
                    effective_config_json: config_json,
                    source_digest,
                    plan_fingerprint,
                },
            )
            .expect("cancelled job resumes with matching inputs");
        let mut resumed_engine = RecordingEngine::default();
        transcribe_speech_regions(
            &audio_path,
            1,
            plan_fingerprint,
            &run_id,
            &DecodeOptions::default(),
            false,
            &config.denoise,
            &config.chunking,
            &mut resumed_engine,
            &mut store,
            &RunControl::default(),
        )
        .expect("remaining chunks finish on resume");
        assert_eq!(resumed_engine.blocks.len(), FIXTURE_SECONDS - 1);
        store
            .finish_run(&run_id, "complete", 40, None)
            .expect("resumed job completes");

        let run = store
            .runs()
            .expect("run history")
            .into_iter()
            .find(|run| run.id == run_id)
            .expect("run exists");
        assert_eq!(run.state, "complete");
        assert_eq!(run.cache_reused, 1);
        assert_eq!(run.chunks_total, FIXTURE_SECONDS as i64);
        assert_eq!(run.chunks_done, run.chunks_total);

        let paused_fingerprint = "pause-resume-plan";
        let paused_run_id = store
            .start_run(RunStart {
                profile: Some("balanced"),
                model_id: Some("fake"),
                model_artifact_path: None,
                engine_id: Some("fake"),
                actual_device_json: Some(device_json),
                effective_config_json: config_json,
                source_digest,
                plan_fingerprint: paused_fingerprint,
            })
            .expect("second run starts");
        let pause_control = RunControl::default();
        pause_control.pause();
        assert!(pause_control.is_stopped());
        assert!(!pause_control.is_cancelled());
        let paused = transcribe_speech_regions(
            &audio_path,
            1,
            paused_fingerprint,
            &paused_run_id,
            &DecodeOptions::default(),
            false,
            &config.denoise,
            &config.chunking,
            &mut RecordingEngine::default(),
            &mut store,
            &pause_control,
        );
        assert!(matches!(
            paused,
            Err(AudioError::Consumer(detail)) if detail == RUN_PAUSED_MARKER
        ));
        store
            .finish_run(&paused_run_id, "paused", 5, None)
            .expect("pause is persisted");
        store
            .resume_run(
                &paused_run_id,
                RunResume {
                    model_id: "fake",
                    model_artifact_path: None,
                    engine_id: "fake",
                    actual_device_json: device_json,
                    effective_config_json: config_json,
                    source_digest,
                    plan_fingerprint: paused_fingerprint,
                },
            )
            .expect("paused job resumes with matching inputs");
        transcribe_speech_regions(
            &audio_path,
            1,
            paused_fingerprint,
            &paused_run_id,
            &DecodeOptions::default(),
            false,
            &config.denoise,
            &config.chunking,
            &mut RecordingEngine::default(),
            &mut store,
            &RunControl::default(),
        )
        .expect("resumed paused job completes");
        store
            .finish_run(&paused_run_id, "complete", 40, None)
            .expect("paused job finishes");
        assert_eq!(
            store
                .runs()
                .expect("run history")
                .into_iter()
                .find(|run| run.id == paused_run_id)
                .expect("paused run exists")
                .state,
            "complete"
        );
    }

    #[test]
    fn cancellation_during_inference_marks_the_chunk_for_retry() {
        let root = tempfile::tempdir().expect("temporary root");
        let project =
            ProjectStore::create(root.path(), "Interrupted chunk").expect("project creation");
        let mut store = ProjectStore::open(&project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: Some("balanced"),
                model_id: Some("fake"),
                model_artifact_path: None,
                engine_id: Some("fake"),
                actual_device_json: Some("{\"api\":\"cpu\"}"),
                effective_config_json: "{}",
                source_digest: "fixture-audio",
                plan_fingerprint: "cancel-in-flight-plan",
            })
            .expect("run starts");
        let control = RunControl::default();
        let mut engine = RecordingEngine {
            cancel_after_transcribe: Some(control.clone()),
            cancel_during_inference: true,
            ..RecordingEngine::default()
        };

        let result = transcribe_chunk(
            &mut engine,
            &mut store,
            &run_id,
            "cancel-in-flight-plan",
            0,
            0.0,
            2.0,
            vec![0.0; 32_000],
            &DecodeOptions::default(),
            &control,
        );

        assert!(matches!(
            &result,
            Err(AudioError::Consumer(detail)) if detail == RUN_CANCELLED_MARKER
        ));
        let chunks = store.chunks(&run_id).expect("chunk diagnostics");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].state, "failed");
        assert_eq!(chunks[0].attempts, 1);
        assert_eq!(chunks[0].ordinal, 0);
        assert!(
            chunks[0]
                .error
                .as_deref()
                .is_some_and(|error| error.contains("cancelled"))
        );
        assert_eq!(terminal_run_state(result).0, "cancelled");

        store
            .finish_run(&run_id, "cancelled", 17, None)
            .expect("cancelled run is persisted");
        drop(store);

        let reopened = ProjectStore::open(&project.path).expect("project reopens");
        let run = reopened
            .runs()
            .expect("run history loads")
            .into_iter()
            .find(|run| run.id == run_id)
            .expect("cancelled run remains in history");
        assert_eq!(run.state, "cancelled");
        assert_eq!(run.elapsed_ms, Some(17));
        let reopened_chunks = reopened.chunks(&run_id).expect("chunk diagnostics reload");
        assert_eq!(reopened_chunks.len(), 1);
        assert_eq!(reopened_chunks[0].state, "failed");
    }

    #[test]
    fn transcription_run_accepts_a_compressed_audio_source() {
        let root = tempfile::tempdir().expect("temporary root");
        let audio_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../lecturetron-audio/tests/fixtures/tone.m4a");
        let project =
            ProjectStore::create(root.path(), "Compressed source").expect("project creation");
        let mut store = ProjectStore::open(&project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: Some("balanced"),
                model_id: Some("fake"),
                model_artifact_path: None,
                engine_id: Some("fake"),
                actual_device_json: Some("{\"api\":\"cpu\"}"),
                effective_config_json: "{}",
                source_digest: "compressed-audio",
                plan_fingerprint: "compressed-audio-plan",
            })
            .expect("run starts");
        let mut engine = RecordingEngine::default();
        let mut effective = EffectiveConfig::default();
        effective.model.vad_filter = false;
        effective.denoise.enabled = false;
        effective.chunking.target_seconds = 10.0;
        effective.chunking.min_seconds = 1.0;
        effective.chunking.max_seconds = 12.0;
        effective.chunking.context_before_seconds = 0.0;
        effective.chunking.context_after_seconds = 0.0;

        transcribe_speech_regions(
            &audio_path,
            1,
            "compressed-audio-plan",
            &run_id,
            &DecodeOptions::default(),
            false,
            &effective.denoise,
            &effective.chunking,
            &mut engine,
            &mut store,
            &RunControl::default(),
        )
        .expect("M4A source reaches the selected engine");

        assert_eq!(engine.blocks.len(), 1);
        assert_eq!(engine.blocks[0].sample_rate_hz, 16_000);
        assert!((engine.blocks[0].duration_seconds() - 1.0).abs() < 0.03);
    }

    #[test]
    fn waveform_snapshot_streams_compressed_audio_for_timeline_views() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../lecturetron-audio/tests/fixtures/tone.m4a");

        let snapshot = waveform_snapshot(source, 250).expect("timeline waveform");

        assert_eq!(snapshot.schema_version, 1);
        assert_eq!(snapshot.bucket_ms, 250);
        assert!((0.9..=1.1).contains(&snapshot.duration_seconds));
        assert_eq!(
            snapshot.buckets.len(),
            (snapshot.duration_seconds / (f64::from(snapshot.bucket_ms) / 1000.0)).ceil() as usize
        );
        assert!(snapshot.buckets.iter().all(|bucket| bucket.rms.is_finite()));
        assert!(serde_json::to_value(snapshot).is_ok());
    }
}
