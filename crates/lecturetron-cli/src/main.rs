use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use lecturetron_config::{EffectiveConfig, ResponseFormat, Runtime};
use lecturetron_domain::{ComputeApi, DevicePreference};
use lecturetron_ops::{
    AsrBackend, DoctorReport, ExportError, ExportExecutionSummary, ExportFormat, ExportRequest,
    LegacyImportSummary, ModelCatalogReport, ModelFetchError, ModelFetchSummary, ModelVariant,
    OpsError, ProfileSummary, ReviewItemSummary, RevisionDiff, RunControl, RunDetailSnapshot,
    RunExecutionSummary, RunRequest, SourcePlanSummary, WorkspaceSnapshot, add_audio_source,
    add_revision_review_item, compare_revisions, configure_http_asr, create_draft_revision,
    create_normalized_revision, create_project, default_models_directory, delete_revision_segment,
    discover_http_asr_models, doctor_report, edit_revision_segment, effective_config,
    export_history, export_revision, fetch_model_variant_with_control, import_python_project,
    install_model_variant, list_projects, list_runs, merge_revision_segments, model_catalog,
    model_id_for_artifact_path, model_variants_for_request, preview_source_plan, profile_catalog,
    project_effective_config, publish_revision, redo_revision_edit, reexport, relink_audio_source,
    resolve_revision_review_item, restore_engine_segment, revision_catalog,
    revision_edit_history_state, revision_review_items, revision_snapshot, run_detail_snapshot,
    set_project_config, split_revision_segment, transcribe_range_with_control,
    transcribe_source_with_control, undo_revision_edit, validate_http_asr_settings,
    validate_model_selection, workspace_snapshot,
};
use lecturetron_project::{
    ExportSummary, ProjectSummary, RevisionSnapshot, RevisionSummary, SourceSummary,
};
use serde::Serialize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use thiserror::Error;

#[derive(Debug, Parser)]
#[command(
    name = "lecturetron",
    version,
    about = "Local long-form transcription workflows"
)]
struct Cli {
    #[arg(long, global = true, help = "Print versioned JSON output")]
    json: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    Doctor,
    Eval {
        #[command(subcommand)]
        command: EvalCommand,
    },
    Models {
        #[command(subcommand)]
        command: Option<ModelsCommand>,
    },
    Profiles,
    Project {
        #[command(subcommand)]
        command: ProjectCommand,
    },
    Config {
        #[command(subcommand)]
        command: ConfigCommand,
    },
}

#[derive(Debug, Subcommand)]
enum EvalCommand {
    Score {
        #[arg(long)]
        reference: std::path::PathBuf,
        #[arg(long)]
        hypothesis: std::path::PathBuf,
    },
    Corpus {
        #[arg(long)]
        manifest: std::path::PathBuf,
        #[arg(long)]
        hypothesis_dir: std::path::PathBuf,
        #[arg(long)]
        item: Option<String>,
    },
    Transcribe {
        #[arg(long)]
        manifest: std::path::PathBuf,
        #[arg(long)]
        model_id: String,
        #[arg(long)]
        model_path: Option<std::path::PathBuf>,
        #[arg(long, value_enum, default_value_t)]
        backend: BackendArg,
        #[arg(long, default_value = "http://127.0.0.1:8080/v1")]
        http_base_url: String,
        #[arg(long, default_value = "LECTURETRON_ASR_API_KEY")]
        http_api_key_env: String,
        #[arg(long, default_value_t = 600)]
        http_timeout_seconds: u64,
        #[arg(long, value_enum, default_value_t)]
        http_response_format: ResponseFormatArg,
        #[arg(long, default_value = "eval-out")]
        output_dir: std::path::PathBuf,
        #[arg(long, default_value = "eval-runs")]
        state_dir: std::path::PathBuf,
        #[arg(long)]
        profile: Option<String>,
        #[arg(long, conflicts_with_all = ["cuda_device", "vulkan"])]
        cpu: bool,
        #[arg(long, conflicts_with_all = ["cpu", "vulkan"], value_name = "INDEX")]
        cuda_device: Option<u32>,
        #[arg(long, conflicts_with_all = ["cpu", "cuda_device"])]
        vulkan: bool,
        #[arg(long, requires = "vulkan", value_name = "NAME")]
        vulkan_adapter: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum ModelsCommand {
    /// Print repository, revision, digest, and declared-license records for
    /// every catalog variant. A missing license remains an explicit
    /// verification item for release packaging.
    Licenses,
    Compatible {
        #[arg(long, value_enum, default_value_t)]
        device: ModelDeviceArg,
        #[arg(
            long,
            help = "Filter declared support by language code, such as fa or en-US"
        )]
        language: Option<String>,
        #[arg(long, value_enum, default_value_t)]
        task: ModelTaskArg,
    },
    Fetch {
        variant_id: String,
        #[arg(long)]
        models_dir: Option<std::path::PathBuf>,
    },
    Install {
        variant_id: String,
        artifact: std::path::PathBuf,
        #[arg(long)]
        models_dir: Option<std::path::PathBuf>,
    },
}

#[derive(Clone, Copy, Debug, Default, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
enum ModelDeviceArg {
    #[default]
    Auto,
    Cpu,
    Cuda,
    Vulkan,
}

impl From<ModelDeviceArg> for DevicePreference {
    fn from(value: ModelDeviceArg) -> Self {
        match value {
            ModelDeviceArg::Auto => Self::Auto,
            ModelDeviceArg::Cpu => Self::Cpu,
            ModelDeviceArg::Cuda => Self::Cuda { device_index: 0 },
            ModelDeviceArg::Vulkan => Self::Vulkan { adapter_id: None },
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
enum ModelTaskArg {
    #[default]
    Transcribe,
    TranslateToEnglish,
}

impl ModelTaskArg {
    const fn translates(self) -> bool {
        matches!(self, Self::TranslateToEnglish)
    }
}

#[derive(Debug, Subcommand)]
enum ProjectCommand {
    New {
        name: String,
        #[arg(long, default_value = "projects")]
        projects_dir: std::path::PathBuf,
    },
    List {
        #[arg(long, default_value = "projects")]
        projects_dir: std::path::PathBuf,
    },
    Workspace {
        project: std::path::PathBuf,
    },
    Config {
        project: std::path::PathBuf,
        #[arg(long)]
        profile: Option<String>,
    },
    SetConfig {
        project: std::path::PathBuf,
        config_file: std::path::PathBuf,
    },
    HttpAsr {
        project: std::path::PathBuf,
        #[arg(long, default_value = "http://127.0.0.1:8080/v1")]
        base_url: String,
        #[arg(long)]
        model_id: String,
        #[arg(long, default_value = "LECTURETRON_ASR_API_KEY")]
        api_key_env: String,
        #[arg(long, default_value_t = 600)]
        timeout_seconds: u64,
        #[arg(long, value_enum, default_value_t)]
        response_format: ResponseFormatArg,
    },
    HttpModels {
        #[arg(long, default_value = "http://127.0.0.1:8080/v1")]
        base_url: String,
        #[arg(long, default_value = "LECTURETRON_ASR_API_KEY")]
        api_key_env: String,
        #[arg(long, default_value_t = 20)]
        timeout_seconds: u64,
    },
    ImportPython {
        source: std::path::PathBuf,
        #[arg(long, default_value = "projects")]
        projects_dir: std::path::PathBuf,
    },
    AddAudio {
        project: std::path::PathBuf,
        audio: std::path::PathBuf,
        #[arg(long, help = "Reference the source file without copying it")]
        reference: bool,
    },
    RelinkSource {
        project: std::path::PathBuf,
        source_id: String,
        audio: std::path::PathBuf,
    },
    Plan {
        project: std::path::PathBuf,
        #[arg(
            long,
            help = "Select a source ID; defaults to the first project source"
        )]
        source_id: Option<String>,
        #[arg(long)]
        profile: Option<String>,
    },
    Transcribe {
        project: std::path::PathBuf,
        #[arg(
            value_name = "MODEL_PATH",
            help = "Path to a local model artifact; not required for the HTTP backend"
        )]
        model: Option<std::path::PathBuf>,
        #[arg(long, value_enum, default_value_t = BackendArg::Wavo)]
        backend: BackendArg,
        #[arg(
            long,
            help = "Select a source ID; defaults to the first project source"
        )]
        source_id: Option<String>,
        #[arg(long)]
        profile: Option<String>,
        #[arg(long, requires = "end_ms")]
        start_ms: Option<i64>,
        #[arg(long, requires = "start_ms")]
        end_ms: Option<i64>,
        #[arg(
            long,
            help = "Force CPU inference; otherwise the adapter selects a device"
        )]
        cpu: bool,
        #[arg(long, conflicts_with_all = ["cpu", "vulkan"], value_name = "INDEX")]
        cuda_device: Option<u32>,
        #[arg(long, conflicts_with_all = ["cpu", "cuda_device"])]
        vulkan: bool,
        #[arg(long, requires = "vulkan", value_name = "NAME")]
        vulkan_adapter: Option<String>,
    },
    Resume {
        project: std::path::PathBuf,
        run_id: String,
        #[arg(
            required = false,
            help = "Override the artifact path saved with the run"
        )]
        model: Option<std::path::PathBuf>,
        #[arg(
            long,
            value_enum,
            help = "Select a backend for legacy runs without a saved adapter"
        )]
        backend: Option<BackendArg>,
        #[arg(long)]
        profile: Option<String>,
        #[arg(long, help = "Force CPU inference; the saved device must match")]
        cpu: bool,
        #[arg(long, conflicts_with_all = ["cpu", "vulkan"], value_name = "INDEX")]
        cuda_device: Option<u32>,
        #[arg(long, conflicts_with_all = ["cpu", "cuda_device"])]
        vulkan: bool,
        #[arg(long, requires = "vulkan", value_name = "NAME")]
        vulkan_adapter: Option<String>,
    },
    Runs {
        project: std::path::PathBuf,
    },
    RunDetail {
        project: std::path::PathBuf,
        run_id: String,
    },
    Revisions {
        project: std::path::PathBuf,
    },
    Transcript {
        project: std::path::PathBuf,
        revision_id: String,
    },
    CompareRevisions {
        project: std::path::PathBuf,
        base_revision_id: String,
        target_revision_id: String,
    },
    Draft {
        project: std::path::PathBuf,
        source_revision_id: String,
        name: String,
        #[arg(long, default_value = "local user")]
        author: String,
    },
    NormalizeRevision {
        project: std::path::PathBuf,
        source_revision_id: String,
        name: String,
        #[arg(long, default_value = "local user")]
        author: String,
    },
    EditSegment {
        project: std::path::PathBuf,
        revision_id: String,
        segment_id: String,
        text: String,
    },
    UndoEdit {
        project: std::path::PathBuf,
        revision_id: String,
    },
    RedoEdit {
        project: std::path::PathBuf,
        revision_id: String,
    },
    EditHistory {
        project: std::path::PathBuf,
        revision_id: String,
    },
    SplitSegment {
        project: std::path::PathBuf,
        revision_id: String,
        segment_id: String,
        at_seconds: f64,
        left_text: String,
        right_text: String,
    },
    MergeSegments {
        project: std::path::PathBuf,
        revision_id: String,
        left_segment_id: String,
        right_segment_id: String,
    },
    DeleteSegment {
        project: std::path::PathBuf,
        revision_id: String,
        segment_id: String,
    },
    RestoreSegment {
        project: std::path::PathBuf,
        revision_id: String,
        segment_id: String,
    },
    AddReviewItem {
        project: std::path::PathBuf,
        revision_id: String,
        segment_id: String,
        kind: String,
        body: String,
    },
    ResolveReviewItem {
        project: std::path::PathBuf,
        item_id: String,
        #[arg(long, action = clap::ArgAction::Set, default_value_t = true)]
        resolved: bool,
    },
    ReviewItems {
        project: std::path::PathBuf,
        revision_id: String,
    },
    PublishRevision {
        project: std::path::PathBuf,
        revision_id: String,
    },
    Export {
        project: std::path::PathBuf,
        revision_id: String,
        #[arg(long, default_value = "exports")]
        output_dir: std::path::PathBuf,
        #[arg(
            long = "format",
            value_enum,
            value_delimiter = ',',
            default_value = "text"
        )]
        formats: Vec<ExportFormatArg>,
        #[arg(long)]
        start_ms: Option<i64>,
        #[arg(long)]
        end_ms: Option<i64>,
    },
    ReExport {
        project: std::path::PathBuf,
        export_id: String,
    },
    Exports {
        project: std::path::PathBuf,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ExportFormatArg {
    #[value(alias = "txt")]
    Text,
    Srt,
    Vtt,
    Json,
    #[value(alias = "md")]
    Markdown,
    Docx,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
enum BackendArg {
    #[default]
    Wavo,
    WhisperCpp,
    TranscribeCpp,
    TinyAsr,
    Http,
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum ResponseFormatArg {
    Json,
    #[default]
    VerboseJson,
}

impl From<ResponseFormatArg> for ResponseFormat {
    fn from(value: ResponseFormatArg) -> Self {
        match value {
            ResponseFormatArg::Json => Self::Json,
            ResponseFormatArg::VerboseJson => Self::VerboseJson,
        }
    }
}

impl From<BackendArg> for AsrBackend {
    fn from(value: BackendArg) -> Self {
        match value {
            BackendArg::Wavo => Self::Wavo,
            BackendArg::WhisperCpp => Self::WhisperCpp,
            BackendArg::TranscribeCpp => Self::TranscribeCpp,
            BackendArg::TinyAsr => Self::TinyAsr,
            BackendArg::Http => Self::Http,
        }
    }
}

fn device_preference(
    cpu: bool,
    cuda_device: Option<u32>,
    vulkan: bool,
    vulkan_adapter: Option<String>,
) -> DevicePreference {
    if cpu {
        DevicePreference::Cpu
    } else if let Some(device_index) = cuda_device {
        DevicePreference::Cuda { device_index }
    } else if vulkan {
        DevicePreference::Vulkan {
            adapter_id: vulkan_adapter,
        }
    } else {
        DevicePreference::Auto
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

fn saved_run_backend(engine_id: Option<&str>) -> Option<BackendArg> {
    match engine_id {
        Some("whisper.cpp") => Some(BackendArg::WhisperCpp),
        Some("wavo") => Some(BackendArg::Wavo),
        Some("transcribe.cpp") => Some(BackendArg::TranscribeCpp),
        Some("tinyasr") => Some(BackendArg::TinyAsr),
        Some("http-asr") => Some(BackendArg::Http),
        _ => None,
    }
}

fn resume_backend(saved_engine_id: Option<&str>, requested: Option<BackendArg>) -> BackendArg {
    saved_run_backend(saved_engine_id)
        .or(requested)
        .unwrap_or(BackendArg::Wavo)
}

fn resume_model_path(
    override_path: Option<std::path::PathBuf>,
    saved_path: Option<&str>,
    backend: BackendArg,
) -> Option<std::path::PathBuf> {
    override_path
        .or_else(|| saved_path.map(std::path::PathBuf::from))
        .or_else(|| (backend == BackendArg::Http).then(std::path::PathBuf::new))
}

impl From<ExportFormatArg> for ExportFormat {
    fn from(format: ExportFormatArg) -> Self {
        match format {
            ExportFormatArg::Text => Self::Text,
            ExportFormatArg::Srt => Self::Srt,
            ExportFormatArg::Vtt => Self::Vtt,
            ExportFormatArg::Json => Self::Json,
            ExportFormatArg::Markdown => Self::Markdown,
            ExportFormatArg::Docx => Self::Docx,
        }
    }
}

#[derive(Debug, Subcommand)]
enum ConfigCommand {
    Validate {
        #[arg(long)]
        profile: Option<String>,
    },
}

#[derive(Serialize)]
#[serde(tag = "kind", content = "data", rename_all = "snake_case")]
enum Output {
    Doctor(DoctorReport),
    Models(ModelCatalogReport),
    ModelAttributions(Vec<ModelAttributionRecord>),
    CompatibleModels {
        device: ModelDeviceArg,
        language: Option<String>,
        task: ModelTaskArg,
        models: Vec<ModelVariant>,
    },
    ModelArtifact(ModelFetchSummary),
    Profiles(Vec<ProfileSummary>),
    Project(ProjectSummary),
    Projects(Vec<ProjectSummary>),
    Workspace(Box<WorkspaceSnapshot>),
    LegacyImport(LegacyImportSummary),
    Source(SourceSummary),
    RelinkedSource(SourceSummary),
    Plan(SourcePlanSummary),
    Run(RunExecutionSummary),
    Runs(Vec<lecturetron_project::RunSummary>),
    RunDetail(Box<RunDetailSnapshot>),
    Revisions(Vec<RevisionSummary>),
    Transcript(RevisionSnapshot),
    RevisionDiff(RevisionDiff),
    Revision(lecturetron_domain::RevisionId),
    RevisionEdit(Option<lecturetron_domain::SegmentId>),
    RevisionEditHistory(lecturetron_ops::RevisionEditHistoryState),
    Segment(lecturetron_domain::SegmentId),
    ReviewItemId(String),
    ReviewItems(Vec<ReviewItemSummary>),
    Export(ExportExecutionSummary),
    Exports(Vec<ExportSummary>),
    EffectiveConfig(EffectiveConfig),
    RemoteModels(Vec<String>),
    Evaluation {
        character: lecturetron_eval::CerScore,
        word: lecturetron_eval::WordErrorScore,
    },
    EvalCorpus(lecturetron_eval::CorpusScore),
    EvalRun(EvalRunReport),
}

#[derive(Serialize)]
struct EvalRunReport {
    schema_version: u32,
    corpus: String,
    model_id: String,
    backend: String,
    profile: Option<String>,
    project_path: std::path::PathBuf,
    output_dir: std::path::PathBuf,
    items: Vec<EvalRunItem>,
}

#[derive(Clone, Debug, Serialize)]
struct ModelAttributionRecord {
    id: String,
    family: String,
    maker: String,
    declared_license: Option<String>,
    repository: String,
    source_revision: Option<String>,
    source_sha256: Option<String>,
    file_name: String,
}

#[derive(Serialize)]
struct EvalRunItem {
    item: String,
    run_id: String,
    revision_id: String,
    actual_device_json: Option<String>,
    segment_count: usize,
    elapsed_ms: Option<i64>,
    transcript_path: std::path::PathBuf,
}

struct EvalRunRequest<'a> {
    manifest_path: &'a std::path::Path,
    model_id: &'a str,
    model_path: Option<&'a std::path::Path>,
    backend: AsrBackend,
    http_base_url: &'a str,
    http_api_key_env: &'a str,
    http_timeout_seconds: u64,
    http_response_format: ResponseFormat,
    output_dir: &'a std::path::Path,
    state_dir: &'a std::path::Path,
    profile: Option<&'a str>,
    device: DevicePreference,
}

#[derive(Serialize)]
struct JsonEnvelope {
    schema_version: u32,
    result: Output,
}

#[derive(Debug, Error)]
enum CliError {
    #[error(transparent)]
    Ops(#[from] OpsError),
    #[error("could not serialize JSON output: {0}")]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("model path must have a UTF-8 file name")]
    ModelIdentifier,
    #[error("--model-path is required unless --backend http is selected")]
    EvaluationModelPathRequired,
    #[error("run {0} has no saved model artifact path; pass the model path explicitly")]
    RunModelPathMissing(String),
    #[error("revision identifier cannot be empty")]
    RevisionIdentifier,
    #[error(transparent)]
    Export(#[from] ExportError),
    #[error(transparent)]
    ModelFetch(#[from] ModelFetchError),
    #[error(transparent)]
    Evaluation(#[from] lecturetron_eval::EvalError),
    #[error("evaluation output directory already exists: {0}")]
    OutputDirectoryExists(std::path::PathBuf),
    #[error("evaluation run failed: {0}")]
    EvaluationRun(String),
    #[error("could not install Ctrl+C handler: {0}")]
    SignalHandler(#[from] ctrlc::Error),
    #[error("--start-ms and --end-ms must be supplied together")]
    RangePair,
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("lecturetron: {error}");
            ExitCode::from(2)
        }
    }
}

fn run(cli: Cli) -> Result<(), CliError> {
    let output = match cli.command {
        Command::Doctor => Output::Doctor(doctor_report()),
        Command::Eval {
            command:
                EvalCommand::Score {
                    reference,
                    hypothesis,
                },
        } => {
            let reference = lecturetron_eval::read_reference(reference)?;
            let hypothesis = std::fs::read_to_string(hypothesis)?;
            Output::Evaluation {
                character: lecturetron_eval::character_error_rate(&reference, &hypothesis),
                word: lecturetron_eval::word_error_rate(&reference, &hypothesis),
            }
        }
        Command::Eval {
            command:
                EvalCommand::Corpus {
                    manifest,
                    hypothesis_dir,
                    item,
                },
        } => {
            let corpus = lecturetron_eval::load_eval_set(manifest)?;
            Output::EvalCorpus(lecturetron_eval::score_corpus(
                &corpus,
                hypothesis_dir,
                item.as_deref(),
            )?)
        }
        Command::Eval {
            command:
                EvalCommand::Transcribe {
                    manifest,
                    model_id,
                    model_path,
                    backend,
                    http_base_url,
                    http_api_key_env,
                    http_timeout_seconds,
                    http_response_format,
                    output_dir,
                    state_dir,
                    profile,
                    cpu,
                    cuda_device,
                    vulkan,
                    vulkan_adapter,
                },
        } => Output::EvalRun(run_eval_corpus(EvalRunRequest {
            manifest_path: &manifest,
            model_id: &model_id,
            model_path: model_path.as_deref(),
            backend: backend.into(),
            http_base_url: &http_base_url,
            http_api_key_env: &http_api_key_env,
            http_timeout_seconds,
            http_response_format: http_response_format.into(),
            output_dir: &output_dir,
            state_dir: &state_dir,
            profile: profile.as_deref(),
            device: device_preference(cpu, cuda_device, vulkan, vulkan_adapter),
        })?),
        Command::Models { command: None } => Output::Models(model_catalog()),
        Command::Models {
            command: Some(ModelsCommand::Licenses),
        } => Output::ModelAttributions(model_attribution_records()),
        Command::Models {
            command:
                Some(ModelsCommand::Compatible {
                    device,
                    language,
                    task,
                }),
        } => Output::CompatibleModels {
            device,
            models: model_variants_for_request(
                &device.into(),
                language.as_deref(),
                task.translates(),
            ),
            language,
            task,
        },
        Command::Models {
            command:
                Some(ModelsCommand::Fetch {
                    variant_id,
                    models_dir,
                }),
        } => {
            let models_dir = models_dir.unwrap_or_else(default_models_directory);
            let cancel = Arc::new(AtomicBool::new(false));
            let handler_cancel = Arc::clone(&cancel);
            ctrlc::set_handler(move || handler_cancel.store(true, Ordering::Relaxed))?;
            eprintln!("Press Ctrl+C to cancel the model download.");
            let mut last_update = Instant::now();
            let artifact = fetch_model_variant_with_control(&variant_id, models_dir, |progress| {
                if progress.phase == lecturetron_ops::ModelFetchPhase::Complete
                    || last_update.elapsed() >= Duration::from_millis(250)
                {
                    let percent = progress
                        .total_bytes
                        .filter(|total| *total > 0)
                        .map(|total| progress.received_bytes.saturating_mul(100) / total);
                    match percent {
                        Some(percent) => eprint!(
                            "\r{}: {:?} {percent}% ({}/{})",
                            progress.variant_id,
                            progress.phase,
                            progress.received_bytes,
                            progress.total_bytes.unwrap_or_default(),
                        ),
                        None => eprint!(
                            "\r{}: {:?} {} bytes",
                            progress.variant_id, progress.phase, progress.received_bytes
                        ),
                    }
                    last_update = Instant::now();
                }
                !cancel.load(Ordering::Relaxed)
            })?;
            eprintln!();
            Output::ModelArtifact(artifact)
        }
        Command::Models {
            command:
                Some(ModelsCommand::Install {
                    variant_id,
                    artifact,
                    models_dir,
                }),
        } => {
            let models_dir = models_dir.unwrap_or_else(default_models_directory);
            Output::ModelArtifact(install_model_variant(&variant_id, artifact, models_dir)?)
        }
        Command::Profiles => Output::Profiles(profile_catalog()),
        Command::Project {
            command: ProjectCommand::New { name, projects_dir },
        } => Output::Project(create_project(projects_dir, &name)?),
        Command::Project {
            command: ProjectCommand::List { projects_dir },
        } => Output::Projects(list_projects(projects_dir)?),
        Command::Project {
            command: ProjectCommand::Workspace { project },
        } => Output::Workspace(Box::new(workspace_snapshot(project)?)),
        Command::Project {
            command: ProjectCommand::Config { project, profile },
        } => Output::EffectiveConfig(project_effective_config(project, profile.as_deref())?),
        Command::Project {
            command:
                ProjectCommand::SetConfig {
                    project,
                    config_file,
                },
        } => {
            let serialized = std::fs::read_to_string(config_file)?;
            let config: EffectiveConfig = serde_json::from_str(&serialized)?;
            set_project_config(&project, &config)?;
            Output::EffectiveConfig(project_effective_config(&project, None)?)
        }
        Command::Project {
            command:
                ProjectCommand::HttpAsr {
                    project,
                    base_url,
                    model_id,
                    api_key_env,
                    timeout_seconds,
                    response_format,
                },
        } => Output::EffectiveConfig(configure_http_asr(
            &project,
            &base_url,
            &model_id,
            &api_key_env,
            timeout_seconds,
            response_format.into(),
        )?),
        Command::Project {
            command:
                ProjectCommand::HttpModels {
                    base_url,
                    api_key_env,
                    timeout_seconds,
                },
        } => Output::RemoteModels(discover_http_asr_models(
            &base_url,
            &api_key_env,
            timeout_seconds,
        )?),
        Command::Project {
            command:
                ProjectCommand::ImportPython {
                    source,
                    projects_dir,
                },
        } => Output::LegacyImport(import_python_project(source, projects_dir)?),
        Command::Project {
            command:
                ProjectCommand::AddAudio {
                    project,
                    audio,
                    reference,
                },
        } => Output::Source(add_audio_source(project, audio, !reference)?),
        Command::Project {
            command:
                ProjectCommand::RelinkSource {
                    project,
                    source_id,
                    audio,
                },
        } => Output::RelinkedSource(relink_audio_source(project, &source_id, audio)?),
        Command::Project {
            command:
                ProjectCommand::Plan {
                    project,
                    source_id,
                    profile,
                },
        } => Output::Plan(preview_source_plan(
            project,
            source_id.as_deref(),
            profile.as_deref(),
        )?),
        Command::Project {
            command:
                ProjectCommand::Transcribe {
                    project,
                    model,
                    backend,
                    source_id,
                    profile,
                    start_ms,
                    end_ms,
                    cpu,
                    cuda_device,
                    vulkan,
                    vulkan_adapter,
                },
        } => {
            let config = project_effective_config(&project, profile.as_deref())?;
            let remote_runtime =
                config.model.runtime == Runtime::Http || matches!(backend, BackendArg::Http);
            let backend: AsrBackend = if remote_runtime {
                AsrBackend::Http
            } else {
                backend.into()
            };
            let model_id = if remote_runtime {
                config.model.model_id.clone().or_else(|| {
                    model
                        .as_ref()
                        .and_then(|path| path.file_stem().and_then(std::ffi::OsStr::to_str))
                        .map(str::to_owned)
                })
            } else {
                model
                    .as_ref()
                    .and_then(|path| model_id_for_artifact_path(path, backend))
                    .or_else(|| {
                        model
                            .as_ref()
                            .and_then(|path| path.file_stem().and_then(std::ffi::OsStr::to_str))
                            .map(str::to_owned)
                    })
            }
            .ok_or(CliError::ModelIdentifier)?;
            let model = model.unwrap_or_else(|| std::path::PathBuf::from(&model_id));
            let device = device_preference(cpu, cuda_device, vulkan, vulkan_adapter);
            let range_ms = match (start_ms, end_ms) {
                (None, None) => None,
                (Some(start), Some(end)) => Some((start, end)),
                _ => return Err(CliError::RangePair),
            };
            Output::Run(transcribe_with_interrupt(
                RunRequest {
                    project_path: &project,
                    source_id: source_id.as_deref(),
                    model_path: &model,
                    model_id: &model_id,
                    backend,
                    runtime_override: None,
                    profile: profile.as_deref(),
                    language_override: None,
                    device,
                    resume_run_id: None,
                },
                range_ms,
            )?)
        }
        Command::Project {
            command:
                ProjectCommand::Resume {
                    project,
                    run_id,
                    model,
                    backend,
                    profile,
                    cpu,
                    cuda_device,
                    vulkan,
                    vulkan_adapter,
                },
        } => {
            let previous_run = list_runs(&project)?
                .into_iter()
                .find(|run| run.id.as_str() == run_id);
            let backend_arg = resume_backend(
                previous_run
                    .as_ref()
                    .and_then(|run| run.engine_id.as_deref()),
                backend,
            );
            let backend: AsrBackend = backend_arg.into();
            let model = resume_model_path(
                model,
                previous_run
                    .as_ref()
                    .and_then(|run| run.model_artifact_path.as_deref()),
                backend_arg,
            )
            .ok_or_else(|| CliError::RunModelPathMissing(run_id.clone()))?;
            let catalog_model_id = model_id_for_artifact_path(&model, backend);
            let model_id = catalog_model_id
                .as_deref()
                .or_else(|| {
                    previous_run
                        .as_ref()
                        .and_then(|run| run.model_id.as_deref())
                })
                .or_else(|| model.file_stem().and_then(std::ffi::OsStr::to_str))
                .ok_or(CliError::ModelIdentifier)?;
            let profile =
                profile.or_else(|| previous_run.as_ref().and_then(|run| run.profile.clone()));
            let has_device_override =
                cpu || cuda_device.is_some() || vulkan || vulkan_adapter.is_some();
            let device = if has_device_override {
                device_preference(cpu, cuda_device, vulkan, vulkan_adapter)
            } else {
                saved_run_device_preference(
                    previous_run
                        .as_ref()
                        .and_then(|run| run.actual_device_json.as_deref()),
                )
                .unwrap_or_default()
            };
            Output::Run(transcribe_with_interrupt(
                RunRequest {
                    project_path: &project,
                    source_id: None,
                    model_path: &model,
                    model_id,
                    backend,
                    runtime_override: None,
                    profile: profile.as_deref(),
                    language_override: None,
                    device,
                    resume_run_id: Some(&run_id),
                },
                None,
            )?)
        }
        Command::Project {
            command: ProjectCommand::Runs { project },
        } => Output::Runs(list_runs(project)?),
        Command::Project {
            command: ProjectCommand::RunDetail { project, run_id },
        } => Output::RunDetail(Box::new(run_detail_snapshot(project, &run_id)?)),
        Command::Project {
            command: ProjectCommand::Revisions { project },
        } => Output::Revisions(revision_catalog(project)?),
        Command::Project {
            command:
                ProjectCommand::Transcript {
                    project,
                    revision_id,
                },
        } => Output::Transcript(revision_snapshot(project, &revision_id)?),
        Command::Project {
            command:
                ProjectCommand::CompareRevisions {
                    project,
                    base_revision_id,
                    target_revision_id,
                },
        } => Output::RevisionDiff(compare_revisions(
            project,
            &base_revision_id,
            &target_revision_id,
        )?),
        Command::Project {
            command:
                ProjectCommand::Draft {
                    project,
                    source_revision_id,
                    name,
                    author,
                },
        } => Output::Revision(create_draft_revision(
            project,
            &source_revision_id,
            &name,
            &author,
        )?),
        Command::Project {
            command:
                ProjectCommand::NormalizeRevision {
                    project,
                    source_revision_id,
                    name,
                    author,
                },
        } => Output::Revision(create_normalized_revision(
            project,
            &source_revision_id,
            &name,
            &author,
        )?),
        Command::Project {
            command:
                ProjectCommand::EditSegment {
                    project,
                    revision_id,
                    segment_id,
                    text,
                },
        } => {
            edit_revision_segment(&project, &revision_id, &segment_id, &text)?;
            Output::Revision(
                lecturetron_domain::RevisionId::new(revision_id)
                    .ok_or(CliError::RevisionIdentifier)?,
            )
        }
        Command::Project {
            command:
                ProjectCommand::UndoEdit {
                    project,
                    revision_id,
                },
        } => Output::RevisionEdit(undo_revision_edit(&project, &revision_id)?),
        Command::Project {
            command:
                ProjectCommand::RedoEdit {
                    project,
                    revision_id,
                },
        } => Output::RevisionEdit(redo_revision_edit(&project, &revision_id)?),
        Command::Project {
            command:
                ProjectCommand::EditHistory {
                    project,
                    revision_id,
                },
        } => Output::RevisionEditHistory(revision_edit_history_state(&project, &revision_id)?),
        Command::Project {
            command:
                ProjectCommand::SplitSegment {
                    project,
                    revision_id,
                    segment_id,
                    at_seconds,
                    left_text,
                    right_text,
                },
        } => Output::Segment(split_revision_segment(
            project,
            &revision_id,
            &segment_id,
            at_seconds,
            &left_text,
            &right_text,
        )?),
        Command::Project {
            command:
                ProjectCommand::MergeSegments {
                    project,
                    revision_id,
                    left_segment_id,
                    right_segment_id,
                },
        } => {
            merge_revision_segments(&project, &revision_id, &left_segment_id, &right_segment_id)?;
            Output::Revision(
                lecturetron_domain::RevisionId::new(revision_id)
                    .ok_or(CliError::RevisionIdentifier)?,
            )
        }
        Command::Project {
            command:
                ProjectCommand::DeleteSegment {
                    project,
                    revision_id,
                    segment_id,
                },
        } => {
            delete_revision_segment(&project, &revision_id, &segment_id)?;
            Output::Revision(
                lecturetron_domain::RevisionId::new(revision_id)
                    .ok_or(CliError::RevisionIdentifier)?,
            )
        }
        Command::Project {
            command:
                ProjectCommand::RestoreSegment {
                    project,
                    revision_id,
                    segment_id,
                },
        } => {
            restore_engine_segment(&project, &revision_id, &segment_id)?;
            Output::Revision(
                lecturetron_domain::RevisionId::new(revision_id)
                    .ok_or(CliError::RevisionIdentifier)?,
            )
        }
        Command::Project {
            command:
                ProjectCommand::AddReviewItem {
                    project,
                    revision_id,
                    segment_id,
                    kind,
                    body,
                },
        } => Output::ReviewItemId(add_revision_review_item(
            project,
            &revision_id,
            &segment_id,
            &kind,
            &body,
        )?),
        Command::Project {
            command:
                ProjectCommand::ResolveReviewItem {
                    project,
                    item_id,
                    resolved,
                },
        } => {
            resolve_revision_review_item(&project, &item_id, resolved)?;
            Output::ReviewItemId(item_id)
        }
        Command::Project {
            command:
                ProjectCommand::ReviewItems {
                    project,
                    revision_id,
                },
        } => Output::ReviewItems(revision_review_items(project, &revision_id)?),
        Command::Project {
            command:
                ProjectCommand::PublishRevision {
                    project,
                    revision_id,
                },
        } => {
            publish_revision(&project, &revision_id)?;
            Output::Revision(
                lecturetron_domain::RevisionId::new(revision_id)
                    .ok_or(CliError::RevisionIdentifier)?,
            )
        }
        Command::Project {
            command:
                ProjectCommand::Export {
                    project,
                    revision_id,
                    output_dir,
                    formats,
                    start_ms,
                    end_ms,
                },
        } => {
            let range_ms = match (start_ms, end_ms) {
                (None, None) => None,
                (Some(start), Some(end)) => Some((start, end)),
                _ => return Err(CliError::RangePair),
            };
            let formats: Vec<ExportFormat> = formats.into_iter().map(Into::into).collect();
            let captions = project_effective_config(&project, None)?.export;
            Output::Export(export_revision(ExportRequest {
                project_path: &project,
                revision_id: &revision_id,
                output_dir: &output_dir,
                formats: &formats,
                range_ms,
                captions,
            })?)
        }
        Command::Project {
            command: ProjectCommand::ReExport { project, export_id },
        } => Output::Export(reexport(project, &export_id)?),
        Command::Project {
            command: ProjectCommand::Exports { project },
        } => Output::Exports(export_history(project)?),
        Command::Config {
            command: ConfigCommand::Validate { profile },
        } => Output::EffectiveConfig(effective_config(profile.as_deref())?),
    };

    if cli.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&JsonEnvelope {
                schema_version: 1,
                result: output,
            })?
        );
    } else {
        print_text(output);
    }
    Ok(())
}

fn transcribe_with_interrupt(
    request: RunRequest<'_>,
    range_ms: Option<(i64, i64)>,
) -> Result<RunExecutionSummary, CliError> {
    let control = RunControl::default();
    ctrlc::set_handler(cancel_handler(control.clone()))?;
    eprintln!(
        "Press Ctrl+C to request cancellation. Active inference may stop early; interrupted chunks can be retried."
    );
    match range_ms {
        Some(range_ms) => Ok(transcribe_range_with_control(request, range_ms, &control)?),
        None => Ok(transcribe_source_with_control(request, &control)?),
    }
}

fn run_eval_corpus(request: EvalRunRequest<'_>) -> Result<EvalRunReport, CliError> {
    let EvalRunRequest {
        manifest_path,
        model_id,
        model_path,
        backend,
        http_base_url,
        http_api_key_env,
        http_timeout_seconds,
        http_response_format,
        output_dir,
        state_dir,
        profile,
        device,
    } = request;
    let corpus = lecturetron_eval::load_eval_set(manifest_path)?;
    let config = effective_config(profile)?;
    for item in &corpus.items {
        if !item.audio.is_file() {
            return Err(CliError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("evaluation audio not found: {}", item.audio.display()),
            )));
        }
        lecturetron_eval::read_reference(&item.reference)?;
    }
    let model_path = resolve_eval_model_path(model_path, backend, model_id)?;
    validate_eval_model_path(&model_path, backend)?;
    let translate_to_english = config.model.task == lecturetron_config::Task::TranslateToEnglish;
    validate_model_selection(
        &model_path,
        backend,
        &device,
        model_id,
        None,
        translate_to_english,
    )?;
    for item in &corpus.items {
        validate_model_selection(
            &model_path,
            backend,
            &device,
            model_id,
            Some(&item.language),
            translate_to_english,
        )?;
    }
    if backend == AsrBackend::Http {
        validate_http_asr_settings(http_base_url, model_id, http_timeout_seconds)?;
    }
    if output_dir.exists() {
        return Err(CliError::OutputDirectoryExists(output_dir.to_path_buf()));
    }
    if let Some(parent) = output_dir
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::create_dir(output_dir)?;
    let project = create_project(
        state_dir,
        &format!("Evaluation {} - {}", corpus.name, model_id),
    )?;
    if backend == AsrBackend::Http {
        configure_http_asr(
            &project.path,
            http_base_url,
            model_id,
            http_api_key_env,
            http_timeout_seconds,
            http_response_format,
        )?;
    }
    eprintln!("Persisting run history in {}", project.path.display());
    let control = RunControl::default();
    ctrlc::set_handler(cancel_handler(control.clone()))?;
    eprintln!(
        "Press Ctrl+C to request cancellation. Active inference may stop early; interrupted chunks can be retried."
    );
    let mut items = Vec::with_capacity(corpus.items.len());
    for item in &corpus.items {
        let source = add_audio_source(&project.path, &item.audio, false)?;
        let summary = transcribe_source_with_control(
            RunRequest {
                project_path: &project.path,
                source_id: Some(source.id.as_str()),
                model_path: &model_path,
                model_id,
                backend,
                runtime_override: None,
                profile,
                language_override: Some(&item.language),
                device: device.clone(),
                resume_run_id: None,
            },
            &control,
        )?;
        if summary.run.state != "complete" {
            return Err(CliError::EvaluationRun(format!(
                "item {} ended in state {}",
                item.id, summary.run.state
            )));
        }
        let revision_id = summary.run.output_revision_id.as_ref().ok_or_else(|| {
            CliError::EvaluationRun("engine revision was not materialized".to_owned())
        })?;
        let snapshot = revision_snapshot(&project.path, revision_id.as_str())?;
        let transcript = snapshot
            .segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let transcript_path = output_dir.join(format!("{}.txt", item.id));
        write_new_transcript(&transcript_path, transcript.as_bytes())?;
        items.push(EvalRunItem {
            item: item.id.clone(),
            run_id: summary.run.id.as_str().to_owned(),
            revision_id: revision_id.as_str().to_owned(),
            actual_device_json: summary.run.actual_device_json,
            segment_count: summary.segment_count,
            elapsed_ms: summary.run.elapsed_ms,
            transcript_path,
        });
    }
    Ok(EvalRunReport {
        schema_version: 1,
        corpus: corpus.name,
        model_id: model_id.to_owned(),
        backend: match backend {
            AsrBackend::Wavo => "wavo",
            AsrBackend::WhisperCpp => "whisper_cpp",
            AsrBackend::TranscribeCpp => "transcribe_cpp",
            AsrBackend::TinyAsr => "tinyasr",
            AsrBackend::Http => "http",
        }
        .to_owned(),
        profile: profile.map(str::to_owned),
        project_path: project.path,
        output_dir: output_dir.to_path_buf(),
        items,
    })
}

fn validate_eval_model_path(
    model_path: &std::path::Path,
    backend: AsrBackend,
) -> Result<(), CliError> {
    if backend == AsrBackend::Http || model_path.is_file() {
        return Ok(());
    }
    Err(CliError::Io(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        format!("model artifact not found: {}", model_path.display()),
    )))
}

fn resolve_eval_model_path(
    model_path: Option<&std::path::Path>,
    backend: AsrBackend,
    model_id: &str,
) -> Result<std::path::PathBuf, CliError> {
    match model_path {
        Some(path) => Ok(path.to_path_buf()),
        None if backend == AsrBackend::Http => Ok(std::path::PathBuf::from(model_id)),
        None => Err(CliError::EvaluationModelPathRequired),
    }
}

fn write_new_transcript(path: &std::path::Path, text: &[u8]) -> Result<(), CliError> {
    let partial = path.with_extension("txt.partial");
    let result = (|| -> Result<(), std::io::Error> {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&partial)?;
        file.write_all(text)?;
        file.sync_all()?;
        std::fs::rename(&partial, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(partial);
    }
    result.map_err(CliError::Io)
}

fn cancel_handler(control: RunControl) -> impl Fn() + Send + 'static {
    move || control.cancel()
}

fn print_text(output: Output) {
    match output {
        Output::Doctor(report) => print_doctor(report),
        Output::Models(report) => print_models(report),
        Output::ModelAttributions(records) => print_model_attributions(records),
        Output::CompatibleModels {
            device,
            language,
            task,
            models,
        } => print_compatible_models(device, language.as_deref(), task, models),
        Output::ModelArtifact(artifact) => {
            println!("Model variant: {}", artifact.variant_id);
            println!("Path: {}", artifact.path.display());
            println!("Bytes: {}", artifact.artifact_bytes);
            println!("SHA-256: {}", artifact.sha256);
            match artifact.reused_existing {
                Some(true) => println!("Reused verified existing artifact."),
                Some(false) => println!("Downloaded and verified artifact."),
                None => println!("Resolved and verified through the model hub cache."),
            }
        }
        Output::Project(project) => {
            println!("Created project: {}", project.name);
            println!("ID: {}", project.id.as_str());
            println!("Path: {}", project.path.display());
        }
        Output::Projects(projects) => {
            if projects.is_empty() {
                println!("No Rust projects found.");
            }
            for project in projects {
                println!(
                    "{} | {} | {} sources | {}",
                    project.name,
                    project.state,
                    project.source_count,
                    project.path.display()
                );
            }
        }
        Output::Workspace(snapshot) => {
            println!("{} | {}", snapshot.project.name, snapshot.project.state);
            println!("Sources: {}", snapshot.sources.len());
            println!("Next action: {:?}", snapshot.next_action);
            if let Some(run) = snapshot.latest_run {
                println!("Latest run: {} | {}", run.id.as_str(), run.state);
            }
            if let Some(revision) = snapshot.latest_revision {
                println!(
                    "Latest revision: {} | {} | {}",
                    revision.id.as_str(),
                    revision.status,
                    revision.name
                );
            }
            println!(
                "Open review items: {}",
                snapshot.unresolved_review_items.len()
            );
            println!("Doubtful segments: {}", snapshot.doubtful_segments);
            println!("Low-confidence words: {}", snapshot.low_confidence_words);
            println!("Recent exports: {}", snapshot.recent_exports.len());
        }
        Output::LegacyImport(summary) => {
            println!("Imported project: {}", summary.project.name);
            println!("Path: {}", summary.project.path.display());
            println!("Audio sources copied: {}", summary.imported_sources);
            println!("Run summaries imported: {}", summary.imported_runs);
            println!(
                "Chunk diagnostics imported: {}",
                summary.imported_chunk_diagnostics
            );
            println!(
                "Engine transcript segments imported: {}",
                summary.imported_engine_segments
            );
            println!(
                "Transcript revisions imported: {}",
                summary.imported_revisions
            );
            println!("Export records imported: {}", summary.imported_exports);
            println!("Legacy files archived: {}", summary.archived_legacy_files);
            if !summary.missing_sources.is_empty() {
                println!("Missing source files: {}", summary.missing_sources.len());
            }
            if !summary.unimported_revisions.is_empty() {
                println!(
                    "Revisions retained only in the legacy archive: {}",
                    summary.unimported_revisions.len()
                );
            }
            if !summary.unimported_exports.is_empty() {
                println!(
                    "Exports retained only in the legacy archive: {}",
                    summary.unimported_exports.len()
                );
            }
            if !summary.unimported_runs.is_empty() {
                println!(
                    "Runs retained only in the legacy archive: {}",
                    summary.unimported_runs.len()
                );
            }
            if !summary.unimported_chunk_diagnostics.is_empty() {
                println!(
                    "Chunk diagnostics retained only in the legacy archive: {}",
                    summary.unimported_chunk_diagnostics.len()
                );
            }
        }
        Output::Source(source) => {
            println!("Added source: {}", source.original_name);
            println!("Stored path: {}", source.path);
            println!("SHA-256: {}", source.digest);
            println!("Size: {} bytes", source.size_bytes);
            println!("Copied into project: {}", source.copied);
        }
        Output::RelinkedSource(source) => {
            println!("Relinked source: {}", source.original_name);
            println!("Stored path: {}", source.path);
            println!("SHA-256: {}", source.digest);
            println!("Copied into project: {}", source.copied);
        }
        Output::Plan(plan) => {
            println!("Source: {} ({})", plan.source_name, plan.source_id);
            println!("Duration: {:.2} seconds", plan.duration_seconds);
            if let Some(ratio) = plan.speech_ratio {
                println!("Speech coverage: {:.1}%", ratio * 100.0);
            } else {
                println!("Speech coverage: not analyzed");
            }
            println!("Chunks: {}", plan.chunks.len());
            for chunk in plan.chunks {
                println!(
                    "{:>3} | core {:.2}-{:.2}s | audio {:.2}-{:.2}s",
                    chunk.ordinal,
                    chunk.core_start_seconds,
                    chunk.core_end_seconds,
                    chunk.audio_start_seconds,
                    chunk.audio_end_seconds,
                );
            }
        }
        Output::Run(summary) => {
            println!("Run: {}", summary.run.id.as_str());
            println!("State: {}", summary.run.state);
            println!("Chunks: {}", summary.run.chunks_done);
            println!("Segments: {}", summary.segment_count);
            println!("Cache reused: {}", summary.run.cache_reused);
            if let Some(revision_id) = summary.run.output_revision_id {
                println!("Engine revision: {}", revision_id.as_str());
            }
            if let Some(device) = summary.run.actual_device_json {
                println!("Device: {device}");
            }
            println!("Elapsed: {} ms", summary.run.elapsed_ms.unwrap_or_default());
        }
        Output::Runs(runs) => {
            if runs.is_empty() {
                println!("No runs recorded for this project.");
            }
            for run in runs {
                println!(
                    "{} | {} | model {} | {}/{} chunks | reused {} | {} ms",
                    run.id.as_str(),
                    run.state,
                    run.model_id.as_deref().unwrap_or("unknown"),
                    run.chunks_done,
                    run.chunks_total,
                    run.cache_reused,
                    run.elapsed_ms.unwrap_or_default()
                );
            }
        }
        Output::RunDetail(detail) => {
            println!("Run: {} | {}", detail.run.id.as_str(), detail.run.state);
            println!(
                "Model: {} | profile: {} | chunks: {}/{} | failed: {} | cache reused: {}",
                detail.run.model_id.as_deref().unwrap_or("unknown"),
                detail.run.profile.as_deref().unwrap_or("default"),
                detail.run.chunks_done,
                detail.run.chunks_total,
                detail.run.chunks_failed,
                detail.run.cache_reused,
            );
            for chunk in detail.chunks {
                println!(
                    "chunk {:>3} | {} | {:.2}-{:.2}s | {} ms | RTF {} | {} segments / {} words | retries {}{}",
                    chunk.ordinal,
                    chunk.state,
                    chunk.start_ms as f64 / 1000.0,
                    chunk.end_ms as f64 / 1000.0,
                    chunk
                        .elapsed_ms
                        .map_or_else(|| "?".to_owned(), |value| value.to_string()),
                    chunk
                        .realtime_factor
                        .map_or_else(|| "?".to_owned(), |value| format!("{value:.2}")),
                    chunk
                        .segment_count
                        .map_or_else(|| "?".to_owned(), |value| value.to_string()),
                    chunk
                        .word_count
                        .map_or_else(|| "?".to_owned(), |value| value.to_string()),
                    chunk.retry_count,
                    chunk
                        .error
                        .map_or_else(String::new, |error| format!(" | {error}")),
                );
            }
        }
        Output::Revisions(revisions) => {
            if revisions.is_empty() {
                println!("No transcript revisions recorded for this project.");
            }
            for revision in revisions {
                println!(
                    "{} | {} | {}",
                    revision.id.as_str(),
                    revision.status,
                    revision.name
                );
            }
        }
        Output::Transcript(snapshot) => {
            println!(
                "Revision: {} | {} | {}",
                snapshot.revision.id.as_str(),
                snapshot.revision.status,
                snapshot.revision.name
            );
            for segment in snapshot.segments {
                println!(
                    "{} [{:.3}-{:.3}] {}",
                    segment.id.as_str(),
                    segment.start_seconds,
                    segment.end_seconds,
                    segment.text
                );
            }
        }
        Output::RevisionDiff(diff) => {
            println!(
                "Revision diff: {} → {} | +{} -{} edited {}",
                diff.base_revision_id,
                diff.target_revision_id,
                diff.added,
                diff.removed,
                diff.edited
            );
            for change in diff.changes {
                println!(
                    "{:>7} | {} | timing: {} | word alignment: {} | metadata: {} | {} → {}",
                    format!("{:?}", change.kind).to_lowercase(),
                    change.segment_id,
                    change.timing_changed,
                    change.word_alignment_changed,
                    change.metadata_changed,
                    change.before_text.as_deref().unwrap_or("<absent>"),
                    change.after_text.as_deref().unwrap_or("<absent>"),
                );
            }
        }
        Output::Revision(revision_id) => {
            println!("Revision: {}", revision_id.as_str());
        }
        Output::RevisionEdit(segment_id) => match segment_id {
            Some(segment_id) => println!("Edited segment: {}", segment_id.as_str()),
            None => println!("No text edit is available."),
        },
        Output::RevisionEditHistory(history) => println!(
            "Undo available: {}; redo available: {}",
            history.can_undo, history.can_redo
        ),
        Output::Segment(segment_id) => {
            println!("Segment: {}", segment_id.as_str());
        }
        Output::ReviewItemId(item_id) => {
            println!("Review item: {item_id}");
        }
        Output::ReviewItems(items) => {
            if items.is_empty() {
                println!("No review notes or flags for this revision.");
            }
            for item in items {
                println!(
                    "{} | {} | segment {} | {} | {}",
                    item.id,
                    if item.resolved { "resolved" } else { "open" },
                    item.segment_id.as_str(),
                    item.kind,
                    item.body,
                );
            }
        }
        Output::Export(summary) => {
            println!("Export: {}", summary.export.id.as_str());
            println!("Revision: {}", summary.export.revision_id.as_str());
            println!("Segments: {}", summary.segment_count);
            for path in summary.files {
                println!("File: {}", path.display());
            }
        }
        Output::Exports(exports) => {
            if exports.is_empty() {
                println!("No exports recorded for this project.");
            }
            for export in exports {
                println!(
                    "{} | {} | revision {} | {} files",
                    export.id.as_str(),
                    export.state,
                    export.revision_id.as_str(),
                    export.files.len()
                );
            }
        }
        Output::Profiles(profiles) => {
            for profile in profiles {
                println!("{:<14} {}", profile.name, profile.description);
            }
        }
        Output::EffectiveConfig(config) => {
            println!("Configuration is valid.");
            println!("Runtime: {:?}", config.model.runtime);
            println!(
                "Model: {}",
                config.model.model_id.as_deref().unwrap_or("automatic")
            );
            if config.model.runtime == Runtime::Http {
                println!("ASR endpoint: {}", config.model.base_url);
                println!("API key environment variable: {}", config.model.api_key_env);
                println!(
                    "Request timeout: {} seconds",
                    config.model.request_timeout_seconds
                );
                println!("Response format: {:?}", config.model.response_format);
            }
            println!("Device: {:?}", config.model.device);
            match config.model.max_vram_gb {
                Some(budget) => println!("VRAM budget: {budget:.1} GB"),
                None => println!("VRAM budget: automatic"),
            }
            println!("Chunk target: {} seconds", config.chunking.target_seconds);
            println!("Maximum chunk: {} seconds", config.chunking.max_seconds);
        }
        Output::RemoteModels(models) => {
            if models.is_empty() {
                println!("The server returned no model IDs.");
            } else {
                println!("Remote ASR models:");
                for model in models {
                    println!("  {model}");
                }
            }
        }
        Output::Evaluation { character, word } => println!(
            "CER {:.2}% (S {} D {} I {}; ref {} chars, hyp {}) | WER {:.2}% (S {} D {} I {}; ref {} words, hyp {})",
            character.cer * 100.0,
            character.substitutions,
            character.deletions,
            character.insertions,
            character.reference_chars,
            character.hypothesis_chars,
            word.wer * 100.0,
            word.substitutions,
            word.deletions,
            word.insertions,
            word.reference_words,
            word.hypothesis_words,
        ),
        Output::EvalCorpus(corpus) => {
            for item in &corpus.items {
                let notes = if item.notes.is_empty() {
                    String::new()
                } else {
                    format!(" · {}", item.notes)
                };
                println!(
                    "{} [{} · {:.0}s{}]: CER {:.2}% | WER {:.2}% | char S {} D {} I {} | word S {} D {} I {}",
                    item.item,
                    item.language,
                    item.seconds,
                    notes,
                    item.score.cer * 100.0,
                    item.word_score.wer * 100.0,
                    item.score.substitutions,
                    item.score.deletions,
                    item.score.insertions,
                    item.word_score.substitutions,
                    item.word_score.deletions,
                    item.word_score.insertions,
                );
            }
            if corpus.language_scores.len() > 1 {
                for language in &corpus.language_scores {
                    println!(
                        "{}: reference-weighted CER {:.2}% and WER {:.2}% over {} item(s)",
                        language.language,
                        language.mean_cer * 100.0,
                        language.mean_wer * 100.0,
                        language.items,
                    );
                }
            }
            println!(
                "Combined corpus {}: reference-weighted CER {:.2}% and WER {:.2}% over {} item(s)",
                corpus.name,
                corpus.mean_cer * 100.0,
                corpus.mean_wer * 100.0,
                corpus.items.len(),
            );
            for item in corpus.skipped_items {
                println!("Skipped {item}: no hypothesis file was found.");
            }
        }
        Output::EvalRun(report) => {
            println!("Evaluation project: {}", report.project_path.display());
            println!("Model: {} via {}", report.model_id, report.backend);
            if let Some(profile) = &report.profile {
                println!("Profile: {profile}");
            }
            println!("Raw hypotheses: {}", report.output_dir.display());
            for item in report.items {
                println!(
                    "{} | run {} | revision {} | {} segments | {} ms | {}",
                    item.item,
                    item.run_id,
                    item.revision_id,
                    item.segment_count,
                    item.elapsed_ms.unwrap_or_default(),
                    item.transcript_path.display(),
                );
            }
        }
    }
}

fn print_doctor(report: DoctorReport) {
    println!(
        "Platform: {} {}",
        report.operating_system, report.architecture
    );
    println!("CPU inference: available");
    if report.devices.is_empty() {
        println!("GPU devices: none reported");
    } else {
        for device in report.devices {
            println!(
                "GPU/device: {} | {:?} | {:?} | {} | VRAM total/free: {}/{}",
                device.name,
                device.api,
                device.kind,
                device.driver,
                format_memory(device.total_memory_bytes),
                format_memory(device.free_memory_bytes),
            );
        }
    }
    if let Some(error) = report.device_probe_error {
        println!("Device probe: {error}");
    }
}

fn format_memory(bytes: Option<u64>) -> String {
    bytes.map_or_else(
        || "unknown".to_owned(),
        |bytes| format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
    )
}

fn print_models(report: ModelCatalogReport) {
    println!("Engine: {}", report.engine);
    println!("Runtimes:");
    for runtime in &report.runtimes {
        println!(
            "  {} | formats: {:?} | devices: {} | build: {} | hardware qualified: {}",
            runtime.adapter.as_str(),
            runtime.accepted_formats,
            runtime.compute_apis.join(", "),
            if runtime.build_enabled {
                "enabled"
            } else {
                "disabled"
            },
            if runtime.hardware_qualified {
                "yes"
            } else {
                "no"
            },
        );
    }
    for model in report.variants {
        println!(
            "{:<38} {:<14} quant: {:<8} {:>12} bytes  {} {:?}  languages: {}  word timing: {}  {:?}  VRAM measurements: {}",
            model.id,
            model.family,
            model.quantization.as_deref().unwrap_or("default"),
            model.artifact_bytes,
            model.adapter.as_str(),
            model.artifact_format,
            model.language_tags.join(", "),
            if model.word_timing { "yes" } else { "no" },
            model.qualification,
            model.memory_measurements.len(),
        );
        println!("  Fetch: lecturetron models fetch {}", model.id);
    }
}

fn model_attribution_records() -> Vec<ModelAttributionRecord> {
    model_catalog()
        .variants
        .into_iter()
        .map(|variant| ModelAttributionRecord {
            id: variant.id,
            family: variant.family,
            maker: variant.maker,
            declared_license: variant.license,
            repository: variant.repository,
            source_revision: variant.source_revision,
            source_sha256: variant.source_sha256,
            file_name: variant.file_name,
        })
        .collect()
}

fn print_model_attributions(records: Vec<ModelAttributionRecord>) {
    println!("Model attribution records:");
    for record in records {
        let license = record
            .declared_license
            .as_deref()
            .unwrap_or("UNKNOWN — VERIFY BEFORE DISTRIBUTION");
        let revision = record.source_revision.as_deref().unwrap_or("unpinned");
        let digest = record.source_sha256.as_deref().unwrap_or("unavailable");
        println!(
            "{} | {} | {} | license: {} | {}/{} | revision: {} | sha256: {}",
            record.id,
            record.family,
            record.maker,
            license,
            record.repository,
            record.file_name,
            revision,
            digest,
        );
    }
}

fn print_compatible_models(
    device: ModelDeviceArg,
    language: Option<&str>,
    task: ModelTaskArg,
    models: Vec<ModelVariant>,
) {
    println!(
        "Compatible models for {device:?}, language {}, and task {task:?}:",
        language.unwrap_or("auto"),
    );
    if models.is_empty() {
        println!("No catalog variants are available for this device in the current build.");
        return;
    }
    for model in models {
        println!(
            "{} | {} | {} | {:?} | {} bytes | languages: {} | word timing: {} | translation: {}",
            model.id,
            model.adapter.as_str(),
            model.family,
            model.artifact_format,
            model.artifact_bytes,
            model.language_tags.join(", "),
            if model.word_timing { "yes" } else { "no" },
            match model.supports_translation {
                Some(true) => "yes",
                Some(false) => "no",
                None => "runtime-determined",
            },
        );
        println!("  Fetch: lecturetron models fetch {}", model.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_transcribe_help_identifies_model_as_an_artifact_path() {
        use clap::CommandFactory;

        let mut command = Cli::command();
        let project = command
            .get_subcommands_mut()
            .find(|subcommand| subcommand.get_name() == "project")
            .expect("project command exists");
        let transcribe = project
            .get_subcommands_mut()
            .find(|subcommand| subcommand.get_name() == "transcribe")
            .expect("transcribe command exists");
        let help = transcribe.render_help().to_string();

        assert!(help.contains("[MODEL_PATH]"));
        assert!(help.contains("Path to a local model artifact"));
    }

    #[test]
    fn http_eval_skips_local_artifact_validation() {
        let missing = std::path::Path::new("tmp/no-such-remote-model-artifact");

        assert!(validate_eval_model_path(missing, AsrBackend::Http).is_ok());
        assert!(validate_eval_model_path(missing, AsrBackend::Wavo).is_err());
        assert_eq!(
            resolve_eval_model_path(None, AsrBackend::Http, "served-whisper")
                .expect("HTTP evaluation uses a synthetic non-file path"),
            std::path::PathBuf::from("served-whisper")
        );
        assert!(matches!(
            resolve_eval_model_path(None, AsrBackend::Wavo, "local-whisper"),
            Err(CliError::EvaluationModelPathRequired)
        ));
    }

    #[test]
    fn eval_language_mismatch_fails_before_creating_output_or_state() {
        let root = tempfile::tempdir().expect("temporary root");
        let audio = root.path().join("audio.wav");
        let reference = root.path().join("reference.txt");
        let manifest = root.path().join("manifest.toml");
        let model_path = root.path().join("parakeet.gguf");
        let output_dir = root.path().join("hypotheses");
        let state_dir = root.path().join("state");
        std::fs::write(&audio, b"audio placeholder").expect("audio fixture exists");
        std::fs::write(&reference, "سلام").expect("reference fixture exists");
        std::fs::write(&model_path, b"GGUFfixture").expect("GGUF fixture exists");
        std::fs::write(
            &manifest,
            "name = \"Persian evaluation\"\n\n[[item]]\nid = \"one\"\naudio = \"audio.wav\"\nreference = \"reference.txt\"\nlanguage = \"fa\"\nseconds = 1.0\n",
        )
        .expect("manifest writes");

        let result = run_eval_corpus(EvalRunRequest {
            manifest_path: &manifest,
            model_id: "parakeet-v2",
            model_path: Some(&model_path),
            backend: AsrBackend::Wavo,
            http_base_url: "http://127.0.0.1:8080/v1",
            http_api_key_env: "",
            http_timeout_seconds: 10,
            http_response_format: ResponseFormat::Json,
            output_dir: &output_dir,
            state_dir: &state_dir,
            profile: None,
            device: DevicePreference::Cpu,
        });

        assert!(result.is_err());
        assert!(!output_dir.exists());
        assert!(!state_dir.exists());
    }

    #[test]
    fn http_eval_runs_against_the_configured_server_without_local_weights() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::time::Duration;

        let root = tempfile::tempdir().expect("temporary root");
        let audio_path = root.path().join("audio.wav");
        let mut audio = hound::WavWriter::create(
            &audio_path,
            hound::WavSpec {
                channels: 1,
                sample_rate: 16_000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )
        .expect("WAV writer opens");
        for index in 0..192_000 {
            let phase = std::f32::consts::TAU * 220.0 * index as f32 / 16_000.0;
            audio
                .write_sample((phase.sin() * 12_000.0) as i16)
                .expect("sample writes");
        }
        audio.finalize().expect("WAV finalizes");
        std::fs::write(root.path().join("reference.txt"), "remote lecture\n")
            .expect("reference writes");
        let manifest = root.path().join("manifest.toml");
        std::fs::write(
            &manifest,
            "name = \"http cli smoke\"\n\n[[item]]\nid = \"one\"\naudio = \"audio.wav\"\nreference = \"reference.txt\"\nlanguage = \"en\"\nseconds = 12.0\n",
        )
        .expect("manifest writes");

        let listener = TcpListener::bind("127.0.0.1:0").expect("mock ASR server binds");
        let address = listener.local_addr().expect("mock ASR server address");
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("evaluation request arrives");
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .expect("read timeout applies");
            let mut request = Vec::new();
            let mut buffer = [0_u8; 8192];
            let (header_end, total) = loop {
                let count = stream.read(&mut buffer).expect("request bytes read");
                assert_ne!(count, 0, "request ends before complete headers");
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
                        .expect("multipart request has content length");
                    break (header_end, header_end + 4 + content_len);
                }
            };
            while request.len() < total {
                let count = stream.read(&mut buffer).expect("multipart bytes read");
                assert_ne!(count, 0, "request ends before complete body");
                request.extend_from_slice(&buffer[..count]);
            }
            let request_text = String::from_utf8_lossy(&request[..total]);
            assert!(request_text.starts_with("POST /v1/audio/transcriptions "));
            assert!(request_text.contains("name=\"model\"\r\n\r\ngpt-transcribe"));
            assert!(request_text.contains("name=\"response_format\"\r\n\r\njson"));
            assert!(header_end > 0);
            let payload = br#"{"text":"remote lecture","language":"en"}"#;
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                payload.len()
            )
            .expect("response headers write");
            stream.write_all(payload).expect("response body writes");
        });

        let report = run_eval_corpus(EvalRunRequest {
            manifest_path: &manifest,
            model_id: "gpt-transcribe",
            model_path: None,
            backend: AsrBackend::Http,
            http_base_url: &format!("http://{address}/v1"),
            http_api_key_env: "",
            http_timeout_seconds: 10,
            http_response_format: ResponseFormat::Json,
            output_dir: &root.path().join("hypotheses"),
            state_dir: &root.path().join("eval-state"),
            profile: None,
            device: DevicePreference::Auto,
        })
        .expect("HTTP evaluation finishes without local model weights");
        server.join().expect("mock server completes");

        assert_eq!(report.items.len(), 1);
        assert_eq!(
            std::fs::read_to_string(&report.items[0].transcript_path)
                .expect("transcript output exists"),
            "remote lecture"
        );
        let saved = project_effective_config(&report.project_path, None)
            .expect("evaluation project saved HTTP settings");
        assert_eq!(saved.model.base_url, format!("http://{address}/v1"));
        assert_eq!(saved.model.response_format, ResponseFormat::Json);
    }

    #[test]
    fn parses_eval_score_paths() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "eval",
            "score",
            "--reference",
            "ref.txt",
            "--hypothesis",
            "hyp.txt",
        ])
        .expect("evaluation score command is valid");

        assert!(matches!(
            cli.command,
            Command::Eval {
                command: EvalCommand::Score { reference, hypothesis }
            } if reference == std::path::Path::new("ref.txt")
                && hypothesis == std::path::Path::new("hyp.txt")
        ));
    }

    #[test]
    fn parses_eval_corpus_paths_and_optional_item() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "eval",
            "corpus",
            "--manifest",
            "eval/manifest.toml",
            "--hypothesis-dir",
            "out",
            "--item",
            "lecture-01",
        ])
        .expect("evaluation corpus command is valid");

        assert!(matches!(
            cli.command,
            Command::Eval {
                command: EvalCommand::Corpus {
                    manifest,
                    hypothesis_dir,
                    item: Some(item),
                }
            } if manifest == std::path::Path::new("eval/manifest.toml")
                && hypothesis_dir == std::path::Path::new("out")
                && item == "lecture-01"
        ));
    }

    #[test]
    fn parses_eval_transcribe_model_and_backend_selection() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "eval",
            "transcribe",
            "--manifest",
            "eval/manifest.toml",
            "--model-id",
            "whisper-cpp-small-q5_1",
            "--model-path",
            "models/small.bin",
            "--backend",
            "whisper-cpp",
            "--vulkan",
            "--output-dir",
            "out/whisper-vulkan",
            "--state-dir",
            "out/state",
        ])
        .expect("evaluation transcription command is valid");

        assert!(matches!(
            cli.command,
            Command::Eval {
                command: EvalCommand::Transcribe {
                    model_id,
                    backend: BackendArg::WhisperCpp,
                    vulkan: true,
                    output_dir,
                    state_dir,
                    ..
                }
            } if model_id == "whisper-cpp-small-q5_1"
                && output_dir == std::path::Path::new("out/whisper-vulkan")
                && state_dir == std::path::Path::new("out/state")
        ));
    }

    #[test]
    fn eval_device_flags_reject_ambiguous_compute_requests() {
        let base = [
            "lecturetron",
            "eval",
            "transcribe",
            "--manifest",
            "eval/manifest.toml",
            "--model-id",
            "whisper-model",
        ];
        for args in [
            vec!["--cpu", "--vulkan"],
            vec!["--cpu", "--cuda-device", "0"],
            vec!["--vulkan", "--cuda-device", "0"],
            vec!["--vulkan-adapter", "AMD Radeon"],
        ] {
            let mut command = base.to_vec();
            command.extend(args.iter().copied());
            assert!(
                Cli::try_parse_from(command).is_err(),
                "accepted conflicting or incomplete device flags: {args:?}"
            );
        }
    }

    #[test]
    fn parses_http_eval_without_local_weights_and_with_server_settings() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "eval",
            "transcribe",
            "--manifest",
            "eval/manifest.toml",
            "--model-id",
            "gpt-transcribe",
            "--backend",
            "http",
            "--http-base-url",
            "http://127.0.0.1:9000/v1",
            "--http-api-key-env",
            "MY_ASR_TOKEN",
            "--http-timeout-seconds",
            "120",
            "--http-response-format",
            "json",
        ])
        .expect("HTTP evaluation does not need local weights");

        assert!(matches!(
            cli.command,
            Command::Eval {
                command: EvalCommand::Transcribe {
                    model_path: None,
                    backend: BackendArg::Http,
                    http_base_url,
                    http_api_key_env,
                    http_timeout_seconds: 120,
                    http_response_format: ResponseFormatArg::Json,
                    ..
                }
            } if http_base_url == "http://127.0.0.1:9000/v1"
                && http_api_key_env == "MY_ASR_TOKEN"
        ));
    }

    #[test]
    fn parses_transcribe_cpp_backend_selection() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "eval",
            "transcribe",
            "--manifest",
            "eval/manifest.toml",
            "--model-id",
            "transcribe-qwen3-asr-0.6b-q8_0",
            "--model-path",
            "models/qwen.gguf",
            "--backend",
            "transcribe-cpp",
            "--output-dir",
            "out/transcribe-cpp",
            "--state-dir",
            "out/state",
        ])
        .expect("transcribe.cpp evaluation command is valid");

        assert!(matches!(
            cli.command,
            Command::Eval {
                command: EvalCommand::Transcribe {
                    model_id,
                    backend: BackendArg::TranscribeCpp,
                    ..
                }
            } if model_id == "transcribe-qwen3-asr-0.6b-q8_0"
        ));
    }

    #[test]
    fn parses_profile_and_json_commands() {
        let cli = Cli::try_parse_from(["lecturetron", "--json", "profiles"])
            .expect("profile command is valid");

        assert!(cli.json);
        assert!(matches!(cli.command, Command::Profiles));
    }

    #[test]
    fn interrupt_handler_requests_cooperative_cancellation() {
        let control = RunControl::default();
        let handler = cancel_handler(control.clone());

        handler();

        assert!(control.is_cancelled());
    }

    #[test]
    fn parses_profile_validation() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "config",
            "validate",
            "--profile",
            "tiny-vram",
        ])
        .expect("config command is valid");

        assert!(matches!(
            cli.command,
            Command::Config {
                command: ConfigCommand::Validate { profile: Some(name) }
            } if name == "tiny-vram"
        ));
    }

    #[test]
    fn parses_project_creation_with_a_selected_root() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "new",
            "Lecture week 3",
            "--projects-dir",
            "test-projects",
        ])
        .expect("project command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::New { name, projects_dir }
            } if name == "Lecture week 3"
                && projects_dir == std::path::Path::new("test-projects")
        ));
    }

    #[test]
    fn parses_project_workspace_snapshot() {
        let cli =
            Cli::try_parse_from(["lecturetron", "project", "workspace", "projects/project-1"])
                .expect("workspace command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::Workspace { project }
            } if project == std::path::Path::new("projects/project-1")
        ));
    }

    #[test]
    fn parses_project_config_resolution_and_save_commands() {
        let resolved = Cli::try_parse_from([
            "lecturetron",
            "project",
            "config",
            "projects/project-1",
            "--profile",
            "noisy",
        ])
        .expect("project config command is valid");
        assert!(matches!(
            resolved.command,
            Command::Project {
                command: ProjectCommand::Config {
                    project,
                    profile: Some(profile),
                }
            } if project == std::path::Path::new("projects/project-1") && profile == "noisy"
        ));

        let saved = Cli::try_parse_from([
            "lecturetron",
            "project",
            "set-config",
            "projects/project-1",
            "settings.json",
        ])
        .expect("project config save command is valid");
        assert!(matches!(
            saved.command,
            Command::Project {
                command: ProjectCommand::SetConfig {
                    project,
                    config_file,
                }
            } if project == std::path::Path::new("projects/project-1")
                && config_file == std::path::Path::new("settings.json")
        ));

        let remote = Cli::try_parse_from([
            "lecturetron",
            "project",
            "http-asr",
            "projects/project-1",
            "--base-url",
            "http://127.0.0.1:9000/v1",
            "--model-id",
            "whisper-large-v3",
            "--timeout-seconds",
            "900",
            "--response-format",
            "json",
        ])
        .expect("HTTP ASR setup command is valid");
        assert!(matches!(
            remote.command,
            Command::Project {
                command: ProjectCommand::HttpAsr {
                    base_url,
                    model_id,
                    timeout_seconds: 900,
                    response_format: ResponseFormatArg::Json,
                    ..
                }
            } if base_url == "http://127.0.0.1:9000/v1" && model_id == "whisper-large-v3"
        ));

        let remote_models = Cli::try_parse_from([
            "lecturetron",
            "project",
            "http-models",
            "--base-url",
            "http://127.0.0.1:9000/v1",
            "--api-key-env",
            "LOCAL_ASR_TOKEN",
            "--timeout-seconds",
            "9",
        ])
        .expect("remote model discovery command is valid");
        assert!(matches!(
            remote_models.command,
            Command::Project {
                command: ProjectCommand::HttpModels {
                    base_url,
                    api_key_env,
                    timeout_seconds: 9,
                }
            } if base_url == "http://127.0.0.1:9000/v1" && api_key_env == "LOCAL_ASR_TOKEN"
        ));
    }

    #[test]
    fn parses_python_project_import() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "import-python",
            "legacy-project",
            "--projects-dir",
            "rust-projects",
        ])
        .expect("legacy import command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::ImportPython { source, projects_dir }
            } if source == std::path::Path::new("legacy-project")
                && projects_dir == std::path::Path::new("rust-projects")
        ));
    }

    #[test]
    fn parses_audio_import_as_a_project_command() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "add-audio",
            "projects/project-1",
            "lecture.wav",
            "--reference",
        ])
        .expect("audio import command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::AddAudio {
                    reference: true,
                    ..
                }
            }
        ));
    }

    #[test]
    fn parses_source_relink_as_a_project_command() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "relink-source",
            "projects/project-1",
            "source-1",
            "restored.wav",
        ])
        .expect("source relink command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::RelinkSource {
                    project,
                    source_id,
                    audio,
                }
            } if project == std::path::Path::new("projects/project-1")
                && source_id == "source-1"
                && audio == std::path::Path::new("restored.wav")
        ));
    }

    #[test]
    fn parses_source_plan_with_optional_source_and_profile() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "plan",
            "projects/project-1",
            "--source-id",
            "source-1",
            "--profile",
            "noisy",
        ])
        .expect("plan command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::Plan {
                    project,
                    source_id: Some(source),
                    profile: Some(profile),
                }
            } if project == std::path::Path::new("projects/project-1")
                && source == "source-1"
                && profile == "noisy"
        ));
    }

    #[test]
    fn parses_revision_comparison() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "compare-revisions",
            "projects/project-1",
            "engine-revision",
            "draft-revision",
        ])
        .expect("revision comparison command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::CompareRevisions {
                    project,
                    base_revision_id,
                    target_revision_id,
                }
            } if project == std::path::Path::new("projects/project-1")
                && base_revision_id == "engine-revision"
                && target_revision_id == "draft-revision"
        ));
    }

    #[test]
    fn parses_revision_segment_split_and_review_commands() {
        let split = Cli::try_parse_from([
            "lecturetron",
            "project",
            "split-segment",
            "projects/project-1",
            "draft-1",
            "segment-1",
            "12.5",
            "left words",
            "right words",
        ])
        .expect("split command is valid");
        assert!(matches!(
            split.command,
            Command::Project {
                command: ProjectCommand::SplitSegment {
                    segment_id,
                    at_seconds,
                    ..
                }
            } if segment_id == "segment-1" && (at_seconds - 12.5).abs() < f64::EPSILON
        ));

        let resolve = Cli::try_parse_from([
            "lecturetron",
            "project",
            "resolve-review-item",
            "projects/project-1",
            "review-1",
            "--resolved",
            "false",
        ])
        .expect("review resolution command is valid");
        assert!(matches!(
            resolve.command,
            Command::Project {
                command: ProjectCommand::ResolveReviewItem {
                    item_id,
                    resolved: false,
                    ..
                }
            } if item_id == "review-1"
        ));
    }

    #[test]
    fn parses_persisted_revision_edit_history_commands() {
        for (command, expected) in [
            ("undo-edit", "undo"),
            ("redo-edit", "redo"),
            ("edit-history", "history"),
        ] {
            let cli = Cli::try_parse_from([
                "lecturetron",
                "project",
                command,
                "projects/project-1",
                "draft-1",
            ])
            .expect("revision history command is valid");
            match (expected, cli.command) {
                (
                    "undo",
                    Command::Project {
                        command: ProjectCommand::UndoEdit { revision_id, .. },
                    },
                )
                | (
                    "redo",
                    Command::Project {
                        command: ProjectCommand::RedoEdit { revision_id, .. },
                    },
                )
                | (
                    "history",
                    Command::Project {
                        command: ProjectCommand::EditHistory { revision_id, .. },
                    },
                ) => assert_eq!(revision_id, "draft-1"),
                _ => panic!("wrong command parsed for {expected}"),
            }
        }
    }

    #[test]
    fn parses_wav_transcription_with_source_and_profile_selection() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "transcribe",
            "projects/project-1",
            "models/whisper-tiny.gguf",
            "--source-id",
            "source-1",
            "--backend",
            "whisper-cpp",
            "--profile",
            "lecture",
            "--start-ms",
            "12500",
            "--end-ms",
            "42000",
            "--cpu",
        ])
        .expect("transcription command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::Transcribe {
                    source_id: Some(source),
                    backend: BackendArg::WhisperCpp,
                    profile: Some(profile),
                    start_ms: Some(start_ms),
                    end_ms: Some(end_ms),
                    cpu: true,
                    ..
                }
            } if source == "source-1" && profile == "lecture" && start_ms == 12_500 && end_ms == 42_000
        ));
    }

    #[test]
    fn parses_http_transcription_without_a_local_artifact() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "transcribe",
            "projects/project-1",
            "--backend",
            "http",
        ])
        .expect("HTTP transcription does not require a local model file");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::Transcribe {
                    model: None,
                    backend: BackendArg::Http,
                    ..
                }
            }
        ));
    }

    #[test]
    fn rejects_range_transcription_when_only_one_boundary_is_set() {
        let result = Cli::try_parse_from([
            "lecturetron",
            "project",
            "transcribe",
            "projects/project-1",
            "models/whisper-tiny.gguf",
            "--start-ms",
            "1000",
        ]);

        assert!(result.is_err());
    }

    #[test]
    fn parses_run_resume_command() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "resume",
            "projects/project-1",
            "run-1",
            "models/whisper-tiny.gguf",
            "--cpu",
        ])
        .expect("resume command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::Resume {
                    run_id,
                    cpu: true,
                    ..
                }
            } if run_id == "run-1"
        ));
    }

    #[test]
    fn parses_run_resume_without_a_model_override() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "resume",
            "projects/project-1",
            "run-1",
        ])
        .expect("resume can use the persisted artifact path");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::Resume {
                    run_id,
                    model: None,
                    backend: None,
                    ..
                }
            } if run_id == "run-1"
        ));
    }

    #[test]
    fn resume_preserves_transcribe_cpp_backend() {
        assert!(matches!(
            saved_run_backend(Some("transcribe.cpp")),
            Some(BackendArg::TranscribeCpp)
        ));
        assert_eq!(saved_run_backend(Some("unknown")), None);
    }

    #[test]
    fn remote_resume_uses_saved_backend_without_a_local_artifact() {
        assert_eq!(
            resume_backend(Some("http-asr"), Some(BackendArg::Wavo)),
            BackendArg::Http
        );
        assert_eq!(
            resume_model_path(None, None, BackendArg::Http),
            Some(std::path::PathBuf::new())
        );
        assert_eq!(resume_model_path(None, None, BackendArg::Wavo), None);
    }

    #[test]
    fn local_resume_uses_the_saved_artifact_before_a_legacy_backend_choice() {
        assert_eq!(
            resume_backend(Some("wavo"), Some(BackendArg::Http)),
            BackendArg::Wavo
        );
        assert_eq!(
            resume_model_path(None, Some("models/saved.gguf"), BackendArg::Wavo),
            Some(std::path::PathBuf::from("models/saved.gguf"))
        );
    }

    #[test]
    fn resume_uses_the_last_reported_compute_api_when_no_override_is_given() {
        assert_eq!(
            saved_run_device_preference(Some("{\"api\":\"cpu\"}")),
            Some(DevicePreference::Cpu)
        );
        assert_eq!(
            saved_run_device_preference(Some("{\"api\":\"vulkan\",\"adapter_id\":\"amd-0\"}")),
            Some(DevicePreference::Vulkan {
                adapter_id: Some("amd-0".to_owned())
            })
        );
        assert_eq!(saved_run_device_preference(Some("invalid")), None);
    }

    #[test]
    fn parses_explicit_cuda_backend_and_device() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "transcribe",
            "projects/project-1",
            "models/whisper-small.bin",
            "--backend",
            "whisper-cpp",
            "--cuda-device",
            "1",
        ])
        .expect("explicit CUDA command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::Transcribe {
                    backend: BackendArg::WhisperCpp,
                    cuda_device: Some(1),
                    ..
                }
            }
        ));
        assert_eq!(
            device_preference(false, Some(1), false, None),
            DevicePreference::Cuda { device_index: 1 }
        );
    }

    #[test]
    fn parses_explicit_vulkan_adapter() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "transcribe",
            "projects/project-1",
            "models/whisper-small.gguf",
            "--vulkan",
            "--vulkan-adapter",
            "AMD Radeon",
        ])
        .expect("explicit Vulkan command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::Transcribe {
                    vulkan: true,
                    vulkan_adapter: Some(name),
                    ..
                }
            } if name == "AMD Radeon"
        ));
        assert_eq!(
            device_preference(false, None, true, Some("AMD Radeon".to_owned())),
            DevicePreference::Vulkan {
                adapter_id: Some("AMD Radeon".to_owned())
            }
        );
    }

    #[test]
    fn parses_project_run_history_command() {
        let cli = Cli::try_parse_from(["lecturetron", "project", "runs", "projects/project-1"])
            .expect("run history command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::Runs { project }
            } if project == std::path::Path::new("projects/project-1")
        ));
    }

    #[test]
    fn parses_run_detail_command() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "run-detail",
            "projects/project-1",
            "run-1",
        ])
        .expect("run detail command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::RunDetail { project, run_id }
            } if project == std::path::Path::new("projects/project-1") && run_id == "run-1"
        ));
    }

    #[test]
    fn parses_revision_draft_command() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "draft",
            "projects/project-1",
            "engine-revision-1",
            "Reviewed lecture",
            "--author",
            "local user",
        ])
        .expect("revision draft command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::Draft {
                    source_revision_id,
                    name,
                    author,
                    ..
                }
            } if source_revision_id == "engine-revision-1"
                && name == "Reviewed lecture"
                && author == "local user"
        ));
    }

    #[test]
    fn parses_persian_normalization_as_a_new_revision_command() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "normalize-revision",
            "projects/project-1",
            "engine-revision-1",
            "Persian cleanup",
        ])
        .expect("normalization command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::NormalizeRevision {
                    source_revision_id,
                    name,
                    ..
                }
            } if source_revision_id == "engine-revision-1" && name == "Persian cleanup"
        ));
    }

    #[test]
    fn parses_revision_range_export_formats() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "export",
            "projects/project-1",
            "revision-1",
            "--output-dir",
            "out",
            "--format",
            "srt,markdown,docx",
            "--start-ms",
            "1000",
            "--end-ms",
            "5000",
        ])
        .expect("export command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::Export {
                    revision_id,
                    start_ms: Some(1000),
                    end_ms: Some(5000),
                    formats,
                    ..
                }
            } if revision_id == "revision-1" && formats.len() == 3 && formats.iter().any(|format| matches!(format, ExportFormatArg::Markdown)) && formats.iter().any(|format| matches!(format, ExportFormatArg::Docx))
        ));
        assert!(
            Cli::try_parse_from([
                "lecturetron",
                "project",
                "export",
                "projects/project-1",
                "revision-1",
                "--format",
                "txt",
            ])
            .is_ok()
        );
    }

    #[test]
    fn parses_reexport_by_saved_export_id() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "project",
            "re-export",
            "projects/project-1",
            "export-1",
        ])
        .expect("re-export command is valid");

        assert!(matches!(
            cli.command,
            Command::Project {
                command: ProjectCommand::ReExport { project, export_id }
            } if project == std::path::Path::new("projects/project-1")
                && export_id == "export-1"
        ));
    }

    #[test]
    fn keeps_model_listing_and_parses_pinned_model_fetch() {
        let listing =
            Cli::try_parse_from(["lecturetron", "models"]).expect("model listing command is valid");
        assert!(matches!(listing.command, Command::Models { command: None }));

        let fetch = Cli::try_parse_from([
            "lecturetron",
            "models",
            "fetch",
            "whisper-cpp-small-q5_1",
            "--models-dir",
            "local-models",
        ])
        .expect("model fetch command is valid");
        assert!(matches!(
            fetch.command,
            Command::Models {
                command: Some(ModelsCommand::Fetch { variant_id, models_dir })
            } if variant_id == "whisper-cpp-small-q5_1"
                && models_dir.as_deref() == Some(std::path::Path::new("local-models"))
        ));

        let licenses = Cli::try_parse_from(["lecturetron", "models", "licenses"])
            .expect("model attribution command is valid");
        assert!(matches!(
            licenses.command,
            Command::Models {
                command: Some(ModelsCommand::Licenses)
            }
        ));

        let install = Cli::try_parse_from([
            "lecturetron",
            "models",
            "install",
            "whisper-cpp-small-q5_1",
            "offline.ggml",
            "--models-dir",
            "local-models",
        ])
        .expect("model install command is valid");
        assert!(matches!(
            install.command,
            Command::Models {
                command: Some(ModelsCommand::Install {
                    variant_id,
                    artifact,
                    models_dir
                })
            } if variant_id == "whisper-cpp-small-q5_1"
                && artifact == std::path::Path::new("offline.ggml")
                && models_dir.as_deref() == Some(std::path::Path::new("local-models"))
        ));
    }

    #[test]
    fn model_compatibility_command_selects_the_shared_device_filter() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "--json",
            "models",
            "compatible",
            "--device",
            "vulkan",
            "--language",
            "fa-IR",
            "--task",
            "translate-to-english",
        ])
        .expect("device-filtered model query is valid");
        assert!(cli.json);
        assert!(matches!(
            cli.command,
            Command::Models {
                command: Some(ModelsCommand::Compatible {
                    device: ModelDeviceArg::Vulkan,
                    language: Some(language),
                    task: ModelTaskArg::TranslateToEnglish,
                })
            } if language == "fa-IR"
        ));
        assert_eq!(
            DevicePreference::from(ModelDeviceArg::Cuda),
            DevicePreference::Cuda { device_index: 0 }
        );
    }

    #[test]
    fn model_attribution_records_preserve_unknown_license_state() {
        let records = model_attribution_records();
        assert!(!records.is_empty());
        assert!(
            records
                .iter()
                .any(|record| record.declared_license.is_none())
        );
        assert!(
            records
                .iter()
                .all(|record| !record.repository.is_empty() && !record.file_name.is_empty())
        );
        assert!(
            records.iter().any(|record| {
                record.source_revision.is_some() && record.source_sha256.is_some()
            })
        );
    }
}
