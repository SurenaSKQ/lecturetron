mod audio_page;
mod audio_playback;
mod design;
mod exports_page;
mod models_page;
mod overview_page;
mod run_center;
mod settings_page;
mod transcript_page;

use audio_playback::AudioPlayback;
use design::{
    BAR_HEIGHT, CONTROL_HEIGHT, CONTROL_LARGE_HEIGHT, CONTROL_SMALL_HEIGHT, EXPLORER_WIDTH,
    FOOTER_HEIGHT, Palette, RAIL_WIDTH, ROW_HEIGHT, SPACE_CONTROL, SPACE_LABEL, SPACE_PAGE,
    SPACE_TIGHT, TYPE_BODY, TYPE_META, TYPE_MICRO, TYPE_READING, TYPE_SECTION, WorkspaceLayout,
    section_card, stat_card, status_badge,
};
use gpui::prelude::*;
use gpui::{
    App, Bounds, ClipboardItem, Context, Entity, Focusable, FontWeight, IntoElement, KeyDownEvent,
    PathPromptOptions, Render, SharedString, Window, WindowAppearance, WindowBounds, WindowOptions,
    div, px, rgb, size, svg,
};
use gpui_base::Input;
use gpui_base::input::{InputAccessibility, InputState};
use gpui_platform::application;
use lecturetron_config::{
    DenoiseMethod, EffectiveConfig, ExportSettings, Loudness, ResponseFormat, Runtime, VadBackend,
};
use lecturetron_domain::{
    ComputeApi, ComputeDevice, DevicePreference, EngineCapabilities, EngineSetting, TimingSupport,
};
use lecturetron_models::{
    MemoryFit, ModelAdapter, ModelVariant, supports_language, supports_requested_task,
    variant_memory_fit,
};
use lecturetron_ops::{
    AsrBackend, DoctorReport, ExportFormat, ExportRequest, LegacyImportSummary, ModelCatalogReport,
    ModelFetchProgress, ProfileSummary, RevisionDiff, RevisionEditHistoryState, RunControl,
    RunDetailSnapshot, RunRequest, WaveformSnapshot, WorkspaceEvent, WorkspaceEventKind,
    WorkspaceSnapshot, add_audio_source, add_revision_review_item, cancel_revision,
    compare_revisions, configure_http_asr, create_draft_revision, create_project,
    default_models_directory, delete_revision_segment, discover_http_asr_models, doctor_report,
    edit_revision_segment, effective_config, export_history, export_revisions,
    fetch_model_variant_with_control, find_local_model_artifact, import_python_project,
    list_projects, list_runs, merge_revision_segments, model_catalog, model_id_for_artifact_path,
    model_variants_for_device, model_variants_for_request, preview_source_plan, profile_catalog,
    project_effective_config, project_source_path, project_waveform_snapshot, publish_revision,
    redo_revision_edit, reexport, relink_audio_source, resolve_revision_review_item,
    restore_engine_segment, revision_catalog, revision_edit_history_state, revision_review_items,
    revision_snapshot, run_detail_snapshot, set_project_config, split_revision_segment,
    subscribe_workspace_events, transcribe_range_with_control, transcribe_source_with_control,
    undo_revision_edit, workspace_snapshot,
};
use lecturetron_project::{
    ExportSummary, ProjectSummary, ReviewItemSummary, RevisionSnapshot, RevisionSummary,
    RunSummary, SourceSummary,
};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    Projects,
    Overview,
    Transcript,
    Audio,
    Runs,
    Exports,
    Settings,
    Models,
    Doctor,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum InferenceEngineChoice {
    #[default]
    Automatic,
    Wavo,
    WhisperCpp,
    TranscribeCpp,
    TinyAsr,
    Http,
}

impl InferenceEngineChoice {
    fn label(self) -> &'static str {
        match self {
            Self::Automatic => "Automatic (model decides)",
            Self::Wavo => "WAVO",
            Self::WhisperCpp => "whisper.cpp",
            Self::TranscribeCpp => "transcribe.cpp",
            Self::TinyAsr => "TinyASR",
            Self::Http => "HTTP ASR",
        }
    }

    fn backend(self) -> Option<AsrBackend> {
        match self {
            Self::Automatic => None,
            Self::Wavo => Some(AsrBackend::Wavo),
            Self::WhisperCpp => Some(AsrBackend::WhisperCpp),
            Self::TranscribeCpp => Some(AsrBackend::TranscribeCpp),
            Self::TinyAsr => Some(AsrBackend::TinyAsr),
            Self::Http => Some(AsrBackend::Http),
        }
    }

    fn matches_adapter(self, adapter: ModelAdapter) -> bool {
        match self {
            Self::Automatic => true,
            Self::Wavo => adapter == ModelAdapter::Wavo,
            Self::WhisperCpp => adapter == ModelAdapter::WhisperCpp,
            Self::TranscribeCpp => adapter == ModelAdapter::TranscribeCpp,
            Self::TinyAsr => adapter == ModelAdapter::TinyAsr,
            Self::Http => false,
        }
    }

    fn parse(value: &str) -> Self {
        match value {
            "wavo" => Self::Wavo,
            "whisper_cpp" => Self::WhisperCpp,
            "transcribe_cpp" => Self::TranscribeCpp,
            "tinyasr" => Self::TinyAsr,
            "http" => Self::Http,
            _ => Self::Automatic,
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Automatic => "automatic",
            Self::Wavo => "wavo",
            Self::WhisperCpp => "whisper_cpp",
            Self::TranscribeCpp => "transcribe_cpp",
            Self::TinyAsr => "tinyasr",
            Self::Http => "http",
        }
    }
}

#[derive(Clone)]
struct PendingModelRun {
    project_path: PathBuf,
    resume_run_id: Option<String>,
    range_ms: Option<(i64, i64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelFitFilter {
    Any,
    Fits,
    Tight,
    DoesNotFit,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelQueueState {
    Queued,
    Active,
    Complete,
    Failed,
    Cancelled,
}

#[derive(Clone)]
struct QueuedModelDownload {
    variant_id: String,
    state: ModelQueueState,
    progress: Option<ModelFetchProgress>,
    error: Option<String>,
    path: Option<PathBuf>,
    pending_run: Option<PendingModelRun>,
}

const AUDIO_SEGMENT_PAGE_SIZE: usize = 200;
const CANCEL_REQUESTED_STATUS: &str = "Cancellation requested; it will stop at the adapter's next checkpoint. An interrupted chunk can be retried.";

#[derive(Clone, Copy)]
struct TranscriptFilterOptions<'a> {
    low_confidence: bool,
    doubtful_words: bool,
    flagged: bool,
    unresolved: bool,
    speaker: Option<&'a str>,
}

struct TranscriptFilter<'a> {
    search_query: String,
    options: TranscriptFilterOptions<'a>,
    flagged_segment_ids: &'a HashSet<String>,
    unresolved_segment_ids: &'a HashSet<String>,
}

impl<'a> TranscriptFilter<'a> {
    fn new(
        search_query: &str,
        options: TranscriptFilterOptions<'a>,
        flagged_segment_ids: &'a HashSet<String>,
        unresolved_segment_ids: &'a HashSet<String>,
    ) -> Self {
        TranscriptFilter {
            search_query: search_query.trim().to_lowercase(),
            options,
            flagged_segment_ids,
            unresolved_segment_ids,
        }
    }

    fn matches(
        &self,
        segment_id: &str,
        text: &str,
        confidence: Option<f32>,
        segment_speaker: Option<&str>,
        has_doubtful_word: bool,
    ) -> bool {
        (self.search_query.is_empty() || text.to_lowercase().contains(self.search_query.as_str()))
            && (!self.options.low_confidence || confidence.is_none_or(|value| value < 0.7))
            && (!self.options.doubtful_words || has_doubtful_word)
            && (!self.options.flagged || self.flagged_segment_ids.contains(segment_id))
            && (!self.options.unresolved || self.unresolved_segment_ids.contains(segment_id))
            && self
                .options
                .speaker
                .is_none_or(|speaker| segment_speaker == Some(speaker))
    }
}

fn next_speaker_filter(current: Option<&str>, speakers: &[String]) -> Option<String> {
    let next_index = current
        .and_then(|current| speakers.iter().position(|speaker| speaker == current))
        .map_or(0, |index| index + 1);
    speakers.get(next_index).cloned()
}

fn workspace_shortcut_allowed(text_input_focused: bool, command: bool, key: &str) -> bool {
    !text_input_focused || (command && key == "s")
}

fn catalog_contains_model(catalog: Option<&ModelCatalogReport>, model_id: &str) -> bool {
    catalog.is_some_and(|catalog| {
        catalog
            .variants
            .iter()
            .any(|variant| variant.id == model_id)
    })
}

fn failed_chunk_range(state: &str, start_ms: i64, end_ms: i64) -> Option<(i64, i64)> {
    (state == "failed" && start_ms >= 0 && end_ms > start_ms).then_some((start_ms, end_ms))
}

fn format_bytes(bytes: u64) -> String {
    const MB: f64 = 1_000_000.0;
    if bytes >= 1_000_000_000 {
        format!("{:.2} GB", bytes as f64 / 1_000_000_000.0)
    } else {
        format!("{:.1} MB", bytes as f64 / MB)
    }
}

fn page_requires_project(page: Page) -> bool {
    matches!(
        page,
        Page::Overview | Page::Transcript | Page::Audio | Page::Runs | Page::Exports
    )
}

#[derive(Clone, Copy)]
enum PaletteCommand {
    NewProject,
    ImportPython,
    AddAudio,
    StartRun,
    PauseRun,
    CancelRun,
    Page(Page),
}

impl PaletteCommand {
    const ALL: [(Self, &'static str); 14] = [
        (Self::NewProject, "Create project"),
        (Self::ImportPython, "Import Python project"),
        (Self::AddAudio, "Add or import audio"),
        (Self::StartRun, "Start transcription run"),
        (Self::PauseRun, "Pause active run after chunk"),
        (Self::CancelRun, "Cancel active run"),
        (Self::Page(Page::Projects), "Go to Projects"),
        (Self::Page(Page::Overview), "Go to Overview"),
        (Self::Page(Page::Audio), "Go to Audio & transcript"),
        (Self::Page(Page::Runs), "Go to Runs"),
        (Self::Page(Page::Exports), "Go to Exports"),
        (Self::Page(Page::Settings), "Go to Settings"),
        (Self::Page(Page::Models), "Open Models Hub"),
        (Self::Page(Page::Doctor), "Open Doctor diagnostics"),
    ];

    fn matching(query: &str) -> Vec<(Self, &'static str)> {
        let query = query.trim().to_lowercase();
        Self::ALL
            .into_iter()
            .filter(|(_, label)| label.to_lowercase().contains(&query))
            .collect()
    }
}

impl Page {
    const ALL: [(Self, &'static str, &'static str); 8] = [
        (Self::Projects, "PR", "Projects"),
        (Self::Overview, "OV", "Overview"),
        (Self::Audio, "AU", "Audio"),
        (Self::Runs, "RN", "Runs"),
        (Self::Exports, "EX", "Exports"),
        (Self::Settings, "ST", "Settings"),
        (Self::Models, "ML", "Models Hub"),
        (Self::Doctor, "DX", "Doctor"),
    ];

    fn title(self) -> &'static str {
        if self == Self::Transcript {
            return "Audio & transcript";
        }
        Self::ALL
            .iter()
            .find(|(page, _, _)| *page == self)
            .map_or("Projects", |(_, _, title)| title)
    }

    fn from_shortcut_key(key: &str) -> Option<Self> {
        match key {
            "1" => Some(Self::Projects),
            "2" => Some(Self::Overview),
            "3" => Some(Self::Audio),
            "4" => Some(Self::Audio),
            "5" => Some(Self::Runs),
            "6" => Some(Self::Exports),
            "7" => Some(Self::Settings),
            "8" => Some(Self::Models),
            "9" => Some(Self::Doctor),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Default)]
enum RunFilter {
    #[default]
    All,
    Running,
    NeedsAction,
    Complete,
}

impl RunFilter {
    const ALL: [Self; 4] = [Self::All, Self::Running, Self::NeedsAction, Self::Complete];

    fn label(self) -> &'static str {
        match self {
            Self::All => "All states",
            Self::Running => "Running",
            Self::NeedsAction => "Paused or failed",
            Self::Complete => "Complete",
        }
    }

    fn matches(self, state: &str) -> bool {
        match self {
            Self::All => true,
            Self::Running => state == "running",
            Self::NeedsAction => matches!(state, "paused" | "failed" | "cancelled"),
            Self::Complete => state == "complete",
        }
    }

    fn next(self) -> Self {
        let index = Self::ALL
            .iter()
            .position(|filter| *filter as u8 == self as u8)
            .unwrap_or(0);
        Self::ALL[(index + 1) % Self::ALL.len()]
    }
}

#[derive(Clone, Copy, Default)]
enum DiagnosticSort {
    #[default]
    Name,
    Api,
    Memory,
}

impl DiagnosticSort {
    fn next(self) -> Self {
        match self {
            Self::Name => Self::Api,
            Self::Api => Self::Memory,
            Self::Memory => Self::Name,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Name => "Name",
            Self::Api => "Backend",
            Self::Memory => "VRAM",
        }
    }
}

#[derive(Clone, Copy)]
enum ProjectSettingAction {
    PersianNormalization,
    WordTimestamps,
    ChunkTarget,
    Parallelism,
    Denoise,
    DenoiseStrength,
    Loudness,
    VadBackend,
    Language,
    Task,
    Fillers,
    Repeats,
    PersianDigits,
    HalfSpace,
    CaptionWidth,
    CaptionLines,
    CaptionDuration,
    CaptionGap,
    CaptionBothEnds,
}

struct Workspace {
    workspace_events: Receiver<WorkspaceEvent>,
    page: Page,
    projects: Vec<ProjectSummary>,
    selected: Option<PathBuf>,
    snapshot: Option<WorkspaceSnapshot>,
    selected_source_id: Option<String>,
    run_source_selection: HashSet<String>,
    run_source_selection_initialized: bool,
    run_file_status: Vec<(String, String, String)>,
    speech_ratio: Option<f64>,
    speech_ratio_loading: bool,
    speech_ratio_error: Option<String>,
    speech_ratio_generation: u64,
    runs: Vec<RunSummary>,
    selected_run: Option<RunDetailSnapshot>,
    run_compare_id: Option<String>,
    run_filter: RunFilter,
    diagnostic_sort: DiagnosticSort,
    exports: Vec<ExportSummary>,
    export_active: bool,
    export_status: Option<String>,
    export_output_dir: Option<PathBuf>,
    export_formats: [bool; 6],
    selected_export_revision: Option<String>,
    export_source_selection: Option<HashSet<String>>,
    diagnostics: Option<DoctorReport>,
    model_catalog: Option<ModelCatalogReport>,
    profiles: Vec<ProfileSummary>,
    effective_config: Option<EffectiveConfig>,
    project_config: Option<EffectiveConfig>,
    global_defaults: Option<EffectiveConfig>,
    global_engine: InferenceEngineChoice,
    global_device: DevicePreference,
    selected_profile: Option<String>,
    run_active: bool,
    run_control: Option<RunControl>,
    run_model_picker_open: bool,
    revision_picker_open: bool,
    revisions: Vec<RevisionSummary>,
    transcript: Option<RevisionSnapshot>,
    selected_segment_id: Option<String>,
    segment_offset: usize,
    edit_buffer: Option<Entity<InputState>>,
    waveform: Option<WaveformSnapshot>,
    waveforms_by_source: HashMap<String, WaveformSnapshot>,
    waveform_errors: HashMap<String, String>,
    waveform_generation: u64,
    waveform_path: Option<String>,
    waveform_loading: bool,
    playhead_seconds: f64,
    playback: Option<AudioPlayback>,
    playback_speed: f32,
    range_start_seconds: Option<f64>,
    range_end_seconds: Option<f64>,
    loop_range_enabled: bool,
    error: Option<String>,
    notice: Option<String>,
    explorer_open: bool,
    inspector_open: bool,
    dark: bool,
    edit_history: RevisionEditHistoryState,
    command_palette_open: bool,
    command_palette_index: usize,
    command_palette_query: String,
    transcript_search_input: Entity<InputState>,
    transcript_search_query: String,
    _transcript_search_observer: gpui::Subscription,
    transcript_review_filter: bool,
    transcript_doubtful_word_filter: bool,
    transcript_flagged_filter: bool,
    transcript_unresolved_filter: bool,
    transcript_speaker_filter: Option<String>,
    transcript_range_filter: Option<(f64, f64)>,
    revision_diff: Option<RevisionDiff>,
    review_items: Vec<ReviewItemSummary>,
    review_note_input: Entity<InputState>,
    model_fetch_progress: Option<ModelFetchProgress>,
    model_fetch_status: Option<String>,
    model_fetch_error: Option<String>,
    model_fetch_active: bool,
    model_fetch_cancel: Option<Arc<AtomicBool>>,
    model_fetch_run: Option<PendingModelRun>,
    model_download_queue: Vec<QueuedModelDownload>,
    /// Cached model discovery results used by the Models Hub and Run Center.
    /// Filesystem discovery is intentionally performed when the catalog is
    /// loaded or a download completes, rather than while scrolling/rendering.
    model_install_state: HashMap<String, bool>,
    model_filter_adapter: Option<ModelAdapter>,
    model_filter_language: Option<String>,
    model_filter_downloaded: bool,
    model_filter_word_timing: bool,
    model_filter_fit: ModelFitFilter,
    expanded_model_languages: HashSet<String>,
    models_search_input: Entity<InputState>,
    models_search_query: String,
    _models_search_observer: gpui::Subscription,
    models_scroll_handle: gpui::ScrollHandle,
    downloaded_model: Option<(String, PathBuf)>,
    downloads_open: bool,
    project_creation_open: bool,
    project_name_input: Entity<InputState>,
    http_base_url_input: Entity<InputState>,
    http_model_input: Entity<InputState>,
    http_api_key_env_input: Entity<InputState>,
    http_response_format: ResponseFormat,
    remote_model_discovery_active: bool,
    remote_model_discovery_status: Option<String>,
    remote_models: Vec<String>,
    remote_settings_project: Option<PathBuf>,
    project_audio_files: Vec<PathBuf>,
    project_import_active: bool,
}

impl Workspace {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let (global_engine, global_device) = load_global_inference_preferences();
        let project_name_input =
            cx.new(|cx| InputState::new(window, cx).default_value("New Lecture"));
        let transcript_search_input = cx.new(|cx| {
            let mut state =
                InputState::new(window, cx).placeholder("Search transcript in Persian or English");
            state.set_accessibility(
                InputAccessibility::new(Some(gpui::Role::TextInput))
                    .with_label(Some("Search transcript text".into()))
                    .with_placeholder(Some("Search transcript in Persian or English".into())),
            );
            state
        });
        let transcript_search_observer = cx.observe(&transcript_search_input, |this, input, cx| {
            this.transcript_search_query = input.read(cx).value().to_string();
            this.segment_offset = 0;
            cx.notify();
        });
        let models_search_input = cx.new(|cx| {
            let mut state = InputState::new(window, cx)
                .placeholder("Search models by name, language, adapter, or maker");
            state.set_accessibility(
                InputAccessibility::new(Some(gpui::Role::TextInput))
                    .with_label(Some("Search model catalog".into()))
                    .with_placeholder(Some(
                        "Search models by name, language, adapter, or maker".into(),
                    )),
            );
            state
        });
        let models_search_observer = cx.observe(&models_search_input, |this, input, cx| {
            this.models_search_query = input.read(cx).value().to_string();
            cx.notify();
        });
        let dark = is_dark_appearance(cx.window_appearance());
        let mut workspace = Self {
            workspace_events: subscribe_workspace_events(),
            page: Page::Projects,
            projects: Vec::new(),
            selected: None,
            snapshot: None,
            selected_source_id: None,
            run_source_selection: HashSet::new(),
            run_source_selection_initialized: false,
            run_file_status: Vec::new(),
            speech_ratio: None,
            speech_ratio_loading: false,
            speech_ratio_error: None,
            speech_ratio_generation: 0,
            runs: Vec::new(),
            selected_run: None,
            run_compare_id: None,
            run_filter: RunFilter::All,
            diagnostic_sort: DiagnosticSort::Name,
            exports: Vec::new(),
            export_active: false,
            export_status: None,
            export_output_dir: None,
            export_formats: [true, true, false, false, false, false],
            selected_export_revision: None,
            export_source_selection: None,
            diagnostics: None,
            model_catalog: Some(model_catalog()),
            profiles: Vec::new(),
            effective_config: None,
            project_config: None,
            global_defaults: None,
            global_engine,
            global_device,
            selected_profile: None,
            run_active: false,
            run_control: None,
            run_model_picker_open: false,
            revision_picker_open: false,
            revisions: Vec::new(),
            transcript: None,
            selected_segment_id: None,
            segment_offset: 0,
            edit_buffer: None,
            waveform: None,
            waveforms_by_source: HashMap::new(),
            waveform_errors: HashMap::new(),
            waveform_generation: 0,
            waveform_path: None,
            waveform_loading: false,
            playhead_seconds: 0.0,
            playback: None,
            playback_speed: 1.0,
            range_start_seconds: None,
            range_end_seconds: None,
            loop_range_enabled: false,
            error: None,
            notice: None,
            explorer_open: true,
            inspector_open: true,
            dark,
            edit_history: RevisionEditHistoryState {
                can_undo: false,
                can_redo: false,
            },
            command_palette_open: false,
            command_palette_index: 0,
            command_palette_query: String::new(),
            transcript_search_input,
            transcript_search_query: String::new(),
            _transcript_search_observer: transcript_search_observer,
            transcript_review_filter: false,
            transcript_doubtful_word_filter: false,
            transcript_flagged_filter: false,
            transcript_unresolved_filter: false,
            transcript_speaker_filter: None,
            transcript_range_filter: None,
            revision_diff: None,
            review_items: Vec::new(),
            review_note_input: cx.new(|cx| InputState::new(window, cx)),
            model_fetch_progress: None,
            model_fetch_status: None,
            model_fetch_error: None,
            model_fetch_active: false,
            model_fetch_cancel: None,
            model_fetch_run: None,
            model_download_queue: Vec::new(),
            model_install_state: HashMap::new(),
            model_filter_adapter: None,
            model_filter_language: None,
            model_filter_downloaded: false,
            model_filter_word_timing: false,
            model_filter_fit: ModelFitFilter::Any,
            expanded_model_languages: HashSet::new(),
            models_search_input,
            models_search_query: String::new(),
            _models_search_observer: models_search_observer,
            models_scroll_handle: gpui::ScrollHandle::default(),
            downloaded_model: None,
            downloads_open: false,
            project_creation_open: false,
            project_name_input,
            http_base_url_input: cx
                .new(|cx| InputState::new(window, cx).default_value("http://127.0.0.1:8080/v1")),
            http_model_input: cx.new(|cx| InputState::new(window, cx)),
            http_api_key_env_input: cx
                .new(|cx| InputState::new(window, cx).default_value("LECTURETRON_ASR_API_KEY")),
            http_response_format: ResponseFormat::default(),
            remote_model_discovery_active: false,
            remote_model_discovery_status: None,
            remote_models: Vec::new(),
            remote_settings_project: None,
            project_audio_files: Vec::new(),
            project_import_active: false,
        };
        workspace.refresh_model_install_state();
        workspace.poll_workspace_events(cx);
        workspace
    }

    fn refresh_model_install_state(&mut self) {
        let Some(catalog) = self.model_catalog.as_ref() else {
            self.model_install_state.clear();
            return;
        };
        self.model_install_state = catalog
            .variants
            .iter()
            .map(|variant| {
                (
                    variant.id.clone(),
                    models_page::local_model_artifact(&variant.id)
                        .is_some_and(|path| path.is_file()),
                )
            })
            .collect();
    }

    fn model_is_installed(&self, variant_id: &str) -> bool {
        self.model_install_state
            .get(variant_id)
            .copied()
            .unwrap_or(false)
    }

    fn poll_workspace_events(&self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(std::time::Duration::from_millis(350))
                    .await;
                let keep_polling =
                    this.update(cx, |workspace, cx| workspace.consume_workspace_events(cx))?;
                if !keep_polling {
                    break;
                }
            }
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn consume_workspace_events(&mut self, cx: &mut Context<Self>) -> bool {
        let events: Vec<_> = self.workspace_events.try_iter().collect();
        if events.is_empty() {
            return true;
        }

        if let Some(project_event) = events
            .iter()
            .find(|event| event.kind == WorkspaceEventKind::Project)
            && let Some(projects_root) = project_event.project_path.parent()
        {
            match list_projects(projects_root) {
                Ok(projects) => self.projects = projects,
                Err(error) => {
                    self.error = Some(format!(
                        "Could not refresh projects after a change: {error}"
                    ));
                }
            }
        }

        let Some(project_path) = self.selected.clone() else {
            if events
                .iter()
                .any(|event| event.kind == WorkspaceEventKind::Project)
            {
                cx.notify();
            }
            return true;
        };
        let relevant: Vec<_> = events
            .into_iter()
            .filter(|event| event.project_path == project_path)
            .collect();
        if relevant.is_empty() {
            cx.notify();
            return true;
        }

        let project_changed = relevant
            .iter()
            .any(|event| event.kind == WorkspaceEventKind::Project);
        let source_changed = relevant
            .iter()
            .any(|event| event.kind == WorkspaceEventKind::Source);
        let run_changed = relevant
            .iter()
            .any(|event| event.kind == WorkspaceEventKind::Run);
        let transcript_changed = relevant.iter().any(|event| {
            matches!(
                event.kind,
                WorkspaceEventKind::Transcript | WorkspaceEventKind::Revision
            )
        });
        let export_changed = relevant
            .iter()
            .any(|event| event.kind == WorkspaceEventKind::Export);

        if project_changed {
            self.reset_speech_ratio();
        }

        match workspace_snapshot(&project_path) {
            Ok(snapshot) => self.snapshot = Some(snapshot),
            Err(error) => {
                self.error = Some(format!("Could not refresh project overview: {error}"));
            }
        }

        if project_changed {
            match project_effective_config(&project_path, self.selected_profile.as_deref()) {
                Ok(config) => self.effective_config = Some(config),
                Err(error) => {
                    self.error = Some(format!(
                        "Could not refresh effective configuration: {error}"
                    ));
                }
            }
            match project_effective_config(&project_path, None) {
                Ok(config) => self.project_config = Some(config),
                Err(error) => {
                    self.error = Some(format!("Could not refresh project overrides: {error}"));
                }
            }
        }
        if source_changed {
            self.reset_speech_ratio();
            let selected_source_exists = self.snapshot.as_ref().is_some_and(|snapshot| {
                self.selected_source_id.as_ref().is_some_and(|selected_id| {
                    snapshot
                        .sources
                        .iter()
                        .any(|source| source.id.as_str() == selected_id)
                })
            });
            if !selected_source_exists {
                let added_source = relevant.iter().rev().find_map(|event| {
                    (event.kind == WorkspaceEventKind::Source)
                        .then(|| event.entity_id.clone())
                        .flatten()
                });
                self.selected_source_id = added_source.or_else(|| {
                    self.snapshot
                        .as_ref()
                        .and_then(|snapshot| snapshot.sources.first())
                        .map(|source| source.id.as_str().to_owned())
                });
            }
            if self.page == Page::Audio {
                self.load_waveform(cx);
            } else if self.page == Page::Overview {
                self.analyze_speech_ratio(cx);
            }
        }
        if project_changed && !source_changed && self.page == Page::Overview {
            self.analyze_speech_ratio(cx);
        }
        if run_changed {
            match list_runs(&project_path) {
                Ok(runs) => self.runs = runs,
                Err(error) => self.error = Some(format!("Could not refresh run history: {error}")),
            }
            let selected_run_id = self
                .selected_run
                .as_ref()
                .map(|detail| detail.run.id.as_str().to_owned());
            if let Some(run_id) = selected_run_id {
                match run_detail_snapshot(&project_path, &run_id) {
                    Ok(detail) => self.selected_run = Some(detail),
                    Err(error) => {
                        self.error = Some(format!("Could not refresh run details: {error}"));
                    }
                }
            }
        }
        if transcript_changed {
            match revision_catalog(&project_path) {
                Ok(revisions) => {
                    let old_revision_id = self
                        .transcript
                        .as_ref()
                        .map(|transcript| transcript.revision.id.as_str().to_owned());
                    let changed_revision_id = relevant.iter().rev().find_map(|event| {
                        (event.kind == WorkspaceEventKind::Revision)
                            .then(|| event.entity_id.clone())
                            .flatten()
                    });
                    let revision_was_changed = changed_revision_id.is_some();
                    let selected_revision = changed_revision_id
                        .filter(|changed_id| {
                            revisions
                                .iter()
                                .any(|revision| revision.id.as_str() == changed_id)
                        })
                        .or_else(|| {
                            old_revision_id.filter(|old_id| {
                                revisions
                                    .iter()
                                    .any(|revision| revision.id.as_str() == old_id)
                            })
                        })
                        .or_else(|| {
                            revisions
                                .iter()
                                .find(|revision| revision.status == "published")
                                .or_else(|| revisions.first())
                                .map(|revision| revision.id.as_str().to_owned())
                        });
                    self.revisions = revisions;
                    if let Some(revision_id) = selected_revision {
                        if revision_was_changed {
                            self.selected_export_revision = Some(revision_id.clone());
                        }
                        match revision_snapshot(&project_path, &revision_id) {
                            Ok(snapshot) => {
                                if self.selected_segment_id.as_ref().is_some_and(|segment_id| {
                                    !snapshot
                                        .segments
                                        .iter()
                                        .any(|segment| segment.id.as_str() == segment_id)
                                }) {
                                    self.selected_segment_id = None;
                                    self.edit_buffer = None;
                                }
                                self.transcript = Some(snapshot);
                                match revision_review_items(&project_path, &revision_id) {
                                    Ok(items) => self.review_items = items,
                                    Err(error) => {
                                        self.error = Some(format!(
                                            "Could not refresh transcript review items: {error}"
                                        ));
                                    }
                                }
                                self.refresh_edit_history(&project_path, &revision_id);
                            }
                            Err(error) => {
                                self.error = Some(format!("Could not refresh transcript: {error}"));
                            }
                        }
                    } else {
                        self.transcript = None;
                        self.review_items.clear();
                        self.selected_segment_id = None;
                        self.edit_buffer = None;
                    }
                    if self
                        .selected_export_revision
                        .as_ref()
                        .is_none_or(|selected| {
                            !self
                                .revisions
                                .iter()
                                .any(|revision| revision.id.as_str() == selected)
                        })
                    {
                        self.selected_export_revision = self
                            .revisions
                            .iter()
                            .find(|revision| revision.status == "published")
                            .or_else(|| self.revisions.first())
                            .map(|revision| revision.id.as_str().to_owned());
                    }
                }
                Err(error) => {
                    self.error = Some(format!("Could not refresh transcript revisions: {error}"));
                }
            }
        }
        if export_changed {
            match export_history(&project_path) {
                Ok(exports) => self.exports = exports,
                Err(error) => {
                    self.error = Some(format!("Could not refresh export history: {error}"))
                }
            }
        }
        cx.notify();
        true
    }

    fn current_source(&self) -> Option<&SourceSummary> {
        let snapshot = self.snapshot.as_ref()?;
        choose_audio_source(snapshot.sources.iter(), self.selected_source_id.as_deref())
    }

    fn revision_id_for_source(&self, source_id: &str) -> Option<String> {
        let source = self
            .snapshot
            .as_ref()?
            .sources
            .iter()
            .find(|source| source.id.as_str() == source_id)?;
        self.revisions
            .iter()
            .filter(|revision| revision.status == "engine")
            .filter(|revision| {
                revision.source_run_id.as_ref().is_some_and(|run_id| {
                    self.runs
                        .iter()
                        .any(|run| run.id == *run_id && run.source_digest == source.digest)
                })
            })
            .max_by_key(|revision| revision.created_at)
            .map(|revision| revision.id.as_str().to_owned())
    }

    fn sync_transcript_to_audio_source(&mut self, cx: &mut Context<Self>) {
        let Some(source_id) = self
            .current_source()
            .map(|source| source.id.as_str().to_owned())
        else {
            return;
        };
        let Some(project_path) = self.selected.clone() else {
            return;
        };
        if let Some(revision_id) = self.revision_id_for_source(&source_id) {
            if self
                .transcript
                .as_ref()
                .is_none_or(|transcript| transcript.revision.id.as_str() != revision_id)
            {
                self.select_transcript_revision(&project_path, &revision_id, cx);
            }
        } else {
            self.transcript = None;
            self.review_items.clear();
            self.selected_segment_id = None;
            self.edit_buffer = None;
        }
    }

    fn refresh_edit_history(&mut self, path: &std::path::Path, revision_id: &str) {
        match revision_edit_history_state(path, revision_id) {
            Ok(history) => self.edit_history = history,
            Err(error) => {
                self.edit_history = RevisionEditHistoryState {
                    can_undo: false,
                    can_redo: false,
                };
                self.error = Some(format!("Could not load edit history: {error}"));
            }
        }
    }

    fn reset_speech_ratio(&mut self) {
        self.speech_ratio_generation = self.speech_ratio_generation.wrapping_add(1);
        self.speech_ratio = None;
        self.speech_ratio_loading = false;
        self.speech_ratio_error = None;
    }

    fn analyze_speech_ratio(&mut self, cx: &mut Context<Self>) {
        if self.speech_ratio_loading {
            return;
        }
        let Some(project_path) = self.selected.clone() else {
            return;
        };
        let Some(snapshot) = self.snapshot.as_ref() else {
            return;
        };
        let source_ids: Vec<_> = snapshot
            .sources
            .iter()
            .map(|source| source.id.as_str().to_owned())
            .collect();
        if source_ids.is_empty() {
            self.speech_ratio = None;
            self.speech_ratio_error = None;
            cx.notify();
            return;
        }

        self.speech_ratio_generation = self.speech_ratio_generation.wrapping_add(1);
        let generation = self.speech_ratio_generation;
        let profile = self.selected_profile.clone();
        self.speech_ratio_loading = true;
        self.speech_ratio_error = None;
        cx.notify();

        let worker_project_path = project_path.clone();
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_spawn(async move {
                    let measurements = source_ids
                        .iter()
                        .map(|source_id| {
                            preview_source_plan(
                                &worker_project_path,
                                Some(source_id),
                                profile.as_deref(),
                            )
                            .map(|plan| (plan.duration_seconds, plan.speech_ratio))
                            .map_err(|error| error.to_string())
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    Ok::<_, String>(aggregate_speech_ratios(measurements.into_iter()))
                })
                .await;
            let update_result: gpui::Result<()> = this.update(cx, |workspace, cx| {
                if workspace.speech_ratio_generation != generation
                    || workspace.selected.as_ref() != Some(&project_path)
                {
                    return;
                }
                workspace.speech_ratio_loading = false;
                match result {
                    Ok(ratio) => {
                        workspace.speech_ratio = ratio;
                        workspace.speech_ratio_error = None;
                    }
                    Err(error) => {
                        workspace.speech_ratio = None;
                        workspace.speech_ratio_error = Some(error);
                    }
                }
                cx.notify();
            });
            update_result?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn select_project(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.reset_speech_ratio();
        self.selected = Some(path);
        self.selected_source_id = None;
        self.run_source_selection.clear();
        self.run_source_selection_initialized = false;
        self.run_file_status.clear();
        self.remote_model_discovery_status = None;
        self.remote_models.clear();
        self.export_status = None;
        self.export_output_dir = None;
        self.page = Page::Overview;
        self.error = None;
        self.notice = None;
        self.load_snapshot();
        self.analyze_speech_ratio(cx);
        cx.notify();
    }

    fn toggle_run_source(&mut self, source_id: &str, cx: &mut Context<Self>) {
        if self.run_active {
            return;
        }
        if !self.run_source_selection.remove(source_id) {
            self.run_source_selection.insert(source_id.to_owned());
        }
        cx.notify();
    }

    fn navigate_to(&mut self, page: Page, cx: &mut Context<Self>) {
        let page = if page == Page::Transcript {
            Page::Audio
        } else {
            page
        };
        if page_requires_project(page) && self.selected.is_none() {
            self.page = Page::Projects;
            cx.notify();
            return;
        }
        self.page = page;
        match page {
            Page::Audio => {
                self.edit_buffer = None;
                self.sync_transcript_to_audio_source(cx);
                self.load_waveform(cx);
            }
            Page::Overview
                if self.speech_ratio.is_none()
                    && !self.speech_ratio_loading
                    && self.speech_ratio_error.is_none()
                    && self
                        .snapshot
                        .as_ref()
                        .is_some_and(|snapshot| !snapshot.sources.is_empty()) =>
            {
                self.analyze_speech_ratio(cx);
            }
            Page::Models => self.refresh_model_install_state(),
            _ => {}
        }
        cx.notify();
    }

    fn inspector_is_contextual_for_page(&self) -> bool {
        matches!(self.page, Page::Audio | Page::Runs)
    }

    fn inspector_has_context(&self) -> bool {
        match self.page {
            Page::Audio => self.selected_segment_id.is_some(),
            Page::Runs => self.selected_run.is_some(),
            _ => false,
        }
    }

    fn fetch_model(&mut self, variant_id: String, cx: &mut Context<Self>) {
        self.enqueue_model_download(variant_id, None, cx);
    }

    fn fetch_model_for_run(
        &mut self,
        variant_id: String,
        pending_run: Option<PendingModelRun>,
        cx: &mut Context<Self>,
    ) {
        self.enqueue_model_download(variant_id, pending_run, cx);
    }

    fn enqueue_model_download(
        &mut self,
        variant_id: String,
        pending_run: Option<PendingModelRun>,
        cx: &mut Context<Self>,
    ) {
        if let Some(item) = self.model_download_queue.iter_mut().find(|item| {
            item.variant_id == variant_id
                && matches!(
                    item.state,
                    ModelQueueState::Queued | ModelQueueState::Active
                )
        }) {
            if item.pending_run.is_none() {
                item.pending_run = pending_run;
            }
            self.downloads_open = true;
            self.notice = Some(format!(
                "{} is already in the download queue.",
                item.variant_id
            ));
            cx.notify();
            return;
        }
        self.model_download_queue.push(QueuedModelDownload {
            variant_id,
            state: ModelQueueState::Queued,
            progress: None,
            error: None,
            path: None,
            pending_run,
        });
        self.downloads_open = true;
        self.error = None;
        if !self.model_fetch_active {
            self.start_next_model_download(cx);
        }
        cx.notify();
    }

    fn start_next_model_download(&mut self, cx: &mut Context<Self>) {
        if self.model_fetch_active {
            return;
        }
        let Some(item) = self
            .model_download_queue
            .iter_mut()
            .find(|item| item.state == ModelQueueState::Queued)
        else {
            return;
        };
        let variant_id = item.variant_id.clone();
        let pending_run = item.pending_run.clone();
        item.state = ModelQueueState::Active;
        self.start_model_fetch(variant_id, pending_run, cx);
    }

    fn start_model_fetch(
        &mut self,
        variant_id: String,
        pending_run: Option<PendingModelRun>,
        cx: &mut Context<Self>,
    ) {
        let progress = Arc::new(Mutex::new(None::<ModelFetchProgress>));
        let result = Arc::new(Mutex::new(None::<Result<PathBuf, String>>));
        self.model_fetch_active = true;
        self.downloads_open = true;
        let cancel = Arc::new(AtomicBool::new(false));
        self.model_fetch_cancel = Some(Arc::clone(&cancel));
        self.model_fetch_run = pending_run.clone();
        self.model_fetch_status = Some(format!("Preparing download for {variant_id}…"));
        self.model_fetch_error = None;
        self.model_fetch_progress = None;
        self.downloaded_model = None;
        self.error = None;
        let worker_progress = Arc::clone(&progress);
        let worker_result = Arc::clone(&result);
        let worker_cancel = Arc::clone(&cancel);
        cx.spawn(async move |this, cx| {
            let worker_id = variant_id.clone();
            let worker = cx.background_spawn(async move {
                let outcome = fetch_model_variant_with_control(
                    &worker_id,
                    default_models_directory(),
                    |snapshot| {
                        if let Ok(mut latest) = worker_progress.lock() {
                            *latest = Some(snapshot);
                        }
                        !worker_cancel.load(Ordering::Relaxed)
                    },
                )
                .map(|summary| summary.path)
                .map_err(|error| error.to_string());
                if let Ok(mut final_result) = worker_result.lock() {
                    *final_result = Some(outcome);
                }
            });
            loop {
                cx.background_executor()
                    .timer(std::time::Duration::from_millis(200))
                    .await;
                let latest = progress.lock().ok().and_then(|value| value.clone());
                let finished = result.lock().is_ok_and(|value| value.is_some());
                this.update(cx, |workspace, cx| {
                    if let Some(latest) = latest {
                        workspace.model_fetch_progress = Some(latest);
                        if let Some(item) = workspace
                            .model_download_queue
                            .iter_mut()
                            .find(|item| item.variant_id == variant_id && item.state == ModelQueueState::Active)
                        {
                            item.progress = workspace.model_fetch_progress.clone();
                        }
                    }
                    if let Some(snapshot) = workspace.model_fetch_progress.as_ref() {
                        let total = snapshot.total_bytes.map_or_else(
                            || format!("{} bytes", snapshot.received_bytes),
                            |total| {
                                format!(
                                    "{} / {} bytes ({:.0}%)",
                                    snapshot.received_bytes,
                                    total,
                                    snapshot.received_bytes as f64 / total.max(1) as f64 * 100.0
                                )
                            },
                        );
                        workspace.model_fetch_status = Some(format!(
                            "{} · {:?} · {total}",
                            snapshot.variant_id, snapshot.phase
                        ));
                    }
                    cx.notify();
                })?;
                if finished {
                    break;
                }
            }
            worker.await;
            let final_result = result.lock().ok().and_then(|mut value| value.take());
            this.update(cx, |workspace, cx| {
                workspace.model_fetch_active = false;
                workspace.model_fetch_cancel = None;
                match final_result {
                    Some(Ok(path)) => {
                        if let Some(item) = workspace
                            .model_download_queue
                            .iter_mut()
                            .find(|item| item.variant_id == variant_id && item.state == ModelQueueState::Active)
                        {
                            item.state = ModelQueueState::Complete;
                            item.path = Some(path.clone());
                            item.error = None;
                        }
                        workspace.model_fetch_error = None;
                        workspace
                            .model_install_state
                            .insert(variant_id.clone(), true);
                        workspace.model_fetch_status =
                            Some(format!("Downloaded {} to {}", variant_id, path.display()));
                        workspace.downloaded_model = Some((variant_id, path));
                        workspace.error = None;
                        if let Some(pending_run) = workspace.model_fetch_run.take()
                        {
                            if workspace.selected.as_ref() == Some(&pending_run.project_path) {
                                let path = workspace
                                    .downloaded_model
                                    .as_ref()
                                    .map(|(_, path)| path.clone());
                                if let Some(path) = path {
                                    workspace.start_run(
                                        path,
                                        pending_run.resume_run_id,
                                        pending_run.range_ms,
                                        cx,
                                    );
                                }
                            } else {
                                workspace.notice = Some(
                                    "Model is ready. Select the original project to start its queued run.".to_owned(),
                                );
                            }
                        }
                    }
                    Some(Err(error)) => {
                        let cancelled = error.contains("cancelled");
                        if let Some(item) = workspace
                            .model_download_queue
                            .iter_mut()
                            .find(|item| item.variant_id == variant_id && item.state == ModelQueueState::Active)
                        {
                            item.state = if cancelled {
                                ModelQueueState::Cancelled
                            } else {
                                ModelQueueState::Failed
                            };
                            item.error = Some(error.clone());
                        }
                        workspace.model_fetch_run = None;
                        workspace.model_fetch_status = None;
                        workspace.model_fetch_error = if cancelled {
                            Some("Download cancelled. No run was started.".to_owned())
                        } else {
                            Some(format!("Could not download or verify model: {error}"))
                        };
                        workspace.error = workspace.model_fetch_error.clone();
                    }
                    None => {
                        if let Some(item) = workspace
                            .model_download_queue
                            .iter_mut()
                            .find(|item| item.variant_id == variant_id && item.state == ModelQueueState::Active)
                        {
                            item.state = ModelQueueState::Failed;
                            item.error = Some("download ended without a result".to_owned());
                        }
                        workspace.model_fetch_run = None;
                        workspace.model_fetch_status = None;
                        workspace.model_fetch_error =
                            Some("Download ended without a result.".to_owned());
                        workspace.error = workspace.model_fetch_error.clone();
                    }
                }
                workspace.start_next_model_download(cx);
                cx.notify();
            })?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
        cx.notify();
    }

    fn cancel_model_fetch(&mut self, cx: &mut Context<Self>) {
        if let Some(cancel) = &self.model_fetch_cancel {
            cancel.store(true, Ordering::Relaxed);
            self.model_fetch_status = Some("Cancelling model download…".to_owned());
            cx.notify();
        }
    }

    fn select_audio_source(&mut self, source_id: &str, cx: &mut Context<Self>) {
        if self.selected_source_id.as_deref() == Some(source_id) {
            return;
        }
        self.selected_source_id = Some(source_id.to_owned());
        self.playback = None;
        self.waveform = None;
        self.waveform_path = None;
        self.playhead_seconds = 0.0;
        self.range_start_seconds = None;
        self.range_end_seconds = None;
        self.loop_range_enabled = false;
        self.revision_picker_open = false;
        self.selected_segment_id = None;
        self.segment_offset = 0;
        self.sync_transcript_to_audio_source(cx);
        self.load_waveform(cx);
        cx.notify();
    }

    fn select_project_model(&mut self, model_id: &str, cx: &mut Context<Self>) {
        let active_profile = self.selected_profile.take();
        let tinyasr_selected = self.model_catalog.as_ref().is_some_and(|catalog| {
            catalog
                .variants
                .iter()
                .any(|variant| variant.id == model_id && variant.adapter == ModelAdapter::TinyAsr)
        });
        self.update_project_config(cx, |config| {
            config.model.model_id = Some(model_id.to_owned());
            config.model.runtime = Runtime::Auto;
        });
        if tinyasr_selected {
            self.global_engine = InferenceEngineChoice::TinyAsr;
            self.global_device = DevicePreference::Cpu;
            self.save_global_preferences(cx);
            self.notice = Some(format!(
                "Selected {model_id}. TinyASR uses the CPU backend automatically."
            ));
        }
        self.run_model_picker_open = false;
        if let Some(profile) = active_profile {
            self.notice = Some(format!(
                "Selected {model_id} for this project and returned from the {profile} profile to Project defaults."
            ));
        }
        cx.notify();
    }

    fn toggle_run_model_picker(&mut self, cx: &mut Context<Self>) {
        self.run_model_picker_open = !self.run_model_picker_open;
        cx.notify();
    }

    fn save_remote_asr_settings(&mut self, start_run: bool, cx: &mut Context<Self>) {
        let Some(project_path) = self.selected.clone() else {
            self.error = Some("Select a project before configuring remote ASR.".to_owned());
            cx.notify();
            return;
        };
        let Some(config) = self.project_config.as_ref() else {
            self.error = Some("Project settings are not available.".to_owned());
            cx.notify();
            return;
        };
        let base_url = self.http_base_url_input.read(cx).value().trim().to_owned();
        let model_id = self.http_model_input.read(cx).value().trim().to_owned();
        let api_key_env = self
            .http_api_key_env_input
            .read(cx)
            .value()
            .trim()
            .to_owned();
        if !(base_url.starts_with("http://") || base_url.starts_with("https://")) {
            self.error = Some("Remote ASR URL must start with http:// or https://.".to_owned());
            cx.notify();
            return;
        }
        if model_id.is_empty() {
            self.error = Some("Enter the model name exposed by the ASR server.".to_owned());
            cx.notify();
            return;
        }
        match configure_http_asr(
            &project_path,
            &base_url,
            &model_id,
            &api_key_env,
            config.model.request_timeout_seconds,
            self.http_response_format,
        ) {
            Ok(config) => {
                self.project_config = Some(config.clone());
                self.effective_config = Some(config);
                self.error = None;
                cx.notify();
                if start_run {
                    self.start_run(PathBuf::from(model_id), None, None, cx);
                }
            }
            Err(error) => {
                self.error = Some(format!("Could not save remote ASR settings: {error}"));
                cx.notify();
            }
        }
    }

    fn discover_remote_asr_models(&mut self, cx: &mut Context<Self>) {
        if self.remote_model_discovery_active {
            return;
        }
        let base_url = self.http_base_url_input.read(cx).value().trim().to_owned();
        let api_key_env = self
            .http_api_key_env_input
            .read(cx)
            .value()
            .trim()
            .to_owned();
        let timeout_seconds = self
            .project_config
            .as_ref()
            .map_or(600, |config| config.model.request_timeout_seconds);
        let expected_project = self.selected.clone();
        self.remote_model_discovery_active = true;
        self.remote_model_discovery_status = Some("Checking the server model list…".to_owned());
        self.remote_models.clear();
        cx.notify();

        cx.spawn(async move |this, cx| {
            let models = cx
                .background_spawn(async move {
                    discover_http_asr_models(&base_url, &api_key_env, timeout_seconds)
                })
                .await;
            this.update(cx, |workspace, cx| {
                workspace.remote_model_discovery_active = false;
                if workspace.selected != expected_project {
                    return;
                }
                match models {
                    Ok(models) if models.is_empty() => {
                        workspace.remote_models.clear();
                        workspace.remote_model_discovery_status = Some(
                            "The server returned no model IDs. You can enter its model name manually."
                                .to_owned(),
                        );
                    }
                    Ok(models) => {
                        workspace.remote_model_discovery_status = Some(format!(
                            "Found {} model(s). Select one to fill the model field.",
                            models.len()
                        ));
                        workspace.remote_models = models;
                    }
                    Err(error) => {
                        workspace.remote_models.clear();
                        workspace.remote_model_discovery_status = Some(format!(
                            "Could not list models; manual entry is still available. {error}"
                        ));
                    }
                }
                cx.notify();
            })?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn toggle_http_response_format(&mut self, cx: &mut Context<Self>) {
        self.http_response_format = match self.http_response_format {
            ResponseFormat::Json => ResponseFormat::VerboseJson,
            ResponseFormat::VerboseJson => ResponseFormat::Json,
        };
        cx.notify();
    }

    fn use_local_asr_runtime(&mut self, cx: &mut Context<Self>) {
        self.update_project_config(cx, |config| config.model.runtime = Runtime::Auto);
    }

    fn load_projects(&mut self) {
        match list_projects("projects") {
            Ok(projects) => {
                self.projects = projects;
                if self
                    .selected
                    .as_ref()
                    .is_none_or(|path| !self.projects.iter().any(|p| &p.path == path))
                {
                    self.selected = self.projects.first().map(|project| project.path.clone());
                }
                self.load_snapshot();
            }
            Err(error) => self.error = Some(format!("Could not load projects: {error}")),
        }
    }

    fn create_empty_project(&mut self, cx: &mut Context<Self>) {
        self.project_creation_open = true;
        self.project_audio_files.clear();
        self.page = Page::Projects;
        self.error = None;
        cx.notify();
    }

    fn toggle_theme(&mut self, cx: &mut Context<Self>) {
        self.dark = !self.dark;
        cx.set_window_appearance(Some(if self.dark {
            WindowAppearance::Dark
        } else {
            WindowAppearance::Light
        }));
        cx.notify();
    }

    fn pick_project_creation_files(&mut self, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: true,
            prompt: Some("Browse for lecture audio files".into()),
        });
        cx.spawn(async move |this, cx| {
            let picked = receiver.await;
            this.update(cx, |workspace, cx| {
                match picked {
                    Ok(Ok(Some(paths))) => {
                        for path in paths {
                            if path.is_file() && !workspace.project_audio_files.contains(&path) {
                                workspace.project_audio_files.push(path);
                            }
                        }
                        workspace.error = None;
                    }
                    Ok(Ok(None)) => {}
                    Ok(Err(error)) => {
                        workspace.error = Some(format!("Could not open audio picker: {error}"));
                    }
                    Err(error) => {
                        workspace.error = Some(format!("Could not read audio selection: {error}"));
                    }
                }
                cx.notify();
            })?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn import_python_project(&mut self, cx: &mut Context<Self>) {
        if self.project_import_active {
            return;
        }
        self.project_import_active = true;
        self.error = None;
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Choose a LectureTron Python project folder".into()),
        });
        cx.spawn(async move |this, cx| {
            let picked = receiver.await;
            let source = this.update(cx, |workspace, cx| match picked {
                Ok(Ok(Some(paths))) => paths.into_iter().next(),
                Ok(Ok(None)) => {
                    workspace.project_import_active = false;
                    cx.notify();
                    None
                }
                Ok(Err(error)) => {
                    workspace.project_import_active = false;
                    workspace.error =
                        Some(format!("Could not open project folder picker: {error}"));
                    cx.notify();
                    None
                }
                Err(error) => {
                    workspace.project_import_active = false;
                    workspace.error =
                        Some(format!("Could not read project folder selection: {error}"));
                    cx.notify();
                    None
                }
            })?;
            let Some(source) = source else {
                this.update(cx, |workspace, cx| {
                    workspace.project_import_active = false;
                    cx.notify();
                })?;
                return Ok::<(), gpui::private::anyhow::Error>(());
            };
            let imported = cx
                .background_spawn(async move {
                    import_python_project(source, "projects").map_err(|error| error.to_string())
                })
                .await;
            this.update(cx, |workspace, cx| {
                workspace.project_import_active = false;
                match imported {
                    Ok(summary) => {
                        let project_path = summary.project.path.clone();
                        let report = legacy_import_status(&summary);
                        workspace.load_projects();
                        workspace.select_project(project_path, cx);
                        workspace.error = report;
                    }
                    Err(error) => {
                        workspace.error = Some(format!("Could not import Python project: {error}"));
                    }
                }
                cx.notify();
            })?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
        cx.notify();
    }

    fn create_project_from_form(&mut self, cx: &mut Context<Self>) {
        let name = self.project_name_input.read(cx).value().trim().to_owned();
        if name.is_empty() {
            self.error = Some("Enter a project name before creating the project.".to_owned());
            cx.notify();
            return;
        }
        let audio_files = self.project_audio_files.clone();
        let project_name = name.clone();
        self.error = None;
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_spawn(async move {
                    let project = create_project("projects", &project_name)
                        .map_err(|error| error.to_string())?;
                    let mut source_errors = Vec::new();
                    for path in audio_files {
                        if let Err(error) = add_audio_source(&project.path, path.clone(), true) {
                            source_errors.push(format!("{}: {error}", path.display()));
                        }
                    }
                    Ok::<(PathBuf, Vec<String>), String>((project.path, source_errors))
                })
                .await;
            this.update(cx, |workspace, cx| {
                match result {
                    Ok((path, source_errors)) => {
                        workspace.selected = Some(path);
                        workspace.export_output_dir = None;
                        workspace.page = Page::Overview;
                        workspace.project_creation_open = false;
                        workspace.project_audio_files.clear();
                        workspace.load_projects();
                        workspace.error = (!source_errors.is_empty()).then(|| {
                            format!(
                                "Project created, but some audio files could not be added: {}",
                                source_errors.join("; ")
                            )
                        });
                    }
                    Err(error) => {
                        workspace.error = Some(format!("Could not create project: {error}"));
                    }
                }
                cx.notify();
            })?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn pick_audio_files(&mut self, cx: &mut Context<Self>) {
        let existing_project = self.selected.clone();
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: true,
            prompt: Some("Select lecture audio files".into()),
        });
        cx.spawn(async move |this, cx| {
            let picked = receiver.await;
            let outcome = match picked {
                Ok(Ok(Some(paths))) if !paths.is_empty() => {
                    let result = cx
                        .background_spawn(async move {
                            let project_path = if let Some(project_path) = existing_project {
                                project_path
                            } else {
                                let first_name = paths
                                    .first()
                                    .and_then(|path| path.file_stem())
                                    .map(|name| name.to_string_lossy().into_owned())
                                    .filter(|name| !name.trim().is_empty())
                                    .unwrap_or_else(|| "Lecture recording".to_owned());
                                create_project("projects", &first_name)
                                    .map_err(|error| error.to_string())?
                                    .path
                            };
                            for path in paths {
                                add_audio_source(&project_path, path, true)
                                    .map_err(|error| error.to_string())?;
                            }
                            Ok::<PathBuf, String>(project_path)
                        })
                        .await;
                    result.map(Some)
                }
                Ok(Ok(_)) => Ok(None),
                Ok(Err(error)) => Err(format!("Could not open audio picker: {error}")),
                Err(error) => Err(format!("Could not read audio selection: {error}")),
            };
            let update_result: gpui::Result<()> = this.update(cx, |workspace, cx| {
                match outcome {
                    Ok(Some(project_path)) => {
                        if workspace.selected.as_ref() != Some(&project_path) {
                            workspace.export_output_dir = None;
                        }
                        workspace.selected = Some(project_path);
                        workspace.page = Page::Overview;
                        workspace.error = None;
                        workspace.load_projects();
                    }
                    Ok(None) => {}
                    Err(error) => {
                        workspace.load_projects();
                        workspace.error = Some(error);
                    }
                }
                cx.notify();
            });
            update_result?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn relink_missing_source(&mut self, source_id: String, cx: &mut Context<Self>) {
        let Some(project_path) = self.selected.clone() else {
            self.error = Some("Select a project before restoring its audio source.".to_owned());
            cx.notify();
            return;
        };
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Locate the original audio file".into()),
        });
        cx.spawn(async move |this, cx| {
            let outcome = match receiver.await {
                Ok(Ok(Some(paths))) => match paths.into_iter().next() {
                    Some(replacement_path) => {
                        let operation_project = project_path.clone();
                        cx.background_spawn(async move {
                            relink_audio_source(&operation_project, &source_id, &replacement_path)
                                .map(|source| source.original_name)
                                .map_err(|error| error.to_string())
                        })
                        .await
                        .map(Some)
                    }
                    None => Ok(None),
                },
                Ok(Ok(None)) => Ok(None),
                Ok(Err(error)) => Err(format!("Could not open audio picker: {error}")),
                Err(error) => Err(format!("Could not read audio selection: {error}")),
            };
            let update_result: gpui::Result<()> = this.update(cx, |workspace, cx| {
                if workspace.selected.as_ref() == Some(&project_path) {
                    match outcome {
                        Ok(Some(name)) => {
                            workspace.error = Some(format!(
                                "Restored {name}; transcript and run history remain linked."
                            ));
                        }
                        Ok(None) => {}
                        Err(error) => workspace.error = Some(error),
                    }
                    cx.notify();
                }
            });
            update_result?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn pick_model_and_start_run(
        &mut self,
        resume_run_id: Option<String>,
        range_ms: Option<(i64, i64)>,
        cx: &mut Context<Self>,
    ) {
        if self.run_active {
            self.error = Some("A transcription run is already active.".to_owned());
            cx.notify();
            return;
        }
        if let Some(run_id) = resume_run_id.as_deref()
            && let Some(model_path) = self
                .runs
                .iter()
                .find(|run| run.id.as_str() == run_id)
                .and_then(|run| run.model_artifact_path.as_deref())
                .map(PathBuf::from)
                .filter(|path| path.is_file())
        {
            self.start_run(model_path, resume_run_id, range_ms, cx);
            return;
        }
        let saved_engine_id = resume_run_id.as_deref().and_then(|run_id| {
            self.runs
                .iter()
                .find(|run| run.id.as_str() == run_id)
                .and_then(|run| run.engine_id.as_deref())
        });
        let runtime = self
            .effective_config
            .as_ref()
            .map_or(Runtime::Auto, |config| config.model.runtime);
        let use_http = if saved_engine_id.is_some() {
            run_uses_http_asr(runtime, saved_engine_id)
        } else {
            match self.global_engine {
                InferenceEngineChoice::Http => true,
                InferenceEngineChoice::Automatic => runtime == Runtime::Http,
                _ => false,
            }
        };
        if use_http {
            self.start_run(PathBuf::new(), resume_run_id, range_ms, cx);
            return;
        }
        let configured_model_id = resume_run_id
            .as_deref()
            .and_then(|run_id| self.runs.iter().find(|run| run.id.as_str() == run_id))
            .and_then(|run| run.model_id.as_deref())
            .or_else(|| {
                self.effective_config
                    .as_ref()
                    .and_then(|config| config.model.model_id.as_deref())
            })
            .map(str::to_owned);
        let auto_tinyasr_model_id = (self.global_engine == InferenceEngineChoice::TinyAsr)
            .then(|| {
                self.model_catalog.as_ref().and_then(|catalog| {
                    let language = self
                        .effective_config
                        .as_ref()
                        .and_then(|config| config.model.language.as_deref());
                    models_page::preferred_tinyasr_variant_id(
                        &catalog.variants,
                        language,
                        configured_model_id.as_deref(),
                    )
                })
            })
            .flatten();
        if configured_model_id.is_none()
            && let Some(model_id) = auto_tinyasr_model_id.as_deref()
        {
            self.update_project_config(cx, |config| {
                config.model.model_id = Some(model_id.to_owned());
                config.model.runtime = Runtime::Auto;
            });
            self.notice = Some(format!(
                "Selected {model_id} automatically for the project language. TinyASR uses CPU."
            ));
        }
        let configured_model_id = configured_model_id.or(auto_tinyasr_model_id);
        if let Some(variant_id) = configured_model_id.as_deref()
            && let Some(variant) = self.model_catalog.as_ref().and_then(|catalog| {
                catalog
                    .variants
                    .iter()
                    .find(|variant| variant.id == variant_id)
            })
            && (!self.global_engine.matches_adapter(variant.adapter)
                || !model_variants_for_device(&self.global_device)
                    .iter()
                    .any(|candidate| candidate.id == variant_id))
        {
            self.run_model_picker_open = true;
            self.page = Page::Runs;
            self.error = Some(format!(
                "{variant_id} is incompatible with the global engine or device. Choose a compatible model in Run Center."
            ));
            cx.notify();
            return;
        }
        if let Some(variant_id) = configured_model_id.as_deref()
            && self.global_engine != InferenceEngineChoice::Http
            && catalog_contains_model(self.model_catalog.as_ref(), variant_id)
        {
            let Some(project_path) = self.selected.clone() else {
                self.error = Some("Select a project before starting a run.".to_owned());
                cx.notify();
                return;
            };
            self.fetch_model_for_run(
                variant_id.to_owned(),
                Some(PendingModelRun {
                    project_path,
                    resume_run_id,
                    range_ms,
                }),
                cx,
            );
            return;
        }
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Select a local model artifact".into()),
        });
        cx.spawn(async move |this, cx| {
            let result = receiver.await;
            let update_result: gpui::Result<()> = this.update(cx, |workspace, cx| match result {
                Ok(Ok(Some(paths))) => {
                    if let Some(model_path) = paths.into_iter().next() {
                        workspace.start_run(model_path, resume_run_id, range_ms, cx);
                    }
                }
                Ok(Ok(None)) => {}
                Ok(Err(error)) => {
                    workspace.error = Some(format!("Could not open model picker: {error}"))
                }
                Err(error) => {
                    workspace.error = Some(format!("Could not read model selection: {error}"))
                }
            });
            update_result?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn pause_active_run(&mut self, cx: &mut Context<Self>) {
        if let Some(control) = &self.run_control {
            control.pause();
            self.error = Some(
                "Pause requested; it will take effect after the current chunk is saved.".to_owned(),
            );
        }
        cx.notify();
    }

    fn cancel_active_run(&mut self, cx: &mut Context<Self>) {
        if let Some(control) = &self.run_control {
            control.cancel();
            self.error = Some(CANCEL_REQUESTED_STATUS.to_owned());
        }
        cx.notify();
    }

    fn inspect_run(&mut self, project_path: &Path, run_id: &str, cx: &mut Context<Self>) {
        match run_detail_snapshot(project_path, run_id) {
            Ok(detail) => {
                self.selected_run = Some(detail);
                self.error = None;
            }
            Err(error) => {
                self.error = Some(format!("Could not load run details: {error}"));
            }
        }
        cx.notify();
    }

    fn rerun_chunk_range(
        &mut self,
        source_digest: &str,
        start_ms: i64,
        end_ms: i64,
        cx: &mut Context<Self>,
    ) {
        if self.run_active {
            self.error = Some("Wait for the active run before starting another range.".to_owned());
            cx.notify();
            return;
        }
        if start_ms < 0 || end_ms <= start_ms {
            self.error = Some("The saved chunk has an invalid time range.".to_owned());
            cx.notify();
            return;
        }
        let source = self
            .snapshot
            .as_ref()
            .and_then(|snapshot| source_for_run(&snapshot.sources, source_digest));
        let Some(source_id) = source.map(|source| source.id.as_str().to_owned()) else {
            self.error = Some("The source for this chunk is no longer in the project.".to_owned());
            cx.notify();
            return;
        };
        if self
            .snapshot
            .as_ref()
            .is_some_and(|snapshot| snapshot.unavailable_source_ids.contains(&source_id))
        {
            self.error =
                Some("Relink the missing audio source before re-running this range.".to_owned());
            cx.notify();
            return;
        }
        self.selected_source_id = Some(source_id);
        self.range_start_seconds = Some(start_ms as f64 / 1000.0);
        self.range_end_seconds = Some(end_ms as f64 / 1000.0);
        self.loop_range_enabled = false;
        self.page = Page::Audio;
        self.pick_model_and_start_run(None, Some((start_ms, end_ms)), cx);
    }

    fn start_run(
        &mut self,
        model_path: PathBuf,
        resume_run_id: Option<String>,
        range_ms: Option<(i64, i64)>,
        cx: &mut Context<Self>,
    ) {
        let Some(project_path) = self.selected.clone() else {
            self.error = Some("Create or select a project before starting a run.".to_owned());
            cx.notify();
            return;
        };
        let previous_run = resume_run_id
            .as_ref()
            .and_then(|run_id| self.runs.iter().find(|run| run.id.as_str() == run_id));
        let source = if let Some(run) = previous_run {
            self.snapshot
                .as_ref()
                .and_then(|snapshot| source_for_run(&snapshot.sources, &run.source_digest))
        } else {
            self.current_source()
        };
        let source_ids: Vec<String> = if previous_run.is_some() {
            source
                .map(|source| vec![source.id.as_str().to_owned()])
                .unwrap_or_default()
        } else if range_ms.is_some() {
            self.selected_source_id.iter().cloned().collect()
        } else {
            self.snapshot
                .as_ref()
                .into_iter()
                .flat_map(|snapshot| snapshot.sources.iter())
                .filter(|source| self.run_source_selection.contains(source.id.as_str()))
                .map(|source| source.id.as_str().to_owned())
                .collect()
        };
        if source_ids.is_empty() {
            self.error = if previous_run.is_some() {
                Some("The source for this saved run is no longer in the project.".to_owned())
            } else {
                Some("Select at least one project audio file before starting a run.".to_owned())
            };
            cx.notify();
            return;
        }
        let Some(config) = self.effective_config.as_ref() else {
            self.error =
                Some("Resolve the effective configuration before starting a run.".to_owned());
            cx.notify();
            return;
        };
        let file_name = model_path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let catalog_entry = self.model_catalog.as_ref().and_then(|catalog| {
            catalog
                .variants
                .iter()
                .find(|variant| variant.file_name == file_name)
        });
        let discovered_backend =
            saved_run_backend(previous_run.and_then(|run| run.engine_id.as_deref()))
                .or_else(|| {
                    catalog_entry.map(|variant| match variant.adapter {
                        ModelAdapter::WhisperCpp => AsrBackend::WhisperCpp,
                        ModelAdapter::Wavo => AsrBackend::Wavo,
                        ModelAdapter::TranscribeCpp => AsrBackend::TranscribeCpp,
                        ModelAdapter::TinyAsr => AsrBackend::TinyAsr,
                    })
                })
                .or_else(|| {
                    model_path
                        .extension()
                        .and_then(|extension| match extension.to_str() {
                            Some("bin" | "ggml") => Some(AsrBackend::WhisperCpp),
                            Some("gguf") => Some(AsrBackend::Wavo),
                            Some("gz") => Some(AsrBackend::TinyAsr),
                            _ => None,
                        })
                })
                .unwrap_or(AsrBackend::Wavo);
        let backend = previous_run.map(|_| discovered_backend).unwrap_or_else(|| {
            self.global_engine
                .backend()
                .unwrap_or_else(|| backend_for_runtime(config.model.runtime, discovered_backend))
        });
        let model_id = previous_run
            .and_then(|run| run.model_id.clone())
            .or_else(|| model_id_for_artifact_path(&model_path, backend))
            .or_else(|| config.model.model_id.clone())
            .or_else(|| {
                model_path
                    .file_stem()
                    .map(|name| name.to_string_lossy().into_owned())
            })
            .unwrap_or_else(|| "local-model".to_owned());
        let device = if backend == AsrBackend::TinyAsr {
            if self.global_device != DevicePreference::Cpu {
                self.global_device = DevicePreference::Cpu;
                let _ = save_global_inference_preferences(self.global_engine, &self.global_device);
            }
            DevicePreference::Cpu
        } else {
            previous_run
                .and_then(|run| saved_run_device_preference(run.actual_device_json.as_deref()))
                .unwrap_or_else(|| self.global_device.clone())
        };
        let profile = previous_run
            .and_then(|run| run.profile.clone())
            .or_else(|| self.selected_profile.clone());
        let global_engine = self.global_engine;
        let control = RunControl::default();
        self.run_control = Some(control.clone());
        self.run_active = true;
        self.run_file_status = source_ids
            .iter()
            .map(|source_id| {
                let name = self
                    .snapshot
                    .as_ref()
                    .and_then(|snapshot| {
                        snapshot
                            .sources
                            .iter()
                            .find(|source| source.id.as_str() == source_id)
                    })
                    .map(|source| source.original_name.clone())
                    .unwrap_or_else(|| source_id.clone());
                (source_id.clone(), name, "Queued".to_owned())
            })
            .collect();
        self.error = None;
        self.notice = None;
        cx.notify();
        let refresh_project_path = project_path.clone();
        self.poll_run_history(project_path.clone(), cx);
        cx.spawn(async move |this, cx| {
            let mut failures = Vec::new();
            for (index, source_id) in source_ids.iter().enumerate() {
                if control.is_stopped() {
                    break;
                }
                this.update(cx, |workspace, cx| {
                    if let Some((_, _, status)) = workspace.run_file_status.get_mut(index) {
                        *status = "Processing".to_owned();
                    }
                    cx.notify();
                })?;
                let run_project_path = project_path.clone();
                let source_id = source_id.clone();
                let run_model_path = model_path.clone();
                let run_model_id = model_id.clone();
                let run_profile = profile.clone();
                let run_device = device.clone();
                let run_control = control.clone();
                let run_id = if index == 0 {
                    resume_run_id.clone()
                } else {
                    None
                };
                let runtime_override = if run_id.is_some() {
                    None
                } else {
                    match global_engine {
                        InferenceEngineChoice::Automatic => None,
                        InferenceEngineChoice::Http => Some(Runtime::Http),
                        _ => Some(Runtime::Auto),
                    }
                };
                let result = cx
                    .background_spawn(async move {
                        let request = RunRequest {
                            project_path: &run_project_path,
                            source_id: Some(&source_id),
                            model_path: &run_model_path,
                            model_id: &run_model_id,
                            backend,
                            runtime_override,
                            profile: run_profile.as_deref(),
                            language_override: None,
                            device: run_device,
                            resume_run_id: run_id.as_deref(),
                        };
                        match range_ms {
                            Some(range) => {
                                transcribe_range_with_control(request, range, &run_control)
                            }
                            None => transcribe_source_with_control(request, &run_control),
                        }
                        .map(|summary| summary.run)
                        .map_err(|error| error.to_string())
                    })
                    .await;
                let status = match result {
                    Ok(run) => format!(
                        "{} · run {}",
                        match run.state.as_str() {
                            "complete" | "completed" => "Completed",
                            "failed" => "Failed",
                            "paused" => "Paused",
                            "cancelled" => "Cancelled",
                            _ => "Finished",
                        },
                        &run.id.as_str()[..8.min(run.id.as_str().len())]
                    ),
                    Err(error) => {
                        if control.is_cancelled() {
                            format!("Cancelled · {error}")
                        } else if control.is_stopped() {
                            format!("Paused · {error}")
                        } else {
                            failures.push(error.clone());
                            format!("Failed · {error}")
                        }
                    }
                };
                this.update(cx, |workspace, cx| {
                    if let Some((_, _, file_status)) = workspace.run_file_status.get_mut(index) {
                        *file_status = status;
                    }
                    cx.notify();
                })?;
            }
            if control.is_cancelled() {
                this.update(cx, |workspace, cx| {
                    for (_, _, status) in workspace
                        .run_file_status
                        .iter_mut()
                        .filter(|(_, _, status)| status == "Queued")
                    {
                        *status = "Cancelled".to_owned();
                    }
                    cx.notify();
                })?;
            }
            let update_result: gpui::Result<()> = this.update(cx, |workspace, cx| {
                workspace.run_active = false;
                workspace.run_control = None;
                if workspace.selected.as_ref() != Some(&refresh_project_path) {
                    cx.notify();
                    return;
                }
                let completed = workspace.run_file_status.iter().filter(|(_, _, status)| status.starts_with("Completed")).count();
                let failed = workspace.run_file_status.iter().filter(|(_, _, status)| status.starts_with("Failed")).count();
                let cancelled = workspace.run_file_status.iter().filter(|(_, _, status)| status.starts_with("Cancelled")).count();
                let queued = workspace.run_file_status.iter().filter(|(_, _, status)| status == "Queued").count();
                let outcome = if control.is_cancelled() {
                    "File batch cancelled"
                } else if control.is_stopped() {
                    "File batch paused"
                } else {
                    "File batch finished"
                };
                workspace.notice = Some(format!("{outcome} · {completed} completed · {failed} failed · {cancelled} cancelled · {queued} queued"));
                workspace.error = (!failures.is_empty()).then(|| failures.join("; "));
                cx.notify();
            });
            update_result?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn poll_run_history(&self, project_path: PathBuf, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(std::time::Duration::from_millis(400))
                    .await;
                let path = project_path.clone();
                let runs = cx.background_spawn(async move { list_runs(path) }).await;
                let keep_polling = this.update(cx, |workspace, cx| {
                    if !workspace.run_active {
                        return false;
                    }
                    match runs {
                        Ok(runs) => workspace.runs = runs,
                        Err(error) => {
                            workspace.error =
                                Some(format!("Could not refresh active run status: {error}"))
                        }
                    }
                    cx.notify();
                    true
                })?;
                if !keep_polling {
                    break;
                }
            }
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn pick_export_output_dir(&mut self, cx: &mut Context<Self>) {
        if self.export_active {
            return;
        }
        let Some(expected_project) = self.selected.clone() else {
            return;
        };
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Choose transcript export folder".into()),
        });
        cx.spawn(async move |this, cx| {
            let picked = receiver.await;
            this.update(cx, |workspace, cx| {
                if workspace.selected.as_ref() != Some(&expected_project) {
                    return;
                }
                match picked {
                    Ok(Ok(Some(paths))) => {
                        if let Some(path) = paths.into_iter().next() {
                            workspace.export_output_dir = Some(path);
                            workspace.export_status = Some("Export folder updated.".to_owned());
                            workspace.error = None;
                        }
                    }
                    Ok(Ok(None)) => {}
                    Ok(Err(error)) => {
                        workspace.error =
                            Some(format!("Could not open export folder picker: {error}"));
                    }
                    Err(error) => {
                        workspace.error =
                            Some(format!("Could not read export folder selection: {error}"));
                    }
                }
                cx.notify();
            })?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn load_snapshot(&mut self) {
        self.reset_speech_ratio();
        self.runs.clear();
        self.selected_run = None;
        self.exports.clear();
        self.selected_export_revision = None;
        self.export_source_selection = None;
        self.effective_config = None;
        self.project_config = None;
        self.global_defaults = effective_config(None).ok();
        self.revisions.clear();
        self.revision_diff = None;
        self.transcript_range_filter = None;
        self.transcript_review_filter = false;
        self.transcript_doubtful_word_filter = false;
        self.transcript_flagged_filter = false;
        self.transcript_unresolved_filter = false;
        self.transcript_speaker_filter = None;
        self.review_items.clear();
        self.transcript = None;
        self.selected_segment_id = None;
        self.segment_offset = 0;
        self.edit_buffer = None;
        self.edit_history = RevisionEditHistoryState {
            can_undo: false,
            can_redo: false,
        };
        self.waveform = None;
        self.waveforms_by_source.clear();
        self.waveform_errors.clear();
        self.waveform_generation = self.waveform_generation.wrapping_add(1);
        self.waveform_path = None;
        self.waveform_loading = false;
        self.playhead_seconds = 0.0;
        self.playback = None;
        self.range_start_seconds = None;
        self.range_end_seconds = None;
        self.loop_range_enabled = false;
        self.snapshot = self
            .selected
            .as_ref()
            .and_then(|path| match workspace_snapshot(path) {
                Ok(snapshot) => Some(snapshot),
                Err(error) => {
                    self.error = Some(format!("Could not load project overview: {error}"));
                    None
                }
            });
        if !self.run_source_selection_initialized {
            self.run_source_selection = self
                .snapshot
                .as_ref()
                .into_iter()
                .flat_map(|snapshot| snapshot.sources.iter())
                .map(|source| source.id.as_str().to_owned())
                .collect();
            self.run_source_selection_initialized = true;
        } else if let Some(snapshot) = &self.snapshot {
            self.run_source_selection.retain(|id| {
                snapshot
                    .sources
                    .iter()
                    .any(|source| source.id.as_str() == id)
            });
        }
        self.selected_source_id = self
            .selected_source_id
            .as_deref()
            .and_then(|selected_id| {
                self.snapshot.as_ref().and_then(|snapshot| {
                    snapshot
                        .sources
                        .iter()
                        .find(|source| source.id.as_str() == selected_id)
                })
            })
            .or_else(|| {
                self.snapshot
                    .as_ref()
                    .and_then(|snapshot| snapshot.sources.first())
            })
            .map(|source| source.id.as_str().to_owned());
        if let Some(path) = &self.selected {
            self.diagnostics = Some(doctor_report());
            self.model_catalog = Some(model_catalog());
            self.profiles = profile_catalog();
            match project_effective_config(path, self.selected_profile.as_deref()) {
                Ok(config) => self.effective_config = Some(config),
                Err(error) => {
                    self.error = Some(format!(
                        "Could not resolve effective configuration: {error}"
                    ))
                }
            }
            match project_effective_config(path, None) {
                Ok(config) => self.project_config = Some(config),
                Err(error) => {
                    self.error = Some(format!("Could not load project overrides: {error}"))
                }
            }
            match list_runs(path) {
                Ok(runs) => self.runs = runs,
                Err(error) => self.error = Some(format!("Could not load run history: {error}")),
            }
            match export_history(path) {
                Ok(exports) => self.exports = exports,
                Err(error) => self.error = Some(format!("Could not load export history: {error}")),
            }
            match revision_catalog(path) {
                Ok(revisions) => {
                    self.revisions = revisions;
                    self.selected_export_revision = self
                        .revisions
                        .iter()
                        .find(|revision| revision.status == "published")
                        .or_else(|| self.revisions.first())
                        .map(|revision| revision.id.as_str().to_owned());
                    if let Some(revision) = self.revisions.first() {
                        match revision_snapshot(path, revision.id.as_str()) {
                            Ok(snapshot) => self.transcript = Some(snapshot),
                            Err(error) => {
                                self.error = Some(format!("Could not load transcript: {error}"))
                            }
                        }
                        match revision_review_items(path, revision.id.as_str()) {
                            Ok(items) => self.review_items = items,
                            Err(error) => {
                                self.error = Some(format!("Could not load review notes: {error}"))
                            }
                        }
                    }
                }
                Err(error) => {
                    self.error = Some(format!("Could not load transcript revisions: {error}"))
                }
            }
        }
        self.refresh_model_install_state();
        if let (Some(path), Some(revision_id)) = (
            self.selected.clone(),
            self.transcript
                .as_ref()
                .map(|snapshot| snapshot.revision.id.as_str().to_owned()),
        ) {
            self.refresh_edit_history(&path, &revision_id);
        }
    }

    fn update_project_config(
        &mut self,
        cx: &mut Context<Self>,
        update: impl FnOnce(&mut EffectiveConfig),
    ) {
        let Some(project_path) = self.selected.clone() else {
            self.error = Some("Select a project before changing its settings.".to_owned());
            cx.notify();
            return;
        };
        let Some(mut config) = self.project_config.clone() else {
            self.error = Some("Project settings are not available.".to_owned());
            cx.notify();
            return;
        };
        update(&mut config);
        match set_project_config(&project_path, &config) {
            Ok(()) => {
                self.project_config = Some(config.clone());
                self.error = None;
                match project_effective_config(&project_path, self.selected_profile.as_deref()) {
                    Ok(effective) => self.effective_config = Some(effective),
                    Err(error) => {
                        self.error = Some(format!(
                            "Saved override but profile resolution failed: {error}"
                        ))
                    }
                }
            }
            Err(error) => self.error = Some(format!("Could not save project setting: {error}")),
        }
        cx.notify();
    }

    fn available_global_engines(&self) -> Vec<InferenceEngineChoice> {
        let mut choices = vec![InferenceEngineChoice::Automatic];
        if let Some(catalog) = &self.model_catalog {
            for (adapter, choice) in [
                (ModelAdapter::Wavo, InferenceEngineChoice::Wavo),
                (ModelAdapter::WhisperCpp, InferenceEngineChoice::WhisperCpp),
                (
                    ModelAdapter::TranscribeCpp,
                    InferenceEngineChoice::TranscribeCpp,
                ),
                (ModelAdapter::TinyAsr, InferenceEngineChoice::TinyAsr),
            ] {
                if catalog
                    .runtimes
                    .iter()
                    .any(|runtime| runtime.adapter == adapter && runtime.build_enabled)
                {
                    choices.push(choice);
                }
            }
        }
        choices.push(InferenceEngineChoice::Http);
        choices
    }

    fn available_global_devices(&self) -> Vec<DevicePreference> {
        if self.global_engine == InferenceEngineChoice::TinyAsr {
            return vec![DevicePreference::Cpu];
        }
        let mut choices = vec![DevicePreference::Auto, DevicePreference::Cpu];
        let Some(catalog) = &self.model_catalog else {
            return choices;
        };
        if catalog.runtimes.iter().any(|runtime| {
            runtime.build_enabled
                && runtime
                    .compute_apis
                    .iter()
                    .any(|api| api.eq_ignore_ascii_case("vulkan"))
        }) {
            choices.push(DevicePreference::Vulkan { adapter_id: None });
        }
        if catalog.runtimes.iter().any(|runtime| {
            runtime.build_enabled
                && runtime
                    .compute_apis
                    .iter()
                    .any(|api| api.eq_ignore_ascii_case("cuda"))
        }) {
            choices.push(DevicePreference::Cuda { device_index: 0 });
        }
        choices
    }

    fn select_global_engine(&mut self, choice: InferenceEngineChoice, cx: &mut Context<Self>) {
        self.global_engine = choice;
        self.global_device = normalized_device_for_engine(choice, &self.global_device);
        self.save_global_preferences(cx);
    }

    fn select_global_device(&mut self, choice: DevicePreference, cx: &mut Context<Self>) {
        self.global_device = normalized_device_for_engine(self.global_engine, &choice);
        self.save_global_preferences(cx);
    }

    fn save_global_preferences(&mut self, cx: &mut Context<Self>) {
        match save_global_inference_preferences(self.global_engine, &self.global_device) {
            Ok(()) => {
                self.error = None;
                self.notice = Some(format!(
                    "Global inference: {} · {:?}",
                    self.global_engine.label(),
                    self.global_device
                ));
            }
            Err(error) => {
                self.error = Some(format!(
                    "Could not save global inference preferences: {error}"
                ));
            }
        }
        cx.notify();
    }

    fn activate_project_setting(&mut self, action: ProjectSettingAction, cx: &mut Context<Self>) {
        self.update_project_config(cx, |config| match action {
            ProjectSettingAction::PersianNormalization => {
                config.postprocess.persian_normalize = !config.postprocess.persian_normalize
            }
            ProjectSettingAction::WordTimestamps => {
                config.model.word_timestamps = !config.model.word_timestamps
            }
            ProjectSettingAction::ChunkTarget => {
                let target: f64 = if config.chunking.target_seconds < 45.0 {
                    60.0
                } else if config.chunking.target_seconds < 75.0 {
                    90.0
                } else {
                    30.0
                };
                config.chunking.target_seconds = target.min(config.chunking.max_seconds);
            }
            ProjectSettingAction::Parallelism => {
                config.chunking.parallel_chunks = match config.chunking.parallel_chunks {
                    0 | 1 => 2,
                    2 => 4,
                    _ => 1,
                }
            }
            ProjectSettingAction::Denoise => {
                config.denoise.enabled = !config.denoise.enabled;
                config.denoise.method = if config.denoise.enabled {
                    DenoiseMethod::SpectralGate
                } else {
                    DenoiseMethod::None
                };
            }
            ProjectSettingAction::DenoiseStrength => {
                let steps = [0.5_f32, 0.65, 0.8, 0.95];
                let current = steps
                    .iter()
                    .position(|step| (config.denoise.noise_reduction_strength - step).abs() < 0.01)
                    .unwrap_or(2);
                config.denoise.noise_reduction_strength = steps[(current + 1) % steps.len()];
            }
            ProjectSettingAction::Loudness => {
                config.denoise.loudness = match config.denoise.loudness {
                    Loudness::None => Loudness::Peak,
                    Loudness::Peak => Loudness::Rms,
                    Loudness::Rms => Loudness::Ebu,
                    Loudness::Ebu => Loudness::None,
                }
            }
            ProjectSettingAction::VadBackend => {
                config.chunking.vad_backend = match config.chunking.vad_backend {
                    VadBackend::Energy => VadBackend::None,
                    VadBackend::None | VadBackend::Silero => VadBackend::Energy,
                }
            }
            ProjectSettingAction::Language => {
                config.model.language = match config.model.language.as_deref() {
                    Some("fa") => Some("en".to_owned()),
                    Some("en") => None,
                    _ => Some("fa".to_owned()),
                }
            }
            ProjectSettingAction::Task => {
                config.model.task = match config.model.task {
                    lecturetron_config::Task::Transcribe => {
                        lecturetron_config::Task::TranslateToEnglish
                    }
                    lecturetron_config::Task::TranslateToEnglish => {
                        lecturetron_config::Task::Transcribe
                    }
                }
            }
            ProjectSettingAction::Fillers => {
                config.postprocess.remove_fillers = !config.postprocess.remove_fillers
            }
            ProjectSettingAction::Repeats => {
                config.postprocess.collapse_repeats = !config.postprocess.collapse_repeats
            }
            ProjectSettingAction::PersianDigits => {
                config.postprocess.persian_digits = !config.postprocess.persian_digits
            }
            ProjectSettingAction::HalfSpace => {
                config.postprocess.fix_half_space = !config.postprocess.fix_half_space
            }
            ProjectSettingAction::CaptionWidth => {
                config.export.max_chars_per_line = match config.export.max_chars_per_line {
                    32 => 42,
                    42 => 60,
                    _ => 32,
                }
            }
            ProjectSettingAction::CaptionLines => {
                config.export.max_lines_per_caption = match config.export.max_lines_per_caption {
                    1 => 2,
                    2 => 3,
                    _ => 1,
                }
            }
            ProjectSettingAction::CaptionDuration => {
                config.export.min_caption_duration_seconds =
                    match config.export.min_caption_duration_seconds {
                        value if value < 1.0 => 1.2,
                        value if value < 1.4 => 1.5,
                        _ => 0.8,
                    }
            }
            ProjectSettingAction::CaptionGap => {
                config.export.gap_seconds = match config.export.gap_seconds {
                    value if value < 0.05 => 0.1,
                    value if value < 0.2 => 0.25,
                    _ => 0.0,
                }
            }
            ProjectSettingAction::CaptionBothEnds => {
                config.export.write_both_ends = !config.export.write_both_ends
            }
        });
    }

    fn toggle_profile_preview(
        &mut self,
        project_path: &std::path::Path,
        profile_name: &str,
        cx: &mut Context<Self>,
    ) {
        let next_profile = if self.selected_profile.as_deref() == Some(profile_name) {
            None
        } else {
            Some(profile_name.to_owned())
        };
        match project_effective_config(project_path, next_profile.as_deref()) {
            Ok(config) => {
                self.selected_profile = next_profile;
                self.effective_config = Some(config);
                self.reset_speech_ratio();
                if self.page == Page::Overview {
                    self.analyze_speech_ratio(cx);
                }
                self.error = None;
            }
            Err(error) => self.error = Some(format!("Could not apply profile preview: {error}")),
        }
        cx.notify();
    }

    fn show_project_defaults(&mut self, project_path: &std::path::Path, cx: &mut Context<Self>) {
        match project_effective_config(project_path, None) {
            Ok(config) => {
                self.selected_profile = None;
                self.effective_config = Some(config);
                self.reset_speech_ratio();
                if self.page == Page::Overview {
                    self.analyze_speech_ratio(cx);
                }
                self.error = None;
            }
            Err(error) => self.error = Some(format!("Could not load project defaults: {error}")),
        }
        cx.notify();
    }

    fn save_selected_segment(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(path) = self.selected.clone() else {
            return;
        };
        let Some(transcript) = self.transcript.as_ref() else {
            return;
        };
        if transcript.revision.status != "draft" {
            self.error = Some("Create a draft revision before editing transcript text.".to_owned());
            return;
        }
        let revision_id = transcript.revision.id.as_str().to_owned();
        let Some(segment_id) = self.selected_segment_id.clone() else {
            return;
        };
        let Some(before_text) = transcript
            .segments
            .iter()
            .find(|segment| segment.id.as_str() == segment_id)
            .map(|segment| segment.text.clone())
        else {
            return;
        };
        let Some(buffer) = self.edit_buffer.clone() else {
            return;
        };
        let text = buffer.read(cx).value().to_string();
        if text == before_text {
            return;
        }
        match edit_revision_segment(&path, &revision_id, &segment_id, &text) {
            Ok(()) => match revision_snapshot(&path, &revision_id) {
                Ok(snapshot) => {
                    self.transcript = Some(snapshot);
                    self.revision_diff = None;
                    self.error = None;
                    self.refresh_edit_history(&path, &revision_id);
                    buffer.update(cx, |state, cx| state.set_value(text, window, cx));
                }
                Err(error) => {
                    self.error = Some(format!(
                        "Saved the segment but could not reload it: {error}"
                    ))
                }
            },
            Err(error) => self.error = Some(format!("Could not save segment: {error}")),
        }
    }

    fn undo_edit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(project_path) = self.selected.clone() else {
            return;
        };
        let Some(revision_id) = self
            .transcript
            .as_ref()
            .map(|snapshot| snapshot.revision.id.as_str().to_owned())
        else {
            return;
        };
        match undo_revision_edit(&project_path, &revision_id) {
            Ok(Some(segment_id)) => match revision_snapshot(&project_path, &revision_id) {
                Ok(snapshot) => {
                    if self.selected_segment_id.as_deref() == Some(segment_id.as_str())
                        && let Some(text) = snapshot
                            .segments
                            .iter()
                            .find(|segment| segment.id == segment_id)
                            .map(|segment| segment.text.clone())
                        && let Some(buffer) = &self.edit_buffer
                    {
                        buffer.update(cx, |state, cx| state.set_value(text, window, cx));
                    }
                    self.transcript = Some(snapshot);
                    self.revision_diff = None;
                    self.error = None;
                    self.refresh_edit_history(&project_path, &revision_id);
                }
                Err(error) => {
                    self.error = Some(format!("Undid text but could not reload revision: {error}"));
                }
            },
            Ok(None) => self.refresh_edit_history(&project_path, &revision_id),
            Err(error) => {
                self.error = Some(format!("Could not undo transcript edit: {error}"));
            }
        }
        cx.notify();
    }

    fn redo_edit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(project_path) = self.selected.clone() else {
            return;
        };
        let Some(revision_id) = self
            .transcript
            .as_ref()
            .map(|snapshot| snapshot.revision.id.as_str().to_owned())
        else {
            return;
        };
        match redo_revision_edit(&project_path, &revision_id) {
            Ok(Some(segment_id)) => match revision_snapshot(&project_path, &revision_id) {
                Ok(snapshot) => {
                    if self.selected_segment_id.as_deref() == Some(segment_id.as_str())
                        && let Some(text) = snapshot
                            .segments
                            .iter()
                            .find(|segment| segment.id == segment_id)
                            .map(|segment| segment.text.clone())
                        && let Some(buffer) = &self.edit_buffer
                    {
                        buffer.update(cx, |state, cx| state.set_value(text, window, cx));
                    }
                    self.transcript = Some(snapshot);
                    self.revision_diff = None;
                    self.error = None;
                    self.refresh_edit_history(&project_path, &revision_id);
                }
                Err(error) => {
                    self.error = Some(format!("Redid text but could not reload revision: {error}"));
                }
            },
            Ok(None) => self.refresh_edit_history(&project_path, &revision_id),
            Err(error) => {
                self.error = Some(format!("Could not redo transcript edit: {error}"));
            }
        }
        cx.notify();
    }

    fn restore_selected_segment(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(path) = self.selected.clone() else {
            return;
        };
        let Some(transcript) = self.transcript.as_ref() else {
            return;
        };
        let revision_id = transcript.revision.id.as_str().to_owned();
        if transcript.revision.status != "draft" {
            self.error = Some("Only a draft revision can be restored.".to_owned());
            return;
        }
        let Some(segment_id) = self.selected_segment_id.clone() else {
            return;
        };
        match restore_engine_segment(&path, &revision_id, &segment_id) {
            Ok(()) => match revision_snapshot(&path, &revision_id) {
                Ok(snapshot) => {
                    let Some(text) = snapshot
                        .segments
                        .iter()
                        .find(|segment| segment.id.as_str() == segment_id)
                        .map(|segment| segment.text.clone())
                    else {
                        self.error =
                            Some("The engine segment was not present in this revision.".to_owned());
                        return;
                    };
                    self.transcript = Some(snapshot);
                    self.revision_diff = None;
                    if let Some(buffer) = &self.edit_buffer {
                        buffer.update(cx, |state, cx| state.set_value(text, window, cx));
                    }
                    self.error = None;
                    self.refresh_edit_history(&path, &revision_id);
                }
                Err(error) => {
                    self.error = Some(format!(
                        "Restored the segment but could not reload it: {error}"
                    ))
                }
            },
            Err(error) => self.error = Some(format!("Could not restore engine text: {error}")),
        }
    }

    fn split_selected_segment(&mut self, cx: &mut Context<Self>) {
        let Some(project_path) = self.selected.clone() else {
            return;
        };
        let Some(transcript) = self.transcript.as_ref() else {
            return;
        };
        if transcript.revision.status != "draft" {
            self.error = Some("Create a draft revision before splitting a segment.".to_owned());
            cx.notify();
            return;
        }
        let Some(segment_id) = self.selected_segment_id.clone() else {
            return;
        };
        let Some(segment) = transcript
            .segments
            .iter()
            .find(|segment| segment.id.as_str() == segment_id)
        else {
            return;
        };
        let Some((left_text, right_text)) = split_text_midpoint(&segment.text) else {
            self.error = Some("A segment needs at least two words to split.".to_owned());
            cx.notify();
            return;
        };
        let revision_id = transcript.revision.id.as_str().to_owned();
        let split_seconds = (segment.start_seconds + segment.end_seconds) / 2.0;
        match split_revision_segment(
            &project_path,
            &revision_id,
            &segment_id,
            split_seconds,
            &left_text,
            &right_text,
        ) {
            Ok(right_id) => {
                self.selected_segment_id = Some(right_id.as_str().to_owned());
                self.edit_buffer = None;
                self.error = None;
            }
            Err(error) => self.error = Some(format!("Could not split segment: {error}")),
        }
        cx.notify();
    }

    fn merge_selected_with_next(&mut self, cx: &mut Context<Self>) {
        let Some(project_path) = self.selected.clone() else {
            return;
        };
        let Some(transcript) = self.transcript.as_ref() else {
            return;
        };
        if transcript.revision.status != "draft" {
            self.error = Some("Create a draft revision before merging segments.".to_owned());
            cx.notify();
            return;
        }
        let Some(index) = transcript
            .segments
            .iter()
            .position(|segment| self.selected_segment_id.as_deref() == Some(segment.id.as_str()))
        else {
            return;
        };
        let Some(next_segment) = transcript.segments.get(index + 1) else {
            self.error = Some("There is no following segment to merge.".to_owned());
            cx.notify();
            return;
        };
        let left_id = transcript.segments[index].id.as_str().to_owned();
        let right_id = next_segment.id.as_str().to_owned();
        let revision_id = transcript.revision.id.as_str().to_owned();
        match merge_revision_segments(&project_path, &revision_id, &left_id, &right_id) {
            Ok(()) => {
                self.selected_segment_id = Some(left_id);
                self.edit_buffer = None;
                self.error = None;
            }
            Err(error) => self.error = Some(format!("Could not merge segments: {error}")),
        }
        cx.notify();
    }

    fn delete_selected_segment(&mut self, cx: &mut Context<Self>) {
        let Some(project_path) = self.selected.clone() else {
            return;
        };
        let Some(transcript) = self.transcript.as_ref() else {
            return;
        };
        if transcript.revision.status != "draft" {
            self.error = Some("Create a draft revision before deleting a segment.".to_owned());
            cx.notify();
            return;
        }
        let Some(segment_id) = self.selected_segment_id.clone() else {
            return;
        };
        let revision_id = transcript.revision.id.as_str().to_owned();
        match delete_revision_segment(&project_path, &revision_id, &segment_id) {
            Ok(()) => {
                self.error = None;
            }
            Err(error) => self.error = Some(format!("Could not delete segment: {error}")),
        }
        cx.notify();
    }

    fn flag_selected_segment(&mut self, cx: &mut Context<Self>) {
        let Some(project_path) = self.selected.clone() else {
            return;
        };
        let Some(transcript) = self.transcript.as_ref() else {
            return;
        };
        if transcript.revision.status != "draft" {
            self.error = Some("Create a draft revision before adding review flags.".to_owned());
            cx.notify();
            return;
        }
        let Some(segment_id) = self.selected_segment_id.clone() else {
            return;
        };
        let revision_id = transcript.revision.id.as_str().to_owned();
        match add_revision_review_item(
            &project_path,
            &revision_id,
            &segment_id,
            "flag",
            "Needs manual review",
        ) {
            Ok(_) => {
                self.selected_segment_id = Some(segment_id);
                self.error = None;
            }
            Err(error) => self.error = Some(format!("Could not flag segment: {error}")),
        }
        cx.notify();
    }

    fn resolve_selected_review_items(&mut self, cx: &mut Context<Self>) {
        let (Some(project_path), Some(transcript), Some(segment_id)) = (
            self.selected.clone(),
            self.transcript.as_ref(),
            self.selected_segment_id.clone(),
        ) else {
            return;
        };
        let revision_id = transcript.revision.id.as_str().to_owned();
        match revision_review_items(&project_path, &revision_id) {
            Ok(items) => {
                let result = items
                    .iter()
                    .filter(|item| item.segment_id.as_str() == segment_id && !item.resolved)
                    .try_for_each(|item| {
                        resolve_revision_review_item(&project_path, &item.id, true)
                    });
                match result {
                    Ok(()) => {
                        self.selected_segment_id = Some(segment_id);
                        self.error = None;
                    }
                    Err(error) => {
                        self.error = Some(format!("Could not resolve review items: {error}"))
                    }
                }
            }
            Err(error) => self.error = Some(format!("Could not load review items: {error}")),
        }
        cx.notify();
    }

    fn add_note_selected_segment(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let note = self.review_note_input.read(cx).value().trim().to_owned();
        if note.is_empty() {
            self.error = Some("Enter a note before adding it to this segment.".to_owned());
            cx.notify();
            return;
        }
        let (Some(project_path), Some(transcript), Some(segment_id)) = (
            self.selected.clone(),
            self.transcript.as_ref(),
            self.selected_segment_id.clone(),
        ) else {
            return;
        };
        if transcript.revision.status != "draft" {
            self.error = Some("Create a draft revision before adding review notes.".to_owned());
            cx.notify();
            return;
        }
        let revision_id = transcript.revision.id.as_str().to_owned();
        match add_revision_review_item(&project_path, &revision_id, &segment_id, "note", &note) {
            Ok(_) => {
                self.error = None;
                match revision_review_items(&project_path, &revision_id) {
                    Ok(items) => self.review_items = items,
                    Err(error) => {
                        self.error = Some(format!("Note was saved but could not reload: {error}"))
                    }
                }
                self.review_note_input
                    .update(cx, |state, cx| state.set_value("", window, cx));
            }
            Err(error) => self.error = Some(format!("Could not add review note: {error}")),
        }
        cx.notify();
    }

    fn load_waveform(&mut self, cx: &mut Context<Self>) {
        let Some((current_source_id, current_source_path)) = self
            .current_source()
            .map(|source| (source.id.as_str().to_owned(), source.path.clone()))
        else {
            self.waveform = None;
            self.waveform_path = None;
            self.waveform_loading = false;
            self.error = Some("Add an audio source before opening the audio workspace.".to_owned());
            cx.notify();
            return;
        };
        let Some(project_path) = self.selected.clone() else {
            self.error = Some("Select a project before loading its audio.".to_owned());
            cx.notify();
            return;
        };
        self.waveform_path = Some(current_source_path);
        self.waveform = self.waveforms_by_source.get(&current_source_id).cloned();
        self.error = self
            .waveform_errors
            .get(&current_source_id)
            .map(|error| format!("Could not analyze audio waveform: {error}"));
        if self.waveform_loading {
            cx.notify();
            return;
        }
        let pending_sources: Vec<String> = self
            .snapshot
            .as_ref()
            .into_iter()
            .flat_map(|snapshot| snapshot.sources.iter())
            .filter(|source| !self.waveforms_by_source.contains_key(source.id.as_str()))
            .map(|source| source.id.as_str().to_owned())
            .collect();
        if pending_sources.is_empty() {
            cx.notify();
            return;
        }
        let generation = self.waveform_generation;
        self.waveform_loading = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let (sender, receiver) = mpsc::channel();
            let worker = cx.background_spawn(async move {
                for source_id in pending_sources {
                    let result =
                        project_waveform_snapshot(project_path.clone(), Some(&source_id), 250)
                            .map_err(|error| error.to_string());
                    if sender.send((source_id, result)).is_err() {
                        break;
                    }
                }
            });
            loop {
                cx.background_executor()
                    .timer(std::time::Duration::from_millis(35))
                    .await;
                let mut received = Vec::new();
                let mut disconnected = false;
                loop {
                    match receiver.try_recv() {
                        Ok(item) => received.push(item),
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => {
                            disconnected = true;
                            break;
                        }
                    }
                }
                let keep_loading = this.update(cx, |workspace, cx| {
                    if workspace.waveform_generation != generation {
                        return false;
                    }
                    for (source_id, result) in received {
                        match result {
                            Ok(waveform) => {
                                workspace.waveform_errors.remove(&source_id);
                                workspace
                                    .waveforms_by_source
                                    .insert(source_id.clone(), waveform.clone());
                                if workspace.selected_source_id.as_deref() == Some(&source_id) {
                                    workspace.waveform = Some(waveform);
                                    workspace.error = None;
                                }
                            }
                            Err(error) => {
                                workspace
                                    .waveform_errors
                                    .insert(source_id.clone(), error.clone());
                                if workspace.selected_source_id.as_deref() == Some(&source_id) {
                                    workspace.error =
                                        Some(format!("Could not analyze audio waveform: {error}"));
                                }
                            }
                        }
                    }
                    if disconnected {
                        workspace.waveform_loading = false;
                        if let Some(source_id) = workspace.selected_source_id.as_deref() {
                            workspace.waveform =
                                workspace.waveforms_by_source.get(source_id).cloned();
                            if workspace.waveform.is_none() {
                                workspace.error =
                                    workspace.waveform_errors.get(source_id).map(|error| {
                                        format!("Could not analyze audio waveform: {error}")
                                    });
                            }
                        }
                    }
                    cx.notify();
                    !disconnected
                })?;
                if !keep_loading {
                    break;
                }
            }
            worker.await;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn select_audio_position(&mut self, seconds: f64, window: &mut Window, cx: &mut Context<Self>) {
        self.playhead_seconds = seconds.max(0.0);
        if let Some(playback) = &self.playback {
            playback.seek(self.playhead_seconds);
        }
        let selected = self.transcript.as_ref().and_then(|snapshot| {
            snapshot
                .segments
                .iter()
                .enumerate()
                .find(|(_, segment)| {
                    segment.start_seconds <= self.playhead_seconds
                        && self.playhead_seconds < segment.end_seconds
                })
                .map(|(index, segment)| {
                    (
                        index,
                        segment.id.as_str().to_owned(),
                        segment.text.clone(),
                        snapshot.revision.status == "draft",
                    )
                })
        });
        if let Some((index, segment_id, text, editable)) = selected {
            if self.page == Page::Audio {
                self.segment_offset = segment_page_offset(index, AUDIO_SEGMENT_PAGE_SIZE);
            }
            self.selected_segment_id = Some(segment_id);
            self.selected_run = None;
            self.edit_buffer =
                editable.then(|| cx.new(|cx| InputState::new(window, cx).default_value(text)));
        } else {
            self.selected_segment_id = None;
            self.edit_buffer = None;
        }
        cx.notify();
    }

    fn toggle_playback(&mut self, cx: &mut Context<Self>) {
        if let Some(playback) = self.playback.as_ref()
            && !playback.is_finished()
        {
            let resume = !playback.is_playing();
            if !resume {
                playback.pause();
            } else {
                playback.play();
            }
            cx.notify();
            if resume {
                self.poll_playback(cx);
            }
            return;
        }
        let Some(project_path) = self.selected.clone() else {
            self.error = Some("Select a project before playing audio.".to_owned());
            cx.notify();
            return;
        };
        let Some(source_id) = self
            .current_source()
            .map(|source| source.id.as_str().to_owned())
        else {
            self.error = Some("Add an audio source before playing audio.".to_owned());
            cx.notify();
            return;
        };
        match project_source_path(&project_path, Some(&source_id)) {
            Ok(path) => {
                let start_seconds = if self
                    .playback
                    .as_ref()
                    .is_some_and(AudioPlayback::is_finished)
                {
                    0.0
                } else {
                    self.playhead_seconds
                };
                self.playback = Some(AudioPlayback::start(
                    path,
                    start_seconds,
                    self.playback_speed,
                ));
                if self.loop_range_enabled
                    && let Some((start, end)) = self.selected_range_seconds()
                    && let Some(playback) = &self.playback
                {
                    playback.set_loop_range(Some((start, end)));
                }
                self.playhead_seconds = start_seconds;
                self.error = None;
                cx.notify();
                self.poll_playback(cx);
            }
            Err(error) => {
                self.error = Some(format!("Could not resolve audio source: {error}"));
                cx.notify();
            }
        }
    }

    fn adjust_playback_speed(&mut self, delta: f32, cx: &mut Context<Self>) {
        self.playback_speed = (self.playback_speed + delta).clamp(0.5, 2.0);
        if let Some(playback) = &self.playback {
            playback.set_speed(self.playback_speed);
        }
        cx.notify();
    }

    fn cycle_playback_speed(&mut self, cx: &mut Context<Self>) {
        self.playback_speed = match self.playback_speed {
            speed if speed < 1.0 => 1.0,
            speed if speed < 1.25 => 1.25,
            speed if speed < 1.5 => 1.5,
            speed if speed < 2.0 => 2.0,
            _ => 0.75,
        };
        if let Some(playback) = &self.playback {
            playback.set_speed(self.playback_speed);
        }
        cx.notify();
    }

    fn mark_range_start(&mut self, cx: &mut Context<Self>) {
        self.range_start_seconds = Some(self.playhead_seconds);
        self.loop_range_enabled = false;
        if let Some(playback) = &self.playback {
            playback.set_loop_range(None);
        }
        cx.notify();
    }

    fn mark_range_end(&mut self, cx: &mut Context<Self>) {
        self.range_end_seconds = Some(self.playhead_seconds);
        self.loop_range_enabled = false;
        if let Some(playback) = &self.playback {
            playback.set_loop_range(None);
        }
        cx.notify();
    }

    fn clear_audio_range(&mut self, cx: &mut Context<Self>) {
        self.range_start_seconds = None;
        self.range_end_seconds = None;
        self.loop_range_enabled = false;
        if let Some(playback) = &self.playback {
            playback.set_loop_range(None);
        }
        cx.notify();
    }

    fn review_audio_range(&mut self, cx: &mut Context<Self>) {
        if let Some(range) = self.selected_range_seconds() {
            self.transcript_range_filter = Some(range);
            self.transcript_review_filter = false;
            self.segment_offset = 0;
            self.page = Page::Audio;
        }
        cx.notify();
    }

    fn start_audio_range_run(&mut self, cx: &mut Context<Self>) {
        let Some(range_ms) = self.selected_range_ms() else {
            self.error = Some("Mark both ends of a valid range before transcribing it.".to_owned());
            cx.notify();
            return;
        };
        self.page = Page::Runs;
        self.pick_model_and_start_run(None, Some(range_ms), cx);
    }

    fn toggle_range_loop(&mut self, cx: &mut Context<Self>) {
        let Some(range) = self.selected_range_seconds() else {
            self.error =
                Some("Mark both ends of a valid audio range before looping it.".to_owned());
            cx.notify();
            return;
        };
        self.loop_range_enabled = !self.loop_range_enabled;
        if let Some(playback) = &self.playback {
            playback.set_loop_range(self.loop_range_enabled.then_some(range));
        }
        self.error = None;
        cx.notify();
    }

    fn selected_range_seconds(&self) -> Option<(f64, f64)> {
        let (first, second) = (self.range_start_seconds?, self.range_end_seconds?);
        let start = first.min(second).max(0.0);
        let end = first.max(second);
        (end > start).then_some((start, end))
    }

    fn selected_range_ms(&self) -> Option<(i64, i64)> {
        let (start, end) = (self.range_start_seconds?, self.range_end_seconds?);
        let start_ms = (start.min(end) * 1000.0).round() as i64;
        let end_ms = (start.max(end) * 1000.0).round() as i64;
        (end_ms > start_ms).then_some((start_ms, end_ms))
    }

    fn poll_playback(&self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(std::time::Duration::from_millis(100))
                    .await;
                let keep_polling = this.update(cx, |workspace, cx| {
                    let Some(playback) = workspace.playback.as_ref() else {
                        return false;
                    };
                    if let Some(error) = playback.error() {
                        workspace.error = Some(error);
                        workspace.playback = None;
                        cx.notify();
                        return false;
                    }
                    workspace.playhead_seconds = playback.position_seconds();
                    let selected_segment = workspace.transcript.as_ref().and_then(|transcript| {
                        transcript
                            .segments
                            .iter()
                            .find(|segment| {
                                segment.start_seconds <= workspace.playhead_seconds
                                    && workspace.playhead_seconds < segment.end_seconds
                            })
                            .map(|segment| segment.id.as_str().to_owned())
                    });
                    if selected_segment != workspace.selected_segment_id
                        && workspace.edit_buffer.is_none()
                    {
                        workspace.selected_segment_id = selected_segment;
                        workspace.selected_run = None;
                        workspace.edit_buffer = None;
                    }
                    let keep_polling = playback.is_playing() && !playback.is_finished();
                    cx.notify();
                    keep_polling
                })?;
                if !keep_polling {
                    break;
                }
            }
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn text_input_has_focus(&self, window: &Window, cx: &App) -> bool {
        self.transcript_search_input
            .read(cx)
            .focus_handle(cx)
            .is_focused(window)
            || self
                .review_note_input
                .read(cx)
                .focus_handle(cx)
                .is_focused(window)
            || self
                .project_name_input
                .read(cx)
                .focus_handle(cx)
                .is_focused(window)
            || self
                .http_base_url_input
                .read(cx)
                .focus_handle(cx)
                .is_focused(window)
            || self
                .http_model_input
                .read(cx)
                .focus_handle(cx)
                .is_focused(window)
            || self
                .http_api_key_env_input
                .read(cx)
                .focus_handle(cx)
                .is_focused(window)
            || self
                .edit_buffer
                .as_ref()
                .is_some_and(|input| input.read(cx).focus_handle(cx).is_focused(window))
    }

    fn palette(&self) -> Palette {
        if self.dark {
            Palette::dark()
        } else {
            Palette::light()
        }
    }
}

fn global_preferences_path() -> Option<PathBuf> {
    if let Some(app_data) = std::env::var_os("APPDATA") {
        return Some(
            PathBuf::from(app_data)
                .join("LectureTron")
                .join("settings.json"),
        );
    }
    if cfg!(target_os = "macos") {
        return std::env::var_os("HOME").map(|home| {
            PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("LectureTron")
                .join("settings.json")
        });
    }
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
        .map(|base| base.join("lecturetron").join("settings.json"))
}

fn device_preference_label(device: &DevicePreference) -> String {
    match device {
        DevicePreference::Auto => "Automatic".to_owned(),
        DevicePreference::Cpu => "CPU".to_owned(),
        DevicePreference::Vulkan { adapter_id: None } => "Vulkan".to_owned(),
        DevicePreference::Vulkan {
            adapter_id: Some(adapter),
        } => format!("Vulkan · {adapter}"),
        DevicePreference::Cuda { device_index } => format!("CUDA · device {device_index}"),
    }
}

fn normalized_device_for_engine(
    engine: InferenceEngineChoice,
    device: &DevicePreference,
) -> DevicePreference {
    if engine == InferenceEngineChoice::TinyAsr {
        DevicePreference::Cpu
    } else {
        device.clone()
    }
}

fn load_global_inference_preferences() -> (InferenceEngineChoice, DevicePreference) {
    let defaults = (InferenceEngineChoice::Automatic, DevicePreference::Auto);
    let Some(path) = global_preferences_path() else {
        return defaults;
    };
    let Ok(contents) = fs::read_to_string(path) else {
        return defaults;
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&contents) else {
        return defaults;
    };
    let engine = value
        .get("inference_engine")
        .and_then(serde_json::Value::as_str)
        .map(InferenceEngineChoice::parse)
        .unwrap_or(defaults.0);
    let mut device = value
        .get("device")
        .cloned()
        .and_then(|value| serde_json::from_value::<DevicePreference>(value).ok())
        .unwrap_or(defaults.1);
    device = normalized_device_for_engine(engine, &device);
    (engine, device)
}

fn save_global_inference_preferences(
    engine: InferenceEngineChoice,
    device: &DevicePreference,
) -> std::io::Result<()> {
    let path = global_preferences_path()
        .ok_or_else(|| std::io::Error::other("no user configuration directory is available"))?;
    let parent = path
        .parent()
        .ok_or_else(|| std::io::Error::other("settings path has no parent directory"))?;
    fs::create_dir_all(parent)?;
    let contents = serde_json::to_vec_pretty(&serde_json::json!({
        "schema_version": 1,
        "inference_engine": engine.key(),
        "device": device,
    }))
    .map_err(std::io::Error::other)?;
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    fs::write(&temporary, contents)?;
    fs::rename(temporary, path)
}

fn sidebar_stat(c: Palette, label: &'static str, value: String) -> gpui::AnyElement {
    div()
        .p(px(8.))
        .bg(rgb(c.white))
        .border_1()
        .border_color(rgb(c.line))
        .child(
            div()
                .text_size(px(TYPE_MICRO))
                .text_color(rgb(c.muted))
                .child(label),
        )
        .child(div().mt(px(3.)).text_size(px(TYPE_META)).child(value))
        .into_any_element()
}

fn sidebar_nav_action(
    label: &'static str,
    page: Page,
    c: Palette,
    cx: &mut Context<Workspace>,
) -> gpui::AnyElement {
    div()
        .id(format!("sidebar-action-{label}"))
        .px(px(9.))
        .py(px(6.))
        .border_1()
        .border_color(rgb(c.line))
        .cursor_pointer()
        .focusable()
        .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
        .aria_label(label)
        .on_click(cx.listener(move |this, _, _, cx| this.navigate_to(page, cx)))
        .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
            if is_activation_key(&event.keystroke.key) {
                this.navigate_to(page, cx);
            }
        }))
        .child(label)
        .into_any_element()
}

impl Render for Workspace {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let colors = self.palette();
        let layout = WorkspaceLayout::for_width(window.viewport_size().width.as_f32());
        let title: SharedString = self
            .selected
            .as_ref()
            .and_then(|path| self.projects.iter().find(|project| &project.path == path))
            .map(|project| project.title.clone().into())
            .unwrap_or_else(|| "No project selected".into());

        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(colors.paper))
            .text_color(rgb(colors.ink))
            .text_size(px(TYPE_BODY))
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                if event.keystroke.key == "escape" && this.command_palette_open {
                    cx.stop_propagation();
                    this.command_palette_open = false;
                    cx.notify();
                    return;
                }
                if event.keystroke.key == "escape" && this.downloads_open {
                    cx.stop_propagation();
                    this.downloads_open = false;
                    cx.notify();
                    return;
                }
                if this.command_palette_open {
                    match event.keystroke.key.as_str() {
                        "arrowdown" => {
                            cx.stop_propagation();
                            let command_count =
                                PaletteCommand::matching(&this.command_palette_query).len();
                            if command_count > 0 {
                                this.command_palette_index =
                                    (this.command_palette_index + 1) % command_count;
                            }
                            cx.notify();
                            return;
                        }
                        "arrowup" => {
                            cx.stop_propagation();
                            let command_count =
                                PaletteCommand::matching(&this.command_palette_query).len();
                            if command_count > 0 {
                                this.command_palette_index = this
                                    .command_palette_index
                                    .checked_sub(1)
                                    .unwrap_or(command_count - 1);
                            }
                            cx.notify();
                            return;
                        }
                        "enter" => {
                            cx.stop_propagation();
                            if let Some((command, _)) =
                                PaletteCommand::matching(&this.command_palette_query)
                                    .get(this.command_palette_index)
                            {
                                this.run_palette_command(*command, cx);
                            }
                            return;
                        }
                        "backspace" => {
                            cx.stop_propagation();
                            this.command_palette_query.pop();
                            this.command_palette_index = 0;
                            cx.notify();
                            return;
                        }
                        "space"
                            if !event.keystroke.modifiers.control
                                && !event.keystroke.modifiers.platform =>
                        {
                            cx.stop_propagation();
                            this.command_palette_query.push(' ');
                            this.command_palette_index = 0;
                            cx.notify();
                            return;
                        }
                        _ => {}
                    }
                    if !event.keystroke.modifiers.control
                        && !event.keystroke.modifiers.platform
                        && event.keystroke.key.chars().count() == 1
                    {
                        cx.stop_propagation();
                        this.command_palette_query.push_str(&event.keystroke.key);
                        this.command_palette_index = 0;
                        cx.notify();
                        return;
                    }
                }
                let command =
                    event.keystroke.modifiers.control || event.keystroke.modifiers.platform;
                if !workspace_shortcut_allowed(
                    this.text_input_has_focus(window, cx),
                    command,
                    event.keystroke.key.as_str(),
                ) {
                    return;
                }
                if !command {
                    if this.page == Page::Audio {
                        let duration = this
                            .waveform
                            .as_ref()
                            .map_or(0.0, |waveform| waveform.duration_seconds);
                        if let Some(seconds) = audio_seek_target(
                            event.keystroke.key.as_str(),
                            this.playhead_seconds,
                            duration,
                        ) {
                            cx.stop_propagation();
                            this.select_audio_position(seconds, window, cx);
                            return;
                        }
                        match event.keystroke.key.as_str() {
                            "space" => {
                                cx.stop_propagation();
                                this.toggle_playback(cx);
                                return;
                            }
                            "[" => {
                                cx.stop_propagation();
                                this.adjust_playback_speed(-0.25, cx);
                                return;
                            }
                            "]" => {
                                cx.stop_propagation();
                                this.adjust_playback_speed(0.25, cx);
                                return;
                            }
                            "l" => {
                                cx.stop_propagation();
                                this.toggle_range_loop(cx);
                                return;
                            }
                            _ => {}
                        }
                    }
                    return;
                }
                if let Some(page) = Page::from_shortcut_key(event.keystroke.key.as_str()) {
                    cx.stop_propagation();
                    this.navigate_to(page, cx);
                    return;
                }
                match event.keystroke.key.as_str() {
                    "s" => {
                        cx.stop_propagation();
                        this.save_selected_segment(window, cx);
                        cx.notify();
                    }
                    "z" if event.keystroke.modifiers.shift => {
                        cx.stop_propagation();
                        this.redo_edit(window, cx);
                    }
                    "z" => {
                        cx.stop_propagation();
                        this.undo_edit(window, cx);
                    }
                    "y" => {
                        cx.stop_propagation();
                        this.redo_edit(window, cx);
                    }
                    "e" => {
                        cx.stop_propagation();
                        this.page = Page::Exports;
                        cx.notify();
                    }
                    "p" => {
                        cx.stop_propagation();
                        this.command_palette_open = !this.command_palette_open;
                        this.command_palette_index = 0;
                        this.command_palette_query.clear();
                        cx.notify();
                    }
                    _ => {}
                }
            }))
            .child(self.render_topbar(colors, title, layout, cx))
            .child(div().h(px(1.)).bg(rgb(colors.rule)))
            .child(
                div()
                    .flex_1()
                    .flex()
                    .min_h_0()
                    .child(self.render_rail(colors, cx))
                    .when(self.explorer_open && !layout.compact, |this| {
                        this.child(self.render_explorer(colors, cx))
                    })
                    .child(self.render_page(colors, layout, window, cx))
                    .when(
                        self.inspector_open
                            && !layout.compact
                            && self.inspector_is_contextual_for_page()
                            && self.inspector_has_context(),
                        |this| {
                            this.child(self.render_inspector(colors, layout.inspector_width, cx))
                        },
                    ),
            )
            .child(self.render_status(colors, cx))
            .when(self.command_palette_open, |this| {
                this.child(self.render_command_palette(colors, cx))
            })
            .when(self.downloads_open, |this| {
                this.child(self.render_downloads_panel(colors, cx))
            })
    }
}

impl Workspace {
    fn render_topbar(
        &self,
        c: Palette,
        title: SharedString,
        layout: WorkspaceLayout,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .h(px(BAR_HEIGHT))
            .flex()
            .items_center()
            .gap(px(12.))
            .px(px(12.))
            .bg(rgb(c.chrome))
            .child(
                div()
                    .font_weight(FontWeight::BOLD)
                    .text_color(rgb(c.blue))
                    .child("LECTURETRON"),
            )
            .child(div().w(px(1.)).h(px(20.)).bg(rgb(c.line)))
            .child(div().text_color(rgb(c.muted)).child(title))
            .child(div().w(px(1.)).h(px(20.)).bg(rgb(c.line)))
            .child(div().child(self.page.title()))
            .child(
                div()
                    .id("toggle-downloads-panel")
                    .debug_selector(|| "toggle-downloads-panel".to_owned())
                    .px(px(10.))
                    .py(px(6.))
                    .border_1()
                    .border_color(rgb(if self.downloads_open { c.blue } else { c.line }))
                    .bg(rgb(if self.model_fetch_active {
                        c.selected
                    } else {
                        c.chrome
                    }))
                    .cursor_pointer()
                    .focusable()
                    .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                    .aria_label(if self.model_fetch_active {
                        "Open downloads panel; a model download is active"
                    } else {
                        "Open downloads panel"
                    })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.downloads_open = !this.downloads_open;
                        cx.notify();
                    }))
                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                        if is_activation_key(&event.keystroke.key) {
                            this.downloads_open = !this.downloads_open;
                            cx.notify();
                        }
                    }))
                    .child(if self.model_fetch_active {
                        format!(
                            "Downloads · {} active · {} queued",
                            self.model_download_queue
                                .iter()
                                .filter(|item| item.state == ModelQueueState::Active)
                                .count(),
                            self.model_download_queue
                                .iter()
                                .filter(|item| item.state == ModelQueueState::Queued)
                                .count(),
                        )
                    } else if self
                        .model_download_queue
                        .iter()
                        .any(|item| item.state == ModelQueueState::Queued)
                    {
                        format!(
                            "Downloads · {} queued",
                            self.model_download_queue
                                .iter()
                                .filter(|item| item.state == ModelQueueState::Queued)
                                .count(),
                        )
                    } else {
                        "Downloads".to_owned()
                    }),
            )
            .child(div().flex_1())
            .child(
                div()
                    .id("toggle-theme")
                    .px(px(9.))
                    .h(px(CONTROL_SMALL_HEIGHT))
                    .items_center()
                    .border_1()
                    .border_color(rgb(c.line))
                    .cursor_pointer()
                    .focusable()
                    .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                    .aria_label(if self.dark {
                        "Switch to light theme"
                    } else {
                        "Switch to dark theme"
                    })
                    .text_size(px(TYPE_MICRO))
                    .on_click(cx.listener(|this, _, _, cx| this.toggle_theme(cx)))
                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                        if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                            this.toggle_theme(cx);
                        }
                    }))
                    .child(if self.dark { "Light" } else { "Dark" }),
            )
            .when(!layout.compact, |this| {
                this.child(
                    div()
                        .id("toggle-explorer")
                        .px(px(9.))
                        .py(px(5.))
                        .border_1()
                        .border_color(rgb(c.line))
                        .cursor_pointer()
                        .focusable()
                        .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                        .aria_label(if self.explorer_open {
                            "Hide projects panel"
                        } else {
                            "Show projects panel"
                        })
                        .text_size(px(TYPE_MICRO))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.explorer_open = !this.explorer_open;
                            cx.notify();
                        }))
                        .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                            if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                this.explorer_open = !this.explorer_open;
                                cx.notify();
                            }
                        }))
                        .child(if self.explorer_open {
                            "Hide projects"
                        } else {
                            "Show projects"
                        }),
                )
            })
            .when(
                !layout.compact && self.inspector_is_contextual_for_page(),
                |this| {
                    this.child(
                        div()
                            .id("toggle-inspector")
                            .px(px(9.))
                            .py(px(5.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable()
                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(if self.inspector_open {
                                "Hide inspector"
                            } else {
                                "Show inspector"
                            })
                            .text_size(px(TYPE_MICRO))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.inspector_open = !this.inspector_open;
                                cx.notify();
                            }))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.inspector_open = !this.inspector_open;
                                    cx.notify();
                                }
                            }))
                            .child(if self.inspector_open {
                                "Hide inspector"
                            } else {
                                "Show inspector"
                            }),
                    )
                },
            )
    }

    fn render_rail(&self, c: Palette, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .w(px(RAIL_WIDTH))
            .flex()
            .flex_col()
            .items_center()
            .gap(px(4.))
            .py(px(8.))
            .bg(rgb(c.rail))
            .border_r_1()
            .border_color(rgb(c.line))
            .child(self.page_nav_button(Page::Projects, "folder", "Projects", c, cx))
            .when(self.selected.is_some(), |this| {
                this.children([
                    self.page_nav_button(Page::Overview, "dashboard", "Overview", c, cx)
                        .into_any_element(),
                    self.page_nav_button(Page::Audio, "waveform", "Audio & transcript", c, cx)
                        .into_any_element(),
                    self.page_nav_button(Page::Runs, "agent-run", "Runs", c, cx)
                        .into_any_element(),
                    self.page_nav_button(Page::Exports, "download", "Exports", c, cx)
                        .into_any_element(),
                ])
            })
            .child(div().flex_1())
            .child(self.page_nav_button(Page::Settings, "settings", "Settings", c, cx))
            .child(self.downloads_nav_button(c, cx))
            .child(self.page_nav_button(Page::Models, "model", "Models Hub", c, cx))
            .child(self.page_nav_button(Page::Doctor, "diagnostics", "Doctor", c, cx))
    }

    fn page_nav_button(
        &self,
        page: Page,
        icon: &'static str,
        label: &'static str,
        c: Palette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let active = self.page == page;
        div()
            .id(format!("nav-{label}"))
            .debug_selector(move || format!("workspace-nav-{label}"))
            .w(px(CONTROL_LARGE_HEIGHT))
            .h(px(CONTROL_LARGE_HEIGHT))
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(px(1.))
            .cursor_pointer()
            .focusable()
            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
            .aria_label(label)
            .bg(rgb(if active { c.selected } else { c.rail }))
            .when(!active, |this| this.hover(|style| style.bg(rgb(c.hover))))
            .text_color(rgb(if active { c.blue } else { c.muted }))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.navigate_to(page, cx);
            }))
            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                if is_activation_key(&event.keystroke.key) {
                    this.navigate_to(page, cx);
                }
            }))
            .child(
                div()
                    .w(px(24.))
                    .h(px(24.))
                    .child(partow_icon(icon, if active { c.blue } else { c.muted })),
            )
            .child(div().text_size(px(9.)).child(label))
    }

    fn downloads_nav_button(&self, c: Palette, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("nav-downloads")
            .debug_selector(|| "workspace-nav-Downloads".to_owned())
            .w(px(CONTROL_LARGE_HEIGHT))
            .h(px(CONTROL_LARGE_HEIGHT))
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(px(1.))
            .cursor_pointer()
            .focusable()
            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
            .aria_label(if self.model_fetch_active {
                "Downloads, one active transfer"
            } else {
                "Downloads"
            })
            .bg(rgb(if self.downloads_open {
                c.selected
            } else {
                c.rail
            }))
            .text_color(rgb(if self.downloads_open || self.model_fetch_active {
                c.blue
            } else {
                c.muted
            }))
            .on_click(cx.listener(|this, _, _, cx| {
                this.downloads_open = !this.downloads_open;
                cx.notify();
            }))
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                if is_activation_key(&event.keystroke.key) {
                    this.downloads_open = !this.downloads_open;
                    cx.notify();
                }
            }))
            .child(div().w(px(24.)).h(px(24.)).child(partow_icon(
                "download",
                if self.downloads_open || self.model_fetch_active {
                    c.blue
                } else {
                    c.muted
                },
            )))
            .child(div().text_size(px(9.)).child("Downloads"))
    }

    fn render_downloads_panel(&self, c: Palette, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("downloads-floating-panel")
            .debug_selector(|| "downloads-floating-panel".to_owned())
            .absolute()
            .top(px(BAR_HEIGHT + 8.))
            .right(px(12.))
            .w(px(390.))
            .p(px(14.))
            .bg(rgb(c.pane))
            .border_1()
            .border_color(rgb(c.line))
            .shadow_lg()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .justify_between()
                    .items_center()
                    .child(
                        div()
                            .text_size(px(TYPE_SECTION))
                            .font_weight(FontWeight::BOLD)
                            .child("Downloads"),
                    )
                    .child(
                        div()
                            .id("downloads-panel-close")
                            .px(px(8.))
                            .py(px(4.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable()
                            .aria_label("Close downloads panel")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.downloads_open = false;
                                cx.notify();
                            }))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    this.downloads_open = false;
                                    cx.notify();
                                }
                            }))
                            .child("Close"),
                    ),
            )
            .child(
                div()
                    .text_size(px(TYPE_META))
                    .text_color(rgb(c.muted))
                    .child(format!(
                        "{} queued · {} active",
                        self.model_download_queue
                            .iter()
                            .filter(|item| item.state == ModelQueueState::Queued)
                            .count(),
                        self.model_download_queue
                            .iter()
                            .filter(|item| item.state == ModelQueueState::Active)
                            .count(),
                    )),
            )
            .children(self.model_download_queue.iter().map(|item| {
                let progress = item.progress.as_ref();
                let percent = progress
                    .and_then(|progress| {
                        progress
                            .total_bytes
                            .map(|total| progress.received_bytes as f32 / total.max(1) as f32)
                    })
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0);
                let state = match item.state {
                    ModelQueueState::Queued => "Queued",
                    ModelQueueState::Active => "Downloading",
                    ModelQueueState::Complete => "Complete",
                    ModelQueueState::Failed => "Failed",
                    ModelQueueState::Cancelled => "Cancelled",
                };
                div()
                    .p(px(10.))
                    .bg(rgb(if item.state == ModelQueueState::Failed {
                        c.error_bg
                    } else {
                        c.white
                    }))
                    .border_1()
                    .border_color(rgb(if item.state == ModelQueueState::Active {
                        c.blue
                    } else {
                        c.line
                    }))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .justify_between()
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(item.variant_id.clone()),
                            )
                            .child(
                                div()
                                    .text_size(px(TYPE_MICRO))
                                    .text_color(rgb(c.muted))
                                    .child(state),
                            ),
                    )
                    .when(item.state == ModelQueueState::Active, |this| {
                        this.child(
                            div()
                                .mt(px(4.))
                                .text_size(px(TYPE_MICRO))
                                .text_color(rgb(c.muted))
                                .child(self.model_fetch_status.clone().unwrap_or_default()),
                        )
                        .child(
                            div()
                                .mt(px(7.))
                                .h(px(7.))
                                .w(px(360.))
                                .bg(rgb(c.line))
                                .child(div().h(px(7.)).w(px(360. * percent)).bg(rgb(c.blue))),
                        )
                        .child(
                            div()
                                .mt(px(4.))
                                .text_size(px(TYPE_MICRO))
                                .text_color(rgb(c.muted))
                                .child(progress.map_or_else(
                                    || "Waiting for the download service".to_owned(),
                                    |progress| {
                                        let total = progress.total_bytes.map_or_else(
                                            || "unknown size".to_owned(),
                                            format_bytes,
                                        );
                                        format!(
                                            "{} of {total} · {}% · {:?}",
                                            format_bytes(progress.received_bytes),
                                            (percent * 100.0).round() as u32,
                                            progress.phase,
                                        )
                                    },
                                )),
                        )
                        .child(
                            div()
                                .id("downloads-panel-cancel")
                                .mt(px(8.))
                                .self_start()
                                .px(px(10.))
                                .py(px(6.))
                                .border_1()
                                .border_color(rgb(c.line))
                                .cursor_pointer()
                                .focusable()
                                .aria_label("Cancel the active model download")
                                .on_click(cx.listener(|this, _, _, cx| this.cancel_model_fetch(cx)))
                                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                    if is_activation_key(&event.keystroke.key) {
                                        this.cancel_model_fetch(cx);
                                    }
                                }))
                                .child("Cancel download"),
                        )
                    })
                    .when_some(item.error.as_ref(), |this, error| {
                        this.child(div().mt(px(5.)).text_color(rgb(c.red)).child(error.clone()))
                    })
                    .when_some(item.path.as_ref(), |this, path| {
                        this.child(
                            div()
                                .mt(px(4.))
                                .text_size(px(TYPE_MICRO))
                                .text_color(rgb(c.muted))
                                .child(path.display().to_string()),
                        )
                    })
            }))
            .when_some(self.model_fetch_error.as_ref(), |this, error| {
                this.child(
                    div()
                        .p(px(10.))
                        .bg(rgb(c.error_bg))
                        .text_color(rgb(c.red))
                        .child(error.clone()),
                )
            })
            .into_any_element()
    }

    fn render_explorer(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        if self.page != Page::Projects {
            return self.render_context_sidebar(c, cx).into_any_element();
        }
        let mut pane = div()
            .debug_selector(|| "workspace-explorer".to_owned())
            .w(px(EXPLORER_WIDTH))
            .flex()
            .flex_col()
            .bg(rgb(c.pane))
            .border_r_1()
            .border_color(rgb(c.line))
            .child(
                div()
                    .h(px(BAR_HEIGHT))
                    .px(px(12.))
                    .flex()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("PROJECTS"))
                    .child(
                        div()
                            .text_size(px(TYPE_MICRO))
                            .text_color(rgb(c.muted))
                            .child(format!("{}", self.projects.len())),
                    ),
            );
        if self.projects.is_empty() {
            pane = pane.child(
                div()
                    .p(px(14.))
                    .text_color(rgb(c.muted))
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .child("No projects yet")
                    .child("Create a project and optionally add its audio in one step.")
                    .child(
                        div()
                            .id("explorer-create-first-project")
                            .self_start()
                            .px(px(10.))
                            .py(px(6.))
                            .bg(rgb(c.blue))
                            .hover(|style| style.bg(rgb(c.blue_hover)))
                            .active(|style| style.bg(rgb(c.blue_active)))
                            .text_color(rgb(c.on_accent))
                            .cursor_pointer()
                            .focusable()
                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label("Create the first project")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.create_empty_project(cx);
                            }))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.create_empty_project(cx);
                                }
                            }))
                            .child("Create project"),
                    ),
            );
        } else {
            pane = pane.children(self.projects.iter().map(|project| {
                let selected = self.selected.as_ref() == Some(&project.path);
                let click_path = project.path.clone();
                let key_path = project.path.clone();
                let label = format!("Open project {}", project.title);
                div()
                    .id(format!("project-{:?}", project.id))
                    .mx(px(6.))
                    .my(px(2.))
                    .p(px(9.))
                    .cursor_pointer()
                    .focusable()
                    .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                    .aria_label(label)
                    .bg(rgb(if selected { c.selected } else { c.pane }))
                    .when(!selected, |this| this.hover(|style| style.bg(rgb(c.hover))))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.select_project(click_path.clone(), cx);
                    }))
                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                        if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                            this.select_project(key_path.clone(), cx);
                        }
                    }))
                    .child(
                        div()
                            .text_color(rgb(if selected { c.blue } else { c.ink }))
                            .child(project.title.clone()),
                    )
                    .child(
                        div()
                            .mt(px(3.))
                            .text_size(px(TYPE_MICRO))
                            .text_color(rgb(c.muted))
                            .child(format!(
                                "{} sources · {}",
                                project.source_count, project.state
                            )),
                    )
            }));
        }
        pane.into_any_element()
    }

    fn render_context_sidebar(&self, c: Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let (heading, subtitle) = match self.page {
            Page::Projects => ("Projects", "Choose a workspace"),
            Page::Overview => ("Overview", "Project at a glance"),
            Page::Transcript | Page::Audio => ("Audio & transcript", "Playback and review"),
            Page::Runs => ("Runs", "Batch status"),
            Page::Exports => ("Exports", "Export context"),
            Page::Settings => ("Settings", "Configuration scope"),
            Page::Models => ("Models Hub", "Model library"),
            Page::Doctor => ("Doctor", "Machine status"),
        };
        let mut pane = div()
            .debug_selector(|| "workspace-explorer".to_owned())
            .w(px(EXPLORER_WIDTH))
            .min_w(px(EXPLORER_WIDTH))
            .flex()
            .flex_col()
            .bg(rgb(c.pane))
            .border_r_1()
            .border_color(rgb(c.line))
            .child(
                div()
                    .h(px(BAR_HEIGHT))
                    .px(px(12.))
                    .flex()
                    .flex_col()
                    .justify_center()
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .child(div().font_weight(FontWeight::SEMIBOLD).child(heading))
                    .child(
                        div()
                            .text_size(px(TYPE_MICRO))
                            .text_color(rgb(c.muted))
                            .child(subtitle),
                    ),
            );

        let project = self
            .selected
            .as_ref()
            .and_then(|path| self.projects.iter().find(|project| &project.path == path));
        if let Some(project) = project {
            pane = pane.child(
                div()
                    .mx(px(8.))
                    .mt(px(9.))
                    .mb(px(5.))
                    .p(px(9.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(project.title.clone()),
                    )
                    .child(
                        div()
                            .mt(px(3.))
                            .text_size(px(TYPE_MICRO))
                            .text_color(rgb(c.muted))
                            .child(format!(
                                "{} sources · {}",
                                project.source_count, project.state
                            )),
                    ),
            );
        }

        let body = match self.page {
            Page::Projects => div().child("Choose a project to begin."),
            Page::Overview => {
                let source_count = self
                    .snapshot
                    .as_ref()
                    .map_or(0, |snapshot| snapshot.sources.len());
                let run_count = self.runs.len();
                let export_count = self.exports.len();
                div()
                    .p(px(10.))
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(sidebar_stat(c, "Audio sources", source_count.to_string()))
                    .child(sidebar_stat(c, "Saved runs", run_count.to_string()))
                    .child(sidebar_stat(c, "Exports", export_count.to_string()))
                    .child(sidebar_nav_action("Open Run Center", Page::Runs, c, cx))
                    .child(sidebar_nav_action(
                        "Review transcript",
                        Page::Transcript,
                        c,
                        cx,
                    ))
            }
            Page::Transcript | Page::Audio => {
                let sources = self
                    .snapshot
                    .as_ref()
                    .map_or_else(Vec::new, |snapshot| snapshot.sources.clone());
                let no_sources = sources.is_empty();
                let selected = self.selected_source_id.clone();
                div().flex_1().min_h_0().child(
                    div()
                        .id("sidebar-audio-sources")
                        .size_full()
                        .overflow_y_scroll()
                        .p(px(7.))
                        .flex()
                        .flex_col()
                        .gap(px(4.))
                        .children(sources.into_iter().map(|source| {
                            let id = source.id.as_str().to_owned();
                            let keyboard_id = id.clone();
                            let is_selected = selected.as_deref() == Some(id.as_str());
                            let duration = source.duration_ms.map_or_else(
                                || "duration unknown".to_owned(),
                                |ms| format!("{}:{:02}", ms / 60_000, (ms / 1_000) % 60),
                            );
                            div()
                                .id(format!("sidebar-audio-{}", source.id.as_str()))
                                .p(px(8.))
                                .border_1()
                                .border_color(rgb(if is_selected { c.blue } else { c.line }))
                                .bg(rgb(if is_selected { c.selected } else { c.pane }))
                                .cursor_pointer()
                                .focusable()
                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label(format!("Select audio source {}", source.original_name))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.select_audio_source(&id, cx)
                                }))
                                .on_key_down(cx.listener(
                                    move |this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.select_audio_source(&keyboard_id, cx);
                                        }
                                    },
                                ))
                                .child(div().text_size(px(TYPE_META)).child(source.original_name))
                                .child(
                                    div()
                                        .mt(px(3.))
                                        .text_size(px(TYPE_MICRO))
                                        .text_color(rgb(c.muted))
                                        .child(duration),
                                )
                        }))
                        .when(no_sources, |this| {
                            this.child(
                                div()
                                    .p(px(8.))
                                    .text_color(rgb(c.muted))
                                    .child("No audio sources in this project."),
                            )
                        }),
                )
            }
            Page::Runs => {
                let sources = self
                    .snapshot
                    .as_ref()
                    .map_or(0, |snapshot| snapshot.sources.len());
                let selected = self.run_source_selection.len();
                let progress = self
                    .run_file_status
                    .iter()
                    .find(|(_, _, status)| status == "Processing")
                    .map(|(_, name, _)| name.clone());
                let most_recent = self.runs.first();
                div()
                    .p(px(10.))
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(sidebar_stat(
                        c,
                        "Files selected",
                        format!("{selected} of {sources}"),
                    ))
                    .child(sidebar_stat(
                        c,
                        "Global engine",
                        self.global_engine.label().to_owned(),
                    ))
                    .child(sidebar_stat(
                        c,
                        "Global device",
                        device_preference_label(&self.global_device),
                    ))
                    .child(sidebar_stat(
                        c,
                        "Run state",
                        if self.run_active {
                            "Running".to_owned()
                        } else {
                            "Idle".to_owned()
                        },
                    ))
                    .when_some(progress, |this, name| {
                        this.child(sidebar_stat(c, "Processing", name))
                    })
                    .when_some(most_recent, |this, run| {
                        this.child(sidebar_stat(
                            c,
                            "Latest run",
                            format!(
                                "{} · {}",
                                run.model_id.as_deref().unwrap_or("model unknown"),
                                run.state
                            ),
                        ))
                    })
            }
            Page::Exports => {
                let selected_revision = self
                    .selected_export_revision
                    .as_deref()
                    .and_then(|id| {
                        self.revisions
                            .iter()
                            .find(|revision| revision.id.as_str() == id)
                    })
                    .or_else(|| {
                        self.revisions
                            .iter()
                            .find(|revision| revision.status == "published")
                    })
                    .or_else(|| self.revisions.first());
                let format_count = self
                    .export_formats
                    .iter()
                    .filter(|enabled| **enabled)
                    .count();
                let output_dir = self.export_output_dir.as_ref().map_or_else(
                    || "Project exports".to_owned(),
                    |path| path.display().to_string(),
                );
                div()
                    .p(px(10.))
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(sidebar_stat(
                        c,
                        "Revision",
                        selected_revision
                            .map_or("None".to_owned(), |revision| revision.name.clone()),
                    ))
                    .child(sidebar_stat(c, "Formats", format_count.to_string()))
                    .child(sidebar_stat(c, "Output", output_dir))
                    .child(sidebar_stat(
                        c,
                        "Saved exports",
                        self.exports.len().to_string(),
                    ))
                    .when_some(self.export_status.as_ref(), |this, status| {
                        this.child(sidebar_stat(c, "Status", status.clone()))
                    })
            }
            Page::Settings => {
                let profile = self
                    .selected_profile
                    .as_deref()
                    .unwrap_or("Project defaults");
                let runtime = self
                    .effective_config
                    .as_ref()
                    .map_or("Unknown".to_owned(), |config| {
                        format!("{:?}", config.model.runtime)
                    });
                let device = self
                    .effective_config
                    .as_ref()
                    .map_or("Unknown".to_owned(), |config| {
                        format!("{:?}", config.model.device)
                    });
                div()
                    .p(px(10.))
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(sidebar_stat(c, "Editing", profile.to_owned()))
                    .child(sidebar_stat(c, "Runtime", runtime))
                    .child(sidebar_stat(c, "Device", device))
                    .child(sidebar_nav_action(
                        "Open machine diagnostics",
                        Page::Doctor,
                        c,
                        cx,
                    ))
            }
            Page::Models => {
                let variants = self
                    .model_catalog
                    .as_ref()
                    .map_or(0, |catalog| catalog.variants.len());
                let runtime_count = self.model_catalog.as_ref().map_or(0, |catalog| {
                    catalog
                        .runtimes
                        .iter()
                        .filter(|runtime| runtime.build_enabled)
                        .count()
                });
                div()
                    .p(px(10.))
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(sidebar_stat(c, "Catalog models", variants.to_string()))
                    .child(sidebar_stat(
                        c,
                        "Available runtimes",
                        runtime_count.to_string(),
                    ))
                    .child(
                        div()
                            .id("sidebar-open-downloads")
                            .px(px(9.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable()
                            .aria_label("Open the downloads panel")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.downloads_open = true;
                                cx.notify();
                            }))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    this.downloads_open = true;
                                    cx.notify();
                                }
                            }))
                            .child("Manage downloads"),
                    )
            }
            Page::Doctor => {
                let diagnostics = self.diagnostics.as_ref();
                let device_count = diagnostics.map_or(0, |report| report.devices.len());
                let cpu_status = diagnostics.map_or("Unknown", |report| {
                    if report.cpu_available {
                        "Available"
                    } else {
                        "Unavailable"
                    }
                });
                div()
                    .p(px(10.))
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(sidebar_stat(
                        c,
                        "Detected devices",
                        device_count.to_string(),
                    ))
                    .child(sidebar_stat(c, "CPU inference", cpu_status.to_owned()))
                    .child(sidebar_stat(
                        c,
                        "Sort order",
                        self.diagnostic_sort.label().to_owned(),
                    ))
            }
        };
        pane.child(body)
    }

    fn render_page(
        &mut self,
        c: Palette,
        layout: WorkspaceLayout,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let body = match self.page {
            Page::Projects => self.projects_page(c, cx),
            Page::Overview => self.overview_page(c, layout, cx),
            Page::Transcript | Page::Audio => self.audio_page(c, cx),
            Page::Runs => self.runs_page(c, cx),
            Page::Exports => self.exports_page(c, cx),
            Page::Settings => self.settings_page(c, window, cx),
            Page::Models => self.models_page(c, cx),
            Page::Doctor => self.doctor_page(c, cx),
        };
        div()
            .id("workspace-page")
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .bg(rgb(c.paper))
            .child(body)
    }

    fn doctor_page(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        let diagnostics = self.diagnostics.clone().unwrap_or_else(doctor_report);
        let mut devices = diagnostics.devices.clone();
        sort_diagnostic_devices(&mut devices, self.diagnostic_sort);
        div()
            .id("doctor-scroll")
            .size_full()
            .flex()
            .flex_col()
            .gap(px(12.))
            .p(px(SPACE_PAGE))
            .overflow_y_scroll()
            .child(div().text_size(px(TYPE_SECTION)).font_weight(FontWeight::BOLD).child("Doctor"))
            .child(div().text_color(rgb(c.muted)).child("Machine and inference diagnostics · available even when no project is open"))
            .child(
                div()
                    .p(px(14.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("System"))
                    .child(div().mt(px(6.)).child(format!(
                        "{} · {} · CPU inference {}",
                        diagnostics.operating_system,
                        diagnostics.architecture,
                        if diagnostics.cpu_available { "available" } else { "unavailable" }
                    )))
                    .when_some(diagnostics.device_probe_error.as_ref(), |this, error| {
                        this.child(div().mt(px(6.)).text_color(rgb(c.red)).child(format!("Device probe: {error}")))
                    }),
            )
            .child(
                div()
                    .p(px(14.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .justify_between()
                            .items_center()
                            .child(div().font_weight(FontWeight::SEMIBOLD).child("Compute devices"))
                            .child(
                                div()
                                    .id("doctor-sort")
                                    .px(px(9.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable()
                                    .aria_label(format!("Sort devices by {}", self.diagnostic_sort.next().label()))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.diagnostic_sort = this.diagnostic_sort.next();
                                        cx.notify();
                                    }))
                                    .child(format!("Sort: {}", self.diagnostic_sort.label())),
                            ),
                    )
                    .when(devices.is_empty(), |this| {
                        this.child(div().mt(px(8.)).text_color(rgb(c.muted)).child("No GPU runtime reported a usable device. CPU inference remains available."))
                    })
                    .children(devices.iter().map(|device| {
                        let memory = device.total_memory_bytes.map(|bytes| format!("{:.1} GB total", bytes as f64 / 1_000_000_000.0)).unwrap_or_else(|| "total memory unknown".to_owned());
                        let free = device.free_memory_bytes.map(|bytes| format!("{:.1} GB free", bytes as f64 / 1_000_000_000.0)).unwrap_or_else(|| "free memory unknown".to_owned());
                        let remediation = device_remediation(device, self.model_catalog.as_ref());
                        div()
                            .mt(px(7.))
                            .px(px(10.))
                            .py(px(9.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .child(format!("{} · {:?} · {:?} · {} · {} · {}", device.name, device.kind, device.api, memory, free, device.driver))
                            .child(div().mt(px(4.)).text_color(rgb(c.muted)).child(remediation))
                    })),
            )
            .into_any_element()
    }

    fn projects_page(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        if self.project_creation_open {
            return self.project_creation_page(c, cx);
        }
        let sub = if self.projects.is_empty() {
            "Create or import a project to begin the local workflow."
        } else {
            "Choose a project to continue its audio and transcript workflow."
        };
        div()
            .size_full()
            .flex()
            .flex_col()
            .p(px(SPACE_PAGE))
            .gap(px(12.))
            .child(
                div()
                    .text_size(px(TYPE_SECTION))
                    .font_weight(FontWeight::BOLD)
                    .child("Projects"),
            )
            .child(div().text_color(rgb(c.muted)).child(sub))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .gap(px(SPACE_CONTROL))
                    .child(
                        div()
                            .id("projects-create-project")
                            .debug_selector(|| "projects-create-project".to_owned())
                            .px(px(10.))
                            .py(px(6.))
                            .bg(rgb(c.blue))
                            .text_color(rgb(c.on_accent))
                            .cursor_pointer()
                            .focusable()
                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label("Create a new project")
                            .on_click(cx.listener(|this, _, _, cx| this.create_empty_project(cx)))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    this.create_empty_project(cx);
                                }
                            }))
                            .child("New project"),
                    )
                    .child(
                        div()
                            .id("projects-import-python")
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .when(self.project_import_active, |this| {
                                this.text_color(rgb(c.muted))
                            })
                            .when(!self.project_import_active, |this| {
                                this.focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.import_python_project(cx);
                                    }))
                                    .on_key_down(cx.listener(
                                        |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.import_python_project(cx);
                                            }
                                        },
                                    ))
                            })
                            .aria_label("Import a project created by LectureTron Python")
                            .child(if self.project_import_active {
                                "Importing Python project…"
                            } else {
                                "Import Python project…"
                            }),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .border_1()
                    .border_color(rgb(c.line))
                    .bg(rgb(c.white))
                    .p(px(12.))
                    .children(self.projects.iter().map(|project| {
                        let click_path = project.path.clone();
                        let key_path = project.path.clone();
                        let label = format!("Open project {}", project.title);
                        let selected = self.selected.as_ref() == Some(&project.path);
                        div()
                            .id(format!("project-{}", project.id.as_str()))
                            .h(px(ROW_HEIGHT))
                            .px(px(8.))
                            .items_center()
                            .bg(rgb(if selected { c.selected } else { c.white }))
                            .when(!selected, |this| this.hover(|style| style.bg(rgb(c.hover))))
                            .cursor_pointer()
                            .focusable()
                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(label)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.select_project(click_path.clone(), cx);
                            }))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.select_project(key_path.clone(), cx);
                                }
                            }))
                            .child(format!(
                                "{}   ·   {} sources   ·   {}",
                                project.title, project.source_count, project.state
                            ))
                    })),
            )
            .into_any_element()
    }

    fn project_creation_page(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        div()
            .id("project-creation")
            .debug_selector(|| "project-creation-scroll".to_owned())
            .size_full()
            .flex()
            .flex_col()
            .p(px(SPACE_PAGE))
            .gap(px(14.))
            .overflow_y_scroll()
            .child(
                div()
                    .text_size(px(TYPE_SECTION))
                    .font_weight(FontWeight::BOLD)
                    .child("Create project"),
            )
            .child(
                div()
                    .text_color(rgb(c.muted))
                    .child("Name the project and optionally add one or more lecture recordings."),
            )
            .child(
                div()
                    .max_w(px(640.))
                    .p(px(16.))
                    .border_1()
                    .border_color(rgb(c.line))
                    .bg(rgb(c.white))
                    .child(
                        div()
                            .mb(px(6.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("Project name"),
                    )
                    .child(
                        div()
                            .id("project-name-input")
                            .debug_selector(|| "project-name-input".to_owned())
                            .child(Input::new(&self.project_name_input)),
                    )
                    .child(
                        div()
                            .mt(px(16.))
                            .flex()
                            .flex_row()
                            .justify_between()
                            .items_center()
                            .child(div().font_weight(FontWeight::SEMIBOLD).child("Audio files"))
                            .child(
                                div()
                                    .id("browse-project-audio")
                                    .px(px(10.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(c.blue))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .aria_label("Browse for audio files")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.pick_project_creation_files(cx);
                                    }))
                                    .on_key_down(cx.listener(
                                        |this, event: &KeyDownEvent, _, cx| {
                                            if matches!(
                                                event.keystroke.key.as_str(),
                                                "enter" | "space"
                                            ) {
                                                this.pick_project_creation_files(cx);
                                            }
                                        },
                                    ))
                                    .child("Browse files…"),
                            ),
                    )
                    .child(self.project_creation_actions(c, cx))
                    .child(
                        div()
                            .mt(px(8.))
                            .flex()
                            .flex_col()
                            .gap(px(SPACE_TIGHT))
                            .when(self.project_audio_files.is_empty(), |this| {
                                this.child(
                                    div()
                                        .py(px(10.))
                                        .text_color(rgb(c.muted))
                                        .child("No audio selected. You can add recordings later."),
                                )
                            })
                            .children(self.project_audio_files.iter().enumerate().map(
                                |(index, path)| {
                                    let file_name = path
                                        .file_name()
                                        .map(|name| name.to_string_lossy().into_owned())
                                        .unwrap_or_else(|| path.display().to_string());
                                    div()
                                        .id(format!("project-audio-{index}"))
                                        .debug_selector(move || format!("project-audio-{index}"))
                                        .flex()
                                        .flex_row()
                                        .justify_between()
                                        .items_center()
                                        .px(px(8.))
                                        .py(px(6.))
                                        .border_1()
                                        .border_color(rgb(c.line))
                                        .child(file_name.clone())
                                        .child(
                                            div()
                                                .id(format!("remove-project-audio-{index}"))
                                                .ml(px(10.))
                                                .px(px(7.))
                                                .cursor_pointer()
                                                .focusable()
                                                .focus_visible(|style| {
                                                    style.border_2().border_color(rgb(c.blue))
                                                })
                                                .aria_label(format!(
                                                    "Remove {file_name} from project"
                                                ))
                                                .text_color(rgb(c.red))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if index < this.project_audio_files.len() {
                                                        this.project_audio_files.remove(index);
                                                    }
                                                    cx.notify();
                                                }))
                                                .on_key_down(cx.listener(
                                                    move |this, event: &KeyDownEvent, _, cx| {
                                                        if is_activation_key(&event.keystroke.key)
                                                            && index
                                                                < this.project_audio_files.len()
                                                        {
                                                            this.project_audio_files.remove(index);
                                                            cx.notify();
                                                        }
                                                    },
                                                ))
                                                .child("Remove"),
                                        )
                                },
                            )),
                    ),
            )
            .into_any_element()
    }

    fn project_creation_actions(&self, c: Palette, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("project-creation-actions")
            .debug_selector(|| "project-creation-actions".to_owned())
            .mt(px(18.))
            .flex()
            .flex_row()
            .justify_end()
            .gap(px(8.))
            .child(
                div()
                    .id("cancel-project-creation")
                    .px(px(11.))
                    .py(px(7.))
                    .border_1()
                    .border_color(rgb(c.line))
                    .cursor_pointer()
                    .focusable()
                    .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                    .aria_label("Cancel project creation")
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.project_creation_open = false;
                        this.project_audio_files.clear();
                        this.error = None;
                        cx.notify();
                    }))
                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                        if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                            this.project_creation_open = false;
                            this.project_audio_files.clear();
                            this.error = None;
                            cx.notify();
                        }
                    }))
                    .child("Cancel"),
            )
            .child(
                div()
                    .id("create-project-submit")
                    .debug_selector(|| "create-project-submit".to_owned())
                    .px(px(12.))
                    .py(px(7.))
                    .bg(rgb(c.blue))
                    .hover(|style| style.bg(rgb(c.blue_hover)))
                    .active(|style| style.bg(rgb(c.blue_active)))
                    .text_color(rgb(c.on_accent))
                    .cursor_pointer()
                    .focusable()
                    .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                    .aria_label("Create project")
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.create_project_from_form(cx);
                    }))
                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                        if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                            this.create_project_from_form(cx);
                        }
                    }))
                    .child("Create project"),
            )
    }

    fn run_palette_command(&mut self, command: PaletteCommand, cx: &mut Context<Self>) {
        self.command_palette_open = false;
        self.command_palette_query.clear();
        match command {
            PaletteCommand::NewProject => self.create_empty_project(cx),
            PaletteCommand::ImportPython => self.import_python_project(cx),
            PaletteCommand::AddAudio => self.pick_audio_files(cx),
            PaletteCommand::StartRun => {
                self.page = Page::Runs;
                self.pick_model_and_start_run(None, None, cx);
            }
            PaletteCommand::PauseRun => {
                if let Some(control) = &self.run_control {
                    control.pause();
                    self.error = Some(
                        "Pause requested; it will take effect after the current chunk is saved."
                            .to_owned(),
                    );
                } else {
                    self.error = Some("There is no active run to pause.".to_owned());
                }
                cx.notify();
            }
            PaletteCommand::CancelRun => {
                if let Some(control) = &self.run_control {
                    control.cancel();
                    self.error = Some(CANCEL_REQUESTED_STATUS.to_owned());
                } else {
                    self.error = Some("There is no active run to cancel.".to_owned());
                }
                cx.notify();
            }
            PaletteCommand::Page(page) => self.navigate_to(page, cx),
        }
    }

    fn render_command_palette(&self, c: Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let commands = PaletteCommand::matching(&self.command_palette_query);
        div()
            .id("command-palette")
            .absolute()
            .top(px(50.))
            .left(px(280.))
            .w(px(420.))
            .p(px(8.))
            .bg(rgb(c.white))
            .border_1()
            .border_color(rgb(c.blue))
            .shadow_lg()
            .child(
                div()
                    .px(px(8.))
                    .py(px(7.))
                    .text_size(px(TYPE_MICRO))
                    .text_color(rgb(c.muted))
                    .child(format!(
                        "COMMAND PALETTE · {} · Ctrl/⌘ P to close · Ctrl/⌘+1–9 switch pages",
                        if self.command_palette_query.is_empty() {
                            "Type to search".to_owned()
                        } else {
                            self.command_palette_query.clone()
                        }
                    )),
            )
            .when(commands.is_empty(), |this| {
                this.child(
                    div()
                        .px(px(10.))
                        .py(px(12.))
                        .text_color(rgb(c.muted))
                        .child("No matching command"),
                )
            })
            .children(
                commands
                    .iter()
                    .enumerate()
                    .map(|(index, (command, label))| {
                        let command = *command;
                        div()
                            .id(format!("palette-command-{label}"))
                            .px(px(10.))
                            .py(px(8.))
                            .bg(rgb(if index == self.command_palette_index {
                                c.selected
                            } else {
                                c.white
                            }))
                            .cursor_pointer()
                            .focusable()
                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(*label)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.run_palette_command(command, cx);
                            }))
                            .child(*label)
                    }),
            )
            .into_any_element()
    }

    fn placeholder_page(
        &self,
        c: Palette,
        title: &'static str,
        description: &'static str,
    ) -> gpui::AnyElement {
        div()
            .size_full()
            .flex()
            .flex_col()
            .p(px(SPACE_PAGE))
            .gap(px(10.))
            .child(
                div()
                    .text_size(px(TYPE_SECTION))
                    .font_weight(FontWeight::BOLD)
                    .child(title),
            )
            .child(div().text_color(rgb(c.muted)).child(description))
            .child(
                div()
                    .flex_1()
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_color(rgb(c.muted))
                    .child("This workspace surface is being connected to the shared ops services."),
            )
            .into_any_element()
    }

    fn render_inspector(&self, c: Palette, width: f32, cx: &mut Context<Self>) -> impl IntoElement {
        let detail = if let Some(segment) = self.transcript.as_ref().and_then(|transcript| {
            transcript
                .segments
                .iter()
                .find(|segment| self.selected_segment_id.as_deref() == Some(segment.id.as_str()))
        }) {
            let is_rtl = is_rtl_text(&segment.text, segment.language_tag.as_deref());
            let is_draft = self
                .transcript
                .as_ref()
                .is_some_and(|snapshot| snapshot.revision.status == "draft");
            let editor = if is_draft {
                if let Some(buffer) = &self.edit_buffer {
                    let dirty = buffer.read(cx).value().as_ref() != segment.text;
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(8.))
                        .when(is_rtl, |this| this.text_right().font_family("Vazirmatn"))
                        .child(
                            div()
                                .p(px(8.))
                                .border_1()
                                .border_color(rgb(c.control))
                                .bg(rgb(c.surface_field))
                                .child(Input::new(buffer)),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .gap(px(SPACE_LABEL))
                                .child(
                                    div()
                                        .id("save-segment-edit")
                                        .px(px(10.))
                                        .py(px(6.))
                                        .bg(rgb(if dirty { c.teal } else { c.pane }))
                                        .text_color(rgb(if dirty { c.on_accent } else { c.muted }))
                                        .cursor_pointer()
                                        .focusable()
                                        .focus_visible(|style| {
                                            style.border_2().border_color(rgb(c.blue))
                                        })
                                        .aria_label(if dirty {
                                            "Save segment edit"
                                        } else {
                                            "Segment edit saved"
                                        })
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.save_selected_segment(window, cx);
                                            cx.notify();
                                        }))
                                        .on_key_down(cx.listener(
                                            |this, event: &KeyDownEvent, window, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.save_selected_segment(window, cx);
                                                    cx.notify();
                                                }
                                            },
                                        ))
                                        .child(if dirty { "Save segment" } else { "Saved" }),
                                )
                                .child(
                                    div()
                                        .id("restore-engine-segment")
                                        .px(px(10.))
                                        .py(px(6.))
                                        .border_1()
                                        .border_color(rgb(c.line))
                                        .cursor_pointer()
                                        .focusable()
                                        .focus_visible(|style| {
                                            style.border_2().border_color(rgb(c.blue))
                                        })
                                        .aria_label("Restore engine transcript text")
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.restore_selected_segment(window, cx);
                                            cx.notify();
                                        }))
                                        .on_key_down(cx.listener(
                                            |this, event: &KeyDownEvent, window, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.restore_selected_segment(window, cx);
                                                    cx.notify();
                                                }
                                            },
                                        ))
                                        .child("Restore engine text"),
                                )
                                .when(self.edit_history.can_undo && !dirty, |this| {
                                    this.child(
                                        div()
                                            .id("undo-segment-edit")
                                            .px(px(10.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| {
                                                style.border_2().border_color(rgb(c.blue))
                                            })
                                            .aria_label("Undo segment edit")
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.undo_edit(window, cx);
                                            }))
                                            .on_key_down(cx.listener(
                                                |this, event: &KeyDownEvent, window, cx| {
                                                    if is_activation_key(&event.keystroke.key) {
                                                        this.undo_edit(window, cx);
                                                    }
                                                },
                                            ))
                                            .child("Undo"),
                                    )
                                })
                                .when(self.edit_history.can_redo && !dirty, |this| {
                                    this.child(
                                        div()
                                            .id("redo-segment-edit")
                                            .px(px(10.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| {
                                                style.border_2().border_color(rgb(c.blue))
                                            })
                                            .aria_label("Redo segment edit")
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.redo_edit(window, cx);
                                            }))
                                            .on_key_down(cx.listener(
                                                |this, event: &KeyDownEvent, window, cx| {
                                                    if is_activation_key(&event.keystroke.key) {
                                                        this.redo_edit(window, cx);
                                                    }
                                                },
                                            ))
                                            .child("Redo"),
                                    )
                                }),
                        )
                        .into_any_element()
                } else {
                    div()
                        .text_color(rgb(c.muted))
                        .child("Select this segment again to edit its text.")
                        .into_any_element()
                }
            } else {
                div()
                    .text_color(rgb(c.ink))
                    .child("Create a draft revision to edit this engine or published segment.")
                    .into_any_element()
            };
            div()
                .flex()
                .flex_col()
                .gap(px(8.))
                .p(px(12.))
                .child(div().font_weight(FontWeight::SEMIBOLD).child("SEGMENT"))
                .child(editor)
                .children(
                    self.review_items
                        .iter()
                        .filter(|item| item.segment_id.as_str() == segment.id.as_str())
                        .map(|item| {
                            div()
                                .px(px(7.))
                                .py(px(6.))
                                .border_1()
                                .border_color(rgb(if item.resolved { c.line } else { c.amber }))
                                .child(format!(
                                    "{} · {}",
                                    item.kind,
                                    if item.resolved { "resolved" } else { "open" }
                                ))
                                .child(
                                    div()
                                        .mt(px(3.))
                                        .text_size(px(TYPE_MICRO))
                                        .child(item.body.clone()),
                                )
                        }),
                )
                .when(is_draft, |this| {
                    this.child(
                        div()
                            .flex()
                            .flex_row()
                            .flex_wrap()
                            .gap(px(5.))
                            .child(
                                div()
                                    .id("split-segment")
                                    .px(px(8.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .aria_label("Split selected segment")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.split_selected_segment(cx);
                                    }))
                                    .on_key_down(cx.listener(
                                        |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.split_selected_segment(cx);
                                            }
                                        },
                                    ))
                                    .child("Split"),
                            )
                            .child(
                                div()
                                    .id("merge-next-segment")
                                    .px(px(8.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .aria_label("Merge selected segment with the next segment")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.merge_selected_with_next(cx);
                                    }))
                                    .on_key_down(cx.listener(
                                        |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.merge_selected_with_next(cx);
                                            }
                                        },
                                    ))
                                    .child("Merge next"),
                            )
                            .child(
                                div()
                                    .id("flag-segment")
                                    .px(px(8.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .aria_label("Flag selected segment for review")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.flag_selected_segment(cx);
                                    }))
                                    .on_key_down(cx.listener(
                                        |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.flag_selected_segment(cx);
                                            }
                                        },
                                    ))
                                    .child("Flag"),
                            )
                            .child(
                                div()
                                    .id("resolve-segment-review")
                                    .px(px(8.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .aria_label("Resolve review items for selected segment")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.resolve_selected_review_items(cx);
                                    }))
                                    .on_key_down(cx.listener(
                                        |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.resolve_selected_review_items(cx);
                                            }
                                        },
                                    ))
                                    .child("Resolve review"),
                            )
                            .child(
                                div()
                                    .id("delete-segment")
                                    .px(px(8.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(c.red))
                                    .text_color(rgb(c.red))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.red))
                                    })
                                    .aria_label("Delete selected segment")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.delete_selected_segment(cx);
                                    }))
                                    .on_key_down(cx.listener(
                                        |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.delete_selected_segment(cx);
                                            }
                                        },
                                    ))
                                    .child("Delete"),
                            ),
                    )
                })
                .when(is_draft, |this| {
                    this.child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(5.))
                            .child(
                                div()
                                    .text_size(px(TYPE_MICRO))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child("REVIEW NOTE"),
                            )
                            .child(
                                div()
                                    .p(px(6.))
                                    .border_1()
                                    .border_color(rgb(c.control))
                                    .bg(rgb(c.surface_field))
                                    .child(Input::new(&self.review_note_input)),
                            )
                            .child(
                                div()
                                    .id("add-segment-review-note")
                                    .self_start()
                                    .px(px(8.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .aria_label(
                                        "Add a review note to the selected transcript segment",
                                    )
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.add_note_selected_segment(window, cx);
                                    }))
                                    .on_key_down(cx.listener(
                                        |this, event: &KeyDownEvent, window, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.add_note_selected_segment(window, cx);
                                            }
                                        },
                                    ))
                                    .child("Add note"),
                            ),
                    )
                })
                .child(
                    div()
                        .text_size(px(TYPE_MICRO))
                        .text_color(rgb(c.muted))
                        .child(format!(
                            "{} – {} · {} words · confidence {}",
                            format_timestamp(segment.start_seconds),
                            format_timestamp(segment.end_seconds),
                            segment.words.len(),
                            segment.confidence.map_or_else(
                                || "unknown".to_owned(),
                                |value| format!("{:.0}%", value * 100.)
                            )
                        )),
                )
                .into_any_element()
        } else if let Some(detail) = &self.selected_run {
            let source_digest = detail.run.source_digest.clone();
            let chunks = detail.chunks.iter().take(60).map(|chunk| {
                let chunk_range = failed_chunk_range(&chunk.state, chunk.start_ms, chunk.end_ms);
                let chunk_source_digest = source_digest.clone();
                let keyboard_source_digest = chunk_source_digest.clone();
                div()
                    .py(px(5.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .justify_between()
                            .child(format!("Chunk {} · {}", chunk.ordinal + 1, chunk.state))
                            .child(
                                chunk.realtime_factor.map_or_else(
                                    || "—".to_owned(),
                                    |factor| format!("{factor:.2}×"),
                                ),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(10.))
                            .text_color(rgb(c.muted))
                            .child(format!(
                                "{} segments · {} words · {} retries",
                                chunk.segment_count.unwrap_or(0),
                                chunk.word_count.unwrap_or(0),
                                chunk.retry_count
                            )),
                    )
                    .when_some(chunk.error.as_ref(), |this, error| {
                        this.child(
                            div()
                                .text_size(px(10.))
                                .text_color(rgb(c.red))
                                .child(error.clone()),
                        )
                    })
                    .when_some(
                        chunk_range.filter(|_| !self.run_active),
                        |this, chunk_range| {
                            this.child(
                                div()
                                    .id(format!("rerun-chunk-range-{}", chunk.ordinal))
                                    .mt(px(6.))
                                    .px(px(9.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .aria_label(format!(
                                        "Re-run failed chunk {} as a new range job",
                                        chunk.ordinal + 1
                                    ))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.rerun_chunk_range(
                                            &chunk_source_digest,
                                            chunk_range.0,
                                            chunk_range.1,
                                            cx,
                                        );
                                    }))
                                    .on_key_down(cx.listener(
                                        move |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.rerun_chunk_range(
                                                    &keyboard_source_digest,
                                                    chunk_range.0,
                                                    chunk_range.1,
                                                    cx,
                                                );
                                            }
                                        },
                                    ))
                                    .child("Re-run this range"),
                            )
                        },
                    )
            });
            div()
                .flex()
                .flex_col()
                .gap(px(SPACE_TIGHT))
                .child(format!("Run {}", detail.run.id.as_str()))
                .children(chunks)
                .into_any_element()
        } else {
            div()
                .p(px(12.))
                .text_color(rgb(c.muted))
                .child(if self.selected.is_some() {
                    "Select a run to inspect its chunk timings and diagnostics."
                } else {
                    "Select a project, segment, chunk, run, or export to inspect it."
                })
                .into_any_element()
        };
        div()
            .debug_selector(|| "workspace-inspector".to_owned())
            .w(px(width))
            .flex()
            .flex_col()
            .bg(rgb(c.pane))
            .border_l_1()
            .border_color(rgb(c.line))
            .child(
                div()
                    .h(px(BAR_HEIGHT))
                    .px(px(12.))
                    .flex()
                    .items_center()
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("INSPECTOR"),
            )
            .child(detail)
    }

    fn render_status(&self, c: Palette, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .h(px(FOOTER_HEIGHT))
            .flex()
            .items_center()
            .justify_between()
            .px(px(10.))
            .bg(rgb(if self.error.is_some() {
                c.error_bg
            } else {
                c.chrome
            }))
            .text_size(px(TYPE_MICRO))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .when_some(self.error.as_ref(), |this, error| {
                        this.text_color(rgb(c.red)).child(error.clone())
                    })
                    .when_some(self.notice.as_ref(), |this, notice| {
                        if self.error.is_none() {
                            this.text_color(rgb(c.green)).child(notice.clone())
                        } else {
                            this
                        }
                    })
                    .when(self.error.is_none() && self.notice.is_none(), |this| {
                        this.text_color(rgb(c.muted))
                            .child("Ready · local project workspace")
                    }),
            )
            .when(self.notice.is_some() && self.error.is_none(), |this| {
                this.child(
                    div()
                        .id("dismiss-run-notice")
                        .ml(px(8.))
                        .px(px(6.))
                        .text_color(rgb(c.green))
                        .cursor_pointer()
                        .focusable()
                        .focus_visible(|style| style.border_1().border_color(rgb(c.blue)))
                        .aria_label("Dismiss run completion notification")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.notice = None;
                            cx.notify();
                        }))
                        .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                            if is_activation_key(&event.keystroke.key) {
                                this.notice = None;
                                cx.notify();
                            }
                        }))
                        .child("Dismiss"),
                )
            })
    }
}

#[cfg(test)]
fn run_completion_notice(run_id: &str, state: &str) -> String {
    format!("Run {run_id} {state}. Press Ctrl/⌘+5 to review.")
}

fn format_millis(milliseconds: i64) -> String {
    let seconds = milliseconds.max(0) / 1000;
    if seconds < 60 {
        format!("{seconds}s")
    } else {
        format!("{}m {:02}s", seconds / 60, seconds % 60)
    }
}

fn format_run_range(range_ms: Option<(i64, i64)>) -> String {
    range_ms.map_or_else(
        || "Full source".to_owned(),
        |(start, end)| format!("Range {}–{}", format_millis(start), format_millis(end)),
    )
}

fn artifact_digest_summary(digest: Option<&str>) -> String {
    let Some(digest) = digest else {
        return "Artifact SHA-256 unavailable".to_owned();
    };
    let prefix: String = digest.chars().take(12).collect();
    if digest.chars().count() > 12 {
        format!("Artifact SHA-256 {prefix}…")
    } else {
        format!("Artifact SHA-256 {prefix}")
    }
}

fn engine_settings_summary(capabilities_json: Option<&str>) -> String {
    let Some(capabilities_json) = capabilities_json else {
        return "Runtime setting support was not recorded for this run.".to_owned();
    };
    let Ok(capabilities) = serde_json::from_str::<EngineCapabilities>(capabilities_json) else {
        return "Runtime setting support could not be read.".to_owned();
    };
    let settings = [
        (EngineSetting::Temperature, "temperature"),
        (EngineSetting::FallbackTemperatures, "fallback temperatures"),
        (EngineSetting::BatchSize, "batch size"),
        (EngineSetting::BeamSize, "beam size"),
        (EngineSetting::BestOf, "best-of"),
        (EngineSetting::Dtype, "dtype"),
        (EngineSetting::VramLimit, "VRAM limit"),
    ];
    let supported = settings
        .iter()
        .filter_map(|(setting, label)| capabilities.settings.contains(setting).then_some(*label))
        .collect::<Vec<_>>();
    let unsupported = settings
        .iter()
        .filter_map(|(setting, label)| (!capabilities.settings.contains(setting)).then_some(*label))
        .collect::<Vec<_>>();
    let translation = match capabilities.supports_translation {
        Some(true) => "supported",
        Some(false) => "not supported",
        None => "not reported",
    };
    format!(
        "English translation: {translation} · Runtime controls: {} · Not exposed: {}",
        if supported.is_empty() {
            "none".to_owned()
        } else {
            supported.join(", ")
        },
        unsupported.join(", ")
    )
}

fn ignored_run_settings(
    capabilities_json: Option<&str>,
    effective_config_json: &str,
) -> Option<String> {
    let capabilities = serde_json::from_str::<EngineCapabilities>(capabilities_json?).ok()?;
    let config = serde_json::from_str::<serde_json::Value>(effective_config_json).ok()?;
    let model = config.get("model")?;
    let mut ignored = Vec::new();
    let unsupported = |setting| !capabilities.settings.contains(&setting);

    if unsupported(EngineSetting::Temperature)
        && model
            .get("temperature")
            .and_then(serde_json::Value::as_f64)
            .is_some_and(|value| value != 0.0)
    {
        ignored.push(format!("temperature {}", model["temperature"]));
    }
    if unsupported(EngineSetting::FallbackTemperatures)
        && model
            .get("fallback_temperatures")
            .is_some_and(|value| value != &serde_json::json!([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    {
        ignored.push("fallback temperatures".to_owned());
    }
    for (setting, key, label, default) in [
        (EngineSetting::BatchSize, "batch_size", "batch size", 1),
        (EngineSetting::BeamSize, "beam_size", "beam size", 5),
        (EngineSetting::BestOf, "best_of", "best-of", 5),
    ] {
        if unsupported(setting)
            && model
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .is_some_and(|value| value != default)
        {
            ignored.push(format!("{label} {}", model[key]));
        }
    }
    if unsupported(EngineSetting::Dtype)
        && model
            .get("dtype")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|value| value != "auto")
    {
        let precision = model["dtype"].as_str().unwrap_or("unknown");
        ignored.push(format!("precision {precision}"));
    }
    if unsupported(EngineSetting::VramLimit)
        && model
            .get("max_vram_gb")
            .is_some_and(|value| !value.is_null())
    {
        ignored.push(format!("VRAM limit {} GB", model["max_vram_gb"]));
    }
    if !capabilities.hotwords
        && model
            .get("hotwords")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|words| !words.is_empty())
    {
        ignored.push("configured hotwords".to_owned());
    }
    if capabilities.timing != TimingSupport::Word
        && model
            .get("word_timestamps")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
    {
        ignored.push("word timestamps".to_owned());
    }

    (!ignored.is_empty()).then(|| format!("Configured but ignored: {}", ignored.join(", ")))
}

fn settings_support_preview(
    runtime: Runtime,
    adapter: Option<ModelAdapter>,
    word_timing_support: Option<bool>,
) -> String {
    if runtime == Runtime::Http {
        return "HTTP request controls: temperature. Fallback temperatures, batch size, beam size, best-of, dtype, and VRAM limit are not exposed by this request.".to_owned();
    }
    match adapter {
        Some(ModelAdapter::WhisperCpp) => "Whisper.cpp controls: temperature, fallback temperatures, beam size, and best-of. It returns segment timings only; batch size, dtype, and VRAM limit are not exposed.".to_owned(),
        Some(ModelAdapter::Wavo) => format!("Wavo does not expose temperature, fallback temperatures, batch size, beam size, best-of, dtype, or a VRAM limit. {}", word_timing_support.map_or_else(|| "Word timing support is model-specific.".to_owned(), |supported| if supported { "This model supports word timestamps.".to_owned() } else { "This model does not support word timestamps.".to_owned() })),
        Some(ModelAdapter::TranscribeCpp) => "transcribe.cpp setting support depends on the loaded GGUF model. Whisper-family controls are detected at model load and recorded with the run.".to_owned(),
        Some(ModelAdapter::TinyAsr) => "TinyASR is a CPU-only prototype. It supports beam size, hotwords, and word timestamps; translation and GPU controls are unavailable.".to_owned(),
        None => "Choose a catalog model to preview adapter controls. Exact model-level support is recorded when a run loads the model.".to_owned(),
    }
}

fn unsupported_configured_settings(
    config: &EffectiveConfig,
    adapter: Option<ModelAdapter>,
) -> Vec<&'static str> {
    let model = &config.model;
    let unsupported = match model.runtime {
        Runtime::Http => vec![
            (
                model.fallback_temperatures != [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                "fallback temperatures",
            ),
            (model.batch_size != 1, "batch size"),
            (model.beam_size != 5, "beam size"),
            (model.best_of != 5, "best-of"),
            (model.dtype != lecturetron_config::Dtype::Auto, "precision"),
            (model.max_vram_gb.is_some(), "VRAM limit"),
        ],
        Runtime::Auto => match adapter {
            Some(ModelAdapter::WhisperCpp) => vec![
                (false, "fallback temperatures"),
                (model.batch_size != 1, "batch size"),
                (false, "beam size"),
                (false, "best-of"),
                (model.dtype != lecturetron_config::Dtype::Auto, "precision"),
                (model.max_vram_gb.is_some(), "VRAM limit"),
            ],
            Some(ModelAdapter::Wavo) => vec![
                (model.temperature != 0.0, "temperature"),
                (
                    model.fallback_temperatures != [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                    "fallback temperatures",
                ),
                (model.batch_size != 1, "batch size"),
                (model.beam_size != 5, "beam size"),
                (model.best_of != 5, "best-of"),
                (model.dtype != lecturetron_config::Dtype::Auto, "precision"),
                (model.max_vram_gb.is_some(), "VRAM limit"),
            ],
            // transcribe.cpp capabilities depend on the loaded model. Unknown adapters
            // cannot be accurately checked before a model is loaded.
            Some(ModelAdapter::TranscribeCpp) | None => return Vec::new(),
            Some(ModelAdapter::TinyAsr) => vec![
                (model.temperature != 0.0, "temperature"),
                (
                    model.fallback_temperatures != [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                    "fallback temperatures",
                ),
                (model.batch_size != 1, "batch size"),
                (model.best_of != 5, "best-of"),
                (model.dtype != lecturetron_config::Dtype::Auto, "precision"),
                (model.max_vram_gb.is_some(), "VRAM limit"),
            ],
        },
    };
    unsupported
        .into_iter()
        .filter_map(|(is_configured, name)| is_configured.then_some(name))
        .collect()
}

fn sort_diagnostic_devices(devices: &mut [ComputeDevice], sort: DiagnosticSort) {
    match sort {
        DiagnosticSort::Name => devices.sort_by_key(|device| device.name.to_lowercase()),
        DiagnosticSort::Api => devices.sort_by_key(|device| format!("{:?}", device.api)),
        DiagnosticSort::Memory => {
            devices.sort_by_key(|device| std::cmp::Reverse(device.total_memory_bytes))
        }
    }
}

fn device_remediation(device: &ComputeDevice, catalog: Option<&ModelCatalogReport>) -> String {
    if device.kind == lecturetron_domain::DeviceKind::Cpu {
        return "CPU inference is available as a fallback for every supported model runtime."
            .to_owned();
    }
    if device.kind == lecturetron_domain::DeviceKind::SoftwareGpu {
        return "This is a software GPU adapter; use CPU or select a hardware GPU for inference."
            .to_owned();
    }
    let api = compute_api_key(&device.api);
    let Some(runtime) = catalog.and_then(|catalog| {
        catalog.runtimes.iter().find(|runtime| {
            runtime
                .compute_apis
                .iter()
                .any(|supported| supported.to_lowercase().contains(api))
        })
    }) else {
        return format!(
            "No built model adapter reports {}; use CPU or enable a compatible runtime.",
            api
        );
    };
    if !runtime.build_enabled {
        return format!(
            "{} supports this API but is not built; enable its Cargo feature to use this device.",
            runtime.adapter.as_str()
        );
    }
    if !runtime.hardware_qualified {
        return format!(
            "{} is built, but this hardware path still needs a device smoke test; model memory fit is separate.",
            runtime.adapter.as_str()
        );
    }
    if device.total_memory_bytes.is_none() {
        return "Runtime is qualified; VRAM is unreported, so model memory fit remains unknown."
            .to_owned();
    }
    "Runtime is qualified; choose a compatible model with a measured fit for this device."
        .to_owned()
}

fn compute_api_key(api: &ComputeApi) -> &'static str {
    match api {
        ComputeApi::Cpu => "cpu",
        ComputeApi::Cuda { .. } => "cuda",
        ComputeApi::Vulkan { .. } => "vulkan",
        ComputeApi::Dx12 { .. } => "dx12",
        ComputeApi::DirectMl { .. } => "directml",
        ComputeApi::Metal { .. } => "metal",
        ComputeApi::CoreMl => "coreml",
        ComputeApi::Other { .. } => "other",
    }
}

fn run_device_label(actual_device_json: Option<&str>) -> String {
    let Some(actual_device_json) = actual_device_json else {
        return "device unknown".to_owned();
    };
    if let Ok(api) = serde_json::from_str::<ComputeApi>(actual_device_json) {
        return match api {
            ComputeApi::Cpu => "CPU".to_owned(),
            ComputeApi::Cuda { device_index } => format!("CUDA · device {device_index}"),
            ComputeApi::Vulkan {
                adapter_id: Some(adapter_id),
            } if !adapter_id.trim().is_empty() => {
                format!("Vulkan · {adapter_id}")
            }
            ComputeApi::Vulkan { .. } => "Vulkan".to_owned(),
            ComputeApi::Dx12 {
                adapter_id: Some(adapter_id),
            } if !adapter_id.trim().is_empty() => {
                format!("DirectX 12 · {adapter_id}")
            }
            ComputeApi::Dx12 { .. } => "DirectX 12".to_owned(),
            ComputeApi::DirectMl {
                adapter_id: Some(adapter_id),
            } if !adapter_id.trim().is_empty() => {
                format!("DirectML · {adapter_id}")
            }
            ComputeApi::DirectMl { .. } => "DirectML".to_owned(),
            ComputeApi::Metal {
                adapter_id: Some(adapter_id),
            } if !adapter_id.trim().is_empty() => {
                format!("Metal · {adapter_id}")
            }
            ComputeApi::Metal { .. } => "Metal".to_owned(),
            ComputeApi::CoreMl => "Core ML".to_owned(),
            ComputeApi::Other { name } => name,
        };
    }
    serde_json::from_str::<serde_json::Value>(actual_device_json)
        .ok()
        .and_then(|value| value.get("legacy_device")?.as_str().map(str::to_owned))
        .map_or_else(
            || "device unknown".to_owned(),
            |device| format!("Legacy · {device}"),
        )
}

const MODEL_MEMORY_RESERVE_BYTES: u64 = 1_000_000_000;

fn model_memory_status(
    variant: &ModelVariant,
    devices: &[ComputeDevice],
    budget_gb: Option<f32>,
) -> String {
    let current_device_measurement = variant.memory_measurements.iter().find(|measurement| {
        devices.iter().any(|device| {
            device.name.eq_ignore_ascii_case(&measurement.device_name)
                && compute_api_key(&device.api).eq_ignore_ascii_case(&measurement.compute_api)
        })
    });
    let measurement = current_device_measurement.or_else(|| variant.memory_measurements.first());
    let Some(measurement) = measurement else {
        return budget_gb.map_or_else(
            || "VRAM fit unmeasured".to_owned(),
            |budget| format!("VRAM fit unmeasured · {:.1} GB budget", budget),
        );
    };
    let incremental_bytes = measurement.measured_incremental_vram_bytes();
    let peak_gb = measurement.measured_peak_vram_bytes as f64 / 1_000_000_000.0;
    let incremental_gb = incremental_bytes as f64 / 1_000_000_000.0;
    let baseline_status = measurement.baseline_vram_bytes.map_or_else(
        || "baseline unknown".to_owned(),
        |baseline| format!("{:.2} GB baseline", baseline as f64 / 1_000_000_000.0),
    );
    let budget_status = budget_gb.map(|budget| {
        if current_device_measurement.is_none() {
            return format!("{:.1} GB target not validated on this device", budget);
        }
        let required_gb = incremental_gb + MODEL_MEMORY_RESERVE_BYTES as f64 / 1_000_000_000.0;
        if required_gb <= f64::from(budget) {
            format!("within {:.1} GB budget incl. 1.0 GB reserve", budget)
        } else {
            format!("over {:.1} GB budget incl. 1.0 GB reserve", budget)
        }
    });
    let current_fit = devices
        .iter()
        .find(|device| {
            device.name.eq_ignore_ascii_case(&measurement.device_name)
                && compute_api_key(&device.api).eq_ignore_ascii_case(&measurement.compute_api)
        })
        .map(|device| {
            variant_memory_fit(
                variant,
                &device.name,
                compute_api_key(&device.api),
                device.free_memory_bytes,
                MODEL_MEMORY_RESERVE_BYTES,
            )
        });
    let fit_status = match current_fit {
        Some(MemoryFit::Fits) => "fits current free memory with 1.0 GB reserve",
        Some(MemoryFit::Tight) => "tight against current free memory and 1.0 GB reserve",
        Some(MemoryFit::DoesNotFit) => "exceeds current free memory",
        Some(MemoryFit::Unknown) | None => "current device fit unknown",
    };
    let budget_status = budget_status
        .map(|status| format!(" · {status}"))
        .unwrap_or_default();
    format!(
        "{peak_gb:.2} GB sampled adapter peak · {baseline_status} · {incremental_gb:.2} GB increase · {} {} · {fit_status}{budget_status}",
        measurement.device_name, measurement.compute_api
    )
}

fn measured_model_budget_recommendation(
    runtime: Runtime,
    catalog: Option<&ModelCatalogReport>,
    compatible_model_ids: &[String],
    devices: &[ComputeDevice],
    budget_gb: Option<f32>,
) -> String {
    if runtime == Runtime::Http {
        return "Remote HTTP inference does not use local GPU VRAM.".to_owned();
    }
    let Some(budget_gb) = budget_gb else {
        return "Choose a VRAM profile to compare measured model fits for this device.".to_owned();
    };
    let Some(catalog) = catalog else {
        return "Model memory evidence is unavailable; GPU fit remains unknown.".to_owned();
    };

    let candidate = catalog
        .variants
        .iter()
        .filter(|variant| compatible_model_ids.contains(&variant.id))
        .flat_map(|variant| {
            variant
                .memory_measurements
                .iter()
                .filter_map(move |measurement| {
                    devices
                        .iter()
                        .find(|device| {
                            device.kind != lecturetron_domain::DeviceKind::Cpu
                                && device.kind != lecturetron_domain::DeviceKind::SoftwareGpu
                                && device.name.eq_ignore_ascii_case(&measurement.device_name)
                                && compute_api_key(&device.api)
                                    .eq_ignore_ascii_case(&measurement.compute_api)
                        })
                        .filter(|device| {
                            let required = measurement
                                .measured_incremental_vram_bytes()
                                .saturating_add(MODEL_MEMORY_RESERVE_BYTES);
                            f64::from(budget_gb) * 1_000_000_000.0 >= required as f64
                                && device
                                    .free_memory_bytes
                                    .is_some_and(|free| free >= required)
                        })
                        .map(|device| (variant, measurement, device))
                })
        })
        .min_by_key(|(_, measurement, _)| measurement.measured_incremental_vram_bytes());

    let Some((variant, measurement, _device)) = candidate else {
        return format!(
            "No exact-device measured model fits the {:.1} GB target with a 1.0 GB reserve; use CPU or treat GPU fit as unknown.",
            budget_gb
        );
    };
    let peak_gb = measurement.measured_incremental_vram_bytes() as f64 / 1_000_000_000.0;
    format!(
        "Measured fit candidate: {} · {} {} · {:.2} GB sampled increase plus 1.0 GB reserve fits the {:.1} GB target. This model/backend pair is not quality-qualified.",
        variant.id, measurement.device_name, measurement.compute_api, peak_gb, budget_gb
    )
}

fn is_activation_key(key: &str) -> bool {
    matches!(key, "enter" | "space")
}

fn is_dark_appearance(appearance: WindowAppearance) -> bool {
    matches!(
        appearance,
        WindowAppearance::Dark | WindowAppearance::VibrantDark
    )
}

fn can_start_export(is_active: bool, has_revision: bool, has_formats: bool) -> bool {
    !is_active && has_revision && has_formats
}

fn partow_icon(name: &str, color: u32) -> impl IntoElement {
    let source: &[u8] = match name {
        "folder" => include_bytes!("../assets/partow/folder.svg"),
        "dashboard" => include_bytes!("../assets/partow/dashboard.svg"),
        "file" => include_bytes!("../assets/partow/file.svg"),
        "stream" => include_bytes!("../assets/partow/stream.svg"),
        "agent-run" => include_bytes!("../assets/partow/agent-run.svg"),
        "download" => include_bytes!("../assets/partow/download.svg"),
        "settings" => include_bytes!("../assets/partow/settings.svg"),
        "model" => include_bytes!("../assets/partow/model.svg"),
        _ => include_bytes!("../assets/partow/diagnostics.svg"),
    };
    let markup = String::from_utf8_lossy(source).replace("currentColor", &format!("#{color:06X}"));
    svg()
        .data(markup.as_bytes())
        .size_full()
        .text_color(rgb(color))
}

fn export_action_path(files: &[String], output_dir: &str) -> PathBuf {
    files
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(output_dir))
}

fn audio_seek_target(key: &str, playhead_seconds: f64, duration_seconds: f64) -> Option<f64> {
    match key {
        "arrowleft" => Some((playhead_seconds - 5.0).max(0.0)),
        "arrowright" => Some((playhead_seconds + 5.0).min(duration_seconds.max(0.0))),
        "home" => Some(0.0),
        "end" => Some(duration_seconds.max(0.0)),
        _ => None,
    }
}

fn choose_audio_source<'a>(
    sources: impl Iterator<Item = &'a SourceSummary> + Clone,
    selected_id: Option<&str>,
) -> Option<&'a SourceSummary> {
    selected_id
        .and_then(|selected_id| {
            sources
                .clone()
                .find(|source| source.id.as_str() == selected_id)
        })
        .or_else(|| sources.into_iter().next())
}

fn source_for_run<'a>(
    sources: &'a [SourceSummary],
    source_digest: &str,
) -> Option<&'a SourceSummary> {
    sources.iter().find(|source| source.digest == source_digest)
}

fn run_realtime_factor(
    elapsed_ms: Option<i64>,
    range_ms: Option<(i64, i64)>,
    source_digest: &str,
    sources: &[SourceSummary],
) -> Option<f64> {
    let elapsed_ms = elapsed_ms?;
    let audio_duration_ms = range_ms
        .map(|(start_ms, end_ms)| end_ms.checked_sub(start_ms))
        .unwrap_or_else(|| {
            source_for_run(sources, source_digest).and_then(|source| source.duration_ms)
        })?;
    if elapsed_ms < 0 || audio_duration_ms <= 0 {
        return None;
    }
    Some(elapsed_ms as f64 / audio_duration_ms as f64)
}

fn segment_page_offset(index: usize, page_size: usize) -> usize {
    index
        .checked_div(page_size)
        .map_or(0, |page| page * page_size)
}

fn format_action(action: lecturetron_ops::WorkspaceNextAction) -> &'static str {
    use lecturetron_ops::WorkspaceNextAction as A;
    match action {
        A::ImportAudio => "import audio",
        A::ConfigureRun => "configure a run",
        A::ResumeRun => "resume the latest run",
        A::MonitorRun => "monitor the active run",
        A::ReviewTranscript => "review the transcript",
        A::ExportTranscript => "export the transcript",
    }
}

fn format_duration(duration_ms: i64) -> String {
    let seconds = duration_ms.max(0) / 1000;
    format!(
        "{:02}:{:02}:{:02}",
        seconds / 3600,
        (seconds / 60) % 60,
        seconds % 60
    )
}

fn aggregate_speech_ratios(
    mut measurements: impl Iterator<Item = (f64, Option<f64>)>,
) -> Option<f64> {
    let (weighted_seconds, total_seconds) = measurements.try_fold(
        (0.0, 0.0),
        |(weighted_seconds, total_seconds), (duration_seconds, ratio)| {
            let ratio = ratio?;
            if !duration_seconds.is_finite() || !ratio.is_finite() || !(0.0..=1.0).contains(&ratio)
            {
                return None;
            }
            if duration_seconds <= 0.0 {
                return Some((weighted_seconds, total_seconds));
            }
            Some((
                weighted_seconds + duration_seconds * ratio,
                total_seconds + duration_seconds,
            ))
        },
    )?;
    (total_seconds > 0.0).then_some(weighted_seconds / total_seconds)
}

fn format_timestamp(seconds: f64) -> String {
    let total = seconds.max(0.0).floor() as u64;
    format!(
        "{:02}:{:02}:{:02}",
        total / 3600,
        (total / 60) % 60,
        total % 60
    )
}

fn format_activity_age(timestamp: i64) -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs());
    let timestamp = u64::try_from(timestamp).unwrap_or_default();
    let elapsed = now.saturating_sub(timestamp);
    if elapsed < 60 {
        "just now".to_owned()
    } else if elapsed < 3_600 {
        format!("{} min ago", elapsed / 60)
    } else if elapsed < 86_400 {
        format!("{} hr ago", elapsed / 3_600)
    } else {
        format!("{} days ago", elapsed / 86_400)
    }
}

fn compact_diff_text(text: Option<&str>) -> String {
    let Some(text) = text else {
        return "∅".to_owned();
    };
    let mut characters = text.chars();
    let compact: String = characters.by_ref().take(100).collect();
    if characters.next().is_some() {
        format!("{compact}…")
    } else if compact.is_empty() {
        "∅".to_owned()
    } else {
        compact
    }
}

fn legacy_import_status(summary: &LegacyImportSummary) -> Option<String> {
    let mut notes = Vec::new();
    if !summary.missing_sources.is_empty() {
        notes.push(format!(
            "{} audio source(s) were missing",
            summary.missing_sources.len()
        ));
    }
    if !summary.unimported_runs.is_empty() {
        notes.push(format!(
            "{} run record(s) could not be imported",
            summary.unimported_runs.len()
        ));
    }
    if !summary.unimported_chunk_diagnostics.is_empty() {
        notes.push(format!(
            "{} chunk diagnostic(s) could not be imported",
            summary.unimported_chunk_diagnostics.len()
        ));
    }
    if !summary.unimported_revisions.is_empty() {
        notes.push(format!(
            "{} transcript revision(s) could not be imported",
            summary.unimported_revisions.len()
        ));
    }
    if !summary.unimported_exports.is_empty() {
        notes.push(format!(
            "{} export record(s) could not be imported",
            summary.unimported_exports.len()
        ));
    }
    (!notes.is_empty()).then(|| {
        format!(
            "Python project imported with compatibility notes: {}.",
            notes.join("; ")
        )
    })
}

fn is_rtl_text(text: &str, language_tag: Option<&str>) -> bool {
    let language_is_rtl = language_tag.is_some_and(|tag| {
        matches!(
            tag.split('-').next().unwrap_or_default(),
            "ar" | "fa" | "ur" | "ps"
        )
    });
    text.chars()
        .find(|character| character.is_alphabetic())
        .map(|character| {
            matches!(character as u32, 0x0590..=0x08ff | 0xfb1d..=0xfdff | 0xfe70..=0xfeff)
        })
        .unwrap_or(language_is_rtl)
}

fn isolate_rtl_text(text: &str, language_tag: Option<&str>) -> String {
    if is_rtl_text(text, language_tag) {
        format!("\u{2068}{text}\u{2069}")
    } else {
        text.to_owned()
    }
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

fn backend_for_runtime(runtime: Runtime, local_backend: AsrBackend) -> AsrBackend {
    if runtime == Runtime::Http {
        AsrBackend::Http
    } else {
        local_backend
    }
}

fn run_uses_http_asr(runtime: Runtime, saved_engine_id: Option<&str>) -> bool {
    saved_run_backend(saved_engine_id).map_or(runtime == Runtime::Http, |backend| {
        backend == AsrBackend::Http
    })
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

fn split_text_midpoint(text: &str) -> Option<(String, String)> {
    let words: Vec<_> = text.split_whitespace().collect();
    if words.len() < 2 {
        return None;
    }
    let midpoint = words.len() / 2;
    Some((words[..midpoint].join(" "), words[midpoint..].join(" ")))
}

fn reveal_path(path: &std::path::Path) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    let result = {
        if path.is_dir() {
            Command::new("explorer").arg(path).spawn().map(|_| ())
        } else {
            Command::new("explorer")
                .arg(format!("/select,{}", path.display()))
                .spawn()
                .map(|_| ())
        }
    };
    #[cfg(target_os = "macos")]
    let result = Command::new("open").arg("-R").arg(path).spawn().map(|_| ());
    #[cfg(all(unix, not(target_os = "macos")))]
    let result = Command::new("xdg-open")
        .arg(path.parent().unwrap_or(path))
        .spawn()
        .map(|_| ());
    result.map_err(|error| error.to_string())
}

fn main() {
    application().run(|cx: &mut App| {
        initialize_app_globals(cx);
        let bounds = Bounds::centered(None, size(px(1440.), px(900.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            |window, cx| {
                window.set_window_title("LectureTron");
                cx.new(|cx| {
                    let mut workspace = Workspace::new(window, cx);
                    workspace.load_projects();
                    workspace
                })
            },
        )
        .detach_and_log_err(cx);
        cx.activate(true);
    });
}

fn initialize_app_globals(cx: &mut App) {
    gpui_base::init(cx);
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Modifiers, TestAppContext, VisualTestContext, point};
    use lecturetron_domain::DeviceKind;

    #[test]
    fn tinyasr_global_engine_forces_cpu_device() {
        assert_eq!(
            normalized_device_for_engine(
                InferenceEngineChoice::TinyAsr,
                &DevicePreference::Vulkan { adapter_id: None }
            ),
            DevicePreference::Cpu
        );
        assert_eq!(
            normalized_device_for_engine(
                InferenceEngineChoice::Wavo,
                &DevicePreference::Vulkan { adapter_id: None }
            ),
            DevicePreference::Vulkan { adapter_id: None }
        );
    }

    fn test_audio_snapshot(path: PathBuf) -> WorkspaceSnapshot {
        WorkspaceSnapshot {
            schema_version: 3,
            project: ProjectSummary {
                id: lecturetron_domain::ProjectId::new("test-project")
                    .expect("project ID is valid"),
                name: "test-project".to_owned(),
                title: "Audio test project".to_owned(),
                language: "fa".to_owned(),
                state: "ready".to_owned(),
                source_count: 1,
                created_at: 1,
                path,
            },
            sources: vec![SourceSummary {
                id: lecturetron_domain::SourceId::new("test-source").expect("source ID is valid"),
                path: "fixture.wav".to_owned(),
                original_name: "fixture.wav".to_owned(),
                digest: "fixture-source".to_owned(),
                size_bytes: 1,
                duration_ms: Some(20_000),
                copied: false,
                added_at: 1,
            }],
            unavailable_source_ids: Vec::new(),
            latest_run: None,
            latest_revision: None,
            recent_exports: Vec::new(),
            recent_activity: Vec::new(),
            unresolved_review_items: Vec::new(),
            doubtful_segments: 0,
            low_confidence_words: 0,
            next_action: lecturetron_ops::WorkspaceNextAction::ReviewTranscript,
        }
    }

    fn test_waveform() -> WaveformSnapshot {
        WaveformSnapshot {
            schema_version: 1,
            bucket_ms: 100,
            duration_seconds: 20.0,
            buckets: Vec::new(),
        }
    }

    fn imported_project_summary() -> LegacyImportSummary {
        LegacyImportSummary {
            project: ProjectSummary {
                id: lecturetron_domain::ProjectId::new("legacy-project").expect("valid project ID"),
                name: "legacy-project".to_owned(),
                title: "Legacy project".to_owned(),
                language: "fa".to_owned(),
                state: "ready".to_owned(),
                source_count: 0,
                created_at: 1,
                path: PathBuf::from("projects/legacy-project"),
            },
            imported_sources: 0,
            missing_sources: Vec::new(),
            imported_runs: 0,
            unimported_runs: Vec::new(),
            imported_chunk_diagnostics: 0,
            unimported_chunk_diagnostics: Vec::new(),
            imported_engine_segments: 0,
            imported_revisions: 0,
            unimported_revisions: Vec::new(),
            imported_exports: 0,
            unimported_exports: Vec::new(),
            archived_legacy_files: 0,
        }
    }

    #[test]
    fn python_project_import_is_discoverable_and_reports_compatibility_gaps() {
        assert!(
            PaletteCommand::matching("import python")
                .iter()
                .any(|(command, _)| matches!(command, PaletteCommand::ImportPython))
        );

        let mut summary = imported_project_summary();
        assert_eq!(legacy_import_status(&summary), None);
        summary.missing_sources.push(PathBuf::from("lecture.wav"));
        summary.unimported_runs.push("old-run".to_owned());
        summary.unimported_revisions.push("old-revision".to_owned());

        let report = legacy_import_status(&summary).expect("compatibility report is shown");
        assert!(report.contains("1 audio source(s) were missing"));
        assert!(report.contains("1 run record(s) could not be imported"));
        assert!(report.contains("1 transcript revision(s) could not be imported"));
    }

    #[test]
    fn cancel_run_command_describes_adapter_checkpoint_and_retry_behavior() {
        assert!(
            PaletteCommand::matching("cancel active run")
                .iter()
                .any(|(command, _)| matches!(command, PaletteCommand::CancelRun))
        );
        assert!(CANCEL_REQUESTED_STATUS.contains("adapter's next checkpoint"));
        assert!(CANCEL_REQUESTED_STATUS.contains("can be retried"));
    }

    #[gpui::test]
    async fn workspace_panes_follow_compact_and_wide_window_sizes(cx: &mut TestAppContext) {
        let window = cx
            .update(|cx| {
                let bounds = Bounds::centered(None, size(px(800.), px(600.)), cx);
                cx.open_window(
                    WindowOptions {
                        window_bounds: Some(WindowBounds::Windowed(bounds)),
                        ..Default::default()
                    },
                    |window, cx| cx.new(|cx| Workspace::new(window, cx)),
                )
            })
            .await
            .expect("workspace window opens in the headless GPUI test context");
        let mut visual = VisualTestContext::from_window(window.into(), cx);
        let _workspace = window
            .root(&mut visual)
            .expect("headless window has a workspace root");

        assert!(visual.debug_bounds("workspace-explorer").is_none());
        assert!(visual.debug_bounds("workspace-inspector").is_none());

        visual.simulate_resize(size(px(900.), px(700.)));
        visual.run_until_parked();
        assert_eq!(
            visual
                .debug_bounds("workspace-explorer")
                .expect("explorer is visible above the compact breakpoint")
                .size
                .width
                .as_f32(),
            232.0
        );
        assert!(
            visual.debug_bounds("workspace-inspector").is_none(),
            "inspector stays hidden until the current page has a selection"
        );

        visual.simulate_resize(size(px(1440.), px(900.)));
        visual.run_until_parked();
        assert!(visual.debug_bounds("workspace-inspector").is_none());
    }

    #[gpui::test]
    async fn opening_project_loads_snapshot_and_workspace_pages(cx: &mut TestAppContext) {
        let temporary_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp");
        let project_root = tempfile::tempdir_in(temporary_root).expect("temporary project root");
        let project = create_project(project_root.path(), "GPUI workflow smoke")
            .expect("project creation succeeds");
        let (workspace, visual) = cx.add_window_view(Workspace::new);

        workspace.update_in(visual, |workspace, _window, cx| {
            workspace.select_project(project.path.clone(), cx);
        });
        visual.run_until_parked();

        let loaded = workspace.read_with(visual, |workspace, _cx| {
            (
                workspace.selected.clone(),
                workspace.page,
                workspace
                    .snapshot
                    .as_ref()
                    .map(|snapshot| snapshot.project.title.clone()),
                workspace.error.clone(),
            )
        });
        assert_eq!(loaded.0.as_deref(), Some(project.path.as_path()));
        assert_eq!(loaded.1, Page::Overview);
        assert_eq!(loaded.2.as_deref(), Some("GPUI workflow smoke"));
        assert_eq!(loaded.3, None);

        let projects_nav = visual
            .debug_bounds("workspace-nav-Projects")
            .expect("project navigation control is visible");
        visual.simulate_click(
            point(
                projects_nav.origin.x + projects_nav.size.width / 2.0,
                projects_nav.origin.y + projects_nav.size.height / 2.0,
            ),
            Modifiers::none(),
        );
        visual.run_until_parked();
        assert_eq!(
            workspace.read_with(visual, |workspace, _cx| workspace.page),
            Page::Projects
        );

        visual.simulate_keystrokes("ctrl-5");
        visual.run_until_parked();
        assert_eq!(
            workspace.read_with(visual, |workspace, _cx| workspace.page),
            Page::Runs
        );
    }

    #[gpui::test]
    async fn project_creation_keeps_actions_visible_and_scrolls_audio_list(
        cx: &mut TestAppContext,
    ) {
        cx.update(initialize_app_globals);
        let (workspace, visual) = cx.add_window_view(Workspace::new);
        visual.run_until_parked();
        assert!(visual.debug_bounds("workspace-nav-Overview").is_none());
        assert!(visual.debug_bounds("workspace-nav-Settings").is_some());
        assert!(visual.debug_bounds("workspace-nav-Models Hub").is_some());
        assert!(visual.debug_bounds("workspace-nav-Doctor").is_some());
        assert!(visual.debug_bounds("new-project-action").is_none());
        assert!(visual.debug_bounds("add-audio-action").is_none());
        let new_project = visual
            .debug_bounds("projects-create-project")
            .expect("project creation stays on the Projects screen");
        visual.simulate_click(
            point(
                new_project.origin.x + new_project.size.width / 2.0,
                new_project.origin.y + new_project.size.height / 2.0,
            ),
            Modifiers::none(),
        );
        visual.run_until_parked();

        assert!(workspace.read_with(visual, |workspace, _cx| workspace.project_creation_open));
        let input_bounds = visual
            .debug_bounds("project-name-input")
            .expect("project name input is rendered");
        visual.simulate_click(
            point(
                input_bounds.origin.x + input_bounds.size.width / 2.0,
                input_bounds.origin.y + input_bounds.size.height / 2.0,
            ),
            Modifiers::none(),
        );
        visual.run_until_parked();

        workspace.update_in(visual, |workspace, _window, cx| {
            workspace.project_audio_files = (0..30)
                .map(|index| PathBuf::from(format!("lecture-{index}.opus")))
                .collect();
            cx.notify();
        });
        visual.run_until_parked();

        let actions = visual
            .debug_bounds("project-creation-actions")
            .expect("create and cancel controls are rendered above the audio list");
        let first_audio = visual
            .debug_bounds("project-audio-0")
            .expect("first audio entry is rendered");
        assert!(actions.origin.y < first_audio.origin.y);

        let scroll_area = visual
            .debug_bounds("project-creation-scroll")
            .expect("project creation page has a scroll viewport");
        assert!(
            actions.origin.y + actions.size.height
                <= scroll_area.origin.y + scroll_area.size.height,
            "create and cancel controls are visible before scrolling"
        );
        let last_audio_before_scroll = visual
            .debug_bounds("project-audio-29")
            .expect("last audio entry is present before scrolling");
        assert!(
            last_audio_before_scroll.origin.y > scroll_area.origin.y + scroll_area.size.height,
            "the final audio entry starts below the visible viewport"
        );
        visual.simulate_event(gpui::ScrollEvent {
            position: point(
                scroll_area.origin.x + scroll_area.size.width / 2.0,
                scroll_area.origin.y + scroll_area.size.height / 2.0,
            ),
            delta: gpui::ScrollDelta::Pixels(point(px(0.), px(-800.))),
            modifiers: Modifiers::none(),
            touch_phase: gpui::TouchPhase::Moved,
            source: gpui::ScrollSource::Pointer,
        });
        visual.run_until_parked();
        let last_audio_after_scroll = visual
            .debug_bounds("project-audio-29")
            .expect("the bottom audio entry remains rendered after scrolling");
        assert!(
            last_audio_after_scroll.origin.y < last_audio_before_scroll.origin.y,
            "scrolling moves the bottom of the audio list into view"
        );
        assert!(
            last_audio_after_scroll.origin.y + last_audio_after_scroll.size.height
                > scroll_area.origin.y
                && last_audio_after_scroll.origin.y
                    < scroll_area.origin.y + scroll_area.size.height,
            "scrolling brings the final audio entry into the viewport"
        );

        assert!(cx.update(|cx| cx.has_global::<gpui_base::GlobalState>()));
    }

    #[gpui::test]
    async fn downloads_sidebar_action_opens_the_floating_manager_without_a_project(
        cx: &mut TestAppContext,
    ) {
        cx.update(initialize_app_globals);
        let (_workspace, visual) = cx.add_window_view(Workspace::new);
        visual.run_until_parked();
        let downloads = visual
            .debug_bounds("workspace-nav-Downloads")
            .expect("global downloads action is visible without a project");
        visual.simulate_click(
            point(
                downloads.origin.x + downloads.size.width / 2.0,
                downloads.origin.y + downloads.size.height / 2.0,
            ),
            Modifiers::none(),
        );
        visual.run_until_parked();
        assert!(visual.debug_bounds("downloads-floating-panel").is_some());
    }

    #[gpui::test]
    async fn workspace_events_refresh_the_selected_project_snapshot(cx: &mut TestAppContext) {
        let temporary_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp");
        let project_root = tempfile::tempdir_in(temporary_root).expect("temporary project root");
        let project = create_project(project_root.path(), "Event refresh smoke")
            .expect("project creation succeeds");
        let audio_path = project_root.path().join("lecture.wav");
        std::fs::write(&audio_path, b"event source fixture").expect("source fixture exists");
        let (workspace, visual) = cx.add_window_view(Workspace::new);

        workspace.update_in(visual, |workspace, _window, cx| {
            workspace.select_project(project.path.clone(), cx);
            workspace.page = Page::Runs;
        });
        visual.run_until_parked();

        let source = add_audio_source(&project.path, &audio_path, false)
            .expect("source is added through shared ops");
        workspace.update_in(visual, |workspace, _window, cx| {
            workspace.consume_workspace_events(cx);
        });

        let refreshed = workspace.read_with(visual, |workspace, _cx| {
            (
                workspace
                    .snapshot
                    .as_ref()
                    .map(|snapshot| snapshot.sources.len()),
                workspace.selected_source_id.clone(),
            )
        });
        assert_eq!(refreshed.0, Some(1));
        assert_eq!(refreshed.1.as_deref(), Some(source.id.as_str()));
    }

    #[gpui::test]
    async fn clicking_transcript_segment_moves_the_shared_audio_playhead(cx: &mut TestAppContext) {
        let (workspace, visual) = cx.add_window_view(Workspace::new);
        let segment_id =
            lecturetron_domain::SegmentId::new("segment-second").expect("segment ID is valid");
        let revision = RevisionSnapshot {
            revision: RevisionSummary {
                id: lecturetron_domain::RevisionId::new("draft-review")
                    .expect("revision ID is valid"),
                parent_revision_id: None,
                source_revision_id: None,
                source_run_id: None,
                name: "Review draft".to_owned(),
                author_label: "Test user".to_owned(),
                status: "draft".to_owned(),
                created_at: 1,
                published_at: None,
            },
            segments: vec![lecturetron_domain::Segment {
                id: segment_id.clone(),
                start_seconds: 12.0,
                end_seconds: 17.0,
                text: "lecture segment".to_owned(),
                language_tag: Some("en".to_owned()),
                speaker: None,
                confidence: Some(0.95),
                words: Vec::new(),
            }],
        };
        workspace.update_in(visual, |workspace, _window, cx| {
            workspace.page = Page::Audio;
            workspace.selected = Some(PathBuf::from("test-project"));
            workspace.selected_source_id = Some("test-source".to_owned());
            workspace.snapshot = Some(test_audio_snapshot(PathBuf::from("test-project")));
            workspace.waveform = Some(test_waveform());
            workspace.transcript = Some(revision);
            cx.notify();
        });
        visual.run_until_parked();

        assert_eq!(
            workspace.read_with(visual, |workspace, _cx| {
                (
                    workspace.page,
                    workspace.snapshot.is_some(),
                    workspace.waveform.is_some(),
                    workspace
                        .transcript
                        .as_ref()
                        .map(|item| item.segments.len()),
                    workspace
                        .current_source()
                        .map(|source| source.id.as_str().to_owned()),
                )
            }),
            (
                Page::Audio,
                true,
                true,
                Some(1),
                Some("test-source".to_owned())
            )
        );

        let _audio_workspace = visual
            .debug_bounds("audio-workspace")
            .expect("audio workspace is rendered");
        let _segment_list = visual
            .debug_bounds("audio-segment-list")
            .expect("audio segment list is rendered");
        let segment = visual
            .debug_bounds("audio-segment-segment-second")
            .expect("audio transcript segment is rendered as an interactive row");
        visual.simulate_click(
            point(
                segment.origin.x + segment.size.width / 2.0,
                segment.origin.y + segment.size.height / 2.0,
            ),
            Modifiers::none(),
        );
        visual.run_until_parked();

        let selected = workspace.read_with(visual, |workspace, _cx| {
            (
                workspace.selected_segment_id.clone(),
                workspace.playhead_seconds,
                workspace.edit_buffer.is_some(),
            )
        });
        assert_eq!(selected.0.as_deref(), Some(segment_id.as_str()));
        assert_eq!(selected.1, 12.0);
        assert!(selected.2, "draft selection opens its editable text input");
    }

    #[gpui::test]
    async fn workspace_review_edit_undo_redo_publish_and_export_workflow(cx: &mut TestAppContext) {
        let temporary_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp");
        let root = tempfile::tempdir_in(temporary_root).expect("temporary project root");
        let project = create_project(root.path(), "Transcript editor smoke")
            .expect("project creation succeeds");
        let segment = lecturetron_domain::Segment {
            id: lecturetron_domain::SegmentId::new("segment-review").expect("segment ID is valid"),
            start_seconds: 1.0,
            end_seconds: 4.0,
            text: "engine original".to_owned(),
            language_tag: Some("en".to_owned()),
            speaker: None,
            confidence: Some(0.94),
            words: Vec::new(),
        };
        let engine_revision_id = {
            let mut store = lecturetron_project::ProjectStore::open(&project.path)
                .expect("created project opens");
            let run_id = store
                .start_run(lecturetron_project::RunStart {
                    profile: None,
                    model_id: Some("fixture-model"),
                    model_artifact_path: None,
                    engine_id: Some("fixture-engine"),
                    actual_device_json: Some(r#"{"api":"cpu"}"#),
                    effective_config_json: "{}",
                    source_digest: "fixture-source",
                    plan_fingerprint: "fixture-plan",
                })
                .expect("fixture engine run starts");
            store
                .save_chunk(
                    &run_id,
                    lecturetron_project::ChunkSave {
                        ordinal: 0,
                        start_seconds: 0.0,
                        end_seconds: 5.0,
                        segments: std::slice::from_ref(&segment),
                        elapsed_ms: 100,
                        error: None,
                        cache_key: "fixture-chunk",
                    },
                )
                .expect("fixture engine output persists");
            store
                .finish_run_with_segments(
                    &run_id,
                    "complete",
                    100,
                    None,
                    Some(std::slice::from_ref(&segment)),
                )
                .expect("fixture engine output becomes an immutable revision");
            store
                .revisions()
                .expect("engine revision catalog loads")
                .into_iter()
                .find(|revision| revision.status == "engine")
                .expect("engine output revision exists")
                .id
        };
        let draft_id = create_draft_revision(
            &project.path,
            engine_revision_id.as_str(),
            "Review draft",
            "Test user",
        )
        .expect("review draft is created");
        let draft =
            revision_snapshot(&project.path, draft_id.as_str()).expect("draft snapshot loads");

        let (workspace, visual) = cx.add_window_view(Workspace::new);
        workspace.update_in(visual, |workspace, _window, cx| {
            workspace.page = Page::Audio;
            workspace.selected = Some(project.path.clone());
            workspace.selected_source_id = Some("test-source".to_owned());
            workspace.snapshot = Some(test_audio_snapshot(project.path.clone()));
            workspace.waveform = Some(test_waveform());
            workspace.transcript = Some(draft);
            cx.notify();
        });
        visual.run_until_parked();

        let row = visual
            .debug_bounds("audio-segment-segment-review")
            .expect("draft audio transcript segment row is visible");
        visual.simulate_click(
            point(
                row.origin.x + row.size.width / 2.0,
                row.origin.y + row.size.height / 2.0,
            ),
            Modifiers::none(),
        );
        visual.run_until_parked();
        workspace.update_in(visual, |workspace, window, cx| {
            let input = workspace
                .edit_buffer
                .as_ref()
                .expect("draft selection opens the editor")
                .clone();
            input.update(cx, |state, cx| {
                state.set_value("reviewed correction", window, cx);
            });
            workspace.save_selected_segment(window, cx);
        });
        assert_eq!(
            revision_snapshot(&project.path, draft_id.as_str())
                .expect("saved draft reloads")
                .segments[0]
                .text,
            "reviewed correction"
        );
        workspace.update_in(visual, |workspace, window, cx| {
            workspace.undo_edit(window, cx);
        });
        assert_eq!(
            revision_snapshot(&project.path, draft_id.as_str())
                .expect("undo snapshot reloads")
                .segments[0]
                .text,
            "engine original"
        );
        workspace.update_in(visual, |workspace, window, cx| {
            workspace.redo_edit(window, cx);
        });
        assert_eq!(
            revision_snapshot(&project.path, draft_id.as_str())
                .expect("redo snapshot reloads")
                .segments[0]
                .text,
            "reviewed correction"
        );
        workspace.update_in(visual, |workspace, _window, cx| {
            workspace.publish_transcript_revision(&project.path, draft_id.as_str(), cx);
        });

        assert_eq!(
            revision_snapshot(&project.path, engine_revision_id.as_str())
                .expect("immutable engine revision remains available")
                .segments[0]
                .text,
            "engine original"
        );
        assert_eq!(
            revision_snapshot(&project.path, draft_id.as_str())
                .expect("published revision reloads")
                .revision
                .status,
            "published"
        );

        let revisions = revision_catalog(&project.path).expect("published revisions load");
        let runs = list_runs(&project.path).expect("fixture run history loads");
        workspace.update_in(visual, |workspace, _window, cx| {
            workspace.page = Page::Exports;
            workspace.revisions = revisions;
            workspace.runs = runs;
            workspace.selected_export_revision = Some(draft_id.as_str().to_owned());
            cx.notify();
        });
        visual.run_until_parked();
        let export_button = visual
            .debug_bounds("export-selected-revision")
            .expect("revision-aware export action is visible");
        visual.simulate_click(
            point(
                export_button.origin.x + export_button.size.width / 2.0,
                export_button.origin.y + export_button.size.height / 2.0,
            ),
            Modifiers::none(),
        );
        visual.run_until_parked();

        let (status, exports) = workspace.read_with(visual, |workspace, _cx| {
            (workspace.export_status.clone(), workspace.exports.clone())
        });
        assert!(
            status
                .as_deref()
                .is_some_and(|status| status.contains("Export complete")),
            "export completes through the GPUI action"
        );
        let export = exports
            .first()
            .expect("completed export appears in history");
        assert_eq!(export.revision_id.as_str(), draft_id.as_str());
        let text_file = export
            .files
            .iter()
            .find(|path| path.ends_with(".txt"))
            .expect("text export is recorded");
        assert!(
            std::fs::read_to_string(text_file)
                .expect("generated text export reads")
                .contains("reviewed correction")
        );
    }

    fn device(name: &str, api: ComputeApi, kind: DeviceKind, memory: Option<u64>) -> ComputeDevice {
        ComputeDevice {
            name: name.to_owned(),
            api,
            kind,
            driver: "test".to_owned(),
            total_memory_bytes: memory,
            free_memory_bytes: memory,
            used_memory_bytes: None,
        }
    }

    #[test]
    fn diagnostic_devices_sort_by_name_and_reported_memory() {
        let mut devices = vec![
            device(
                "Zeta GPU",
                ComputeApi::Vulkan { adapter_id: None },
                DeviceKind::DiscreteGpu,
                Some(8_000_000_000),
            ),
            device(
                "Alpha GPU",
                ComputeApi::Cuda { device_index: 0 },
                DeviceKind::DiscreteGpu,
                Some(4_000_000_000),
            ),
        ];

        sort_diagnostic_devices(&mut devices, DiagnosticSort::Name);
        assert_eq!(devices[0].name, "Alpha GPU");
        sort_diagnostic_devices(&mut devices, DiagnosticSort::Memory);
        assert_eq!(devices[0].name, "Zeta GPU");
    }

    #[test]
    fn latest_run_device_label_uses_the_persisted_compute_api() {
        assert_eq!(run_device_label(Some("{\"api\":\"cpu\"}")), "CPU");
        assert_eq!(
            run_device_label(Some("{\"api\":\"cuda\",\"device_index\":1}")),
            "CUDA · device 1"
        );
        assert_eq!(
            run_device_label(Some(
                "{\"api\":\"vulkan\",\"adapter_id\":\"AMD Radeon RX 5700 XT\"}"
            )),
            "Vulkan · AMD Radeon RX 5700 XT"
        );
        assert_eq!(
            run_device_label(Some("{\"api\":\"vulkan\",\"adapter_id\":null}")),
            "Vulkan"
        );
        assert_eq!(run_device_label(None), "device unknown");
        assert_eq!(
            run_device_label(Some("{\"legacy_device\":\"cuda:0\"}")),
            "Legacy · cuda:0"
        );
    }

    #[test]
    fn model_memory_status_uses_exact_device_measurement_and_project_budget() {
        let variant = model_catalog()
            .variants
            .into_iter()
            .find(|variant| variant.id == "qwen3-asr-1.7b")
            .expect("measured Qwen variant");
        let exact_device = device(
            "AMD Radeon RX 5700 XT",
            ComputeApi::Vulkan {
                adapter_id: Some("AMD Radeon RX 5700 XT".to_owned()),
            },
            DeviceKind::DiscreteGpu,
            Some(4_000_000_000),
        );

        let status = model_memory_status(&variant, &[exact_device], Some(8.0));
        assert!(status.contains("2.62 GB sampled adapter peak"));
        assert!(status.contains("0.00 GB baseline"));
        assert!(status.contains("2.62 GB increase"));
        assert!(status.contains("fits current free memory with 1.0 GB reserve"));
        assert!(status.contains("within 8.0 GB budget incl. 1.0 GB reserve"));

        let other_device = device(
            "Different GPU",
            ComputeApi::Vulkan { adapter_id: None },
            DeviceKind::DiscreteGpu,
            Some(8_000_000_000),
        );
        assert!(
            model_memory_status(&variant, &[other_device], Some(2.0))
                .contains("2.0 GB target not validated on this device")
        );
        let no_device_status = model_memory_status(&variant, &[], Some(3.0));
        assert!(no_device_status.contains("current device fit unknown"));
        assert!(no_device_status.contains("3.0 GB target not validated on this device"));
        assert!(!no_device_status.contains("over 3.0 GB budget"));
    }

    #[test]
    fn model_memory_status_prefers_measurement_for_the_current_device() {
        let mut variant = model_catalog()
            .variants
            .into_iter()
            .find(|variant| variant.id == "qwen3-asr-1.7b")
            .expect("measured Qwen variant");
        variant
            .memory_measurements
            .push(lecturetron_models::ModelMemoryMeasurement {
                adapter: variant.adapter,
                device_name: "Other Vulkan GPU".to_owned(),
                compute_api: "vulkan".to_owned(),
                baseline_vram_bytes: Some(500_000_000),
                measured_peak_vram_bytes: 2_000_000_000,
                fixture_id: "other-device-smoke".to_owned(),
            });
        let other_device = device(
            "Other Vulkan GPU",
            ComputeApi::Vulkan {
                adapter_id: Some("Other Vulkan GPU".to_owned()),
            },
            DeviceKind::DiscreteGpu,
            Some(4_000_000_000),
        );

        let status = model_memory_status(&variant, &[other_device], Some(4.0));
        assert!(status.contains("0.50 GB baseline"));
        assert!(status.contains("2.00 GB sampled adapter peak"));
        assert!(status.contains("1.50 GB increase"));
        assert!(status.contains("Other Vulkan GPU vulkan"));
        assert!(status.contains("fits current free memory with 1.0 GB reserve"));
    }

    #[test]
    fn model_budget_recommendation_requires_exact_device_memory_evidence() {
        let catalog = model_catalog();
        let variant = catalog
            .variants
            .iter()
            .find(|variant| variant.id == "qwen3-asr-1.7b")
            .expect("measured Qwen variant");
        let compatible = vec![variant.id.clone()];
        let exact_device = device(
            "AMD Radeon RX 5700 XT",
            ComputeApi::Vulkan {
                adapter_id: Some("AMD Radeon RX 5700 XT".to_owned()),
            },
            DeviceKind::DiscreteGpu,
            Some(4_000_000_000),
        );

        let recommendation = measured_model_budget_recommendation(
            Runtime::Auto,
            Some(&catalog),
            &compatible,
            &[exact_device],
            Some(4.0),
        );
        assert!(recommendation.contains("Measured fit candidate: qwen3-asr-1.7b"));
        assert!(recommendation.contains("fits the 4.0 GB target"));
        assert!(recommendation.contains("not quality-qualified"));

        let other_device = device(
            "Different GPU",
            ComputeApi::Vulkan { adapter_id: None },
            DeviceKind::DiscreteGpu,
            Some(8_000_000_000),
        );
        let unknown = measured_model_budget_recommendation(
            Runtime::Auto,
            Some(&catalog),
            &compatible,
            &[other_device],
            Some(8.0),
        );
        assert!(unknown.contains("No exact-device measured model fits"));

        let remote = measured_model_budget_recommendation(
            Runtime::Http,
            Some(&catalog),
            &compatible,
            &[],
            Some(4.0),
        );
        assert!(remote.contains("does not use local GPU VRAM"));
    }

    #[test]
    fn transcript_review_filters_compose_without_matching_other_segments() {
        let flagged = HashSet::from(["flagged".to_owned(), "both".to_owned()]);
        let unresolved = HashSet::from(["unresolved".to_owned(), "both".to_owned()]);
        let filters = TranscriptFilter::new(
            "FAIR",
            TranscriptFilterOptions {
                low_confidence: true,
                doubtful_words: true,
                flagged: true,
                unresolved: true,
                speaker: Some("Professor"),
            },
            &flagged,
            &unresolved,
        );

        assert!(filters.matches(
            "both",
            "The fair quality should be kept",
            Some(0.3),
            Some("Professor"),
            true,
        ));
        assert!(!filters.matches(
            "flagged",
            "unrelated words",
            Some(0.3),
            Some("Professor"),
            true,
        ));
        assert!(!filters.matches(
            "both",
            "fair but too certain",
            Some(0.95),
            Some("Professor"),
            true,
        ));
        assert!(!filters.matches("both", "fair quality", Some(0.3), Some("Student"), true,));
        assert!(!filters.matches("both", "fair quality", Some(0.3), Some("Professor"), false,));

        let persian_search = TranscriptFilter::new(
            "سلام",
            TranscriptFilterOptions {
                low_confidence: false,
                doubtful_words: false,
                flagged: false,
                unresolved: false,
                speaker: None,
            },
            &flagged,
            &unresolved,
        );
        assert!(persian_search.matches("ordinary", "سلام lecture", Some(0.95), None, false));
        let missing_persian_search = TranscriptFilter::new(
            "وداع",
            TranscriptFilterOptions {
                low_confidence: false,
                doubtful_words: false,
                flagged: false,
                unresolved: false,
                speaker: None,
            },
            &flagged,
            &unresolved,
        );
        assert!(!missing_persian_search.matches(
            "ordinary",
            "سلام lecture",
            Some(0.95),
            None,
            false
        ));

        let speakers = vec!["Professor".to_owned(), "Student".to_owned()];
        assert_eq!(
            next_speaker_filter(None, &speakers).as_deref(),
            Some("Professor")
        );
        assert_eq!(
            next_speaker_filter(Some("Professor"), &speakers).as_deref(),
            Some("Student")
        );
        assert_eq!(next_speaker_filter(Some("Student"), &speakers), None);
        assert_eq!(next_speaker_filter(None, &[]), None);
    }

    #[test]
    fn diagnostics_recommend_cpu_fallback_and_report_missing_gpu_adapter() {
        let cpu = device("CPU", ComputeApi::Cpu, DeviceKind::Cpu, None);
        let gpu = device(
            "Vulkan GPU",
            ComputeApi::Vulkan { adapter_id: None },
            DeviceKind::DiscreteGpu,
            None,
        );

        assert!(device_remediation(&cpu, None).contains("CPU inference is available"));
        assert!(device_remediation(&gpu, None).contains("No built model adapter reports vulkan"));
    }

    #[test]
    fn keyboard_controls_activate_only_on_enter_or_space() {
        assert!(is_activation_key("enter"));
        assert!(is_activation_key("space"));
        assert!(!is_activation_key("escape"));
        assert!(!is_activation_key("tab"));
    }

    #[test]
    fn workspace_page_shortcuts_cover_the_navigation_rail() {
        assert_eq!(Page::from_shortcut_key("1"), Some(Page::Projects));
        assert_eq!(Page::from_shortcut_key("2"), Some(Page::Overview));
        assert_eq!(Page::from_shortcut_key("3"), Some(Page::Audio));
        assert_eq!(Page::from_shortcut_key("4"), Some(Page::Audio));
        assert_eq!(Page::from_shortcut_key("5"), Some(Page::Runs));
        assert_eq!(Page::from_shortcut_key("6"), Some(Page::Exports));
        assert_eq!(Page::from_shortcut_key("7"), Some(Page::Settings));
        assert_eq!(Page::from_shortcut_key("8"), Some(Page::Models));
        assert_eq!(Page::from_shortcut_key("9"), Some(Page::Doctor));
    }

    #[test]
    fn only_workflow_pages_require_an_active_project() {
        for page in [
            Page::Overview,
            Page::Transcript,
            Page::Audio,
            Page::Runs,
            Page::Exports,
        ] {
            assert!(page_requires_project(page));
        }
        for page in [Page::Projects, Page::Settings, Page::Models, Page::Doctor] {
            assert!(!page_requires_project(page));
        }
    }

    #[test]
    fn download_progress_uses_readable_decimal_units() {
        assert_eq!(format_bytes(500_000), "0.5 MB");
        assert_eq!(format_bytes(1_500_000_000), "1.50 GB");
    }

    #[test]
    fn run_completion_notice_includes_state_and_history_shortcut() {
        assert_eq!(
            run_completion_notice("run-42", "complete"),
            "Run run-42 complete. Press Ctrl/⌘+5 to review."
        );
    }

    #[test]
    fn initial_theme_follows_light_or_dark_platform_appearance() {
        assert!(!is_dark_appearance(WindowAppearance::Light));
        assert!(!is_dark_appearance(WindowAppearance::VibrantLight));
        assert!(is_dark_appearance(WindowAppearance::Dark));
        assert!(is_dark_appearance(WindowAppearance::VibrantDark));
    }

    #[test]
    fn export_action_requires_a_revision_and_format_and_no_active_job() {
        assert!(can_start_export(false, true, true));
        assert!(!can_start_export(true, true, true));
        assert!(!can_start_export(false, false, true));
        assert!(!can_start_export(false, true, false));
    }

    #[test]
    fn export_path_copy_targets_the_first_file_and_falls_back_to_folder() {
        assert_eq!(
            export_action_path(&["exports/lecture.srt".to_owned()], "exports"),
            PathBuf::from("exports/lecture.srt")
        );
        assert_eq!(export_action_path(&[], "exports"), PathBuf::from("exports"));
    }

    #[test]
    fn export_history_summarizes_saved_caption_settings_and_range() {
        let settings = r#"{"captions":{"max_chars_per_line":32,"max_lines_per_caption":2,"min_caption_duration_seconds":1.2,"gap_seconds":0.1,"write_both_ends":false}}"#;
        assert_eq!(
            exports_page::export_caption_summary(settings),
            "Captions 32 chars · 2 lines · 1.2s minimum"
        );
        assert_eq!(
            exports_page::export_caption_summary("{}"),
            "Caption settings not recorded"
        );
        assert_eq!(
            exports_page::export_range_summary(Some(1000), Some(5000)),
            "Range 00:00:01–00:00:05"
        );
        assert_eq!(
            exports_page::export_range_summary(None, None),
            "Full transcript"
        );
    }

    #[test]
    fn artifact_digest_summary_marks_prefix_and_unknown_values() {
        assert_eq!(
            artifact_digest_summary(Some("0123456789abcdef")),
            "Artifact SHA-256 0123456789ab…"
        );
        assert_eq!(
            artifact_digest_summary(None),
            "Artifact SHA-256 unavailable"
        );
    }

    #[test]
    fn run_settings_summary_separates_supported_and_unexposed_controls() {
        let capabilities = r#"{"compute_apis":[],"language":{"multilingual":true,"detection":true,"language_tags":[]},"supports_translation":true,"timing":"word","max_window_seconds":null,"hotwords":true,"streaming":false,"settings":["temperature"]}"#;
        let summary = engine_settings_summary(Some(capabilities));

        assert!(summary.contains("English translation: supported"));
        assert!(summary.contains("Runtime controls: temperature"));
        assert!(summary.contains("Not exposed: fallback temperatures"));
        assert!(summary.contains("batch size"));
        assert_eq!(
            engine_settings_summary(None),
            "Runtime setting support was not recorded for this run."
        );
        let legacy = r#"{"compute_apis":[],"language":{"multilingual":true,"detection":true,"language_tags":[]},"timing":"word","max_window_seconds":null,"hotwords":true,"streaming":false,"settings":[]}"#;
        assert!(
            engine_settings_summary(Some(legacy)).contains("English translation: not reported")
        );
    }

    #[test]
    fn run_detail_reports_saved_values_ignored_by_the_loaded_model() {
        let capabilities = r#"{"compute_apis":[],"language":{"multilingual":true,"detection":true,"language_tags":[]},"supports_translation":true,"timing":"word","max_window_seconds":null,"hotwords":false,"streaming":false,"settings":["temperature"]}"#;
        let effective_config = r#"{"model":{"temperature":0.0,"fallback_temperatures":[0.0,0.3],"batch_size":4,"beam_size":2,"best_of":5,"dtype":"float16","max_vram_gb":4.0,"hotwords":["LectureTron"],"word_timestamps":true}}"#;

        let warning = ignored_run_settings(Some(capabilities), effective_config)
            .expect("configured unsupported values are explained");
        assert!(warning.contains("fallback temperatures"));
        assert!(warning.contains("batch size 4"));
        assert!(warning.contains("beam size 2"));
        assert!(warning.contains("precision float16"));
        assert!(warning.contains("VRAM limit 4.0 GB"));
        assert!(warning.contains("configured hotwords"));
        assert!(!warning.contains("word timestamps"));
        assert!(ignored_run_settings(None, effective_config).is_none());
    }

    #[test]
    fn settings_preview_matches_known_adapters_and_marks_gguf_support_dynamic() {
        let whisper =
            settings_support_preview(Runtime::Auto, Some(ModelAdapter::WhisperCpp), Some(false));
        assert!(whisper.contains("temperature, fallback temperatures, beam size, and best-of"));
        assert!(whisper.contains("segment timings only"));

        let remote = settings_support_preview(Runtime::Http, None, None);
        assert!(remote.contains("HTTP request controls: temperature"));
        assert!(remote.contains("beam size"));

        let gguf = settings_support_preview(Runtime::Auto, Some(ModelAdapter::TranscribeCpp), None);
        assert!(gguf.contains("depends on the loaded GGUF model"));

        let wavo = settings_support_preview(Runtime::Auto, Some(ModelAdapter::Wavo), Some(true));
        assert!(wavo.contains("supports word timestamps"));
    }

    #[test]
    fn settings_preview_identifies_configured_controls_the_backend_ignores() {
        let mut config = EffectiveConfig::default();
        config.model.batch_size = 4;
        config.model.temperature = 0.2;
        config.model.dtype = lecturetron_config::Dtype::Float16;
        config.model.max_vram_gb = Some(4.0);

        assert_eq!(
            unsupported_configured_settings(&config, Some(ModelAdapter::Wavo)),
            ["temperature", "batch size", "precision", "VRAM limit"]
        );
        assert_eq!(
            unsupported_configured_settings(&config, Some(ModelAdapter::WhisperCpp)),
            ["batch size", "precision", "VRAM limit"]
        );

        config.model.fallback_temperatures = vec![0.0, 0.3];
        config.model.beam_size = 2;
        config.model.runtime = Runtime::Http;
        assert_eq!(
            unsupported_configured_settings(&config, None),
            [
                "fallback temperatures",
                "batch size",
                "beam size",
                "precision",
                "VRAM limit"
            ]
        );

        config.model.batch_size = 1;
        config.model.temperature = 0.0;
        config.model.runtime = Runtime::Auto;
        config.model.fallback_temperatures = vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
        config.model.beam_size = 5;
        config.model.dtype = lecturetron_config::Dtype::Auto;
        config.model.max_vram_gb = None;
        assert!(unsupported_configured_settings(&config, Some(ModelAdapter::Wavo)).is_empty());
        assert!(
            unsupported_configured_settings(&config, Some(ModelAdapter::TranscribeCpp)).is_empty()
        );
    }

    #[test]
    fn waveform_keyboard_seeking_stays_inside_audio_duration() {
        assert_eq!(audio_seek_target("arrowleft", 2.0, 90.0), Some(0.0));
        assert_eq!(audio_seek_target("arrowright", 88.0, 90.0), Some(90.0));
        assert_eq!(audio_seek_target("home", 42.0, 90.0), Some(0.0));
        assert_eq!(audio_seek_target("end", 42.0, 90.0), Some(90.0));
        assert_eq!(audio_seek_target("tab", 42.0, 90.0), None);
    }

    #[test]
    fn workspace_shortcuts_leave_text_editing_to_the_focused_input() {
        assert!(!workspace_shortcut_allowed(true, false, "space"));
        assert!(!workspace_shortcut_allowed(true, false, "arrowleft"));
        assert!(!workspace_shortcut_allowed(true, true, "z"));
        assert!(workspace_shortcut_allowed(true, true, "s"));
        assert!(workspace_shortcut_allowed(false, false, "space"));
        assert!(workspace_shortcut_allowed(false, true, "z"));
    }

    #[test]
    fn only_valid_failed_chunks_can_be_re_run_as_ranges() {
        assert_eq!(failed_chunk_range("failed", 1200, 3400), Some((1200, 3400)));
        assert_eq!(failed_chunk_range("complete", 1200, 3400), None);
        assert_eq!(failed_chunk_range("failed", -1, 3400), None);
        assert_eq!(failed_chunk_range("failed", 3400, 3400), None);
    }

    #[test]
    fn audio_segment_pages_cover_late_segments_without_unbounded_rows() {
        assert_eq!(segment_page_offset(0, AUDIO_SEGMENT_PAGE_SIZE), 0);
        assert_eq!(segment_page_offset(199, AUDIO_SEGMENT_PAGE_SIZE), 0);
        assert_eq!(segment_page_offset(200, AUDIO_SEGMENT_PAGE_SIZE), 200);
        assert_eq!(segment_page_offset(401, AUDIO_SEGMENT_PAGE_SIZE), 400);
        assert_eq!(segment_page_offset(401, 0), 0);
    }

    #[test]
    fn responsive_layout_matches_partow_breakpoints() {
        let compact = WorkspaceLayout::for_width(800.0);
        assert!(compact.compact);
        assert_eq!(compact.overview_columns, 2);

        let medium = WorkspaceLayout::for_width(900.0);
        assert!(!medium.compact);
        assert_eq!(medium.overview_columns, 2);
        assert_eq!(medium.inspector_width, 244.0);
        assert!(medium.stack_overview_sections);

        let wide = WorkspaceLayout::for_width(1440.0);
        assert!(!wide.compact);
        assert_eq!(wide.overview_columns, 5);
        assert_eq!(wide.inspector_width, 284.0);
        assert!(!wide.stack_overview_sections);
    }

    #[test]
    fn audio_source_selection_uses_the_requested_source_and_falls_back_safely() {
        let sources = ["first", "second"]
            .into_iter()
            .map(|id| SourceSummary {
                id: lecturetron_domain::SourceId::new(id).expect("non-empty test id"),
                path: format!("audio/{id}.wav"),
                original_name: format!("{id}.wav"),
                digest: format!("digest-{id}"),
                size_bytes: 10,
                duration_ms: Some(1000),
                copied: true,
                added_at: 0,
            })
            .collect::<Vec<_>>();

        assert_eq!(
            choose_audio_source(sources.iter(), Some("second")).map(|source| source.id.as_str()),
            Some("second")
        );
        assert_eq!(
            choose_audio_source(sources.iter(), Some("missing")).map(|source| source.id.as_str()),
            Some("first")
        );
        assert_eq!(
            source_for_run(&sources, "digest-second").map(|source| source.id.as_str()),
            Some("second")
        );
        assert_eq!(source_for_run(&sources, "missing-digest"), None);
        assert_eq!(choose_audio_source([].iter(), None), None);
    }

    #[test]
    fn realtime_factor_uses_the_run_source_or_selected_range_duration() {
        let sources = [
            SourceSummary {
                id: lecturetron_domain::SourceId::new("first").expect("source ID"),
                path: "audio/first.wav".to_owned(),
                original_name: "first.wav".to_owned(),
                digest: "digest-first".to_owned(),
                size_bytes: 10,
                duration_ms: Some(120_000),
                copied: true,
                added_at: 0,
            },
            SourceSummary {
                id: lecturetron_domain::SourceId::new("second").expect("source ID"),
                path: "audio/second.wav".to_owned(),
                original_name: "second.wav".to_owned(),
                digest: "digest-second".to_owned(),
                size_bytes: 10,
                duration_ms: Some(60_000),
                copied: true,
                added_at: 0,
            },
        ];

        assert_eq!(
            run_realtime_factor(Some(30_000), None, "digest-second", &sources),
            Some(0.5)
        );
        assert_eq!(
            run_realtime_factor(
                Some(15_000),
                Some((10_000, 40_000)),
                "digest-first",
                &sources
            ),
            Some(0.5)
        );
        assert_eq!(
            run_realtime_factor(Some(15_000), None, "missing", &sources),
            None
        );
        assert_eq!(
            run_realtime_factor(
                Some(15_000),
                Some((40_000, 10_000)),
                "digest-first",
                &sources
            ),
            None
        );
    }

    #[test]
    fn speech_ratio_aggregates_by_duration_and_rejects_incomplete_analysis() {
        let ratio = aggregate_speech_ratios([(10.0, Some(0.5)), (30.0, Some(0.25))].into_iter())
            .expect("all source ratios are available");

        assert!((ratio - 0.3125).abs() < f64::EPSILON);
        assert_eq!(
            aggregate_speech_ratios([(10.0, Some(0.5)), (30.0, None)].into_iter()),
            None
        );
    }

    #[test]
    fn resume_preserves_the_backend_recorded_by_the_run() {
        assert_eq!(
            saved_run_backend(Some("whisper.cpp")),
            Some(AsrBackend::WhisperCpp)
        );
        assert_eq!(saved_run_backend(Some("wavo")), Some(AsrBackend::Wavo));
        assert_eq!(saved_run_backend(None), None);
    }

    #[test]
    fn settings_runtime_selects_http_for_new_runs_and_saved_http_for_resume() {
        assert_eq!(
            backend_for_runtime(Runtime::Http, AsrBackend::Wavo),
            AsrBackend::Http
        );
        assert_eq!(
            backend_for_runtime(Runtime::Auto, AsrBackend::TranscribeCpp),
            AsrBackend::TranscribeCpp
        );
        assert_eq!(saved_run_backend(Some("http-asr")), Some(AsrBackend::Http));
    }

    #[test]
    fn only_http_runs_skip_the_local_model_picker() {
        assert!(run_uses_http_asr(Runtime::Http, None));
        assert!(run_uses_http_asr(Runtime::Auto, Some("http-asr")));
        assert!(!run_uses_http_asr(Runtime::Auto, Some("wavo")));
        assert!(!run_uses_http_asr(Runtime::Http, Some("wavo")));
        assert!(!run_uses_http_asr(Runtime::Auto, None));
    }

    #[test]
    fn configured_catalog_models_route_through_verified_downloads() {
        let catalog = model_catalog();
        assert!(catalog_contains_model(
            Some(&catalog),
            "whisper-cpp-tiny-q8_0"
        ));
        assert!(!catalog_contains_model(
            Some(&catalog),
            "custom-local-model"
        ));
        assert!(!catalog_contains_model(None, "whisper-cpp-tiny-q8_0"));
    }

    #[test]
    fn resume_prefers_the_last_reported_compute_api() {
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
    fn transcript_alignment_follows_first_strong_character_in_mixed_text() {
        assert!(is_rtl_text("فارسی Whisper large-v3", Some("fa")));
        assert!(!is_rtl_text("Whisper large-v3 برای فارسی", Some("fa")));
        assert!(!is_rtl_text("English only", Some("fa")));
        assert!(is_rtl_text("... ۱۲۳", Some("fa")));
        assert!(is_rtl_text("עברית and English", None));
        assert!(!is_rtl_text("English و فارسی", None));
    }

    #[test]
    fn rtl_display_text_is_isolated_without_changing_ltr_text() {
        assert_eq!(
            isolate_rtl_text("درس ۱۲: Whisper", Some("fa")),
            "\u{2068}درس ۱۲: Whisper\u{2069}"
        );
        assert_eq!(
            isolate_rtl_text("Whisper large-v3", Some("fa")),
            "Whisper large-v3"
        );
    }
}
