mod audio_playback;
mod design;

use audio_playback::AudioPlayback;
use design::{
    BAR_HEIGHT, CONTROL_HEIGHT, CONTROL_LARGE_HEIGHT, CONTROL_SMALL_HEIGHT, EXPLORER_WIDTH,
    FOOTER_HEIGHT, Palette, RAIL_WIDTH, ROW_HEIGHT, SPACE_CONTROL, SPACE_LABEL, SPACE_PAGE,
    SPACE_TIGHT, TYPE_BODY, TYPE_META, TYPE_MICRO, TYPE_READING, TYPE_SECTION, WorkspaceLayout,
    section_card, stat_card, status_badge,
};
use gpui::prelude::*;
use gpui::{
    App, Bounds, ClipboardItem, Context, Entity, FontWeight, IntoElement, KeyDownEvent,
    PathPromptOptions, Render, SharedString, Window, WindowAppearance, WindowBounds, WindowOptions,
    div, px, rgb, size,
};
use gpui_base::Input;
use gpui_base::input::{InputAccessibility, InputState};
use gpui_platform::application;
use lecturetron_config::{
    DenoiseMethod, EffectiveConfig, Loudness, ResponseFormat, Runtime, VadBackend,
};
use lecturetron_domain::{
    ComputeApi, ComputeDevice, DevicePreference, EngineCapabilities, EngineSetting,
};
use lecturetron_models::{MemoryFit, ModelAdapter, ModelVariant, variant_memory_fit};
use lecturetron_ops::{
    AsrBackend, DoctorReport, ExportFormat, ExportRequest, LegacyImportSummary, ModelCatalogReport,
    ModelFetchProgress, ProfileSummary, RevisionDiff, RevisionEditHistoryState, RunControl,
    RunDetailSnapshot, RunRequest, WaveformSnapshot, WorkspaceSnapshot, add_audio_source,
    add_revision_review_item, compare_revisions, configure_http_asr, create_draft_revision,
    create_project, delete_revision_segment, discover_http_asr_models, doctor_report,
    edit_revision_segment, effective_config, export_history, export_revision,
    fetch_model_variant_with_progress, import_python_project, list_projects, list_runs,
    merge_revision_segments, model_catalog, model_id_for_artifact_path, model_variants_for_device,
    profile_catalog, project_effective_config, project_source_path, project_waveform_snapshot,
    publish_revision, redo_revision_edit, reexport, resolve_revision_review_item,
    restore_engine_segment, revision_catalog, revision_edit_history_state, revision_review_items,
    revision_snapshot, run_detail_snapshot, set_project_config, split_revision_segment,
    transcribe_range_with_control, transcribe_source_with_control, undo_revision_edit,
    workspace_snapshot,
};
use lecturetron_project::{
    ExportSummary, ProjectSummary, ReviewItemSummary, RevisionSnapshot, RevisionSummary,
    RunSummary, SourceSummary,
};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;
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
    const ALL: [(Self, &'static str); 13] = [
        (Self::NewProject, "Create project"),
        (Self::ImportPython, "Import Python project"),
        (Self::AddAudio, "Add or import audio"),
        (Self::StartRun, "Start transcription run"),
        (Self::PauseRun, "Pause active run after chunk"),
        (Self::CancelRun, "Cancel active run"),
        (Self::Page(Page::Projects), "Go to Projects"),
        (Self::Page(Page::Overview), "Go to Overview"),
        (Self::Page(Page::Transcript), "Go to Transcript"),
        (Self::Page(Page::Audio), "Go to Audio"),
        (Self::Page(Page::Runs), "Go to Runs"),
        (Self::Page(Page::Exports), "Go to Exports"),
        (Self::Page(Page::Settings), "Go to Settings"),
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
    const ALL: [(Self, &'static str, &'static str); 7] = [
        (Self::Projects, "PR", "Projects"),
        (Self::Overview, "OV", "Overview"),
        (Self::Transcript, "TX", "Transcript"),
        (Self::Audio, "AU", "Audio"),
        (Self::Runs, "RN", "Runs"),
        (Self::Exports, "EX", "Exports"),
        (Self::Settings, "ST", "Settings"),
    ];

    fn title(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(page, _, _)| *page == self)
            .map_or("Projects", |(_, _, title)| title)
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
}

struct Workspace {
    page: Page,
    projects: Vec<ProjectSummary>,
    selected: Option<PathBuf>,
    snapshot: Option<WorkspaceSnapshot>,
    selected_source_id: Option<String>,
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
    diagnostics: Option<DoctorReport>,
    model_catalog: Option<ModelCatalogReport>,
    profiles: Vec<ProfileSummary>,
    effective_config: Option<EffectiveConfig>,
    project_config: Option<EffectiveConfig>,
    global_defaults: Option<EffectiveConfig>,
    selected_profile: Option<String>,
    run_active: bool,
    run_control: Option<RunControl>,
    revisions: Vec<RevisionSummary>,
    transcript: Option<RevisionSnapshot>,
    selected_segment_id: Option<String>,
    segment_offset: usize,
    edit_buffer: Option<Entity<InputState>>,
    waveform: Option<WaveformSnapshot>,
    waveform_path: Option<String>,
    waveform_loading: bool,
    playhead_seconds: f64,
    playback: Option<AudioPlayback>,
    playback_speed: f32,
    range_start_seconds: Option<f64>,
    range_end_seconds: Option<f64>,
    loop_range_enabled: bool,
    error: Option<String>,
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
    model_fetch_active: bool,
    downloaded_model: Option<(String, PathBuf)>,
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
        let dark = is_dark_appearance(cx.window_appearance());
        Self {
            page: Page::Projects,
            projects: Vec::new(),
            selected: None,
            snapshot: None,
            selected_source_id: None,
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
            diagnostics: None,
            model_catalog: None,
            profiles: Vec::new(),
            effective_config: None,
            project_config: None,
            global_defaults: None,
            selected_profile: None,
            run_active: false,
            run_control: None,
            revisions: Vec::new(),
            transcript: None,
            selected_segment_id: None,
            segment_offset: 0,
            edit_buffer: None,
            waveform: None,
            waveform_path: None,
            waveform_loading: false,
            playhead_seconds: 0.0,
            playback: None,
            playback_speed: 1.0,
            range_start_seconds: None,
            range_end_seconds: None,
            loop_range_enabled: false,
            error: None,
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
            model_fetch_active: false,
            downloaded_model: None,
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
        }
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
        self.revisions.iter().find_map(|revision| {
            let run_id = revision.source_run_id.as_ref()?;
            self.runs
                .iter()
                .any(|run| run.id == *run_id && run.source_digest == source.digest)
                .then(|| revision.id.as_str().to_owned())
        })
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

    fn select_project(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.selected = Some(path);
        self.selected_source_id = None;
        self.remote_model_discovery_status = None;
        self.remote_models.clear();
        self.export_status = None;
        self.export_output_dir = None;
        self.page = Page::Overview;
        self.error = None;
        self.load_snapshot();
        cx.notify();
    }

    fn navigate_to(&mut self, page: Page, cx: &mut Context<Self>) {
        self.page = page;
        if page == Page::Audio {
            self.edit_buffer = None;
            self.sync_transcript_to_audio_source(cx);
            self.load_waveform(cx);
        }
        cx.notify();
    }

    fn fetch_model(&mut self, variant_id: String, cx: &mut Context<Self>) {
        if self.model_fetch_active {
            self.error = Some("A model download is already in progress.".to_owned());
            cx.notify();
            return;
        }
        let progress = Arc::new(Mutex::new(None::<ModelFetchProgress>));
        let result = Arc::new(Mutex::new(None::<Result<PathBuf, String>>));
        self.model_fetch_active = true;
        self.model_fetch_status = Some(format!("Preparing download for {variant_id}…"));
        self.model_fetch_progress = None;
        self.downloaded_model = None;
        self.error = None;
        let worker_progress = Arc::clone(&progress);
        let worker_result = Arc::clone(&result);
        cx.spawn(async move |this, cx| {
            let worker_id = variant_id.clone();
            let worker = cx.background_spawn(async move {
                let outcome = fetch_model_variant_with_progress(&worker_id, "models", |snapshot| {
                    if let Ok(mut latest) = worker_progress.lock() {
                        *latest = Some(snapshot);
                    }
                })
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
                match final_result {
                    Some(Ok(path)) => {
                        workspace.model_fetch_status =
                            Some(format!("Downloaded {} to {}", variant_id, path.display()));
                        workspace.downloaded_model = Some((variant_id, path));
                        workspace.error = None;
                    }
                    Some(Err(error)) => {
                        workspace.model_fetch_status = None;
                        workspace.error = Some(format!("Could not download model: {error}"));
                    }
                    None => {
                        workspace.model_fetch_status = None;
                        workspace.error = Some("Model download ended without a result.".to_owned());
                    }
                }
                cx.notify();
            })?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
        cx.notify();
    }

    fn select_audio_source(&mut self, source_id: &str, cx: &mut Context<Self>) {
        if self.selected_source_id.as_deref() == Some(source_id) {
            return;
        }
        self.selected_source_id = Some(source_id.to_owned());
        self.playback = None;
        self.waveform = None;
        self.waveform_path = None;
        self.waveform_loading = false;
        self.playhead_seconds = 0.0;
        self.range_start_seconds = None;
        self.range_end_seconds = None;
        self.loop_range_enabled = false;
        self.selected_segment_id = None;
        self.segment_offset = 0;
        self.sync_transcript_to_audio_source(cx);
        self.load_waveform(cx);
        cx.notify();
    }

    fn select_project_model(&mut self, model_id: &str, cx: &mut Context<Self>) {
        self.update_project_config(cx, |config| {
            config.model.model_id = Some(model_id.to_owned());
            config.model.runtime = Runtime::Auto;
        });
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
        if run_uses_http_asr(runtime, saved_engine_id) {
            self.start_run(PathBuf::new(), resume_run_id, range_ms, cx);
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
        let Some(source_id) = source.map(|source| source.id.as_str().to_owned()) else {
            self.error = if previous_run.is_some() {
                Some("The source for this saved run is no longer in the project.".to_owned())
            } else {
                Some("Add an audio source before starting a run.".to_owned())
            };
            cx.notify();
            return;
        };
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
                    })
                })
                .or_else(|| {
                    model_path
                        .extension()
                        .and_then(|extension| match extension.to_str() {
                            Some("bin" | "ggml") => Some(AsrBackend::WhisperCpp),
                            Some("gguf") => Some(AsrBackend::Wavo),
                            _ => None,
                        })
                })
                .unwrap_or(AsrBackend::Wavo);
        let backend = if previous_run.is_some() {
            discovered_backend
        } else {
            backend_for_runtime(config.model.runtime, discovered_backend)
        };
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
        let device = previous_run
            .and_then(|run| saved_run_device_preference(run.actual_device_json.as_deref()))
            .unwrap_or_else(|| config.model.device.clone());
        let profile = previous_run
            .and_then(|run| run.profile.clone())
            .or_else(|| self.selected_profile.clone());
        let control = RunControl::default();
        self.run_control = Some(control.clone());
        self.run_active = true;
        self.error = None;
        cx.notify();
        let refresh_project_path = project_path.clone();
        self.poll_run_history(project_path.clone(), cx);
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_spawn(async move {
                    let request = RunRequest {
                        project_path: &project_path,
                        source_id: Some(&source_id),
                        model_path: &model_path,
                        model_id: &model_id,
                        backend,
                        profile: profile.as_deref(),
                        language_override: None,
                        device,
                        resume_run_id: resume_run_id.as_deref(),
                    };
                    match range_ms {
                        Some(range_ms) => {
                            transcribe_range_with_control(request, range_ms, &control)
                        }
                        None => transcribe_source_with_control(request, &control),
                    }
                    .map(|summary| summary.run)
                    .map_err(|error| error.to_string())
                })
                .await;
            let update_result: gpui::Result<()> = this.update(cx, |workspace, cx| {
                workspace.run_active = false;
                workspace.run_control = None;
                match result {
                    Ok(run) => {
                        workspace.load_snapshot();
                        if let Ok(detail) =
                            run_detail_snapshot(&refresh_project_path, run.id.as_str())
                        {
                            workspace.selected_run = Some(detail);
                            workspace.page = Page::Runs;
                        }
                        workspace.error = None;
                    }
                    Err(error) => {
                        workspace.load_snapshot();
                        workspace.error = Some(format!("Transcription run failed: {error}"));
                    }
                }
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
        self.runs.clear();
        self.selected_run = None;
        self.exports.clear();
        self.selected_export_revision = None;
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
        });
    }

    fn activate_device_setting(
        &mut self,
        device_choices: &[DevicePreference],
        cx: &mut Context<Self>,
    ) {
        self.update_project_config(cx, |config| {
            if !device_choices.is_empty() {
                let current = device_choices
                    .iter()
                    .position(|device| device == &config.model.device)
                    .unwrap_or(0);
                config.model.device = device_choices[(current + 1) % device_choices.len()].clone();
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
                self.load_snapshot();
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
                self.load_snapshot();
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
                self.load_snapshot();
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
                self.load_snapshot();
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
                        self.load_snapshot();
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
        let Some(source) = self.current_source() else {
            self.waveform = None;
            self.waveform_path = None;
            self.waveform_loading = false;
            self.error = Some("Add an audio source before opening the audio workspace.".to_owned());
            cx.notify();
            return;
        };
        if self.waveform_path.as_deref() == Some(source.path.as_str()) && self.waveform.is_some() {
            return;
        }
        let Some(project_path) = self.selected.clone() else {
            self.error = Some("Select a project before loading its audio.".to_owned());
            cx.notify();
            return;
        };
        let source_id = source.id.as_str().to_owned();
        let update_source_id = source_id.clone();
        let source_path = source.path.clone();
        self.waveform = None;
        self.waveform_path = Some(source_path);
        self.waveform_loading = true;
        self.error = None;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_spawn(async move {
                    project_waveform_snapshot(project_path, Some(&source_id), 250)
                })
                .await;
            let update_result: gpui::Result<()> = this.update(cx, |workspace, cx| {
                if workspace.selected_source_id.as_deref() == Some(update_source_id.as_str()) {
                    workspace.waveform_loading = false;
                    match result {
                        Ok(waveform) => workspace.waveform = Some(waveform),
                        Err(error) => {
                            workspace.error =
                                Some(format!("Could not analyze audio waveform: {error}"))
                        }
                    }
                    cx.notify();
                }
            });
            update_result?;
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
            self.page = Page::Transcript;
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

    fn palette(&self) -> Palette {
        if self.dark {
            Palette::dark()
        } else {
            Palette::light()
        }
    }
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
                    .when(self.inspector_open && !layout.compact, |this| {
                        this.child(self.render_inspector(colors, layout.inspector_width, cx))
                    }),
            )
            .child(self.render_status(colors))
            .when(self.command_palette_open, |this| {
                this.child(self.render_command_palette(colors, cx))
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
                    .id("new-project-action")
                    .px(px(9.))
                    .h(px(CONTROL_HEIGHT))
                    .items_center()
                    .border_1()
                    .border_color(rgb(c.line))
                    .cursor_pointer()
                    .focusable()
                    .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                    .aria_label("Create project")
                    .text_size(px(TYPE_MICRO))
                    .on_click(cx.listener(|this, _, _, cx| this.create_empty_project(cx)))
                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                        if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                            this.create_empty_project(cx);
                        }
                    }))
                    .child("New project"),
            )
            .child(
                div()
                    .id("add-audio-action")
                    .px(px(9.))
                    .h(px(CONTROL_HEIGHT))
                    .items_center()
                    .border_1()
                    .border_color(rgb(c.line))
                    .cursor_pointer()
                    .focusable()
                    .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                    .aria_label("Add audio")
                    .text_size(px(TYPE_MICRO))
                    .on_click(cx.listener(|this, _, _, cx| this.pick_audio_files(cx)))
                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                        if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                            this.pick_audio_files(cx);
                        }
                    }))
                    .child("Add audio"),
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
            .when(!layout.compact, |this| {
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
            })
    }

    fn render_rail(&self, c: Palette, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .w(px(RAIL_WIDTH))
            .flex()
            .flex_col()
            .items_center()
            .gap(px(SPACE_TIGHT))
            .py(px(8.))
            .bg(rgb(c.rail))
            .border_r_1()
            .border_color(rgb(c.line))
            .children(Page::ALL.into_iter().map(|(page, icon, label)| {
                let active = self.page == page;
                div()
                    .id(format!("nav-{label}"))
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
                        if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                            this.navigate_to(page, cx);
                        }
                    }))
                    .child(
                        div()
                            .font_weight(FontWeight::BOLD)
                            .text_size(px(TYPE_MICRO))
                            .child(icon),
                    )
                    .child(div().text_size(px(8.)).child(label))
            }))
    }

    fn render_explorer(&self, c: Palette, cx: &mut Context<Self>) -> impl IntoElement {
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
        pane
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
            Page::Overview => self.overview_page(c, layout),
            Page::Transcript => self.transcript_page(c, cx),
            Page::Audio => self.audio_page(c, cx),
            Page::Runs => self.runs_page(c, cx),
            Page::Exports => self.exports_page(c, cx),
            Page::Settings => self.settings_page(c, window, cx),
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
            .size_full()
            .flex()
            .flex_col()
            .p(px(SPACE_PAGE))
            .gap(px(14.))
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
                    .child(Input::new(&self.project_name_input))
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
                    )
                    .child(
                        div()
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
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .aria_label("Cancel project creation")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.project_creation_open = false;
                                        this.project_audio_files.clear();
                                        this.error = None;
                                        cx.notify();
                                    }))
                                    .on_key_down(cx.listener(
                                        |this, event: &KeyDownEvent, _, cx| {
                                            if matches!(
                                                event.keystroke.key.as_str(),
                                                "enter" | "space"
                                            ) {
                                                this.project_creation_open = false;
                                                this.project_audio_files.clear();
                                                this.error = None;
                                                cx.notify();
                                            }
                                        },
                                    ))
                                    .child("Cancel"),
                            )
                            .child(
                                div()
                                    .id("create-project-submit")
                                    .px(px(12.))
                                    .py(px(7.))
                                    .bg(rgb(c.blue))
                                    .hover(|style| style.bg(rgb(c.blue_hover)))
                                    .active(|style| style.bg(rgb(c.blue_active)))
                                    .text_color(rgb(c.on_accent))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .aria_label("Create project")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.create_project_from_form(cx);
                                    }))
                                    .on_key_down(cx.listener(
                                        |this, event: &KeyDownEvent, _, cx| {
                                            if matches!(
                                                event.keystroke.key.as_str(),
                                                "enter" | "space"
                                            ) {
                                                this.create_project_from_form(cx);
                                            }
                                        },
                                    ))
                                    .child("Create project"),
                            ),
                    ),
            )
            .into_any_element()
    }

    fn overview_page(&self, c: Palette, layout: WorkspaceLayout) -> gpui::AnyElement {
        let Some(snapshot) = &self.snapshot else {
            return self
                .placeholder_page(
                    c,
                    "Project overview",
                    "Choose a project to see its health, latest run, review queue, and next step.",
                )
                .into_any_element();
        };
        let duration = snapshot
            .sources
            .iter()
            .filter_map(|source| source.duration_ms)
            .sum::<i64>();
        let action = format!("Next: {}", format_action(snapshot.next_action));
        let latest_run = if let Some(run) = &snapshot.latest_run {
            let model = run.model_id.as_deref().unwrap_or("model not recorded");
            let profile = run.profile.as_deref().unwrap_or("custom profile");
            let elapsed = run
                .elapsed_ms
                .map_or_else(|| "in progress".to_owned(), format_millis);
            let factor = run.elapsed_ms.filter(|_| duration > 0).map_or_else(
                || "—".to_owned(),
                |elapsed| format!("{:.2}×", elapsed as f64 / duration as f64),
            );
            div()
                .flex()
                .flex_col()
                .gap(px(8.))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .justify_between()
                        .child(
                            div()
                                .font_weight(FontWeight::SEMIBOLD)
                                .child(format!("{} · {}", model, profile)),
                        )
                        .child(status_badge(&run.state, c)),
                )
                .child(div().text_color(rgb(c.muted)).child(format!(
                    "{} chunks · {} failed · {} cached · {} elapsed · {} realtime",
                    run.chunks_done, run.chunks_failed, run.cache_reused, elapsed, factor
                )))
                .when_some(run.error.as_ref(), |this, error| {
                    this.child(div().text_color(rgb(c.red)).child(error.clone()))
                })
        } else {
            div()
                .text_color(rgb(c.muted))
                .child("No transcription run has been recorded for this project.")
        };
        let revision_line = snapshot.latest_revision.as_ref().map_or_else(
            || "No transcript revision yet".to_owned(),
            |revision| {
                format!(
                    "{} · {} · {}",
                    revision.name, revision.status, revision.author_label
                )
            },
        );
        let exports = if snapshot.recent_exports.is_empty() {
            div().text_color(rgb(c.muted)).child("No exports yet")
        } else {
            div()
                .flex()
                .flex_col()
                .gap(px(5.))
                .children(snapshot.recent_exports.iter().map(|export| {
                    div()
                        .flex()
                        .flex_row()
                        .justify_between()
                        .gap(px(8.))
                        .child(div().child(format!(
                            "{} · {}",
                            export.formats.join(", "),
                            export.state
                        )))
                        .child(
                            div()
                                .text_size(px(TYPE_MICRO))
                                .text_color(rgb(c.muted))
                                .child(export.output_dir.clone()),
                        )
                }))
        };
        let activity = if snapshot.recent_activity.is_empty() {
            div()
                .text_color(rgb(c.muted))
                .child("Project activity will appear here after a run or export.")
        } else {
            div()
                .flex()
                .flex_col()
                .gap(px(7.))
                .children(snapshot.recent_activity.iter().map(|item| {
                    div()
                        .flex()
                        .flex_row()
                        .justify_between()
                        .gap(px(12.))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(2.))
                                .child(item.summary.clone())
                                .child(
                                    div()
                                        .text_size(px(TYPE_MICRO))
                                        .text_color(rgb(c.muted))
                                        .child(format!(
                                        "{} · {}",
                                        match item.kind {
                                            lecturetron_ops::WorkspaceActivityKind::Source => {
                                                "Source"
                                            }
                                            lecturetron_ops::WorkspaceActivityKind::Revision => {
                                                "Revision"
                                            }
                                            lecturetron_ops::WorkspaceActivityKind::Run => "Run",
                                            lecturetron_ops::WorkspaceActivityKind::Export =>
                                                "Export",
                                        },
                                        item.state
                                    )),
                                ),
                        )
                        .child(
                            div()
                                .text_size(px(TYPE_MICRO))
                                .text_color(rgb(c.muted))
                                .child(format_activity_age(item.timestamp)),
                        )
                }))
        };
        div()
            .id("overview-scroll")
            .size_full()
            .flex()
            .flex_col()
            .gap(px(14.))
            .p(px(SPACE_PAGE))
            .overflow_y_scroll()
            .child(
                div()
                    .text_size(px(TYPE_SECTION))
                    .font_weight(FontWeight::BOLD)
                    .child(snapshot.project.title.clone()),
            )
            .child(div().text_color(rgb(c.muted)).child(format!(
                "{} source files · project {}",
                snapshot.sources.len(),
                snapshot.project.state
            )))
            .child(
                div()
                    .p(px(16.))
                    .border_1()
                    .border_color(rgb(c.line))
                    .bg(rgb(c.white))
                    .child(
                        div()
                            .text_size(px(16.))
                            .text_color(rgb(c.teal))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(action),
                    ),
            )
            .child(
                div()
                    .grid()
                    .grid_cols(layout.overview_columns)
                    .gap(px(10.))
                    .children([
                        stat_card("Audio duration", format_duration(duration), c),
                        stat_card("Sources", snapshot.sources.len().to_string(), c),
                        stat_card(
                            "Review items",
                            snapshot.unresolved_review_items.len().to_string(),
                            c,
                        ),
                        stat_card(
                            "Doubtful segments",
                            snapshot.doubtful_segments.to_string(),
                            c,
                        ),
                        stat_card(
                            "Low confidence words",
                            snapshot.low_confidence_words.to_string(),
                            c,
                        ),
                    ]),
            )
            .child(
                div()
                    .p(px(14.))
                    .border_1()
                    .border_color(rgb(c.line))
                    .bg(rgb(c.white))
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .child(
                        div()
                            .text_size(px(TYPE_MICRO))
                            .text_color(rgb(c.muted))
                            .child("LATEST RUN"),
                    )
                    .child(latest_run),
            )
            .child(
                div()
                    .flex()
                    .when(layout.stack_overview_sections, |this| this.flex_col())
                    .when(!layout.stack_overview_sections, |this| this.flex_row())
                    .gap(px(10.))
                    .child(section_card(
                        "CURRENT TRANSCRIPT",
                        div().child(revision_line),
                        c,
                    ))
                    .child(section_card("RECENT EXPORTS", exports, c)),
            )
            .child(section_card("RECENT ACTIVITY", activity, c))
            .into_any_element()
    }

    fn transcript_page(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        let Some(project_path) = self.selected.as_ref() else {
            return self
                .placeholder_page(
                    c,
                    "Transcript",
                    "Choose a project to review its transcript.",
                )
                .into_any_element();
        };
        let Some(transcript) = &self.transcript else {
            return self
                .placeholder_page(
                    c,
                    "Transcript",
                    "No transcript revision is available yet. Run transcription to create engine output.",
                )
                .into_any_element();
        };
        let project_path = project_path.clone();
        let revision_id = transcript.revision.id.as_str().to_owned();
        let is_draft = transcript.revision.status == "draft";
        let draft_name = format!("{} review", transcript.revision.name);
        let engine_revision_id = self
            .revisions
            .iter()
            .find(|revision| revision.status == "engine")
            .map(|revision| revision.id.as_str().to_owned());
        let visible_limit = 200;
        let review_candidate_count = transcript
            .segments
            .iter()
            .filter(|segment| {
                let overlaps_range = self.transcript_range_filter.is_none_or(|(start, end)| {
                    segment.end_seconds > start && segment.start_seconds < end
                });
                overlaps_range && segment.confidence.is_none_or(|value| value < 0.7)
            })
            .count();
        let stale_alignment_segment_ids: HashSet<String> = self
            .review_items
            .iter()
            .filter(|item| item.kind == "alignment_stale")
            .map(|item| item.segment_id.as_str().to_owned())
            .collect();
        let doubtful_word_count = transcript
            .segments
            .iter()
            .filter(|segment| !stale_alignment_segment_ids.contains(segment.id.as_str()))
            .flat_map(|segment| segment.words.iter())
            .filter(|word| word.confidence.is_some_and(|value| value < 0.5))
            .count();
        let flagged_segment_ids: HashSet<String> = self
            .review_items
            .iter()
            .filter(|item| item.kind == "flag")
            .map(|item| item.segment_id.as_str().to_owned())
            .collect();
        let unresolved_segment_ids: HashSet<String> = self
            .review_items
            .iter()
            .filter(|item| !item.resolved)
            .map(|item| item.segment_id.as_str().to_owned())
            .collect();
        let mut speakers: Vec<String> = transcript
            .segments
            .iter()
            .filter_map(|segment| segment.speaker.clone())
            .collect();
        speakers.sort_unstable();
        speakers.dedup();
        let speaker_filter = self
            .transcript_speaker_filter
            .as_deref()
            .filter(|speaker| speakers.iter().any(|candidate| candidate == speaker));
        let speaker_filter_active = speaker_filter.is_some();
        let speaker_filter_label = speaker_filter.unwrap_or("All").to_owned();
        let has_speakers = !speakers.is_empty();
        let keyboard_speakers = speakers.clone();
        let transcript_filter = TranscriptFilter::new(
            &self.transcript_search_query,
            TranscriptFilterOptions {
                low_confidence: self.transcript_review_filter,
                doubtful_words: self.transcript_doubtful_word_filter,
                flagged: self.transcript_flagged_filter,
                unresolved: self.transcript_unresolved_filter,
                speaker: speaker_filter,
            },
            &flagged_segment_ids,
            &unresolved_segment_ids,
        );
        let filtered_segments: Vec<_> = transcript
            .segments
            .iter()
            .filter(|segment| {
                let overlaps_range = self.transcript_range_filter.is_none_or(|(start, end)| {
                    segment.end_seconds > start && segment.start_seconds < end
                });
                overlaps_range
                    && transcript_filter.matches(
                        segment.id.as_str(),
                        &segment.text,
                        segment.confidence,
                        segment.speaker.as_deref(),
                        !stale_alignment_segment_ids.contains(segment.id.as_str())
                            && segment
                                .words
                                .iter()
                                .any(|word| word.confidence.is_some_and(|value| value < 0.5)),
                    )
            })
            .collect();
        let segment_start = self.segment_offset.min(filtered_segments.len());
        let segment_end = segment_start
            .saturating_add(visible_limit)
            .min(filtered_segments.len());
        div()
            .id("transcript-workspace")
            .size_full()
            .flex()
            .flex_col()
            .min_h_0()
            .child(
                div()
                    .p(px(18.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .flex()
                    .flex_row()
                    .justify_between()
                    .items_center()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(SPACE_TIGHT))
                            .child(
                                div()
                                    .text_size(px(21.))
                                    .font_weight(FontWeight::BOLD)
                                    .child("Transcript"),
                            )
                            .child(div().text_color(rgb(c.muted)).child(format!(
                                "{} · {} · {} segments",
                                transcript.revision.name,
                                transcript.revision.status,
                                transcript.segments.len()
                            ))),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap(px(8.))
                            .when(is_draft, |this| {
                                let path = project_path.clone();
                                let id = revision_id.clone();
                                let key_path = path.clone();
                                let key_id = id.clone();
                                this.child(
                                    div()
                                        .id("publish-revision")
                                        .px(px(10.))
                                        .py(px(6.))
                                        .bg(rgb(c.teal))
                                        .hover(|style| style.bg(rgb(c.hover)))
                                        .text_color(rgb(c.on_accent))
                                        .cursor_pointer()
                                        .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                        .aria_label("Publish selected transcript revision")
                                        .on_click(cx.listener(move |this, _, _, cx| this.publish_transcript_revision(&path, &id, cx)))
                                        .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.publish_transcript_revision(&key_path, &key_id, cx);
                                            }
                                        }))
                                        .child("Publish revision"),
                                )
                            })
                            .when(!is_draft, |this| {
                                let path = project_path.clone();
                                let id = revision_id.clone();
                                let key_path = path.clone();
                                let key_id = id.clone();
                                let name = draft_name.clone();
                                let key_name = name.clone();
                                this.child(
                                    div()
                                        .id("create-draft-revision")
                                        .px(px(10.))
                                        .py(px(6.))
                                        .border_1()
                                        .border_color(rgb(c.line))
                                        .cursor_pointer()
                                        .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                        .aria_label("Create a draft from the selected transcript revision")
                                        .on_click(cx.listener(move |this, _, _, cx| this.create_transcript_draft(&path, &id, &name, cx)))
                                        .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.create_transcript_draft(&key_path, &key_id, &key_name, cx);
                                            }
                                        }))
                                        .child("Create draft"),
                                )
                            })
                            .when_some(
                                engine_revision_id
                                    .as_ref()
                                    .filter(|engine_id| **engine_id != revision_id),
                                |this, engine_id| {
                                    let path = project_path.clone();
                                    let id = engine_id.clone();
                                    let key_path = path.clone();
                                    let key_id = id.clone();
                                    this.child(
                                        div()
                                            .id("revert-revision-to-engine")
                                            .px(px(10.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Create a review draft from immutable engine output")
                                            .on_click(cx.listener(move |this, _, _, cx| this.create_transcript_draft(&path, &id, "Engine output review", cx)))
                                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.create_transcript_draft(&key_path, &key_id, "Engine output review", cx);
                                                }
                                            }))
                                            .child("Revert to engine output"),
                                    )
                                },
                            ),
                    ),
            )
            .child(
                div()
                    .id("transcript-revisions")
                    .flex()
                    .flex_row()
                    .gap(px(SPACE_LABEL))
                    .px(px(14.))
                    .py(px(8.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .children(self.revisions.iter().map(|revision| {
                        let path = project_path.clone();
                        let id = revision.id.as_str().to_owned();
                        let key_path = path.clone();
                        let key_id = id.clone();
                        let accessible_name = format!("Open revision {}, {}", revision.name, revision.status);
                        let active = revision.id.as_str() == revision_id;
                        div()
                            .id(format!("revision-{}", revision.id.as_str()))
                            .px(px(10.))
                            .py(px(5.))
                            .cursor_pointer()
                            .bg(rgb(if active { c.selected } else { c.pane }))
                            .text_color(rgb(if active { c.blue } else { c.ink }))
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(accessible_name)
                            .on_click(cx.listener(move |this, _, _, cx| this.select_transcript_revision(&path, &id, cx)))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    this.select_transcript_revision(&key_path, &key_id, cx);
                                }
                            }))
                            .child(format!("{} · {}", revision.name, revision.status))
                    })),
            )
            .when_some(
                engine_revision_id
                    .as_ref()
                    .filter(|engine_id| **engine_id != revision_id),
                |this, engine_id| {
                    let path = project_path.clone();
                    let base_id = engine_id.clone();
                    let target_id = revision_id.clone();
                    let key_path = path.clone();
                    let key_base_id = base_id.clone();
                    let key_target_id = target_id.clone();
                    this.child(
                        div()
                            .id("compare-engine-revision")
                            .px(px(14.))
                            .py(px(7.))
                            .border_b_1()
                            .border_color(rgb(c.line))
                            .flex()
                            .flex_row()
                            .justify_between()
                            .items_center()
                            .child(
                                div()
                                    .text_size(px(TYPE_MICRO))
                                    .text_color(rgb(c.muted))
                                    .child("Compare the selected revision with immutable engine output."),
                            )
                            .child(
                                div()
                                    .id("compare-with-engine-action")
                                    .px(px(9.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label("Compare selected revision with engine output")
                                    .on_click(cx.listener(move |this, _, _, cx| this.compare_transcript_revisions(&path, &base_id, &target_id, cx)))
                                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.compare_transcript_revisions(&key_path, &key_base_id, &key_target_id, cx);
                                        }
                                    }))
                                    .child("Compare with engine"),
                            ),
                    )
                },
            )
            .when_some(self.revision_diff.as_ref(), |this, diff| {
                this.child(
                    div()
                        .id("revision-diff-summary")
                        .px(px(14.))
                        .py(px(8.))
                        .bg(rgb(c.pane))
                        .border_b_1()
                        .border_color(rgb(c.line))
                        .child(format!(
                            "Revision changes · {} added · {} removed · {} edited",
                            diff.added, diff.removed, diff.edited
                        ))
                        .children(diff.changes.iter().take(40).map(|change| {
                            let before = compact_diff_text(change.before_text.as_deref());
                            let after = compact_diff_text(change.after_text.as_deref());
                            let content = format!("{before} → {after}");
                            div()
                                .mt(px(4.))
                                .text_size(px(TYPE_MICRO))
                                .when(is_rtl_text(&content, None), |this| this.text_right())
                                .child(format!(
                                    "{} · {:?} · {}{}{}{}",
                                    change.segment_id,
                                    change.kind,
                                    content,
                                    if change.timing_changed { " · timing" } else { "" },
                                    if change.word_alignment_changed {
                                        " · word alignment"
                                    } else {
                                        ""
                                    },
                                    if change.metadata_changed { " · metadata" } else { "" }
                                ))
                        })),
                )
            })
            .child(
                div()
                    .id("transcript-search-bar")
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(10.))
                    .px(px(14.))
                    .py(px(8.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .text_size(px(TYPE_MICRO))
                            .text_color(rgb(c.muted))
                            .child("Search transcript"),
                    )
                    .child(
                        div()
                            .w(px(300.))
                            .h(px(CONTROL_HEIGHT))
                            .px(px(8.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .bg(rgb(c.paper))
                            .child(Input::new(&self.transcript_search_input)),
                    )
                    .child(
                        div()
                            .text_size(px(TYPE_MICRO))
                            .text_color(rgb(c.muted))
                            .child(format!("{} matching segments", filtered_segments.len())),
                    ),
            )
            .child(
                div()
                    .id("transcript-review-filter")
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .px(px(14.))
                    .py(px(8.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .text_size(px(TYPE_MICRO))
                            .text_color(rgb(c.muted))
                            .child(format!(
                                "{} low-confidence candidates · {} flagged · {} unresolved",
                                review_candidate_count,
                                flagged_segment_ids.len(),
                                unresolved_segment_ids.len()
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap(px(6.))
                            .child(
                                div()
                                    .id("transcript-filter-low-confidence")
                                    .px(px(9.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(if self.transcript_review_filter { c.blue } else { c.line }))
                                    .bg(rgb(if self.transcript_review_filter { c.selected } else { c.paper }))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(if self.transcript_review_filter { "Disable low-confidence filter" } else { "Filter to low-confidence segments" })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.transcript_review_filter = !this.transcript_review_filter;
                                        this.segment_offset = 0;
                                        cx.notify();
                                    }))
                                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.transcript_review_filter = !this.transcript_review_filter;
                                            this.segment_offset = 0;
                                            cx.notify();
                                        }
                                    }))
                                    .child("Low confidence"),
                            )
                    .child(
                        div()
                            .id("transcript-filter-doubtful-words")
                            .px(px(9.))
                            .py(px(5.))
                            .border_1()
                            .border_color(rgb(if self.transcript_doubtful_word_filter { c.blue } else { c.line }))
                            .bg(rgb(if self.transcript_doubtful_word_filter { c.selected } else { c.paper }))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(if self.transcript_doubtful_word_filter { "Disable doubtful-word filter" } else { "Filter to segments containing non-stale words below 50% confidence" })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.transcript_doubtful_word_filter = !this.transcript_doubtful_word_filter;
                                this.segment_offset = 0;
                                cx.notify();
                            }))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    this.transcript_doubtful_word_filter = !this.transcript_doubtful_word_filter;
                                    this.segment_offset = 0;
                                    cx.notify();
                                }
                            }))
                            .child(format!("Doubtful words ({doubtful_word_count})")),
                    )
                            .child(
                                div()
                                    .id("transcript-filter-flagged")
                                    .px(px(9.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(if self.transcript_flagged_filter { c.blue } else { c.line }))
                                    .bg(rgb(if self.transcript_flagged_filter { c.selected } else { c.paper }))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(if self.transcript_flagged_filter { "Disable flagged-segment filter" } else { "Filter to flagged segments" })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.transcript_flagged_filter = !this.transcript_flagged_filter;
                                        this.segment_offset = 0;
                                        cx.notify();
                                    }))
                                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.transcript_flagged_filter = !this.transcript_flagged_filter;
                                            this.segment_offset = 0;
                                            cx.notify();
                                        }
                                    }))
                                    .child("Flagged"),
                            )
                            .child(
                                div()
                                    .id("transcript-filter-unresolved")
                                    .px(px(9.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(if self.transcript_unresolved_filter { c.blue } else { c.line }))
                                    .bg(rgb(if self.transcript_unresolved_filter { c.selected } else { c.paper }))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(if self.transcript_unresolved_filter { "Disable unresolved-review filter" } else { "Filter to segments with unresolved review items" })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.transcript_unresolved_filter = !this.transcript_unresolved_filter;
                                        this.segment_offset = 0;
                                        cx.notify();
                                    }))
                                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.transcript_unresolved_filter = !this.transcript_unresolved_filter;
                                            this.segment_offset = 0;
                                            cx.notify();
                                        }
                                    }))
                                    .child("Unresolved"),
                            )
                            .child(
                                div()
                                    .id("transcript-filter-speaker")
                                    .px(px(9.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(if speaker_filter_active { c.blue } else { c.line }))
                                    .bg(rgb(if speaker_filter_active { c.selected } else { c.paper }))
                                    .aria_label(if !has_speakers {
                                        "Speaker filter unavailable; transcript has no speaker labels"
                                    } else {
                                        "Cycle transcript speaker filter"
                                    })
                                    .when(has_speakers, |this| {
                                        this.cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.transcript_speaker_filter = next_speaker_filter(
                                                    this.transcript_speaker_filter.as_deref(),
                                                    &speakers,
                                                );
                                                this.segment_offset = 0;
                                                cx.notify();
                                            }))
                                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.transcript_speaker_filter = next_speaker_filter(
                                                        this.transcript_speaker_filter.as_deref(),
                                                        &keyboard_speakers,
                                                    );
                                                    this.segment_offset = 0;
                                                    cx.notify();
                                                }
                                            }))
                                    })
                                    .child(format!("Speaker: {speaker_filter_label}")),
                            ),
                    ),
            )
            .when_some(self.transcript_range_filter, |this, (start, end)| {
                this.child(
                    div()
                        .id("transcript-range-filter")
                        .px(px(14.))
                        .py(px(7.))
                        .flex()
                        .flex_row()
                        .justify_between()
                        .items_center()
                        .bg(rgb(c.selected))
                        .child(format!(
                            "Reviewing audio range {}–{}",
                            format_timestamp(start),
                            format_timestamp(end)
                        ))
                        .child(
                            div()
                                .id("clear-transcript-range-filter")
                                .px(px(8.))
                                .py(px(4.))
                                .border_1()
                                .border_color(rgb(c.line))
                                .cursor_pointer()
                                .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label("Clear the selected audio range filter")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.transcript_range_filter = None;
                                    this.segment_offset = 0;
                                    cx.notify();
                                }))
                                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                    if is_activation_key(&event.keystroke.key) {
                                        this.transcript_range_filter = None;
                                        this.segment_offset = 0;
                                        cx.notify();
                                    }
                                }))
                                .child("Clear range filter"),
                        ),
                )
            })
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .px(px(14.))
                    .py(px(6.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .text_size(px(TYPE_MICRO))
                            .text_color(rgb(c.muted))
                            .child(format!(
                                "Segments {}–{} of {}",
                                if transcript.segments.is_empty() {
                                    0
                                } else {
                                    segment_start + 1
                                },
                                segment_end,
                                filtered_segments.len()
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap(px(SPACE_LABEL))
                            .when(segment_start > 0, |this| {
                                this.child(
                                    div()
                                        .id("transcript-page-previous")
                                        .px(px(8.))
                                        .py(px(4.))
                                        .cursor_pointer()
                                        .border_1()
                                        .border_color(rgb(c.line))
                                        .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                        .aria_label("Show previous transcript segments")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.segment_offset =
                                                this.segment_offset.saturating_sub(200);
                                            cx.notify();
                                        }))
                                        .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.segment_offset = this.segment_offset.saturating_sub(200);
                                                cx.notify();
                                            }
                                        }))
                                        .child("Previous"),
                                )
                            })
                            .when(segment_end < filtered_segments.len(), |this| {
                                this.child(
                                    div()
                                        .id("transcript-page-next")
                                        .px(px(8.))
                                        .py(px(4.))
                                        .cursor_pointer()
                                        .border_1()
                                        .border_color(rgb(c.line))
                                        .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                        .aria_label("Show next transcript segments")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.segment_offset =
                                                this.segment_offset.saturating_add(200);
                                            cx.notify();
                                        }))
                                        .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.segment_offset = this.segment_offset.saturating_add(200);
                                                cx.notify();
                                            }
                                        }))
                                        .child("Next"),
                                )
                            }),
                    ),
            )
            .child(
                div()
                    .id("transcript-segments")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .children(
                        filtered_segments
                            .iter()
                            .skip(segment_start)
                            .take(visible_limit)
                            .map(|segment| {
                                let selected = self.selected_segment_id.as_deref()
                                    == Some(segment.id.as_str());
                                let segment_id = segment.id.as_str().to_owned();
                                let key_segment_id = segment_id.clone();
                                let start_seconds = segment.start_seconds;
                                div()
                                    .id(format!("segment-{}", segment.id.as_str()))
                                    .flex()
                                    .flex_row()
                                    .gap(px(12.))
                                    .px(px(14.))
                                    .py(px(10.))
                                    .border_b_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .bg(rgb(if selected { c.selected } else { c.paper }))
                                    .when(!selected, |this| {
                                        this.hover(|style| style.bg(rgb(c.hover)))
                                    })
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(format!(
                                        "Select transcript segment at {}, {}",
                                        format_timestamp(segment.start_seconds),
                                        compact_diff_text(Some(&segment.text))
                                    ))
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.select_transcript_segment(&segment_id, start_seconds, window, cx);
                                    }))
                                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, window, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.select_transcript_segment(&key_segment_id, start_seconds, window, cx);
                                        }
                                    }))
                                    .child(
                                        div()
                                            .w(px(88.))
                                            .flex_none()
                                            .text_size(px(TYPE_MICRO))
                                            .text_color(rgb(c.muted))
                                            .child(format!(
                                                "{} – {}",
                                                format_timestamp(segment.start_seconds),
                                                format_timestamp(segment.end_seconds)
                                            )),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .text_size(px(TYPE_READING))
                                            .when(
                                                is_rtl_text(
                                                    &segment.text,
                                                    segment.language_tag.as_deref(),
                                                ),
                                                |this| this.text_right().font_family("Vazirmatn"),
                                            )
                                            .child(segment.text.clone()),
                                    )
                                    .child(
                                        div()
                                            .w(px(48.))
                                            .text_size(px(TYPE_MICRO))
                                            .text_color(rgb(c.muted))
                                            .child(segment.confidence.map_or_else(
                                                || "—".to_owned(),
                                                |value| {
                                                    format!("{value:.0}%", value = value * 100.)
                                                },
                                            )),
                                    )
                            }),
                    ),
            )
            .into_any_element()
    }

    fn publish_transcript_revision(
        &mut self,
        path: &std::path::Path,
        id: &str,
        cx: &mut Context<Self>,
    ) {
        match publish_revision(path, id) {
            Ok(()) => {
                self.error = None;
                self.load_snapshot();
            }
            Err(error) => self.error = Some(format!("Could not publish revision: {error}")),
        }
        cx.notify();
    }

    fn create_transcript_draft(
        &mut self,
        path: &std::path::Path,
        source_revision_id: &str,
        name: &str,
        cx: &mut Context<Self>,
    ) {
        match create_draft_revision(path, source_revision_id, name, "Local user") {
            Ok(_) => {
                self.error = None;
                self.load_snapshot();
            }
            Err(error) => self.error = Some(format!("Could not create draft: {error}")),
        }
        cx.notify();
    }

    fn select_transcript_revision(
        &mut self,
        path: &std::path::Path,
        id: &str,
        cx: &mut Context<Self>,
    ) {
        match revision_snapshot(path, id) {
            Ok(snapshot) => {
                self.transcript = Some(snapshot);
                self.revision_diff = None;
                self.error = None;
                match revision_review_items(path, id) {
                    Ok(items) => self.review_items = items,
                    Err(error) => {
                        self.error = Some(format!("Could not load review notes: {error}"))
                    }
                }
                self.selected_segment_id = None;
                self.segment_offset = 0;
                self.edit_buffer = None;
                self.selected_run = None;
                self.refresh_edit_history(path, id);
            }
            Err(error) => self.error = Some(format!("Could not load revision: {error}")),
        }
        cx.notify();
    }

    fn compare_transcript_revisions(
        &mut self,
        path: &std::path::Path,
        base_id: &str,
        target_id: &str,
        cx: &mut Context<Self>,
    ) {
        match compare_revisions(path, base_id, target_id) {
            Ok(diff) => {
                self.revision_diff = Some(diff);
                self.error = None;
            }
            Err(error) => self.error = Some(format!("Could not compare revisions: {error}")),
        }
        cx.notify();
    }

    fn select_transcript_segment(
        &mut self,
        segment_id: &str,
        start_seconds: f64,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.selected_segment_id = Some(segment_id.to_owned());
        self.select_audio_position(start_seconds, window, cx);
    }

    fn audio_page(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        let Some(snapshot) = self.snapshot.as_ref() else {
            return self
                .placeholder_page(
                    c,
                    "Audio workspace",
                    "Choose a project to inspect its audio.",
                )
                .into_any_element();
        };
        let Some(source) = self.current_source() else {
            return self
                .placeholder_page(
                    c,
                    "Audio workspace",
                    "Add an audio source before opening the timeline.",
                )
                .into_any_element();
        };
        let Some(waveform) = self.waveform.as_ref() else {
            let message = if self.waveform_loading {
                "Analyzing waveform in the background…"
            } else {
                "Waveform is not available. Retry the analysis from this page."
            };
            return div()
                .size_full()
                .flex()
                .flex_col()
                .p(px(SPACE_PAGE))
                .gap(px(12.))
                .child(
                    div()
                        .text_size(px(TYPE_SECTION))
                        .font_weight(FontWeight::BOLD)
                        .child("Audio workspace"),
                )
                .child(div().text_color(rgb(c.muted)).child(message))
                .when(!self.waveform_loading, |this| {
                    this.child(
                        div()
                            .id("retry-waveform-load")
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable()
                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label("Retry waveform analysis")
                            .on_click(cx.listener(|this, _, _, cx| this.load_waveform(cx)))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    this.load_waveform(cx);
                                }
                            }))
                            .child("Retry waveform"),
                    )
                })
                .into_any_element();
        };
        let duration = waveform.duration_seconds;
        let stride = (waveform.buckets.len().saturating_add(799) / 800).max(1);
        let transcript = self.transcript.as_ref();
        let segment_total = transcript.map_or(0, |item| item.segments.len());
        let segment_start = self.segment_offset.min(segment_total);
        let segment_end = segment_start
            .saturating_add(AUDIO_SEGMENT_PAGE_SIZE)
            .min(segment_total);
        let range_ms = self.selected_range_ms();
        let is_playing = self
            .playback
            .as_ref()
            .is_some_and(AudioPlayback::is_playing);
        let selected_source_id = source.id.as_str().to_owned();
        div()
            .id("audio-workspace")
            .size_full()
            .flex()
            .flex_col()
            .min_h_0()
            .child(
                div()
                    .flex()
                    .flex_row()
                    .justify_between()
                    .items_center()
                    .p(px(20.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(SPACE_TIGHT))
                            .child(
                                div()
                                    .text_size(px(21.))
                                    .font_weight(FontWeight::BOLD)
                                    .child("Audio & timeline"),
                            )
                            .child(div().text_color(rgb(c.muted)).child(format!(
                                "{} · {} segments",
                                source.original_name,
                                transcript.map_or(0, |item| item.segments.len())
                            ))),
                    )
                    .child(div().font_weight(FontWeight::SEMIBOLD).child(format!(
                        "{} / {}",
                        format_timestamp(self.playhead_seconds),
                        format_timestamp(duration)
                    ))),
            )
            .when(snapshot.sources.len() > 1, |this| {
                this.child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(7.))
                        .px(px(16.))
                        .py(px(8.))
                        .border_b_1()
                        .border_color(rgb(c.line))
                        .child(div().text_color(rgb(c.muted)).child("Audio source"))
                        .children(snapshot.sources.iter().map(|item| {
                            let source_id = item.id.as_str().to_owned();
                            let keyboard_source_id = source_id.clone();
                            let selected = item.id.as_str() == selected_source_id;
                            div()
                                .id(format!("select-audio-source-{}", item.id.as_str()))
                                .px(px(9.))
                                .py(px(5.))
                                .border_1()
                                .border_color(rgb(if selected { c.blue } else { c.line }))
                                .bg(rgb(if selected { c.selected } else { c.paper }))
                                .when(!selected, |this| {
                                    this.hover(|style| style.bg(rgb(c.hover)))
                                })
                                .cursor_pointer()
                                .focusable()
                                .focus_visible(|style| {
                                    style.border_2().border_color(rgb(c.blue))
                                })
                                .aria_label(format!(
                                    "Select audio source {}{}",
                                    item.original_name,
                                    if selected { ", selected" } else { "" }
                                ))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.select_audio_source(&source_id, cx);
                                }))
                                .on_key_down(cx.listener(
                                    move |this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.select_audio_source(&keyboard_source_id, cx);
                                        }
                                    },
                                ))
                                .child(item.original_name.clone())
                        })),
                )
            })
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.))
                    .px(px(16.))
                    .py(px(9.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .id("audio-play-toggle")
                            .px(px(12.))
                            .py(px(6.))
                            .bg(rgb(c.blue))
                            .text_color(rgb(c.white))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(if is_playing { "Pause audio" } else { "Play audio" })
                            .on_click(cx.listener(|this, _, _, cx| this.toggle_playback(cx)))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.toggle_playback(cx);
                                }
                            }))
                            .child(if is_playing { "Pause" } else { "Play" }),
                    )
                    .child(
                        div()
                            .id("audio-seek-back")
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label("Seek backward five seconds")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.select_audio_position(this.playhead_seconds - 5.0, window, cx)
                            }))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.select_audio_position(this.playhead_seconds - 5.0, window, cx);
                                }
                            }))
                            .child("−5s"),
                    )
                    .child(
                        div()
                            .id("audio-seek-forward")
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label("Seek forward five seconds")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.select_audio_position(this.playhead_seconds + 5.0, window, cx)
                            }))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.select_audio_position(this.playhead_seconds + 5.0, window, cx);
                                }
                            }))
                            .child("+5s"),
                    )
                    .child(
                        div()
                            .id("audio-playback-speed")
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(format!("Playback speed {} times; activate to change", self.playback_speed))
                            .on_click(cx.listener(|this, _, _, cx| this.cycle_playback_speed(cx)))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.cycle_playback_speed(cx);
                                }
                            }))
                            .child(format!("{}×", self.playback_speed)),
                    )
                    .child(
                        div()
                            .id("audio-range-in")
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label("Mark audio range start at playhead")
                            .on_click(cx.listener(|this, _, _, cx| this.mark_range_start(cx)))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.mark_range_start(cx);
                                }
                            }))
                            .child("Mark in"),
                    )
                    .child(
                        div()
                            .id("audio-range-out")
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label("Mark audio range end at playhead")
                            .on_click(cx.listener(|this, _, _, cx| this.mark_range_end(cx)))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.mark_range_end(cx);
                                }
                            }))
                            .child("Mark out"),
                    )
                    .when(range_ms.is_some(), |this| {
                        this.child(
                            div()
                                .id("audio-export-range")
                                .px(px(10.))
                                .py(px(6.))
                                .bg(rgb(c.violet))
                                .text_color(rgb(c.white))
                                .cursor_pointer()
                                .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label("Export the selected audio range")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.page = Page::Exports;
                                    cx.notify();
                                }))
                                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                    if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                        this.page = Page::Exports;
                                        cx.notify();
                                    }
                                }))
                                .child("Export range"),
                        )
                    })
                    .when(range_ms.is_some(), |this| {
                        this.child(
                            div()
                                .id("audio-loop-range")
                                .px(px(10.))
                                .py(px(6.))
                                .border_1()
                                .border_color(rgb(if self.loop_range_enabled {
                                    c.blue
                                } else {
                                    c.line
                                }))
                                .bg(rgb(if self.loop_range_enabled {
                                    c.selected
                                } else {
                                    c.paper
                                }))
                                .cursor_pointer()
                                .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label(if self.loop_range_enabled {
                                    "Stop looping selected range"
                                } else {
                                    "Loop selected range"
                                })
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.toggle_range_loop(cx);
                                }))
                                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                    if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                        this.toggle_range_loop(cx);
                                    }
                                }))
                                .child(if self.loop_range_enabled {
                                    "Stop range loop"
                                } else {
                                    "Loop range"
                                }),
                        )
                    })
                    .when(range_ms.is_some(), |this| {
                        this.child(
                            div()
                                .id("audio-review-range")
                                .px(px(10.))
                                .py(px(6.))
                                .border_1()
                                .border_color(rgb(c.line))
                                .cursor_pointer()
                                .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label("Review transcript segments in selected range")
                                .on_click(cx.listener(|this, _, _, cx| this.review_audio_range(cx)))
                                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                    if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                        this.review_audio_range(cx);
                                    }
                                }))
                                .child("Review range"),
                        )
                        .child(
                            div()
                                .id("transcribe-selected-range")
                                .px(px(10.))
                                .py(px(6.))
                                .bg(rgb(c.violet))
                                .text_color(rgb(c.white))
                                .cursor_pointer()
                                .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label("Transcribe selected audio range")
                                .on_click(cx.listener(|this, _, _, cx| this.start_audio_range_run(cx)))
                                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                    if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                        this.start_audio_range_run(cx);
                                    }
                                }))
                                .child("Transcribe range"),
                        )
                    })
                    .when(
                        self.range_start_seconds.is_some() || self.range_end_seconds.is_some(),
                        |this| {
                            this.child(
                                div()
                                    .id("audio-range-clear")
                                    .px(px(10.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label("Clear selected audio range")
                                    .on_click(cx.listener(|this, _, _, cx| this.clear_audio_range(cx)))
                                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                        if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                            this.clear_audio_range(cx);
                                        }
                                    }))
                                    .child("Clear range"),
                            )
                        },
                    ),
            )
            .child(
                div()
                    .px(px(16.))
                    .py(px(4.))
                    .text_size(px(10.))
                    .text_color(rgb(c.muted))
                    .child("Space play/pause · ←/→ seek 5s · Home/End jump · [ / ] speed · L loop range"),
            )
            .child(
                div()
                    .p(px(16.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .id("waveform-timeline")
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(1.))
                            .h(px(92.))
                            .p(px(8.))
                            .bg(rgb(c.white))
                            .border_1()
                            .border_color(rgb(c.line))
                            .focusable()
                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(format!(
                                "Audio waveform at {}; use left and right arrows to seek five seconds, Home and End to jump",
                                format_timestamp(self.playhead_seconds)
                            ))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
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
                                }
                            }))
                            .children(waveform.buckets.chunks(stride).enumerate().map(
                                |(index, buckets)| {
                                    let amplitude = buckets
                                        .iter()
                                        .map(|bucket| bucket.max.abs().max(bucket.min.abs()))
                                        .fold(0.0_f32, f32::max);
                                    let seek_to = buckets.first().map_or(0.0, |bucket| {
                                        bucket.start_seconds + bucket.duration_seconds / 2.0
                                    });
                                    let height = px(8. + amplitude.clamp(0.0, 1.0) * 66.0);
                                    let active = self.playhead_seconds
                                        >= buckets
                                            .first()
                                            .map_or(0.0, |bucket| bucket.start_seconds)
                                        && self.playhead_seconds
                                            < buckets.last().map_or(0.0, |bucket| {
                                                bucket.start_seconds + bucket.duration_seconds
                                            });
                                    let bucket_start =
                                        buckets.first().map_or(0.0, |bucket| bucket.start_seconds);
                                    let bucket_end = buckets.last().map_or(0.0, |bucket| {
                                        bucket.start_seconds + bucket.duration_seconds
                                    });
                                    let in_range = range_ms.is_some_and(|(start, end)| {
                                        start as f64 / 1000.0 < bucket_end
                                            && end as f64 / 1000.0 > bucket_start
                                    });
                                    div()
                                        .id(format!("waveform-column-{index}"))
                                        .flex_1()
                                        .h(height)
                                        .bg(rgb(if in_range {
                                            c.violet
                                        } else if active {
                                            c.blue
                                        } else if amplitude > 0.01 {
                                            c.wave_speech
                                        } else {
                                            c.wave_silence
                                        }))
                                        .cursor_pointer()
                                        .on_click(cx.listener(move |this, _, window, cx| {
                                            this.select_audio_position(seek_to, window, cx);
                                        }))
                                },
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .justify_between()
                            .mt(px(5.))
                            .text_size(px(10.))
                            .text_color(rgb(c.muted))
                            .child("00:00:00")
                            .child(format_timestamp(duration)),
                    ),
            )
            .child(
                div()
                    .px(px(16.))
                    .py(px(8.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .flex()
                    .flex_row()
                    .justify_between()
                    .items_center()
                    .child(if segment_total == 0 {
                        "No transcript segments".to_owned()
                    } else {
                        format!(
                            "Transcript segments {}–{} of {}",
                            segment_start + 1,
                            segment_end,
                            segment_total
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap(px(SPACE_LABEL))
                            .when(segment_start > 0, |this| {
                                this.child(
                                    div()
                                        .id("audio-segments-previous")
                                        .px(px(9.))
                                        .py(px(5.))
                                        .border_1()
                                        .border_color(rgb(c.line))
                                        .cursor_pointer()
                                        .focusable()
                                        .focus_visible(|style| {
                                            style.border_2().border_color(rgb(c.blue))
                                        })
                                        .aria_label("Show previous transcript segment page")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.segment_offset = this
                                                .segment_offset
                                                .saturating_sub(AUDIO_SEGMENT_PAGE_SIZE);
                                            cx.notify();
                                        }))
                                        .on_key_down(cx.listener(
                                            |this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.segment_offset = this
                                                        .segment_offset
                                                        .saturating_sub(AUDIO_SEGMENT_PAGE_SIZE);
                                                    cx.notify();
                                                }
                                            },
                                        ))
                                        .child("Previous"),
                                )
                            })
                            .when(segment_end < segment_total, |this| {
                                this.child(
                                    div()
                                        .id("audio-segments-next")
                                        .px(px(9.))
                                        .py(px(5.))
                                        .border_1()
                                        .border_color(rgb(c.line))
                                        .cursor_pointer()
                                        .focusable()
                                        .focus_visible(|style| {
                                            style.border_2().border_color(rgb(c.blue))
                                        })
                                        .aria_label("Show next transcript segment page")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.segment_offset = this
                                                .segment_offset
                                                .saturating_add(AUDIO_SEGMENT_PAGE_SIZE);
                                            cx.notify();
                                        }))
                                        .on_key_down(cx.listener(
                                            |this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.segment_offset = this
                                                        .segment_offset
                                                        .saturating_add(AUDIO_SEGMENT_PAGE_SIZE);
                                                    cx.notify();
                                                }
                                            },
                                        ))
                                        .child("Next"),
                                )
                            }),
                    ),
            )
            .child(
                div()
                    .id("audio-segment-list")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .children(
                        transcript
                            .into_iter()
                            .flat_map(|snapshot| {
                                snapshot
                                    .segments
                                    .iter()
                                    .skip(segment_start)
                                    .take(AUDIO_SEGMENT_PAGE_SIZE)
                            })
                            .map(|segment| {
                                let selected = self.selected_segment_id.as_deref()
                                    == Some(segment.id.as_str());
                                let seek_to = segment.start_seconds;
                                let segment_id = segment.id.as_str().to_owned();
                                let key_segment_id = segment_id.clone();
                                div()
                                    .id(format!("audio-segment-{}", segment.id.as_str()))
                                    .flex()
                                    .flex_row()
                                    .gap(px(10.))
                                    .px(px(14.))
                                    .py(px(7.))
                                    .border_b_1()
                                    .border_color(rgb(c.line))
                                    .bg(rgb(if selected { c.selected } else { c.paper }))
                                    .when(!selected, |this| {
                                        this.hover(|style| style.bg(rgb(c.hover)))
                                    })
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(format!(
                                        "Select audio segment at {}, {}",
                                        format_timestamp(seek_to),
                                        compact_diff_text(Some(&segment.text))
                                    ))
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.select_transcript_segment(&segment_id, seek_to, window, cx);
                                    }))
                                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, window, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.select_transcript_segment(&key_segment_id, seek_to, window, cx);
                                        }
                                    }))
                                    .child(
                                        div()
                                            .w(px(88.))
                                            .text_size(px(TYPE_MICRO))
                                            .text_color(rgb(c.muted))
                                            .child(format_timestamp(segment.start_seconds)),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .when(
                                                is_rtl_text(
                                                    &segment.text,
                                                    segment.language_tag.as_deref(),
                                                ),
                                                |this| this.text_right().font_family("Vazirmatn"),
                                            )
                                            .child(segment.text.clone()),
                                    )
                            }),
                    ),
            )
            .into_any_element()
    }

    fn exports_page(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        let Some(project_path) = self.selected.clone() else {
            return self
                .placeholder_page(
                    c,
                    "Export center",
                    "Choose a project to export its transcript.",
                )
                .into_any_element();
        };
        let formats = [
            (ExportFormat::Text, "TXT", 0),
            (ExportFormat::Srt, "SRT", 1),
            (ExportFormat::Vtt, "VTT", 2),
            (ExportFormat::Json, "JSON", 3),
            (ExportFormat::Markdown, "Markdown", 4),
            (ExportFormat::Docx, "DOCX", 5),
        ];
        let selected_revision_id = self.selected_export_revision.clone().or_else(|| {
            self.revisions
                .iter()
                .find(|revision| revision.status == "published")
                .or_else(|| self.revisions.first())
                .map(|revision| revision.id.as_str().to_owned())
        });
        let export_directory = self
            .export_output_dir
            .clone()
            .unwrap_or_else(|| project_path.join("exports"));
        let export_project_path = project_path.clone();
        let range_ms = self.selected_range_ms();
        let export_active = self.export_active;
        let can_export = can_start_export(
            export_active,
            selected_revision_id.is_some(),
            self.export_formats.iter().any(|enabled| *enabled),
        );
        let click_revision_id = selected_revision_id.clone();
        let key_revision_id = selected_revision_id.clone();
        let click_project_path = export_project_path.clone();
        let key_project_path = export_project_path.clone();
        let click_output_dir = export_directory.clone();
        let key_output_dir = export_directory.clone();
        div()
            .id("exports-workspace")
            .size_full()
            .flex()
            .flex_col()
            .gap(px(14.))
            .p(px(SPACE_PAGE))
            .overflow_y_scroll()
            .child(
                div()
                    .text_size(px(TYPE_SECTION))
                    .font_weight(FontWeight::BOLD)
                    .child("Export center"),
            )
            .child(
                div()
                    .text_color(rgb(c.muted))
                    .child("Export a saved transcript revision and keep each generated job in project history."),
            )
            .when_some(self.export_status.as_ref(), |this, status| {
                this.child(
                    div()
                        .px(px(10.))
                        .py(px(8.))
                        .bg(rgb(if export_active { c.selected } else { c.warn_bg }))
                        .border_1()
                        .border_color(rgb(if export_active { c.blue } else { c.line }))
                        .child(status.clone()),
                )
            })
            .child(
                div()
                    .p(px(16.))
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("Transcript revision"),
                    )
                    .children(self.revisions.iter().map(|revision| {
                        let revision_id = revision.id.as_str().to_owned();
                        let key_revision_id = revision_id.clone();
                        let accessible_name = format!(
                            "Select transcript revision {}, {}",
                            revision.name, revision.status
                        );
                        let active = selected_revision_id.as_deref() == Some(revision.id.as_str());
                        div()
                            .id(format!("export-revision-{}", revision.id.as_str()))
                            .px(px(10.))
                            .py(px(7.))
                            .bg(rgb(if active { c.selected } else { c.white }))
                            .border_1()
                            .border_color(rgb(if active { c.blue } else { c.line }))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(accessible_name)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.selected_export_revision = Some(revision_id.clone());
                                cx.notify();
                            }))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.selected_export_revision = Some(key_revision_id.clone());
                                    cx.notify();
                                }
                            }))
                            .child(format!(
                                "{} · {} · {}",
                                revision.name, revision.status, revision.author_label
                            ))
                    }))
                    .child(
                        div()
                            .mt(px(6.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("Formats"),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap(px(8.))
                            .children(formats.into_iter().map(|(_, label, index)| {
                                let enabled = self.export_formats[index];
                                div()
                                    .id(format!("export-format-{label}"))
                                    .px(px(12.))
                                    .py(px(7.))
                                    .border_1()
                                    .border_color(rgb(if enabled { c.blue } else { c.line }))
                                    .bg(rgb(if enabled { c.selected } else { c.white }))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(format!(
                                        "{} export format, {}",
                                        label,
                                        if enabled { "selected" } else { "not selected" }
                                    ))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.export_formats[index] = !this.export_formats[index];
                                        cx.notify();
                                    }))
                                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                        if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                            this.export_formats[index] = !this.export_formats[index];
                                            cx.notify();
                                        }
                                    }))
                                    .child(label)
                            })),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(SPACE_CONTROL))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .text_size(px(TYPE_META))
                                    .text_color(rgb(c.muted))
                                    .child(format!("Output folder: {}", export_directory.display())),
                            )
                            .child(
                                div()
                                    .id("choose-export-folder")
                                    .px(px(10.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .aria_label("Choose export output folder")
                                    .when(!export_active, |this| {
                                        this.cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.pick_export_output_dir(cx);
                                            }))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.pick_export_output_dir(cx);
                                                }
                                            }))
                                    })
                                    .child("Browse…"),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(TYPE_META))
                            .text_color(rgb(c.muted))
                            .child(range_ms.map_or_else(
                                || "Range: full transcript".to_owned(),
                                |(start, end)| format!(
                                    "Range: {} – {}",
                                    format_timestamp(start as f64 / 1000.0),
                                    format_timestamp(end as f64 / 1000.0)
                                ),
                            )),
                    )
                    .child(
                        div()
                            .id("export-selected-revision")
                            .mt(px(4.))
                            .px(px(12.))
                            .py(px(8.))
                            .bg(rgb(if can_export { c.blue } else { c.line }))
                            .text_color(rgb(c.white))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label("Export selected transcript revision")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.perform_export(
                                    &click_project_path,
                                    &click_output_dir,
                                    click_revision_id.as_deref(),
                                    range_ms,
                                    cx,
                                );
                            }))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.perform_export(
                                        &key_project_path,
                                        &key_output_dir,
                                        key_revision_id.as_deref(),
                                        range_ms,
                                        cx,
                                    );
                                }
                            }))
                            .child("Export revision"),
                    ),
            )
            .child(
                div()
                    .mt(px(4.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("Export history"),
            )
            .when(self.exports.is_empty(), |this| {
                this.child(div().text_color(rgb(c.muted)).child("No exports yet."))
            })
            .children(self.exports.iter().map(|export| {
                let project_path = project_path.clone();
                let export_id = export.id.as_str().to_owned();
                let reveal_target = export_action_path(&export.files, &export.output_dir);
                let copy_path = reveal_target.display().to_string();
                let keyboard_copy_path = copy_path.clone();
                let key_reveal_target = reveal_target.clone();
                let reexport_project_path = project_path.clone();
                let reexport_id = export_id.clone();
                div()
                    .flex()
                    .flex_row()
                    .justify_between()
                    .items_center()
                    .gap(px(12.))
                    .p(px(12.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap(px(SPACE_TIGHT))
                            .child(format!("{} · {}", export.state, export.formats.join(", ")))
                            .child(div().text_size(px(TYPE_MICRO)).text_color(rgb(c.muted)).child(format!(
                                "Revision {} · {} file(s) · {}",
                                export.revision_id.as_str(),
                                export.files.len(),
                                export.output_dir
                            )))
                            .when_some(export.error.as_ref(), |this, error| {
                                this.child(div().text_color(rgb(c.teal)).child(error.clone()))
                            }),
                    )
                    .child(
                        div()
                            .id(format!("copy-export-path-{}", export.id.as_str()))
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable()
                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(format!("Copy export path for job {}", export.id.as_str()))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                cx.write_to_clipboard(ClipboardItem::new_string(copy_path.clone()));
                                this.export_status = Some("Export path copied to clipboard.".to_owned());
                                cx.notify();
                            }))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    cx.write_to_clipboard(ClipboardItem::new_string(
                                        keyboard_copy_path.clone(),
                                    ));
                                    this.export_status =
                                        Some("Export path copied to clipboard.".to_owned());
                                    cx.notify();
                                }
                            }))
                            .child("Copy path"),
                    )
                    .child(
                        div()
                            .id(format!("reveal-export-{}", export.id.as_str()))
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(format!("Reveal export {} in file explorer", export.id.as_str()))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Err(error) = reveal_path(&reveal_target) {
                                    this.error = Some(format!("Could not reveal export path: {error}"));
                                    cx.notify();
                                }
                            }))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space")
                                    && let Err(error) = reveal_path(&key_reveal_target)
                                {
                                    this.error = Some(format!("Could not reveal export path: {error}"));
                                    cx.notify();
                                }
                            }))
                            .child("Reveal file"),
                    )
                    .child(
                        div()
                            .id(format!("reexport-{}", export.id.as_str()))
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(format!("Re-export job {}", export.id.as_str()))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.start_reexport(&project_path, &export_id, cx);
                            }))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.start_reexport(&reexport_project_path, &reexport_id, cx);
                                }
                            }))
                            .child("Re-export"),
                    )
            }))
            .into_any_element()
    }

    fn perform_export(
        &mut self,
        project_path: &std::path::Path,
        output_dir: &std::path::Path,
        revision_id: Option<&str>,
        range_ms: Option<(i64, i64)>,
        cx: &mut Context<Self>,
    ) {
        let Some(revision_id) = revision_id else {
            self.error =
                Some("Create or import a transcript revision before exporting.".to_owned());
            cx.notify();
            return;
        };
        if self.export_active {
            return;
        }
        let formats: Vec<_> = [
            ExportFormat::Text,
            ExportFormat::Srt,
            ExportFormat::Vtt,
            ExportFormat::Json,
            ExportFormat::Markdown,
            ExportFormat::Docx,
        ]
        .into_iter()
        .zip(self.export_formats)
        .filter_map(|(format, enabled)| enabled.then_some(format))
        .collect();
        if formats.is_empty() {
            self.error = Some("Select at least one export format.".to_owned());
            cx.notify();
            return;
        }
        let project_path = project_path.to_owned();
        let output_dir = output_dir.to_owned();
        let revision_id = revision_id.to_owned();
        self.export_active = true;
        self.export_status = Some("Writing transcript files…".to_owned());
        self.error = None;
        let status_project_path = project_path.clone();
        cx.notify();
        cx.spawn(async move |this, cx| {
            let outcome = cx
                .background_spawn(async move {
                    let execution = export_revision(ExportRequest {
                        project_path: &project_path,
                        revision_id: &revision_id,
                        output_dir: &output_dir,
                        formats: &formats,
                        range_ms,
                    })
                    .map_err(|error| format!("Export failed: {error}"))?;
                    let exports = export_history(&project_path).map_err(|error| {
                        format!("Export completed but history refresh failed: {error}")
                    })?;
                    Ok::<_, String>((exports, execution.files.len(), execution.segment_count))
                })
                .await;
            this.update(cx, |workspace, cx| {
                workspace.export_active = false;
                if workspace.selected.as_ref() != Some(&status_project_path) {
                    cx.notify();
                    return;
                }
                match outcome {
                    Ok((exports, file_count, segment_count)) => {
                        workspace.exports = exports;
                        workspace.export_status = Some(format!(
                            "Export complete · {file_count} file(s) · {segment_count} segment(s)"
                        ));
                    }
                    Err(error) => workspace.export_status = Some(error),
                }
                cx.notify();
            })?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn start_reexport(&mut self, project_path: &Path, export_id: &str, cx: &mut Context<Self>) {
        if self.export_active {
            return;
        }
        let project_path = project_path.to_owned();
        let export_id = export_id.to_owned();
        self.export_active = true;
        self.export_status = Some("Re-exporting saved job…".to_owned());
        self.error = None;
        let status_project_path = project_path.clone();
        cx.notify();
        cx.spawn(async move |this, cx| {
            let outcome = cx
                .background_spawn(async move {
                    let execution = reexport(&project_path, &export_id)
                        .map_err(|error| format!("Could not repeat export: {error}"))?;
                    let exports = export_history(&project_path).map_err(|error| {
                        format!("Export completed but history refresh failed: {error}")
                    })?;
                    Ok::<_, String>((exports, execution.files.len(), execution.segment_count))
                })
                .await;
            this.update(cx, |workspace, cx| {
                workspace.export_active = false;
                if workspace.selected.as_ref() != Some(&status_project_path) {
                    cx.notify();
                    return;
                }
                match outcome {
                    Ok((exports, file_count, segment_count)) => {
                        workspace.exports = exports;
                        workspace.export_status = Some(format!(
                            "Re-export complete · {file_count} file(s) · {segment_count} segment(s)"
                        ));
                    }
                    Err(error) => workspace.export_status = Some(error),
                }
                cx.notify();
            })?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn settings_page(
        &mut self,
        c: Palette,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::AnyElement {
        let Some(project_path) = self.selected.clone() else {
            return self
                .placeholder_page(
                    c,
                    "Settings and diagnostics",
                    "Choose a project to inspect its settings.",
                )
                .into_any_element();
        };
        let Some(diagnostics) = self.diagnostics.as_ref() else {
            return self
                .placeholder_page(
                    c,
                    "Machine diagnostics",
                    "Diagnostics are not available yet.",
                )
                .into_any_element();
        };
        let Some(config) = self.effective_config.as_ref() else {
            return self
                .placeholder_page(
                    c,
                    "Effective configuration",
                    "The saved project configuration could not be resolved.",
                )
                .into_any_element();
        };
        if self.remote_settings_project.as_ref() != Some(&project_path)
            && let Some(saved) = self.project_config.as_ref()
        {
            self.remote_model_discovery_status = None;
            self.remote_models.clear();
            let base_url = saved.model.base_url.clone();
            let model_id = saved.model.model_id.clone().unwrap_or_default();
            let api_key_env = saved.model.api_key_env.clone();
            self.http_response_format = saved.model.response_format;
            self.http_base_url_input
                .update(cx, |state, cx| state.set_value(base_url, window, cx));
            self.http_model_input
                .update(cx, |state, cx| state.set_value(model_id, window, cx));
            self.http_api_key_env_input
                .update(cx, |state, cx| state.set_value(api_key_env, window, cx));
            self.remote_settings_project = Some(project_path.clone());
        }
        let mut devices = diagnostics.devices.clone();
        sort_diagnostic_devices(&mut devices, self.diagnostic_sort);
        let compatible_model_ids: Vec<_> = model_variants_for_device(&config.model.device)
            .into_iter()
            .map(|variant| variant.id)
            .collect();
        let model_name = config.model.model_id.as_deref().unwrap_or("Automatic");
        let selected_variant = self.model_catalog.as_ref().and_then(|catalog| {
            config.model.model_id.as_deref().and_then(|model_id| {
                catalog
                    .variants
                    .iter()
                    .find(|variant| variant.id == model_id)
            })
        });
        let selected_adapter = selected_variant.map(|variant| variant.adapter);
        let word_timing_support = selected_variant.map(|variant| variant.word_timing);
        let device_name = format!("{:?}", config.model.device);
        let profile_name = self
            .selected_profile
            .as_deref()
            .unwrap_or("Project defaults");
        let global_defaults = self.global_defaults.as_ref();
        let editing_enabled = self.selected_profile.is_none();
        let mut device_choices = vec![DevicePreference::Auto, DevicePreference::Cpu];
        if self.model_catalog.as_ref().is_some_and(|catalog| {
            catalog.runtimes.iter().any(|runtime| {
                runtime.build_enabled
                    && runtime
                        .compute_apis
                        .iter()
                        .any(|api| api.to_ascii_lowercase().contains("vulkan"))
            })
        }) {
            device_choices.push(DevicePreference::Vulkan { adapter_id: None });
        }
        if self.model_catalog.as_ref().is_some_and(|catalog| {
            catalog.runtimes.iter().any(|runtime| {
                runtime.build_enabled
                    && runtime
                        .compute_apis
                        .iter()
                        .any(|api| api.to_ascii_lowercase().contains("cuda"))
            })
        }) {
            device_choices.push(DevicePreference::Cuda { device_index: 0 });
        }
        div()
            .id("settings-workspace")
            .size_full()
            .flex()
            .flex_col()
            .gap(px(14.))
            .p(px(SPACE_PAGE))
            .overflow_y_scroll()
            .child(
                div()
                    .text_size(px(TYPE_SECTION))
                    .font_weight(FontWeight::BOLD)
                    .child("Settings and diagnostics"),
            )
            .child(
                div()
                    .text_color(rgb(c.muted))
                    .child("Project overrides are loaded from this project. Select a profile to preview the configuration for the next run."),
            )
            .child(
                div()
                    .p(px(14.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("Profile preview"))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .flex_wrap()
                            .gap(px(8.))
                            .mt(px(8.))
                            .children(self.profiles.iter().map(|profile| {
                                let name = profile.name.clone();
                                let key_name = name.clone();
                                let active = self.selected_profile.as_deref() == Some(profile.name.as_str());
                                let project_path = project_path.clone();
                                let key_project_path = project_path.clone();
                                div()
                                    .id(format!("settings-profile-{}", profile.name))
                                    .px(px(10.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(if active { c.blue } else { c.line }))
                                    .bg(rgb(if active { c.selected } else { c.white }))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(format!("Preview {} profile", profile.name))
                                    .on_click(cx.listener(move |this, _, _, cx| this.toggle_profile_preview(&project_path, &name, cx)))
                                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.toggle_profile_preview(&key_project_path, &key_name, cx);
                                        }
                                    }))
                                    .child(profile.name.clone())
                            }))
                            .child({
                                let key_project_path = project_path.clone();
                                div()
                                    .id("settings-profile-default")
                                    .px(px(10.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(if self.selected_profile.is_none() { c.blue } else { c.line }))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label("Show project defaults and enable editing")
                                    .on_click(cx.listener(move |this, _, _, cx| this.show_project_defaults(&project_path, cx)))
                                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.show_project_defaults(&key_project_path, cx);
                                        }
                                    }))
                                    .child("Project defaults")
                            }),
                    ),
            )
            .child(
                div()
                    .p(px(14.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("Effective configuration"))
                    .child(div().mt(px(6.)).child(format!("Profile: {profile_name}")))
                    .when_some(global_defaults, |this, global| {
                        this.child(div().mt(px(3.)).text_color(rgb(c.muted)).child(format!(
                            "Global defaults: model {} · device {:?} · chunk target {:.0}s · parallel {}",
                            global.model.model_id.as_deref().unwrap_or("automatic"),
                            global.model.device,
                            global.chunking.target_seconds,
                            global.chunking.parallel_chunks
                        )))
                    })
                    .child(div().mt(px(3.)).child(format!("Model: {model_name} · Runtime: {:?} · Device: {device_name}", config.model.runtime)))
                    .child(div().mt(px(3.)).child(format!("Quantization: {} · Precision: {:?} · VRAM budget: {}", config.model.quantization.as_deref().unwrap_or("automatic"), config.model.dtype, config.model.max_vram_gb.map(|budget| format!("{budget:.1} GB")).unwrap_or_else(|| "automatic".to_owned()))))
                    .child(div().mt(px(3.)).child(format!("Batch {} · Beam {} · Word timestamps {} · VAD filter {}", config.model.batch_size, config.model.beam_size, config.model.word_timestamps, config.model.vad_filter)))
                    .child(div().mt(px(6.)).text_color(rgb(c.muted)).child(settings_support_preview(config.model.runtime, selected_adapter, word_timing_support)))
                    .child(div().mt(px(3.)).child(format!("Chunk target {:.0}s · max {:.0}s · parallel {} · VAD {:?}", config.chunking.target_seconds, config.chunking.max_seconds, config.chunking.parallel_chunks, config.chunking.vad_backend)))
                    .child(div().mt(px(3.)).child(format!("Denoise {} · method {:?} · loudness {:?}", config.denoise.enabled, config.denoise.method, config.denoise.loudness)))
                    .child(div().mt(px(3.)).child(format!("Persian normalization {} · digits {} · half-space {} · cache {}", config.postprocess.persian_normalize, config.postprocess.persian_digits, config.postprocess.fix_half_space, config.use_cache)))
                    .when_some(self.project_config.as_ref(), |this, project_config| {
                        let persian = project_config.postprocess.persian_normalize;
                        let word_timestamps = project_config.model.word_timestamps;
                        let chunk_target = project_config.chunking.target_seconds;
                        let parallel = project_config.chunking.parallel_chunks;
                        let selected_device = format!("{:?}", project_config.model.device);
                        let device_choices = device_choices.clone();
                        this.child(div().mt(px(12.)).font_weight(FontWeight::SEMIBOLD).child("Project overrides · saved immediately"))
                            .when(editing_enabled, |this| {
                                let key_device_choices = device_choices.clone();
                                this.child(
                                    div()
                                        .flex()
                                        .flex_row()
                                        .flex_wrap()
                                        .gap(px(7.))
                                        .mt(px(7.))
                                        .child(
                                            div()
                                                .id("setting-persian-normalization-toggle")
                                                .px(px(9.))
                                                .py(px(6.))
                                                .border_1()
                                                .border_color(rgb(c.line))
                                                .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Persian normalization")
                                                .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::PersianNormalization, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::PersianNormalization, cx);
                                                }
                                            }))
                                            .child(format!("Persian normalization: {}", if persian { "On" } else { "Off" })),
                                        )
                                        .child(
                                            div()
                                                .id("setting-word-timestamps-toggle")
                                                .px(px(9.))
                                                .py(px(6.))
                                                .border_1()
                                                .border_color(rgb(c.line))
                                                .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Word timestamps")
                                                .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::WordTimestamps, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::WordTimestamps, cx);
                                                }
                                            }))
                                            .child(format!("Word timestamps: {}", if word_timestamps { "On" } else { "Off" })),
                                        )
                                        .child(
                                            div()
                                                .id("setting-chunk-target-cycle")
                                                .px(px(9.))
                                                .py(px(6.))
                                                .border_1()
                                                .border_color(rgb(c.line))
                                                .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Chunk target")
                                                .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::ChunkTarget, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::ChunkTarget, cx);
                                                }
                                            }))
                                            .child(format!("Chunk target: {:.0}s", chunk_target)),
                                        )
                                        .child(
                                            div()
                                                .id("setting-parallelism-cycle")
                                                .px(px(9.))
                                                .py(px(6.))
                                                .border_1()
                                                .border_color(rgb(c.line))
                                                .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Parallel chunks")
                                                .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::Parallelism, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::Parallelism, cx);
                                                }
                                            }))
                                            .child(format!("Parallel chunks: {parallel}")),
                                        )
                                        .child(
                                            div()
                                                .id("setting-device-cycle")
                                                .px(px(9.))
                                                .py(px(6.))
                                                .border_1()
                                                .border_color(rgb(c.line))
                                                .cursor_pointer()
                                                .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                                .aria_label("Device preference")
                                                .on_click(cx.listener(move |this, _, _, cx| this.activate_device_setting(&device_choices, cx)))
                                                .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                                    if is_activation_key(&event.keystroke.key) {
                                                        this.activate_device_setting(&key_device_choices, cx);
                                                    }
                                                }))
                                                .child(format!("Device: {selected_device}")),
                                        ),
                                )
                            })
                            .when(!editing_enabled, |this| {
                                this.child(div().mt(px(5.)).text_color(rgb(c.muted)).child("Select Project defaults to edit saved overrides; named profiles stay as previews."))
                            })
                    }),
            )
            .when_some(self.project_config.as_ref(), |this, project_config| {
                let denoise_enabled = project_config.denoise.enabled;
                let denoise_method = project_config.denoise.method;
                let denoise_strength = project_config.denoise.noise_reduction_strength;
                let loudness = project_config.denoise.loudness;
                let vad_backend = project_config.chunking.vad_backend;
                let language = project_config.model.language.clone();
                let task = project_config.model.task;
                this.child(
                    div()
                        .p(px(14.))
                        .bg(rgb(c.white))
                        .border_1()
                        .border_color(rgb(c.line))
                        .child(div().font_weight(FontWeight::SEMIBOLD).child("Audio preparation"))
                        .child(div().mt(px(4.)).text_color(rgb(c.muted)).child("These project overrides apply to the next run. Prepared source audio remains unchanged."))
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .flex_wrap()
                                .gap(px(7.))
                                .mt(px(8.))
                                .when(editing_enabled, |this| {
                                    this.child(
                                        div()
                                            .id("setting-denoise-method")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Denoise")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::Denoise, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::Denoise, cx);
                                                }
                                            }))
                                            .child(format!("Denoise: {} · {:?}", if denoise_enabled { "On" } else { "Off" }, denoise_method)),
                                    )
                                    .child(
                                        div()
                                            .id("setting-denoise-strength")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Noise reduction")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::DenoiseStrength, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::DenoiseStrength, cx);
                                                }
                                            }))
                                            .child(format!("Noise reduction: {:.0}%", denoise_strength * 100.)),
                                    )
                                    .child(
                                        div()
                                            .id("setting-loudness")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Loudness")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::Loudness, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::Loudness, cx);
                                                }
                                            }))
                                            .child(format!("Loudness: {loudness:?}")),
                                    )
                                    .child(
                                        div()
                                            .id("setting-vad-backend")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Chunk speech detection")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::VadBackend, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::VadBackend, cx);
                                                }
                                            }))
                                            .child(format!("Chunk speech detection: {vad_backend:?}")),
                                    )
                                })
                                .when(!editing_enabled, |this| {
                                    this.child(div().text_color(rgb(c.muted)).child("Select Project defaults to edit these values."))
                                }),
                        ),
                )
                .child(
                    div()
                        .p(px(14.))
                        .bg(rgb(c.white))
                        .border_1()
                        .border_color(rgb(c.line))
                        .child(div().font_weight(FontWeight::SEMIBOLD).child("Language and transcript processing"))
                        .child(div().mt(px(4.)).text_color(rgb(c.muted)).child("Language hints guide recognition; Persian cleanup stays explicit and reversible."))
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .flex_wrap()
                                .gap(px(7.))
                                .mt(px(8.))
                                .when(editing_enabled, |this| {
                                    this.child(
                                        div()
                                            .id("setting-language-hint")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Language hint")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::Language, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::Language, cx);
                                                }
                                            }))
                                            .child(format!("Language hint: {}", language.as_deref().unwrap_or("Automatic"))),
                                    )
                                    .child(
                                        div()
                                            .id("setting-task")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Task")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::Task, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::Task, cx);
                                                }
                                            }))
                                            .child(format!("Task: {task:?}")),
                                    )
                                    .child(
                                        div()
                                            .id("setting-filler-removal")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Remove fillers")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::Fillers, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::Fillers, cx);
                                                }
                                            }))
                                            .child(format!("Remove fillers: {}", if project_config.postprocess.remove_fillers { "On" } else { "Off" })),
                                    )
                                    .child(
                                        div()
                                            .id("setting-repeat-collapse")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Collapse repeats")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::Repeats, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::Repeats, cx);
                                                }
                                            }))
                                            .child(format!("Collapse repeats: {}", if project_config.postprocess.collapse_repeats { "On" } else { "Off" })),
                                    )
                                    .child(
                                        div()
                                            .id("setting-persian-digits")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Persian digits")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::PersianDigits, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::PersianDigits, cx);
                                                }
                                            }))
                                            .child(format!("Persian digits: {}", if project_config.postprocess.persian_digits { "On" } else { "Off" })),
                                    )
                                    .child(
                                        div()
                                            .id("setting-half-space")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Persian half-space")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::HalfSpace, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::HalfSpace, cx);
                                                }
                                            }))
                                            .child(format!("Persian half-space: {}", if project_config.postprocess.fix_half_space { "On" } else { "Off" })),
                                    )
                                })
                                .when(!editing_enabled, |this| {
                                    this.child(div().text_color(rgb(c.muted)).child("Select Project defaults to edit these values."))
                                }),
                        ),
                )
            })
            .child(
                div()
                    .p(px(14.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("Remote ASR endpoint"))
                    .child(
                        div()
                            .mt(px(4.))
                            .text_color(rgb(c.muted))
                            .child("Connect to an OpenAI-compatible audio transcription server. The API key stays in the named environment variable."),
                    )
                    .when(editing_enabled, |this| {
                        this.child(div().mt(px(10.)).mb(px(4.)).child("Base URL"))
                            .child(Input::new(&self.http_base_url_input))
                            .child(div().mt(px(8.)).mb(px(4.)).child("Server model name"))
                            .child(Input::new(&self.http_model_input))
                            .child(div().mt(px(8.)).mb(px(4.)).child("API key environment variable (optional)"))
                            .child(Input::new(&self.http_api_key_env_input))
                            .child(
                                div()
                                    .id("toggle-http-response-format")
                                    .mt(px(8.))
                                    .px(px(9.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(format!(
                                        "Switch remote ASR response format; current format is {:?}",
                                        self.http_response_format
                                    ))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.toggle_http_response_format(cx)
                                    }))
                                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.toggle_http_response_format(cx);
                                        }
                                    }))
                                    .child(match self.http_response_format {
                                        ResponseFormat::Json => {
                                            "Response: JSON · use for text-only ASR models"
                                        }
                                        ResponseFormat::VerboseJson => {
                                            "Response: Verbose JSON · request timestamps when supported"
                                        }
                                    }),
                            )
                            .child(
                                div()
                                    .id("discover-remote-asr-models")
                                    .mt(px(9.))
                                    .px(px(10.))
                                    .py(px(7.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label("Check the remote ASR server and discover model names")
                                    .on_click(cx.listener(|this, _, _, cx| this.discover_remote_asr_models(cx)))
                                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.discover_remote_asr_models(cx);
                                        }
                                    }))
                                    .child(if self.remote_model_discovery_active {
                                        "Checking server…"
                                    } else {
                                        "Check server and discover models"
                                    }),
                            )
                            .when(self.remote_model_discovery_status.is_some(), |this| {
                                this.child(
                                    div()
                                        .mt(px(6.))
                                        .text_color(rgb(c.muted))
                                        .child(self.remote_model_discovery_status.clone().unwrap_or_default()),
                                )
                            })
                            .when(!self.remote_models.is_empty(), |this| {
                                this.child(
                                    div()
                                        .flex()
                                        .flex_row()
                                        .flex_wrap()
                                        .gap(px(6.))
                                        .mt(px(6.))
                                        .children(self.remote_models.iter().map(|model| {
                                            let click_model_id = model.clone();
                                            let key_model_id = model.clone();
                                            let button_id = format!("remote-asr-model-{model}");
                                            div()
                                                .id(SharedString::from(button_id))
                                                .px(px(8.))
                                                .py(px(5.))
                                                .border_1()
                                                .border_color(rgb(c.line))
                                                .cursor_pointer()
                                                .focusable()
                                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                                .aria_label(format!("Use remote model {model}"))
                                                .on_click(cx.listener(move |this, _, window, cx| {
                                                    this.http_model_input.update(cx, |state, cx| {
                                                        state.set_value(click_model_id.clone(), window, cx)
                                                    });
                                                    cx.notify();
                                                }))
                                                .on_key_down(cx.listener(move |this, event: &KeyDownEvent, window, cx| {
                                                    if is_activation_key(&event.keystroke.key) {
                                                        this.http_model_input.update(cx, |state, cx| {
                                                            state.set_value(key_model_id.clone(), window, cx)
                                                        });
                                                        cx.notify();
                                                    }
                                                }))
                                                .child(model.clone())
                                        })),
                                )
                            })
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .flex_wrap()
                                    .gap(px(8.))
                                    .mt(px(10.))
                                    .child(
                                        div()
                                            .id("save-remote-asr-settings")
                                            .px(px(10.))
                                            .py(px(7.))
                                            .bg(rgb(c.blue))
                                            .hover(|style| style.bg(rgb(c.blue_hover)))
                                            .text_color(rgb(c.on_accent))
                                            .cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Save remote ASR settings")
                                            .on_click(cx.listener(|this, _, _, cx| this.save_remote_asr_settings(false, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.save_remote_asr_settings(false, cx);
                                                }
                                            }))
                                            .child("Save remote settings"),
                                    )
                                    .child(
                                        div()
                                            .id("save-and-run-remote-asr")
                                            .px(px(10.))
                                            .py(px(7.))
                                            .border_1()
                                            .border_color(rgb(c.blue))
                                            .cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Save remote settings and start a run")
                                            .on_click(cx.listener(|this, _, _, cx| this.save_remote_asr_settings(true, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.save_remote_asr_settings(true, cx);
                                                }
                                            }))
                                            .child("Save and run"),
                                    )
                                    .child(
                                        div()
                                            .id("use-local-asr-runtime")
                                            .px(px(10.))
                                            .py(px(7.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Use a local ASR runtime")
                                            .on_click(cx.listener(|this, _, _, cx| this.use_local_asr_runtime(cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.use_local_asr_runtime(cx);
                                                }
                                            }))
                                            .child("Use local runtime"),
                                    ),
                            )
                    })
                    .when(!editing_enabled, |this| {
                        this.child(div().mt(px(8.)).text_color(rgb(c.muted)).child("Select Project defaults to change the remote endpoint."))
                    })
                    .child(div().mt(px(8.)).text_color(rgb(c.muted)).child(format!("Effective runtime: {:?} · endpoint {} · model {}", config.model.runtime, config.model.base_url, config.model.model_id.as_deref().unwrap_or("not selected")))),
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
                            .child(div().font_weight(FontWeight::SEMIBOLD).child("Machine diagnostics"))
                            .child(
                                div()
                                    .id("diagnostic-sort")
                                    .px(px(9.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(format!("Sort diagnostic devices by {}", self.diagnostic_sort.next().label()))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.diagnostic_sort = this.diagnostic_sort.next();
                                        cx.notify();
                                    }))
                                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                        if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                            this.diagnostic_sort = this.diagnostic_sort.next();
                                            cx.notify();
                                        }
                                    }))
                                    .child(format!("Sort: {}", self.diagnostic_sort.label())),
                            ),
                    )
                    .child(div().mt(px(6.)).child(format!("{} · {} · CPU inference {}", diagnostics.operating_system, diagnostics.architecture, if diagnostics.cpu_available { "available" } else { "unavailable" })))
                    .when_some(diagnostics.device_probe_error.as_ref(), |this, error| {
                        this.child(div().mt(px(4.)).text_color(rgb(c.red)).child(format!("Device probe: {error}")))
                    })
                    .when(diagnostics.devices.is_empty(), |this| {
                        this.child(div().mt(px(4.)).text_color(rgb(c.muted)).child("No GPU runtime reported a usable device."))
                    })
                    .children(devices.iter().map(|device| {
                        let memory = device.total_memory_bytes.map(|bytes| format!("{:.1} GB", bytes as f64 / 1_000_000_000.0)).unwrap_or_else(|| "memory unknown".to_owned());
                        let free_memory = device.free_memory_bytes.map(|bytes| format!("{:.1} GB free", bytes as f64 / 1_000_000_000.0)).unwrap_or_else(|| "free memory unknown".to_owned());
                        let used_memory = device.used_memory_bytes.map(|bytes| format!("{:.1} GB used", bytes as f64 / 1_000_000_000.0)).unwrap_or_else(|| "usage unknown".to_owned());
                        let remediation = device_remediation(device, self.model_catalog.as_ref());
                        div()
                            .mt(px(6.))
                            .px(px(9.))
                            .py(px(7.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .child(div().child(format!("{} · {:?} · {:?} · {} · {} · {} · {}", device.name, device.kind, device.api, memory, free_memory, used_memory, device.driver)))
                            .child(div().mt(px(3.)).text_color(rgb(c.muted)).child(remediation))
                    })),
            )
            .when_some(self.model_catalog.as_ref(), |this, catalog| {
                this.child(
                    div()
                        .p(px(14.))
                        .bg(rgb(c.white))
                        .border_1()
                        .border_color(rgb(c.line))
                        .child(div().font_weight(FontWeight::SEMIBOLD).child("Model and backend catalog"))
                        .child(div().mt(px(4.)).text_color(rgb(c.muted)).child(format!("{} model variants · runtime build capability and qualification are shown separately", catalog.variants.len())))
                        .when_some(self.model_fetch_status.as_ref(), |this, status| {
                            this.child(
                                div()
                                    .mt(px(8.))
                                    .px(px(9.))
                                    .py(px(7.))
                                    .bg(rgb(c.selected))
                                    .flex()
                                    .flex_row()
                                    .justify_between()
                                    .items_center()
                                    .child(status.clone())
                                    .when_some(self.downloaded_model.as_ref(), |this, (_, path)| {
                                        let path = path.clone();
                                        let keyboard_path = path.clone();
                                        this.child(
                                            div()
                                                .id("start-downloaded-model")
                                                .ml(px(12.))
                                                .px(px(9.))
                                                .py(px(5.))
                                                .bg(rgb(c.blue))
                                                .hover(|style| style.bg(rgb(c.blue_hover)))
                                                .active(|style| style.bg(rgb(c.blue_active)))
                                                .text_color(rgb(c.on_accent))
                                                .cursor_pointer()
                                                .focusable()
                                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                                .aria_label("Start a transcription run with the downloaded model")
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.start_run(path.clone(), None, None, cx);
                                                }))
                                                .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                                    if is_activation_key(&event.keystroke.key) {
                                                        this.start_run(keyboard_path.clone(), None, None, cx);
                                                    }
                                                }))
                                                .child("Start run with this model"),
                                        )
                                    }),
                            )
                        })
                        .children(catalog.runtimes.iter().map(|runtime| {
                            div()
                                .mt(px(5.))
                                .child(format!("{:?} · APIs {} · build {} · hardware qualified {}", runtime.adapter, runtime.compute_apis.join(", "), runtime.build_enabled, runtime.hardware_qualified))
                        }))
                        .children(catalog.variants.iter().take(48).map(|variant| {
                            let variant_id = variant.id.clone();
                            let keyboard_variant_id = variant.id.clone();
                            let selected_model_id = variant.id.clone();
                            let keyboard_model_id = variant.id.clone();
                            let selected = config.model.model_id.as_deref() == Some(&variant.id);
                            let device_compatible =
                                compatible_model_ids.iter().any(|id| id == &variant.id);
                            let runtime = catalog
                                .runtimes
                                .iter()
                                .find(|runtime| runtime.adapter == variant.adapter);
                            let runtime_state = runtime.map_or("runtime unavailable", |runtime| {
                                if runtime.build_enabled {
                                    "runtime built"
                                } else {
                                    "runtime not built"
                                }
                            });
                            let runtime_apis = runtime
                                .map(|runtime| runtime.compute_apis.join("/") )
                                .unwrap_or_else(|| "no APIs".to_owned());
                            let fit_state = model_memory_status(
                                variant,
                                &diagnostics.devices,
                                config.model.max_vram_gb,
                            );
                            div()
                                .flex()
                                .flex_row()
                                .justify_between()
                                .items_center()
                                .mt(px(5.))
                                .px(px(9.))
                                .py(px(5.))
                                .border_1()
                                .border_color(rgb(c.line))
                                .child(format!(
                                    "{} · {:?} · {:?} · {:?} · {} MB · {} ({}) · {}",
                                    variant.id,
                                    variant.adapter,
                                    variant.qualification,
                                    variant.artifact_format,
                                    variant.artifact_bytes / 1_000_000,
                                    runtime_state,
                                    runtime_apis,
                                    fit_state
                                ))
                                .child(
                                    div()
                                        .id(format!("select-model-{}", variant.id))
                                        .ml(px(10.))
                                        .px(px(9.))
                                        .py(px(5.))
                                        .border_1()
                                        .border_color(rgb(if selected { c.teal } else { c.line }))
                                        .aria_label(format!("Select {} as the project model", variant.id))
                                        .when(editing_enabled && device_compatible, |this| {
                                            this.cursor_pointer()
                                                .focusable()
                                                .focus_visible(|style| {
                                                    style.border_2().border_color(rgb(c.blue))
                                                })
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.select_project_model(&selected_model_id, cx);
                                                }))
                                                .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                                    if is_activation_key(&event.keystroke.key) {
                                                        this.select_project_model(&keyboard_model_id, cx);
                                                    }
                                                }))
                                        })
                                        .child(if selected && !device_compatible {
                                            "Selected · unavailable for device"
                                        } else if selected {
                                            "Selected"
                                        } else if !editing_enabled {
                                            "Preview only"
                                        } else if !device_compatible {
                                            "Unavailable for device"
                                        } else {
                                            "Select"
                                        }),
                                )
                                .child(
                                    div()
                                        .id(format!("fetch-model-{}", variant.id))
                                        .ml(px(10.))
                                        .px(px(9.))
                                        .py(px(5.))
                                        .border_1()
                                        .border_color(rgb(c.blue))
                                        .when(self.model_fetch_active, |this| this.text_color(rgb(c.muted)))
                                        .aria_label(format!("Download model {}", variant.id))
                                        .when(device_compatible && runtime.is_some_and(|runtime| runtime.build_enabled), |this| {
                                            this.cursor_pointer()
                                                .focusable()
                                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.fetch_model(variant_id.clone(), cx);
                                                }))
                                                .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                                    if is_activation_key(&event.keystroke.key) {
                                                        this.fetch_model(keyboard_variant_id.clone(), cx);
                                                    }
                                                }))
                                        })
                                        .child(if self.model_fetch_active {
                                            "Busy"
                                        } else if device_compatible && runtime.is_some_and(|runtime| runtime.build_enabled) {
                                            "Download"
                                        } else {
                                            "Unavailable"
                                        }),
                                )
                        })),
                )
            })
            .into_any_element()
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
                        "COMMAND PALETTE · {} · Ctrl/⌘ P to close",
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

    fn runs_page(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        let Some(project_path) = self.selected.as_ref() else {
            return self
                .placeholder_page(c, "Run center", "Choose a project to inspect its runs.")
                .into_any_element();
        };
        let project_path = project_path.clone();
        let filtered_runs: Vec<_> = self
            .runs
            .iter()
            .filter(|run| self.run_filter.matches(&run.state))
            .collect();
        let resumable_run = self
            .runs
            .iter()
            .find(|run| matches!(run.state.as_str(), "failed" | "paused" | "cancelled"))
            .map(|run| {
                (
                    run.id.as_str().to_owned(),
                    run.state.clone(),
                    run.chunks_failed,
                    run.engine_id.clone(),
                )
            });
        let active_run = self
            .runs
            .iter()
            .find(|run| run.state == "running")
            .map(|run| {
                (
                    run.state.clone(),
                    run.chunks_done,
                    run.chunks_total,
                    run.chunks_failed,
                )
            });
        let run_comparison = self
            .run_compare_id
            .as_ref()
            .and_then(|id| self.runs.iter().find(|run| run.id.as_str() == id))
            .zip(self.selected_run.as_ref().map(|detail| &detail.run))
            .filter(|(baseline, current)| baseline.id != current.id)
            .map(|(baseline, current)| (baseline.clone(), current.clone()));
        div()
            .id("runs-scroll")
            .size_full()
            .flex()
            .flex_col()
            .gap(px(12.))
            .p(px(SPACE_PAGE))
            .overflow_y_scroll()
            .child(
                div()
                    .text_size(px(TYPE_SECTION))
                    .font_weight(FontWeight::BOLD)
                    .child("Run center"),
            )
            .child(
                div()
                    .text_color(rgb(c.muted))
                    .child("Persisted run history · select a run to inspect its chunk diagnostics"),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .id("start-run-action")
                            .px(px(12.))
                            .py(px(8.))
                            .bg(rgb(if self.run_active { c.line } else { c.blue }))
                            .text_color(rgb(c.on_accent))
                            .aria_label(if self.run_active {
                                "A transcription run is already active"
                            } else if self
                                .effective_config
                                .as_ref()
                                .is_some_and(|config| config.model.runtime == Runtime::Http)
                            {
                                "Start a remote transcription run with the configured server model"
                            } else {
                                "Start a transcription run and choose a model"
                            })
                            .when(!self.run_active, |this| {
                                this.cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.pick_model_and_start_run(None, None, cx)
                                    }))
                                    .on_key_down(cx.listener(
                                        |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.pick_model_and_start_run(None, None, cx);
                                            }
                                        },
                                    ))
                            })
                            .child(if self.run_active {
                                "Run active"
                            } else if self
                                .effective_config
                                .as_ref()
                                .is_some_and(|config| config.model.runtime == Runtime::Http)
                            {
                                "Start remote run"
                            } else {
                                "Start run · choose model"
                            }),
                    )
                    .when(self.run_active, |this| {
                        this.child(
                            div()
                                .id("pause-run-action")
                                .px(px(10.))
                                .py(px(8.))
                                .border_1()
                                .border_color(rgb(c.line))
                                .cursor_pointer()
                                .focusable()
                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label("Pause the active run after its current chunk")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.pause_active_run(cx);
                                }))
                                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                    if is_activation_key(&event.keystroke.key) {
                                        this.pause_active_run(cx);
                                    }
                                }))
                                .child("Pause after chunk"),
                        )
                        .child(
                            div()
                                .id("cancel-run-action")
                                .px(px(10.))
                                .py(px(8.))
                                .border_1()
                                .border_color(rgb(c.line))
                                .cursor_pointer()
                                .focusable()
                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label(
                                    "Cancel the active run at the adapter's next checkpoint",
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.cancel_active_run(cx);
                                }))
                                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                    if is_activation_key(&event.keystroke.key) {
                                        this.cancel_active_run(cx);
                                    }
                                }))
                                .child("Cancel run"),
                        )
                    })
                    .when(self.run_active, |this| {
                        this.child(
                            div()
                                .text_color(rgb(c.muted))
                                .child("Preparing model and audio…"),
                        )
                    }),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .justify_between()
                    .items_center()
                    .child(div().text_color(rgb(c.muted)).child(format!(
                        "Showing {} of {} runs",
                        filtered_runs.len(),
                        self.runs.len()
                    )))
                    .child(
                        div()
                            .id("run-history-filter")
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable()
                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(format!(
                                "Cycle run history filter; current filter is {}",
                                self.run_filter.label()
                            ))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.run_filter = this.run_filter.next();
                                cx.notify();
                            }))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    this.run_filter = this.run_filter.next();
                                    cx.notify();
                                }
                            }))
                            .child(format!(
                                "Filter: {} · click to change",
                                self.run_filter.label()
                            )),
                    ),
            )
            .when_some(self.selected_run.as_ref(), |this, detail| {
                let run_id = detail.run.id.as_str().to_owned();
                let keyboard_run_id = run_id.clone();
                this.child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.))
                        .child(
                            div()
                                .id("set-run-comparison-baseline")
                                .px(px(9.))
                                .py(px(6.))
                                .border_1()
                                .border_color(rgb(c.line))
                                .cursor_pointer()
                                .focusable()
                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label("Use the selected run as the comparison baseline")
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.run_compare_id = Some(run_id.clone());
                                    cx.notify();
                                }))
                                .on_key_down(cx.listener(
                                    move |this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.run_compare_id = Some(keyboard_run_id.clone());
                                            cx.notify();
                                        }
                                    },
                                ))
                                .child("Use selected run as comparison baseline"),
                        )
                        .when_some(self.run_compare_id.as_ref(), |this, baseline| {
                            let short_id = &baseline[..8.min(baseline.len())];
                            this.child(
                                div()
                                    .id("clear-run-comparison-baseline")
                                    .px(px(9.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .aria_label("Clear the run comparison baseline")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.run_compare_id = None;
                                        cx.notify();
                                    }))
                                    .on_key_down(cx.listener(
                                        |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.run_compare_id = None;
                                                cx.notify();
                                            }
                                        },
                                    ))
                                    .child(format!("Clear baseline {short_id}")),
                            )
                        }),
                )
            })
            .when_some(active_run, |this, (state, done, total, failed)| {
                this.child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(10.))
                        .p(px(12.))
                        .bg(rgb(c.white))
                        .border_1()
                        .border_color(rgb(c.line))
                        .child(status_badge(&state, c))
                        .child(format!("{done} / {total} chunks · {failed} failed")),
                )
            })
            .when_some(resumable_run, |this, (run_id, state, failed, engine_id)| {
                let click_run_id = run_id.clone();
                let keyboard_run_id = run_id.clone();
                let remote = run_uses_http_asr(Runtime::Auto, engine_id.as_deref());
                let action_label = if remote && failed > 0 {
                    "Retry failed chunks · remote"
                } else if remote {
                    "Resume remote run"
                } else if failed > 0 {
                    "Retry failed chunks · choose model"
                } else {
                    "Resume · choose model"
                };
                this.child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.))
                        .child(
                            div()
                                .text_color(rgb(c.muted))
                                .child(format!("Latest resumable run: {state}")),
                        )
                        .child(
                            div()
                                .id("resume-run-action")
                                .px(px(10.))
                                .py(px(7.))
                                .border_1()
                                .border_color(rgb(c.line))
                                .cursor_pointer()
                                .focusable()
                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label(action_label)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.pick_model_and_start_run(
                                        Some(click_run_id.clone()),
                                        None,
                                        cx,
                                    )
                                }))
                                .on_key_down(cx.listener(
                                    move |this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.pick_model_and_start_run(
                                                Some(keyboard_run_id.clone()),
                                                None,
                                                cx,
                                            );
                                        }
                                    },
                                ))
                                .child(action_label),
                        ),
                )
                .child(
                    div()
                        .text_size(px(TYPE_MICRO))
                        .text_color(rgb(c.muted))
                        .child(
                            "Completed chunks are reused; failed and incomplete chunks run again.",
                        ),
                )
            })
            .when_some(run_comparison, |this, (baseline, current)| {
                let device_label = |run: &RunSummary| {
                    run.actual_device_json
                        .as_deref()
                        .unwrap_or("unknown")
                        .to_owned()
                };
                let revision_label = |run: &RunSummary| {
                    run.output_revision_id
                        .as_ref()
                        .map_or_else(|| "none".to_owned(), |id| id.as_str().to_owned())
                };
                let fields = [
                    (
                        "Model",
                        baseline.model_id.as_deref().unwrap_or("unknown").to_owned(),
                        current.model_id.as_deref().unwrap_or("unknown").to_owned(),
                    ),
                    (
                        "Artifact SHA-256",
                        artifact_digest_summary(baseline.model_artifact_digest.as_deref()),
                        artifact_digest_summary(current.model_artifact_digest.as_deref()),
                    ),
                    (
                        "Profile",
                        baseline.profile.as_deref().unwrap_or("custom").to_owned(),
                        current.profile.as_deref().unwrap_or("custom").to_owned(),
                    ),
                    (
                        "Engine",
                        baseline
                            .engine_id
                            .as_deref()
                            .unwrap_or("unknown")
                            .to_owned(),
                        current.engine_id.as_deref().unwrap_or("unknown").to_owned(),
                    ),
                    ("Device", device_label(&baseline), device_label(&current)),
                    (
                        "Elapsed",
                        baseline
                            .elapsed_ms
                            .map_or_else(|| "—".to_owned(), format_millis),
                        current
                            .elapsed_ms
                            .map_or_else(|| "—".to_owned(), format_millis),
                    ),
                    (
                        "Range",
                        format_run_range(baseline.range_ms),
                        format_run_range(current.range_ms),
                    ),
                    (
                        "Cache reused",
                        baseline.cache_reused.to_string(),
                        current.cache_reused.to_string(),
                    ),
                    (
                        "Failed chunks",
                        baseline.chunks_failed.to_string(),
                        current.chunks_failed.to_string(),
                    ),
                    (
                        "Output revision",
                        revision_label(&baseline),
                        revision_label(&current),
                    ),
                ];
                let baseline_short = &baseline.id.as_str()[..8.min(baseline.id.as_str().len())];
                let current_short = &current.id.as_str()[..8.min(current.id.as_str().len())];
                this.child(
                    div()
                        .id("run-comparison")
                        .p(px(12.))
                        .bg(rgb(c.white))
                        .border_1()
                        .border_color(rgb(c.blue))
                        .child(format!(
                            "Run comparison · {baseline_short} → {current_short}"
                        ))
                        .children(fields.into_iter().map(|(label, baseline, current)| {
                            div()
                                .mt(px(5.))
                                .flex()
                                .flex_row()
                                .justify_between()
                                .gap(px(12.))
                                .child(label)
                                .child(format!("{baseline}   →   {current}"))
                        })),
                )
            })
            .when(self.runs.is_empty(), |this| {
                this.child(
                    div()
                        .text_color(rgb(c.muted))
                        .child("No transcription runs have been recorded for this project."),
                )
            })
            .when(!self.runs.is_empty() && filtered_runs.is_empty(), |this| {
                this.child(
                    div()
                        .p(px(14.))
                        .text_color(rgb(c.muted))
                        .child("No runs match the selected state filter."),
                )
            })
            .children(filtered_runs.into_iter().map(|run| {
                let project_path = project_path.clone();
                let run_id = run.id.as_str().to_owned();
                let keyboard_project_path = project_path.clone();
                let keyboard_run_id = run_id.clone();
                let active = self
                    .selected_run
                    .as_ref()
                    .is_some_and(|detail| detail.run.id == run.id);
                let model = run.model_id.as_deref().unwrap_or("model not recorded");
                let profile = run.profile.as_deref().unwrap_or("custom profile");
                let elapsed = run
                    .elapsed_ms
                    .map_or_else(|| "in progress".to_owned(), format_millis);
                let range = format_run_range(run.range_ms);
                div()
                    .id(format!("run-{}", run.id.as_str()))
                    .w_full()
                    .p(px(14.))
                    .border_1()
                    .border_color(rgb(if active { c.blue } else { c.line }))
                    .bg(rgb(c.white))
                    .cursor_pointer()
                    .focusable()
                    .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                    .aria_label(format!("Inspect run {} · {}", run.id.as_str(), run.state))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.inspect_run(&project_path, &run_id, cx);
                    }))
                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                        if is_activation_key(&event.keystroke.key) {
                            this.inspect_run(&keyboard_project_path, &keyboard_run_id, cx);
                        }
                    }))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .justify_between()
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(format!("{} · {}", model, profile)),
                            )
                            .child(status_badge(&run.state, c)),
                    )
                    .child(div().mt(px(6.)).text_color(rgb(c.muted)).child(format!(
                        "{} / {} chunks · {} failed · {} reused · {} elapsed",
                        run.chunks_done,
                        run.chunks_total,
                        run.chunks_failed,
                        run.cache_reused,
                        elapsed
                    )))
                    .child(div().mt(px(4.)).text_color(rgb(c.muted)).child(range))
                    .child(div().mt(px(4.)).text_color(rgb(c.muted)).child(
                        artifact_digest_summary(run.model_artifact_digest.as_deref()),
                    ))
                    .child(div().mt(px(4.)).text_color(rgb(c.muted)).child(
                        engine_settings_summary(run.engine_capabilities_json.as_deref()),
                    ))
            }))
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
            let chunks =
                detail.chunks.iter().take(60).map(|chunk| {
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
                                .child(chunk.realtime_factor.map_or_else(
                                    || "—".to_owned(),
                                    |factor| format!("{factor:.2}×"),
                                )),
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

    fn render_status(&self, c: Palette) -> impl IntoElement {
        div()
            .h(px(FOOTER_HEIGHT))
            .flex()
            .items_center()
            .px(px(10.))
            .bg(rgb(if self.error.is_some() {
                c.error_bg
            } else {
                c.chrome
            }))
            .text_size(px(TYPE_MICRO))
            .child(if let Some(error) = &self.error {
                div().text_color(rgb(c.red)).child(error.clone())
            } else {
                div()
                    .text_color(rgb(c.muted))
                    .child("Ready · local project workspace")
            })
    }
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
    format!(
        "Runtime controls: {} · Not exposed: {}",
        if supported.is_empty() {
            "none".to_owned()
        } else {
            supported.join(", ")
        },
        unsupported.join(", ")
    )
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
        None => "Choose a catalog model to preview adapter controls. Exact model-level support is recorded when a run loads the model.".to_owned(),
    }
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

const MODEL_MEMORY_RESERVE_BYTES: u64 = 1_000_000_000;

fn model_memory_status(
    variant: &ModelVariant,
    devices: &[ComputeDevice],
    budget_gb: Option<f32>,
) -> String {
    let Some(measurement) = variant.memory_measurements.first() else {
        return budget_gb.map_or_else(
            || "VRAM fit unmeasured".to_owned(),
            |budget| format!("VRAM fit unmeasured · {:.1} GB budget", budget),
        );
    };
    let peak_gb = measurement.measured_peak_vram_bytes as f64 / 1_000_000_000.0;
    let budget_status = budget_gb.map(|budget| {
        let required_gb = peak_gb + MODEL_MEMORY_RESERVE_BYTES as f64 / 1_000_000_000.0;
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
        "{peak_gb:.2} GB sampled peak · {} {} · {fit_status}{budget_status}",
        measurement.device_name, measurement.compute_api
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

fn saved_run_backend(engine_id: Option<&str>) -> Option<AsrBackend> {
    match engine_id {
        Some("whisper.cpp") => Some(AsrBackend::WhisperCpp),
        Some("wavo") => Some(AsrBackend::Wavo),
        Some("transcribe.cpp") => Some(AsrBackend::TranscribeCpp),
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

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{TestAppContext, VisualTestContext};
    use lecturetron_domain::DeviceKind;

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
        assert_eq!(
            visual
                .debug_bounds("workspace-inspector")
                .expect("inspector is visible above the compact breakpoint")
                .size
                .width
                .as_f32(),
            244.0
        );

        visual.simulate_resize(size(px(1440.), px(900.)));
        visual.run_until_parked();
        assert_eq!(
            visual
                .debug_bounds("workspace-inspector")
                .expect("wide inspector remains visible")
                .size
                .width
                .as_f32(),
            284.0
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
        assert!(status.contains("2.62 GB sampled peak"));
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
                .contains("current device fit unknown")
        );
        assert!(
            model_memory_status(&variant, &[], Some(3.0))
                .contains("over 3.0 GB budget incl. 1.0 GB reserve")
        );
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
        let capabilities = r#"{"compute_apis":[],"language":{"multilingual":true,"detection":true,"language_tags":[]},"timing":"word","max_window_seconds":null,"hotwords":true,"streaming":false,"settings":["temperature"]}"#;
        let summary = engine_settings_summary(Some(capabilities));

        assert!(summary.contains("Runtime controls: temperature"));
        assert!(summary.contains("Not exposed: fallback temperatures"));
        assert!(summary.contains("batch size"));
        assert_eq!(
            engine_settings_summary(None),
            "Runtime setting support was not recorded for this run."
        );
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
    fn waveform_keyboard_seeking_stays_inside_audio_duration() {
        assert_eq!(audio_seek_target("arrowleft", 2.0, 90.0), Some(0.0));
        assert_eq!(audio_seek_target("arrowright", 88.0, 90.0), Some(90.0));
        assert_eq!(audio_seek_target("home", 42.0, 90.0), Some(0.0));
        assert_eq!(audio_seek_target("end", 42.0, 90.0), Some(90.0));
        assert_eq!(audio_seek_target("tab", 42.0, 90.0), None);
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
}
