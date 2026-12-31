//! Revision-aware transcript rendering and atomic local export jobs.

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use docx_rs::{Docx, Paragraph, ParagraphProperty, Run};
use lecturetron_config::ExportSettings;
use lecturetron_domain::{ExportId, RevisionId, Segment};
use lecturetron_project::{ExportSummary, ProjectError, ProjectStore, RevisionSnapshot};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::{WorkspaceEventKind, publish_workspace_event};

/// Transcript formats supported by the local export service.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    Text,
    Srt,
    Vtt,
    Json,
    Markdown,
    Docx,
}

impl ExportFormat {
    fn extension(self) -> &'static str {
        match self {
            Self::Text => "txt",
            Self::Srt => "srt",
            Self::Vtt => "vtt",
            Self::Json => "json",
            Self::Markdown => "md",
            Self::Docx => "docx",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Text => "txt",
            Self::Srt => "srt",
            Self::Vtt => "vtt",
            Self::Json => "json",
            Self::Markdown => "markdown",
            Self::Docx => "docx",
        }
    }
}

/// Inputs for one revision and optional absolute-time range export.
pub struct ExportRequest<'a> {
    pub project_path: &'a Path,
    pub revision_id: &'a str,
    pub output_dir: &'a Path,
    pub formats: &'a [ExportFormat],
    pub range_ms: Option<(i64, i64)>,
    pub captions: ExportSettings,
}

/// Result of writing and recording an export job.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ExportExecutionSummary {
    pub export: ExportSummary,
    pub files: Vec<PathBuf>,
    pub segment_count: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct ExportJournal {
    export_id: String,
    files: Vec<String>,
    staging_files: Vec<String>,
}

fn active_exports() -> &'static Mutex<HashSet<String>> {
    static ACTIVE: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    ACTIVE.get_or_init(|| Mutex::new(HashSet::new()))
}

struct ActiveExportGuard(String);

impl ActiveExportGuard {
    fn new(export_id: &str) -> Self {
        if let Ok(mut active) = active_exports().lock() {
            active.insert(export_id.to_owned());
        }
        Self(export_id.to_owned())
    }
}

impl Drop for ActiveExportGuard {
    fn drop(&mut self) {
        if let Ok(mut active) = active_exports().lock() {
            active.remove(&self.0);
        }
    }
}

fn is_export_active(export_id: &str) -> bool {
    active_exports()
        .lock()
        .map(|active| active.contains(export_id))
        .unwrap_or(false)
}

fn export_journal_path(output_dir: &Path, export_id: &str) -> PathBuf {
    output_dir.join(format!(".lecturetron-export-{export_id}.json"))
}

fn export_prefix(export_id: &str) -> &str {
    export_id.get(..8).unwrap_or(export_id)
}

/// Export service errors.
#[derive(Debug, Error)]
pub enum ExportError {
    #[error("at least one export format is required")]
    EmptyFormats,
    #[error("export formats cannot be repeated")]
    DuplicateFormats,
    #[error("export range is invalid")]
    InvalidRange,
    #[error("caption layout settings are outside their supported range")]
    InvalidCaptionSettings,
    #[error("revision identifier cannot be empty")]
    EmptyRevisionId,
    #[error("export identifier cannot be empty")]
    EmptyExportId,
    #[error("export {0} was not found in this project")]
    ExportNotFound(String),
    #[error("stored export contains an unsupported format: {0}")]
    UnsupportedStoredFormat(String),
    #[error("export serialization failed: {0}")]
    Serialization(String),
    #[error(transparent)]
    Project(#[from] ProjectError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Exports selected transcript revisions without modifying their stored records.
pub fn export_revision(request: ExportRequest<'_>) -> Result<ExportExecutionSummary, ExportError> {
    let revision_ids = vec![request.revision_id.to_owned()];
    export_revisions(request, &revision_ids)
}

/// Exports several source-specific revisions as one ordered aggregate transcript.
pub fn export_revisions(
    request: ExportRequest<'_>,
    revision_ids: &[String],
) -> Result<ExportExecutionSummary, ExportError> {
    if request.formats.is_empty() {
        return Err(ExportError::EmptyFormats);
    }
    for (index, format) in request.formats.iter().enumerate() {
        if request.formats[..index].contains(format) {
            return Err(ExportError::DuplicateFormats);
        }
    }
    if request
        .range_ms
        .is_some_and(|(start, end)| start < 0 || end < start)
    {
        return Err(ExportError::InvalidRange);
    }
    if !(10..=200).contains(&request.captions.max_chars_per_line)
        || !(1..=8).contains(&request.captions.max_lines_per_caption)
        || !request.captions.min_caption_duration_seconds.is_finite()
        || request.captions.min_caption_duration_seconds <= 0.0
        || !request.captions.gap_seconds.is_finite()
        || request.captions.gap_seconds < 0.0
    {
        return Err(ExportError::InvalidCaptionSettings);
    }
    if revision_ids.is_empty() {
        return Err(ExportError::EmptyRevisionId);
    }
    let revision_ids = revision_ids
        .iter()
        .map(|id| RevisionId::new(id.as_str()).ok_or(ExportError::EmptyRevisionId))
        .collect::<Result<Vec<_>, _>>()?;
    let revision_id = revision_ids[0].clone();
    let mut project = ProjectStore::open(request.project_path)?;
    let snapshot = project.revision_snapshot(&revision_id)?;
    let mut segments = Vec::new();
    let mut offset_seconds = 0.0;
    for id in &revision_ids {
        let source_snapshot = project.revision_snapshot(id)?;
        let selected: Vec<_> = source_snapshot
            .segments
            .iter()
            .filter(|segment| {
                request.range_ms.is_none_or(|(start, end)| {
                    segment.end_seconds * 1000.0 >= start as f64
                        && segment.start_seconds * 1000.0 <= end as f64
                })
            })
            .cloned()
            .collect();
        let source_end = selected
            .iter()
            .map(|segment| segment.end_seconds)
            .fold(0.0_f64, f64::max);
        for mut segment in selected {
            segment.start_seconds += offset_seconds;
            segment.end_seconds += offset_seconds;
            for word in &mut segment.words {
                word.start_seconds += offset_seconds;
                word.end_seconds += offset_seconds;
            }
            segments.push(segment);
        }
        offset_seconds += source_end;
    }
    let formats: Vec<String> = request
        .formats
        .iter()
        .map(|format| format.name().to_owned())
        .collect();
    let settings_json = serde_json::json!({
        "timebase": "absolute",
        "range_ms": request.range_ms,
        "revision_ids": revision_ids.iter().map(RevisionId::as_str).collect::<Vec<_>>(),
        "captions": &request.captions,
    })
    .to_string();
    let export_id = project.start_export(
        &revision_id,
        request.range_ms,
        &formats,
        request.output_dir,
        &settings_json,
    )?;
    let _active_export = ActiveExportGuard::new(export_id.as_str());
    let mut aggregate_snapshot = snapshot;
    aggregate_snapshot.segments = segments.clone();
    let write_result = write_formats(
        &aggregate_snapshot,
        &segments,
        request.formats,
        request.output_dir,
        export_id.as_str(),
        &request.captions,
    );
    match write_result {
        Ok(files) => {
            let stored_files: Vec<String> = files
                .iter()
                .map(|path| path.to_string_lossy().into_owned())
                .collect();
            project.finish_export(&export_id, &stored_files, None)?;
            publish_workspace_event(
                request.project_path,
                WorkspaceEventKind::Export,
                Some(export_id.as_str().to_owned()),
            );
            let export = project
                .exports()?
                .into_iter()
                .find(|entry| entry.id == export_id)
                .ok_or_else(|| {
                    ProjectError::InvalidRunData("completed export was not found".to_owned())
                })?;
            Ok(ExportExecutionSummary {
                export,
                files,
                segment_count: segments.len(),
            })
        }
        Err(error) => {
            if project
                .finish_export(&export_id, &[], Some(&error.to_string()))
                .is_ok()
            {
                publish_workspace_event(
                    request.project_path,
                    WorkspaceEventKind::Export,
                    Some(export_id.as_str().to_owned()),
                );
            }
            Err(error)
        }
    }
}

fn write_formats(
    snapshot: &RevisionSnapshot,
    segments: &[lecturetron_domain::Segment],
    formats: &[ExportFormat],
    output_dir: &Path,
    export_id: &str,
    captions: &ExportSettings,
) -> Result<Vec<PathBuf>, ExportError> {
    write_formats_with_hook(
        snapshot,
        segments,
        formats,
        output_dir,
        export_id,
        captions,
        |_index, _path| Ok(()),
    )
}

fn write_formats_with_hook<F>(
    snapshot: &RevisionSnapshot,
    segments: &[lecturetron_domain::Segment],
    formats: &[ExportFormat],
    output_dir: &Path,
    export_id: &str,
    captions: &ExportSettings,
    mut after_publish: F,
) -> Result<Vec<PathBuf>, ExportError>
where
    F: FnMut(usize, &Path) -> Result<(), ExportError>,
{
    fs::create_dir_all(output_dir)?;
    let mut files = Vec::with_capacity(formats.len());
    let mut staging_files = Vec::with_capacity(formats.len());
    let journal_path = export_journal_path(output_dir, export_id);
    let mut journal_created = false;
    let result = (|| {
        let targets: Vec<_> = formats
            .iter()
            .map(|format| {
                format!(
                    "lecturetron-{}.{}",
                    export_prefix(export_id),
                    format.extension()
                )
            })
            .collect();
        let staging: Vec<_> = formats
            .iter()
            .map(|format| format!(".{}.{}.tmp", export_prefix(export_id), format.extension()))
            .collect();
        let journal = ExportJournal {
            export_id: export_id.to_owned(),
            files: targets,
            staging_files: staging,
        };
        let mut journal_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&journal_path)?;
        journal_file.write_all(
            serde_json::to_string(&journal)
                .map_err(|failure| ExportError::Serialization(failure.to_string()))?
                .as_bytes(),
        )?;
        journal_file.sync_all()?;
        journal_created = true;
        for (index, format) in formats.iter().enumerate() {
            let file_name = format!(
                "lecturetron-{}.{}",
                export_prefix(export_id),
                format.extension()
            );
            let target = output_dir.join(file_name);
            let staging = output_dir.join(format!(
                ".{}.{}.tmp",
                export_prefix(export_id),
                format.extension()
            ));
            // `rename` replaces an existing target on Unix but fails on
            // Windows. Check explicitly so export publication has the same
            // no-overwrite behavior on every platform and recovery never
            // deletes or replaces an unrelated artifact.
            if target.exists() {
                return Err(ExportError::Io(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("export target already exists: {}", target.display()),
                )));
            }
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&staging)?;
            staging_files.push(staging.clone());
            match format {
                ExportFormat::Docx => write_docx(&mut file, snapshot, segments)?,
                _ => {
                    let content = render(*format, snapshot, segments, captions)?;
                    file.write_all(content.as_bytes())?;
                }
            }
            file.sync_all()?;
            fs::rename(&staging, &target)?;
            files.push(target);
            let published = files.last().expect("published export was just recorded");
            after_publish(index, published)?;
        }
        fs::remove_file(&journal_path)?;
        journal_created = false;
        Ok::<(), ExportError>(())
    })();
    if let Err(error) = result {
        for path in staging_files.iter().chain(&files) {
            let _ = fs::remove_file(path);
        }
        if journal_created {
            let _ = fs::remove_file(&journal_path);
        }
        return Err(error);
    }
    Ok(files)
}

/// Reads persisted export jobs through the export workflow service.
pub fn export_history(project_path: impl AsRef<Path>) -> Result<Vec<ExportSummary>, ExportError> {
    let project_path = project_path.as_ref();
    recover_interrupted_exports(project_path)?;
    Ok(ProjectStore::open(project_path)?.exports()?)
}

/// Recovers exports left pending by a process interruption.
///
/// Active exports in this process are skipped. A later process can call this
/// operation at startup or before reading export history; it removes the
/// journaled staging/final files and records a failed export instead of
/// exposing a partial result as complete.
pub fn recover_interrupted_exports(
    project_path: impl AsRef<Path>,
) -> Result<Vec<ExportSummary>, ExportError> {
    let project_path = project_path.as_ref();
    let mut project = ProjectStore::open(project_path)?;
    let pending = project
        .exports()?
        .into_iter()
        .filter(|export| export.state == "pending" && !is_export_active(export.id.as_str()))
        .collect::<Vec<_>>();
    for export in pending {
        let cleanup_error = cleanup_interrupted_export(&export);
        let error =
            cleanup_error.unwrap_or_else(|| "export interrupted before completion".to_owned());
        project.finish_export(&export.id, &[], Some(&error))?;
        publish_workspace_event(
            project_path,
            WorkspaceEventKind::Export,
            Some(export.id.as_str().to_owned()),
        );
    }
    Ok(project.exports()?)
}

fn cleanup_interrupted_export(export: &ExportSummary) -> Option<String> {
    let output_dir = PathBuf::from(&export.output_dir);
    let journal_path = export_journal_path(&output_dir, export.id.as_str());
    let mut paths = Vec::new();
    if let Ok(contents) = fs::read_to_string(&journal_path)
        && let Ok(journal) = serde_json::from_str::<ExportJournal>(&contents)
    {
        for name in journal.files.into_iter().chain(journal.staging_files) {
            if let Some(path) = journal_child_path(&output_dir, &name) {
                paths.push(path);
            }
        }
    }
    let prefix = export_prefix(export.id.as_str());
    if let Ok(entries) = fs::read_dir(&output_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            if name.starts_with(&format!("lecturetron-{prefix}."))
                || name.starts_with(&format!(".{prefix}."))
            {
                paths.push(path);
            }
        }
    }
    paths.push(journal_path);
    let mut failures = Vec::new();
    for path in paths {
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => failures.push(format!("{}: {error}", path.display())),
        }
    }
    (!failures.is_empty()).then(|| {
        format!(
            "export interrupted; cleanup failed: {}",
            failures.join("; ")
        )
    })
}

fn journal_child_path(output_dir: &Path, name: &str) -> Option<PathBuf> {
    let path = Path::new(name);
    (path.file_name().and_then(|file_name| file_name.to_str()) == Some(name) && !path.is_absolute())
        .then(|| output_dir.join(name))
}

/// Re-runs a prior export with its saved revision, range, formats, and directory.
pub fn reexport(
    project_path: impl AsRef<Path>,
    export_id: &str,
) -> Result<ExportExecutionSummary, ExportError> {
    recover_interrupted_exports(project_path.as_ref())?;
    let export_id = ExportId::new(export_id).ok_or(ExportError::EmptyExportId)?;
    let project = ProjectStore::open(project_path)?;
    let previous = project
        .exports()?
        .into_iter()
        .find(|export| export.id == export_id)
        .ok_or_else(|| ExportError::ExportNotFound(export_id.as_str().to_owned()))?;
    let formats: Vec<_> = previous
        .formats
        .iter()
        .map(|format| match format.as_str() {
            "txt" | "text" => Ok(ExportFormat::Text),
            "srt" => Ok(ExportFormat::Srt),
            "vtt" => Ok(ExportFormat::Vtt),
            "json" => Ok(ExportFormat::Json),
            "md" | "markdown" => Ok(ExportFormat::Markdown),
            "docx" => Ok(ExportFormat::Docx),
            other => Err(ExportError::UnsupportedStoredFormat(other.to_owned())),
        })
        .collect::<Result<_, _>>()?;
    let range_ms = match (previous.start_ms, previous.end_ms) {
        (None, None) => None,
        (Some(start), Some(end)) => Some((start, end)),
        _ => return Err(ExportError::InvalidRange),
    };
    let stored_settings = serde_json::from_str::<StoredExportSettings>(&previous.settings_json)
        .map_err(|failure| ExportError::Serialization(failure.to_string()))?;
    let project_path = project.path().to_path_buf();
    let output_dir = PathBuf::from(previous.output_dir);
    let request = ExportRequest {
        project_path: &project_path,
        revision_id: previous.revision_id.as_str(),
        output_dir: &output_dir,
        formats: &formats,
        range_ms,
        captions: stored_settings.captions,
    };
    if stored_settings.revision_ids.is_empty() {
        export_revision(request)
    } else {
        export_revisions(request, &stored_settings.revision_ids)
    }
}

fn render(
    format: ExportFormat,
    snapshot: &RevisionSnapshot,
    segments: &[lecturetron_domain::Segment],
    captions: &ExportSettings,
) -> Result<String, ExportError> {
    match format {
        ExportFormat::Text => Ok(segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect::<Vec<_>>()
            .join("\n")),
        ExportFormat::Srt => Ok(render_captions(segments, captions, ',')),
        ExportFormat::Vtt => {
            let mut output = String::from("WEBVTT\n\n");
            for cue in build_captions(segments, captions) {
                output.push_str(&format!(
                    "{} --> {}\n{}\n\n",
                    timestamp(cue.start_seconds, '.'),
                    timestamp(cue.end_seconds, '.'),
                    cue.text
                ));
            }
            Ok(output)
        }
        ExportFormat::Json => serde_json::to_string_pretty(&RevisionSnapshot {
            revision: snapshot.revision.clone(),
            segments: segments.to_vec(),
        })
        .map_err(|failure| ExportError::Serialization(failure.to_string())),
        ExportFormat::Markdown => {
            let mut output = format!(
                "# {}\n\n_Revision: {} · {}_\n\n| Time | Transcript |\n| --- | --- |\n",
                snapshot.revision.name, snapshot.revision.status, snapshot.revision.author_label
            );
            for segment in segments {
                let text = segment
                    .text
                    .replace('|', "\\|")
                    .replace(['\r', '\n'], "<br>");
                output.push_str(&format!(
                    "| {}–{} | {} |\n",
                    timestamp(segment.start_seconds, '.'),
                    timestamp(segment.end_seconds, '.'),
                    text
                ));
            }
            Ok(output)
        }
        ExportFormat::Docx => Err(ExportError::Serialization(
            "DOCX output must use the binary document writer".to_owned(),
        )),
    }
}

#[derive(serde::Deserialize)]
struct StoredExportSettings {
    #[serde(default)]
    captions: ExportSettings,
    #[serde(default)]
    revision_ids: Vec<String>,
}

struct CaptionCue {
    start_seconds: f64,
    end_seconds: f64,
    text: String,
}

struct CaptionWord {
    text: String,
    start_seconds: f64,
    end_seconds: f64,
}

fn render_captions(segments: &[Segment], settings: &ExportSettings, separator: char) -> String {
    build_captions(segments, settings)
        .into_iter()
        .enumerate()
        .map(|(index, cue)| {
            format!(
                "{}\n{} --> {}\n{}\n",
                index + 1,
                timestamp(cue.start_seconds, separator),
                timestamp(cue.end_seconds, separator),
                cue.text
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn build_captions(segments: &[Segment], settings: &ExportSettings) -> Vec<CaptionCue> {
    let max_chars = settings.max_chars_per_line as usize;
    let max_lines = settings.max_lines_per_caption as usize;
    let max_cue_chars = max_chars.saturating_mul(max_lines);
    let mut cues = Vec::new();
    let mut pending = Vec::<CaptionWord>::new();
    let mut pending_end = 0.0_f64;

    for segment in segments {
        for word in caption_words(segment) {
            let gap = pending
                .last()
                .map_or(0.9, |last| (word.start_seconds - last.end_seconds).max(0.0));
            if !pending.is_empty() && gap > 1.5 {
                flush_caption(&mut pending, &mut pending_end, &mut cues, settings);
            }
            pending_end = pending_end.max(word.end_seconds);
            pending.push(word);
            let length = pending
                .iter()
                .map(|item| item.text.chars().count())
                .sum::<usize>()
                + pending.len().saturating_sub(1);
            if length > max_cue_chars {
                let last = pending.pop();
                pending_end = pending.last().map_or(0.0, |item| item.end_seconds);
                flush_caption(&mut pending, &mut pending_end, &mut cues, settings);
                if let Some(last) = last {
                    pending_end = last.end_seconds;
                    pending.push(last);
                }
            }
        }
    }
    flush_caption(&mut pending, &mut pending_end, &mut cues, settings);

    let mut previous_end: Option<f64> = None;
    for cue in &mut cues {
        if let Some(end) = previous_end {
            cue.start_seconds = cue.start_seconds.max(end + settings.gap_seconds);
            cue.end_seconds = cue
                .end_seconds
                .max(cue.start_seconds + settings.min_caption_duration_seconds);
        }
        previous_end = Some(cue.end_seconds);
    }
    cues
}

fn flush_caption(
    pending: &mut Vec<CaptionWord>,
    pending_end: &mut f64,
    cues: &mut Vec<CaptionCue>,
    settings: &ExportSettings,
) {
    if pending.is_empty() {
        return;
    }
    let start_seconds = pending[0].start_seconds;
    let end_seconds = (*pending_end)
        .max(
            pending
                .last()
                .map_or(start_seconds, |word| word.end_seconds),
        )
        .max(start_seconds + settings.min_caption_duration_seconds);
    let words: Vec<_> = pending.iter().map(|word| word.text.as_str()).collect();
    let lines = wrap_caption_words(
        &words,
        settings.max_chars_per_line as usize,
        settings.max_lines_per_caption as usize,
        settings.write_both_ends,
    );
    cues.push(CaptionCue {
        start_seconds,
        end_seconds,
        text: lines.join("\n"),
    });
    pending.clear();
    *pending_end = 0.0;
}

fn caption_words(segment: &Segment) -> Vec<CaptionWord> {
    if !segment.words.is_empty() {
        return segment
            .words
            .iter()
            .filter_map(|word| {
                let text = word.text.trim();
                (!text.is_empty()).then(|| CaptionWord {
                    text: text.to_owned(),
                    start_seconds: word.start_seconds,
                    end_seconds: word.end_seconds,
                })
            })
            .collect();
    }

    let tokens: Vec<_> = segment.text.split_whitespace().collect();
    if tokens.is_empty() {
        return Vec::new();
    }
    let total_chars = tokens
        .iter()
        .map(|token| token.chars().count())
        .sum::<usize>()
        .max(1);
    let duration = (segment.end_seconds - segment.start_seconds).max(0.0);
    let mut cursor = segment.start_seconds;
    tokens
        .iter()
        .enumerate()
        .map(|(index, token)| {
            let end = if index + 1 == tokens.len() {
                segment.end_seconds
            } else {
                cursor + duration * token.chars().count() as f64 / total_chars as f64
            };
            let word = CaptionWord {
                text: (*token).to_owned(),
                start_seconds: cursor,
                end_seconds: end,
            };
            cursor = end;
            word
        })
        .collect()
}

fn wrap_caption_words(
    words: &[&str],
    max_chars: usize,
    max_lines: usize,
    both_ends: bool,
) -> Vec<String> {
    let mut lines = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    let mut length = 0;
    for word in words {
        let addition = word.chars().count() + usize::from(!current.is_empty());
        if !current.is_empty() && length + addition > max_chars && lines.len() + 1 < max_lines {
            lines.push(current.join(" "));
            current.clear();
            length = 0;
        }
        current.push(*word);
        length += addition;
    }
    if !current.is_empty() {
        let line = current.join(" ");
        lines.push(if both_ends && line.chars().count() > max_chars {
            elide_caption_line(&current, max_chars).unwrap_or(line)
        } else {
            line
        });
    }
    lines
}

fn elide_caption_line(words: &[&str], max_chars: usize) -> Option<String> {
    let budget = max_chars.saturating_sub(3) / 2;
    if budget < 2 || words.len() < 3 {
        return None;
    }
    let mut head = Vec::new();
    let mut used = 0;
    for word in words {
        let addition = word.chars().count() + usize::from(!head.is_empty());
        if used + addition > budget {
            break;
        }
        head.push(*word);
        used += addition;
    }
    let mut tail = Vec::new();
    used = 0;
    for word in words.iter().rev() {
        let addition = word.chars().count() + usize::from(!tail.is_empty());
        if used + addition > budget {
            break;
        }
        tail.insert(0, *word);
        used += addition;
    }
    (!head.is_empty() && !tail.is_empty())
        .then(|| format!("{} … {}", head.join(" "), tail.join(" ")))
}

fn write_docx<W: Write + Seek>(
    output: &mut W,
    snapshot: &RevisionSnapshot,
    segments: &[lecturetron_domain::Segment],
) -> Result<(), ExportError> {
    let mut document = Docx::new();
    document = document.add_paragraph(
        Paragraph::new().add_run(Run::new().bold().add_text(snapshot.revision.name.clone())),
    );
    document = document.add_paragraph(Paragraph::new().add_run(Run::new().italic().add_text(
        format!(
            "Revision: {} · {}",
            snapshot.revision.status, snapshot.revision.author_label
        ),
    )));
    for segment in segments {
        let times = format!(
            "{}–{}",
            timestamp(segment.start_seconds, '.'),
            timestamp(segment.end_seconds, '.')
        );
        document =
            document.add_paragraph(Paragraph::new().add_run(Run::new().italic().add_text(times)));
        let mut paragraph = Paragraph::new();
        paragraph.property = ParagraphProperty::new().bidi(segment_is_rtl(segment));
        paragraph = paragraph.add_run(Run::new().add_text(segment.text.clone()));
        document = document.add_paragraph(paragraph);
    }
    document
        .build()
        .pack(output)
        .map_err(|error| ExportError::Serialization(error.to_string()))
}

fn segment_is_rtl(segment: &lecturetron_domain::Segment) -> bool {
    if segment.language_tag.as_deref().is_some_and(|language| {
        language.starts_with("fa") || language.starts_with("ar") || language.starts_with("he")
    }) {
        return true;
    }
    segment
        .text
        .chars()
        .any(|character| matches!(character as u32, 0x0590..=0x08FF | 0xFB1D..=0xFEFC))
}

fn timestamp(seconds: f64, decimal_separator: char) -> String {
    let total_millis = (seconds * 1000.0).round().max(0.0) as u64;
    let hours = total_millis / 3_600_000;
    let minutes = (total_millis / 60_000) % 60;
    let seconds = (total_millis / 1000) % 60;
    let millis = total_millis % 1000;
    format!("{hours:02}:{minutes:02}:{seconds:02}{decimal_separator}{millis:03}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use lecturetron_domain::{Segment, SegmentId};
    use lecturetron_project::{ChunkSave, ProjectStore, RevisionSummary, RunStart};
    use std::process::Command;

    fn snapshot() -> RevisionSnapshot {
        RevisionSnapshot {
            revision: RevisionSummary {
                id: RevisionId::new("revision-1").expect("revision ID"),
                parent_revision_id: None,
                source_revision_id: None,
                source_run_id: None,
                name: "Reviewed".to_owned(),
                author_label: "test".to_owned(),
                status: "published".to_owned(),
                created_at: 1,
                published_at: Some(2),
            },
            segments: vec![Segment {
                id: SegmentId::new("segment-1").expect("segment ID"),
                start_seconds: 3.125,
                end_seconds: 4.5,
                text: "سلام lecture".to_owned(),
                language_tag: Some("fa".to_owned()),
                speaker: None,
                confidence: None,
                words: Vec::new(),
            }],
        }
    }

    fn completed_revision(
        root: &Path,
        name: &str,
    ) -> (lecturetron_project::ProjectSummary, RevisionId) {
        let project_summary =
            ProjectStore::create(root.join("projects"), name).expect("project creation");
        let mut project = ProjectStore::open(&project_summary.path).expect("project opens");
        let run_id = project
            .start_run(RunStart {
                profile: None,
                model_id: Some("fixture"),
                model_artifact_path: None,
                engine_id: Some("fake"),
                actual_device_json: None,
                effective_config_json: "{}",
                source_digest: "source",
                plan_fingerprint: "plan",
            })
            .expect("run starts");
        let segments = [segment("fixture-segment", 0.0, 1.0, "سلام")];
        project
            .save_chunk(
                &run_id,
                ChunkSave {
                    ordinal: 0,
                    start_seconds: 0.0,
                    end_seconds: 1.0,
                    segments: &segments,
                    elapsed_ms: 10,
                    error: None,
                    cache_key: "key-0",
                },
            )
            .expect("chunk persists");
        project
            .finish_run(&run_id, "complete", 10, None)
            .expect("run completes");
        let revision_id = project
            .runs()
            .expect("runs load")
            .into_iter()
            .find(|run| run.id == run_id)
            .and_then(|run| run.output_revision_id)
            .expect("engine revision exists");
        (project_summary, revision_id)
    }

    #[test]
    fn renders_persian_srt_and_webvtt_timestamps() {
        let snapshot = snapshot();

        let captions = ExportSettings::default();
        let srt = render(ExportFormat::Srt, &snapshot, &snapshot.segments, &captions)
            .expect("SRT renders");
        let vtt = render(ExportFormat::Vtt, &snapshot, &snapshot.segments, &captions)
            .expect("VTT renders");

        assert!(srt.contains("00:00:03,125 --> 00:00:04,500"));
        assert!(vtt.starts_with("WEBVTT\n\n00:00:03.125 --> 00:00:04.500"));
        assert!(vtt.contains("سلام lecture"));
    }

    #[test]
    fn caption_settings_wrap_words_and_enforce_minimum_duration() {
        let snapshot = snapshot();
        let settings = ExportSettings {
            max_chars_per_line: 10,
            max_lines_per_caption: 1,
            min_caption_duration_seconds: 1.0,
            gap_seconds: 0.1,
            write_both_ends: false,
        };

        let cues = build_captions(&snapshot.segments, &settings);

        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].text, "سلام");
        assert_eq!(cues[1].text, "lecture");
        assert!(cues[0].end_seconds - cues[0].start_seconds >= 1.0);
        assert!(cues[1].start_seconds >= cues[0].end_seconds + 0.1);
    }

    #[test]
    fn json_export_keeps_revision_and_segment_ids() {
        let snapshot = snapshot();
        let json = render(
            ExportFormat::Json,
            &snapshot,
            &snapshot.segments,
            &ExportSettings::default(),
        )
        .expect("JSON renders");
        let decoded: RevisionSnapshot = serde_json::from_str(&json).expect("JSON parses");

        assert_eq!(decoded.revision.id, snapshot.revision.id);
        assert_eq!(decoded.segments[0].id, snapshot.segments[0].id);
    }

    #[test]
    fn markdown_export_keeps_persian_text_and_escapes_table_pipes() {
        let mut snapshot = snapshot();
        snapshot.segments[0].text = "سلام | lecture\ncontinued".to_owned();
        let markdown = render(
            ExportFormat::Markdown,
            &snapshot,
            &snapshot.segments,
            &ExportSettings::default(),
        )
        .expect("Markdown renders");

        assert!(markdown.starts_with("# Reviewed\n\n_Revision: published · test_"));
        assert!(markdown.contains("| 00:00:03.125–00:00:04.500 | سلام \\| lecture<br>continued |"));
    }

    #[test]
    fn failed_multi_format_write_removes_outputs_written_before_failure() {
        let root = tempfile::tempdir().expect("temporary root");
        let output_dir = root.path().join("exports");
        fs::create_dir_all(&output_dir).expect("output directory");
        let occupied_staging = output_dir.join(".deadbeef.srt.tmp");
        fs::write(&occupied_staging, b"pre-existing staging file").expect("staging file");
        let snapshot = snapshot();
        let formats = [ExportFormat::Text, ExportFormat::Srt];

        let result = write_formats(
            &snapshot,
            &snapshot.segments,
            &formats,
            &output_dir,
            "deadbeef-export",
            &ExportSettings::default(),
        );

        assert!(matches!(result, Err(ExportError::Io(_))));
        assert!(!output_dir.join("lecturetron-deadbeef.txt").exists());
        assert!(occupied_staging.exists());
    }

    #[test]
    fn export_target_collision_does_not_overwrite_existing_file() {
        let root = tempfile::tempdir().expect("temporary root");
        let output_dir = root.path().join("exports");
        fs::create_dir_all(&output_dir).expect("output directory");
        let occupied_target = output_dir.join("lecturetron-deadbeef.srt");
        fs::write(&occupied_target, b"keep this export").expect("target file");
        let snapshot = snapshot();
        let formats = [ExportFormat::Text, ExportFormat::Srt];

        let result = write_formats(
            &snapshot,
            &snapshot.segments,
            &formats,
            &output_dir,
            "deadbeef-export",
            &ExportSettings::default(),
        );

        assert!(matches!(
            result,
            Err(ExportError::Io(error)) if error.kind() == std::io::ErrorKind::AlreadyExists
        ));
        assert!(!output_dir.join("lecturetron-deadbeef.txt").exists());
        assert_eq!(
            fs::read(&occupied_target).expect("existing target remains"),
            b"keep this export"
        );
    }

    #[test]
    fn failed_export_is_recorded_without_publishing_files() {
        let root = tempfile::tempdir().expect("temporary root");
        let project_summary = ProjectStore::create(root.path().join("projects"), "Export failure")
            .expect("project creation");
        let mut project = ProjectStore::open(&project_summary.path).expect("project opens");
        let run_id = project
            .start_run(RunStart {
                profile: None,
                model_id: Some("fixture"),
                model_artifact_path: None,
                engine_id: Some("fake"),
                actual_device_json: None,
                effective_config_json: "{}",
                source_digest: "source",
                plan_fingerprint: "plan",
            })
            .expect("run starts");
        let segments = [segment("failed-export", 0.0, 1.0, "سلام")];
        project
            .save_chunk(
                &run_id,
                ChunkSave {
                    ordinal: 0,
                    start_seconds: 0.0,
                    end_seconds: 1.0,
                    segments: &segments,
                    elapsed_ms: 10,
                    error: None,
                    cache_key: "key-0",
                },
            )
            .expect("chunk persists");
        project
            .finish_run(&run_id, "complete", 10, None)
            .expect("run completes");
        let revision_id = project
            .runs()
            .expect("runs load")
            .into_iter()
            .find(|run| run.id == run_id)
            .and_then(|run| run.output_revision_id)
            .expect("engine revision exists");
        let output_blocker = root.path().join("output-blocker");
        fs::write(&output_blocker, b"a file, not a directory").expect("blocker file");

        let result = export_revision(ExportRequest {
            project_path: &project_summary.path,
            revision_id: revision_id.as_str(),
            output_dir: &output_blocker,
            formats: &[ExportFormat::Text],
            range_ms: None,
            captions: ExportSettings::default(),
        });

        assert!(matches!(result, Err(ExportError::Io(_))));
        let history = export_history(&project_summary.path).expect("export history");
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].state, "failed");
        assert!(
            history[0]
                .error
                .as_deref()
                .is_some_and(|error| !error.is_empty())
        );
        assert!(history[0].files.is_empty());
        assert!(output_blocker.is_file());
    }

    #[test]
    fn pending_export_is_recovered_after_a_process_interruption() {
        let root = tempfile::tempdir().expect("temporary root");
        let (project_summary, revision_id) = completed_revision(root.path(), "Export recovery");
        let output_dir = root.path().join("exports");
        let mut project = ProjectStore::open(&project_summary.path).expect("project opens");
        let export_id = project
            .start_export(&revision_id, None, &["txt".to_owned()], &output_dir, "{}")
            .expect("pending export starts");
        let prefix = export_prefix(export_id.as_str());
        let final_path = output_dir.join(format!("lecturetron-{prefix}.txt"));
        let staging_path = output_dir.join(format!(".{prefix}.txt.tmp"));
        let sentinel = root.path().join("keep-me.txt");
        fs::create_dir_all(&output_dir).expect("output directory");
        fs::write(&final_path, b"partial final output").expect("final output");
        fs::write(&staging_path, b"partial staging output").expect("staging output");
        fs::write(&sentinel, b"do not remove").expect("sentinel writes");
        let journal_path = export_journal_path(&output_dir, export_id.as_str());
        fs::write(
            &journal_path,
            serde_json::to_vec(&ExportJournal {
                export_id: export_id.as_str().to_owned(),
                files: vec![
                    format!("lecturetron-{prefix}.txt"),
                    sentinel.to_string_lossy().into_owned(),
                ],
                staging_files: vec![format!(".{prefix}.txt.tmp")],
            })
            .expect("journal serializes"),
        )
        .expect("journal writes");
        drop(project);

        let history = export_history(&project_summary.path).expect("history recovers");
        let recovered = history
            .into_iter()
            .find(|export| export.id == export_id)
            .expect("recovered export remains in history");
        assert_eq!(recovered.state, "failed");
        assert!(
            recovered
                .error
                .as_deref()
                .is_some_and(|error| { error.contains("interrupted before completion") })
        );
        assert!(recovered.files.is_empty());
        assert!(!final_path.exists());
        assert!(!staging_path.exists());
        assert!(!journal_path.exists());
        assert!(sentinel.exists());
    }

    #[test]
    fn process_crash_helper_export() {
        let Ok(project_path) = std::env::var("LECTURETRON_EXPORT_CRASH_PROJECT") else {
            return;
        };
        let output_dir = std::env::var("LECTURETRON_EXPORT_CRASH_OUTPUT")
            .expect("crash helper output directory");
        let export_id = std::env::var("LECTURETRON_EXPORT_CRASH_ID").expect("crash helper ID");
        let revision_id =
            std::env::var("LECTURETRON_EXPORT_CRASH_REVISION").expect("crash helper revision");
        let project = ProjectStore::open(Path::new(&project_path)).expect("project opens");
        let snapshot = project
            .revision_snapshot(&RevisionId::new(revision_id).expect("revision ID"))
            .expect("revision loads");
        let formats = [ExportFormat::Text, ExportFormat::Srt];

        // This test is launched in a separate process. Panicking after the
        // first rename leaves the pending export and journal behind exactly
        // as a hard process loss would.
        let _ = write_formats_with_hook(
            &snapshot,
            &snapshot.segments,
            &formats,
            Path::new(&output_dir),
            &export_id,
            &ExportSettings::default(),
            |index, _path| {
                if index == 0 {
                    panic!("simulated process loss after first export publication");
                }
                Ok(())
            },
        );
    }

    #[test]
    fn export_recovery_survives_a_child_process_termination() {
        let root = tempfile::tempdir().expect("temporary root");
        let (project_summary, revision_id) = completed_revision(root.path(), "Export child crash");
        let output_dir = root.path().join("exports");
        let mut project = ProjectStore::open(&project_summary.path).expect("project opens");
        let export_id = project
            .start_export(
                &revision_id,
                None,
                &["txt".to_owned(), "srt".to_owned()],
                &output_dir,
                "{}",
            )
            .expect("pending export starts");
        drop(project);

        let child = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "exports::tests::process_crash_helper_export",
                "--nocapture",
            ])
            .env("LECTURETRON_EXPORT_CRASH_PROJECT", &project_summary.path)
            .env("LECTURETRON_EXPORT_CRASH_OUTPUT", &output_dir)
            .env("LECTURETRON_EXPORT_CRASH_ID", export_id.as_str())
            .env("LECTURETRON_EXPORT_CRASH_REVISION", revision_id.as_str())
            .output()
            .expect("spawn export crash helper");
        assert!(
            !child.status.success(),
            "the child must terminate at the simulated process loss: {}",
            String::from_utf8_lossy(&child.stderr)
        );

        let history = export_history(&project_summary.path).expect("history recovers");
        let recovered = history
            .into_iter()
            .find(|export| export.id == export_id)
            .expect("recovered export remains in history");
        assert_eq!(recovered.state, "failed");
        assert!(recovered.files.is_empty());
        let prefix = export_prefix(export_id.as_str());
        assert!(
            !output_dir
                .join(format!("lecturetron-{prefix}.txt"))
                .exists()
        );
        assert!(
            !output_dir
                .join(format!("lecturetron-{prefix}.srt"))
                .exists()
        );
        assert!(!export_journal_path(&output_dir, export_id.as_str()).exists());
    }

    #[test]
    fn export_recovery_handles_interruption_after_first_published_format() {
        let root = tempfile::tempdir().expect("temporary root");
        let (project_summary, revision_id) = completed_revision(root.path(), "Export panic");
        let output_dir = root.path().join("exports");
        let mut project = ProjectStore::open(&project_summary.path).expect("project opens");
        let export_id = project
            .start_export(
                &revision_id,
                None,
                &["txt".to_owned(), "srt".to_owned()],
                &output_dir,
                "{}",
            )
            .expect("pending export starts");
        let snap = snapshot();
        let formats = [ExportFormat::Text, ExportFormat::Srt];
        let interrupted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = write_formats_with_hook(
                &snap,
                &snap.segments,
                &formats,
                &output_dir,
                export_id.as_str(),
                &ExportSettings::default(),
                |index, _path| {
                    if index == 0 {
                        panic!("simulated process interruption after first format");
                    }
                    Ok(())
                },
            );
        }));

        assert!(interrupted.is_err(), "the interruption hook should panic");
        let prefix = export_prefix(export_id.as_str());
        assert!(
            output_dir
                .join(format!("lecturetron-{prefix}.txt"))
                .is_file()
        );
        drop(project);

        let history = export_history(&project_summary.path).expect("history recovers");
        let recovered = history
            .into_iter()
            .find(|export| export.id == export_id)
            .expect("interrupted export remains in history");
        assert_eq!(recovered.state, "failed");
        assert!(recovered.files.is_empty());
        assert!(
            !output_dir
                .join(format!("lecturetron-{prefix}.txt"))
                .exists()
        );
        assert!(
            !output_dir
                .join(format!("lecturetron-{prefix}.srt"))
                .exists()
        );
        assert!(!export_journal_path(&output_dir, export_id.as_str()).exists());
    }

    #[test]
    fn export_writes_a_selected_revision_range_and_records_history() {
        let root = tempfile::tempdir().expect("temporary root");
        let project_summary = ProjectStore::create(root.path().join("projects"), "Export test")
            .expect("project creation");
        let mut project = ProjectStore::open(&project_summary.path).expect("project opens");
        let run_id = project
            .start_run(RunStart {
                profile: None,
                model_id: Some("fixture"),
                model_artifact_path: None,
                engine_id: Some("fake"),
                actual_device_json: None,
                effective_config_json: "{}",
                source_digest: "source",
                plan_fingerprint: "plan",
            })
            .expect("run starts");
        let segments = [
            segment("early", 0.0, 1.0, "earlier"),
            segment("late", 5.0, 6.0, "سلام lecture"),
        ];
        project
            .save_chunk(
                &run_id,
                ChunkSave {
                    ordinal: 0,
                    start_seconds: 0.0,
                    end_seconds: 6.0,
                    segments: &segments,
                    elapsed_ms: 10,
                    error: None,
                    cache_key: "key-0",
                },
            )
            .expect("chunk persists");
        project
            .finish_run(&run_id, "complete", 12, None)
            .expect("run completes");
        let revision_id = project
            .runs()
            .expect("runs load")
            .into_iter()
            .find(|run| run.id == run_id)
            .and_then(|run| run.output_revision_id)
            .expect("engine revision exists");
        let output_dir = root.path().join("exports");
        let formats = [
            ExportFormat::Text,
            ExportFormat::Srt,
            ExportFormat::Markdown,
            ExportFormat::Docx,
        ];
        let captions = ExportSettings {
            max_chars_per_line: 10,
            max_lines_per_caption: 1,
            min_caption_duration_seconds: 1.0,
            gap_seconds: 0.1,
            write_both_ends: true,
        };

        let result = export_revision(ExportRequest {
            project_path: &project_summary.path,
            revision_id: revision_id.as_str(),
            output_dir: &output_dir,
            formats: &formats,
            range_ms: Some((4000, 7000)),
            captions: captions.clone(),
        })
        .expect("export succeeds");

        assert_eq!(result.segment_count, 1);
        assert_eq!(result.files.len(), 4);
        let text_path = result
            .files
            .iter()
            .find(|path| path.extension().is_some_and(|extension| extension == "txt"))
            .expect("text output exists");
        assert_eq!(
            fs::read_to_string(text_path).expect("text reads"),
            "سلام lecture"
        );
        let srt_path = result
            .files
            .iter()
            .find(|path| path.extension().is_some_and(|extension| extension == "srt"))
            .expect("SRT output exists");
        let srt = fs::read_to_string(srt_path).expect("SRT reads");
        assert!(srt.contains("00:00:05,000 --> 00:00:06,000"));
        let markdown_path = result
            .files
            .iter()
            .find(|path| path.extension().is_some_and(|extension| extension == "md"))
            .expect("Markdown output exists");
        assert!(
            fs::read_to_string(markdown_path)
                .expect("Markdown reads")
                .contains("سلام lecture")
        );
        let docx_path = result
            .files
            .iter()
            .find(|path| {
                path.extension()
                    .is_some_and(|extension| extension == "docx")
            })
            .expect("DOCX output exists");
        let docx_bytes = fs::read(docx_path).expect("DOCX reads");
        let docx_json = docx_rs::read_docx(&docx_bytes)
            .expect("generated DOCX is a valid Office document")
            .json();
        assert!(docx_json.contains("سلام lecture"));
        assert_eq!(result.export.state, "complete");
        assert!(
            result
                .export
                .settings_json
                .contains("\"max_chars_per_line\":10")
        );
        assert_eq!(
            export_history(&project_summary.path)
                .expect("export history")
                .len(),
            1
        );

        let repeated = reexport(&project_summary.path, result.export.id.as_str())
            .expect("saved export can be repeated");
        assert_eq!(repeated.export.settings_json, result.export.settings_json);
        assert_eq!(repeated.segment_count, 1);
        assert_eq!(repeated.export.revision_id, result.export.revision_id);
        assert_eq!(repeated.export.start_ms, Some(4000));
        assert_eq!(repeated.export.end_ms, Some(7000));
        assert_eq!(
            repeated.export.formats,
            vec!["txt", "srt", "markdown", "docx"]
        );
        assert_eq!(repeated.files.len(), 4);
        assert!(repeated.files.iter().all(|path| path.exists()));
        assert_eq!(
            export_history(&project_summary.path)
                .expect("export history includes repeated export")
                .len(),
            2
        );
    }

    fn segment(id: &str, start: f64, end: f64, text: &str) -> Segment {
        Segment {
            id: SegmentId::new(id).expect("segment ID"),
            start_seconds: start,
            end_seconds: end,
            text: text.to_owned(),
            language_tag: Some("fa".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        }
    }
}
