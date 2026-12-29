//! Revision-aware transcript rendering and atomic local export jobs.

use std::fs::{self, OpenOptions};
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};

use docx_rs::{Docx, Paragraph, ParagraphProperty, Run};
use lecturetron_domain::{ExportId, RevisionId};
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
}

/// Result of writing and recording an export job.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ExportExecutionSummary {
    pub export: ExportSummary,
    pub files: Vec<PathBuf>,
    pub segment_count: usize,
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
    let revision_id = RevisionId::new(request.revision_id).ok_or(ExportError::EmptyRevisionId)?;
    let mut project = ProjectStore::open(request.project_path)?;
    let snapshot = project.revision_snapshot(&revision_id)?;
    let segments: Vec<_> = snapshot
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
    let formats: Vec<String> = request
        .formats
        .iter()
        .map(|format| format.name().to_owned())
        .collect();
    let settings_json = serde_json::json!({
        "timebase": "absolute",
        "range_ms": request.range_ms,
    })
    .to_string();
    let export_id = project.start_export(
        &revision_id,
        request.range_ms,
        &formats,
        request.output_dir,
        &settings_json,
    )?;
    let write_result = write_formats(
        &snapshot,
        &segments,
        request.formats,
        request.output_dir,
        export_id.as_str(),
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
) -> Result<Vec<PathBuf>, ExportError> {
    fs::create_dir_all(output_dir)?;
    let mut files = Vec::with_capacity(formats.len());
    let mut staging_files = Vec::with_capacity(formats.len());
    let result = (|| {
        for format in formats {
            let file_name = format!("lecturetron-{}.{}", &export_id[..8], format.extension());
            let target = output_dir.join(file_name);
            let staging =
                output_dir.join(format!(".{}.{}.tmp", &export_id[..8], format.extension()));
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&staging)?;
            staging_files.push(staging.clone());
            match format {
                ExportFormat::Docx => write_docx(&mut file, snapshot, segments)?,
                _ => {
                    let content = render(*format, snapshot, segments)?;
                    file.write_all(content.as_bytes())?;
                }
            }
            file.sync_all()?;
            fs::rename(&staging, &target)?;
            files.push(target);
        }
        Ok::<(), ExportError>(())
    })();
    if let Err(error) = result {
        for path in staging_files.iter().chain(&files) {
            let _ = fs::remove_file(path);
        }
        return Err(error);
    }
    Ok(files)
}

/// Reads persisted export jobs through the export workflow service.
pub fn export_history(project_path: impl AsRef<Path>) -> Result<Vec<ExportSummary>, ExportError> {
    Ok(ProjectStore::open(project_path)?.exports()?)
}

/// Re-runs a prior export with its saved revision, range, formats, and directory.
pub fn reexport(
    project_path: impl AsRef<Path>,
    export_id: &str,
) -> Result<ExportExecutionSummary, ExportError> {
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
    let project_path = project.path().to_path_buf();
    let output_dir = PathBuf::from(previous.output_dir);
    export_revision(ExportRequest {
        project_path: &project_path,
        revision_id: previous.revision_id.as_str(),
        output_dir: &output_dir,
        formats: &formats,
        range_ms,
    })
}

fn render(
    format: ExportFormat,
    snapshot: &RevisionSnapshot,
    segments: &[lecturetron_domain::Segment],
) -> Result<String, ExportError> {
    match format {
        ExportFormat::Text => Ok(segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect::<Vec<_>>()
            .join("\n")),
        ExportFormat::Srt => Ok(segments
            .iter()
            .enumerate()
            .map(|(index, segment)| {
                format!(
                    "{}\n{} --> {}\n{}\n",
                    index + 1,
                    timestamp(segment.start_seconds, ','),
                    timestamp(segment.end_seconds, ','),
                    segment.text
                )
            })
            .collect::<Vec<_>>()
            .join("\n")),
        ExportFormat::Vtt => {
            let mut output = String::from("WEBVTT\n\n");
            for segment in segments {
                output.push_str(&format!(
                    "{} --> {}\n{}\n\n",
                    timestamp(segment.start_seconds, '.'),
                    timestamp(segment.end_seconds, '.'),
                    segment.text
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

    #[test]
    fn renders_persian_srt_and_webvtt_timestamps() {
        let snapshot = snapshot();

        let srt = render(ExportFormat::Srt, &snapshot, &snapshot.segments).expect("SRT renders");
        let vtt = render(ExportFormat::Vtt, &snapshot, &snapshot.segments).expect("VTT renders");

        assert!(srt.contains("00:00:03,125 --> 00:00:04,500"));
        assert!(vtt.starts_with("WEBVTT\n\n00:00:03.125 --> 00:00:04.500"));
        assert!(vtt.contains("سلام lecture"));
    }

    #[test]
    fn json_export_keeps_revision_and_segment_ids() {
        let snapshot = snapshot();
        let json = render(ExportFormat::Json, &snapshot, &snapshot.segments).expect("JSON renders");
        let decoded: RevisionSnapshot = serde_json::from_str(&json).expect("JSON parses");

        assert_eq!(decoded.revision.id, snapshot.revision.id);
        assert_eq!(decoded.segments[0].id, snapshot.segments[0].id);
    }

    #[test]
    fn markdown_export_keeps_persian_text_and_escapes_table_pipes() {
        let mut snapshot = snapshot();
        snapshot.segments[0].text = "سلام | lecture\ncontinued".to_owned();
        let markdown = render(ExportFormat::Markdown, &snapshot, &snapshot.segments)
            .expect("Markdown renders");

        assert!(markdown.starts_with("# Reviewed\n\n_Revision: published · test_"));
        assert!(markdown.contains("| 00:00:03.125–00:00:04.500 | سلام \\| lecture<br>continued |"));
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

        let result = export_revision(ExportRequest {
            project_path: &project_summary.path,
            revision_id: revision_id.as_str(),
            output_dir: &output_dir,
            formats: &formats,
            range_ms: Some((4000, 7000)),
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
        assert_eq!(
            export_history(&project_summary.path)
                .expect("export history")
                .len(),
            1
        );

        let repeated = reexport(&project_summary.path, result.export.id.as_str())
            .expect("saved export can be repeated");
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
