use super::{OpsError, ProjectStore};
use lecturetron_project::{
    ProjectSummary, ReviewItemSummary, RevisionSummary, RunSummary, SourceSummary,
};
use serde::Serialize;
use std::path::{Path, PathBuf};

/// Suggested next step for the persisted project workflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceNextAction {
    ImportAudio,
    ConfigureRun,
    ResumeRun,
    MonitorRun,
    ReviewTranscript,
    ExportTranscript,
}

/// One persisted run or export event shown in the project activity timeline.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WorkspaceActivity {
    pub id: String,
    pub kind: WorkspaceActivityKind,
    pub timestamp: i64,
    pub state: String,
    pub summary: String,
}

/// The durable record family behind one activity timeline entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceActivityKind {
    Source,
    Revision,
    Run,
    Export,
}

/// Immutable project workspace read model shared by the CLI and GUI.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WorkspaceSnapshot {
    pub schema_version: u32,
    pub project: ProjectSummary,
    pub sources: Vec<SourceSummary>,
    pub unavailable_source_ids: Vec<String>,
    pub latest_run: Option<RunSummary>,
    pub latest_revision: Option<RevisionSummary>,
    pub recent_exports: Vec<lecturetron_project::ExportSummary>,
    pub recent_activity: Vec<WorkspaceActivity>,
    pub unresolved_review_items: Vec<ReviewItemSummary>,
    pub doubtful_segments: usize,
    pub low_confidence_words: usize,
    pub next_action: WorkspaceNextAction,
}

/// Builds the dashboard snapshot from records in one local project store.
pub fn workspace_snapshot(project_path: impl AsRef<Path>) -> Result<WorkspaceSnapshot, OpsError> {
    let project = ProjectStore::open(project_path)?;
    let summary = project.summary()?;
    let sources = project.sources()?;
    let unavailable_source_ids = sources
        .iter()
        .filter_map(|source| {
            let path = PathBuf::from(&source.path);
            let path = if path.is_absolute() {
                path
            } else {
                project.path().join(path)
            };
            (!path.is_file()).then(|| source.id.as_str().to_owned())
        })
        .collect::<Vec<_>>();
    let runs = project.runs()?;
    let revisions = project.revisions()?;
    let exports = project.exports()?;
    let latest_run = runs.first().cloned();
    let latest_revision = revisions.first().cloned();
    let mut recent_activity = sources
        .iter()
        .map(|source| {
            let available = !unavailable_source_ids
                .iter()
                .any(|id| id == source.id.as_str());
            WorkspaceActivity {
                id: format!("source:{}", source.id.as_str()),
                kind: WorkspaceActivityKind::Source,
                timestamp: source.added_at,
                state: if available { "ready" } else { "missing" }.to_owned(),
                summary: format!(
                    "Audio source {} · {}",
                    if available { "ready" } else { "missing" },
                    source.original_name
                ),
            }
        })
        .chain(revisions.iter().map(|revision| WorkspaceActivity {
            id: format!("revision:{}", revision.id.as_str()),
            kind: WorkspaceActivityKind::Revision,
            timestamp: revision.published_at.unwrap_or(revision.created_at),
            state: revision.status.clone(),
            summary: format!("Transcript revision · {}", revision.name),
        }))
        .chain(runs.iter().map(|run| WorkspaceActivity {
            id: format!("run:{}", run.id.as_str()),
            kind: WorkspaceActivityKind::Run,
            timestamp: run.finished_at.unwrap_or(run.started_at),
            state: run.state.clone(),
            summary: format!(
                "Transcription run · {} chunks complete, {} failed",
                run.chunks_done, run.chunks_failed
            ),
        }))
        .chain(exports.iter().map(|export| WorkspaceActivity {
            id: format!("export:{}", export.id.as_str()),
            kind: WorkspaceActivityKind::Export,
            timestamp: export.finished_at.unwrap_or(export.created_at),
            state: export.state.clone(),
            summary: format!("Export · {}", export.formats.join(", ")),
        }))
        .collect::<Vec<_>>();
    recent_activity.sort_by(|left, right| {
        right
            .timestamp
            .cmp(&left.timestamp)
            .then_with(|| left.id.cmp(&right.id))
    });
    recent_activity.truncate(10);
    let unresolved_review_items = if let Some(revision) = &latest_revision {
        project
            .review_items(&revision.id)?
            .into_iter()
            .filter(|item| !item.resolved)
            .collect()
    } else {
        Vec::new()
    };
    let (doubtful_segments, low_confidence_words) = if let Some(revision) = &latest_revision {
        let snapshot = project.revision_snapshot(&revision.id)?;
        snapshot
            .segments
            .iter()
            .fold((0, 0), |(segments, words), segment| {
                (
                    segments + usize::from(segment.confidence.is_some_and(|value| value < 0.5)),
                    words
                        + segment
                            .words
                            .iter()
                            .filter(|word| word.confidence.is_some_and(|value| value < 0.5))
                            .count(),
                )
            })
    } else {
        (0, 0)
    };
    let next_action = workspace_next_action(
        sources.len(),
        unavailable_source_ids.len(),
        latest_run.as_ref().map(|run| run.state.as_str()),
        latest_revision
            .as_ref()
            .map(|revision| revision.status.as_str()),
    );
    Ok(WorkspaceSnapshot {
        schema_version: 3,
        project: summary,
        sources,
        unavailable_source_ids,
        latest_run,
        latest_revision,
        recent_exports: exports.into_iter().take(5).collect(),
        recent_activity,
        unresolved_review_items,
        doubtful_segments,
        low_confidence_words,
        next_action,
    })
}

fn workspace_revision_action_for_status(status: Option<&str>) -> WorkspaceNextAction {
    match status {
        Some("engine" | "draft") => WorkspaceNextAction::ReviewTranscript,
        Some("published") => WorkspaceNextAction::ExportTranscript,
        _ => WorkspaceNextAction::ConfigureRun,
    }
}

fn workspace_next_action(
    source_count: usize,
    unavailable_source_count: usize,
    latest_run_state: Option<&str>,
    latest_revision_status: Option<&str>,
) -> WorkspaceNextAction {
    let no_available_sources = source_count == 0 || unavailable_source_count >= source_count;
    if no_available_sources {
        return latest_revision_status.map_or(WorkspaceNextAction::ImportAudio, |status| {
            workspace_revision_action_for_status(Some(status))
        });
    }
    match latest_run_state {
        Some("running") => WorkspaceNextAction::MonitorRun,
        Some("paused" | "cancelled" | "failed") => WorkspaceNextAction::ResumeRun,
        Some(_) if latest_revision_status.is_none() => WorkspaceNextAction::ConfigureRun,
        _ => workspace_revision_action_for_status(latest_revision_status),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        WorkspaceEventKind, add_audio_source, create_project, relink_audio_source,
        subscribe_workspace_events,
    };

    #[test]
    fn workspace_snapshot_reports_missing_source_files_without_losing_project_data() {
        let root = tempfile::tempdir().expect("temporary root");
        let audio_path = root.path().join("lecture.wav");
        std::fs::write(&audio_path, b"source bytes").expect("source file");
        let project = create_project(root.path().join("projects"), "Missing source")
            .expect("project creation");
        let source = add_audio_source(&project.path, &audio_path, false).expect("source reference");
        std::fs::remove_file(&audio_path).expect("remove original source");

        let workspace = workspace_snapshot(&project.path).expect("workspace remains readable");

        assert_eq!(workspace.sources.len(), 1);
        assert_eq!(
            workspace.unavailable_source_ids,
            vec![source.id.as_str().to_owned()]
        );
        assert_eq!(workspace.recent_activity[0].state, "missing");
        assert!(workspace.recent_activity[0].summary.contains("missing"));
        assert_eq!(workspace.schema_version, 3);
    }

    #[test]
    fn relink_audio_source_restores_availability_and_emits_source_event() {
        let root = tempfile::tempdir().expect("temporary root");
        let audio_path = root.path().join("lecture.wav");
        let replacement_path = root.path().join("restored-lecture.wav");
        std::fs::write(&audio_path, b"same audio bytes").expect("source file");
        std::fs::write(&replacement_path, b"same audio bytes").expect("replacement file");
        let project = create_project(root.path().join("projects"), "Relink source")
            .expect("project creation");
        let source = add_audio_source(&project.path, &audio_path, false).expect("source reference");
        std::fs::remove_file(&audio_path).expect("remove original source");
        let events = subscribe_workspace_events();

        let relinked = relink_audio_source(&project.path, source.id.as_str(), &replacement_path)
            .expect("relink source");
        let snapshot = workspace_snapshot(&project.path).expect("read workspace");
        let event = events
            .try_iter()
            .find(|event| {
                event.kind == WorkspaceEventKind::Source
                    && event.entity_id.as_deref() == Some(source.id.as_str())
            })
            .expect("source event");

        assert_eq!(relinked.id, source.id);
        assert!(snapshot.unavailable_source_ids.is_empty());
        assert_eq!(event.project_path, project.path);
    }

    #[test]
    fn workspace_next_action_uses_only_actions_supported_by_available_sources() {
        assert_eq!(
            workspace_next_action(2, 2, Some("paused"), None),
            WorkspaceNextAction::ImportAudio
        );
        assert_eq!(
            workspace_next_action(2, 2, Some("paused"), Some("draft")),
            WorkspaceNextAction::ReviewTranscript
        );
        assert_eq!(
            workspace_next_action(2, 2, Some("paused"), Some("published")),
            WorkspaceNextAction::ExportTranscript
        );
        assert_eq!(
            workspace_next_action(0, 0, Some("paused"), Some("published")),
            WorkspaceNextAction::ExportTranscript
        );
        assert_eq!(
            workspace_next_action(2, 0, Some("paused"), None),
            WorkspaceNextAction::ResumeRun
        );
    }
}
