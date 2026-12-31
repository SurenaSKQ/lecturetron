use super::{
    OpsError, ProjectStore, WorkspaceEventKind, project_effective_config, publish_workspace_event,
};
use lecturetron_domain::{RevisionId, SegmentId};
use lecturetron_language::{PersianNormalizer, split_sentences};
use lecturetron_project::{
    ReviewItemSummary, RevisionEditHistoryState, RevisionSnapshot, RevisionSummary,
};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;
use uuid::Uuid;

/// How one stable segment changed between two transcript revisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RevisionChangeKind {
    Added,
    Removed,
    Edited,
}

/// Text and timing differences for one segment in a revision comparison.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SegmentRevisionChange {
    pub segment_id: String,
    pub kind: RevisionChangeKind,
    pub before_text: Option<String>,
    pub after_text: Option<String>,
    pub timing_changed: bool,
    pub word_alignment_changed: bool,
    pub metadata_changed: bool,
}

/// Stable-ID comparison between a base transcript and a selected revision.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RevisionDiff {
    pub schema_version: u32,
    pub base_revision_id: String,
    pub target_revision_id: String,
    pub added: usize,
    pub removed: usize,
    pub edited: usize,
    pub changes: Vec<SegmentRevisionChange>,
}

/// Lists transcript revisions through the shared workflow boundary.
pub fn revision_catalog(project_path: impl AsRef<Path>) -> Result<Vec<RevisionSummary>, OpsError> {
    Ok(ProjectStore::open(project_path)?.revisions()?)
}

/// Loads the complete immutable segment snapshot for a revision.
pub fn revision_snapshot(
    project_path: impl AsRef<Path>,
    revision_id: &str,
) -> Result<RevisionSnapshot, OpsError> {
    let revision_id = RevisionId::new(revision_id).ok_or(OpsError::EmptyIdentifier)?;
    Ok(ProjectStore::open(project_path)?.revision_snapshot(&revision_id)?)
}

/// Compares two revisions by stable segment ID, including timing-only edits.
pub fn compare_revisions(
    project_path: impl AsRef<Path>,
    base_revision_id: &str,
    target_revision_id: &str,
) -> Result<RevisionDiff, OpsError> {
    let base_id = RevisionId::new(base_revision_id).ok_or(OpsError::EmptyIdentifier)?;
    let target_id = RevisionId::new(target_revision_id).ok_or(OpsError::EmptyIdentifier)?;
    let project = ProjectStore::open(project_path)?;
    let base = project.revision_snapshot(&base_id)?;
    let target = project.revision_snapshot(&target_id)?;
    let base_segments: BTreeMap<_, _> = base
        .segments
        .iter()
        .map(|segment| (segment.id.as_str(), segment))
        .collect();
    let target_segments: BTreeMap<_, _> = target
        .segments
        .iter()
        .map(|segment| (segment.id.as_str(), segment))
        .collect();
    let mut changes = Vec::new();
    for (segment_id, before) in &base_segments {
        match target_segments.get(segment_id) {
            None => changes.push(SegmentRevisionChange {
                segment_id: (*segment_id).to_owned(),
                kind: RevisionChangeKind::Removed,
                before_text: Some(before.text.clone()),
                after_text: None,
                timing_changed: false,
                word_alignment_changed: false,
                metadata_changed: false,
            }),
            Some(after) if *before != *after => {
                changes.push(SegmentRevisionChange {
                    segment_id: (*segment_id).to_owned(),
                    kind: RevisionChangeKind::Edited,
                    before_text: Some(before.text.clone()),
                    after_text: Some(after.text.clone()),
                    timing_changed: before.start_seconds != after.start_seconds
                        || before.end_seconds != after.end_seconds,
                    word_alignment_changed: before.words != after.words,
                    metadata_changed: before.language_tag != after.language_tag
                        || before.speaker != after.speaker
                        || before.confidence != after.confidence,
                });
            }
            Some(_) => {}
        }
    }
    for (segment_id, after) in &target_segments {
        if !base_segments.contains_key(segment_id) {
            changes.push(SegmentRevisionChange {
                segment_id: (*segment_id).to_owned(),
                kind: RevisionChangeKind::Added,
                before_text: None,
                after_text: Some(after.text.clone()),
                timing_changed: false,
                word_alignment_changed: false,
                metadata_changed: false,
            });
        }
    }
    changes.sort_by(|left, right| left.segment_id.cmp(&right.segment_id));
    let added = changes
        .iter()
        .filter(|change| change.kind == RevisionChangeKind::Added)
        .count();
    let removed = changes
        .iter()
        .filter(|change| change.kind == RevisionChangeKind::Removed)
        .count();
    let edited = changes
        .iter()
        .filter(|change| change.kind == RevisionChangeKind::Edited)
        .count();
    Ok(RevisionDiff {
        schema_version: 1,
        base_revision_id: base_id.as_str().to_owned(),
        target_revision_id: target_id.as_str().to_owned(),
        added,
        removed,
        edited,
        changes,
    })
}

/// Creates a named editable revision from an existing engine or published revision.
pub fn create_draft_revision(
    project_path: impl AsRef<Path>,
    source_revision_id: &str,
    name: &str,
    author_label: &str,
) -> Result<RevisionId, OpsError> {
    let project_path = project_path.as_ref();
    let source_revision_id =
        RevisionId::new(source_revision_id).ok_or(OpsError::EmptyIdentifier)?;
    let mut project = ProjectStore::open(project_path)?;
    let revision_id = project.create_draft_revision(&source_revision_id, name, author_label)?;
    publish_workspace_event(
        project_path,
        WorkspaceEventKind::Revision,
        Some(revision_id.as_str().to_owned()),
    );
    Ok(revision_id)
}

/// Creates a draft with default Persian cleanup applied while retaining the
/// source revision and immutable engine output.
pub fn create_normalized_revision(
    project_path: impl AsRef<Path>,
    source_revision_id: &str,
    name: &str,
    author_label: &str,
) -> Result<RevisionId, OpsError> {
    let project_path = project_path.as_ref();
    let source_revision_id =
        RevisionId::new(source_revision_id).ok_or(OpsError::EmptyIdentifier)?;
    let mut project = ProjectStore::open(project_path)?;
    let config = project_effective_config(project.path(), None)?;
    let sentence_split = config.postprocess.sentence_split;
    let sentence_max_chars = config.postprocess.sentence_max_chars as usize;
    let normalizer = PersianNormalizer::with_settings(config.postprocess);
    let snapshot = project.revision_snapshot(&source_revision_id)?;
    let mut normalized_segments = Vec::with_capacity(snapshot.segments.len());
    for segment in snapshot.segments {
        let normalized = normalizer.normalize(&segment.text);
        if normalizer.should_drop(&normalized) {
            continue;
        }
        let pieces = if sentence_split && normalized.chars().count() > sentence_max_chars {
            split_sentences(&normalized, sentence_max_chars)
        } else {
            vec![normalized.clone()]
        };
        if pieces.len() > 1 {
            let span = segment.end_seconds - segment.start_seconds;
            for (index, piece) in pieces.iter().enumerate() {
                let mut transformed = segment.clone();
                transformed.id = if index == 0 {
                    segment.id.clone()
                } else {
                    SegmentId::new(Uuid::new_v4().to_string()).ok_or(OpsError::EmptyIdentifier)?
                };
                transformed.start_seconds =
                    segment.start_seconds + span * index as f64 / pieces.len() as f64;
                transformed.end_seconds =
                    segment.start_seconds + span * (index + 1) as f64 / pieces.len() as f64;
                transformed.text = piece.trim().to_owned();
                transformed.words.clear();
                transformed.confidence = None;
                normalized_segments.push(transformed);
            }
        } else {
            let mut transformed = segment;
            if normalized != transformed.text {
                transformed.text = normalized;
                transformed.words.clear();
                transformed.confidence = None;
            }
            normalized_segments.push(transformed);
        }
    }
    let revision_id = project.create_draft_revision_from_segments(
        &source_revision_id,
        name,
        author_label,
        &normalized_segments,
    )?;
    publish_workspace_event(
        project_path,
        WorkspaceEventKind::Revision,
        Some(revision_id.as_str().to_owned()),
    );
    Ok(revision_id)
}

/// Applies a timing-preserving text edit to a draft revision.
pub fn edit_revision_segment(
    project_path: impl AsRef<Path>,
    revision_id: &str,
    segment_id: &str,
    text: &str,
) -> Result<(), OpsError> {
    let project_path = project_path.as_ref();
    let revision_id = RevisionId::new(revision_id).ok_or(OpsError::EmptyIdentifier)?;
    let segment_id = SegmentId::new(segment_id).ok_or(OpsError::EmptyIdentifier)?;
    let mut project = ProjectStore::open(project_path)?;
    project.edit_segment_text(&revision_id, &segment_id, text)?;
    publish_workspace_event(
        project_path,
        WorkspaceEventKind::Transcript,
        Some(segment_id.as_str().to_owned()),
    );
    Ok(())
}

/// Reports the durable text-edit undo/redo state for one draft revision.
pub fn revision_edit_history_state(
    project_path: impl AsRef<Path>,
    revision_id: &str,
) -> Result<RevisionEditHistoryState, OpsError> {
    let revision_id = RevisionId::new(revision_id).ok_or(OpsError::EmptyIdentifier)?;
    let project = ProjectStore::open(project_path)?;
    Ok(project.revision_edit_history_state(&revision_id)?)
}

/// Undoes the newest persisted text edit and returns the affected segment ID.
pub fn undo_revision_edit(
    project_path: impl AsRef<Path>,
    revision_id: &str,
) -> Result<Option<SegmentId>, OpsError> {
    let project_path = project_path.as_ref();
    let revision_id = RevisionId::new(revision_id).ok_or(OpsError::EmptyIdentifier)?;
    let mut project = ProjectStore::open(project_path)?;
    let segment_id = project.undo_segment_text_edit(&revision_id)?;
    if let Some(segment_id) = &segment_id {
        publish_workspace_event(
            project_path,
            WorkspaceEventKind::Transcript,
            Some(segment_id.as_str().to_owned()),
        );
    }
    Ok(segment_id)
}

/// Redoes the next persisted text edit and returns the affected segment ID.
pub fn redo_revision_edit(
    project_path: impl AsRef<Path>,
    revision_id: &str,
) -> Result<Option<SegmentId>, OpsError> {
    let project_path = project_path.as_ref();
    let revision_id = RevisionId::new(revision_id).ok_or(OpsError::EmptyIdentifier)?;
    let mut project = ProjectStore::open(project_path)?;
    let segment_id = project.redo_segment_text_edit(&revision_id)?;
    if let Some(segment_id) = &segment_id {
        publish_workspace_event(
            project_path,
            WorkspaceEventKind::Transcript,
            Some(segment_id.as_str().to_owned()),
        );
    }
    Ok(segment_id)
}

/// Deletes one segment from a draft revision.
pub fn delete_revision_segment(
    project_path: impl AsRef<Path>,
    revision_id: &str,
    segment_id: &str,
) -> Result<(), OpsError> {
    let project_path = project_path.as_ref();
    let revision_id = RevisionId::new(revision_id).ok_or(OpsError::EmptyIdentifier)?;
    let segment_id = SegmentId::new(segment_id).ok_or(OpsError::EmptyIdentifier)?;
    let mut project = ProjectStore::open(project_path)?;
    project.delete_segment(&revision_id, &segment_id)?;
    publish_workspace_event(
        project_path,
        WorkspaceEventKind::Transcript,
        Some(segment_id.as_str().to_owned()),
    );
    Ok(())
}

/// Restores a draft segment from its immutable engine revision.
pub fn restore_engine_segment(
    project_path: impl AsRef<Path>,
    revision_id: &str,
    segment_id: &str,
) -> Result<(), OpsError> {
    let project_path = project_path.as_ref();
    let revision_id = RevisionId::new(revision_id).ok_or(OpsError::EmptyIdentifier)?;
    let segment_id = SegmentId::new(segment_id).ok_or(OpsError::EmptyIdentifier)?;
    let mut project = ProjectStore::open(project_path)?;
    project.restore_engine_segment(&revision_id, &segment_id)?;
    publish_workspace_event(
        project_path,
        WorkspaceEventKind::Transcript,
        Some(segment_id.as_str().to_owned()),
    );
    Ok(())
}

/// Splits one draft segment and returns the stable ID assigned to its right side.
pub fn split_revision_segment(
    project_path: impl AsRef<Path>,
    revision_id: &str,
    segment_id: &str,
    split_seconds: f64,
    left_text: &str,
    right_text: &str,
) -> Result<SegmentId, OpsError> {
    let project_path = project_path.as_ref();
    let revision_id = RevisionId::new(revision_id).ok_or(OpsError::EmptyIdentifier)?;
    let segment_id = SegmentId::new(segment_id).ok_or(OpsError::EmptyIdentifier)?;
    let mut project = ProjectStore::open(project_path)?;
    let right_segment_id = project.split_segment(
        &revision_id,
        &segment_id,
        split_seconds,
        left_text,
        right_text,
    )?;
    publish_workspace_event(
        project_path,
        WorkspaceEventKind::Transcript,
        Some(revision_id.as_str().to_owned()),
    );
    Ok(right_segment_id)
}

/// Merges two adjacent draft segments while retaining the left segment ID.
pub fn merge_revision_segments(
    project_path: impl AsRef<Path>,
    revision_id: &str,
    left_segment_id: &str,
    right_segment_id: &str,
) -> Result<(), OpsError> {
    let project_path = project_path.as_ref();
    let revision_id = RevisionId::new(revision_id).ok_or(OpsError::EmptyIdentifier)?;
    let left_segment_id = SegmentId::new(left_segment_id).ok_or(OpsError::EmptyIdentifier)?;
    let right_segment_id = SegmentId::new(right_segment_id).ok_or(OpsError::EmptyIdentifier)?;
    let mut project = ProjectStore::open(project_path)?;
    project.merge_segments(&revision_id, &left_segment_id, &right_segment_id)?;
    publish_workspace_event(
        project_path,
        WorkspaceEventKind::Transcript,
        Some(revision_id.as_str().to_owned()),
    );
    Ok(())
}

/// Adds a flag or note to a draft segment and returns its review item ID.
pub fn add_revision_review_item(
    project_path: impl AsRef<Path>,
    revision_id: &str,
    segment_id: &str,
    kind: &str,
    body: &str,
) -> Result<String, OpsError> {
    let project_path = project_path.as_ref();
    let revision_id = RevisionId::new(revision_id).ok_or(OpsError::EmptyIdentifier)?;
    let segment_id = SegmentId::new(segment_id).ok_or(OpsError::EmptyIdentifier)?;
    let mut project = ProjectStore::open(project_path)?;
    let item_id = project.add_review_item(&revision_id, &segment_id, kind, body)?;
    publish_workspace_event(
        project_path,
        WorkspaceEventKind::Transcript,
        Some(item_id.clone()),
    );
    Ok(item_id)
}

/// Marks one persisted review note or flag resolved or unresolved.
pub fn resolve_revision_review_item(
    project_path: impl AsRef<Path>,
    item_id: &str,
    resolved: bool,
) -> Result<(), OpsError> {
    let project_path = project_path.as_ref();
    let mut project = ProjectStore::open(project_path)?;
    project.resolve_review_item(item_id, resolved)?;
    publish_workspace_event(
        project_path,
        WorkspaceEventKind::Transcript,
        Some(item_id.to_owned()),
    );
    Ok(())
}

/// Lists notes and flags attached to one revision.
pub fn revision_review_items(
    project_path: impl AsRef<Path>,
    revision_id: &str,
) -> Result<Vec<ReviewItemSummary>, OpsError> {
    let revision_id = RevisionId::new(revision_id).ok_or(OpsError::EmptyIdentifier)?;
    Ok(ProjectStore::open(project_path)?.review_items(&revision_id)?)
}

/// Publishes one finished transcript draft.
pub fn publish_revision(project_path: impl AsRef<Path>, revision_id: &str) -> Result<(), OpsError> {
    let project_path = project_path.as_ref();
    let revision_id = RevisionId::new(revision_id).ok_or(OpsError::EmptyIdentifier)?;
    let mut project = ProjectStore::open(project_path)?;
    project.publish_revision(&revision_id)?;
    publish_workspace_event(
        project_path,
        WorkspaceEventKind::Revision,
        Some(revision_id.as_str().to_owned()),
    );
    Ok(())
}

/// Cancels one editable transcript draft and preserves it in revision history.
pub fn cancel_revision(project_path: impl AsRef<Path>, revision_id: &str) -> Result<(), OpsError> {
    let project_path = project_path.as_ref();
    let revision_id = RevisionId::new(revision_id).ok_or(OpsError::EmptyIdentifier)?;
    let mut project = ProjectStore::open(project_path)?;
    project.cancel_revision(&revision_id)?;
    publish_workspace_event(
        project_path,
        WorkspaceEventKind::Revision,
        Some(revision_id.as_str().to_owned()),
    );
    Ok(())
}
