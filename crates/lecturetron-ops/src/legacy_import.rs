//! Import of filesystem projects created by the Python application.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use lecturetron_domain::{RevisionId, Segment, SegmentId, Word};
use lecturetron_project::{
    ChunkSave, ImportedReviewItem, ImportedRevision, ProjectStore, ProjectSummary, RunStart,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::OpsError;

/// Result of importing a Python project into a new Rust project directory.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LegacyImportSummary {
    pub project: ProjectSummary,
    pub imported_sources: usize,
    pub missing_sources: Vec<PathBuf>,
    pub imported_engine_segments: usize,
    pub imported_revisions: usize,
    pub unimported_revisions: Vec<String>,
    pub imported_exports: usize,
    pub unimported_exports: Vec<String>,
    pub archived_legacy_files: usize,
}

#[derive(Deserialize)]
struct LegacyManifest {
    name: Option<String>,
    title: Option<String>,
    language: Option<String>,
    #[serde(default)]
    sources: Vec<LegacySource>,
    #[serde(default)]
    runs: Vec<LegacyRun>,
    #[serde(default)]
    revisions: Vec<LegacyRevision>,
    #[serde(default)]
    exports: Vec<LegacyExport>,
}

#[derive(Deserialize)]
struct LegacySource {
    path: String,
}

#[derive(Deserialize)]
struct LegacyRun {
    model_id: Option<String>,
}

#[derive(Deserialize)]
struct LegacyExport {
    id: Option<String>,
    revision_id: Option<String>,
    #[serde(default)]
    paths: Vec<String>,
    #[serde(default)]
    formats: Vec<String>,
    start: Option<f64>,
    end: Option<f64>,
}

#[derive(Deserialize)]
struct LegacyRevision {
    id: String,
    #[serde(default)]
    name: String,
    parent_id: Option<String>,
    author: Option<String>,
    status: Option<String>,
    #[serde(default)]
    notes: HashMap<String, Vec<String>>,
    #[serde(default)]
    flags: HashMap<String, Vec<String>>,
    #[serde(default)]
    resolved: Vec<String>,
    #[serde(default)]
    stale_segments: Vec<String>,
}

#[derive(Deserialize)]
struct LegacyTranscript {
    #[serde(default)]
    segments: Vec<LegacySegment>,
}

#[derive(Deserialize)]
struct LegacySegment {
    id: Option<String>,
    #[serde(alias = "start_seconds")]
    start: f64,
    #[serde(alias = "end_seconds")]
    end: f64,
    text: String,
    #[serde(default)]
    words: Vec<LegacyWord>,
    speaker: Option<String>,
    #[serde(alias = "language_tag")]
    language: Option<String>,
    confidence: Option<f32>,
}

#[derive(Deserialize)]
struct LegacyWord {
    #[serde(alias = "start_seconds")]
    start: f64,
    #[serde(alias = "end_seconds")]
    end: f64,
    #[serde(alias = "text")]
    word: String,
    #[serde(alias = "probability")]
    confidence: Option<f32>,
}

/// Imports a Python project without modifying its source directory.
///
/// Existing source files are copied into the new Rust project. The manifest,
/// transcript files, exports, and legacy SQLite state are retained under
/// `legacy-python/` so details not yet represented by the Rust schema remain
/// recoverable. `raw.json` becomes the immutable engine transcript when it is
/// available; otherwise `final.json` is used.
pub fn import_python_project(
    source_project: impl AsRef<Path>,
    projects_dir: impl AsRef<Path>,
) -> Result<LegacyImportSummary, OpsError> {
    let source_project = source_project.as_ref();
    let manifest_path = source_project.join("project.json");
    let manifest_data = fs::read(&manifest_path).map_err(|error| {
        OpsError::Run(format!(
            "could not read legacy project manifest {}: {error}",
            manifest_path.display()
        ))
    })?;
    let manifest: LegacyManifest = serde_json::from_slice(&manifest_data)
        .map_err(|error| OpsError::Run(format!("legacy project manifest is invalid: {error}")))?;
    let project_name = manifest
        .title
        .as_deref()
        .filter(|name| !name.trim().is_empty())
        .or(manifest.name.as_deref())
        .unwrap_or_else(|| {
            source_project
                .file_name()
                .and_then(std::ffi::OsStr::to_str)
                .unwrap_or("Imported project")
        });

    let project = ProjectStore::create(projects_dir, project_name)?;
    let project_path = project.path.clone();
    let result = (|| -> Result<LegacyImportSummary, OpsError> {
        let mut store = ProjectStore::open(&project_path)?;
        let mut imported_sources = 0;
        let mut missing_sources = Vec::new();
        for source in &manifest.sources {
            let path = Path::new(&source.path);
            let resolved = if path.is_absolute() {
                path.to_path_buf()
            } else {
                source_project.join(path)
            };
            if !resolved.is_file() {
                missing_sources.push(resolved);
                continue;
            }
            store.add_source(resolved, true)?;
            imported_sources += 1;
        }

        let transcript_path = [
            source_project.join("transcripts/raw.json"),
            source_project.join("transcripts/final.json"),
        ]
        .into_iter()
        .find(|path| path.is_file());
        let mut imported_engine_segments = 0;
        let mut engine_revision_id = None;
        if let Some(transcript_path) = transcript_path {
            let payload: LegacyTranscript = serde_json::from_slice(&fs::read(&transcript_path)?)
                .map_err(|error| {
                    OpsError::Run(format!(
                        "legacy transcript {} is invalid: {error}",
                        transcript_path.display()
                    ))
                })?;
            let segments = convert_segments(payload.segments)?;
            if !segments.is_empty() {
                let transcript_bytes = fs::read(&transcript_path)?;
                let digest = format!("{:x}", Sha256::digest(&transcript_bytes));
                let model_id = manifest
                    .runs
                    .iter()
                    .rev()
                    .find_map(|run| run.model_id.as_deref());
                let run_id = store.start_run(RunStart {
                    profile: None,
                    model_id,
                    engine_id: Some("python-import"),
                    actual_device_json: None,
                    effective_config_json: "{}",
                    source_digest: &digest,
                    plan_fingerprint: &digest,
                })?;
                let end_seconds = segments
                    .iter()
                    .map(|segment| segment.end_seconds)
                    .fold(0.0_f64, f64::max);
                store.save_chunk(
                    &run_id,
                    ChunkSave {
                        ordinal: 0,
                        start_seconds: 0.0,
                        end_seconds,
                        segments: &segments,
                        elapsed_ms: 0,
                        error: None,
                        cache_key: &digest,
                    },
                )?;
                store.finish_run(&run_id, "complete", 0, None)?;
                imported_engine_segments = segments.len();
                engine_revision_id = store
                    .runs()?
                    .into_iter()
                    .find(|run| run.id == run_id)
                    .and_then(|run| run.output_revision_id);
            }
        }

        let (imported_revisions, unimported_revisions) = match engine_revision_id.as_ref() {
            Some(engine_revision_id) => import_revisions(
                source_project,
                &manifest.revisions,
                engine_revision_id,
                &mut store,
            )?,
            None => (
                0,
                manifest
                    .revisions
                    .iter()
                    .map(|revision| revision.id.clone())
                    .collect(),
            ),
        };

        let archived_legacy_files = archive_legacy_files(source_project, &project_path)?;
        let (imported_exports, unimported_exports) = import_exports(
            source_project,
            &project_path,
            &manifest.exports,
            engine_revision_id.as_ref(),
            &mut store,
        )?;
        let mut summary = store.summary()?;
        if let Some(language) = manifest
            .language
            .filter(|language| !language.trim().is_empty())
        {
            store.set_project_language(&language)?;
            summary = store.summary()?;
        }
        Ok(LegacyImportSummary {
            project: summary,
            imported_sources,
            missing_sources,
            imported_engine_segments,
            imported_revisions,
            unimported_revisions,
            imported_exports,
            unimported_exports,
            archived_legacy_files,
        })
    })();

    if result.is_err() {
        let _ = fs::remove_dir_all(&project_path);
    }
    result
}

fn convert_segments(legacy: Vec<LegacySegment>) -> Result<Vec<Segment>, OpsError> {
    let mut used_ids = HashSet::new();
    legacy
        .into_iter()
        .enumerate()
        .map(|(index, item)| {
            let requested_id = item
                .id
                .filter(|id| !id.trim().is_empty())
                .unwrap_or_else(|| format!("legacy-segment-{index:08}"));
            let mut unique_id = requested_id.clone();
            let mut suffix = 1_u32;
            while !used_ids.insert(unique_id.clone()) {
                unique_id = format!("{requested_id}-import-{suffix}");
                suffix += 1;
            }
            let segment = Segment {
                id: SegmentId::new(unique_id).ok_or(OpsError::EmptyIdentifier)?,
                start_seconds: item.start,
                end_seconds: item.end,
                text: item.text,
                language_tag: item.language,
                speaker: item.speaker,
                confidence: item.confidence,
                words: item
                    .words
                    .into_iter()
                    .map(|word| Word {
                        text: word.word,
                        start_seconds: word.start,
                        end_seconds: word.end,
                        confidence: word.confidence,
                    })
                    .collect(),
            };
            segment.validate().map_err(|error| {
                OpsError::Run(format!("legacy transcript segment is invalid: {error}"))
            })?;
            Ok(segment)
        })
        .collect()
}

fn import_revisions(
    source_project: &Path,
    revisions: &[LegacyRevision],
    engine_revision_id: &RevisionId,
    store: &mut ProjectStore,
) -> Result<(usize, Vec<String>), OpsError> {
    let mut imported = HashMap::from([("engine".to_owned(), engine_revision_id.clone())]);
    let mut pending: Vec<&LegacyRevision> = revisions.iter().collect();
    let mut unimported = Vec::new();
    let mut imported_count = 0;

    while !pending.is_empty() {
        let mut deferred = Vec::new();
        let mut made_progress = false;
        for legacy in pending {
            if !safe_revision_id(&legacy.id) {
                unimported.push(format!("{} (invalid identifier)", legacy.id));
                continue;
            }
            if imported.contains_key(&legacy.id) {
                unimported.push(format!("{} (duplicate identifier)", legacy.id));
                continue;
            }
            let parent_key = legacy.parent_id.as_deref().unwrap_or("engine");
            let Some(parent_id) = imported.get(parent_key) else {
                deferred.push(legacy);
                continue;
            };
            let path = source_project
                .join("transcripts/revisions")
                .join(format!("{}.json", legacy.id));
            let file = match fs::read(&path) {
                Ok(file) => file,
                Err(_) => {
                    unimported.push(format!("{} (snapshot missing)", legacy.id));
                    continue;
                }
            };
            let payload: LegacyTranscript = match serde_json::from_slice(&file) {
                Ok(payload) => payload,
                Err(_) => {
                    unimported.push(format!("{} (snapshot invalid)", legacy.id));
                    continue;
                }
            };
            let segments = match convert_segments(payload.segments) {
                Ok(segments) => segments,
                Err(_) => {
                    unimported.push(format!("{} (segments invalid)", legacy.id));
                    continue;
                }
            };
            let status = match legacy.status.as_deref().unwrap_or("draft") {
                "draft" => "draft",
                "published" | "immutable" => "published",
                _ => {
                    unimported.push(format!("{} (unsupported status)", legacy.id));
                    continue;
                }
            };
            let resolved: HashSet<&str> = legacy.resolved.iter().map(String::as_str).collect();
            let segment_ids: HashMap<&str, &SegmentId> = segments
                .iter()
                .map(|segment| (segment.id.as_str(), &segment.id))
                .collect();
            let mut review_items = Vec::new();
            for (segment_id, notes) in &legacy.notes {
                if let Some(id) = segment_ids.get(segment_id.as_str()) {
                    for note in notes {
                        review_items.push(ImportedReviewItem {
                            segment_id: id,
                            kind: "note",
                            body: note,
                            resolved: resolved.contains(segment_id.as_str()),
                        });
                    }
                }
            }
            for (segment_id, flags) in &legacy.flags {
                if let Some(id) = segment_ids.get(segment_id.as_str()) {
                    for flag in flags {
                        review_items.push(ImportedReviewItem {
                            segment_id: id,
                            kind: "flag",
                            body: flag,
                            resolved: resolved.contains(segment_id.as_str()),
                        });
                    }
                }
            }
            for segment_id in &legacy.stale_segments {
                if let Some(id) = segment_ids.get(segment_id.as_str()) {
                    review_items.push(ImportedReviewItem {
                        segment_id: id,
                        kind: "alignment_stale",
                        body: "Imported word timing may be stale after a text edit.",
                        resolved: resolved.contains(segment_id.as_str()),
                    });
                }
            }
            let revision_id =
                RevisionId::new(legacy.id.clone()).ok_or(OpsError::EmptyIdentifier)?;
            store.import_revision_snapshot(ImportedRevision {
                id: &revision_id,
                parent_id: Some(parent_id),
                source_id: engine_revision_id,
                name: if legacy.name.trim().is_empty() {
                    "Imported revision"
                } else {
                    &legacy.name
                },
                author_label: legacy.author.as_deref().unwrap_or("local user"),
                status,
                segments: &segments,
                review_items: &review_items,
            })?;
            imported.insert(legacy.id.clone(), revision_id);
            imported_count += 1;
            made_progress = true;
        }
        if !made_progress {
            unimported.extend(
                deferred
                    .into_iter()
                    .map(|revision| format!("{} (parent revision unavailable)", revision.id)),
            );
            break;
        }
        pending = deferred;
    }
    Ok((imported_count, unimported))
}

fn safe_revision_id(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn import_exports(
    source_project: &Path,
    destination: &Path,
    exports: &[LegacyExport],
    engine_revision_id: Option<&RevisionId>,
    store: &mut ProjectStore,
) -> Result<(usize, Vec<String>), OpsError> {
    let native_revisions = store.revisions()?;
    let mut imported = 0;
    let mut unimported = Vec::new();
    for export in exports {
        let export_label = export.id.as_deref().unwrap_or("unnamed export");
        let revision_key = export.revision_id.as_deref().unwrap_or("engine");
        let revision_id = if revision_key == "engine" {
            engine_revision_id.cloned()
        } else {
            native_revisions
                .iter()
                .find(|revision| revision.id.as_str() == revision_key)
                .map(|revision| revision.id.clone())
        };
        let Some(revision_id) = revision_id else {
            unimported.push(format!("{export_label} (revision unavailable)"));
            continue;
        };
        if export.paths.is_empty() {
            unimported.push(format!("{export_label} (no output files)"));
            continue;
        }
        let files: Vec<String> = export
            .paths
            .iter()
            .map(|path| imported_export_path(source_project, destination, path))
            .map(|path| path.to_string_lossy().into_owned())
            .collect();
        let mut formats = export.formats.clone();
        if formats.is_empty() {
            formats = files
                .iter()
                .filter_map(|file| Path::new(file).extension()?.to_str())
                .map(|extension| extension.trim_start_matches('.').to_owned())
                .collect();
        }
        if formats.is_empty() {
            unimported.push(format!("{export_label} (formats unavailable)"));
            continue;
        }
        let range_ms = match (export.start, export.end) {
            (Some(start), Some(end)) => match (seconds_to_millis(start), seconds_to_millis(end)) {
                (Some(start), Some(end)) if end >= start => Some((start, end)),
                _ => {
                    unimported.push(format!("{export_label} (invalid time range)"));
                    continue;
                }
            },
            (None, None) => None,
            _ => {
                unimported.push(format!("{export_label} (incomplete time range)"));
                continue;
            }
        };
        let output_dir = files
            .first()
            .map(|path| {
                Path::new(path)
                    .parent()
                    .unwrap_or(destination)
                    .to_path_buf()
            })
            .unwrap_or_else(|| destination.join("legacy-python/exports"));
        let export_id = store.start_export(&revision_id, range_ms, &formats, &output_dir, "{}")?;
        let missing: Vec<&str> = files
            .iter()
            .filter(|path| !Path::new(path).is_file())
            .map(String::as_str)
            .collect();
        let error =
            (!missing.is_empty()).then_some("one or more imported export files are missing");
        store.finish_export(&export_id, &files, error)?;
        imported += 1;
    }
    Ok((imported, unimported))
}

fn imported_export_path(source_project: &Path, destination: &Path, value: &str) -> PathBuf {
    let path = Path::new(value);
    let original = if path.is_absolute() {
        path.to_path_buf()
    } else {
        source_project.join(path)
    };
    let source_root = source_project
        .canonicalize()
        .unwrap_or_else(|_| source_project.to_path_buf());
    let canonical_original = original.canonicalize().unwrap_or(original);
    if let Ok(relative) = canonical_original.strip_prefix(&source_root) {
        let archived = destination.join("legacy-python").join(relative);
        if archived.is_file() {
            return archived;
        }
    }
    canonical_original
}

fn seconds_to_millis(seconds: f64) -> Option<i64> {
    if !seconds.is_finite() || seconds < 0.0 || seconds * 1000.0 > i64::MAX as f64 {
        return None;
    }
    Some((seconds * 1000.0).round() as i64)
}

fn archive_legacy_files(source: &Path, destination: &Path) -> Result<usize, OpsError> {
    let archive = destination.join("legacy-python");
    fs::create_dir_all(&archive)?;
    let mut copied = 0;
    for relative in [
        Path::new("project.json"),
        Path::new("lecturetron.toml"),
        Path::new("state.sqlite3"),
        Path::new("state.sqlite3-wal"),
        Path::new("state.sqlite3-shm"),
    ] {
        let from = source.join(relative);
        if from.is_file() {
            let to = archive.join(relative);
            fs::copy(from, to)?;
            copied += 1;
        }
    }
    for directory in ["transcripts", "exports"] {
        let from = source.join(directory);
        if from.is_dir() {
            copied += copy_regular_tree(&from, &archive.join(directory))?;
        }
    }
    Ok(copied)
}

fn copy_regular_tree(source: &Path, destination: &Path) -> Result<usize, OpsError> {
    fs::create_dir_all(destination)?;
    let mut copied = 0;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let target = destination.join(entry.file_name());
        if file_type.is_dir() {
            copied += copy_regular_tree(&entry.path(), &target)?;
        } else if file_type.is_file() {
            fs::copy(entry.path(), target)?;
            copied += 1;
        }
    }
    Ok(copied)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn imports_audio_and_engine_transcript_without_modifying_legacy_files() {
        let root = tempfile::tempdir().expect("temporary root");
        let legacy = root.path().join("python-project");
        fs::create_dir_all(legacy.join("audio")).expect("legacy audio folder");
        fs::create_dir_all(legacy.join("transcripts/revisions")).expect("legacy transcript folder");
        fs::create_dir_all(legacy.join("exports")).expect("legacy export folder");
        let audio_path = legacy.join("audio/lecture.wav");
        fs::write(&audio_path, b"legacy audio bytes").expect("legacy audio");
        fs::write(
            legacy.join("project.json"),
            serde_json::to_vec(&serde_json::json!({
                "schema": 2,
                "name": "python-lecture",
                "title": "Persian lecture",
                "language": "fa",
                "sources": [{"path": audio_path.to_string_lossy()}],
                "runs": [{"model_id": "whisper-small"}],
                "revisions": [{
                    "id": "review-1",
                    "name": "Reviewed transcript",
                    "parent_id": "engine",
                    "author": "lecturer",
                    "status": "published",
                    "notes": {"legacy-s1": ["check technical term"]},
                    "flags": {"legacy-s1": ["doubtful"]},
                    "resolved": ["legacy-s1"],
                    "stale_segments": ["legacy-s1"]
                }],
                "exports": [{
                    "id": "export-old-1",
                    "revision_id": "review-1",
                    "paths": ["exports/lecture.srt"],
                    "formats": ["srt"],
                    "start": 0.0,
                    "end": 1.2,
                    "segment_count": 1
                }],
            }))
            .expect("manifest JSON"),
        )
        .expect("manifest written");
        let raw = serde_json::json!({
            "meta": {"model": "whisper-small"},
            "segments": [{
                "id": "legacy-s1",
                "start": 0.0,
                "end": 1.2,
                "text": "درس امروز",
                "language": "fa",
                "words": [{"start": 0.1, "end": 0.5, "word": "درس", "probability": 0.9}]
            }]
        });
        fs::write(
            legacy.join("transcripts/raw.json"),
            serde_json::to_vec(&raw).expect("raw transcript JSON"),
        )
        .expect("raw transcript written");
        let revision = serde_json::json!({
            "meta": {"revision": {"id": "review-1"}},
            "segments": [{
                "id": "legacy-s1",
                "start": 0.0,
                "end": 1.2,
                "text": "درس امروز بررسی‌شده",
                "language": "fa"
            }]
        });
        fs::write(
            legacy.join("transcripts/revisions/review-1.json"),
            serde_json::to_vec(&revision).expect("revision JSON"),
        )
        .expect("revision snapshot written");
        fs::write(
            legacy.join("exports/lecture.srt"),
            b"1\n00:00:00,000 --> 00:00:01,200\n",
        )
        .expect("export archived source");

        let summary = import_python_project(&legacy, root.path().join("rust-projects"))
            .expect("legacy project imports");

        assert_eq!(summary.project.language, "fa");
        assert_eq!(summary.imported_sources, 1);
        assert!(summary.missing_sources.is_empty());
        assert_eq!(summary.imported_engine_segments, 1);
        assert_eq!(summary.imported_revisions, 1);
        assert!(summary.unimported_revisions.is_empty());
        assert_eq!(summary.imported_exports, 1);
        assert!(summary.unimported_exports.is_empty());
        assert_eq!(summary.project.source_count, 1);
        assert!(summary.archived_legacy_files >= 4);
        let imported = ProjectStore::open(&summary.project.path).expect("Rust project opens");
        let run = imported.runs().expect("imported run history").remove(0);
        let revision_id = run.output_revision_id.expect("engine revision exists");
        let transcript = imported
            .revision_snapshot(&revision_id)
            .expect("imported transcript opens");
        assert_eq!(transcript.segments[0].id.as_str(), "legacy-s1");
        assert_eq!(transcript.segments[0].words[0].text, "درس");
        let review_id = RevisionId::new("review-1").expect("legacy revision ID");
        let reviewed = imported
            .revision_snapshot(&review_id)
            .expect("user revision imports natively");
        assert_eq!(reviewed.revision.status, "published");
        assert_eq!(reviewed.segments[0].text, "درس امروز بررسی‌شده");
        let review_items = imported
            .review_items(&review_id)
            .expect("review metadata imports");
        assert_eq!(review_items.len(), 3);
        assert!(review_items.iter().any(|item| item.kind == "note"));
        assert!(review_items.iter().any(|item| item.kind == "flag"));
        assert!(
            review_items
                .iter()
                .any(|item| item.kind == "alignment_stale")
        );
        assert!(review_items.iter().all(|item| item.resolved));
        let exports = imported.exports().expect("export history imports");
        assert_eq!(exports.len(), 1);
        assert_eq!(exports[0].state, "complete");
        assert_eq!(exports[0].revision_id, review_id);
        assert!(Path::new(&exports[0].files[0]).is_file());
        assert_eq!(
            fs::read(legacy.join("transcripts/raw.json")).expect("original transcript remains"),
            serde_json::to_vec(&raw).expect("same source serialization")
        );
        assert!(
            summary
                .project
                .path
                .join("legacy-python/transcripts/revisions/review-1.json")
                .is_file()
        );
    }

    #[test]
    fn failed_transcript_import_removes_the_partial_rust_project() {
        let root = tempfile::tempdir().expect("temporary root");
        let legacy = root.path().join("python-project");
        fs::create_dir_all(legacy.join("transcripts")).expect("transcript folder");
        fs::write(
            legacy.join("project.json"),
            br#"{"name":"broken","sources":[]}"#,
        )
        .expect("manifest written");
        fs::write(
            legacy.join("transcripts/raw.json"),
            br#"{"segments":[{"id":"bad","start":2.0,"end":1.0,"text":"invalid"}]}"#,
        )
        .expect("invalid transcript written");
        let destination = root.path().join("rust-projects");

        assert!(import_python_project(&legacy, &destination).is_err());
        assert!(
            ProjectStore::list(destination)
                .expect("projects list")
                .is_empty()
        );
    }
}
