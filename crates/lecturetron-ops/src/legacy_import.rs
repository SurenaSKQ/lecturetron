//! Import of filesystem projects created by the Python application.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use lecturetron_domain::{Segment, SegmentId, Word};
use lecturetron_project::{ChunkSave, ProjectStore, ProjectSummary, RunStart};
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
            }
        }

        let archived_legacy_files = archive_legacy_files(source_project, &project_path)?;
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
                "revisions": [{"id": "review-1"}],
                "exports": [{"path": "exports/lecture.srt"}],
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
        fs::write(
            legacy.join("transcripts/revisions/review-1.json"),
            b"revision snapshot",
        )
        .expect("revision archived source");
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
