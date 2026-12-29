use super::{OpsError, ProjectStore};
use lecturetron_domain::RunId;
use lecturetron_project::RunSummary;
use serde::Serialize;
use std::path::Path;

/// Typed chunk row for the run-center timeline and diagnostics inspector.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RunChunkSnapshot {
    pub id: String,
    pub ordinal: i64,
    pub start_ms: i64,
    pub end_ms: i64,
    pub state: String,
    pub elapsed_ms: Option<u64>,
    pub realtime_factor: Option<f64>,
    pub segment_count: Option<usize>,
    pub word_count: Option<usize>,
    pub retry_count: u64,
    pub error: Option<String>,
}

/// Persisted run metadata and chunk diagnostics for one run-center view.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RunDetailSnapshot {
    pub schema_version: u32,
    pub run: RunSummary,
    pub chunks: Vec<RunChunkSnapshot>,
}

/// Loads one run and its persisted chunk diagnostics through the shared ops layer.
pub fn run_detail_snapshot(
    project_path: impl AsRef<Path>,
    run_id: &str,
) -> Result<RunDetailSnapshot, OpsError> {
    let run_id = RunId::new(run_id).ok_or(OpsError::EmptyIdentifier)?;
    let project = ProjectStore::open(project_path)?;
    let run = project
        .runs()?
        .into_iter()
        .find(|run| run.id == run_id)
        .ok_or_else(|| OpsError::Run("requested run was not found".to_owned()))?;
    let chunks = project
        .chunks(&run_id)?
        .into_iter()
        .map(|chunk| {
            let elapsed_ms = chunk
                .diagnostics
                .as_ref()
                .and_then(|value| value.get("elapsed_ms"))
                .and_then(serde_json::Value::as_u64);
            let duration_seconds = (chunk.end_ms - chunk.start_ms).max(0) as f64 / 1000.0;
            let realtime_factor = elapsed_ms
                .filter(|_| duration_seconds > 0.0)
                .map(|elapsed| elapsed as f64 / (duration_seconds * 1000.0));
            RunChunkSnapshot {
                id: chunk.id,
                ordinal: chunk.ordinal,
                start_ms: chunk.start_ms,
                end_ms: chunk.end_ms,
                state: chunk.state,
                elapsed_ms,
                realtime_factor,
                segment_count: chunk
                    .diagnostics
                    .as_ref()
                    .and_then(|value| value.get("segment_count"))
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok()),
                word_count: chunk
                    .diagnostics
                    .as_ref()
                    .and_then(|value| value.get("word_count"))
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok()),
                retry_count: u64::try_from(chunk.attempts.saturating_sub(1)).unwrap_or_default(),
                error: chunk.error,
            }
        })
        .collect();
    Ok(RunDetailSnapshot {
        schema_version: 1,
        run,
        chunks,
    })
}

/// Reads persisted run history for a project through the shared ops boundary.
pub fn list_runs(project_path: impl AsRef<Path>) -> Result<Vec<RunSummary>, OpsError> {
    Ok(ProjectStore::open(project_path)?.runs()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::create_project;
    use lecturetron_domain::{Segment, SegmentId, Word};
    use lecturetron_project::{ChunkSave, RunStart};

    #[test]
    fn run_detail_snapshot_reports_chunk_metrics_and_retry_count() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = create_project(root.path(), "Run details").expect("project creation");
        let mut store = ProjectStore::open(&project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: Some("balanced"),
                model_id: Some("test-model"),
                model_artifact_path: None,
                engine_id: Some("fake"),
                actual_device_json: Some("{\"api\":\"cpu\"}"),
                effective_config_json: "{}",
                source_digest: "source",
                plan_fingerprint: "plan",
            })
            .expect("run starts");
        let segment = Segment {
            id: SegmentId::new("segment-1").expect("segment ID"),
            start_seconds: 0.25,
            end_seconds: 1.5,
            text: "سلام دنیا".to_owned(),
            language_tag: Some("fa".to_owned()),
            speaker: None,
            confidence: Some(0.9),
            words: vec![Word {
                text: "سلام".to_owned(),
                start_seconds: 0.25,
                end_seconds: 0.75,
                confidence: Some(0.8),
            }],
        };
        for _ in 0..2 {
            store
                .save_chunk(
                    &run_id,
                    ChunkSave {
                        ordinal: 0,
                        start_seconds: 0.0,
                        end_seconds: 2.0,
                        segments: std::slice::from_ref(&segment),
                        elapsed_ms: 1_000,
                        error: None,
                        cache_key: "chunk-key",
                    },
                )
                .expect("chunk attempt saves");
        }

        let detail = run_detail_snapshot(&project.path, run_id.as_str()).expect("run details load");
        assert_eq!(detail.run.id, run_id);
        assert_eq!(detail.chunks.len(), 1);
        assert_eq!(detail.chunks[0].elapsed_ms, Some(1_000));
        assert_eq!(detail.chunks[0].realtime_factor, Some(0.5));
        assert_eq!(detail.chunks[0].segment_count, Some(1));
        assert_eq!(detail.chunks[0].word_count, Some(1));
        assert_eq!(detail.chunks[0].retry_count, 1);
    }
}
