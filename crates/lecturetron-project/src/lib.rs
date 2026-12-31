//! Versioned local project persistence and atomic project creation.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use lecturetron_domain::{ExportId, ProjectId, RevisionId, RunId, Segment, SegmentId, SourceId};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use uuid::Uuid;

const DATABASE_NAME: &str = "project.sqlite3";
const CURRENT_SCHEMA_VERSION: u32 = 7;
const STAGING_RECOVERY_AGE: Duration = Duration::from_secs(60 * 60);

const SCHEMA_V1: &str = r#"
CREATE TABLE projects (
    id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL,
    title TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT 'fa',
    state TEXT NOT NULL DEFAULT 'pending',
    notes TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE sources (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    original_name TEXT NOT NULL,
    digest TEXT NOT NULL DEFAULT '',
    size_bytes INTEGER NOT NULL DEFAULT 0 CHECK(size_bytes >= 0),
    duration_ms INTEGER CHECK(duration_ms IS NULL OR duration_ms >= 0),
    copied INTEGER NOT NULL DEFAULT 0 CHECK(copied IN (0, 1)),
    added_at INTEGER NOT NULL
);
CREATE INDEX sources_project_idx ON sources(project_id, added_at);

CREATE TABLE runs (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    state TEXT NOT NULL,
    profile TEXT,
    model_id TEXT,
    engine_id TEXT,
    actual_device_json TEXT,
    effective_config_json TEXT NOT NULL,
    plan_fingerprint TEXT NOT NULL DEFAULT '',
    source_digest TEXT NOT NULL DEFAULT '',
    chunks_total INTEGER NOT NULL DEFAULT 0,
    chunks_done INTEGER NOT NULL DEFAULT 0,
    chunks_failed INTEGER NOT NULL DEFAULT 0,
    cache_reused INTEGER NOT NULL DEFAULT 0,
    elapsed_ms INTEGER,
    realtime_factor REAL,
    error TEXT,
    started_at INTEGER NOT NULL,
    finished_at INTEGER
);
CREATE INDEX runs_project_idx ON runs(project_id, started_at DESC);

CREATE TABLE chunks (
    id TEXT PRIMARY KEY NOT NULL,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL CHECK(ordinal >= 0),
    start_ms INTEGER NOT NULL CHECK(start_ms >= 0),
    end_ms INTEGER NOT NULL CHECK(end_ms >= start_ms),
    state TEXT NOT NULL,
    cache_key TEXT NOT NULL,
    output_json TEXT,
    diagnostics_json TEXT,
    error TEXT,
    attempts INTEGER NOT NULL DEFAULT 0 CHECK(attempts >= 0),
    UNIQUE(run_id, ordinal)
);
CREATE INDEX chunks_run_time_idx ON chunks(run_id, start_ms);

CREATE TABLE engine_segments (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    segment_id TEXT NOT NULL,
    start_ms INTEGER NOT NULL CHECK(start_ms >= 0),
    end_ms INTEGER NOT NULL CHECK(end_ms >= start_ms),
    payload_json TEXT NOT NULL,
    PRIMARY KEY(run_id, segment_id)
);
CREATE INDEX engine_segments_time_idx ON engine_segments(run_id, start_ms);

CREATE TABLE revisions (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    parent_revision_id TEXT REFERENCES revisions(id),
    source_revision_id TEXT REFERENCES revisions(id),
    source_run_id TEXT REFERENCES runs(id),
    name TEXT NOT NULL,
    author_label TEXT NOT NULL DEFAULT 'local user',
    status TEXT NOT NULL DEFAULT 'draft',
    created_at INTEGER NOT NULL,
    published_at INTEGER
);
CREATE INDEX revisions_project_idx ON revisions(project_id, created_at DESC);

CREATE TABLE revision_segments (
    revision_id TEXT NOT NULL REFERENCES revisions(id) ON DELETE CASCADE,
    segment_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK(ordinal >= 0),
    payload_json TEXT NOT NULL,
    PRIMARY KEY(revision_id, segment_id),
    UNIQUE(revision_id, ordinal)
);

CREATE TABLE review_items (
    id TEXT PRIMARY KEY NOT NULL,
    revision_id TEXT NOT NULL REFERENCES revisions(id) ON DELETE CASCADE,
    segment_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    body TEXT NOT NULL DEFAULT '',
    resolved INTEGER NOT NULL DEFAULT 0 CHECK(resolved IN (0, 1)),
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX review_items_revision_idx ON review_items(revision_id, resolved);

CREATE TABLE exports (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    revision_id TEXT NOT NULL REFERENCES revisions(id),
    start_ms INTEGER CHECK(start_ms IS NULL OR start_ms >= 0),
    end_ms INTEGER CHECK(end_ms IS NULL OR end_ms >= 0),
    formats_json TEXT NOT NULL,
    output_dir TEXT NOT NULL,
    files_json TEXT NOT NULL DEFAULT '[]',
    settings_json TEXT NOT NULL DEFAULT '{}',
    state TEXT NOT NULL DEFAULT 'pending',
    error TEXT,
    created_at INTEGER NOT NULL,
    finished_at INTEGER
);
CREATE INDEX exports_project_idx ON exports(project_id, created_at DESC);
"#;

/// A compact project row suitable for CLI and workspace lists.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProjectSummary {
    pub id: ProjectId,
    pub name: String,
    pub title: String,
    pub language: String,
    pub state: String,
    pub source_count: i64,
    pub created_at: i64,
    pub path: PathBuf,
}

/// A project source and its verified content metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SourceSummary {
    pub id: SourceId,
    pub path: String,
    pub original_name: String,
    pub digest: String,
    pub size_bytes: i64,
    pub duration_ms: Option<i64>,
    pub copied: bool,
    pub added_at: i64,
}

/// Persisted run state suitable for a run-center snapshot.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RunSummary {
    pub id: RunId,
    pub state: String,
    pub profile: Option<String>,
    pub model_id: Option<String>,
    pub model_artifact_path: Option<String>,
    pub model_artifact_digest: Option<String>,
    pub engine_id: Option<String>,
    /// JSON-encoded capabilities reported by the loaded engine and model.
    pub engine_capabilities_json: Option<String>,
    pub actual_device_json: Option<String>,
    pub effective_config_json: String,
    pub output_revision_id: Option<RevisionId>,
    pub source_digest: String,
    pub plan_fingerprint: String,
    pub chunks_total: i64,
    pub chunks_done: i64,
    pub chunks_failed: i64,
    pub cache_reused: i64,
    pub elapsed_ms: Option<i64>,
    pub error: Option<String>,
    pub started_at: i64,
    pub finished_at: Option<i64>,
    pub range_ms: Option<(i64, i64)>,
}

/// Immutable inputs captured when a run begins.
pub struct RunStart<'a> {
    pub profile: Option<&'a str>,
    pub model_id: Option<&'a str>,
    pub model_artifact_path: Option<&'a str>,
    pub engine_id: Option<&'a str>,
    pub actual_device_json: Option<&'a str>,
    pub effective_config_json: &'a str,
    pub source_digest: &'a str,
    pub plan_fingerprint: &'a str,
}

/// Inputs that must still match before a run can resume, with an optional refreshed artifact path.
pub struct RunResume<'a> {
    pub model_id: &'a str,
    pub model_artifact_path: Option<&'a str>,
    pub engine_id: &'a str,
    pub actual_device_json: &'a str,
    pub effective_config_json: &'a str,
    pub source_digest: &'a str,
    pub plan_fingerprint: &'a str,
}

struct StoredResumeIdentity {
    state: String,
    model_id: Option<String>,
    model_artifact_digest: Option<String>,
    engine_id: Option<String>,
    actual_device_json: Option<String>,
    effective_config_json: String,
    source_digest: String,
    plan_fingerprint: String,
}

/// Immutable revision metadata from the project store.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevisionSummary {
    pub id: RevisionId,
    pub parent_revision_id: Option<RevisionId>,
    pub source_revision_id: Option<RevisionId>,
    pub source_run_id: Option<RunId>,
    pub name: String,
    pub author_label: String,
    pub status: String,
    pub created_at: i64,
    pub published_at: Option<i64>,
}

/// A revision and its ordered segment snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RevisionSnapshot {
    pub revision: RevisionSummary,
    pub segments: Vec<Segment>,
}

/// Durable text-edit history availability for one draft revision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct RevisionEditHistoryState {
    pub can_undo: bool,
    pub can_redo: bool,
}

/// Review flag or note attached to a draft segment.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ReviewItemSummary {
    pub id: String,
    pub segment_id: SegmentId,
    pub kind: String,
    pub body: String,
    pub resolved: bool,
    pub created_at: i64,
    pub updated_at: i64,
}

/// Export job state and generated paths persisted in project history.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ExportSummary {
    pub id: ExportId,
    pub revision_id: RevisionId,
    pub start_ms: Option<i64>,
    pub end_ms: Option<i64>,
    pub formats: Vec<String>,
    pub output_dir: String,
    pub settings_json: String,
    pub files: Vec<String>,
    pub state: String,
    pub error: Option<String>,
    pub created_at: i64,
    pub finished_at: Option<i64>,
}

/// One durable chunk result supplied by the run orchestrator.
pub struct ChunkSave<'a> {
    pub ordinal: u32,
    pub start_seconds: f64,
    pub end_seconds: f64,
    pub segments: &'a [Segment],
    pub elapsed_ms: u64,
    pub error: Option<&'a str>,
    pub cache_key: &'a str,
}

/// Completed chunk payloads in the order stored by the project journal.
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkTranscript {
    pub ordinal: u32,
    pub segments: Vec<Segment>,
}

/// Review note or flag supplied while importing a transcript revision.
pub struct ImportedReviewItem<'a> {
    pub segment_id: &'a SegmentId,
    pub kind: &'a str,
    pub body: &'a str,
    pub resolved: bool,
}

/// Existing revision snapshot supplied by the migration layer.
pub struct ImportedRevision<'a> {
    pub id: &'a RevisionId,
    pub parent_id: Option<&'a RevisionId>,
    pub source_id: &'a RevisionId,
    pub name: &'a str,
    pub author_label: &'a str,
    pub status: &'a str,
    pub segments: &'a [Segment],
    pub review_items: &'a [ImportedReviewItem<'a>],
}

/// Summary fields from a historical run that is being migrated.
pub struct ImportedRun<'a> {
    pub id: &'a str,
    pub state: &'a str,
    pub model_id: Option<&'a str>,
    pub actual_device_json: Option<&'a str>,
    pub source_digest: &'a str,
    pub plan_fingerprint: &'a str,
    pub chunks_total: i64,
    pub chunks_done: i64,
    pub chunks_failed: i64,
    pub cache_reused: i64,
    pub elapsed_ms: Option<i64>,
    pub realtime_factor: Option<f64>,
    pub error: Option<&'a str>,
    pub started_at: i64,
    pub finished_at: Option<i64>,
}

/// One imported run chunk with its original diagnostics payload.
pub struct ImportedChunk<'a> {
    pub run_id: &'a RunId,
    pub chunk_id: &'a str,
    pub ordinal: u32,
    pub start_seconds: f64,
    pub end_seconds: f64,
    pub state: &'a str,
    pub cache_key: &'a str,
    pub diagnostics_json: &'a str,
    pub error: Option<&'a str>,
    pub attempts: i64,
}

/// Persisted chunk timing and diagnostics for a run-center view.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ChunkSummary {
    pub id: String,
    pub ordinal: i64,
    pub start_ms: i64,
    pub end_ms: i64,
    pub state: String,
    pub diagnostics: Option<serde_json::Value>,
    pub error: Option<String>,
    pub attempts: i64,
}

/// Errors from project creation, discovery, and schema migration.
#[derive(Debug, Error)]
pub enum ProjectError {
    #[error("project name cannot be empty")]
    EmptyName,
    #[error("project store is missing at {0}")]
    MissingProject(PathBuf),
    #[error("{0} is a Python project and must be imported before Rust can open it")]
    LegacyProject(PathBuf),
    #[error("project schema {found} is newer than supported schema {supported}")]
    NewerSchema { found: u32, supported: u32 },
    #[error("project database contains an invalid identifier")]
    InvalidIdentifier,
    #[error("source file does not exist or is not a file: {0}")]
    InvalidSource(PathBuf),
    #[error("replacement audio does not match the saved source digest")]
    SourceContentMismatch,
    #[error("source file size exceeds the project store limit")]
    SourceTooLarge,
    #[error("source duration cannot be negative")]
    InvalidSourceDuration,
    #[error("run record contains invalid transcript data: {0}")]
    InvalidRunData(String),
    #[error("system clock returned a time before the Unix epoch")]
    InvalidClock,
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Database(#[from] rusqlite::Error),
}

/// An open project database and its containing directory.
pub struct ProjectStore {
    path: PathBuf,
    connection: Connection,
}

impl ProjectStore {
    /// Creates a complete project in a temporary sibling directory, then publishes it by rename.
    pub fn create(root: impl AsRef<Path>, name: &str) -> Result<ProjectSummary, ProjectError> {
        Self::create_with_staging_hook(root, name, |_| Ok(()))
    }

    fn create_with_staging_hook<F>(
        root: impl AsRef<Path>,
        name: &str,
        before_publish: F,
    ) -> Result<ProjectSummary, ProjectError>
    where
        F: FnOnce(&Path) -> Result<(), ProjectError>,
    {
        let name = name.trim();
        if name.is_empty() {
            return Err(ProjectError::EmptyName);
        }
        let root = root.as_ref();
        fs::create_dir_all(root)?;
        recover_stale_project_staging(root)?;
        let id = Uuid::new_v4().to_string();
        let project_id = ProjectId::new(id.clone()).ok_or(ProjectError::InvalidIdentifier)?;
        let staging = root.join(format!(".creating-{id}"));
        let destination = root.join(format!("project-{id}"));
        fs::create_dir(&staging)?;
        let mut staging_guard = StagingDirGuard::new(staging.clone());
        for folder in ["audio", "transcripts", "exports", "logs"] {
            fs::create_dir(staging.join(folder))?;
        }

        let now = unix_time()?;
        let database_path = staging.join(DATABASE_NAME);
        let mut connection = open_connection(&database_path)?;
        migrate(&mut connection)?;
        connection.execute(
            "INSERT INTO projects(id, name, title, language, state, created_at, updated_at) \
             VALUES(?1, ?2, ?2, 'fa', 'pending', ?3, ?3)",
            params![project_id.as_str(), name, now],
        )?;
        connection
            .close()
            .map_err(|(_, error)| ProjectError::Database(error))?;
        before_publish(&staging)?;
        if let Err(error) = fs::rename(&staging, &destination) {
            return Err(ProjectError::Io(error));
        }
        staging_guard.commit();

        Self::open(&destination)?.summary()
    }

    /// Opens a Rust project without treating a Python manifest as an empty database.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ProjectError> {
        let path = path.as_ref();
        let database_path = path.join(DATABASE_NAME);
        if !database_path.is_file() {
            if path.join("project.json").is_file() {
                return Err(ProjectError::LegacyProject(path.to_path_buf()));
            }
            return Err(ProjectError::MissingProject(path.to_path_buf()));
        }
        let mut connection = open_connection(&database_path)?;
        migrate(&mut connection)?;
        Ok(Self {
            path: path.to_path_buf(),
            connection,
        })
    }

    /// Lists valid Rust projects directly under a projects directory.
    pub fn list(root: impl AsRef<Path>) -> Result<Vec<ProjectSummary>, ProjectError> {
        let root = root.as_ref();
        if !root.is_dir() {
            return Ok(Vec::new());
        }
        recover_stale_project_staging(root)?;
        let mut projects = Vec::new();
        for entry in fs::read_dir(root)? {
            let path = entry?.path();
            if path.is_dir() && path.join(DATABASE_NAME).is_file() {
                projects.push(Self::open(&path)?.summary()?);
            }
        }
        projects.sort_by(|left, right| {
            left.created_at
                .cmp(&right.created_at)
                .then_with(|| left.name.cmp(&right.name))
        });
        Ok(projects)
    }

    /// Returns the project's current schema version.
    pub fn schema_version(&self) -> Result<u32, ProjectError> {
        let version: u32 = self
            .connection
            .query_row("PRAGMA user_version", [], |row| row.get(0))?;
        Ok(version)
    }

    /// Returns the on-disk directory for this project.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Updates the transcript language for an imported or edited project.
    pub fn set_project_language(&mut self, language: &str) -> Result<(), ProjectError> {
        let language = language.trim();
        if language.is_empty() {
            return Err(ProjectError::InvalidRunData(
                "project language cannot be empty".to_owned(),
            ));
        }
        self.connection.execute(
            "UPDATE projects SET language=?1, updated_at=?2 WHERE id=(SELECT id FROM projects LIMIT 1)",
            params![language, unix_time()?],
        )?;
        Ok(())
    }

    /// Returns the project's complete effective-configuration override JSON.
    pub fn project_config_json(&self) -> Result<String, ProjectError> {
        self.connection
            .query_row("SELECT config_json FROM projects LIMIT 1", [], |row| {
                row.get(0)
            })
            .optional()?
            .ok_or_else(|| ProjectError::MissingProject(self.path.clone()))
    }

    /// Saves validated JSON for the project's effective-configuration override.
    pub fn set_project_config_json(&mut self, config_json: &str) -> Result<(), ProjectError> {
        let value: serde_json::Value = serde_json::from_str(config_json)
            .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
        if !value.is_object() {
            return Err(ProjectError::InvalidRunData(
                "project configuration must be a JSON object".to_owned(),
            ));
        }
        self.connection.execute(
            "UPDATE projects SET config_json=?1, updated_at=?2",
            params![config_json, unix_time()?],
        )?;
        Ok(())
    }

    /// Imports one historical run summary while preserving its stable ID.
    pub fn import_run_summary(&mut self, run: ImportedRun<'_>) -> Result<(), ProjectError> {
        if run.id.trim().is_empty()
            || run.state.trim().is_empty()
            || run.chunks_total < 0
            || run.chunks_done < 0
            || run.chunks_failed < 0
            || run.cache_reused < 0
            || run.elapsed_ms.is_some_and(|elapsed| elapsed < 0)
            || run
                .realtime_factor
                .is_some_and(|factor| !factor.is_finite() || factor < 0.0)
        {
            return Err(ProjectError::InvalidRunData(
                "imported run summary contains invalid values".to_owned(),
            ));
        }
        let project_id = self.summary()?.id;
        self.connection.execute(
            "INSERT INTO runs(id, project_id, state, model_id, engine_id, actual_device_json, \
             effective_config_json, plan_fingerprint, source_digest, chunks_total, chunks_done, \
             chunks_failed, cache_reused, elapsed_ms, realtime_factor, error, started_at, finished_at) \
             VALUES(?1, ?2, ?3, ?4, 'python-import', ?5, '{}', ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
            params![
                run.id,
                project_id.as_str(),
                run.state,
                run.model_id,
                run.actual_device_json,
                run.plan_fingerprint,
                run.source_digest,
                run.chunks_total,
                run.chunks_done,
                run.chunks_failed,
                run.cache_reused,
                run.elapsed_ms,
                run.realtime_factor,
                run.error,
                run.started_at,
                run.finished_at
            ],
        )?;
        Ok(())
    }

    /// Imports one legacy chunk diagnostic without making it eligible for cache reuse.
    pub fn import_chunk_diagnostic(
        &mut self,
        chunk: ImportedChunk<'_>,
    ) -> Result<(), ProjectError> {
        if !chunk.start_seconds.is_finite()
            || !chunk.end_seconds.is_finite()
            || chunk.start_seconds < 0.0
            || chunk.end_seconds < chunk.start_seconds
            || chunk.attempts < 0
            || chunk.chunk_id.trim().is_empty()
            || chunk.state.trim().is_empty()
        {
            return Err(ProjectError::InvalidRunData(
                "imported chunk diagnostic contains invalid values".to_owned(),
            ));
        }
        let _: serde_json::Value = serde_json::from_str(chunk.diagnostics_json)
            .map_err(|error| ProjectError::InvalidRunData(error.to_string()))?;
        let project_id = self.summary()?.id;
        let exists: bool = self.connection.query_row(
            "SELECT EXISTS(SELECT 1 FROM runs WHERE id=?1 AND project_id=?2)",
            params![chunk.run_id.as_str(), project_id.as_str()],
            |row| row.get(0),
        )?;
        if !exists {
            return Err(ProjectError::InvalidRunData(
                "imported chunk run does not belong to this project".to_owned(),
            ));
        }
        let id = format!("{}:legacy:{}", chunk.run_id.as_str(), chunk.chunk_id);
        self.connection.execute(
            "INSERT INTO chunks(id, run_id, ordinal, start_ms, end_ms, state, cache_key, \
             output_json, diagnostics_json, error, attempts) \
             VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, NULL, ?8, ?9, ?10)",
            params![
                id,
                chunk.run_id.as_str(),
                i64::from(chunk.ordinal),
                seconds_to_millis(chunk.start_seconds)?,
                seconds_to_millis(chunk.end_seconds)?,
                chunk.state,
                chunk.cache_key,
                chunk.diagnostics_json,
                chunk.error,
                chunk.attempts
            ],
        )?;
        Ok(())
    }

    /// Loads persisted chunk diagnostics in audio order.
    pub fn chunks(&self, run_id: &RunId) -> Result<Vec<ChunkSummary>, ProjectError> {
        let mut statement = self.connection.prepare(
            "SELECT id, ordinal, start_ms, end_ms, state, diagnostics_json, error, attempts \
             FROM chunks WHERE run_id=?1 ORDER BY ordinal",
        )?;
        let rows = statement.query_map([run_id.as_str()], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, i64>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, Option<String>>(5)?,
                row.get::<_, Option<String>>(6)?,
                row.get::<_, i64>(7)?,
            ))
        })?;
        rows.map(|row| {
            let (id, ordinal, start_ms, end_ms, state, diagnostics_json, error, attempts) = row?;
            let diagnostics = diagnostics_json
                .map(|payload| {
                    serde_json::from_str(&payload)
                        .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))
                })
                .transpose()?;
            Ok(ChunkSummary {
                id,
                ordinal,
                start_ms,
                end_ms,
                state,
                diagnostics,
                error,
                attempts,
            })
        })
        .collect()
    }

    /// Adds a source by copying it into the project or recording its canonical path.
    pub fn add_source(
        &mut self,
        source_path: impl AsRef<Path>,
        copy_into_project: bool,
    ) -> Result<SourceSummary, ProjectError> {
        let source_path = source_path.as_ref();
        if !source_path.is_file() {
            return Err(ProjectError::InvalidSource(source_path.to_path_buf()));
        }
        let canonical = source_path.canonicalize()?;
        let original_name = source_path
            .file_name()
            .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
        let source_id =
            SourceId::new(Uuid::new_v4().to_string()).ok_or(ProjectError::InvalidIdentifier)?;
        let added_at = unix_time()?;
        let project_id = self.summary()?.id;

        let (stored_path, digest, size) = if copy_into_project {
            self.copy_source_into_project(&canonical, &source_id)?
        } else {
            let (digest, size) = digest_file(&canonical)?;
            (canonical.to_string_lossy().into_owned(), digest, size)
        };
        let size_bytes = i64::try_from(size).map_err(|_| ProjectError::SourceTooLarge)?;

        let insert = (|| -> Result<(), ProjectError> {
            let transaction = self.connection.transaction()?;
            transaction.execute(
                "INSERT INTO sources(id, project_id, path, original_name, digest, size_bytes, \
                 duration_ms, copied, added_at) \
                 VALUES(?1, ?2, ?3, ?4, ?5, ?6, NULL, ?7, ?8)",
                params![
                    source_id.as_str(),
                    project_id.as_str(),
                    stored_path,
                    original_name,
                    digest,
                    size_bytes,
                    copy_into_project,
                    added_at
                ],
            )?;
            transaction.execute(
                "UPDATE projects SET updated_at = ?1 WHERE id = ?2",
                params![added_at, project_id.as_str()],
            )?;
            transaction.commit()?;
            Ok(())
        })();
        if let Err(error) = insert {
            if copy_into_project {
                let copied_path = self.path.join(&stored_path);
                let _ = fs::remove_file(copied_path);
            }
            return Err(error);
        }

        Ok(SourceSummary {
            id: source_id,
            path: stored_path,
            original_name,
            digest,
            size_bytes,
            duration_ms: None,
            copied: copy_into_project,
            added_at,
        })
    }

    /// Stores the duration measured by the streaming audio analyzer.
    ///
    /// Returns `true` only when a source record changed, so callers can avoid
    /// publishing redundant workspace events during repeated analysis.
    pub fn set_source_duration_ms(
        &mut self,
        source_id: &SourceId,
        duration_ms: i64,
    ) -> Result<bool, ProjectError> {
        if duration_ms < 0 {
            return Err(ProjectError::InvalidSourceDuration);
        }
        let updated_at = unix_time()?;
        let transaction = self.connection.transaction()?;
        let changed = transaction.execute(
            "UPDATE sources SET duration_ms = ?1 WHERE id = ?2 \
             AND project_id = (SELECT id FROM projects LIMIT 1) \
             AND (duration_ms IS NULL OR duration_ms != ?1)",
            params![duration_ms, source_id.as_str()],
        )?;
        if changed > 0 {
            transaction.execute(
                "UPDATE projects SET updated_at = ?1 WHERE id = (SELECT id FROM projects LIMIT 1)",
                [updated_at],
            )?;
        }
        transaction.commit()?;
        Ok(changed > 0)
    }

    /// Reconnects a missing source to byte-identical audio while keeping its stable ID.
    /// Copied sources are restored inside the project; referenced sources retain a canonical path.
    pub fn relink_source(
        &mut self,
        source_id: &SourceId,
        replacement_path: impl AsRef<Path>,
    ) -> Result<SourceSummary, ProjectError> {
        let replacement_path = replacement_path.as_ref();
        if !replacement_path.is_file() {
            return Err(ProjectError::InvalidSource(replacement_path.to_path_buf()));
        }
        let canonical = replacement_path.canonicalize()?;
        let existing = self
            .sources()?
            .into_iter()
            .find(|source| source.id == *source_id)
            .ok_or(ProjectError::InvalidIdentifier)?;
        let (digest, size) = digest_file(&canonical)?;
        if digest != existing.digest {
            return Err(ProjectError::SourceContentMismatch);
        }
        let size_bytes = i64::try_from(size).map_err(|_| ProjectError::SourceTooLarge)?;
        let updated_at = unix_time()?;

        let (stored_path, copied_destination) = if existing.copied {
            let (stored_path, copied_digest, copied_size) =
                self.copy_source_into_project(&canonical, &existing.id)?;
            if copied_digest != existing.digest || copied_size != size {
                let _ = fs::remove_file(self.path.join(&stored_path));
                return Err(ProjectError::SourceContentMismatch);
            }
            (stored_path, true)
        } else {
            (canonical.to_string_lossy().into_owned(), false)
        };
        let update = (|| -> Result<(), ProjectError> {
            let transaction = self.connection.transaction()?;
            let changed = transaction.execute(
                "UPDATE sources SET path = ?1, size_bytes = ?2 WHERE id = ?3 \
                 AND project_id = (SELECT id FROM projects LIMIT 1)",
                params![stored_path, size_bytes, source_id.as_str()],
            )?;
            if changed != 1 {
                return Err(ProjectError::InvalidIdentifier);
            }
            transaction.execute(
                "UPDATE projects SET updated_at = ?1 WHERE id = (SELECT id FROM projects LIMIT 1)",
                [updated_at],
            )?;
            transaction.commit()?;
            Ok(())
        })();
        if let Err(error) = update {
            if copied_destination {
                let _ = fs::remove_file(self.path.join(&stored_path));
            }
            return Err(error);
        }

        Ok(SourceSummary {
            path: stored_path,
            size_bytes,
            ..existing
        })
    }

    /// Returns every source attached to this project in insertion order.
    pub fn sources(&self) -> Result<Vec<SourceSummary>, ProjectError> {
        let mut statement = self.connection.prepare(
            "SELECT id, path, original_name, digest, size_bytes, duration_ms, copied, added_at \
             FROM sources WHERE project_id = (SELECT id FROM projects LIMIT 1) \
             ORDER BY added_at, id",
        )?;
        let rows = statement.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, i64>(4)?,
                row.get::<_, Option<i64>>(5)?,
                row.get::<_, bool>(6)?,
                row.get::<_, i64>(7)?,
            ))
        })?;
        let mut sources = Vec::new();
        for row in rows {
            let (id, path, original_name, digest, size_bytes, duration_ms, copied, added_at) = row?;
            sources.push(SourceSummary {
                id: SourceId::new(id).ok_or(ProjectError::InvalidIdentifier)?,
                path,
                original_name,
                digest,
                size_bytes,
                duration_ms,
                copied,
                added_at,
            });
        }
        Ok(sources)
    }

    /// Creates a durable running record with the exact effective configuration.
    pub fn start_run(&mut self, input: RunStart<'_>) -> Result<RunId, ProjectError> {
        self.start_run_with_range(input, None)
    }

    /// Creates a durable run scoped to an optional absolute source time range.
    pub fn start_run_with_range(
        &mut self,
        input: RunStart<'_>,
        range_ms: Option<(i64, i64)>,
    ) -> Result<RunId, ProjectError> {
        self.start_run_with_range_and_artifact_digest(input, range_ms, None)
    }

    /// Creates a durable run and records the digest of the exact model artifact used.
    pub fn start_run_with_range_and_artifact_digest(
        &mut self,
        input: RunStart<'_>,
        range_ms: Option<(i64, i64)>,
        model_artifact_digest: Option<&str>,
    ) -> Result<RunId, ProjectError> {
        self.start_run_with_capabilities(input, range_ms, model_artifact_digest, None)
    }

    /// Creates a run with the resolved model/runtime capabilities captured alongside its inputs.
    pub fn start_run_with_capabilities(
        &mut self,
        input: RunStart<'_>,
        range_ms: Option<(i64, i64)>,
        model_artifact_digest: Option<&str>,
        engine_capabilities_json: Option<&str>,
    ) -> Result<RunId, ProjectError> {
        if range_ms.is_some_and(|(start, end)| start < 0 || end <= start) {
            return Err(ProjectError::InvalidRunData(
                "run range must have non-negative start and end after start".to_owned(),
            ));
        }
        if model_artifact_digest.is_some_and(|digest| !is_sha256_digest(digest)) {
            return Err(ProjectError::InvalidRunData(
                "model artifact digest must be a 64-character SHA-256 value".to_owned(),
            ));
        }
        if let Some(device) = input.actual_device_json {
            let _: serde_json::Value = serde_json::from_str(device)
                .map_err(|error| ProjectError::InvalidRunData(error.to_string()))?;
        }
        if let Some(capabilities) = engine_capabilities_json {
            let _: serde_json::Value = serde_json::from_str(capabilities)
                .map_err(|error| ProjectError::InvalidRunData(error.to_string()))?;
        }
        let _: serde_json::Value = serde_json::from_str(input.effective_config_json)
            .map_err(|error| ProjectError::InvalidRunData(error.to_string()))?;
        let id = RunId::new(Uuid::new_v4().to_string()).ok_or(ProjectError::InvalidIdentifier)?;
        let now = unix_time()?;
        let project_id = self.summary()?.id;
        self.connection.execute(
            "INSERT INTO runs(id, project_id, state, profile, model_id, model_artifact_path, model_artifact_digest, engine_id, \
             engine_capabilities_json, actual_device_json, effective_config_json, plan_fingerprint, source_digest, started_at, \
             range_start_ms, range_end_ms) \
             VALUES(?1, ?2, 'running', ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
            params![
                id.as_str(),
                project_id.as_str(),
                input.profile,
                input.model_id,
                input.model_artifact_path,
                model_artifact_digest,
                input.engine_id,
                engine_capabilities_json,
                input.actual_device_json,
                input.effective_config_json,
                input.plan_fingerprint,
                input.source_digest,
                now,
                range_ms.map(|range| range.0),
                range_ms.map(|range| range.1)
            ],
        )?;
        Ok(id)
    }

    /// Reopens an interrupted or failed run only when every input fingerprint matches.
    pub fn resume_run(&mut self, run_id: &RunId, input: RunResume<'_>) -> Result<(), ProjectError> {
        self.resume_run_with_artifact_digest(run_id, input, None)
    }

    /// Resumes a matching run and records the exact artifact digest used for retry.
    pub fn resume_run_with_artifact_digest(
        &mut self,
        run_id: &RunId,
        input: RunResume<'_>,
        model_artifact_digest: Option<&str>,
    ) -> Result<(), ProjectError> {
        if model_artifact_digest.is_some_and(|digest| !is_sha256_digest(digest)) {
            return Err(ProjectError::InvalidRunData(
                "model artifact digest must be a 64-character SHA-256 value".to_owned(),
            ));
        }
        let stored = self
            .connection
            .query_row(
                "SELECT state, model_id, model_artifact_digest, engine_id, actual_device_json, effective_config_json, \
                 source_digest, plan_fingerprint FROM runs WHERE id=?1 AND \
                 project_id=(SELECT id FROM projects LIMIT 1)",
                [run_id.as_str()],
                |row| {
                    Ok(StoredResumeIdentity {
                        state: row.get(0)?,
                        model_id: row.get(1)?,
                        model_artifact_digest: row.get(2)?,
                        engine_id: row.get(3)?,
                        actual_device_json: row.get(4)?,
                        effective_config_json: row.get(5)?,
                        source_digest: row.get(6)?,
                        plan_fingerprint: row.get(7)?,
                    })
                },
            )
            .optional()?;
        let Some(stored) = stored else {
            return Err(ProjectError::InvalidRunData(
                "run was not found in this project".to_owned(),
            ));
        };
        if !matches!(
            stored.state.as_str(),
            "running" | "failed" | "paused" | "cancelled"
        ) || stored.model_id.as_deref() != Some(input.model_id)
            || stored
                .model_artifact_digest
                .as_deref()
                .is_some_and(|stored_digest| Some(stored_digest) != model_artifact_digest)
            || stored.engine_id.as_deref() != Some(input.engine_id)
            || stored.actual_device_json.as_deref() != Some(input.actual_device_json)
            || stored.effective_config_json != input.effective_config_json
            || stored.source_digest != input.source_digest
            || stored.plan_fingerprint != input.plan_fingerprint
        {
            return Err(ProjectError::InvalidRunData(
                "run inputs changed or the run is already complete".to_owned(),
            ));
        }
        self.connection.execute(
            "UPDATE runs SET state='running', error=NULL, finished_at=NULL, \
             model_artifact_path=COALESCE(?2, model_artifact_path), \
             model_artifact_digest=COALESCE(?3, model_artifact_digest) WHERE id=?1",
            params![
                run_id.as_str(),
                input.model_artifact_path,
                model_artifact_digest
            ],
        )?;
        Ok(())
    }

    /// Marks a matching completed chunk as reused and increments run diagnostics.
    pub fn reuse_chunk_if_match(
        &mut self,
        run_id: &RunId,
        ordinal: u32,
        cache_key: &str,
    ) -> Result<bool, ProjectError> {
        let transaction = self.connection.transaction()?;
        let matches: bool = transaction.query_row(
            "SELECT EXISTS(SELECT 1 FROM chunks WHERE run_id=?1 AND ordinal=?2 \
             AND state='complete' AND cache_key=?3)",
            params![run_id.as_str(), i64::from(ordinal), cache_key],
            |row| row.get(0),
        )?;
        if matches {
            let changed = transaction.execute(
                "UPDATE runs SET cache_reused=cache_reused+1 WHERE id=?1 AND state='running'",
                [run_id.as_str()],
            )?;
            if changed != 1 {
                return Err(ProjectError::InvalidRunData(
                    "only a running job can reuse a chunk".to_owned(),
                ));
            }
        }
        transaction.commit()?;
        Ok(matches)
    }

    /// Counts immutable engine segments stored for one run.
    pub fn engine_segment_count(&self, run_id: &RunId) -> Result<usize, ProjectError> {
        let count: i64 = self.connection.query_row(
            "SELECT COUNT(*) FROM engine_segments WHERE run_id=?1",
            [run_id.as_str()],
            |row| row.get(0),
        )?;
        usize::try_from(count).map_err(|_| {
            ProjectError::InvalidRunData("segment count is outside the supported range".to_owned())
        })
    }

    /// Reads the durable raw output for completed chunks in ordinal order.
    pub fn chunk_transcripts(&self, run_id: &RunId) -> Result<Vec<ChunkTranscript>, ProjectError> {
        let mut statement = self.connection.prepare(
            "SELECT ordinal, output_json FROM chunks WHERE run_id=?1 AND state='complete' \
             AND output_json IS NOT NULL ORDER BY ordinal",
        )?;
        let rows = statement.query_map([run_id.as_str()], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
        })?;
        rows.map(|row| -> Result<ChunkTranscript, ProjectError> {
            let (ordinal, output_json) = row?;
            let ordinal = u32::try_from(ordinal).map_err(|_| {
                ProjectError::InvalidRunData(
                    "chunk ordinal is outside the supported range".to_owned(),
                )
            })?;
            let segments = serde_json::from_str(&output_json)
                .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
            Ok(ChunkTranscript { ordinal, segments })
        })
        .collect()
    }

    /// Atomically saves one completed or failed chunk and its engine segments.
    pub fn save_chunk(&mut self, run_id: &RunId, chunk: ChunkSave<'_>) -> Result<(), ProjectError> {
        self.save_chunk_with_oom_retries(run_id, chunk, 0)
    }

    /// Atomically saves one chunk and records bounded in-memory OOM recovery attempts.
    pub fn save_chunk_with_oom_retries(
        &mut self,
        run_id: &RunId,
        chunk: ChunkSave<'_>,
        oom_retry_count: u32,
    ) -> Result<(), ProjectError> {
        self.save_chunk_with_oom_retries_and_hook(run_id, chunk, oom_retry_count, || Ok(()))
    }

    fn save_chunk_with_oom_retries_and_hook<F>(
        &mut self,
        run_id: &RunId,
        chunk: ChunkSave<'_>,
        oom_retry_count: u32,
        mut after_segment_insert: F,
    ) -> Result<(), ProjectError>
    where
        F: FnMut() -> Result<(), ProjectError>,
    {
        if !chunk.start_seconds.is_finite()
            || !chunk.end_seconds.is_finite()
            || chunk.start_seconds < 0.0
            || chunk.end_seconds < chunk.start_seconds
        {
            return Err(ProjectError::InvalidRunData(
                "chunk time interval is invalid".to_owned(),
            ));
        }
        for segment in chunk.segments {
            segment
                .validate()
                .map_err(|validation| ProjectError::InvalidRunData(validation.to_string()))?;
        }
        let output_json = serde_json::to_string(chunk.segments)
            .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
        let diagnostics_json = serde_json::to_string(&serde_json::json!({
            "elapsed_ms": chunk.elapsed_ms,
            "segment_count": chunk.segments.len(),
            "word_count": chunk.segments.iter().map(|segment| segment.words.len()).sum::<usize>(),
            "oom_retry_count": oom_retry_count,
        }))
        .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
        let chunk_id = format!("{}:{}", run_id.as_str(), chunk.ordinal);
        let start_ms = seconds_to_millis(chunk.start_seconds)?;
        let end_ms = seconds_to_millis(chunk.end_seconds)?;
        let transaction = self.connection.transaction()?;
        let run_state = transaction
            .query_row(
                "SELECT state FROM runs WHERE id=?1",
                [run_id.as_str()],
                |row| row.get::<_, String>(0),
            )
            .optional()?;
        if run_state.as_deref() != Some("running") {
            return Err(ProjectError::InvalidRunData(
                "chunk can only be saved to a running job".to_owned(),
            ));
        }
        let prior_output = transaction
            .query_row(
                "SELECT output_json FROM chunks WHERE run_id=?1 AND ordinal=?2",
                params![run_id.as_str(), i64::from(chunk.ordinal)],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()?
            .flatten();
        if let Some(prior_output) = prior_output {
            let prior_segments: Vec<Segment> = serde_json::from_str(&prior_output)
                .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
            for segment in prior_segments {
                transaction.execute(
                    "DELETE FROM engine_segments WHERE run_id=?1 AND segment_id=?2",
                    params![run_id.as_str(), segment.id.as_str()],
                )?;
            }
        }
        transaction.execute(
            "INSERT INTO chunks(id, run_id, ordinal, start_ms, end_ms, state, cache_key, \
             output_json, diagnostics_json, error, attempts) \
             VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 1) \
             ON CONFLICT(run_id, ordinal) DO UPDATE SET start_ms=excluded.start_ms, \
             end_ms=excluded.end_ms, state=excluded.state, output_json=excluded.output_json, \
             cache_key=excluded.cache_key, diagnostics_json=excluded.diagnostics_json, error=excluded.error, \
             attempts=chunks.attempts+1",
            params![
                chunk_id,
                run_id.as_str(),
                i64::from(chunk.ordinal),
                start_ms,
                end_ms,
                if chunk.error.is_some() {
                    "failed"
                } else {
                    "complete"
                },
                chunk.cache_key,
                output_json,
                diagnostics_json,
                chunk.error
            ],
        )?;
        for segment in chunk.segments {
            let payload = serde_json::to_string(segment)
                .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
            transaction.execute(
                "INSERT INTO engine_segments(run_id, segment_id, start_ms, end_ms, payload_json) \
                 VALUES(?1, ?2, ?3, ?4, ?5) ON CONFLICT(run_id, segment_id) DO UPDATE SET \
                 start_ms=excluded.start_ms, end_ms=excluded.end_ms, payload_json=excluded.payload_json",
                params![
                    run_id.as_str(),
                    segment.id.as_str(),
                    seconds_to_millis(segment.start_seconds)?,
                    seconds_to_millis(segment.end_seconds)?,
                    payload
                ],
            )?;
            after_segment_insert()?;
        }
        transaction.execute(
            "UPDATE runs SET chunks_total = MAX(chunks_total, ?1), \
             chunks_done = (SELECT COUNT(*) FROM chunks WHERE run_id=?2 AND state='complete'), \
             chunks_failed = (SELECT COUNT(*) FROM chunks WHERE run_id=?2 AND state='failed') \
             WHERE id=?2",
            params![i64::from(chunk.ordinal) + 1, run_id.as_str()],
        )?;
        transaction.commit()?;
        Ok(())
    }

    /// Finishes a run and records its final status and elapsed time.
    pub fn finish_run(
        &mut self,
        run_id: &RunId,
        state: &str,
        elapsed_ms: u64,
        error: Option<&str>,
    ) -> Result<(), ProjectError> {
        self.finish_run_with_segments(run_id, state, elapsed_ms, error, None)
    }

    /// Finishes a run and materializes the supplied merged output as its engine revision.
    /// Raw per-chunk engine output remains stored separately for recovery and diagnostics.
    pub fn finish_run_with_segments(
        &mut self,
        run_id: &RunId,
        state: &str,
        elapsed_ms: u64,
        error: Option<&str>,
        merged_segments: Option<&[Segment]>,
    ) -> Result<(), ProjectError> {
        if !matches!(state, "complete" | "failed" | "cancelled" | "paused") {
            return Err(ProjectError::InvalidRunData(format!(
                "unsupported terminal run state: {state}"
            )));
        }
        let elapsed_ms = i64::try_from(elapsed_ms).map_err(|_| ProjectError::SourceTooLarge)?;
        let transaction = self.connection.transaction()?;
        let changed = transaction.execute(
            "UPDATE runs SET state=?1, elapsed_ms=COALESCE(elapsed_ms, 0)+?2, error=?3, finished_at=?4 \
             WHERE id=?5 AND state='running'",
            params![state, elapsed_ms, error, unix_time()?, run_id.as_str()],
        )?;
        if changed != 1 {
            return Err(ProjectError::InvalidRunData(
                "run does not exist or is already finished".to_owned(),
            ));
        }
        if state == "complete" {
            materialize_engine_revision(&transaction, run_id, merged_segments)?;
        }
        transaction.commit()?;
        Ok(())
    }

    /// Lists persisted runs with newest activity first.
    pub fn runs(&self) -> Result<Vec<RunSummary>, ProjectError> {
        let mut statement = self.connection.prepare(
            "SELECT id, state, profile, model_id, model_artifact_path, model_artifact_digest, engine_id, actual_device_json, \
             (SELECT id FROM revisions r WHERE r.source_run_id=runs.id AND r.status='engine' LIMIT 1), \
             source_digest, plan_fingerprint, chunks_total, chunks_done, chunks_failed, \
             cache_reused, elapsed_ms, error, started_at, finished_at, range_start_ms, range_end_ms, \
             effective_config_json, engine_capabilities_json \
             FROM runs WHERE project_id=(SELECT id FROM projects LIMIT 1) \
             ORDER BY started_at DESC, id DESC",
        )?;
        let rows = statement.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Option<String>>(2)?,
                row.get::<_, Option<String>>(3)?,
                row.get::<_, Option<String>>(4)?,
                row.get::<_, Option<String>>(5)?,
                row.get::<_, Option<String>>(6)?,
                row.get::<_, Option<String>>(7)?,
                row.get::<_, Option<String>>(8)?,
                row.get::<_, String>(9)?,
                row.get::<_, String>(10)?,
                row.get::<_, i64>(11)?,
                row.get::<_, i64>(12)?,
                row.get::<_, i64>(13)?,
                row.get::<_, i64>(14)?,
                row.get::<_, Option<i64>>(15)?,
                row.get::<_, Option<String>>(16)?,
                row.get::<_, i64>(17)?,
                row.get::<_, Option<i64>>(18)?,
                row.get::<_, Option<i64>>(19)?,
                row.get::<_, Option<i64>>(20)?,
                row.get::<_, String>(21)?,
                row.get::<_, Option<String>>(22)?,
            ))
        })?;
        rows.map(|row| -> Result<RunSummary, ProjectError> {
            let (
                id,
                state,
                profile,
                model_id,
                model_artifact_path,
                model_artifact_digest,
                engine_id,
                actual_device_json,
                output_revision_id,
                source_digest,
                plan_fingerprint,
                chunks_total,
                chunks_done,
                chunks_failed,
                cache_reused,
                elapsed_ms,
                error,
                started_at,
                finished_at,
                range_start_ms,
                range_end_ms,
                effective_config_json,
                engine_capabilities_json,
            ) = row?;
            let range_ms = match (range_start_ms, range_end_ms) {
                (None, None) => None,
                (Some(start), Some(end)) if start >= 0 && end > start => Some((start, end)),
                _ => {
                    return Err(ProjectError::InvalidRunData(
                        "invalid persisted run range".to_owned(),
                    ));
                }
            };
            Ok(RunSummary {
                id: RunId::new(id).ok_or(ProjectError::InvalidIdentifier)?,
                state,
                profile,
                model_id,
                model_artifact_path,
                model_artifact_digest,
                engine_id,
                engine_capabilities_json,
                actual_device_json,
                effective_config_json,
                output_revision_id: match output_revision_id {
                    Some(id) => Some(RevisionId::new(id).ok_or(ProjectError::InvalidIdentifier)?),
                    None => None,
                },
                source_digest,
                plan_fingerprint,
                chunks_total,
                chunks_done,
                chunks_failed,
                cache_reused,
                elapsed_ms,
                error,
                started_at,
                finished_at,
                range_ms,
            })
        })
        .collect()
    }

    /// Lists all immutable engine and user revisions for this project.
    pub fn revisions(&self) -> Result<Vec<RevisionSummary>, ProjectError> {
        let mut statement = self.connection.prepare(
            "SELECT id, parent_revision_id, source_revision_id, source_run_id, name, \
             author_label, status, created_at, published_at FROM revisions \
             WHERE project_id=(SELECT id FROM projects LIMIT 1) ORDER BY created_at, id",
        )?;
        let rows = statement.query_map([], read_revision_fields)?;
        rows.map(|row| revision_summary(row?)).collect()
    }

    /// Loads one revision and its segment snapshot in timeline order.
    pub fn revision_snapshot(
        &self,
        revision_id: &RevisionId,
    ) -> Result<RevisionSnapshot, ProjectError> {
        let revision_fields = self.connection.query_row(
            "SELECT id, parent_revision_id, source_revision_id, source_run_id, name, \
             author_label, status, created_at, published_at FROM revisions \
             WHERE id=?1 AND project_id=(SELECT id FROM projects LIMIT 1)",
            [revision_id.as_str()],
            read_revision_fields,
        )?;
        let revision = revision_summary(revision_fields)?;
        let mut statement = self.connection.prepare(
            "SELECT payload_json FROM revision_segments WHERE revision_id=?1 ORDER BY ordinal",
        )?;
        let rows = statement.query_map([revision_id.as_str()], |row| row.get::<_, String>(0))?;
        let segments = rows
            .map(|row| {
                let payload = row?;
                serde_json::from_str(&payload)
                    .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))
            })
            .collect::<Result<Vec<Segment>, _>>()?;
        Ok(RevisionSnapshot { revision, segments })
    }

    /// Persists an existing transcript revision and review metadata atomically.
    pub fn import_revision_snapshot(
        &mut self,
        imported: ImportedRevision<'_>,
    ) -> Result<(), ProjectError> {
        let name = imported.name.trim();
        if name.is_empty() || !matches!(imported.status, "draft" | "published") {
            return Err(ProjectError::InvalidRunData(
                "imported revision needs a name and draft or published status".to_owned(),
            ));
        }
        for segment in imported.segments {
            segment
                .validate()
                .map_err(|error| ProjectError::InvalidRunData(error.to_string()))?;
        }
        let now = unix_time()?;
        let project_id = self.summary()?.id;
        let transaction = self.connection.transaction()?;
        let source_exists: bool = transaction.query_row(
            "SELECT EXISTS(SELECT 1 FROM revisions WHERE id=?1 AND project_id=?2)",
            params![imported.source_id.as_str(), project_id.as_str()],
            |row| row.get(0),
        )?;
        if !source_exists {
            return Err(ProjectError::InvalidRunData(
                "imported revision source does not belong to this project".to_owned(),
            ));
        }
        if let Some(parent_id) = imported.parent_id {
            let parent_exists: bool = transaction.query_row(
                "SELECT EXISTS(SELECT 1 FROM revisions WHERE id=?1 AND project_id=?2)",
                params![parent_id.as_str(), project_id.as_str()],
                |row| row.get(0),
            )?;
            if !parent_exists {
                return Err(ProjectError::InvalidRunData(
                    "imported revision parent does not belong to this project".to_owned(),
                ));
            }
        }
        transaction.execute(
            "INSERT INTO revisions(id, project_id, parent_revision_id, source_revision_id, \
             name, author_label, status, created_at, published_at) \
             VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                imported.id.as_str(),
                project_id.as_str(),
                imported.parent_id.map(RevisionId::as_str),
                imported.source_id.as_str(),
                name,
                imported.author_label,
                imported.status,
                now,
                (imported.status == "published").then_some(now)
            ],
        )?;
        for (ordinal, segment) in imported.segments.iter().enumerate() {
            let payload = serde_json::to_string(segment)
                .map_err(|error| ProjectError::InvalidRunData(error.to_string()))?;
            transaction.execute(
                "INSERT INTO revision_segments(revision_id, segment_id, ordinal, payload_json) \
                 VALUES(?1, ?2, ?3, ?4)",
                params![
                    imported.id.as_str(),
                    segment.id.as_str(),
                    i64::try_from(ordinal).map_err(|_| ProjectError::SourceTooLarge)?,
                    payload
                ],
            )?;
        }
        for item in imported.review_items {
            if item.kind.trim().is_empty()
                || !imported
                    .segments
                    .iter()
                    .any(|segment| segment.id == *item.segment_id)
            {
                return Err(ProjectError::InvalidRunData(
                    "imported review item has an invalid kind or segment identifier".to_owned(),
                ));
            }
            transaction.execute(
                "INSERT INTO review_items(id, revision_id, segment_id, kind, body, resolved, \
                 created_at, updated_at) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?7)",
                params![
                    Uuid::new_v4().to_string(),
                    imported.id.as_str(),
                    item.segment_id.as_str(),
                    item.kind.trim(),
                    item.body,
                    item.resolved,
                    now
                ],
            )?;
        }
        transaction.commit()?;
        Ok(())
    }

    /// Creates an editable draft as a complete copy of an existing revision.
    pub fn create_draft_revision(
        &mut self,
        source_revision_id: &RevisionId,
        name: &str,
        author_label: &str,
    ) -> Result<RevisionId, ProjectError> {
        let name = name.trim();
        if name.is_empty() {
            return Err(ProjectError::InvalidRunData(
                "revision name cannot be empty".to_owned(),
            ));
        }
        let project_id = self.summary()?.id;
        let id =
            RevisionId::new(Uuid::new_v4().to_string()).ok_or(ProjectError::InvalidIdentifier)?;
        let now = unix_time()?;
        let transaction = self.connection.transaction()?;
        let source_revision_root: Option<String> = transaction
            .query_row(
                "SELECT COALESCE(source_revision_id, id) FROM revisions \
                 WHERE id=?1 AND project_id=?2",
                params![source_revision_id.as_str(), project_id.as_str()],
                |row| row.get(0),
            )
            .optional()?;
        let Some(source_revision_root) = source_revision_root else {
            return Err(ProjectError::InvalidRunData(
                "source revision does not belong to this project".to_owned(),
            ));
        };
        transaction.execute(
            "INSERT INTO revisions(id, project_id, parent_revision_id, source_revision_id, \
             name, author_label, status, created_at) VALUES(?1, ?2, ?3, ?4, ?5, ?6, 'draft', ?7)",
            params![
                id.as_str(),
                project_id.as_str(),
                source_revision_id.as_str(),
                source_revision_root,
                name,
                author_label,
                now
            ],
        )?;
        transaction.execute(
            "INSERT INTO revision_segments(revision_id, segment_id, ordinal, payload_json) \
             SELECT ?1, segment_id, ordinal, payload_json FROM revision_segments WHERE revision_id=?2",
            params![id.as_str(), source_revision_id.as_str()],
        )?;
        let review_items = {
            let mut statement = transaction.prepare(
                "SELECT segment_id, kind, body, resolved FROM review_items WHERE revision_id=?1",
            )?;
            let rows = statement.query_map([source_revision_id.as_str()], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, bool>(3)?,
                ))
            })?;
            rows.collect::<Result<Vec<_>, _>>()?
        };
        for (segment_id, kind, body, resolved) in review_items {
            transaction.execute(
                "INSERT INTO review_items(id, revision_id, segment_id, kind, body, resolved, created_at, updated_at) \
                 VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?7)",
                params![Uuid::new_v4().to_string(), id.as_str(), segment_id, kind, body, resolved, now],
            )?;
        }
        transaction.commit()?;
        Ok(id)
    }

    /// Creates a draft from a fully transformed segment snapshot in one
    /// transaction. Review items attached to removed segments are omitted,
    /// while text-only changes with unchanged timing receive durable undo
    /// commands. This keeps normalization and other batch transforms from
    /// exposing a partially written draft after an interruption.
    pub fn create_draft_revision_from_segments(
        &mut self,
        source_revision_id: &RevisionId,
        name: &str,
        author_label: &str,
        segments: &[Segment],
    ) -> Result<RevisionId, ProjectError> {
        self.create_draft_revision_from_segments_with_hook(
            source_revision_id,
            name,
            author_label,
            segments,
            || Ok(()),
        )
    }

    fn create_draft_revision_from_segments_with_hook<F>(
        &mut self,
        source_revision_id: &RevisionId,
        name: &str,
        author_label: &str,
        segments: &[Segment],
        mut after_segment_insert: F,
    ) -> Result<RevisionId, ProjectError>
    where
        F: FnMut() -> Result<(), ProjectError>,
    {
        let name = name.trim();
        if name.is_empty() {
            return Err(ProjectError::InvalidRunData(
                "revision name cannot be empty".to_owned(),
            ));
        }
        for segment in segments {
            segment
                .validate()
                .map_err(|error| ProjectError::InvalidRunData(error.to_string()))?;
        }
        let project_id = self.summary()?.id;
        let id =
            RevisionId::new(Uuid::new_v4().to_string()).ok_or(ProjectError::InvalidIdentifier)?;
        let now = unix_time()?;
        let transaction = self.connection.transaction()?;
        let source_revision_root: Option<String> = transaction
            .query_row(
                "SELECT COALESCE(source_revision_id, id) FROM revisions \
                 WHERE id=?1 AND project_id=?2",
                params![source_revision_id.as_str(), project_id.as_str()],
                |row| row.get(0),
            )
            .optional()?;
        let Some(source_revision_root) = source_revision_root else {
            return Err(ProjectError::InvalidRunData(
                "source revision does not belong to this project".to_owned(),
            ));
        };
        transaction.execute(
            "INSERT INTO revisions(id, project_id, parent_revision_id, source_revision_id, \
             name, author_label, status, created_at) VALUES(?1, ?2, ?3, ?4, ?5, ?6, 'draft', ?7)",
            params![
                id.as_str(),
                project_id.as_str(),
                source_revision_id.as_str(),
                source_revision_root,
                name,
                author_label,
                now
            ],
        )?;
        for (ordinal, segment) in segments.iter().enumerate() {
            let payload = serde_json::to_string(segment)
                .map_err(|error| ProjectError::InvalidRunData(error.to_string()))?;
            transaction.execute(
                "INSERT INTO revision_segments(revision_id, segment_id, ordinal, payload_json) \
                 VALUES(?1, ?2, ?3, ?4)",
                params![
                    id.as_str(),
                    segment.id.as_str(),
                    i64::try_from(ordinal).map_err(|_| ProjectError::SourceTooLarge)?,
                    payload
                ],
            )?;
            after_segment_insert()?;
        }
        transaction.execute(
            "INSERT INTO review_items(id, revision_id, segment_id, kind, body, resolved, created_at, updated_at) \
             SELECT lower(hex(randomblob(16))), ?1, source.segment_id, source.kind, source.body, \
                    source.resolved, ?2, ?2 FROM review_items AS source \
             WHERE source.revision_id=?3 AND EXISTS(SELECT 1 FROM revision_segments AS target \
             WHERE target.revision_id=?1 AND target.segment_id=source.segment_id)",
            params![id.as_str(), now, source_revision_id.as_str()],
        )?;
        {
            let mut source_segments = transaction.prepare(
                "SELECT segment_id, payload_json FROM revision_segments \
                 WHERE revision_id=?1 ORDER BY ordinal",
            )?;
            let source_rows = source_segments.query_map([source_revision_id.as_str()], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?;
            for row in source_rows {
                let (segment_id, before_payload) = row?;
                let after_payload: Option<String> = transaction
                    .query_row(
                        "SELECT payload_json FROM revision_segments WHERE revision_id=?1 AND segment_id=?2",
                        params![id.as_str(), segment_id.as_str()],
                        |row| row.get(0),
                    )
                    .optional()?;
                let Some(after_payload) = after_payload else {
                    continue;
                };
                if before_payload == after_payload {
                    continue;
                }
                let before: Segment = serde_json::from_str(&before_payload)
                    .map_err(|error| ProjectError::InvalidRunData(error.to_string()))?;
                let after: Segment = serde_json::from_str(&after_payload)
                    .map_err(|error| ProjectError::InvalidRunData(error.to_string()))?;
                if before.start_seconds != after.start_seconds
                    || before.end_seconds != after.end_seconds
                {
                    continue;
                }
                transaction.execute(
                    "INSERT INTO revision_edit_commands(revision_id, segment_id, before_json, after_json, created_at) \
                     VALUES(?1, ?2, ?3, ?4, ?5)",
                    params![
                        id.as_str(),
                        segment_id,
                        before_payload,
                        after_payload,
                        now
                    ],
                )?;
            }
        }
        transaction.commit()?;
        Ok(id)
    }

    /// Edits draft text while preserving segment timing and marking word alignment stale.
    pub fn edit_segment_text(
        &mut self,
        revision_id: &RevisionId,
        segment_id: &SegmentId,
        text: &str,
    ) -> Result<(), ProjectError> {
        let transaction = self.connection.transaction()?;
        ensure_draft(&transaction, revision_id)?;
        let payload: String = transaction
            .query_row(
                "SELECT payload_json FROM revision_segments WHERE revision_id=?1 AND segment_id=?2",
                params![revision_id.as_str(), segment_id.as_str()],
                |row| row.get(0),
            )
            .optional()?
            .ok_or_else(|| {
                ProjectError::InvalidRunData("segment was not found in revision".to_owned())
            })?;
        let before_payload = payload.clone();
        let mut segment: Segment = serde_json::from_str(&payload)
            .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
        if segment.text == text {
            return Ok(());
        }
        segment.text = text.to_owned();
        segment.words.clear();
        segment.confidence = None;
        let payload = serde_json::to_string(&segment)
            .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
        transaction.execute(
            "DELETE FROM revision_edit_commands WHERE revision_id=?1 AND undone=1",
            [revision_id.as_str()],
        )?;
        transaction.execute(
            "UPDATE revision_segments SET payload_json=?1 WHERE revision_id=?2 AND segment_id=?3",
            params![payload, revision_id.as_str(), segment_id.as_str()],
        )?;
        transaction.execute(
            "INSERT INTO revision_edit_commands(revision_id, segment_id, before_json, after_json, created_at) \
             VALUES(?1, ?2, ?3, ?4, ?5)",
            params![
                revision_id.as_str(),
                segment_id.as_str(),
                before_payload,
                payload,
                unix_time()?
            ],
        )?;
        transaction.commit()?;
        Ok(())
    }

    /// Reports whether a draft revision has durable text edits to undo or redo.
    pub fn revision_edit_history_state(
        &self,
        revision_id: &RevisionId,
    ) -> Result<RevisionEditHistoryState, ProjectError> {
        let can_undo = self.connection.query_row(
            "SELECT EXISTS(SELECT 1 FROM revision_edit_commands WHERE revision_id=?1 AND undone=0)",
            [revision_id.as_str()],
            |row| row.get(0),
        )?;
        let can_redo = self.connection.query_row(
            "SELECT EXISTS(SELECT 1 FROM revision_edit_commands WHERE revision_id=?1 AND undone=1)",
            [revision_id.as_str()],
            |row| row.get(0),
        )?;
        Ok(RevisionEditHistoryState { can_undo, can_redo })
    }

    /// Reverts the newest applied text edit and returns its segment identifier.
    pub fn undo_segment_text_edit(
        &mut self,
        revision_id: &RevisionId,
    ) -> Result<Option<SegmentId>, ProjectError> {
        let transaction = self.connection.transaction()?;
        ensure_draft(&transaction, revision_id)?;
        let command = transaction
            .query_row(
                "SELECT id, segment_id, before_json, after_json FROM revision_edit_commands \
                 WHERE revision_id=?1 AND undone=0 ORDER BY id DESC LIMIT 1",
                [revision_id.as_str()],
                |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                    ))
                },
            )
            .optional()?;
        let Some((command_id, segment_id, before, after)) = command else {
            return Ok(None);
        };
        let current: String = transaction.query_row(
            "SELECT payload_json FROM revision_segments WHERE revision_id=?1 AND segment_id=?2",
            params![revision_id.as_str(), segment_id],
            |row| row.get(0),
        )?;
        if current != after {
            return Err(ProjectError::InvalidRunData(
                "text edit history no longer matches the revision".to_owned(),
            ));
        }
        transaction.execute(
            "UPDATE revision_segments SET payload_json=?1 WHERE revision_id=?2 AND segment_id=?3",
            params![before, revision_id.as_str(), segment_id],
        )?;
        transaction.execute(
            "UPDATE revision_edit_commands SET undone=1 WHERE id=?1",
            [command_id],
        )?;
        transaction.commit()?;
        SegmentId::new(segment_id)
            .map(Some)
            .ok_or(ProjectError::InvalidIdentifier)
    }

    /// Reapplies the earliest reverted text edit and returns its segment identifier.
    pub fn redo_segment_text_edit(
        &mut self,
        revision_id: &RevisionId,
    ) -> Result<Option<SegmentId>, ProjectError> {
        let transaction = self.connection.transaction()?;
        ensure_draft(&transaction, revision_id)?;
        let command = transaction
            .query_row(
                "SELECT id, segment_id, before_json, after_json FROM revision_edit_commands \
                 WHERE revision_id=?1 AND undone=1 ORDER BY id ASC LIMIT 1",
                [revision_id.as_str()],
                |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                    ))
                },
            )
            .optional()?;
        let Some((command_id, segment_id, before, after)) = command else {
            return Ok(None);
        };
        let current: String = transaction.query_row(
            "SELECT payload_json FROM revision_segments WHERE revision_id=?1 AND segment_id=?2",
            params![revision_id.as_str(), segment_id],
            |row| row.get(0),
        )?;
        if current != before {
            return Err(ProjectError::InvalidRunData(
                "text edit history no longer matches the revision".to_owned(),
            ));
        }
        transaction.execute(
            "UPDATE revision_segments SET payload_json=?1 WHERE revision_id=?2 AND segment_id=?3",
            params![after, revision_id.as_str(), segment_id],
        )?;
        transaction.execute(
            "UPDATE revision_edit_commands SET undone=0 WHERE id=?1",
            [command_id],
        )?;
        transaction.commit()?;
        SegmentId::new(segment_id)
            .map(Some)
            .ok_or(ProjectError::InvalidIdentifier)
    }

    /// Removes a segment from a draft and compacts the segment order.
    pub fn delete_segment(
        &mut self,
        revision_id: &RevisionId,
        segment_id: &SegmentId,
    ) -> Result<(), ProjectError> {
        let transaction = self.connection.transaction()?;
        ensure_draft(&transaction, revision_id)?;
        clear_revision_edit_history(&transaction, revision_id)?;
        let mut segments = load_revision_segments(&transaction, revision_id)?;
        let original_len = segments.len();
        segments.retain(|segment| segment.id != *segment_id);
        if segments.len() == original_len {
            return Err(ProjectError::InvalidRunData(
                "segment was not found in revision".to_owned(),
            ));
        }
        transaction.execute(
            "DELETE FROM review_items WHERE revision_id=?1 AND segment_id=?2",
            params![revision_id.as_str(), segment_id.as_str()],
        )?;
        replace_revision_segments(&transaction, revision_id, &segments)?;
        transaction.commit()?;
        Ok(())
    }

    /// Restores one segment from the immutable engine source of a draft.
    pub fn restore_engine_segment(
        &mut self,
        revision_id: &RevisionId,
        segment_id: &SegmentId,
    ) -> Result<(), ProjectError> {
        let transaction = self.connection.transaction()?;
        ensure_draft(&transaction, revision_id)?;
        clear_revision_edit_history(&transaction, revision_id)?;
        let source_revision_id: String = transaction
            .query_row(
                "SELECT source_revision_id FROM revisions WHERE id=?1",
                [revision_id.as_str()],
                |row| row.get(0),
            )
            .optional()?
            .ok_or_else(|| ProjectError::InvalidRunData("revision was not found".to_owned()))?;
        let source_revision_id =
            RevisionId::new(source_revision_id).ok_or(ProjectError::InvalidIdentifier)?;
        let ordinal: i64 = transaction
            .query_row(
                "SELECT ordinal FROM revision_segments WHERE revision_id=?1 AND segment_id=?2",
                params![source_revision_id.as_str(), segment_id.as_str()],
                |row| row.get(0),
            )
            .optional()?
            .ok_or_else(|| {
                ProjectError::InvalidRunData("segment was not found in engine output".to_owned())
            })?;
        let payload: String = transaction.query_row(
            "SELECT payload_json FROM revision_segments WHERE revision_id=?1 AND segment_id=?2",
            params![source_revision_id.as_str(), segment_id.as_str()],
            |row| row.get(0),
        )?;
        let original: Segment = serde_json::from_str(&payload)
            .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
        let mut segments = load_revision_segments(&transaction, revision_id)?;
        segments.retain(|segment| segment.id != *segment_id);
        let insert_at = usize::try_from(ordinal)
            .unwrap_or(segments.len())
            .min(segments.len());
        segments.insert(insert_at, original);
        replace_revision_segments(&transaction, revision_id, &segments)?;
        transaction.commit()?;
        Ok(())
    }

    /// Splits a draft segment at an explicit time and creates a stable new right ID.
    pub fn split_segment(
        &mut self,
        revision_id: &RevisionId,
        segment_id: &SegmentId,
        split_seconds: f64,
        left_text: &str,
        right_text: &str,
    ) -> Result<SegmentId, ProjectError> {
        if !split_seconds.is_finite() || left_text.trim().is_empty() || right_text.trim().is_empty()
        {
            return Err(ProjectError::InvalidRunData(
                "split needs a finite time and non-empty text on both sides".to_owned(),
            ));
        }
        let transaction = self.connection.transaction()?;
        ensure_draft(&transaction, revision_id)?;
        clear_revision_edit_history(&transaction, revision_id)?;
        let mut segments = load_revision_segments(&transaction, revision_id)?;
        let index = segments
            .iter()
            .position(|segment| segment.id == *segment_id)
            .ok_or_else(|| {
                ProjectError::InvalidRunData("segment was not found in revision".to_owned())
            })?;
        let segment = &mut segments[index];
        if split_seconds <= segment.start_seconds || split_seconds >= segment.end_seconds {
            return Err(ProjectError::InvalidRunData(
                "split time must be inside the segment interval".to_owned(),
            ));
        }
        let mut right = segment.clone();
        right.id =
            SegmentId::new(Uuid::new_v4().to_string()).ok_or(ProjectError::InvalidIdentifier)?;
        right.start_seconds = split_seconds;
        right.text = right_text.trim().to_owned();
        right.words.clear();
        right.confidence = None;
        segment.end_seconds = split_seconds;
        segment.text = left_text.trim().to_owned();
        segment.words.clear();
        segment.confidence = None;
        let right_id = right.id.clone();
        segments.insert(index + 1, right);
        replace_revision_segments(&transaction, revision_id, &segments)?;
        transaction.commit()?;
        Ok(right_id)
    }

    /// Merges adjacent draft segments while retaining the left segment identifier.
    pub fn merge_segments(
        &mut self,
        revision_id: &RevisionId,
        left_id: &SegmentId,
        right_id: &SegmentId,
    ) -> Result<(), ProjectError> {
        let transaction = self.connection.transaction()?;
        ensure_draft(&transaction, revision_id)?;
        clear_revision_edit_history(&transaction, revision_id)?;
        let mut segments = load_revision_segments(&transaction, revision_id)?;
        let left_index = segments
            .iter()
            .position(|segment| segment.id == *left_id)
            .ok_or_else(|| ProjectError::InvalidRunData("left segment was not found".to_owned()))?;
        if segments.get(left_index + 1).map(|segment| &segment.id) != Some(right_id) {
            return Err(ProjectError::InvalidRunData(
                "segments must be adjacent and ordered in the revision".to_owned(),
            ));
        }
        let right = segments.remove(left_index + 1);
        transaction.execute(
            "UPDATE review_items SET segment_id=?1, updated_at=?2 \
             WHERE revision_id=?3 AND segment_id=?4",
            params![
                left_id.as_str(),
                unix_time()?,
                revision_id.as_str(),
                right_id.as_str()
            ],
        )?;
        let left = &mut segments[left_index];
        left.end_seconds = right.end_seconds;
        left.text = format!("{} {}", left.text.trim_end(), right.text.trim_start())
            .trim()
            .to_owned();
        left.words.clear();
        left.confidence = None;
        replace_revision_segments(&transaction, revision_id, &segments)?;
        transaction.commit()?;
        Ok(())
    }

    /// Adds a note or flag to a segment in a draft revision.
    pub fn add_review_item(
        &mut self,
        revision_id: &RevisionId,
        segment_id: &SegmentId,
        kind: &str,
        body: &str,
    ) -> Result<String, ProjectError> {
        if kind.trim().is_empty() {
            return Err(ProjectError::InvalidRunData(
                "review item kind cannot be empty".to_owned(),
            ));
        }
        let transaction = self.connection.transaction()?;
        ensure_draft(&transaction, revision_id)?;
        let found: bool = transaction.query_row(
            "SELECT EXISTS(SELECT 1 FROM revision_segments WHERE revision_id=?1 AND segment_id=?2)",
            params![revision_id.as_str(), segment_id.as_str()],
            |row| row.get(0),
        )?;
        if !found {
            return Err(ProjectError::InvalidRunData(
                "review item segment was not found in revision".to_owned(),
            ));
        }
        let id = Uuid::new_v4().to_string();
        let now = unix_time()?;
        transaction.execute(
            "INSERT INTO review_items(id, revision_id, segment_id, kind, body, created_at, updated_at) \
             VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?6)",
            params![id, revision_id.as_str(), segment_id.as_str(), kind.trim(), body, now],
        )?;
        transaction.commit()?;
        Ok(id)
    }

    /// Changes whether a review note or flag is resolved.
    pub fn resolve_review_item(
        &mut self,
        item_id: &str,
        resolved: bool,
    ) -> Result<(), ProjectError> {
        let changed = self.connection.execute(
            "UPDATE review_items SET resolved=?1, updated_at=?2 WHERE id=?3 AND revision_id IN \
             (SELECT id FROM revisions WHERE project_id=(SELECT id FROM projects LIMIT 1))",
            params![resolved, unix_time()?, item_id],
        )?;
        if changed != 1 {
            return Err(ProjectError::InvalidRunData(
                "review item was not found in this project".to_owned(),
            ));
        }
        Ok(())
    }

    /// Publishes one draft as an immutable selected transcript revision.
    pub fn publish_revision(&mut self, revision_id: &RevisionId) -> Result<(), ProjectError> {
        let changed = self.connection.execute(
            "UPDATE revisions SET status='published', published_at=?1 WHERE id=?2 AND \
             project_id=(SELECT id FROM projects LIMIT 1) AND status='draft'",
            params![unix_time()?, revision_id.as_str()],
        )?;
        if changed != 1 {
            return Err(ProjectError::InvalidRunData(
                "only a draft revision from this project can be published".to_owned(),
            ));
        }
        Ok(())
    }

    /// Cancels an unpublished draft while keeping its snapshot for history.
    pub fn cancel_revision(&mut self, revision_id: &RevisionId) -> Result<(), ProjectError> {
        let changed = self.connection.execute(
            "UPDATE revisions SET status='cancelled' WHERE id=?1 AND \
             project_id=(SELECT id FROM projects LIMIT 1) AND status='draft'",
            [revision_id.as_str()],
        )?;
        if changed != 1 {
            return Err(ProjectError::InvalidRunData(
                "only a draft revision from this project can be cancelled".to_owned(),
            ));
        }
        Ok(())
    }

    /// Lists review notes and flags for one revision in creation order.
    pub fn review_items(
        &self,
        revision_id: &RevisionId,
    ) -> Result<Vec<ReviewItemSummary>, ProjectError> {
        let mut statement = self.connection.prepare(
            "SELECT id, segment_id, kind, body, resolved, created_at, updated_at FROM review_items \
             WHERE revision_id=?1 ORDER BY created_at, id",
        )?;
        let rows = statement.query_map([revision_id.as_str()], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, bool>(4)?,
                row.get::<_, i64>(5)?,
                row.get::<_, i64>(6)?,
            ))
        })?;
        rows.map(|row| {
            let (id, segment_id, kind, body, resolved, created_at, updated_at) = row?;
            Ok(ReviewItemSummary {
                id,
                segment_id: SegmentId::new(segment_id).ok_or(ProjectError::InvalidIdentifier)?,
                kind,
                body,
                resolved,
                created_at,
                updated_at,
            })
        })
        .collect()
    }

    /// Records an export before output files are written.
    pub fn start_export(
        &mut self,
        revision_id: &RevisionId,
        range_ms: Option<(i64, i64)>,
        formats: &[String],
        output_dir: &Path,
        settings_json: &str,
    ) -> Result<ExportId, ProjectError> {
        if formats.is_empty() {
            return Err(ProjectError::InvalidRunData(
                "export needs at least one format".to_owned(),
            ));
        }
        if range_ms.is_some_and(|(start, end)| start < 0 || end < start) {
            return Err(ProjectError::InvalidRunData(
                "export time range is invalid".to_owned(),
            ));
        }
        let _: serde_json::Value = serde_json::from_str(settings_json)
            .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
        let project_id = self.summary()?.id;
        let exists: bool = self.connection.query_row(
            "SELECT EXISTS(SELECT 1 FROM revisions WHERE id=?1 AND project_id=?2)",
            params![revision_id.as_str(), project_id.as_str()],
            |row| row.get(0),
        )?;
        if !exists {
            return Err(ProjectError::InvalidRunData(
                "revision does not belong to this project".to_owned(),
            ));
        }
        let export_id =
            ExportId::new(Uuid::new_v4().to_string()).ok_or(ProjectError::InvalidIdentifier)?;
        let now = unix_time()?;
        let formats_json = serde_json::to_string(formats)
            .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
        let (start_ms, end_ms) =
            range_ms.map_or((None, None), |(start, end)| (Some(start), Some(end)));
        self.connection.execute(
            "INSERT INTO exports(id, project_id, revision_id, start_ms, end_ms, formats_json, \
             output_dir, settings_json, state, created_at) \
             VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 'pending', ?9)",
            params![
                export_id.as_str(),
                project_id.as_str(),
                revision_id.as_str(),
                start_ms,
                end_ms,
                formats_json,
                output_dir.to_string_lossy(),
                settings_json,
                now
            ],
        )?;
        Ok(export_id)
    }

    /// Finishes an export after recording all generated files or its failure.
    pub fn finish_export(
        &mut self,
        export_id: &ExportId,
        files: &[String],
        error: Option<&str>,
    ) -> Result<(), ProjectError> {
        let files_json = serde_json::to_string(files)
            .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
        let changed = self.connection.execute(
            "UPDATE exports SET files_json=?1, state=?2, error=?3, finished_at=?4 \
             WHERE id=?5 AND state='pending' AND project_id=(SELECT id FROM projects LIMIT 1)",
            params![
                files_json,
                if error.is_some() {
                    "failed"
                } else {
                    "complete"
                },
                error,
                unix_time()?,
                export_id.as_str()
            ],
        )?;
        if changed != 1 {
            return Err(ProjectError::InvalidRunData(
                "pending export was not found in this project".to_owned(),
            ));
        }
        Ok(())
    }

    /// Lists completed, pending, and failed exports with newest first.
    pub fn exports(&self) -> Result<Vec<ExportSummary>, ProjectError> {
        let mut statement = self.connection.prepare(
            "SELECT id, revision_id, start_ms, end_ms, formats_json, output_dir, settings_json, files_json, \
             state, error, created_at, finished_at FROM exports \
             WHERE project_id=(SELECT id FROM projects LIMIT 1) ORDER BY created_at DESC, id DESC",
        )?;
        let rows = statement.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Option<i64>>(2)?,
                row.get::<_, Option<i64>>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, String>(6)?,
                row.get::<_, String>(7)?,
                row.get::<_, String>(8)?,
                row.get::<_, Option<String>>(9)?,
                row.get::<_, i64>(10)?,
                row.get::<_, Option<i64>>(11)?,
            ))
        })?;
        rows.map(|row| {
            let (
                id,
                revision_id,
                start_ms,
                end_ms,
                formats_json,
                output_dir,
                settings_json,
                files_json,
                state,
                error,
                created_at,
                finished_at,
            ) = row?;
            let formats = serde_json::from_str(&formats_json)
                .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
            let files = serde_json::from_str(&files_json)
                .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
            Ok(ExportSummary {
                id: ExportId::new(id).ok_or(ProjectError::InvalidIdentifier)?,
                revision_id: RevisionId::new(revision_id).ok_or(ProjectError::InvalidIdentifier)?,
                start_ms,
                end_ms,
                formats,
                output_dir,
                settings_json,
                files,
                state,
                error,
                created_at,
                finished_at,
            })
        })
        .collect()
    }

    /// Reads the project list record and its source count.
    pub fn summary(&self) -> Result<ProjectSummary, ProjectError> {
        self.connection
            .query_row(
                "SELECT p.id, p.name, p.title, p.language, p.state, p.created_at, \
                 (SELECT COUNT(*) FROM sources s WHERE s.project_id = p.id) \
                 FROM projects p LIMIT 1",
                [],
                |row| {
                    let id: String = row.get(0)?;
                    Ok((
                        id,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, String>(4)?,
                        row.get::<_, i64>(5)?,
                        row.get::<_, i64>(6)?,
                    ))
                },
            )
            .optional()?
            .map(
                |(id, name, title, language, state, created_at, source_count)| {
                    let id = ProjectId::new(id).ok_or(ProjectError::InvalidIdentifier)?;
                    Ok::<ProjectSummary, ProjectError>(ProjectSummary {
                        id,
                        name,
                        title,
                        language,
                        state,
                        source_count,
                        created_at,
                        path: self.path.clone(),
                    })
                },
            )
            .transpose()?
            .ok_or_else(|| ProjectError::MissingProject(self.path.clone()))
    }

    fn copy_source_into_project(
        &self,
        source_path: &Path,
        source_id: &SourceId,
    ) -> Result<(String, String, u64), ProjectError> {
        let audio_dir = self.path.join("audio");
        fs::create_dir_all(&audio_dir)?;
        let file_name = match safe_extension(source_path) {
            Some(extension) => format!("{}.{}", source_id.as_str(), extension),
            None => source_id.as_str().to_owned(),
        };
        let relative_path = Path::new("audio").join(file_name);
        let destination = self.path.join(&relative_path);
        let staging = audio_dir.join(format!(".{}.copying", source_id.as_str()));
        let copy_result = copy_and_digest(source_path, &staging);
        let (digest, size) = match copy_result {
            Ok(metadata) => metadata,
            Err(error) => {
                let _ = fs::remove_file(staging);
                return Err(error);
            }
        };
        if let Err(error) = fs::rename(&staging, &destination) {
            let _ = fs::remove_file(&staging);
            return Err(ProjectError::Io(error));
        }
        let stored_path = relative_path.to_string_lossy().replace('\\', "/");
        Ok((stored_path, digest, size))
    }
}

struct StagingDirGuard {
    path: PathBuf,
    committed: bool,
}

impl StagingDirGuard {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            committed: false,
        }
    }

    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for StagingDirGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

fn recover_stale_project_staging(root: &Path) -> Result<usize, ProjectError> {
    recover_stale_project_staging_at(root, SystemTime::now(), STAGING_RECOVERY_AGE)
}

fn recover_stale_project_staging_at(
    root: &Path,
    now: SystemTime,
    max_age: Duration,
) -> Result<usize, ProjectError> {
    let mut removed = 0usize;
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        if !entry.file_type()?.is_dir()
            || !entry
                .file_name()
                .to_string_lossy()
                .starts_with(".creating-")
        {
            continue;
        }
        let Ok(modified) = entry.metadata()?.modified() else {
            continue;
        };
        if now
            .duration_since(modified)
            .ok()
            .is_some_and(|age| age >= max_age)
        {
            fs::remove_dir_all(path)?;
            removed = removed.saturating_add(1);
        }
    }
    Ok(removed)
}

fn open_connection(path: &Path) -> Result<Connection, ProjectError> {
    let connection = Connection::open(path)?;
    connection.pragma_update(None, "foreign_keys", true)?;
    connection.pragma_update(None, "journal_mode", "WAL")?;
    connection.pragma_update(None, "synchronous", "FULL")?;
    Ok(connection)
}

fn migrate(connection: &mut Connection) -> Result<(), ProjectError> {
    migrate_with_hook(connection, |_| Ok(()))
}

fn migrate_with_hook<F>(
    connection: &mut Connection,
    mut after_version: F,
) -> Result<(), ProjectError>
where
    F: FnMut(u32) -> Result<(), ProjectError>,
{
    let mut version: u32 = connection.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    if version > CURRENT_SCHEMA_VERSION {
        return Err(ProjectError::NewerSchema {
            found: version,
            supported: CURRENT_SCHEMA_VERSION,
        });
    }
    let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if version == 0 {
        transaction.execute_batch(SCHEMA_V1)?;
        transaction.pragma_update(None, "user_version", 1)?;
        version = 1;
        after_version(version)?;
    }
    if version == 1 {
        transaction.execute_batch(
            "ALTER TABLE projects ADD COLUMN config_json TEXT NOT NULL DEFAULT '{}';",
        )?;
        transaction.pragma_update(None, "user_version", 2)?;
        version = 2;
        after_version(version)?;
    }
    if version == 2 {
        transaction.execute_batch(
            "CREATE TABLE revision_edit_commands (\
                id INTEGER PRIMARY KEY AUTOINCREMENT,\
                revision_id TEXT NOT NULL REFERENCES revisions(id) ON DELETE CASCADE,\
                segment_id TEXT NOT NULL,\
                before_json TEXT NOT NULL,\
                after_json TEXT NOT NULL,\
                undone INTEGER NOT NULL DEFAULT 0 CHECK(undone IN (0, 1)),\
                created_at INTEGER NOT NULL\
            );\
            CREATE INDEX revision_edit_commands_revision_idx \
                ON revision_edit_commands(revision_id, id);",
        )?;
        transaction.pragma_update(None, "user_version", 3)?;
        version = 3;
        after_version(version)?;
    }
    if version == 3 {
        transaction.execute_batch(
            "ALTER TABLE runs ADD COLUMN range_start_ms INTEGER;\
            ALTER TABLE runs ADD COLUMN range_end_ms INTEGER;",
        )?;
        transaction.pragma_update(None, "user_version", 4)?;
        version = 4;
        after_version(version)?;
    }
    if version == 4 {
        transaction.execute_batch("ALTER TABLE runs ADD COLUMN model_artifact_path TEXT;")?;
        transaction.pragma_update(None, "user_version", 5)?;
        version = 5;
        after_version(version)?;
    }
    if version == 5 {
        transaction.execute_batch("ALTER TABLE runs ADD COLUMN model_artifact_digest TEXT;")?;
        transaction.pragma_update(None, "user_version", 6)?;
        version = 6;
        after_version(version)?;
    }
    if version == 6 {
        transaction.execute_batch("ALTER TABLE runs ADD COLUMN engine_capabilities_json TEXT;")?;
        transaction.pragma_update(None, "user_version", 7)?;
        after_version(7)?;
    }
    transaction.commit()?;
    Ok(())
}

fn unix_time() -> Result<i64, ProjectError> {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| ProjectError::InvalidClock)?
        .as_secs();
    i64::try_from(seconds).map_err(|_| ProjectError::InvalidClock)
}

fn is_sha256_digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn seconds_to_millis(seconds: f64) -> Result<i64, ProjectError> {
    let milliseconds = (seconds * 1000.0).round();
    if !milliseconds.is_finite() || milliseconds < 0.0 || milliseconds > i64::MAX as f64 {
        return Err(ProjectError::InvalidRunData(
            "time value is outside the supported range".to_owned(),
        ));
    }
    Ok(milliseconds as i64)
}

fn materialize_engine_revision(
    transaction: &Transaction<'_>,
    run_id: &RunId,
    merged_segments: Option<&[Segment]>,
) -> Result<RevisionId, ProjectError> {
    let (project_id, model_id): (String, Option<String>) = transaction.query_row(
        "SELECT project_id, model_id FROM runs WHERE id=?1 AND state='complete'",
        [run_id.as_str()],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    let revision_id =
        RevisionId::new(Uuid::new_v4().to_string()).ok_or(ProjectError::InvalidIdentifier)?;
    let name = model_id.map_or_else(
        || "Engine output".to_owned(),
        |model| format!("Engine output: {model}"),
    );
    let now = unix_time()?;
    transaction.execute(
        "INSERT INTO revisions(id, project_id, source_run_id, name, author_label, status, created_at) \
         VALUES(?1, ?2, ?3, ?4, 'LectureTron engine', 'engine', ?5)",
        params![revision_id.as_str(), project_id, run_id.as_str(), name, now],
    )?;
    let payloads = if let Some(segments) = merged_segments {
        for segment in segments {
            segment
                .validate()
                .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
        }
        segments
            .iter()
            .map(|segment| {
                serde_json::to_string(segment)
                    .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        let mut statement = transaction.prepare(
            "SELECT payload_json FROM engine_segments WHERE run_id=?1 ORDER BY start_ms, segment_id",
        )?;
        let rows = statement.query_map([run_id.as_str()], |row| row.get::<_, String>(0))?;
        rows.collect::<Result<Vec<_>, _>>()?
    };
    for (ordinal, payload) in payloads.into_iter().enumerate() {
        let segment: Segment = serde_json::from_str(&payload)
            .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
        transaction.execute(
            "INSERT INTO revision_segments(revision_id, segment_id, ordinal, payload_json) \
             VALUES(?1, ?2, ?3, ?4)",
            params![
                revision_id.as_str(),
                segment.id.as_str(),
                i64::try_from(ordinal).map_err(|_| ProjectError::SourceTooLarge)?,
                payload
            ],
        )?;
    }
    Ok(revision_id)
}

type RevisionFields = (
    String,
    Option<String>,
    Option<String>,
    Option<String>,
    String,
    String,
    String,
    i64,
    Option<i64>,
);

fn read_revision_fields(row: &rusqlite::Row<'_>) -> rusqlite::Result<RevisionFields> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get(2)?,
        row.get(3)?,
        row.get(4)?,
        row.get(5)?,
        row.get(6)?,
        row.get(7)?,
        row.get(8)?,
    ))
}

fn revision_summary(fields: RevisionFields) -> Result<RevisionSummary, ProjectError> {
    let (id, parent, source, source_run, name, author_label, status, created_at, published_at) =
        fields;
    Ok(RevisionSummary {
        id: RevisionId::new(id).ok_or(ProjectError::InvalidIdentifier)?,
        parent_revision_id: parent
            .map(|id| RevisionId::new(id).ok_or(ProjectError::InvalidIdentifier))
            .transpose()?,
        source_revision_id: source
            .map(|id| RevisionId::new(id).ok_or(ProjectError::InvalidIdentifier))
            .transpose()?,
        source_run_id: source_run
            .map(|id| RunId::new(id).ok_or(ProjectError::InvalidIdentifier))
            .transpose()?,
        name,
        author_label,
        status,
        created_at,
        published_at,
    })
}

fn ensure_draft(transaction: &Transaction<'_>, id: &RevisionId) -> Result<(), ProjectError> {
    let status = transaction
        .query_row(
            "SELECT status FROM revisions WHERE id=?1 AND project_id=(SELECT id FROM projects LIMIT 1)",
            [id.as_str()],
            |row| row.get::<_, String>(0),
        )
        .optional()?;
    if status.as_deref() != Some("draft") {
        return Err(ProjectError::InvalidRunData(
            "only a draft revision from this project can be edited".to_owned(),
        ));
    }
    Ok(())
}

fn clear_revision_edit_history(
    transaction: &Transaction<'_>,
    revision_id: &RevisionId,
) -> Result<(), ProjectError> {
    transaction.execute(
        "DELETE FROM revision_edit_commands WHERE revision_id=?1",
        [revision_id.as_str()],
    )?;
    Ok(())
}

fn load_revision_segments(
    transaction: &Transaction<'_>,
    revision_id: &RevisionId,
) -> Result<Vec<Segment>, ProjectError> {
    let mut statement = transaction.prepare(
        "SELECT payload_json FROM revision_segments WHERE revision_id=?1 ORDER BY ordinal",
    )?;
    let rows = statement.query_map([revision_id.as_str()], |row| row.get::<_, String>(0))?;
    rows.map(|row| {
        let payload = row?;
        serde_json::from_str(&payload)
            .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))
    })
    .collect()
}

fn replace_revision_segments(
    transaction: &Transaction<'_>,
    revision_id: &RevisionId,
    segments: &[Segment],
) -> Result<(), ProjectError> {
    transaction.execute(
        "DELETE FROM revision_segments WHERE revision_id=?1",
        [revision_id.as_str()],
    )?;
    for (ordinal, segment) in segments.iter().enumerate() {
        segment
            .validate()
            .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
        let ordinal = i64::try_from(ordinal).map_err(|_| ProjectError::SourceTooLarge)?;
        let payload = serde_json::to_string(segment)
            .map_err(|failure| ProjectError::InvalidRunData(failure.to_string()))?;
        transaction.execute(
            "INSERT INTO revision_segments(revision_id, segment_id, ordinal, payload_json) \
             VALUES(?1, ?2, ?3, ?4)",
            params![revision_id.as_str(), segment.id.as_str(), ordinal, payload],
        )?;
    }
    Ok(())
}

fn safe_extension(path: &Path) -> Option<String> {
    let extension = path.extension()?.to_str()?;
    let cleaned: String = extension
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(8)
        .collect();
    (!cleaned.is_empty()).then_some(cleaned.to_ascii_lowercase())
}

fn digest_file(path: &Path) -> Result<(String, u64), ProjectError> {
    let mut file = File::open(path)?;
    hash_reader(&mut file)
}

fn copy_and_digest(source: &Path, destination: &Path) -> Result<(String, u64), ProjectError> {
    let mut input = File::open(source)?;
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)?;
    let mut hasher = Sha256::new();
    let mut size = 0_u64;
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let count = input.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        output.write_all(&buffer[..count])?;
        hasher.update(&buffer[..count]);
        size = size
            .checked_add(u64::try_from(count).map_err(|_| ProjectError::SourceTooLarge)?)
            .ok_or(ProjectError::SourceTooLarge)?;
    }
    output.sync_all()?;
    Ok((format!("{:x}", hasher.finalize()), size))
}

fn hash_reader(reader: &mut impl Read) -> Result<(String, u64), ProjectError> {
    let mut hasher = Sha256::new();
    let mut size = 0_u64;
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
        size = size
            .checked_add(u64::try_from(count).map_err(|_| ProjectError::SourceTooLarge)?)
            .ok_or(ProjectError::SourceTooLarge)?;
    }
    Ok((format!("{:x}", hasher.finalize()), size))
}

#[cfg(test)]
mod tests {
    use super::*;
    use lecturetron_domain::{SegmentId, Word};
    use std::process::Command;

    #[test]
    fn creation_publishes_a_complete_versioned_project() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "هفته سوم").expect("project creation");
        let store = ProjectStore::open(&project.path).expect("published project opens");

        assert_eq!(store.schema_version().expect("schema version"), 7);
        assert_eq!(project.name, "هفته سوم");
        assert!(project.path.join("audio").is_dir());
        assert!(project.path.join("transcripts").is_dir());
        assert!(
            !root
                .path()
                .join(format!(".creating-{}", project.id.as_str()))
                .exists()
        );
    }

    #[test]
    fn empty_project_names_are_rejected_before_files_are_created() {
        let root = tempfile::tempdir().expect("temporary root");

        assert!(matches!(
            ProjectStore::create(root.path(), "  "),
            Err(ProjectError::EmptyName)
        ));
        assert_eq!(
            fs::read_dir(root.path()).expect("root is readable").count(),
            0
        );
    }

    #[test]
    fn interrupted_project_creation_removes_unpublished_staging() {
        let root = tempfile::tempdir().expect("temporary root");
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ProjectStore::create_with_staging_hook(root.path(), "Interrupted", |_| {
                panic!("simulated interruption before project publication");
            });
        }));

        assert!(result.is_err(), "the interruption hook should panic");
        assert_eq!(
            fs::read_dir(root.path())
                .expect("root remains readable")
                .count(),
            0,
            "an interrupted create must not leave a visible staging directory"
        );
    }

    #[test]
    fn project_discovery_reclaims_stale_staging_after_process_loss() {
        let root = tempfile::tempdir().expect("temporary root");
        let staging = root.path().join(".creating-lost-process");
        fs::create_dir_all(staging.join("audio")).expect("create stale staging");
        fs::write(staging.join("audio").join("partial.bin"), b"partial")
            .expect("write stale payload");

        let removed = recover_stale_project_staging_at(
            root.path(),
            SystemTime::now() + Duration::from_secs(1),
            Duration::ZERO,
        )
        .expect("recover stale staging");

        assert_eq!(removed, 1);
        assert!(!staging.exists());
    }

    #[test]
    fn process_crash_helper_chunk_publication() {
        let Ok(project_path) = std::env::var("LECTURETRON_CHUNK_CRASH_PROJECT") else {
            return;
        };
        let run_id =
            RunId::new(std::env::var("LECTURETRON_CHUNK_CRASH_RUN").expect("crash helper run ID"))
                .expect("run ID");
        let mut store = ProjectStore::open(Path::new(&project_path)).expect("project opens");
        let segments = [
            Segment {
                id: SegmentId::new("child-crash-segment-1").expect("segment ID"),
                start_seconds: 0.0,
                end_seconds: 1.0,
                text: "first".to_owned(),
                language_tag: Some("en".to_owned()),
                speaker: None,
                confidence: None,
                words: Vec::new(),
            },
            Segment {
                id: SegmentId::new("child-crash-segment-2").expect("segment ID"),
                start_seconds: 1.0,
                end_seconds: 2.0,
                text: "second".to_owned(),
                language_tag: Some("en".to_owned()),
                speaker: None,
                confidence: None,
                words: Vec::new(),
            },
        ];

        let _ = store.save_chunk_with_oom_retries_and_hook(
            &run_id,
            ChunkSave {
                ordinal: 0,
                start_seconds: 0.0,
                end_seconds: 2.0,
                segments: &segments,
                elapsed_ms: 10,
                error: None,
                cache_key: "child-crash-key",
            },
            0,
            || panic!("simulated process loss during chunk publication"),
        );
    }

    #[test]
    fn chunk_publication_recovery_survives_a_child_process_termination() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "Chunk child crash").expect("project");
        let mut store = ProjectStore::open(&project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: Some("balanced"),
                model_id: Some("fixture-model"),
                model_artifact_path: None,
                engine_id: Some("fixture-engine"),
                actual_device_json: Some("{\"api\":\"cpu\"}"),
                effective_config_json: "{}",
                source_digest: "child-crash-source",
                plan_fingerprint: "child-crash-plan",
            })
            .expect("run starts");
        drop(store);

        let child = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "tests::process_crash_helper_chunk_publication",
                "--nocapture",
            ])
            .env("LECTURETRON_CHUNK_CRASH_PROJECT", &project.path)
            .env("LECTURETRON_CHUNK_CRASH_RUN", run_id.as_str())
            .output()
            .expect("spawn chunk crash helper");
        assert!(
            !child.status.success(),
            "the child must terminate at the simulated process loss: {}",
            String::from_utf8_lossy(&child.stderr)
        );

        let mut store = ProjectStore::open(&project.path).expect("project reopens");
        assert!(
            store
                .chunk_transcripts(&run_id)
                .expect("chunk transcripts")
                .is_empty()
        );
        assert_eq!(
            store.engine_segment_count(&run_id).expect("segment count"),
            0
        );
        let persisted_run = store
            .runs()
            .expect("runs load")
            .into_iter()
            .find(|run| run.id == run_id)
            .expect("run remains");
        assert_eq!(persisted_run.state, "running");
        assert_eq!(persisted_run.chunks_done, 0);

        let retry_segment = Segment {
            id: SegmentId::new("retry-after-child-crash").expect("segment ID"),
            start_seconds: 0.0,
            end_seconds: 1.0,
            text: "retry".to_owned(),
            language_tag: Some("en".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        };
        store
            .save_chunk(
                &run_id,
                ChunkSave {
                    ordinal: 0,
                    start_seconds: 0.0,
                    end_seconds: 1.0,
                    segments: std::slice::from_ref(&retry_segment),
                    elapsed_ms: 20,
                    error: None,
                    cache_key: "retry-after-child-crash",
                },
            )
            .expect("same run retries after process loss");
        assert_eq!(
            store
                .chunk_transcripts(&run_id)
                .expect("retry transcript")
                .len(),
            1
        );
        assert_eq!(
            store.engine_segment_count(&run_id).expect("retry segments"),
            1
        );
    }

    #[test]
    fn process_crash_helper_revision_publication() {
        let Ok(project_path) = std::env::var("LECTURETRON_REVISION_CRASH_PROJECT") else {
            return;
        };
        let source_id = RevisionId::new(
            std::env::var("LECTURETRON_REVISION_CRASH_SOURCE").expect("crash helper source ID"),
        )
        .expect("source revision ID");
        let mut store = ProjectStore::open(Path::new(&project_path)).expect("project opens");
        let segments = [
            Segment {
                id: SegmentId::new("revision-child-segment-1").expect("segment ID"),
                start_seconds: 0.0,
                end_seconds: 1.0,
                text: "first changed".to_owned(),
                language_tag: Some("en".to_owned()),
                speaker: None,
                confidence: None,
                words: Vec::new(),
            },
            Segment {
                id: SegmentId::new("revision-child-segment-2").expect("segment ID"),
                start_seconds: 1.0,
                end_seconds: 2.0,
                text: "second changed".to_owned(),
                language_tag: Some("en".to_owned()),
                speaker: None,
                confidence: None,
                words: Vec::new(),
            },
        ];

        let _ = store.create_draft_revision_from_segments_with_hook(
            &source_id,
            "Child crash draft",
            "test",
            &segments,
            || panic!("simulated process loss during revision publication"),
        );
    }

    #[test]
    fn revision_publication_recovery_survives_a_child_process_termination() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "Revision child crash").expect("project");
        let mut store = ProjectStore::open(&project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: Some("balanced"),
                model_id: Some("fixture-model"),
                model_artifact_path: None,
                engine_id: Some("fixture-engine"),
                actual_device_json: Some("{\"api\":\"cpu\"}"),
                effective_config_json: "{}",
                source_digest: "revision-child-source",
                plan_fingerprint: "revision-child-plan",
            })
            .expect("run starts");
        let source_segment = Segment {
            id: SegmentId::new("revision-source-segment").expect("segment ID"),
            start_seconds: 0.0,
            end_seconds: 1.0,
            text: "original".to_owned(),
            language_tag: Some("en".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        };
        store
            .finish_run_with_segments(
                &run_id,
                "complete",
                10,
                None,
                Some(std::slice::from_ref(&source_segment)),
            )
            .expect("engine revision materializes");
        let source_id = store
            .runs()
            .expect("runs load")
            .into_iter()
            .find(|run| run.id == run_id)
            .and_then(|run| run.output_revision_id)
            .expect("source revision exists");
        drop(store);

        let child = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "tests::process_crash_helper_revision_publication",
                "--nocapture",
            ])
            .env("LECTURETRON_REVISION_CRASH_PROJECT", &project.path)
            .env("LECTURETRON_REVISION_CRASH_SOURCE", source_id.as_str())
            .output()
            .expect("spawn revision crash helper");
        assert!(
            !child.status.success(),
            "the child must terminate at the simulated process loss: {}",
            String::from_utf8_lossy(&child.stderr)
        );

        let mut store = ProjectStore::open(&project.path).expect("project reopens");
        let revisions = store.revisions().expect("revisions load");
        assert_eq!(revisions.len(), 1);
        assert_eq!(revisions[0].id, source_id);
        assert!(store.revision_snapshot(&source_id).is_ok());

        let retry_segment = Segment {
            id: SegmentId::new("revision-retry-segment").expect("segment ID"),
            start_seconds: 0.0,
            end_seconds: 1.0,
            text: "retry draft".to_owned(),
            language_tag: Some("en".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        };
        let draft_id = store
            .create_draft_revision_from_segments(
                &source_id,
                "Retry after child crash",
                "test",
                std::slice::from_ref(&retry_segment),
            )
            .expect("same project retries after process loss");
        assert_eq!(store.revisions().expect("revisions after retry").len(), 2);
        assert_eq!(
            store
                .revision_snapshot(&draft_id)
                .expect("retry draft loads")
                .segments,
            vec![retry_segment]
        );
    }

    #[test]
    fn process_crash_helper_migration() {
        let Ok(database_path) = std::env::var("LECTURETRON_MIGRATION_CRASH_DATABASE") else {
            return;
        };
        let mut connection = open_connection(Path::new(&database_path)).expect("database opens");
        let _ = migrate_with_hook(&mut connection, |version| {
            if version == 3 {
                panic!("simulated process loss during schema migration");
            }
            Ok(())
        });
    }

    #[test]
    fn migration_recovery_survives_a_child_process_termination() {
        let root = tempfile::tempdir().expect("temporary root");
        let database_path = root.path().join(DATABASE_NAME);
        let connection = Connection::open(&database_path).expect("database opens");
        connection
            .execute_batch(SCHEMA_V1)
            .expect("schema-one schema is created");
        connection
            .execute(
                "INSERT INTO projects(id, name, title, language, state, created_at, updated_at) \
                 VALUES('migration-child-project', 'Migration child', 'Migration child', 'fa', 'ready', 10, 10)",
                [],
            )
            .expect("project row is inserted");
        connection
            .pragma_update(None, "user_version", 1)
            .expect("schema-one version is recorded");
        drop(connection);

        let child = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "tests::process_crash_helper_migration",
                "--nocapture",
            ])
            .env("LECTURETRON_MIGRATION_CRASH_DATABASE", &database_path)
            .output()
            .expect("spawn migration crash helper");
        assert!(
            !child.status.success(),
            "the child must terminate at the simulated process loss: {}",
            String::from_utf8_lossy(&child.stderr)
        );

        let connection = Connection::open(&database_path).expect("database reopens");
        let version: u32 = connection
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .expect("schema version remains readable");
        let project_name: String = connection
            .query_row(
                "SELECT name FROM projects WHERE id='migration-child-project'",
                [],
                |row| row.get(0),
            )
            .expect("project row remains readable");
        assert_eq!(version, 1);
        assert_eq!(project_name, "Migration child");
        assert_eq!(
            connection
                .query_row(
                    "SELECT COUNT(*) FROM pragma_table_info('projects') WHERE name='config_json'",
                    [],
                    |row| row.get::<_, i64>(0),
                )
                .expect("migration column lookup"),
            0
        );
        drop(connection);

        let project_path = root.path().join("project");
        fs::create_dir_all(&project_path).expect("project directory");
        fs::rename(&database_path, project_path.join(DATABASE_NAME)).expect("move database");
        let store = ProjectStore::open(&project_path).expect("migration retries");
        assert_eq!(store.schema_version().expect("schema version"), 7);
        assert_eq!(
            store.summary().expect("project summary").name,
            "Migration child"
        );
    }

    #[test]
    fn schema_one_projects_migrate_without_losing_project_records() {
        let root = tempfile::tempdir().expect("temporary root");
        let path = root.path().join("legacy-rust-project");
        fs::create_dir_all(&path).expect("project directory");
        let db_path = path.join(DATABASE_NAME);
        let connection = Connection::open(&db_path).expect("schema-one database opens");
        connection
            .execute_batch(SCHEMA_V1)
            .expect("schema-one schema is created");
        connection
            .pragma_update(None, "user_version", 1)
            .expect("schema-one version is recorded");
        connection
            .execute(
                "INSERT INTO projects(id, name, title, language, state, created_at, updated_at) \
                 VALUES('project-v1', 'Existing project', 'Existing title', 'fa', 'ready', 10, 10)",
                [],
            )
            .expect("existing project row is inserted");
        connection
            .execute(
                "INSERT INTO runs(id, project_id, state, effective_config_json, started_at) \
                 VALUES('run-v1', 'project-v1', 'failed', '{}', 11)",
                [],
            )
            .expect("existing run row is inserted");
        drop(connection);

        let store = ProjectStore::open(&path).expect("schema-one project migrates");
        let summary = store.summary().expect("project remains readable");
        assert_eq!(store.schema_version().expect("schema version"), 7);
        assert_eq!(summary.name, "Existing project");
        assert_eq!(summary.title, "Existing title");
        assert_eq!(store.project_config_json().expect("default config"), "{}");
        assert_eq!(
            store.runs().expect("existing run is preserved")[0].model_artifact_path,
            None
        );
        assert_eq!(
            store.runs().expect("existing run is preserved")[0].model_artifact_digest,
            None
        );
        assert_eq!(
            store.runs().expect("existing run is preserved")[0].engine_capabilities_json,
            None
        );
    }

    #[test]
    fn failed_schema_migration_leaves_the_previous_version_intact() {
        let root = tempfile::tempdir().expect("temporary root");
        let path = root.path().join("migration-failure-project");
        fs::create_dir_all(&path).expect("project directory");
        let db_path = path.join(DATABASE_NAME);
        let connection = Connection::open(&db_path).expect("database opens");
        connection
            .execute_batch(SCHEMA_V1)
            .expect("schema-one schema is created");
        connection
            .execute(
                "INSERT INTO projects(id, name, title, language, state, created_at, updated_at) \
                 VALUES('project-failure', 'Migration fixture', 'Migration fixture', 'fa', 'ready', 10, 10)",
                [],
            )
            .expect("project row is inserted");
        connection
            .execute(
                "ALTER TABLE projects ADD COLUMN config_json TEXT NOT NULL DEFAULT '{}'",
                [],
            )
            .expect("duplicate migration column is pre-created");
        connection
            .pragma_update(None, "user_version", 1)
            .expect("schema-one version is recorded");
        drop(connection);

        assert!(matches!(
            ProjectStore::open(&path),
            Err(ProjectError::Database(_))
        ));

        let connection = Connection::open(&db_path).expect("database remains readable");
        let version: u32 = connection
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .expect("schema version remains readable");
        let name: String = connection
            .query_row(
                "SELECT name FROM projects WHERE id='project-failure'",
                [],
                |row| row.get(0),
            )
            .expect("project row remains readable");
        assert_eq!(version, 1);
        assert_eq!(name, "Migration fixture");
    }

    #[test]
    fn failed_late_schema_migration_rolls_back_all_prior_upgrade_steps() {
        let root = tempfile::tempdir().expect("temporary root");
        let path = root.path().join("late-migration-failure-project");
        fs::create_dir_all(&path).expect("project directory");
        let db_path = path.join(DATABASE_NAME);
        let connection = Connection::open(&db_path).expect("database opens");
        connection
            .execute_batch(SCHEMA_V1)
            .expect("schema-one schema is created");
        connection
            .execute(
                "INSERT INTO projects(id, name, title, language, state, created_at, updated_at) \
                 VALUES('project-late-failure', 'Late migration fixture', 'Late migration fixture', 'fa', 'ready', 10, 10)",
                [],
            )
            .expect("project row is inserted");
        connection
            .execute(
                "ALTER TABLE runs ADD COLUMN engine_capabilities_json TEXT",
                [],
            )
            .expect("late migration column is pre-created");
        connection
            .pragma_update(None, "user_version", 1)
            .expect("schema-one version is recorded");
        drop(connection);

        assert!(matches!(
            ProjectStore::open(&path),
            Err(ProjectError::Database(_))
        ));

        let connection = Connection::open(&db_path).expect("database remains readable");
        let version: u32 = connection
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .expect("schema version remains readable");
        let name: String = connection
            .query_row(
                "SELECT name FROM projects WHERE id='project-late-failure'",
                [],
                |row| row.get(0),
            )
            .expect("project row remains readable");
        let columns = {
            let mut statement = connection
                .prepare("PRAGMA table_info(runs)")
                .expect("runs columns are readable");
            statement
                .query_map([], |row| row.get::<_, String>(1))
                .expect("runs columns query succeeds")
                .collect::<Result<Vec<_>, _>>()
                .expect("runs columns collect")
        };
        let tables: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='revision_edit_commands'",
                [],
                |row| row.get(0),
            )
            .expect("migration table lookup succeeds");

        assert_eq!(version, 1);
        assert_eq!(name, "Late migration fixture");
        assert!(!columns.iter().any(|column| column == "range_start_ms"));
        assert!(!columns.iter().any(|column| column == "range_end_ms"));
        assert!(!columns.iter().any(|column| column == "model_artifact_path"));
        assert!(
            !columns
                .iter()
                .any(|column| column == "model_artifact_digest")
        );
        assert!(
            columns
                .iter()
                .any(|column| column == "engine_capabilities_json")
        );
        assert_eq!(tables, 0);
        assert!(
            connection
                .query_row(
                    "SELECT COUNT(*) FROM pragma_table_info('projects') WHERE name='config_json'",
                    [],
                    |row| row.get::<_, i64>(0),
                )
                .expect("project columns lookup succeeds")
                == 0
        );
    }

    #[test]
    fn run_artifact_digest_is_persisted_and_checked_when_resuming() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "Artifact identity").expect("project");
        let mut store = ProjectStore::open(project.path).expect("project opens");
        let original_digest = "a".repeat(64);
        let changed_digest = "b".repeat(64);
        let run_id = store
            .start_run_with_range_and_artifact_digest(
                RunStart {
                    profile: Some("balanced"),
                    model_id: Some("qwen3-asr-1.7b"),
                    model_artifact_path: Some("models/qwen3-asr-1.7b.gguf"),
                    engine_id: Some("wavo"),
                    actual_device_json: Some("{\"api\":\"vulkan\",\"adapter_id\":null}"),
                    effective_config_json: "{}",
                    source_digest: "source-digest",
                    plan_fingerprint: "plan-with-model-digest",
                },
                Some((500, 1_500)),
                Some(original_digest.as_str()),
            )
            .expect("run starts with artifact identity");
        store
            .finish_run(&run_id, "failed", 50, Some("interrupted"))
            .expect("run records interruption");

        let resume_input = || RunResume {
            model_id: "qwen3-asr-1.7b",
            model_artifact_path: Some("models/qwen3-asr-1.7b.gguf"),
            engine_id: "wavo",
            actual_device_json: "{\"api\":\"vulkan\",\"adapter_id\":null}",
            effective_config_json: "{}",
            source_digest: "source-digest",
            plan_fingerprint: "plan-with-model-digest",
        };
        assert!(matches!(
            store.resume_run_with_artifact_digest(
                &run_id,
                resume_input(),
                Some(changed_digest.as_str())
            ),
            Err(ProjectError::InvalidRunData(_))
        ));
        assert!(matches!(
            store.resume_run_with_artifact_digest(&run_id, resume_input(), None),
            Err(ProjectError::InvalidRunData(_))
        ));
        store
            .resume_run_with_artifact_digest(
                &run_id,
                resume_input(),
                Some(original_digest.as_str()),
            )
            .expect("run resumes with the same artifact");

        let persisted = store
            .runs()
            .expect("run history")
            .into_iter()
            .find(|run| run.id == run_id)
            .expect("run exists");
        assert_eq!(
            persisted.model_artifact_digest.as_deref(),
            Some(original_digest.as_str())
        );
        assert_eq!(persisted.range_ms, Some((500, 1_500)));
    }

    #[test]
    fn rejects_malformed_model_artifact_digests() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "Bad digest").expect("project");
        let mut store = ProjectStore::open(project.path).expect("project opens");

        let result = store.start_run_with_range_and_artifact_digest(
            RunStart {
                profile: None,
                model_id: Some("model"),
                model_artifact_path: None,
                engine_id: Some("wavo"),
                actual_device_json: None,
                effective_config_json: "{}",
                source_digest: "source",
                plan_fingerprint: "plan",
            },
            None,
            Some("not-a-sha256"),
        );

        assert!(matches!(result, Err(ProjectError::InvalidRunData(_))));
        assert!(store.runs().expect("run history").is_empty());
    }

    #[test]
    fn project_config_json_must_be_an_object_and_survives_reopening() {
        let root = tempfile::tempdir().expect("temporary root");
        let summary =
            ProjectStore::create(root.path(), "Project config").expect("project creation");
        let mut store = ProjectStore::open(&summary.path).expect("project opens");

        assert!(store.set_project_config_json("[]").is_err());
        store
            .set_project_config_json("{\"model\":{\"language\":\"en\"}}")
            .expect("object config saves");
        drop(store);

        assert_eq!(
            ProjectStore::open(&summary.path)
                .expect("project reopens")
                .project_config_json()
                .expect("saved config loads"),
            "{\"model\":{\"language\":\"en\"}}"
        );
    }

    #[test]
    fn python_projects_are_reported_as_legacy_instead_of_opened_empty() {
        let root = tempfile::tempdir().expect("temporary root");
        fs::write(root.path().join("project.json"), "{\"schema\":2}")
            .expect("legacy marker is writable");

        assert!(matches!(
            ProjectStore::open(root.path()),
            Err(ProjectError::LegacyProject(_))
        ));
    }

    #[test]
    fn project_discovery_returns_created_projects() {
        let root = tempfile::tempdir().expect("temporary root");
        ProjectStore::create(root.path(), "Alpha").expect("first project");
        ProjectStore::create(root.path(), "Beta").expect("second project");

        assert_eq!(
            ProjectStore::list(root.path()).expect("project list").len(),
            2
        );
    }

    #[test]
    fn source_copy_records_a_digest_and_keeps_the_original_name() {
        let root = tempfile::tempdir().expect("temporary root");
        let audio = root.path().join("lecture.wav");
        fs::write(&audio, b"generated test audio bytes").expect("audio fixture");
        let project = ProjectStore::create(root.path().join("projects"), "Audio test")
            .expect("project creation");
        let mut store = ProjectStore::open(project.path).expect("project opens");

        let source = store.add_source(&audio, true).expect("source copy");
        let saved = store.path().join(&source.path);

        assert!(source.copied);
        assert_eq!(source.original_name, "lecture.wav");
        assert_eq!(source.size_bytes, 26);
        assert!(saved.is_file());
        assert_eq!(store.sources().expect("source list"), [source]);
        assert_eq!(store.summary().expect("project summary").source_count, 1);
    }

    #[test]
    fn measured_source_duration_is_persisted_only_when_it_changes() {
        let root = tempfile::tempdir().expect("temporary root");
        let audio = root.path().join("lecture.wav");
        fs::write(&audio, b"generated test audio bytes").expect("audio fixture");
        let project = ProjectStore::create(root.path().join("projects"), "Duration test")
            .expect("project creation");
        let mut store = ProjectStore::open(project.path).expect("project opens");
        let source = store.add_source(&audio, true).expect("source copy");

        assert!(
            store
                .set_source_duration_ms(&source.id, 2_600)
                .expect("duration updates")
        );
        assert!(
            !store
                .set_source_duration_ms(&source.id, 2_600)
                .expect("same duration is a no-op")
        );
        assert_eq!(
            store.sources().expect("source list")[0].duration_ms,
            Some(2_600)
        );
        assert!(matches!(
            store.set_source_duration_ms(&source.id, -1),
            Err(ProjectError::InvalidSourceDuration)
        ));
    }

    #[test]
    fn source_reference_keeps_the_canonical_path() {
        let root = tempfile::tempdir().expect("temporary root");
        let audio = root.path().join("reference.wav");
        fs::write(&audio, b"reference audio").expect("audio fixture");
        let project = ProjectStore::create(root.path().join("projects"), "Reference test")
            .expect("project creation");
        let mut store = ProjectStore::open(project.path).expect("project opens");

        let source = store.add_source(&audio, false).expect("source reference");

        assert!(!source.copied);
        assert_eq!(
            PathBuf::from(source.path),
            audio.canonicalize().expect("canonical path")
        );
    }

    #[test]
    fn relinking_reference_source_preserves_identity_and_requires_matching_bytes() {
        let root = tempfile::tempdir().expect("temporary root");
        let original = root.path().join("original.wav");
        let replacement = root.path().join("restored.wav");
        let different = root.path().join("different.wav");
        fs::write(&original, b"lecture bytes").expect("original audio");
        fs::write(&replacement, b"lecture bytes").expect("matching replacement");
        fs::write(&different, b"different lecture").expect("different audio");
        let project = ProjectStore::create(root.path().join("projects"), "Relink reference")
            .expect("project creation");
        let mut store = ProjectStore::open(project.path).expect("project opens");
        let source = store
            .add_source(&original, false)
            .expect("source reference");
        fs::remove_file(&original).expect("original goes missing");

        assert!(matches!(
            store.relink_source(&source.id, &different),
            Err(ProjectError::SourceContentMismatch)
        ));
        assert_eq!(
            store.sources().expect("source remains unchanged")[0],
            source
        );

        let relinked = store
            .relink_source(&source.id, &replacement)
            .expect("matching audio relinks");

        assert_eq!(relinked.id, source.id);
        assert_eq!(relinked.digest, source.digest);
        assert!(!relinked.copied);
        assert_eq!(
            PathBuf::from(relinked.path),
            replacement.canonicalize().expect("canonical replacement")
        );
    }

    #[test]
    fn relinking_copied_source_restores_audio_inside_project() {
        let root = tempfile::tempdir().expect("temporary root");
        let original = root.path().join("original.wav");
        let replacement = root.path().join("renamed.wav");
        fs::write(&original, b"copied lecture bytes").expect("original audio");
        fs::write(&replacement, b"copied lecture bytes").expect("replacement audio");
        let project = ProjectStore::create(root.path().join("projects"), "Relink copy")
            .expect("project creation");
        let mut store = ProjectStore::open(project.path).expect("project opens");
        let source = store.add_source(&original, true).expect("source is copied");
        let missing_copy = store.path().join(&source.path);
        fs::remove_file(&missing_copy).expect("project copy goes missing");

        let relinked = store
            .relink_source(&source.id, &replacement)
            .expect("copied audio is restored");

        assert_eq!(relinked.id, source.id);
        assert!(relinked.copied);
        let restored = store.path().join(&relinked.path);
        assert!(restored.is_file());
        assert_eq!(
            fs::read(restored).expect("restored bytes"),
            b"copied lecture bytes"
        );
    }

    #[test]
    fn source_copy_streams_across_multiple_buffer_blocks() {
        let root = tempfile::tempdir().expect("temporary root");
        let audio = root.path().join("large-audio.wav");
        let bytes = vec![0x5a; 2 * 1024 * 1024 + 17];
        fs::write(&audio, &bytes).expect("audio fixture");
        let project = ProjectStore::create(root.path().join("projects"), "Large audio")
            .expect("project creation");
        let mut store = ProjectStore::open(project.path).expect("project opens");

        let source = store.add_source(&audio, true).expect("source copy");

        assert_eq!(
            source.size_bytes,
            i64::try_from(bytes.len()).expect("size fits")
        );
        assert_eq!(
            fs::metadata(store.path().join(source.path))
                .expect("copied file")
                .len(),
            bytes.len() as u64
        );
    }

    #[test]
    fn run_chunks_and_terminal_status_survive_reopening() {
        let root = tempfile::tempdir().expect("temporary root");
        let project =
            ProjectStore::create(root.path(), "Run persistence").expect("project creation");
        let mut store = ProjectStore::open(&project.path).expect("project opens");
        let run_id = store
            .start_run_with_range(
                RunStart {
                    profile: Some("lecture"),
                    model_id: Some("whisper-tiny"),
                    model_artifact_path: Some("C:/models/whisper-tiny.gguf"),
                    engine_id: Some("wavo"),
                    actual_device_json: Some("{\"kind\":\"cpu\"}"),
                    effective_config_json: "{}",
                    source_digest: "source-digest",
                    plan_fingerprint: "plan-fingerprint",
                },
                Some((12_000, 42_000)),
            )
            .expect("run starts");
        let output_segments = [Segment {
            id: SegmentId::new("engine-segment-1").expect("segment identifier"),
            start_seconds: 1.0,
            end_seconds: 2.0,
            text: "سلام lecture".to_owned(),
            language_tag: Some("fa".to_owned()),
            speaker: None,
            confidence: Some(0.9),
            words: vec![Word {
                text: "سلام".to_owned(),
                start_seconds: 1.0,
                end_seconds: 1.4,
                confidence: Some(0.9),
            }],
        }];
        store
            .save_chunk(
                &run_id,
                ChunkSave {
                    ordinal: 0,
                    start_seconds: 0.0,
                    end_seconds: 30.0,
                    segments: &output_segments,
                    elapsed_ms: 1200,
                    error: None,
                    cache_key: "chunk-key-0",
                },
            )
            .expect("chunk persists");
        store
            .finish_run(&run_id, "complete", 1500, None)
            .expect("run completes");
        drop(store);

        let mut store = ProjectStore::open(project.path).expect("project reopens");
        let runs = store.runs().expect("run history");
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].id, run_id);
        assert_eq!(runs[0].state, "complete");
        assert_eq!(
            runs[0].actual_device_json.as_deref(),
            Some("{\"kind\":\"cpu\"}")
        );
        assert_eq!(runs[0].chunks_total, 1);
        assert_eq!(runs[0].chunks_done, 1);
        assert_eq!(runs[0].elapsed_ms, Some(1500));
        assert_eq!(runs[0].range_ms, Some((12_000, 42_000)));
        let engine_revision = runs[0]
            .output_revision_id
            .as_ref()
            .expect("completed run has immutable engine revision");
        let engine_snapshot = store
            .revision_snapshot(engine_revision)
            .expect("engine revision snapshot");
        assert_eq!(engine_snapshot.revision.status, "engine");
        assert_eq!(engine_snapshot.segments, output_segments);

        let draft_id = store
            .create_draft_revision(engine_revision, "Reviewed lecture", "Suren")
            .expect("draft is created from engine output");
        store
            .edit_segment_text(&draft_id, &output_segments[0].id, &output_segments[0].text)
            .expect("no-op text save");
        assert_eq!(
            store
                .revision_snapshot(&draft_id)
                .expect("unchanged draft")
                .segments[0]
                .words,
            output_segments[0].words
        );
        store
            .edit_segment_text(&draft_id, &output_segments[0].id, "سلام lecture reviewed")
            .expect("draft text edit");
        let draft = store
            .revision_snapshot(&draft_id)
            .expect("edited draft snapshot");
        assert_eq!(draft.segments[0].text, "سلام lecture reviewed");
        assert_eq!(draft.segments[0].start_seconds, 1.0);
        assert_eq!(draft.segments[0].end_seconds, 2.0);
        assert!(draft.segments[0].words.is_empty());
        assert_eq!(draft.segments[0].confidence, None);
        assert!(
            store
                .revision_edit_history_state(&draft_id)
                .expect("edit history is available")
                .can_undo
        );
        let project_path = store.path().to_path_buf();
        drop(store);
        let mut store = ProjectStore::open(project_path).expect("edit history survives reopen");
        assert!(
            store
                .revision_edit_history_state(&draft_id)
                .expect("persisted history loads")
                .can_undo
        );
        assert_eq!(
            store
                .undo_segment_text_edit(&draft_id)
                .expect("persisted edit undoes"),
            Some(output_segments[0].id.clone())
        );
        assert_eq!(
            store
                .revision_snapshot(&draft_id)
                .expect("undo snapshot")
                .segments[0]
                .text,
            output_segments[0].text
        );
        assert!(
            store
                .revision_edit_history_state(&draft_id)
                .expect("redo is available")
                .can_redo
        );
        store
            .redo_segment_text_edit(&draft_id)
            .expect("persisted edit redoes");
        assert_eq!(
            store
                .revision_snapshot(&draft_id)
                .expect("redo snapshot")
                .segments[0]
                .text,
            "سلام lecture reviewed"
        );
        let right_id = store
            .split_segment(&draft_id, &output_segments[0].id, 1.5, "سلام", "lecture")
            .expect("segment split");
        let split = store.revision_snapshot(&draft_id).expect("split snapshot");
        assert_eq!(split.segments.len(), 2);
        assert_eq!(split.segments[1].id, right_id);
        assert_eq!(split.segments[1].start_seconds, 1.5);
        store
            .merge_segments(&draft_id, &output_segments[0].id, &right_id)
            .expect("adjacent segments merge");
        assert_eq!(
            store
                .revision_snapshot(&draft_id)
                .expect("merged snapshot")
                .segments[0]
                .text,
            "سلام lecture"
        );
        store
            .delete_segment(&draft_id, &output_segments[0].id)
            .expect("draft segment deletion");
        store
            .restore_engine_segment(&draft_id, &output_segments[0].id)
            .expect("engine segment restore");
        assert_eq!(
            store
                .revision_snapshot(&draft_id)
                .expect("restored snapshot")
                .segments,
            output_segments
        );
        let review_item_id = store
            .add_review_item(
                &draft_id,
                &output_segments[0].id,
                "flag",
                "check proper noun",
            )
            .expect("review flag");
        assert_eq!(store.review_items(&draft_id).expect("review list").len(), 1);
        store
            .resolve_review_item(&review_item_id, true)
            .expect("review item resolves");
        assert!(store.review_items(&draft_id).expect("updated review list")[0].resolved);
        assert_eq!(
            store
                .revision_snapshot(engine_revision)
                .expect("raw engine output remains unchanged")
                .segments,
            output_segments
        );
        store
            .publish_revision(&draft_id)
            .expect("edited revision publishes");
        assert!(matches!(
            store.edit_segment_text(&draft_id, &output_segments[0].id, "late edit"),
            Err(ProjectError::InvalidRunData(_))
        ));
    }

    #[test]
    fn merged_engine_revision_keeps_raw_chunk_output_recoverable() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "Merged output").expect("project");
        let mut store = ProjectStore::open(&project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: Some("lecture"),
                model_id: Some("whisper-tiny"),
                model_artifact_path: None,
                engine_id: Some("test"),
                actual_device_json: Some("{\"api\":\"cpu\"}"),
                effective_config_json: "{}",
                source_digest: "source-digest",
                plan_fingerprint: "merge-fingerprint",
            })
            .expect("run starts");
        let raw = [Segment {
            id: SegmentId::new("raw-chunk-segment").expect("raw ID"),
            start_seconds: 0.0,
            end_seconds: 2.0,
            text: "raw chunk text".to_owned(),
            language_tag: Some("fa".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        }];
        store
            .save_chunk(
                &run_id,
                ChunkSave {
                    ordinal: 0,
                    start_seconds: 0.0,
                    end_seconds: 2.0,
                    segments: &raw,
                    elapsed_ms: 20,
                    error: None,
                    cache_key: "merge-key",
                },
            )
            .expect("raw chunk persists");
        let merged = [Segment {
            id: SegmentId::new("merged-segment").expect("merged ID"),
            start_seconds: 0.2,
            end_seconds: 1.4,
            text: "merged transcript".to_owned(),
            language_tag: Some("fa".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        }];

        let chunks = store.chunk_transcripts(&run_id).expect("raw chunks load");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].segments, raw);
        store
            .finish_run_with_segments(&run_id, "complete", 40, None, Some(&merged))
            .expect("run completes with merged revision");

        assert_eq!(store.engine_segment_count(&run_id).expect("raw count"), 1);
        let revision_id = store.runs().expect("runs")[0]
            .output_revision_id
            .clone()
            .expect("engine revision exists");
        let snapshot = store
            .revision_snapshot(&revision_id)
            .expect("revision loads");
        assert_eq!(snapshot.segments, merged);
    }

    #[test]
    fn imported_revision_rolls_back_segments_when_review_metadata_is_invalid() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "Atomic revision").expect("project");
        let mut store = ProjectStore::open(project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: None,
                model_id: Some("fixture-model"),
                model_artifact_path: None,
                engine_id: Some("fixture-engine"),
                actual_device_json: Some("{\"api\":\"cpu\"}"),
                effective_config_json: "{}",
                source_digest: "source-digest",
                plan_fingerprint: "atomic-revision-plan",
            })
            .expect("run starts");
        let segment = Segment {
            id: SegmentId::new("atomic-segment").expect("segment ID"),
            start_seconds: 0.0,
            end_seconds: 1.0,
            text: "hello".to_owned(),
            language_tag: Some("en".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        };
        store
            .finish_run_with_segments(
                &run_id,
                "complete",
                10,
                None,
                Some(std::slice::from_ref(&segment)),
            )
            .expect("engine revision materializes");
        let source_id = store.runs().expect("runs")[0]
            .output_revision_id
            .clone()
            .expect("engine revision ID");
        let imported_id = RevisionId::new("atomic-imported-revision").expect("revision ID");
        let missing_segment_id = SegmentId::new("missing-segment").expect("missing segment ID");
        let invalid_review = [ImportedReviewItem {
            segment_id: &missing_segment_id,
            kind: "flag",
            body: "should not persist",
            resolved: false,
        }];

        let result = store.import_revision_snapshot(ImportedRevision {
            id: &imported_id,
            parent_id: Some(&source_id),
            source_id: &source_id,
            name: "Imported draft",
            author_label: "test",
            status: "draft",
            segments: std::slice::from_ref(&segment),
            review_items: &invalid_review,
        });

        assert!(matches!(result, Err(ProjectError::InvalidRunData(_))));
        assert_eq!(
            store.revisions().expect("revisions after rollback").len(),
            1
        );
        assert!(store.revision_snapshot(&imported_id).is_err());

        let valid_review = [ImportedReviewItem {
            segment_id: &segment.id,
            kind: "flag",
            body: "saved after rollback",
            resolved: false,
        }];
        store
            .import_revision_snapshot(ImportedRevision {
                id: &imported_id,
                parent_id: Some(&source_id),
                source_id: &source_id,
                name: "Imported draft",
                author_label: "test",
                status: "draft",
                segments: std::slice::from_ref(&segment),
                review_items: &valid_review,
            })
            .expect("same revision ID can be saved after rollback");
        assert_eq!(
            store
                .revision_snapshot(&imported_id)
                .expect("committed imported revision")
                .segments,
            vec![segment]
        );
        assert_eq!(
            store
                .review_items(&imported_id)
                .expect("review items")
                .len(),
            1
        );
    }

    #[test]
    fn transformed_draft_validation_does_not_publish_a_partial_revision() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "Atomic transform").expect("project");
        let mut store = ProjectStore::open(&project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: None,
                model_id: Some("fixture-model"),
                model_artifact_path: None,
                engine_id: Some("fixture-engine"),
                actual_device_json: Some("{\"api\":\"cpu\"}"),
                effective_config_json: "{}",
                source_digest: "source-digest",
                plan_fingerprint: "atomic-transform-plan",
            })
            .expect("run starts");
        let valid = Segment {
            id: SegmentId::new("transform-segment").expect("segment ID"),
            start_seconds: 0.0,
            end_seconds: 1.0,
            text: "hello".to_owned(),
            language_tag: Some("en".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        };
        store
            .finish_run_with_segments(
                &run_id,
                "complete",
                10,
                None,
                Some(std::slice::from_ref(&valid)),
            )
            .expect("engine revision materializes");
        let source_id = store.runs().expect("runs")[0]
            .output_revision_id
            .clone()
            .expect("source revision exists");
        let invalid = Segment {
            end_seconds: 0.25,
            start_seconds: 0.75,
            ..valid.clone()
        };

        assert!(matches!(
            store.create_draft_revision_from_segments(
                &source_id,
                "Invalid transformed draft",
                "test",
                &[invalid],
            ),
            Err(ProjectError::InvalidRunData(_))
        ));
        assert_eq!(
            store.revisions().expect("revisions after rollback").len(),
            1
        );
        assert!(store.revision_snapshot(&source_id).is_ok());

        let draft_id = store
            .create_draft_revision_from_segments(
                &source_id,
                "Valid transformed draft",
                "test",
                &[valid],
            )
            .expect("valid transformed draft publishes");
        assert_eq!(
            store
                .revision_snapshot(&draft_id)
                .expect("draft snapshot")
                .segments
                .len(),
            1
        );
    }

    #[test]
    fn transformed_draft_constraint_failure_rolls_back_after_partial_segment_insert() {
        let root = tempfile::tempdir().expect("temporary root");
        let project =
            ProjectStore::create(root.path(), "Atomic transform constraint").expect("project");
        let mut store = ProjectStore::open(&project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: None,
                model_id: Some("fixture-model"),
                model_artifact_path: None,
                engine_id: Some("fixture-engine"),
                actual_device_json: Some("{\"api\":\"cpu\"}"),
                effective_config_json: "{}",
                source_digest: "source-digest",
                plan_fingerprint: "atomic-transform-constraint-plan",
            })
            .expect("run starts");
        let source_segment = Segment {
            id: SegmentId::new("constraint-segment").expect("segment ID"),
            start_seconds: 0.0,
            end_seconds: 1.0,
            text: "hello".to_owned(),
            language_tag: Some("en".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        };
        store
            .finish_run_with_segments(
                &run_id,
                "complete",
                10,
                None,
                Some(std::slice::from_ref(&source_segment)),
            )
            .expect("engine revision materializes");
        let source_id = store.runs().expect("runs")[0]
            .output_revision_id
            .clone()
            .expect("source revision exists");
        let mut changed_segment = source_segment.clone();
        changed_segment.text = "changed".to_owned();

        let result = store.create_draft_revision_from_segments(
            &source_id,
            "Partially written draft",
            "test",
            &[source_segment, changed_segment],
        );
        assert!(matches!(result, Err(ProjectError::Database(_))));
        assert_eq!(
            store.revisions().expect("revisions after rollback").len(),
            1
        );
        assert!(store.revision_snapshot(&source_id).is_ok());

        let retry_segment = Segment {
            id: SegmentId::new("constraint-retry-segment").expect("segment ID"),
            start_seconds: 1.0,
            end_seconds: 2.0,
            text: "retry".to_owned(),
            language_tag: Some("en".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        };
        let draft_id = store
            .create_draft_revision_from_segments(
                &source_id,
                "Retry after rollback",
                "test",
                &[retry_segment],
            )
            .expect("retry publishes a complete draft");
        assert_eq!(
            store
                .revision_snapshot(&draft_id)
                .expect("retry snapshot")
                .segments
                .len(),
            1
        );
    }

    #[test]
    fn invalid_engine_output_rolls_back_run_completion_and_revision_materialization() {
        let root = tempfile::tempdir().expect("temporary root");
        let project =
            ProjectStore::create(root.path(), "Atomic engine output").expect("project creation");
        let mut store = ProjectStore::open(&project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: Some("balanced"),
                model_id: Some("fixture-model"),
                model_artifact_path: None,
                engine_id: Some("fixture-engine"),
                actual_device_json: Some("{\"api\":\"cpu\"}"),
                effective_config_json: "{}",
                source_digest: "source-digest",
                plan_fingerprint: "atomic-engine-output-plan",
            })
            .expect("run starts");
        let invalid = [Segment {
            id: SegmentId::new("invalid-engine-segment").expect("segment ID"),
            start_seconds: 4.0,
            end_seconds: 2.0,
            text: "invalid timing".to_owned(),
            language_tag: Some("en".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        }];

        assert!(matches!(
            store.finish_run_with_segments(&run_id, "complete", 12, None, Some(&invalid)),
            Err(ProjectError::InvalidRunData(_))
        ));
        let run_after_failure = store
            .runs()
            .expect("run history after rollback")
            .into_iter()
            .find(|run| run.id == run_id)
            .expect("run remains after rollback");
        assert_eq!(run_after_failure.state, "running");
        assert_eq!(run_after_failure.elapsed_ms, None);
        assert!(run_after_failure.output_revision_id.is_none());
        assert!(
            store
                .revisions()
                .expect("revisions after rollback")
                .is_empty()
        );

        let valid = [Segment {
            id: SegmentId::new("valid-engine-segment").expect("segment ID"),
            start_seconds: 2.0,
            end_seconds: 4.0,
            text: "valid timing".to_owned(),
            language_tag: Some("en".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        }];
        store
            .finish_run_with_segments(&run_id, "complete", 12, None, Some(&valid))
            .expect("valid completion retries after rollback");
        let completed = store
            .runs()
            .expect("completed run history")
            .into_iter()
            .find(|run| run.id == run_id)
            .expect("completed run remains");
        assert_eq!(completed.state, "complete");
        assert_eq!(completed.elapsed_ms, Some(12));
        let revision_id = completed
            .output_revision_id
            .expect("valid output revision materializes");
        assert_eq!(
            store
                .revision_snapshot(&revision_id)
                .expect("valid revision loads")
                .segments,
            valid
        );
    }

    #[test]
    fn rejects_non_json_effective_run_configuration() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "Invalid run").expect("project creation");
        let mut store = ProjectStore::open(project.path).expect("project opens");

        assert!(matches!(
            store.start_run(RunStart {
                profile: None,
                model_id: None,
                model_artifact_path: None,
                engine_id: None,
                actual_device_json: None,
                effective_config_json: "not-json",
                source_digest: "source-digest",
                plan_fingerprint: "plan-fingerprint",
            }),
            Err(ProjectError::InvalidRunData(_))
        ));
    }

    #[test]
    fn retrying_a_chunk_replaces_its_previous_engine_segments() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "Chunk retry").expect("project");
        let mut store = ProjectStore::open(project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: None,
                model_id: Some("whisper-tiny"),
                model_artifact_path: None,
                engine_id: Some("wavo"),
                actual_device_json: None,
                effective_config_json: "{}",
                source_digest: "source-digest",
                plan_fingerprint: "plan-fingerprint",
            })
            .expect("run starts");
        let first_output = [Segment {
            id: SegmentId::new("segment-before-retry").expect("segment identifier"),
            start_seconds: 0.0,
            end_seconds: 1.0,
            text: "old output".to_owned(),
            language_tag: Some("fa".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        }];
        store
            .save_chunk(
                &run_id,
                ChunkSave {
                    ordinal: 0,
                    start_seconds: 0.0,
                    end_seconds: 30.0,
                    segments: &first_output,
                    elapsed_ms: 1000,
                    error: None,
                    cache_key: "chunk-key-0",
                },
            )
            .expect("first attempt");
        store
            .save_chunk(
                &run_id,
                ChunkSave {
                    ordinal: 0,
                    start_seconds: 0.0,
                    end_seconds: 30.0,
                    segments: &[],
                    elapsed_ms: 800,
                    error: None,
                    cache_key: "chunk-key-0",
                },
            )
            .expect("retry attempt");

        let segment_count: i64 = store
            .connection
            .query_row(
                "SELECT COUNT(*) FROM engine_segments WHERE run_id=?1",
                [run_id.as_str()],
                |row| row.get(0),
            )
            .expect("segment count");
        let attempts: i64 = store
            .connection
            .query_row(
                "SELECT attempts FROM chunks WHERE run_id=?1 AND ordinal=0",
                [run_id.as_str()],
                |row| row.get(0),
            )
            .expect("attempt count");
        assert_eq!(segment_count, 0);
        assert_eq!(attempts, 2);
    }

    #[test]
    fn chunk_publication_rolls_back_when_engine_segment_persistence_fails() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "Atomic chunk").expect("project");
        let mut store = ProjectStore::open(&project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: Some("balanced"),
                model_id: Some("fixture-model"),
                model_artifact_path: None,
                engine_id: Some("fixture-engine"),
                actual_device_json: Some("{\"api\":\"cpu\"}"),
                effective_config_json: "{}",
                source_digest: "source-digest",
                plan_fingerprint: "atomic-chunk-plan",
            })
            .expect("run starts");
        let segments = [
            Segment {
                id: SegmentId::new("first-segment").expect("segment ID"),
                start_seconds: 0.0,
                end_seconds: 1.0,
                text: "first".to_owned(),
                language_tag: Some("en".to_owned()),
                speaker: None,
                confidence: None,
                words: Vec::new(),
            },
            Segment {
                id: SegmentId::new("overflowing-segment").expect("segment ID"),
                start_seconds: 1.0e20,
                end_seconds: 1.0e20,
                text: "second".to_owned(),
                language_tag: Some("en".to_owned()),
                speaker: None,
                confidence: None,
                words: Vec::new(),
            },
        ];

        assert!(
            store
                .save_chunk(
                    &run_id,
                    ChunkSave {
                        ordinal: 0,
                        start_seconds: 0.0,
                        end_seconds: 2.0,
                        segments: &segments,
                        elapsed_ms: 25,
                        error: None,
                        cache_key: "atomic-chunk-key",
                    },
                )
                .is_err()
        );

        let run = store
            .runs()
            .expect("run history after rollback")
            .into_iter()
            .find(|run| run.id == run_id)
            .expect("run remains after rollback");
        assert_eq!(run.state, "running");
        assert_eq!(run.chunks_total, 0);
        assert_eq!(run.chunks_done, 0);
        assert_eq!(run.chunks_failed, 0);
        assert!(
            store
                .chunks(&run_id)
                .expect("chunks after rollback")
                .is_empty()
        );
        assert_eq!(
            store
                .engine_segment_count(&run_id)
                .expect("engine segments after rollback"),
            0
        );

        let valid = [Segment {
            id: SegmentId::new("valid-after-rollback").expect("segment ID"),
            start_seconds: 0.0,
            end_seconds: 2.0,
            text: "valid retry".to_owned(),
            language_tag: Some("en".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        }];
        store
            .save_chunk(
                &run_id,
                ChunkSave {
                    ordinal: 0,
                    start_seconds: 0.0,
                    end_seconds: 2.0,
                    segments: &valid,
                    elapsed_ms: 25,
                    error: None,
                    cache_key: "atomic-chunk-key",
                },
            )
            .expect("valid chunk retries after rollback");
        assert_eq!(store.chunks(&run_id).expect("retried chunk").len(), 1);
        assert_eq!(
            store
                .engine_segment_count(&run_id)
                .expect("retried segment"),
            1
        );
    }

    #[test]
    fn resume_requires_matching_inputs_and_reuses_only_matching_chunks() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "Resume run").expect("project");
        let mut store = ProjectStore::open(project.path).expect("project opens");
        let run_id = store
            .start_run(RunStart {
                profile: Some("lecture"),
                model_id: Some("whisper-tiny"),
                model_artifact_path: Some("C:/models/whisper-tiny.gguf"),
                engine_id: Some("wavo"),
                actual_device_json: Some("{\"api\":\"cpu\"}"),
                effective_config_json: "{\"language\":\"fa\"}",
                source_digest: "source-digest",
                plan_fingerprint: "plan-fingerprint",
            })
            .expect("run starts");
        let first_output = [Segment {
            id: SegmentId::new("resumed-segment").expect("segment identifier"),
            start_seconds: 0.0,
            end_seconds: 1.0,
            text: "durable output".to_owned(),
            language_tag: Some("fa".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        }];
        store
            .save_chunk(
                &run_id,
                ChunkSave {
                    ordinal: 0,
                    start_seconds: 0.0,
                    end_seconds: 30.0,
                    segments: &first_output,
                    elapsed_ms: 900,
                    error: None,
                    cache_key: "cache-key-0",
                },
            )
            .expect("first chunk persists");
        store
            .finish_run(&run_id, "failed", 1200, Some("interrupted"))
            .expect("run records interruption");
        assert!(matches!(
            store.resume_run(
                &run_id,
                RunResume {
                    model_id: "whisper-tiny",
                    model_artifact_path: Some("C:/models/whisper-tiny.gguf"),
                    engine_id: "wavo",
                    actual_device_json: "{\"api\":\"cpu\"}",
                    effective_config_json: "{\"language\":\"fa\"}",
                    source_digest: "changed-source",
                    plan_fingerprint: "plan-fingerprint",
                }
            ),
            Err(ProjectError::InvalidRunData(_))
        ));
        store
            .resume_run(
                &run_id,
                RunResume {
                    model_id: "whisper-tiny",
                    model_artifact_path: Some("D:/models/whisper-tiny.gguf"),
                    engine_id: "wavo",
                    actual_device_json: "{\"api\":\"cpu\"}",
                    effective_config_json: "{\"language\":\"fa\"}",
                    source_digest: "source-digest",
                    plan_fingerprint: "plan-fingerprint",
                },
            )
            .expect("matching run resumes");
        assert!(
            store
                .reuse_chunk_if_match(&run_id, 0, "cache-key-0")
                .expect("cache lookup")
        );
        assert!(
            !store
                .reuse_chunk_if_match(&run_id, 1, "missing-key")
                .expect("cache miss")
        );
        store
            .finish_run(&run_id, "complete", 300, None)
            .expect("resumed run completes");

        let run = &store.runs().expect("run history")[0];
        assert_eq!(run.state, "complete");
        assert_eq!(run.effective_config_json, "{\"language\":\"fa\"}");
        assert_eq!(
            run.model_artifact_path.as_deref(),
            Some("D:/models/whisper-tiny.gguf")
        );
        assert_eq!(run.cache_reused, 1);
        assert_eq!(run.elapsed_ms, Some(1500));
        assert_eq!(
            store.engine_segment_count(&run_id).expect("segment count"),
            1
        );
    }

    #[test]
    fn interrupted_running_run_survives_reopen_and_reuses_completed_chunks() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "Interrupted run").expect("project");
        let run_id = {
            let mut store = ProjectStore::open(&project.path).expect("project opens");
            let run_id = store
                .start_run(RunStart {
                    profile: Some("lecture"),
                    model_id: Some("whisper-tiny"),
                    model_artifact_path: Some("models/whisper-tiny.gguf"),
                    engine_id: Some("wavo"),
                    actual_device_json: Some("{\"api\":\"cpu\"}"),
                    effective_config_json: "{\"language\":\"fa\"}",
                    source_digest: "source-digest",
                    plan_fingerprint: "plan-fingerprint",
                })
                .expect("run starts");
            let segments = [Segment {
                id: SegmentId::new("interrupted-segment").expect("segment identifier"),
                start_seconds: 0.0,
                end_seconds: 1.0,
                text: "durable output".to_owned(),
                language_tag: Some("fa".to_owned()),
                speaker: None,
                confidence: None,
                words: Vec::new(),
            }];
            store
                .save_chunk(
                    &run_id,
                    ChunkSave {
                        ordinal: 0,
                        start_seconds: 0.0,
                        end_seconds: 30.0,
                        segments: &segments,
                        elapsed_ms: 900,
                        error: None,
                        cache_key: "cache-key-0",
                    },
                )
                .expect("completed chunk persists");
            run_id
        };

        let mut reopened = ProjectStore::open(&project.path).expect("reopened project opens");
        let persisted = reopened
            .runs()
            .expect("run history reloads")
            .into_iter()
            .find(|run| run.id == run_id)
            .expect("interrupted run remains in history");
        assert_eq!(persisted.state, "running");
        assert_eq!(persisted.chunks_done, 1);
        assert_eq!(
            reopened
                .chunk_transcripts(&run_id)
                .expect("chunk reloads")
                .len(),
            1
        );

        reopened
            .resume_run(
                &run_id,
                RunResume {
                    model_id: "whisper-tiny",
                    model_artifact_path: Some("models/whisper-tiny.gguf"),
                    engine_id: "wavo",
                    actual_device_json: "{\"api\":\"cpu\"}",
                    effective_config_json: "{\"language\":\"fa\"}",
                    source_digest: "source-digest",
                    plan_fingerprint: "plan-fingerprint",
                },
            )
            .expect("matching interrupted run resumes");
        assert!(
            reopened
                .reuse_chunk_if_match(&run_id, 0, "cache-key-0")
                .expect("cached chunk lookup")
        );
        reopened
            .finish_run(&run_id, "complete", 300, None)
            .expect("resumed run completes");

        let completed = reopened
            .runs()
            .expect("completed run history")
            .into_iter()
            .find(|run| run.id == run_id)
            .expect("completed run remains in history");
        assert_eq!(completed.state, "complete");
        assert_eq!(completed.cache_reused, 1);
        assert_eq!(completed.chunks_done, 1);
    }
}
