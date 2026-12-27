//! Versioned local project persistence and atomic project creation.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use lecturetron_domain::{ProjectId, SourceId};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::Serialize;
use sha2::{Digest, Sha256};
use thiserror::Error;
use uuid::Uuid;

const DATABASE_NAME: &str = "project.sqlite3";
const CURRENT_SCHEMA_VERSION: u32 = 1;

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
    #[error("source file size exceeds the project store limit")]
    SourceTooLarge,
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
        let name = name.trim();
        if name.is_empty() {
            return Err(ProjectError::EmptyName);
        }
        let root = root.as_ref();
        fs::create_dir_all(root)?;
        let id = Uuid::new_v4().to_string();
        let project_id = ProjectId::new(id.clone()).ok_or(ProjectError::InvalidIdentifier)?;
        let staging = root.join(format!(".creating-{id}"));
        let destination = root.join(format!("project-{id}"));
        fs::create_dir(&staging)?;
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
        if let Err(error) = fs::rename(&staging, &destination) {
            let _ = fs::remove_dir_all(&staging);
            return Err(ProjectError::Io(error));
        }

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

fn open_connection(path: &Path) -> Result<Connection, ProjectError> {
    let connection = Connection::open(path)?;
    connection.pragma_update(None, "foreign_keys", true)?;
    connection.pragma_update(None, "journal_mode", "WAL")?;
    connection.pragma_update(None, "synchronous", "FULL")?;
    Ok(connection)
}

fn migrate(connection: &mut Connection) -> Result<(), ProjectError> {
    let version: u32 = connection.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    if version > CURRENT_SCHEMA_VERSION {
        return Err(ProjectError::NewerSchema {
            found: version,
            supported: CURRENT_SCHEMA_VERSION,
        });
    }
    if version == 0 {
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        transaction.execute_batch(SCHEMA_V1)?;
        transaction.pragma_update(None, "user_version", CURRENT_SCHEMA_VERSION)?;
        transaction.commit()?;
    }
    Ok(())
}

fn unix_time() -> Result<i64, ProjectError> {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| ProjectError::InvalidClock)?
        .as_secs();
    i64::try_from(seconds).map_err(|_| ProjectError::InvalidClock)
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

    #[test]
    fn creation_publishes_a_complete_versioned_project() {
        let root = tempfile::tempdir().expect("temporary root");
        let project = ProjectStore::create(root.path(), "هفته سوم").expect("project creation");
        let store = ProjectStore::open(&project.path).expect("published project opens");

        assert_eq!(store.schema_version().expect("schema version"), 1);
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
}
