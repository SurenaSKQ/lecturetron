use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use lecturetron_models::{
    ModelAdapter, ModelError, ModelQualification, ModelVariant, inspect_artifact,
    verify_variant_artifact,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use thiserror::Error;
use uuid::Uuid;

/// Result of downloading or reusing a pinned catalog artifact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ModelFetchSummary {
    pub schema_version: u32,
    pub variant_id: String,
    pub path: PathBuf,
    pub artifact_bytes: u64,
    pub sha256: String,
    pub reused_existing: Option<bool>,
}

/// Stable phase labels emitted while a model is being fetched.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFetchPhase {
    Resolving,
    Downloading,
    Verifying,
    Complete,
}

/// Immutable progress snapshot suitable for CLI output or GUI state updates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ModelFetchProgress {
    pub schema_version: u32,
    pub variant_id: String,
    pub phase: ModelFetchPhase,
    pub received_bytes: u64,
    pub total_bytes: Option<u64>,
}

/// Errors while resolving, fetching, or verifying a model artifact.
#[derive(Debug, Error)]
pub enum ModelFetchError {
    #[error("model fetch was cancelled")]
    Cancelled,
    #[error("no downloadable model variant named {0}")]
    UnknownVariant(String),
    #[error("model download failed: {0}")]
    Network(String),
    #[error("model runtime fetch failed: {0}")]
    Runtime(String),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Model(#[from] ModelError),
}

/// Returns the platform user-data model directory shared by the Rust surfaces.
/// This matches Python's `platformdirs.user_data_dir("lecturetron") / "models"`
/// contract while keeping path resolution in one workflow layer.
pub fn default_models_directory() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("lecturetron")
        .join("models")
}

static ACTIVE_PARTIALS: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();

struct PartialDownloadGuard {
    path: PathBuf,
}

impl PartialDownloadGuard {
    fn register(path: &Path) -> Self {
        let active = ACTIVE_PARTIALS.get_or_init(|| Mutex::new(HashSet::new()));
        active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(path.to_path_buf());
        Self {
            path: path.to_path_buf(),
        }
    }
}

impl Drop for PartialDownloadGuard {
    fn drop(&mut self) {
        if let Some(active) = ACTIVE_PARTIALS.get() {
            active
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&self.path);
        }
    }
}

/// Removes partial model files left by a process that terminated during a
/// download. Published artifacts and partials owned by this process are kept.
pub fn recover_interrupted_model_downloads(
    models_dir: impl AsRef<Path>,
) -> Result<usize, ModelFetchError> {
    let models_dir = models_dir.as_ref();
    if !models_dir.is_dir() {
        return Ok(0);
    }
    let active = ACTIVE_PARTIALS.get_or_init(|| Mutex::new(HashSet::new()));
    let active = active
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let mut pending = vec![models_dir.to_path_buf()];
    let mut removed = 0usize;
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            let path = entry.path();
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                if entry.file_name() != ".locks" {
                    pending.push(path);
                }
                continue;
            }
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if file_type.is_file()
                && name.starts_with('.')
                && name.ends_with(".partial")
                && !active.contains(&path)
            {
                fs::remove_file(path)?;
                removed = removed.saturating_add(1);
            }
        }
    }
    Ok(removed)
}

/// Fetches a model variant through its adapter's pinned catalog and verifies
/// upstream content before returning the resolved local artifact path.
pub fn fetch_model_variant(
    variant_id: &str,
    models_dir: impl AsRef<Path>,
) -> Result<ModelFetchSummary, ModelFetchError> {
    fetch_model_variant_with_progress(variant_id, models_dir, |_| {})
}

/// Installs a catalog model from an offline local artifact into the shared
/// model directory. The artifact is checked for its catalog format and pinned
/// digest before it becomes visible at the final path.
pub fn install_model_variant(
    variant_id: &str,
    source: impl AsRef<Path>,
    models_dir: impl AsRef<Path>,
) -> Result<ModelFetchSummary, ModelFetchError> {
    recover_interrupted_model_downloads(models_dir.as_ref())?;
    let variant = super::model_catalog()
        .variants
        .into_iter()
        .find(|variant| variant.id == variant_id)
        .ok_or_else(|| ModelFetchError::UnknownVariant(variant_id.to_owned()))?;
    install_variant(&variant, source.as_ref(), models_dir.as_ref())
}

fn install_variant(
    variant: &ModelVariant,
    source: &Path,
    models_dir: &Path,
) -> Result<ModelFetchSummary, ModelFetchError> {
    let artifact = inspect_artifact(source)?;
    if artifact.format != variant.artifact_format {
        return Err(ModelError::UnsupportedFormat {
            adapter: variant.adapter.as_str(),
            format: artifact.format,
        }
        .into());
    }
    verify_variant_artifact(source, variant)?;

    let variant_dir = models_dir.join(&variant.id);
    fs::create_dir_all(&variant_dir)?;
    let target = variant_dir.join(&variant.file_name);
    if target.is_file() {
        let existing = inspect_artifact(&target)?;
        if existing.format != variant.artifact_format {
            return Err(ModelError::UnsupportedFormat {
                adapter: variant.adapter.as_str(),
                format: existing.format,
            }
            .into());
        }
        verify_variant_artifact(&target, variant)?;
        return summary(variant, target.clone(), Some(true), file_sha256(&target)?);
    }
    if source == target {
        return summary(variant, target, Some(true), file_sha256(source)?);
    }

    let partial = variant_dir.join(format!(".{}.{}.partial", variant.file_name, Uuid::new_v4()));
    let _partial_guard = PartialDownloadGuard::register(&partial);
    let result = (|| {
        let mut input = fs::File::open(source)?;
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&partial)?;
        io::copy(&mut input, &mut output)?;
        output.sync_all()?;
        verify_variant_artifact(&partial, variant)?;
        fs::rename(&partial, &target)?;
        summary(variant, target.clone(), Some(false), file_sha256(&target)?)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&partial);
    }
    result
}

/// Fetches a model and emits byte-level snapshots during transfer and verify.
pub fn fetch_model_variant_with_progress(
    variant_id: &str,
    models_dir: impl AsRef<Path>,
    mut progress: impl FnMut(ModelFetchProgress),
) -> Result<ModelFetchSummary, ModelFetchError> {
    fetch_model_variant_with_control(variant_id, models_dir, |snapshot| {
        progress(snapshot);
        true
    })
}

/// Fetches a model while reporting progress and checking whether work should
/// continue. Returning `false` cancels before publishing an incomplete file.
pub fn fetch_model_variant_with_control(
    variant_id: &str,
    models_dir: impl AsRef<Path>,
    mut progress: impl FnMut(ModelFetchProgress) -> bool,
) -> Result<ModelFetchSummary, ModelFetchError> {
    recover_interrupted_model_downloads(models_dir.as_ref())?;
    let variant = super::model_catalog()
        .variants
        .into_iter()
        .find(|variant| variant.id == variant_id)
        .ok_or_else(|| ModelFetchError::UnknownVariant(variant_id.to_owned()))?;
    if !progress(progress_snapshot(
        &variant,
        ModelFetchPhase::Resolving,
        0,
        Some(variant.artifact_bytes),
    )) {
        return Err(ModelFetchError::Cancelled);
    }
    let artifact = match variant.adapter {
        ModelAdapter::WhisperCpp | ModelAdapter::TranscribeCpp => {
            fetch_variant(&variant, models_dir.as_ref(), &mut progress)?
        }
        ModelAdapter::TinyAsr => {
            let artifact = fetch_variant(&variant, models_dir.as_ref(), &mut progress)?;
            ensure_tinyasr_vad(models_dir.as_ref(), &mut progress)?;
            artifact
        }
        ModelAdapter::Wavo
            if variant.source_revision.is_some() && variant.source_sha256.is_some() =>
        {
            fetch_variant(&variant, models_dir.as_ref(), &mut progress)?
        }
        ModelAdapter::Wavo => {
            if let Some(path) = find_variant_artifact(&variant, models_dir.as_ref())? {
                let total = fs::metadata(&path)?.len();
                if !progress(progress_snapshot(
                    &variant,
                    ModelFetchPhase::Verifying,
                    total,
                    Some(total),
                )) {
                    return Err(ModelFetchError::Cancelled);
                }
                let sha256 = file_sha256(&path)?;
                verify_runtime_artifact_digest(&variant, &sha256)?;
                summary(&variant, path, Some(true), sha256)?
            } else {
                let cache_dir = models_dir.as_ref().join("wavo-hub");
                let mut cancelled = false;
                let path = lecturetron_infer_wavo::fetch_model_artifact_with_control(
                    &variant.id,
                    cache_dir,
                    |done, total| {
                        cancelled = !progress(progress_snapshot(
                            &variant,
                            ModelFetchPhase::Downloading,
                            done,
                            Some(total),
                        ));
                        !cancelled
                    },
                )
                .map_err(|error| {
                    if cancelled {
                        ModelFetchError::Cancelled
                    } else {
                        ModelFetchError::Runtime(error.to_string())
                    }
                })?;
                let total = fs::metadata(&path)?.len();
                if !progress(progress_snapshot(
                    &variant,
                    ModelFetchPhase::Verifying,
                    total,
                    Some(total),
                )) {
                    return Err(ModelFetchError::Cancelled);
                }
                let sha256 = file_sha256(&path)?;
                verify_runtime_artifact_digest(&variant, &sha256)?;
                summary(&variant, path, None, sha256)?
            }
        }
    };
    let _ = progress(progress_snapshot(
        &variant,
        ModelFetchPhase::Complete,
        artifact.artifact_bytes,
        Some(artifact.artifact_bytes),
    ));
    Ok(artifact)
}

fn ensure_tinyasr_vad(
    models_dir: &Path,
    progress: &mut impl FnMut(ModelFetchProgress) -> bool,
) -> Result<ModelFetchSummary, ModelFetchError> {
    let variant = ModelVariant {
        id: "tinyasr-common".to_owned(),
        family: "tinyasr".to_owned(),
        maker: "TinyASR".to_owned(),
        license: Some("Apache-2.0".to_owned()),
        adapter: ModelAdapter::TinyAsr,
        artifact_format: lecturetron_models::ModelArtifactFormat::TinyAsr,
        file_name: "silero_vad.onnx.gz".to_owned(),
        repository: "TelegramMessenger/TinyASR".to_owned(),
        quantization: None,
        source_revision: Some("0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239".to_owned()),
        source_sha256: Some(
            "281ab734f1e7a18636f401eb495d92d85d6fb535ea3b0799592f4a1063625d4b".to_owned(),
        ),
        language_tags: Vec::new(),
        artifact_bytes: 1_936_861,
        word_timing: false,
        hotwords: false,
        supports_translation: Some(false),
        qualification: ModelQualification::Candidate,
        memory_measurements: Vec::new(),
    };
    fetch_variant(&variant, models_dir, progress)
}

/// Finds an already downloaded artifact by catalog filename, including the
/// Hugging Face snapshot layout used by Wavo and older manually organized
/// model directories. The returned file is verified by `fetch_model_variant`
/// before it is reused for a run.
pub fn find_local_model_artifact(
    variant_id: &str,
    models_dir: impl AsRef<Path>,
) -> Result<Option<PathBuf>, ModelFetchError> {
    let variant = super::model_catalog()
        .variants
        .into_iter()
        .find(|variant| variant.id == variant_id)
        .ok_or_else(|| ModelFetchError::UnknownVariant(variant_id.to_owned()))?;
    find_variant_artifact(&variant, models_dir.as_ref())
}

fn find_variant_artifact(
    variant: &ModelVariant,
    models_dir: &Path,
) -> Result<Option<PathBuf>, ModelFetchError> {
    let preferred = [
        models_dir.join(&variant.id).join(&variant.file_name),
        models_dir.join(&variant.file_name),
    ];
    if let Some(path) = preferred.into_iter().find(|path| path.is_file()) {
        return Ok(Some(path));
    }
    if !models_dir.is_dir() {
        return Ok(None);
    }
    let mut pending = vec![models_dir.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if file_type.is_file() && entry.file_name() == variant.file_name.as_str() {
                return Ok(Some(entry.path()));
            }
            if file_type.is_dir() && entry.file_name() != ".locks" {
                pending.push(entry.path());
            }
        }
    }
    Ok(None)
}

fn fetch_variant(
    variant: &ModelVariant,
    models_dir: &Path,
    progress: &mut impl FnMut(ModelFetchProgress) -> bool,
) -> Result<ModelFetchSummary, ModelFetchError> {
    let revision = variant
        .source_revision
        .as_deref()
        .ok_or_else(|| ModelFetchError::UnknownVariant(variant.id.clone()))?;
    if variant.source_sha256.is_none() {
        return Err(ModelFetchError::UnknownVariant(variant.id.clone()));
    }
    if let Some(path) = find_variant_artifact(variant, models_dir)? {
        if !progress(progress_snapshot(
            variant,
            ModelFetchPhase::Verifying,
            0,
            Some(variant.artifact_bytes),
        )) {
            return Err(ModelFetchError::Cancelled);
        }
        verify_variant_artifact(&path, variant)?;
        let sha256 = variant
            .source_sha256
            .clone()
            .ok_or_else(|| ModelFetchError::UnknownVariant(variant.id.clone()))?;
        return summary(variant, path, Some(true), sha256);
    }

    let variant_dir = models_dir.join(&variant.id);
    fs::create_dir_all(&variant_dir)?;
    let target = variant_dir.join(&variant.file_name);

    let partial = variant_dir.join(format!(".{}.{}.partial", variant.file_name, Uuid::new_v4()));
    let _partial_guard = PartialDownloadGuard::register(&partial);
    let result = (|| {
        let url = artifact_url(variant, revision);
        let response = ureq::get(&url)
            .call()
            .map_err(|error| ModelFetchError::Network(error.to_string()))?;
        let response_bytes = response.body().content_length();
        let total_bytes = response_bytes.or(Some(variant.artifact_bytes));
        let received_bytes = stream_download(
            response.into_body().into_reader(),
            &partial,
            variant,
            total_bytes,
            progress,
        )?;

        if !progress(progress_snapshot(
            variant,
            ModelFetchPhase::Verifying,
            received_bytes,
            total_bytes,
        )) {
            return Err(ModelFetchError::Cancelled);
        }
        publish_verified(variant, &partial, &target)
    })();

    if result.is_err() {
        let _ = fs::remove_file(partial);
    }
    result
}

fn artifact_url(variant: &ModelVariant, revision: &str) -> String {
    let file_name = if variant.adapter == ModelAdapter::TinyAsr {
        format!("models/{}", variant.file_name)
    } else {
        variant.file_name.clone()
    };
    format!(
        "https://huggingface.co/{}/resolve/{revision}/{file_name}",
        variant.repository
    )
}

fn stream_download(
    mut reader: impl Read,
    partial: &Path,
    variant: &ModelVariant,
    total_bytes: Option<u64>,
    progress: &mut impl FnMut(ModelFetchProgress) -> bool,
) -> Result<u64, ModelFetchError> {
    let result = (|| {
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(partial)?;
        let mut received_bytes = 0_u64;
        let mut buffer = [0_u8; 256 * 1024];
        loop {
            let count = reader.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            output.write_all(&buffer[..count])?;
            received_bytes = received_bytes.saturating_add(count as u64);
            if !progress(progress_snapshot(
                variant,
                ModelFetchPhase::Downloading,
                received_bytes,
                total_bytes,
            )) {
                return Err(ModelFetchError::Cancelled);
            }
        }
        output.sync_all()?;
        Ok(received_bytes)
    })();
    if result.is_err() {
        let _ = fs::remove_file(partial);
    }
    result
}

fn progress_snapshot(
    variant: &ModelVariant,
    phase: ModelFetchPhase,
    received_bytes: u64,
    total_bytes: Option<u64>,
) -> ModelFetchProgress {
    ModelFetchProgress {
        schema_version: 1,
        variant_id: variant.id.clone(),
        phase,
        received_bytes,
        total_bytes,
    }
}

fn publish_verified(
    variant: &ModelVariant,
    partial: &Path,
    target: &Path,
) -> Result<ModelFetchSummary, ModelFetchError> {
    verify_variant_artifact(partial, variant)?;
    fs::rename(partial, target)?;
    summary(
        variant,
        target.to_path_buf(),
        Some(false),
        variant
            .source_sha256
            .clone()
            .ok_or_else(|| ModelFetchError::UnknownVariant(variant.id.clone()))?,
    )
}

fn summary(
    variant: &ModelVariant,
    path: PathBuf,
    reused_existing: Option<bool>,
    sha256: String,
) -> Result<ModelFetchSummary, ModelFetchError> {
    let artifact_bytes = fs::metadata(&path)?.len();
    Ok(ModelFetchSummary {
        schema_version: 1,
        variant_id: variant.id.clone(),
        path,
        artifact_bytes,
        sha256,
        reused_existing,
    })
}

fn file_sha256(path: &Path) -> Result<String, ModelFetchError> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn verify_runtime_artifact_digest(variant: &ModelVariant, actual: &str) -> Result<(), ModelError> {
    let Some(expected) = variant.source_sha256.as_deref() else {
        return Ok(());
    };
    if expected == actual {
        return Ok(());
    }
    Err(ModelError::DigestMismatch {
        expected: expected.to_owned(),
        actual: actual.to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use lecturetron_models::whisper_cpp_variants;
    use sha2::Digest;
    use std::process::Command;

    #[test]
    fn default_models_directory_matches_the_python_data_contract() {
        let directory = default_models_directory();
        assert_eq!(
            directory.file_name().and_then(|name| name.to_str()),
            Some("models")
        );
        assert_eq!(
            directory
                .parent()
                .and_then(|parent| parent.file_name())
                .and_then(|name| name.to_str()),
            Some("lecturetron")
        );
    }

    #[test]
    fn tinyasr_fetch_uses_the_repository_models_prefix() {
        let variant = lecturetron_models::tinyasr_variants()
            .into_iter()
            .find(|variant| variant.id == "tinyasr-fa")
            .expect("Persian TinyASR variant");
        let url = artifact_url(
            &variant,
            variant
                .source_revision
                .as_deref()
                .expect("pinned TinyASR revision"),
        );
        assert!(url.ends_with("/models/fa.tzf.gz"));
    }

    #[test]
    fn rejects_unknown_variant_without_creating_model_directories() {
        let directory = tempfile::tempdir().expect("temporary directory");

        assert!(matches!(
            fetch_model_variant("unknown", directory.path()),
            Err(ModelFetchError::UnknownVariant(id)) if id == "unknown"
        ));
        assert_eq!(
            fs::read_dir(directory.path())
                .expect("list directory")
                .count(),
            0
        );
    }

    #[test]
    fn reuses_only_a_checksum_valid_existing_artifact() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let variant = whisper_cpp_variants()
            .into_iter()
            .find(|variant| variant.id == "whisper-cpp-tiny-q8_0")
            .expect("tiny variant");
        let variant_dir = directory.path().join(&variant.id);
        fs::create_dir_all(&variant_dir).expect("variant directory");
        let path = variant_dir.join(&variant.file_name);
        fs::write(&path, b"not the catalog artifact").expect("write invalid artifact");
        let mut ignored_progress = |_| true;

        assert!(matches!(
            fetch_variant(&variant, directory.path(), &mut ignored_progress),
            Err(ModelFetchError::Model(ModelError::DigestMismatch { .. }))
        ));
        assert_eq!(
            fs::read(&path).expect("read existing file"),
            b"not the catalog artifact"
        );
    }

    #[test]
    fn existing_verified_artifact_emits_verifying_progress() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let variant_dir = directory.path().join("fixture");
        fs::create_dir_all(&variant_dir).expect("variant directory");
        let bytes = b"already cached model";
        let mut variant = whisper_cpp_variants()
            .into_iter()
            .find(|variant| variant.id == "whisper-cpp-tiny-q8_0")
            .expect("tiny variant");
        variant.id = "fixture".to_owned();
        variant.file_name = "model.ggml".to_owned();
        variant.source_sha256 = Some(format!("{:x}", sha2::Sha256::digest(bytes)));
        fs::write(variant_dir.join(&variant.file_name), bytes).expect("write cached model");
        let mut phases = Vec::new();

        let fetched = fetch_variant(&variant, directory.path(), &mut |event| {
            phases.push(event.phase);
            true
        })
        .expect("cached model is reused");

        assert_eq!(fetched.reused_existing, Some(true));
        assert_eq!(phases, vec![ModelFetchPhase::Verifying]);
    }

    #[test]
    fn installs_and_reuses_a_verified_offline_artifact_atomically() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("offline.ggml");
        let bytes = b"lmggoffline model";
        fs::write(&source, bytes).expect("write offline artifact");
        let mut variant = whisper_cpp_variants()
            .into_iter()
            .find(|variant| variant.id == "whisper-cpp-tiny-q8_0")
            .expect("tiny variant");
        variant.id = "offline-fixture".to_owned();
        variant.file_name = "model.ggml".to_owned();
        variant.source_sha256 = Some(format!("{:x}", Sha256::digest(bytes)));

        let installed = install_variant(&variant, &source, directory.path())
            .expect("offline artifact installs");
        assert_eq!(installed.reused_existing, Some(false));
        assert_eq!(
            fs::read(&installed.path).expect("installed artifact reads"),
            bytes
        );

        let reused = install_variant(&variant, &source, directory.path())
            .expect("verified artifact is reused");
        assert_eq!(reused.reused_existing, Some(true));
        assert_eq!(reused.path, installed.path);
    }

    #[test]
    fn offline_install_reclaims_stale_download_partials_before_verifying() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let stale_dir = directory.path().join("stale-variant");
        fs::create_dir_all(&stale_dir).expect("stale variant directory");
        let stale = stale_dir.join(".model.gguf.download.partial");
        fs::write(&stale, b"interrupted download").expect("write stale partial");
        let source = directory.path().join("bad.ggml");
        fs::write(&source, b"lmggnot the pinned artifact").expect("write bad artifact");

        let result = install_model_variant("whisper-cpp-tiny-q8_0", &source, directory.path());

        assert!(matches!(
            result,
            Err(ModelFetchError::Model(ModelError::DigestMismatch { .. }))
        ));
        assert!(!stale.exists());
    }

    #[test]
    fn discovers_and_reuses_artifact_in_hub_snapshot_layout() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let bytes = b"cached catalog model";
        let mut variant = whisper_cpp_variants()
            .into_iter()
            .find(|variant| variant.id == "whisper-cpp-tiny-q8_0")
            .expect("tiny variant");
        variant.id = "fixture".to_owned();
        variant.file_name = "model.ggml".to_owned();
        variant.source_sha256 = Some(format!("{:x}", Sha256::digest(bytes)));
        let cached_path = directory
            .path()
            .join("wavo-hub/models--fixture/snapshots/revision")
            .join(&variant.file_name);
        fs::create_dir_all(cached_path.parent().expect("snapshot directory"))
            .expect("create snapshot");
        fs::write(&cached_path, bytes).expect("write cached model");

        assert_eq!(
            find_variant_artifact(&variant, directory.path()).expect("search cache"),
            Some(cached_path.clone())
        );
        let fetched = fetch_variant(&variant, directory.path(), &mut |_| true)
            .expect("reuse downloaded snapshot");
        assert_eq!(fetched.path, cached_path);
        assert_eq!(fetched.reused_existing, Some(true));
    }

    #[test]
    fn discovery_finds_legacy_model_folder_names() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let mut variant = whisper_cpp_variants()
            .into_iter()
            .find(|variant| variant.id == "whisper-cpp-tiny-q8_0")
            .expect("tiny variant");
        variant.file_name = "model.ggml".to_owned();
        let legacy_path = directory
            .path()
            .join("whisper-tiny")
            .join(&variant.file_name);
        fs::create_dir_all(legacy_path.parent().expect("legacy directory"))
            .expect("create legacy directory");
        fs::write(&legacy_path, b"cached artifact").expect("write legacy artifact");

        assert_eq!(
            find_variant_artifact(&variant, directory.path()).expect("search legacy cache"),
            Some(legacy_path)
        );
    }

    #[test]
    fn public_discovery_resolves_catalog_artifacts_from_snapshot_cache() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let variant = super::super::model_catalog()
            .variants
            .into_iter()
            .find(|variant| variant.id == "transcribe-qwen3-asr-0.6b-q8_0")
            .expect("catalog variant");
        let cached_path = directory
            .path()
            .join("wavo-hub/models--handy-computer--Qwen3-ASR-0.6B-gguf/snapshots/revision")
            .join(&variant.file_name);
        fs::create_dir_all(cached_path.parent().expect("snapshot directory"))
            .expect("create snapshot");
        fs::write(&cached_path, b"catalog artifact").expect("write cached model");

        assert_eq!(
            find_local_model_artifact(&variant.id, directory.path()).expect("find cached model"),
            Some(cached_path)
        );
    }

    #[test]
    fn recovery_removes_stale_partials_without_touching_published_artifacts() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let variant_dir = directory.path().join("fixture");
        fs::create_dir_all(&variant_dir).expect("create variant directory");
        let partial = variant_dir.join(".model.gguf.download.partial");
        let published = variant_dir.join("model.gguf");
        fs::write(&partial, b"interrupted download").expect("write partial");
        fs::write(&published, b"published model").expect("write published artifact");

        assert_eq!(
            recover_interrupted_model_downloads(directory.path()).expect("recover partials"),
            1
        );
        assert!(!partial.exists());
        assert_eq!(
            fs::read(&published).expect("read published artifact"),
            b"published model"
        );
    }

    #[test]
    fn recovery_keeps_a_partial_owned_by_the_current_process() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let partial = directory.path().join(".model.gguf.download.partial");
        fs::write(&partial, b"active download").expect("write active partial");
        let guard = PartialDownloadGuard::register(&partial);

        assert_eq!(
            recover_interrupted_model_downloads(directory.path()).expect("recover partials"),
            0
        );
        assert!(partial.exists());
        drop(guard);

        assert_eq!(
            recover_interrupted_model_downloads(directory.path()).expect("recover after exit"),
            1
        );
        assert!(!partial.exists());
    }

    #[test]
    fn process_crash_helper_model_download() {
        let Ok(directory) = std::env::var("LECTURETRON_MODEL_CRASH_DIRECTORY") else {
            return;
        };
        let variant = whisper_cpp_variants()
            .into_iter()
            .find(|variant| variant.id == "whisper-cpp-tiny-q8_0")
            .expect("tiny variant");
        let partial = Path::new(&directory).join(".model.ggml.crash.partial");

        // The panic occurs after stream_download has written the first block,
        // leaving an orphaned partial exactly as a hard process loss would.
        let _ = stream_download(
            io::Cursor::new(vec![0_u8; 512 * 1024]),
            &partial,
            &variant,
            Some(512 * 1024),
            &mut |snapshot| {
                if snapshot.phase == ModelFetchPhase::Downloading {
                    panic!("simulated process loss during model download");
                }
                true
            },
        );
    }

    #[test]
    fn model_download_recovery_survives_a_child_process_termination() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let child = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "model_fetch::tests::process_crash_helper_model_download",
                "--nocapture",
            ])
            .env("LECTURETRON_MODEL_CRASH_DIRECTORY", directory.path())
            .output()
            .expect("spawn model crash helper");
        assert!(
            !child.status.success(),
            "the child must terminate at the simulated process loss: {}",
            String::from_utf8_lossy(&child.stderr)
        );

        let partial = directory.path().join(".model.ggml.crash.partial");
        assert!(
            partial.is_file(),
            "the child should leave a partial artifact"
        );
        assert!(
            fs::write(directory.path().join("model.ggml"), b"published").is_ok(),
            "published fixture is writable"
        );
        assert_eq!(
            recover_interrupted_model_downloads(directory.path()).expect("recover partials"),
            1
        );
        assert!(!partial.exists());
        assert_eq!(
            fs::read(directory.path().join("model.ggml")).expect("published artifact remains"),
            b"published"
        );
    }

    #[test]
    fn cancellation_during_resolution_does_not_create_model_directories() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let mut phases = Vec::new();

        let result = fetch_model_variant_with_control(
            "whisper-cpp-tiny-q8_0",
            directory.path(),
            |snapshot| {
                phases.push(snapshot.phase);
                false
            },
        );

        assert!(matches!(result, Err(ModelFetchError::Cancelled)));
        assert_eq!(phases, vec![ModelFetchPhase::Resolving]);
        assert_eq!(
            fs::read_dir(directory.path())
                .expect("list directory")
                .count(),
            0
        );
    }

    #[test]
    fn cancellation_after_download_bytes_removes_the_partial_file() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let partial = directory.path().join("download.partial");
        let variant = whisper_cpp_variants()
            .into_iter()
            .find(|variant| variant.id == "whisper-cpp-tiny-q8_0")
            .expect("tiny variant");

        let result = stream_download(
            io::Cursor::new(b"model bytes"),
            &partial,
            &variant,
            Some(11),
            &mut |_| false,
        );

        assert!(matches!(result, Err(ModelFetchError::Cancelled)));
        assert!(!partial.exists());
    }

    #[test]
    fn builds_resolve_url_from_pinned_catalog_data() {
        let variant = whisper_cpp_variants()
            .into_iter()
            .find(|variant| variant.id == "whisper-cpp-tiny-q8_0")
            .expect("tiny variant");
        let revision = variant.source_revision.as_deref().expect("revision");
        let url = artifact_url(&variant, revision);

        assert!(url.contains("ggerganov/whisper.cpp/resolve/"));
        assert!(url.ends_with("/ggml-tiny-q8_0.bin"));
    }

    #[test]
    fn pinned_wavo_artifacts_use_their_immutable_revision_url() {
        let variant = super::super::model_catalog()
            .variants
            .into_iter()
            .find(|variant| variant.id == "whisper-tiny")
            .expect("Wavo Whisper tiny variant");
        let revision = variant.source_revision.as_deref().expect("pinned revision");

        assert_eq!(
            artifact_url(&variant, revision),
            "https://huggingface.co/handy-computer/whisper-tiny-gguf/resolve/1bd61cda36bbd22c88fc5a33842498a6e1d30f45/whisper-tiny-Q8_0.gguf"
        );
        assert!(variant.source_sha256.is_some());
    }

    #[test]
    fn pinned_wavo_qwen_uses_the_verified_model_revision() {
        let variant = super::super::model_catalog()
            .variants
            .into_iter()
            .find(|variant| variant.id == "qwen3-asr-0.6b")
            .expect("Wavo Qwen3-ASR 0.6B variant");
        let revision = variant.source_revision.as_deref().expect("pinned revision");

        assert_eq!(
            artifact_url(&variant, revision),
            "https://huggingface.co/handy-computer/Qwen3-ASR-0.6B-gguf/resolve/7e7c69a577fa2725dfedbe34b5e999336e30a19b/Qwen3-ASR-0.6B-Q8_0.gguf"
        );
        assert_eq!(
            variant.source_sha256.as_deref(),
            Some("f081b2d5e23bd669d92cc331d722a8a0681943b8e6f34b48996fd5c319b5acd8")
        );
    }

    #[test]
    fn pinned_transcribe_qwen_large_uses_the_verified_model_revision() {
        let variant = super::super::model_catalog()
            .variants
            .into_iter()
            .find(|variant| variant.id == "transcribe-qwen3-asr-1.7b-q8_0")
            .expect("transcribe.cpp Qwen3-ASR 1.7B variant");
        let revision = variant.source_revision.as_deref().expect("pinned revision");

        assert_eq!(
            artifact_url(&variant, revision),
            "https://huggingface.co/handy-computer/Qwen3-ASR-1.7B-gguf/resolve/0e0a596e3959c3f3f2ab7d443a5b6f0f4a4bba6f/Qwen3-ASR-1.7B-Q8_0.gguf"
        );
        assert_eq!(
            variant.source_sha256.as_deref(),
            Some("9a0d81792dfea2d5f278b8a63deb3ea6e02139ce42c2301f32ea19c4f77526b7")
        );
    }

    #[test]
    fn pinned_transcribe_persian_whisper_uses_the_verified_model_revision() {
        let variant = super::super::model_catalog()
            .variants
            .into_iter()
            .find(|variant| variant.id == "transcribe-whisper-large-v3-turbo-persian-q4_k_m")
            .expect("Persian Whisper Q4 variant");
        let revision = variant.source_revision.as_deref().expect("pinned revision");

        assert_eq!(
            artifact_url(&variant, revision),
            "https://huggingface.co/givia/whisper-large-v3-turbo-persian-gguf/resolve/2016bfae1540e1bcd3bc97aab53bbf02a91b1760/whisper-large-v3-turbo-persian-Q4_K_M.gguf"
        );
        assert_eq!(
            variant.source_sha256.as_deref(),
            Some("43f7fe2f3b3eb9b1f24274f6c9d720ec54f708143650c1871d547f1b09ddbbb6")
        );
    }

    #[test]
    fn publishes_a_download_only_after_checksum_verification() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let partial = directory.path().join("download.partial");
        let target = directory.path().join("model.bin");
        let bytes = b"verified model bytes";
        fs::write(&partial, bytes).expect("write partial model");
        let mut variant = whisper_cpp_variants()
            .into_iter()
            .find(|variant| variant.id == "whisper-cpp-tiny-q8_0")
            .expect("tiny variant");
        variant.source_sha256 = Some(format!("{:x}", sha2::Sha256::digest(bytes)));

        let fetched = publish_verified(&variant, &partial, &target).expect("publish model");

        assert_eq!(fetched.path, target);
        assert_eq!(fetched.artifact_bytes, bytes.len() as u64);
        assert_eq!(fetched.reused_existing, Some(false));
        assert!(!partial.exists());
        assert_eq!(fs::read(&target).expect("read published model"), bytes);
    }

    #[test]
    fn rejects_bad_download_without_publishing_target() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let partial = directory.path().join("download.partial");
        let target = directory.path().join("model.bin");
        fs::write(&partial, b"bad model bytes").expect("write partial model");
        let variant = whisper_cpp_variants()
            .into_iter()
            .find(|variant| variant.id == "whisper-cpp-tiny-q8_0")
            .expect("tiny variant");

        assert!(matches!(
            publish_verified(&variant, &partial, &target),
            Err(ModelFetchError::Model(ModelError::DigestMismatch { .. }))
        ));
        assert!(partial.exists());
        assert!(!target.exists());
    }

    #[test]
    fn verifies_digest_reported_by_runtime_managed_artifacts() {
        let mut variant = whisper_cpp_variants()
            .into_iter()
            .find(|variant| variant.id == "whisper-cpp-tiny-q8_0")
            .expect("tiny variant");
        variant.source_sha256 = Some("expected-digest".to_owned());

        assert!(verify_runtime_artifact_digest(&variant, "expected-digest").is_ok());
        assert!(matches!(
            verify_runtime_artifact_digest(&variant, "changed-digest"),
            Err(ModelError::DigestMismatch { expected, actual })
                if expected == "expected-digest" && actual == "changed-digest"
        ));
    }
}
