use std::fs::{self, OpenOptions};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use lecturetron_models::{ModelAdapter, ModelError, ModelVariant, verify_variant_artifact};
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

/// Errors while resolving, fetching, or verifying a model artifact.
#[derive(Debug, Error)]
pub enum ModelFetchError {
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

/// Fetches a model variant through its adapter's pinned catalog and verifies
/// upstream content before returning the resolved local artifact path.
pub fn fetch_model_variant(
    variant_id: &str,
    models_dir: impl AsRef<Path>,
) -> Result<ModelFetchSummary, ModelFetchError> {
    let variant = super::model_catalog()
        .variants
        .into_iter()
        .find(|variant| variant.id == variant_id)
        .ok_or_else(|| ModelFetchError::UnknownVariant(variant_id.to_owned()))?;
    match variant.adapter {
        ModelAdapter::WhisperCpp => fetch_variant(&variant, models_dir.as_ref()),
        ModelAdapter::Wavo => {
            let cache_dir = models_dir.as_ref().join("wavo-hub");
            let path = lecturetron_infer_wavo::fetch_model_artifact(&variant.id, cache_dir)
                .map_err(|error| ModelFetchError::Runtime(error.to_string()))?;
            let sha256 = file_sha256(&path)?;
            summary(&variant, path, None, sha256)
        }
    }
}

fn fetch_variant(
    variant: &ModelVariant,
    models_dir: &Path,
) -> Result<ModelFetchSummary, ModelFetchError> {
    let revision = variant
        .source_revision
        .as_deref()
        .ok_or_else(|| ModelFetchError::UnknownVariant(variant.id.clone()))?;
    if variant.source_sha256.is_none() {
        return Err(ModelFetchError::UnknownVariant(variant.id.clone()));
    }
    let variant_dir = models_dir.join(&variant.id);
    fs::create_dir_all(&variant_dir)?;
    let target = variant_dir.join(&variant.file_name);

    if target.exists() {
        verify_variant_artifact(&target, variant)?;
        let sha256 = variant
            .source_sha256
            .clone()
            .ok_or_else(|| ModelFetchError::UnknownVariant(variant.id.clone()))?;
        return summary(variant, target, Some(true), sha256);
    }

    let partial = variant_dir.join(format!(".{}.{}.partial", variant.file_name, Uuid::new_v4()));
    let result = (|| {
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&partial)?;
        let url = format!(
            "https://huggingface.co/{}/resolve/{revision}/{}",
            variant.repository, variant.file_name
        );
        let response = ureq::get(&url)
            .call()
            .map_err(|error| ModelFetchError::Network(error.to_string()))?;
        let mut reader = response.into_body().into_reader();
        io::copy(&mut reader, &mut output)?;
        output.sync_all()?;
        drop(output);

        publish_verified(variant, &partial, &target)
    })();

    if result.is_err() {
        let _ = fs::remove_file(partial);
    }
    result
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

#[cfg(test)]
mod tests {
    use super::*;
    use lecturetron_models::whisper_cpp_variants;
    use sha2::Digest;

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

        assert!(matches!(
            fetch_variant(&variant, directory.path()),
            Err(ModelFetchError::Model(ModelError::DigestMismatch { .. }))
        ));
        assert_eq!(
            fs::read(&path).expect("read existing file"),
            b"not the catalog artifact"
        );
    }

    #[test]
    fn builds_resolve_url_from_pinned_catalog_data() {
        let variant = whisper_cpp_variants()
            .into_iter()
            .find(|variant| variant.id == "whisper-cpp-tiny-q8_0")
            .expect("tiny variant");
        let revision = variant.source_revision.as_deref().expect("revision");
        let url = format!(
            "https://huggingface.co/{}/resolve/{revision}/{}",
            variant.repository, variant.file_name
        );

        assert!(url.contains("ggerganov/whisper.cpp/resolve/"));
        assert!(url.ends_with("/ggml-tiny-q8_0.bin"));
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
}
