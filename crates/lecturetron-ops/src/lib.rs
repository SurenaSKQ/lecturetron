//! Shared workflow operations used by all LectureTron surfaces.

use lecturetron_config::{ConfigError, EffectiveConfig, apply_profile, profiles, validate};
use lecturetron_domain::ComputeDevice;
use lecturetron_infer_wavo::{WavoModelSummary, available_devices, available_models};
use lecturetron_project::{ProjectError, ProjectStore, ProjectSummary, SourceSummary};
use serde::Serialize;
use std::path::Path;
use thiserror::Error;

/// A versioned report of the local inference and platform environment.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DoctorReport {
    pub schema_version: u32,
    pub operating_system: String,
    pub architecture: String,
    pub cpu_available: bool,
    pub devices: Vec<ComputeDevice>,
    pub device_probe_error: Option<String>,
}

/// A short profile record for a terminal or desktop list.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProfileSummary {
    pub name: String,
    pub description: String,
}

/// A versioned snapshot of model metadata provided by the wavo catalog.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ModelCatalogReport {
    pub schema_version: u32,
    pub engine: String,
    pub models: Vec<WavoModelSummary>,
}

/// Errors from shared settings operations.
#[derive(Debug, Error)]
pub enum OpsError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Project(#[from] ProjectError),
}

/// Returns the machine and available runtime device snapshot.
pub fn doctor_report() -> DoctorReport {
    let (devices, device_probe_error) = match available_devices() {
        Ok(devices) => (devices, None),
        Err(error) => (Vec::new(), Some(error.to_string())),
    };
    DoctorReport {
        schema_version: 1,
        operating_system: std::env::consts::OS.to_owned(),
        architecture: std::env::consts::ARCH.to_owned(),
        cpu_available: true,
        devices,
        device_probe_error,
    }
}

/// Returns the named profile catalog.
pub fn profile_catalog() -> Vec<ProfileSummary> {
    profiles()
        .into_iter()
        .map(|profile| ProfileSummary {
            name: profile.name.to_owned(),
            description: profile.description.to_owned(),
        })
        .collect()
}

/// Resolves and validates the effective configuration for a profile.
pub fn effective_config(profile_name: Option<&str>) -> Result<EffectiveConfig, OpsError> {
    let mut config = EffectiveConfig::default();
    if let Some(name) = profile_name {
        apply_profile(&mut config, name)?;
    } else {
        validate(&config)?;
    }
    Ok(config)
}

/// Returns model metadata without downloading any model files.
pub fn model_catalog() -> ModelCatalogReport {
    ModelCatalogReport {
        schema_version: 1,
        engine: "wavo".to_owned(),
        models: available_models(),
    }
}

/// Creates a local project through the versioned project store.
pub fn create_project(
    projects_dir: impl AsRef<Path>,
    name: &str,
) -> Result<ProjectSummary, OpsError> {
    Ok(ProjectStore::create(projects_dir, name)?)
}

/// Lists local Rust projects through the versioned project store.
pub fn list_projects(projects_dir: impl AsRef<Path>) -> Result<Vec<ProjectSummary>, OpsError> {
    Ok(ProjectStore::list(projects_dir)?)
}

/// Adds one audio source with either a project copy or a path reference.
pub fn add_audio_source(
    project_path: impl AsRef<Path>,
    audio_path: impl AsRef<Path>,
    copy_into_project: bool,
) -> Result<SourceSummary, OpsError> {
    let mut project = ProjectStore::open(project_path)?;
    Ok(project.add_source(audio_path, copy_into_project)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_all_profiles_through_the_shared_operation() {
        let catalog = profile_catalog();

        assert_eq!(catalog.len(), 11);
        assert!(catalog.iter().any(|profile| profile.name == "tiny-vram"));
    }

    #[test]
    fn resolves_portable_small_memory_settings() {
        let config = effective_config(Some("tiny-vram")).expect("profile is valid");

        assert_eq!(config.model.max_vram_gb, Some(4.0));
        assert_eq!(
            config.model.device,
            lecturetron_domain::DevicePreference::Auto
        );
    }

    #[test]
    fn doctor_report_includes_platform_and_cpu_fields() {
        let report = doctor_report();

        assert_eq!(report.schema_version, 1);
        assert!(report.cpu_available);
    }

    #[test]
    fn model_catalog_includes_whisper_tiny_without_network_access() {
        let report = model_catalog();

        assert_eq!(report.engine, "wavo");
        assert!(report.models.iter().any(|model| model.id == "whisper-tiny"));
    }
}
