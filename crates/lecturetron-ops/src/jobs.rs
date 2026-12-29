use super::*;
use lecturetron_domain::EngineCapabilities;

fn ensure_requested_task_supported(
    capabilities: &EngineCapabilities,
    model_id: &str,
    task: Task,
) -> Result<(), OpsError> {
    if task == Task::TranslateToEnglish && capabilities.supports_translation == Some(false) {
        return Err(OpsError::Model(ModelError::UnsupportedTask {
            model: model_id.to_owned(),
        }));
    }
    Ok(())
}

/// Transcribes a stored WAV source in bounded blocks and persists each result.
pub fn transcribe_source(request: RunRequest<'_>) -> Result<RunExecutionSummary, OpsError> {
    transcribe_source_with_control(request, &RunControl::default())
}

/// Runs or resumes transcription with cooperative cancellation control.
pub fn transcribe_source_with_control(
    request: RunRequest<'_>,
    control: &RunControl,
) -> Result<RunExecutionSummary, OpsError> {
    transcribe_source_in_range_with_control(request, None, control)
}

/// Runs transcription only for an absolute millisecond range of the source.
pub fn transcribe_range_with_control(
    request: RunRequest<'_>,
    range_ms: (i64, i64),
    control: &RunControl,
) -> Result<RunExecutionSummary, OpsError> {
    transcribe_source_in_range_with_control(request, Some(range_ms), control)
}

fn transcribe_source_in_range_with_control(
    request: RunRequest<'_>,
    range_ms: Option<(i64, i64)>,
    control: &RunControl,
) -> Result<RunExecutionSummary, OpsError> {
    if range_ms.is_some_and(|(start, end)| start < 0 || end <= start) {
        return Err(OpsError::Run(
            "transcription range must have non-negative start and end after start".to_owned(),
        ));
    }
    if control.is_stopped() {
        return Err(OpsError::Run(
            "run was stopped before model loading began".to_owned(),
        ));
    }
    let mut project = ProjectStore::open(request.project_path)?;
    let resume_run = if let Some(resume_id) = request.resume_run_id {
        let resume_id = RunId::new(resume_id).ok_or(OpsError::EmptyIdentifier)?;
        Some(
            project
                .runs()?
                .into_iter()
                .find(|run| run.id == resume_id)
                .ok_or_else(|| OpsError::Run("run to resume was not found".to_owned()))?,
        )
    } else {
        None
    };
    let config = resolve_run_config(
        request.project_path,
        request.profile,
        request.model_id,
        &request.device,
        request.language_override,
        resume_run
            .as_ref()
            .map(|run| run.effective_config_json.as_str()),
    )?;
    validate(&config)?;
    validate_vad_backend(&config)?;
    let effective_config_json =
        serde_json::to_string(&config).map_err(|error| OpsError::Run(error.to_string()))?;

    let model_id_text = resume_run
        .as_ref()
        .and_then(|run| run.model_id.as_deref())
        .unwrap_or(request.model_id);
    let configured_backend = if config.model.runtime == Runtime::Http {
        AsrBackend::Http
    } else {
        request.backend
    };
    let backend = resume_run
        .as_ref()
        .and_then(|run| saved_run_backend(run.engine_id.as_deref()))
        .unwrap_or(configured_backend);
    let device = resume_run
        .as_ref()
        .and_then(|run| saved_run_device_preference(run.actual_device_json.as_deref()))
        .unwrap_or_else(|| request.device.clone());
    let model_id = ModelId::new(model_id_text)
        .ok_or_else(|| OpsError::Run("model identifier cannot be empty".to_owned()))?;
    if backend != AsrBackend::Http {
        validate_model_selection(
            request.model_path,
            backend,
            &device,
            model_id_text,
            config.model.language.as_deref(),
            config.model.task == Task::TranslateToEnglish,
        )?;
    }
    let (model_artifact_path, model_artifact_path_text, model_artifact_digest) =
        if backend == AsrBackend::Http {
            let endpoint = config.model.base_url.trim_end_matches('/');
            if !(endpoint.starts_with("http://") || endpoint.starts_with("https://")) {
                return Err(OpsError::Run(
                    "HTTP ASR base_url must use http:// or https://".to_owned(),
                ));
            }
            let identity = format!("http-asr\n{endpoint}\n{model_id_text}");
            let digest = format!("{:x}", Sha256::digest(identity.as_bytes()));
            (PathBuf::from(endpoint), endpoint.to_owned(), digest)
        } else {
            let path = request.model_path.canonicalize().map_err(|error| {
                OpsError::Run(format!("could not resolve model artifact path: {error}"))
            })?;
            let digest = digest_file(&path)?;
            let text = path.to_string_lossy().into_owned();
            (path, text, digest)
        };
    let mut engine = if backend == AsrBackend::Http {
        Box::new(HttpAsrEngine::new(HttpAsrConfig {
            base_url: config.model.base_url.clone(),
            model: model_id_text.to_owned(),
            api_key_env: (!config.model.api_key_env.trim().is_empty())
                .then(|| config.model.api_key_env.clone()),
            timeout_seconds: config.model.request_timeout_seconds,
            response_format: config.model.response_format,
        })) as Box<dyn AsrEngine>
    } else {
        build_engine(backend, model_id, device)?
    };
    engine.load(&model_artifact_path)?;
    if config.model.task == Task::TranslateToEnglish {
        let descriptor = engine
            .descriptor()
            .ok_or_else(|| OpsError::Run("engine loaded without a descriptor".to_owned()))?;
        ensure_requested_task_supported(
            &descriptor.capabilities,
            model_id_text,
            config.model.task,
        )?;
    }
    let sources = project.sources()?;
    let range_ms = range_ms.or_else(|| resume_run.as_ref().and_then(|run| run.range_ms));
    let resume_source_digest = resume_run.as_ref().map(|run| run.source_digest.as_str());
    let source = match request.source_id {
        Some(source_id) => sources
            .iter()
            .find(|source| source.id.as_str() == source_id),
        None if resume_source_digest.is_some() => sources
            .iter()
            .find(|source| Some(source.digest.as_str()) == resume_source_digest),
        None => sources.first(),
    }
    .ok_or_else(|| OpsError::Run("requested audio source was not found".to_owned()))?;
    let range_ms = range_ms.map(|(start, end)| {
        (
            start,
            source.duration_ms.map_or(end, |duration| end.min(duration)),
        )
    });
    if range_ms.is_some_and(|(start, end)| end <= start) {
        return Err(OpsError::Run(
            "transcription range does not overlap the source duration".to_owned(),
        ));
    }
    let source_path = PathBuf::from(&source.path);
    let source_path = if source_path.is_absolute() {
        source_path
    } else {
        project.path().join(source_path)
    };
    let descriptor = engine
        .descriptor()
        .ok_or_else(|| OpsError::Run("engine loaded without a descriptor".to_owned()))?;
    let engine_id = descriptor.engine_id.as_str().to_owned();
    let engine_version = descriptor.engine_version.clone();
    let actual_device_json = serde_json::to_string(&descriptor.actual_compute_api)
        .map_err(|error| OpsError::Run(error.to_string()))?;
    let engine_capabilities_json = serde_json::to_string(&descriptor.capabilities)
        .map_err(|error| OpsError::Run(error.to_string()))?;
    let range_fingerprint = range_ms.map_or_else(
        || "full-source".to_owned(),
        |(start, end)| format!("range-{start}-{end}"),
    );
    let plan_fingerprint = fingerprint(&[
        &source.digest,
        &model_artifact_digest,
        &effective_config_json,
        &actual_device_json,
        engine_id.as_str(),
        engine_version.as_str(),
        "energy-vad-chunk-planner-denoise-v1",
        range_fingerprint.as_str(),
    ]);
    let run_id = match request.resume_run_id {
        Some(value) => {
            let run_id = RunId::new(value).ok_or(OpsError::EmptyIdentifier)?;
            project.resume_run_with_artifact_digest(
                &run_id,
                RunResume {
                    model_id: model_id_text,
                    model_artifact_path: Some(&model_artifact_path_text),
                    engine_id: &engine_id,
                    actual_device_json: &actual_device_json,
                    effective_config_json: &effective_config_json,
                    source_digest: &source.digest,
                    plan_fingerprint: &plan_fingerprint,
                },
                Some(&model_artifact_digest),
            )?;
            run_id
        }
        None => project.start_run_with_capabilities(
            RunStart {
                profile: request.profile,
                model_id: Some(model_id_text),
                model_artifact_path: Some(&model_artifact_path_text),
                engine_id: Some(&engine_id),
                actual_device_json: Some(&actual_device_json),
                effective_config_json: &effective_config_json,
                source_digest: &source.digest,
                plan_fingerprint: &plan_fingerprint,
            },
            range_ms,
            Some(&model_artifact_digest),
            Some(&engine_capabilities_json),
        )?,
    };
    let run_started = Instant::now();
    let decode_options = decode_options(&config);
    let block_seconds = config
        .chunking
        .target_seconds
        .round()
        .clamp(1.0, f64::from(DEFAULT_BLOCK_SECONDS)) as u32;
    let streamed = transcribe_speech_regions_in_range(
        &source_path,
        Some(&source.id),
        block_seconds,
        &plan_fingerprint,
        &run_id,
        &decode_options,
        config.model.vad_filter,
        &config.denoise,
        &config.chunking,
        range_ms,
        engine.as_mut(),
        &mut project,
        control,
    );
    let elapsed_ms = u64::try_from(run_started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let (state, error, merged_segments) = terminal_run_state(streamed);
    project.finish_run_with_segments(
        &run_id,
        state,
        elapsed_ms,
        error.as_deref(),
        merged_segments.as_deref(),
    )?;
    publish_workspace_event(
        request.project_path,
        WorkspaceEventKind::Run,
        Some(run_id.as_str().to_owned()),
    );
    engine.unload()?;
    if let Some(error) = error {
        return Err(OpsError::Run(error));
    }
    let run = project
        .runs()?
        .into_iter()
        .find(|run| run.id == run_id)
        .ok_or_else(|| OpsError::Run("completed run was not found in history".to_owned()))?;
    Ok(RunExecutionSummary {
        segment_count: match &run.output_revision_id {
            Some(revision_id) => project.revision_snapshot(revision_id)?.segments.len(),
            None => project.engine_segment_count(&run_id)?,
        },
        run,
    })
}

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
                retry_count: u64::try_from(chunk.attempts.saturating_sub(1))
                    .unwrap_or_default()
                    .saturating_add(
                        chunk
                            .diagnostics
                            .as_ref()
                            .and_then(|value| value.get("oom_retry_count"))
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or_default(),
                    ),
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
    use lecturetron_domain::{EngineCapabilities, LanguageSupport, Segment, SegmentId, Word};
    use lecturetron_project::{ChunkSave, RunStart};

    fn capabilities(supports_translation: bool) -> EngineCapabilities {
        EngineCapabilities {
            compute_apis: vec![ComputeApi::Cpu],
            language: LanguageSupport {
                multilingual: true,
                detection: true,
                language_tags: vec!["fa".to_owned(), "en".to_owned()],
            },
            supports_translation: Some(supports_translation),
            timing: lecturetron_domain::TimingSupport::Word,
            max_window_seconds: Some(30),
            hotwords: false,
            streaming: false,
            settings: Vec::new(),
        }
    }

    #[test]
    fn requested_translation_is_checked_against_loaded_engine_capabilities() {
        assert!(
            ensure_requested_task_supported(
                &capabilities(true),
                "translation-model",
                Task::TranslateToEnglish,
            )
            .is_ok()
        );
        assert!(matches!(
            ensure_requested_task_supported(
                &capabilities(false),
                "transcription-only-model",
                Task::TranslateToEnglish,
            ),
            Err(OpsError::Model(ModelError::UnsupportedTask { model }))
                if model == "transcription-only-model"
        ));
        assert!(
            ensure_requested_task_supported(
                &capabilities(false),
                "transcription-only-model",
                Task::Transcribe,
            )
            .is_ok()
        );
        assert!(
            ensure_requested_task_supported(
                &EngineCapabilities {
                    supports_translation: None,
                    ..capabilities(false)
                },
                "legacy-model",
                Task::TranslateToEnglish,
            )
            .is_ok()
        );
    }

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
        store
            .save_chunk_with_oom_retries(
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
                3,
            )
            .expect("chunk with OOM retries saves");
        store
            .save_chunk_with_oom_retries(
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
                3,
            )
            .expect("second chunk attempt saves");

        let detail = run_detail_snapshot(&project.path, run_id.as_str()).expect("run details load");
        assert_eq!(detail.run.id, run_id);
        assert_eq!(detail.chunks.len(), 1);
        assert_eq!(detail.chunks[0].elapsed_ms, Some(1_000));
        assert_eq!(detail.chunks[0].realtime_factor, Some(0.5));
        assert_eq!(detail.chunks[0].segment_count, Some(1));
        assert_eq!(detail.chunks[0].word_count, Some(1));
        assert_eq!(detail.chunks[0].retry_count, 4);
    }
}
