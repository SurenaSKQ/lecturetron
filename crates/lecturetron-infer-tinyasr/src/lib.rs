//! Prototype TinyASR adapter.
//!
//! TinyASR is a CPU-only multilingual recognizer. Its language bundles are
//! compressed `.tzf.gz` files and all bundles share one Silero VAD package.
//! The workflow downloads those assets through the model catalog; this crate
//! accepts either compressed or already-unpacked files so manually installed
//! bundles work too.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use flate2::read::GzDecoder;
use lecturetron_domain::{
    ComputeApi, DevicePreference, EngineCapabilities, EngineDescriptor, EngineId, EngineSetting,
    LanguageSupport, ModelId, Segment, SegmentId, TimingSupport, Word,
};
use lecturetron_inference::{
    AsrEngine, AudioBlock, CancellationToken, DecodeOptions, EngineHealth, InferenceError,
};

const ENGINE_ID: &str = "tinyasr";
const ENGINE_VERSION: &str = "tinyasr/10";
const VAD_FILE_NAMES: [&str; 2] = ["silero_vad.onnx", "silero_vad.onnx.gz"];

/// CPU TinyASR engine for one catalog language bundle.
pub struct TinyAsrEngine {
    model_id: ModelId,
    preference: DevicePreference,
    descriptor: Option<EngineDescriptor>,
    models: Option<tinyasr::Models>,
}

impl TinyAsrEngine {
    /// Creates an unloaded TinyASR engine.
    pub fn new(model_id: ModelId, preference: DevicePreference) -> Self {
        Self {
            model_id,
            preference,
            descriptor: None,
            models: None,
        }
    }

    fn check_device(&self) -> Result<(), InferenceError> {
        match self.preference {
            DevicePreference::Auto | DevicePreference::Cpu => Ok(()),
            DevicePreference::Cuda { .. } => Err(InferenceError::UnsupportedDevice(
                "TinyASR currently supports CPU inference only; select CPU or Automatic".to_owned(),
            )),
            DevicePreference::Vulkan { .. } => Err(InferenceError::UnsupportedDevice(
                "TinyASR currently supports CPU inference only; select CPU or Automatic".to_owned(),
            )),
        }
    }

    fn read_asset(path: &Path) -> Result<Vec<u8>, InferenceError> {
        let file = File::open(path).map_err(|error| {
            InferenceError::ModelNotFound(format!("{} ({error})", path.display()))
        })?;
        let is_gzip = path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("gz"));
        let mut bytes = Vec::new();
        if is_gzip {
            GzDecoder::new(file)
                .read_to_end(&mut bytes)
                .map_err(|error| {
                    InferenceError::Adapter(format!("could not unpack {}: {error}", path.display()))
                })?;
        } else {
            let mut file = file;
            file.read_to_end(&mut bytes).map_err(|error| {
                InferenceError::Adapter(format!("could not read {}: {error}", path.display()))
            })?;
        }
        if bytes.is_empty() {
            return Err(InferenceError::Adapter(format!(
                "TinyASR asset is empty: {}",
                path.display()
            )));
        }
        Ok(bytes)
    }

    fn find_vad(model_path: &Path) -> Option<PathBuf> {
        let mut roots = Vec::new();
        if let Some(parent) = model_path.parent() {
            roots.push(parent.to_path_buf());
            if let Some(grandparent) = parent.parent() {
                roots.push(grandparent.to_path_buf());
                roots.push(grandparent.join("tinyasr-common"));
            }
        }
        if let Some(data_dir) = dirs::data_dir() {
            roots.push(
                data_dir
                    .join("lecturetron")
                    .join("models")
                    .join("tinyasr-common"),
            );
        }
        roots
            .into_iter()
            .flat_map(|root| VAD_FILE_NAMES.map(|name| root.join(name)))
            .find(|path| path.is_file())
    }

    fn map_error(error: impl std::fmt::Display) -> InferenceError {
        InferenceError::Adapter(error.to_string())
    }
}

impl AsrEngine for TinyAsrEngine {
    fn descriptor(&self) -> Option<&EngineDescriptor> {
        self.descriptor.as_ref()
    }

    fn load(&mut self, model_path: &Path) -> Result<(), InferenceError> {
        self.check_device()?;
        if !model_path.is_file() {
            return Err(InferenceError::ModelNotFound(
                model_path.display().to_string(),
            ));
        }
        let vad_path = Self::find_vad(model_path).ok_or_else(|| {
            InferenceError::ModelNotFound(
                "TinyASR requires silero_vad.onnx(.gz); download the TinyASR common package first"
                    .to_owned(),
            )
        })?;
        let asr = Self::read_asset(model_path)?;
        let vad = Self::read_asset(&vad_path)?;
        let models = tinyasr::Models::load(tinyasr::Files {
            asr: &asr,
            vad: &vad,
        })
        .map_err(Self::map_error)?;
        let language_tags = models
            .langs()
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        if language_tags.is_empty() {
            return Err(InferenceError::Adapter(
                "TinyASR bundle contains no languages".to_owned(),
            ));
        }
        self.descriptor = Some(EngineDescriptor {
            engine_id: EngineId::new(ENGINE_ID)
                .ok_or_else(|| Self::map_error("empty engine id"))?,
            engine_version: ENGINE_VERSION.to_owned(),
            model_id: self.model_id.clone(),
            model_revision: None,
            artifact_digest: None,
            quantization: Some("int4".to_owned()),
            actual_compute_api: ComputeApi::Cpu,
            capabilities: EngineCapabilities {
                compute_apis: vec![ComputeApi::Cpu],
                language: LanguageSupport {
                    multilingual: language_tags.len() > 1,
                    detection: false,
                    language_tags,
                },
                supports_translation: Some(false),
                timing: TimingSupport::Word,
                max_window_seconds: Some(20),
                hotwords: true,
                streaming: true,
                settings: vec![EngineSetting::BeamSize],
            },
        });
        self.models = Some(models);
        Ok(())
    }

    fn transcribe(
        &mut self,
        audio: &AudioBlock,
        options: &DecodeOptions,
    ) -> Result<Vec<Segment>, InferenceError> {
        self.transcribe_with_cancellation(audio, options, &CancellationToken::default())
    }

    fn transcribe_with_cancellation(
        &mut self,
        audio: &AudioBlock,
        options: &DecodeOptions,
        cancellation: &CancellationToken,
    ) -> Result<Vec<Segment>, InferenceError> {
        audio.validate()?;
        if options.translate_to_english {
            return Err(InferenceError::UnsupportedTask(
                "TinyASR does not provide translation to English".to_owned(),
            ));
        }
        if cancellation.is_cancelled() {
            return Err(InferenceError::Cancelled);
        }
        let models = self.models.as_ref().ok_or(InferenceError::NotLoaded)?;
        let lang = match options.language_hint.as_deref().map(str::trim) {
            Some(language) if !language.is_empty() => language,
            _ if models.langs().len() == 1 => models.langs()[0],
            _ => {
                return Err(InferenceError::UnsupportedLanguage(
                    "TinyASR bundles with multiple languages require an explicit language hint"
                        .to_owned(),
                ));
            }
        };
        let beam = usize::try_from(options.beam_size.max(1)).unwrap_or(1);
        let mut transcription =
            tinyasr::Transcription::new(models, lang, beam).map_err(Self::map_error)?;
        if !options.hotwords.is_empty() {
            let phrases = options
                .hotwords
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>();
            transcription.set_context_phrases(&phrases, 0.0);
        }
        transcription.push(&audio.samples);
        transcription.finish();
        let language = transcription.lang().to_owned();
        let mut segments = Vec::new();
        for (index, words) in transcription.enumerate() {
            if cancellation.is_cancelled() {
                return Err(InferenceError::Cancelled);
            }
            if words.is_empty() {
                continue;
            }
            let start = words.first().map_or(0.0, |word| f64::from(word.start));
            let end = words
                .last()
                .map_or(start, |word| f64::from(word.end).max(start));
            let text = words.iter().fold(String::new(), |mut text, word| {
                if !text.is_empty() && !word.join {
                    text.push(' ');
                }
                text.push_str(&word.text);
                text
            });
            let id =
                SegmentId::new(format!("{}:tinyasr:{index}", audio.block_id)).ok_or_else(|| {
                    InferenceError::InvalidAudioBlock("block identifier is empty".to_owned())
                })?;
            let segment_words = words
                .into_iter()
                .map(|word| Word {
                    text: word.text,
                    start_seconds: audio.start_seconds + f64::from(word.start),
                    end_seconds: audio.start_seconds
                        + f64::from(word.end).max(f64::from(word.start)),
                    confidence: None,
                })
                .collect();
            segments.push(Segment {
                id,
                start_seconds: audio.start_seconds + start,
                end_seconds: audio.start_seconds + end,
                text,
                language_tag: Some(language.clone()),
                speaker: None,
                confidence: None,
                words: segment_words,
            });
        }
        Ok(segments)
    }

    fn unload(&mut self) -> Result<(), InferenceError> {
        self.models = None;
        self.descriptor = None;
        Ok(())
    }

    fn health(&self) -> EngineHealth {
        EngineHealth {
            ready: self.models.is_some(),
            detail: self.descriptor.as_ref().map(|_| "loaded on CPU".to_owned()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_gpu_preferences_explicitly() {
        let engine = TinyAsrEngine::new(
            ModelId::new("tinyasr-fa").expect("model id"),
            DevicePreference::Vulkan { adapter_id: None },
        );
        assert!(matches!(
            engine.check_device(),
            Err(InferenceError::UnsupportedDevice(message)) if message.contains("CPU")
        ));
    }

    #[test]
    fn finds_common_vad_next_to_a_language_bundle() {
        let root = tempfile::tempdir().expect("temp dir");
        let bundle = root.path().join("fa.tzf.gz");
        let vad = root.path().join("silero_vad.onnx");
        std::fs::write(&bundle, b"bundle").expect("bundle");
        std::fs::write(&vad, b"vad").expect("vad");
        assert_eq!(TinyAsrEngine::find_vad(&bundle), Some(vad));
    }

    #[test]
    fn unpacks_gzip_assets_before_loading_tinyasr() {
        use flate2::Compression;
        use flate2::write::GzEncoder;
        use std::io::Write;

        let root = tempfile::tempdir().expect("temp dir");
        let path = root.path().join("asset.tzf.gz");
        let file = File::create(&path).expect("gzip file");
        let mut encoder = GzEncoder::new(file, Compression::fast());
        encoder.write_all(b"tinyasr").expect("gzip content");
        encoder.finish().expect("finish gzip");

        assert_eq!(
            TinyAsrEngine::read_asset(&path).expect("unpack asset"),
            b"tinyasr"
        );
    }
}
