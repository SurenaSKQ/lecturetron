//! OpenAI-compatible remote audio transcription adapter.

use std::io::Read;
use std::path::Path;

use lecturetron_domain::{
    ComputeApi, EngineCapabilities, EngineDescriptor, EngineId, EngineSetting, LanguageSupport,
    ModelId, Segment, SegmentId, TimingSupport, Word,
};
use lecturetron_inference::{
    AsrEngine, AudioBlock, DecodeOptions, EngineHealth, InferenceError, ResponseFormat,
};
use serde_json::Value;

/// Remote OpenAI-compatible ASR endpoint configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpAsrConfig {
    /// Endpoint root, usually `http://127.0.0.1:8080/v1`.
    pub base_url: String,
    /// Model name sent in the multipart request.
    pub model: String,
    /// Environment variable containing an optional bearer token.
    pub api_key_env: Option<String>,
    /// Request timeout in seconds. Transcription requests should allow minutes.
    pub timeout_seconds: u64,
    /// Response shape requested from the endpoint.
    pub response_format: ResponseFormat,
}

/// Adapter for servers implementing `POST /audio/transcriptions`.
pub struct HttpAsrEngine {
    config: HttpAsrConfig,
    descriptor: Option<EngineDescriptor>,
}

impl HttpAsrEngine {
    /// Creates a remote adapter. No network call occurs until transcription.
    pub fn new(config: HttpAsrConfig) -> Self {
        Self {
            config,
            descriptor: None,
        }
    }

    fn transcribe_request(
        &self,
        audio: &AudioBlock,
        options: &DecodeOptions,
    ) -> Result<Vec<Segment>, InferenceError> {
        audio.validate()?;
        let boundary = format!("lecturetron-{}", audio.block_id.replace('-', ""));
        let wav = encode_wav_pcm16(&audio.samples, audio.sample_rate_hz)?;
        let body = multipart_body(
            &boundary,
            &self.config.model,
            &wav,
            options,
            response_format_for(options, self.config.response_format),
        );
        let url = format!(
            "{}/{}",
            self.config.base_url.trim_end_matches('/'),
            request_route(options)
        );
        let mut request = ureq::post(&url)
            .header(
                "Content-Type",
                &format!("multipart/form-data; boundary={boundary}"),
            )
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(
                self.config.timeout_seconds.max(1),
            )))
            .build();
        if let Some(env_name) = self.config.api_key_env.as_deref()
            && let Ok(key) = std::env::var(env_name)
            && !key.is_empty()
        {
            request = request.header("Authorization", &format!("Bearer {key}"));
        }
        let response = request.send(&body).map_err(|error| {
            InferenceError::Adapter(format!("HTTP transcription failed: {error}"))
        })?;
        let mut response_text = String::new();
        response
            .into_body()
            .into_reader()
            .read_to_string(&mut response_text)
            .map_err(|error| {
                InferenceError::Adapter(format!("could not read ASR response: {error}"))
            })?;
        let payload: Value = serde_json::from_str(&response_text).map_err(|error| {
            InferenceError::Adapter(format!("invalid ASR JSON response: {error}"))
        })?;
        parse_response(&payload, audio, options)
    }
}

/// Queries an OpenAI-compatible API root for the models it exposes.
///
/// Model listing is optional in the API ecosystem, so callers should keep
/// manual model entry available when this request fails or returns no IDs.
pub fn discover_models(config: &HttpAsrConfig) -> Result<Vec<String>, InferenceError> {
    validate_api_root(&config.base_url)?;
    let url = format!("{}/models", config.base_url.trim_end_matches('/'));
    let mut request = ureq::get(&url)
        .config()
        .timeout_global(Some(std::time::Duration::from_secs(
            config.timeout_seconds.max(1),
        )))
        .build();
    if let Some(env_name) = config.api_key_env.as_deref()
        && let Ok(key) = std::env::var(env_name)
        && !key.is_empty()
    {
        request = request.header("Authorization", &format!("Bearer {key}"));
    }
    let response = request.call().map_err(|error| {
        InferenceError::Adapter(format!("could not query ASR server models: {error}"))
    })?;
    let mut response_text = String::new();
    response
        .into_body()
        .into_reader()
        .read_to_string(&mut response_text)
        .map_err(|error| {
            InferenceError::Adapter(format!("could not read ASR model response: {error}"))
        })?;
    let payload: Value = serde_json::from_str(&response_text).map_err(|error| {
        InferenceError::Adapter(format!("invalid ASR model-list JSON response: {error}"))
    })?;
    let models = payload
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            InferenceError::Adapter(
                "ASR server model-list response must contain a data array".to_owned(),
            )
        })?;
    let mut ids = models
        .iter()
        .filter_map(|model| model.get("id").and_then(Value::as_str))
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
        .collect::<Vec<_>>();
    ids.sort();
    ids.dedup();
    Ok(ids)
}

fn validate_api_root(base_url: &str) -> Result<(), InferenceError> {
    if !base_url.starts_with("http://") && !base_url.starts_with("https://") {
        return Err(InferenceError::Adapter(
            "ASR endpoint must use http:// or https://".to_owned(),
        ));
    }
    Ok(())
}

impl AsrEngine for HttpAsrEngine {
    fn descriptor(&self) -> Option<&EngineDescriptor> {
        self.descriptor.as_ref()
    }

    fn load(&mut self, _model_path: &Path) -> Result<(), InferenceError> {
        if !self.config.base_url.starts_with("http://")
            && !self.config.base_url.starts_with("https://")
        {
            return Err(InferenceError::Adapter(
                "ASR endpoint must use http:// or https://".to_owned(),
            ));
        }
        if self.config.model.trim().is_empty() {
            return Err(InferenceError::Adapter(
                "ASR server model name cannot be empty".to_owned(),
            ));
        }
        let model_id = ModelId::new(self.config.model.clone())
            .ok_or_else(|| InferenceError::Adapter("model identifier is empty".to_owned()))?;
        self.descriptor = Some(EngineDescriptor {
            engine_id: EngineId::new("http-asr")
                .ok_or_else(|| InferenceError::Adapter("engine identifier is empty".to_owned()))?,
            engine_version: env!("CARGO_PKG_VERSION").to_owned(),
            model_id,
            model_revision: None,
            artifact_digest: None,
            quantization: None,
            actual_compute_api: ComputeApi::Other {
                name: "remote HTTP endpoint".to_owned(),
            },
            capabilities: EngineCapabilities {
                compute_apis: vec![ComputeApi::Other {
                    name: "remote HTTP endpoint".to_owned(),
                }],
                language: LanguageSupport {
                    multilingual: true,
                    detection: true,
                    language_tags: Vec::new(),
                },
                supports_translation: Some(true),
                timing: match self.config.response_format {
                    ResponseFormat::Json => TimingSupport::None,
                    ResponseFormat::VerboseJson => TimingSupport::Segment,
                },
                max_window_seconds: None,
                hotwords: true,
                streaming: false,
                settings: vec![EngineSetting::Temperature],
            },
        });
        Ok(())
    }

    fn transcribe(
        &mut self,
        audio: &AudioBlock,
        options: &DecodeOptions,
    ) -> Result<Vec<Segment>, InferenceError> {
        if self.descriptor.is_none() {
            return Err(InferenceError::NotLoaded);
        }
        self.transcribe_request(audio, options)
    }

    fn unload(&mut self) -> Result<(), InferenceError> {
        self.descriptor = None;
        Ok(())
    }

    fn health(&self) -> EngineHealth {
        EngineHealth {
            ready: self.descriptor.is_some(),
            detail: self
                .descriptor
                .is_none()
                .then(|| "remote adapter is not configured".to_owned()),
        }
    }
}

fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>, InferenceError> {
    let data_size = samples
        .len()
        .checked_mul(2)
        .and_then(|size| u32::try_from(size).ok())
        .ok_or_else(|| InferenceError::InvalidAudioBlock("audio block is too large".to_owned()))?;
    let riff_size = data_size.checked_add(36).ok_or_else(|| {
        InferenceError::InvalidAudioBlock("audio block is too large for a WAV container".to_owned())
    })?;
    let mut wav = Vec::with_capacity(44 + data_size as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_size.to_le_bytes());
    for sample in samples {
        let sample = sample.clamp(-1.0, 1.0);
        let scale = if sample < 0.0 {
            f32::from(i16::MIN).abs()
        } else {
            f32::from(i16::MAX)
        };
        let pcm = (sample * scale).round() as i16;
        wav.extend_from_slice(&pcm.to_le_bytes());
    }
    Ok(wav)
}

fn multipart_body(
    boundary: &str,
    model: &str,
    wav: &[u8],
    options: &DecodeOptions,
    response_format: ResponseFormat,
) -> Vec<u8> {
    let mut body = Vec::new();
    let mut field = |name: &str, value: &str| {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    };
    field("model", model);
    match response_format {
        ResponseFormat::Json => field("response_format", "json"),
        ResponseFormat::VerboseJson => {
            field("response_format", "verbose_json");
            field("timestamp_granularities[]", "segment");
            if options.word_timestamps {
                field("timestamp_granularities[]", "word");
            }
        }
    }
    if !options.translate_to_english
        && let Some(language) = options.language_hint.as_deref()
    {
        field("language", language);
    }
    if !options.hotwords.is_empty() {
        field("prompt", &options.hotwords.join(", "));
    }
    if let Some(temperature) = options.temperature {
        field("temperature", &temperature.to_string());
    }
    drop(field);
    body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"chunk.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes());
    body.extend_from_slice(wav);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

fn request_route(options: &DecodeOptions) -> &'static str {
    if options.translate_to_english {
        "audio/translations"
    } else {
        "audio/transcriptions"
    }
}

fn response_format_for(options: &DecodeOptions, configured: ResponseFormat) -> ResponseFormat {
    if options.translate_to_english {
        ResponseFormat::Json
    } else {
        configured
    }
}

fn parse_response(
    payload: &Value,
    audio: &AudioBlock,
    options: &DecodeOptions,
) -> Result<Vec<Segment>, InferenceError> {
    let duration = audio.duration_seconds();
    if let Some(error) = payload.get("error") {
        let detail = error
            .get("message")
            .and_then(Value::as_str)
            .or_else(|| error.as_str())
            .unwrap_or("server returned an error");
        let has_text = payload
            .get("text")
            .and_then(Value::as_str)
            .is_some_and(|text| !text.trim().is_empty());
        let has_segments = ["segments", "chunks", "results"].iter().any(|key| {
            payload
                .get(key)
                .and_then(Value::as_array)
                .is_some_and(|rows| !rows.is_empty())
        });
        if !has_text && !has_segments {
            return Err(InferenceError::Adapter(format!(
                "ASR server error: {}",
                detail.chars().take(300).collect::<String>()
            )));
        }
    }
    let language = payload
        .get("language")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| options.language_hint.clone());
    let segments = ["segments", "chunks", "results"]
        .iter()
        .find_map(|key| payload.get(key).and_then(Value::as_array));
    let Some(segments) = segments.filter(|segments| !segments.is_empty()) else {
        let text = payload
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim();
        if text.is_empty() {
            return Ok(Vec::new());
        }
        return Ok(vec![Segment {
            id: segment_id(&audio.block_id, 0)?,
            start_seconds: audio.start_seconds,
            // Keep untimed text visible in the timeline using only the request
            // block envelope; no word timings are fabricated.
            end_seconds: audio.start_seconds + duration,
            text: text.to_owned(),
            language_tag: language,
            speaker: None,
            confidence: None,
            words: Vec::new(),
        }]);
    };
    segments
        .iter()
        .enumerate()
        .filter_map(|(index, value)| {
            let text = value
                .get("text")
                .or_else(|| value.get("Content"))?
                .as_str()?
                .trim();
            if text.is_empty() {
                return None;
            }
            let words = parse_words(value.get("words"), audio, duration);
            let word_start = words.iter().map(|word| word.start_seconds).reduce(f64::min);
            let word_end = words.iter().map(|word| word.end_seconds).reduce(f64::max);
            let start = value
                .get("start")
                .and_then(Value::as_f64)
                .map(|time| audio.start_seconds + time.clamp(0.0, duration))
                .or(word_start)
                .unwrap_or(audio.start_seconds);
            let end = value
                .get("end")
                .and_then(Value::as_f64)
                .map(|time| audio.start_seconds + time.clamp(0.0, duration))
                .or(word_end)
                .unwrap_or(audio.start_seconds + duration);
            Some((index, text, start, end, words))
        })
        .map(|(index, text, start, end, words)| {
            if end < start {
                return Err(InferenceError::Adapter(
                    "ASR server returned an invalid segment interval".to_owned(),
                ));
            }
            Ok(Segment {
                id: segment_id(&audio.block_id, index)?,
                start_seconds: start,
                end_seconds: end,
                text: text.to_owned(),
                language_tag: language.clone(),
                speaker: None,
                confidence: None,
                words: words
                    .into_iter()
                    .filter(|word| word.start_seconds >= start && word.end_seconds <= end)
                    .collect(),
            })
        })
        .collect()
}

fn parse_words(raw_words: Option<&Value>, audio: &AudioBlock, duration: f64) -> Vec<Word> {
    raw_words
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|value| {
            let text = value
                .get("word")
                .or_else(|| value.get("text"))?
                .as_str()?
                .trim();
            let start = value.get("start")?.as_f64()?;
            let end = value.get("end")?.as_f64()?;
            if text.is_empty() || end < start {
                return None;
            }
            let start_seconds = audio.start_seconds + start.clamp(0.0, duration);
            let end_seconds = audio.start_seconds + end.clamp(0.0, duration);
            if end_seconds < start_seconds {
                return None;
            }
            Some(Word {
                text: text.to_owned(),
                start_seconds,
                end_seconds,
                confidence: value
                    .get("probability")
                    .or_else(|| value.get("confidence"))
                    .and_then(Value::as_f64)
                    .and_then(|confidence| {
                        (0.0..=1.0)
                            .contains(&confidence)
                            .then_some(confidence as f32)
                    }),
            })
        })
        .collect()
}

fn segment_id(block_id: &str, index: usize) -> Result<SegmentId, InferenceError> {
    SegmentId::new(format!("{block_id}-http-{index:04}"))
        .ok_or_else(|| InferenceError::Adapter("could not create segment identifier".to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn audio() -> AudioBlock {
        AudioBlock {
            block_id: "chunk-0003".to_owned(),
            start_seconds: 12.0,
            sample_rate_hz: 16_000,
            samples: vec![0.0; 16_000],
        }
    }

    #[test]
    fn text_only_response_uses_the_block_envelope_without_word_timing() {
        let segments = parse_response(
            &serde_json::json!({"text": "متن lecture", "language": "fa"}),
            &audio(),
            &DecodeOptions::default(),
        )
        .expect("response parses");

        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, "متن lecture");
        assert_eq!(segments[0].start_seconds, 12.0);
        assert_eq!(segments[0].end_seconds, 13.0);
        assert!(segments[0].words.is_empty());
        assert_eq!(segments[0].language_tag.as_deref(), Some("fa"));
    }

    #[test]
    fn verbose_segments_are_offset_and_clamped_to_the_block() {
        let segments = parse_response(
            &serde_json::json!({"segments": [
                {"start": -1.0, "end": 0.4, "text": "سلام"},
                {"start": 0.6, "end": 8.0, "text": "world"}
            ]}),
            &audio(),
            &DecodeOptions::default(),
        )
        .expect("response parses");

        assert_eq!(segments[0].start_seconds, 12.0);
        assert_eq!(segments[0].end_seconds, 12.4);
        assert_eq!(segments[1].start_seconds, 12.6);
        assert_eq!(segments[1].end_seconds, 13.0);
    }

    #[test]
    fn parses_server_word_timing_with_absolute_offsets_and_confidence() {
        let segments = parse_response(
            &serde_json::json!({"segments": [{
                "start": 0.1,
                "end": 0.7,
                "text": "hello world",
                "words": [
                    {"word": "hello", "start": 0.1, "end": 0.3, "probability": 0.9},
                    {"word": "world", "start": 0.4, "end": 0.7, "probability": 0.8}
                ]
            }]}),
            &audio(),
            &DecodeOptions::default(),
        )
        .expect("response parses");

        assert_eq!(segments[0].words.len(), 2);
        assert_eq!(segments[0].words[0].start_seconds, 12.1);
        assert_eq!(segments[0].words[1].text, "world");
        assert_eq!(segments[0].words[1].confidence, Some(0.8));
    }

    #[test]
    fn empty_server_response_returns_no_segments() {
        assert!(
            parse_response(
                &serde_json::json!({"text": "  "}),
                &audio(),
                &DecodeOptions::default()
            )
            .expect("response parses")
            .is_empty()
        );
    }

    #[test]
    fn server_error_object_without_transcript_is_an_adapter_error() {
        let error = parse_response(
            &serde_json::json!({"error": {"message": "model is still loading"}, "segments": []}),
            &audio(),
            &DecodeOptions::default(),
        )
        .expect_err("server error must not look like an empty transcript");

        assert!(error.to_string().contains("model is still loading"));
    }

    #[test]
    fn wav_encoder_writes_mono_pcm16_header() {
        let bytes = encode_wav_pcm16(&[-1.0, 1.0], 16_000).expect("wav encodes");

        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(u16::from_le_bytes([bytes[22], bytes[23]]), 1);
        assert_eq!(
            u32::from_le_bytes(bytes[24..28].try_into().expect("sample-rate bytes")),
            16_000
        );
        assert_eq!(
            &bytes[44..],
            &[i16::MIN.to_le_bytes(), i16::MAX.to_le_bytes()].concat()
        );
    }

    #[test]
    fn multipart_uses_standard_prompt_and_selectable_response_format() {
        let options = DecodeOptions {
            language_hint: Some("fa".to_owned()),
            hotwords: vec!["LectureTron".to_owned(), "Vulkan".to_owned()],
            word_timestamps: true,
            temperature: Some(0.25),
            ..DecodeOptions::default()
        };
        let verbose = String::from_utf8(multipart_body(
            "test-boundary",
            "whisper-1",
            &[],
            &options,
            ResponseFormat::VerboseJson,
        ))
        .expect("multipart contains valid UTF-8 around empty WAV bytes");
        assert!(verbose.contains("name=\"response_format\"\r\n\r\nverbose_json"));
        assert!(verbose.contains("name=\"timestamp_granularities[]\"\r\n\r\nsegment"));
        assert!(verbose.contains("name=\"timestamp_granularities[]\"\r\n\r\nword"));
        assert!(verbose.contains("name=\"prompt\"\r\n\r\nLectureTron, Vulkan"));
        assert!(verbose.contains("name=\"temperature\"\r\n\r\n0.25"));
        assert!(!verbose.contains("name=\"hotwords\""));

        let json = String::from_utf8(multipart_body(
            "test-boundary",
            "gpt-transcribe",
            &[],
            &options,
            ResponseFormat::Json,
        ))
        .expect("multipart contains valid UTF-8 around empty WAV bytes");
        assert!(json.contains("name=\"response_format\"\r\n\r\njson"));
        assert!(!json.contains("timestamp_granularities[]"));
    }

    #[test]
    fn translation_requests_use_the_openai_translation_route() {
        assert_eq!(
            request_route(&DecodeOptions::default()),
            "audio/transcriptions"
        );
        assert_eq!(
            request_route(&DecodeOptions {
                translate_to_english: true,
                ..DecodeOptions::default()
            }),
            "audio/translations"
        );
        assert_eq!(
            response_format_for(
                &DecodeOptions {
                    translate_to_english: true,
                    ..DecodeOptions::default()
                },
                ResponseFormat::VerboseJson
            ),
            ResponseFormat::Json
        );
        let translation = String::from_utf8(multipart_body(
            "test-boundary",
            "whisper-1",
            &[],
            &DecodeOptions {
                translate_to_english: true,
                language_hint: Some("fa".to_owned()),
                ..DecodeOptions::default()
            },
            ResponseFormat::Json,
        ))
        .expect("multipart contains valid UTF-8 around empty WAV bytes");
        assert!(!translation.contains("name=\"language\""));
        assert!(translation.contains("name=\"response_format\"\r\n\r\njson"));
    }

    #[test]
    fn loading_rejects_non_http_endpoints() {
        let config = HttpAsrConfig {
            base_url: "localhost:8080/v1".to_owned(),
            model: "whisper".to_owned(),
            api_key_env: None,
            timeout_seconds: 600,
            response_format: ResponseFormat::VerboseJson,
        };
        let mut engine = HttpAsrEngine::new(config);

        assert!(engine.load(Path::new("remote-model")).is_err());
        assert!(!engine.health().ready);
    }

    #[test]
    fn model_discovery_sorts_and_deduplicates_openai_model_ids() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("test server binds");
        let address = listener.local_addr().expect("test server address");
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("request accepted");
            let mut request = [0_u8; 2048];
            let _ = stream.read(&mut request).expect("request read");
            let body = r#"{"data":[{"id":"z-model"},{"id":"a-model"},{"id":"z-model"},{"name":"missing-id"}]}"#;
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .expect("response written");
        });
        let models = discover_models(&HttpAsrConfig {
            base_url: format!("http://{address}/v1"),
            model: String::new(),
            api_key_env: None,
            timeout_seconds: 3,
            response_format: ResponseFormat::VerboseJson,
        })
        .expect("model response parses");
        server.join().expect("server completes");

        assert_eq!(models, ["a-model", "z-model"]);
    }
}
