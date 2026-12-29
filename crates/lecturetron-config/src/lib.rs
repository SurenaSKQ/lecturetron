//! Typed defaults and named workflow profiles.

use lecturetron_domain::DevicePreference;
pub use lecturetron_inference::ResponseFormat;
use regex::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// The transcription or translation task requested from an adapter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    #[default]
    Transcribe,
    TranslateToEnglish,
}

/// Inference precision requested from a compatible adapter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Dtype {
    #[default]
    Auto,
    Float32,
    Float16,
    Bfloat16,
}

/// Runtime selection for model variants that can run in process or over HTTP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Runtime {
    #[default]
    Auto,
    Http,
}

/// Voice activity detector used to find speech regions and chunk boundaries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VadBackend {
    #[default]
    Energy,
    Silero,
    None,
}

/// Noise-reduction stage selected for a run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenoiseMethod {
    #[default]
    None,
    SpectralGate,
}

/// Loudness target applied during audio preparation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Loudness {
    #[default]
    None,
    Peak,
    Rms,
    Ebu,
}

/// Parameters passed to a selected speech model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelSettings {
    pub model_id: Option<String>,
    pub quantization: Option<String>,
    pub runtime: Runtime,
    /// OpenAI-compatible ASR base URL used when runtime is HTTP.
    #[serde(default = "default_asr_base_url")]
    pub base_url: String,
    /// Environment variable that may contain a remote ASR bearer token.
    #[serde(default = "default_asr_api_key_env")]
    pub api_key_env: String,
    /// Maximum wait for a single remote transcription request.
    #[serde(default = "default_asr_timeout_seconds")]
    pub request_timeout_seconds: u64,
    /// JSON response shape requested from an HTTP ASR server.
    #[serde(default)]
    pub response_format: ResponseFormat,
    pub device: DevicePreference,
    pub dtype: Dtype,
    pub max_vram_gb: Option<f32>,
    pub batch_size: u32,
    pub beam_size: u32,
    pub best_of: u32,
    pub temperature: f32,
    pub fallback_temperatures: Vec<f32>,
    pub word_timestamps: bool,
    pub vad_filter: bool,
    pub language: Option<String>,
    pub task: Task,
    pub hotwords: Vec<String>,
}

fn default_asr_base_url() -> String {
    "http://127.0.0.1:8080/v1".to_owned()
}

fn default_asr_api_key_env() -> String {
    "LECTURETRON_ASR_API_KEY".to_owned()
}

fn default_asr_timeout_seconds() -> u64 {
    600
}

/// Chunk size and speech-boundary behavior.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChunkingSettings {
    pub target_seconds: f64,
    pub min_seconds: f64,
    pub max_seconds: f64,
    pub context_before_seconds: f64,
    pub context_after_seconds: f64,
    #[serde(default = "default_max_gap_seconds")]
    pub max_gap_seconds: f64,
    #[serde(default = "default_true")]
    pub align_to_silence: bool,
    #[serde(default)]
    pub keep_silence_chunks: bool,
    #[serde(default = "default_overlap_dedup_tokens")]
    pub overlap_dedup_tokens: u32,
    pub parallel_chunks: u32,
    pub vad_backend: VadBackend,
    pub vad_threshold: f32,
    #[serde(default = "default_vad_energy_floor_db")]
    pub vad_energy_floor_db: f32,
    #[serde(default = "default_vad_energy_relative_db")]
    pub vad_energy_relative_db: f32,
    #[serde(default = "default_vad_min_speech_ms")]
    pub vad_min_speech_ms: u32,
    #[serde(default = "default_vad_min_silence_ms")]
    pub vad_min_silence_ms: u32,
    #[serde(default = "default_vad_speech_pad_ms")]
    pub vad_speech_pad_ms: u32,
}

fn default_max_gap_seconds() -> f64 {
    6.0
}

fn default_true() -> bool {
    true
}

fn default_overlap_dedup_tokens() -> u32 {
    24
}

fn default_vad_energy_floor_db() -> f32 {
    -45.0
}

fn default_vad_energy_relative_db() -> f32 {
    8.0
}

fn default_vad_min_speech_ms() -> u32 {
    250
}

fn default_vad_min_silence_ms() -> u32 {
    300
}

fn default_vad_speech_pad_ms() -> u32 {
    200
}

/// Denoise and loudness settings for prepared audio.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DenoiseSettings {
    pub enabled: bool,
    pub method: DenoiseMethod,
    #[serde(default = "default_highpass_hz")]
    pub highpass_hz: f32,
    #[serde(default)]
    pub lowpass_hz: Option<f32>,
    #[serde(default = "default_preemphasis")]
    pub preemphasis: f32,
    #[serde(default = "default_spectral_floor")]
    pub spectral_floor: f32,
    #[serde(default = "default_noise_percentile")]
    pub noise_percentile: f32,
    pub noise_sample_seconds: f64,
    pub loudness: Loudness,
    #[serde(default = "default_target_dbfs")]
    pub target_dbfs: f32,
    pub max_gain_db: f32,
    #[serde(default = "default_noise_reduction_strength")]
    pub noise_reduction_strength: f32,
    #[serde(default = "default_true")]
    pub denoise_only_speech: bool,
}

fn default_highpass_hz() -> f32 {
    65.0
}

fn default_preemphasis() -> f32 {
    0.97
}

fn default_spectral_floor() -> f32 {
    0.06
}

fn default_noise_percentile() -> f32 {
    15.0
}

fn default_target_dbfs() -> f32 {
    -20.0
}

fn default_noise_reduction_strength() -> f32 {
    0.8
}

/// Reversible language cleanup policies.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostprocessSettings {
    pub enabled: bool,
    pub remove_fillers: bool,
    #[serde(default = "default_filler_words")]
    pub filler_words: Vec<String>,
    pub collapse_repeats: bool,
    #[serde(default = "default_max_word_repeat")]
    pub max_word_repeat: u32,
    #[serde(default = "default_drop_music_tags")]
    pub drop_music_tags: bool,
    #[serde(default = "default_music_tag_patterns")]
    pub music_tag_patterns: Vec<String>,
    pub drop_hallucinations: bool,
    #[serde(default = "default_hallucination_patterns")]
    pub hallucination_patterns: Vec<String>,
    #[serde(default = "default_min_segment_chars")]
    pub min_segment_chars: u32,
    pub sentence_split: bool,
    #[serde(default = "default_sentence_max_chars")]
    pub sentence_max_chars: u32,
    pub persian_normalize: bool,
    pub persian_digits: bool,
    pub fix_half_space: bool,
    pub strip_tatweel: bool,
    pub normalize_arabic_letters: bool,
}

fn default_filler_words() -> Vec<String> {
    ["یه", "اِ", "امم", "،嗯", "اکه", "اگه"]
        .into_iter()
        .map(str::to_owned)
        .collect()
}

fn default_max_word_repeat() -> u32 {
    3
}

fn default_drop_music_tags() -> bool {
    true
}

fn default_music_tag_patterns() -> Vec<String> {
    [r"^\s*[\(\[]\s*(music|موسیقی|آهنگ|instrumental|applause|تشویق)\s*[\)\]]\s*$"]
        .into_iter()
        .map(str::to_owned)
        .collect()
}

fn default_hallucination_patterns() -> Vec<String> {
    [
        r"^\s*[\[\(](?:music|موسیقی|آهنگ|درگوشی|silence|سکوت)[\]\)]\s*$",
        r"^[\s\.\!\?\,\u060c\u061b\u061f\:\;\-–—…]+$",
        r"^\s*(?:music|applause|instrumental|background noise)\s*$",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

fn default_min_segment_chars() -> u32 {
    1
}

fn default_sentence_max_chars() -> u32 {
    180
}

/// Full effective configuration used by a planned or active run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EffectiveConfig {
    pub model: ModelSettings,
    pub chunking: ChunkingSettings,
    pub denoise: DenoiseSettings,
    pub postprocess: PostprocessSettings,
    #[serde(default)]
    pub export: ExportSettings,
    pub use_cache: bool,
}

/// Caption layout applied to SRT and WebVTT export files.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportSettings {
    #[serde(default = "default_max_chars_per_line")]
    pub max_chars_per_line: u32,
    #[serde(default = "default_max_lines_per_caption")]
    pub max_lines_per_caption: u32,
    #[serde(default = "default_min_caption_duration_seconds")]
    pub min_caption_duration_seconds: f64,
    #[serde(default)]
    pub gap_seconds: f64,
    #[serde(default)]
    pub write_both_ends: bool,
}

impl Default for ExportSettings {
    fn default() -> Self {
        Self {
            max_chars_per_line: default_max_chars_per_line(),
            max_lines_per_caption: default_max_lines_per_caption(),
            min_caption_duration_seconds: default_min_caption_duration_seconds(),
            gap_seconds: 0.0,
            write_both_ends: false,
        }
    }
}

fn default_max_chars_per_line() -> u32 {
    42
}

fn default_max_lines_per_caption() -> u32 {
    2
}

fn default_min_caption_duration_seconds() -> f64 {
    0.8
}

impl Default for EffectiveConfig {
    fn default() -> Self {
        Self {
            model: ModelSettings {
                model_id: None,
                quantization: Some("auto".to_owned()),
                runtime: Runtime::Auto,
                base_url: default_asr_base_url(),
                api_key_env: default_asr_api_key_env(),
                request_timeout_seconds: default_asr_timeout_seconds(),
                response_format: ResponseFormat::default(),
                device: DevicePreference::Auto,
                dtype: Dtype::Auto,
                max_vram_gb: None,
                batch_size: 1,
                beam_size: 5,
                best_of: 5,
                temperature: 0.0,
                fallback_temperatures: vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                word_timestamps: true,
                vad_filter: true,
                language: Some("fa".to_owned()),
                task: Task::Transcribe,
                hotwords: Vec::new(),
            },
            chunking: ChunkingSettings {
                target_seconds: 30.0,
                min_seconds: 8.0,
                max_seconds: 45.0,
                context_before_seconds: 2.0,
                context_after_seconds: 2.0,
                max_gap_seconds: default_max_gap_seconds(),
                align_to_silence: true,
                keep_silence_chunks: false,
                overlap_dedup_tokens: default_overlap_dedup_tokens(),
                parallel_chunks: 1,
                vad_backend: VadBackend::Energy,
                vad_threshold: 0.5,
                vad_energy_floor_db: default_vad_energy_floor_db(),
                vad_energy_relative_db: default_vad_energy_relative_db(),
                vad_min_speech_ms: default_vad_min_speech_ms(),
                vad_min_silence_ms: default_vad_min_silence_ms(),
                vad_speech_pad_ms: default_vad_speech_pad_ms(),
            },
            denoise: DenoiseSettings {
                enabled: true,
                method: DenoiseMethod::SpectralGate,
                highpass_hz: default_highpass_hz(),
                lowpass_hz: None,
                preemphasis: default_preemphasis(),
                spectral_floor: default_spectral_floor(),
                noise_percentile: default_noise_percentile(),
                noise_sample_seconds: 1.5,
                loudness: Loudness::Rms,
                target_dbfs: default_target_dbfs(),
                max_gain_db: 18.0,
                noise_reduction_strength: default_noise_reduction_strength(),
                denoise_only_speech: true,
            },
            postprocess: PostprocessSettings {
                enabled: true,
                remove_fillers: true,
                filler_words: default_filler_words(),
                collapse_repeats: true,
                max_word_repeat: default_max_word_repeat(),
                drop_music_tags: default_drop_music_tags(),
                music_tag_patterns: default_music_tag_patterns(),
                drop_hallucinations: true,
                hallucination_patterns: default_hallucination_patterns(),
                min_segment_chars: default_min_segment_chars(),
                sentence_split: true,
                sentence_max_chars: default_sentence_max_chars(),
                persian_normalize: true,
                persian_digits: true,
                fix_half_space: true,
                strip_tatweel: true,
                normalize_arabic_letters: true,
            },
            export: ExportSettings::default(),
            use_cache: true,
        }
    }
}

/// Partial values that override defaults or project-level configuration.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProfilePatch {
    pub model_id: Option<String>,
    pub quantization: Option<String>,
    pub runtime: Option<Runtime>,
    pub device: Option<DevicePreference>,
    pub dtype: Option<Dtype>,
    pub max_vram_gb: Option<f32>,
    pub batch_size: Option<u32>,
    pub beam_size: Option<u32>,
    pub best_of: Option<u32>,
    pub temperature: Option<f32>,
    pub fallback_temperatures: Option<Vec<f32>>,
    pub word_timestamps: Option<bool>,
    pub vad_filter: Option<bool>,
    pub language: Option<String>,
    pub task: Option<Task>,
    pub target_seconds: Option<f64>,
    pub max_seconds: Option<f64>,
    pub context_before_seconds: Option<f64>,
    pub context_after_seconds: Option<f64>,
    pub max_gap_seconds: Option<f64>,
    pub align_to_silence: Option<bool>,
    pub keep_silence_chunks: Option<bool>,
    pub overlap_dedup_tokens: Option<u32>,
    pub parallel_chunks: Option<u32>,
    pub vad_backend: Option<VadBackend>,
    pub vad_threshold: Option<f32>,
    pub vad_energy_floor_db: Option<f32>,
    pub vad_energy_relative_db: Option<f32>,
    pub vad_min_speech_ms: Option<u32>,
    pub vad_min_silence_ms: Option<u32>,
    pub vad_speech_pad_ms: Option<u32>,
    pub denoise_enabled: Option<bool>,
    pub denoise_method: Option<DenoiseMethod>,
    pub noise_sample_seconds: Option<f64>,
    pub loudness: Option<Loudness>,
    pub max_gain_db: Option<f32>,
    pub postprocess_enabled: Option<bool>,
    pub remove_fillers: Option<bool>,
    pub filler_words: Option<Vec<String>>,
    pub collapse_repeats: Option<bool>,
    pub max_word_repeat: Option<u32>,
    pub drop_music_tags: Option<bool>,
    pub music_tag_patterns: Option<Vec<String>>,
    pub drop_hallucinations: Option<bool>,
    pub hallucination_patterns: Option<Vec<String>>,
    pub min_segment_chars: Option<u32>,
    pub sentence_split: Option<bool>,
    pub sentence_max_chars: Option<u32>,
    pub persian_normalize: Option<bool>,
    pub persian_digits: Option<bool>,
    pub fix_half_space: Option<bool>,
    pub strip_tatweel: Option<bool>,
    pub normalize_arabic_letters: Option<bool>,
    pub use_cache: Option<bool>,
}

impl ProfilePatch {
    /// Applies only values set by a named profile.
    pub fn apply(&self, config: &mut EffectiveConfig) {
        macro_rules! assign {
            ($field:expr, $patch:expr) => {
                if let Some(value) = &$patch {
                    $field = value.clone();
                }
            };
        }
        macro_rules! assign_option {
            ($field:expr, $patch:expr) => {
                if let Some(value) = &$patch {
                    $field = Some(value.clone());
                }
            };
        }

        assign_option!(config.model.model_id, self.model_id);
        assign_option!(config.model.quantization, self.quantization);
        assign!(config.model.runtime, self.runtime);
        assign!(config.model.device, self.device);
        assign!(config.model.dtype, self.dtype);
        assign_option!(config.model.max_vram_gb, self.max_vram_gb);
        assign!(config.model.batch_size, self.batch_size);
        assign!(config.model.beam_size, self.beam_size);
        assign!(config.model.best_of, self.best_of);
        assign!(config.model.temperature, self.temperature);
        assign!(
            config.model.fallback_temperatures,
            self.fallback_temperatures
        );
        assign!(config.model.word_timestamps, self.word_timestamps);
        assign!(config.model.vad_filter, self.vad_filter);
        assign_option!(config.model.language, self.language);
        assign!(config.model.task, self.task);
        assign!(config.chunking.target_seconds, self.target_seconds);
        assign!(config.chunking.max_seconds, self.max_seconds);
        assign!(
            config.chunking.context_before_seconds,
            self.context_before_seconds
        );
        assign!(
            config.chunking.context_after_seconds,
            self.context_after_seconds
        );
        assign!(config.chunking.max_gap_seconds, self.max_gap_seconds);
        assign!(config.chunking.align_to_silence, self.align_to_silence);
        assign!(
            config.chunking.keep_silence_chunks,
            self.keep_silence_chunks
        );
        assign!(
            config.chunking.overlap_dedup_tokens,
            self.overlap_dedup_tokens
        );
        assign!(config.chunking.parallel_chunks, self.parallel_chunks);
        assign!(config.chunking.vad_backend, self.vad_backend);
        assign!(config.chunking.vad_threshold, self.vad_threshold);
        assign!(
            config.chunking.vad_energy_floor_db,
            self.vad_energy_floor_db
        );
        assign!(
            config.chunking.vad_energy_relative_db,
            self.vad_energy_relative_db
        );
        assign!(config.chunking.vad_min_speech_ms, self.vad_min_speech_ms);
        assign!(config.chunking.vad_min_silence_ms, self.vad_min_silence_ms);
        assign!(config.chunking.vad_speech_pad_ms, self.vad_speech_pad_ms);
        assign!(config.denoise.enabled, self.denoise_enabled);
        assign!(config.denoise.method, self.denoise_method);
        assign!(
            config.denoise.noise_sample_seconds,
            self.noise_sample_seconds
        );
        assign!(config.denoise.loudness, self.loudness);
        assign!(config.denoise.max_gain_db, self.max_gain_db);
        assign!(config.postprocess.enabled, self.postprocess_enabled);
        assign!(config.postprocess.remove_fillers, self.remove_fillers);
        assign!(config.postprocess.filler_words, self.filler_words);
        assign!(config.postprocess.collapse_repeats, self.collapse_repeats);
        assign!(config.postprocess.max_word_repeat, self.max_word_repeat);
        assign!(config.postprocess.drop_music_tags, self.drop_music_tags);
        assign!(
            config.postprocess.music_tag_patterns,
            self.music_tag_patterns
        );
        assign!(
            config.postprocess.drop_hallucinations,
            self.drop_hallucinations
        );
        assign!(
            config.postprocess.hallucination_patterns,
            self.hallucination_patterns
        );
        assign!(config.postprocess.min_segment_chars, self.min_segment_chars);
        assign!(config.postprocess.sentence_split, self.sentence_split);
        assign!(
            config.postprocess.sentence_max_chars,
            self.sentence_max_chars
        );
        assign!(config.postprocess.persian_normalize, self.persian_normalize);
        assign!(config.postprocess.persian_digits, self.persian_digits);
        assign!(config.postprocess.fix_half_space, self.fix_half_space);
        assign!(config.postprocess.strip_tatweel, self.strip_tatweel);
        assign!(
            config.postprocess.normalize_arabic_letters,
            self.normalize_arabic_letters
        );
        assign!(config.use_cache, self.use_cache);
    }
}

/// A named set of validated configuration overrides.
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub name: &'static str,
    pub description: &'static str,
    pub patch: ProfilePatch,
}

/// All profile names carried forward from the Python implementation.
pub fn profiles() -> Vec<Profile> {
    vec![
        Profile {
            name: "balanced",
            description: "Settings for one mid-range GPU.",
            patch: ProfilePatch {
                target_seconds: Some(30.0),
                max_seconds: Some(45.0),
                parallel_chunks: Some(1),
                beam_size: Some(5),
                device: Some(DevicePreference::Auto),
                language: Some("fa".to_owned()),
                ..ProfilePatch::default()
            },
        },
        Profile {
            name: "fast",
            description: "Greedy decoding and short chunks for quick drafts.",
            patch: ProfilePatch {
                target_seconds: Some(20.0),
                max_seconds: Some(30.0),
                beam_size: Some(1),
                best_of: Some(1),
                word_timestamps: Some(false),
                ..ProfilePatch::default()
            },
        },
        Profile {
            name: "accurate",
            description: "Wider beams and longer context for higher fidelity.",
            patch: ProfilePatch {
                target_seconds: Some(45.0),
                max_seconds: Some(60.0),
                context_before_seconds: Some(3.0),
                context_after_seconds: Some(3.0),
                beam_size: Some(8),
                best_of: Some(8),
                temperature: Some(0.0),
                ..ProfilePatch::default()
            },
        },
        Profile {
            name: "tiny-vram",
            description: "Conservative single-worker settings for a 4 GB VRAM target.",
            patch: ProfilePatch {
                target_seconds: Some(25.0),
                max_seconds: Some(30.0),
                parallel_chunks: Some(1),
                device: Some(DevicePreference::Auto),
                dtype: Some(Dtype::Auto),
                max_vram_gb: Some(4.0),
                batch_size: Some(1),
                beam_size: Some(1),
                best_of: Some(1),
                quantization: Some("auto".to_owned()),
                ..ProfilePatch::default()
            },
        },
        Profile {
            name: "vram-8gb",
            description: "Conservative single-worker settings for an 8 GB VRAM target.",
            patch: ProfilePatch {
                target_seconds: Some(30.0),
                max_seconds: Some(45.0),
                parallel_chunks: Some(1),
                device: Some(DevicePreference::Auto),
                dtype: Some(Dtype::Auto),
                max_vram_gb: Some(8.0),
                batch_size: Some(1),
                beam_size: Some(1),
                best_of: Some(1),
                quantization: Some("auto".to_owned()),
                ..ProfilePatch::default()
            },
        },
        Profile {
            name: "cpu-only",
            description: "CPU inference with quantized weights and several workers.",
            patch: ProfilePatch {
                target_seconds: Some(20.0),
                parallel_chunks: Some(4),
                device: Some(DevicePreference::Cpu),
                quantization: Some("auto".to_owned()),
                beam_size: Some(1),
                best_of: Some(1),
                ..ProfilePatch::default()
            },
        },
        Profile {
            name: "noisy",
            description: "Denoising, tighter energy speech detection, and recovery temperatures.",
            patch: ProfilePatch {
                denoise_enabled: Some(true),
                denoise_method: Some(DenoiseMethod::SpectralGate),
                noise_sample_seconds: Some(2.5),
                loudness: Some(Loudness::Rms),
                max_gain_db: Some(22.0),
                vad_backend: Some(VadBackend::Energy),
                vad_energy_floor_db: Some(-48.0),
                vad_energy_relative_db: Some(6.0),
                vad_min_speech_ms: Some(150),
                vad_min_silence_ms: Some(200),
                vad_speech_pad_ms: Some(150),
                vad_filter: Some(true),
                fallback_temperatures: Some(vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
                ..ProfilePatch::default()
            },
        },
        Profile {
            name: "persian",
            description: "Persian language hint and Unicode normalization.",
            patch: ProfilePatch {
                language: Some("fa".to_owned()),
                task: Some(Task::Transcribe),
                persian_normalize: Some(true),
                persian_digits: Some(true),
                fix_half_space: Some(true),
                strip_tatweel: Some(true),
                normalize_arabic_letters: Some(true),
                ..ProfilePatch::default()
            },
        },
        Profile {
            name: "verbatim",
            description: "Preserve fillers, repetitions, and the original sentence flow.",
            patch: ProfilePatch {
                remove_fillers: Some(false),
                collapse_repeats: Some(false),
                drop_hallucinations: Some(false),
                sentence_split: Some(false),
                ..ProfilePatch::default()
            },
        },
        Profile {
            name: "gguf",
            description: "Qwen3-ASR 1.7B GGUF over an OpenAI-compatible runtime.",
            patch: ProfilePatch {
                model_id: Some("qwen3-asr-1.7b".to_owned()),
                quantization: Some("gguf-q6_k_xl".to_owned()),
                runtime: Some(Runtime::Http),
                device: Some(DevicePreference::Auto),
                dtype: Some(Dtype::Auto),
                beam_size: Some(1),
                batch_size: Some(1),
                word_timestamps: Some(false),
                target_seconds: Some(30.0),
                max_seconds: Some(30.0),
                parallel_chunks: Some(1),
                ..ProfilePatch::default()
            },
        },
        Profile {
            name: "qwen-fa-text",
            description: "Persian Qwen3-ASR output for text exports without word alignment.",
            patch: ProfilePatch {
                model_id: Some("qwen3-asr-0.6b".to_owned()),
                quantization: Some("none".to_owned()),
                language: Some("fa".to_owned()),
                word_timestamps: Some(false),
                target_seconds: Some(45.0),
                max_seconds: Some(60.0),
                ..ProfilePatch::default()
            },
        },
        Profile {
            name: "long-form",
            description: "Bounded sequential chunks with context and cache for long recordings.",
            patch: ProfilePatch {
                target_seconds: Some(45.0),
                max_seconds: Some(60.0),
                context_before_seconds: Some(3.0),
                context_after_seconds: Some(3.0),
                parallel_chunks: Some(1),
                use_cache: Some(true),
                ..ProfilePatch::default()
            },
        },
    ]
}

/// Resolves a profile name and overlays its values on defaults or project settings.
pub fn apply_profile(config: &mut EffectiveConfig, name: &str) -> Result<(), ConfigError> {
    let normalized = name.trim().to_lowercase();
    let profile = profiles()
        .into_iter()
        .find(|profile| profile.name == normalized)
        .ok_or(ConfigError::UnknownProfile(normalized))?;
    profile.patch.apply(config);
    validate(config)
}

/// Checks values shared by planning and inference before a run starts.
pub fn validate(config: &EffectiveConfig) -> Result<(), ConfigError> {
    if config.model.runtime == Runtime::Http {
        let endpoint = config.model.base_url.trim();
        if !(endpoint.starts_with("http://") || endpoint.starts_with("https://")) {
            return Err(ConfigError::InvalidValue(
                "HTTP ASR base URL must use http:// or https://",
            ));
        }
        if config.model.request_timeout_seconds == 0 {
            return Err(ConfigError::InvalidValue(
                "HTTP ASR request timeout must be positive",
            ));
        }
    }
    let chunk = &config.chunking;
    if !chunk.target_seconds.is_finite() || chunk.target_seconds <= 1.0 {
        return Err(ConfigError::InvalidValue(
            "chunk target must exceed one second",
        ));
    }
    if !chunk.max_seconds.is_finite() || chunk.max_seconds < chunk.target_seconds {
        return Err(ConfigError::InvalidValue(
            "maximum chunk length must be at least the target length",
        ));
    }
    if !chunk.min_seconds.is_finite() || chunk.min_seconds <= 0.0 {
        return Err(ConfigError::InvalidValue(
            "minimum chunk length must be positive",
        ));
    }
    if chunk.min_seconds > chunk.target_seconds {
        return Err(ConfigError::InvalidValue(
            "minimum chunk length cannot exceed the target length",
        ));
    }
    if !chunk.context_before_seconds.is_finite()
        || !chunk.context_after_seconds.is_finite()
        || chunk.context_before_seconds < 0.0
        || chunk.context_after_seconds < 0.0
    {
        return Err(ConfigError::InvalidValue(
            "chunk context must be finite and non-negative",
        ));
    }
    if !chunk.max_gap_seconds.is_finite() || chunk.max_gap_seconds <= 0.0 {
        return Err(ConfigError::InvalidValue(
            "maximum chunk gap must be finite and positive",
        ));
    }
    if chunk.parallel_chunks == 0 {
        return Err(ConfigError::InvalidValue(
            "parallel chunk count must be positive",
        ));
    }
    if config.model.beam_size == 0 || config.model.best_of == 0 || config.model.batch_size == 0 {
        return Err(ConfigError::InvalidValue(
            "batch size, beam size, and best-of count must be positive",
        ));
    }
    if !config.model.temperature.is_finite() || config.model.temperature < 0.0 {
        return Err(ConfigError::InvalidValue(
            "model temperature must be finite and non-negative",
        ));
    }
    if config.postprocess.max_word_repeat < 2 {
        return Err(ConfigError::InvalidValue(
            "maximum repeated-character count must be at least two",
        ));
    }
    if config.postprocess.sentence_max_chars < 20 {
        return Err(ConfigError::InvalidValue(
            "sentence maximum length must be at least twenty characters",
        ));
    }
    if !(10..=200).contains(&config.export.max_chars_per_line)
        || !(1..=8).contains(&config.export.max_lines_per_caption)
        || !config.export.min_caption_duration_seconds.is_finite()
        || config.export.min_caption_duration_seconds <= 0.0
        || !config.export.gap_seconds.is_finite()
        || config.export.gap_seconds < 0.0
    {
        return Err(ConfigError::InvalidValue(
            "caption layout settings are outside their supported range",
        ));
    }
    if config
        .postprocess
        .music_tag_patterns
        .iter()
        .chain(&config.postprocess.hallucination_patterns)
        .any(|pattern| Regex::new(pattern).is_err())
    {
        return Err(ConfigError::InvalidValue(
            "post-processing filters must contain valid regular expressions",
        ));
    }
    if config
        .model
        .max_vram_gb
        .is_some_and(|budget| !budget.is_finite() || budget <= 0.0)
    {
        return Err(ConfigError::InvalidValue(
            "VRAM budget must be finite and positive",
        ));
    }
    if config
        .model
        .fallback_temperatures
        .iter()
        .any(|temperature| !temperature.is_finite() || *temperature < 0.0)
    {
        return Err(ConfigError::InvalidValue(
            "fallback temperatures must be finite and non-negative",
        ));
    }
    if !(0.0..=1.0).contains(&chunk.vad_threshold) {
        return Err(ConfigError::InvalidValue(
            "voice activity threshold must be between zero and one",
        ));
    }
    if !chunk.vad_energy_floor_db.is_finite()
        || !(-100.0..=0.0).contains(&chunk.vad_energy_floor_db)
        || !chunk.vad_energy_relative_db.is_finite()
        || !(0.0..=80.0).contains(&chunk.vad_energy_relative_db)
        || chunk.vad_min_speech_ms == 0
        || chunk.vad_min_silence_ms == 0
    {
        return Err(ConfigError::InvalidValue(
            "energy VAD settings must stay within their valid ranges",
        ));
    }
    if !config.denoise.noise_sample_seconds.is_finite()
        || config.denoise.noise_sample_seconds <= 0.0
        || config.denoise.noise_sample_seconds > 30.0
        || !config.denoise.highpass_hz.is_finite()
        || config.denoise.highpass_hz < 0.0
        || config
            .denoise
            .lowpass_hz
            .is_some_and(|cutoff| !cutoff.is_finite() || cutoff <= 0.0)
        || !config.denoise.preemphasis.is_finite()
        || !(0.0..=1.0).contains(&config.denoise.preemphasis)
        || !config.denoise.spectral_floor.is_finite()
        || !(0.0..=1.0).contains(&config.denoise.spectral_floor)
        || !config.denoise.noise_percentile.is_finite()
        || !(0.0..100.0).contains(&config.denoise.noise_percentile)
        || !config.denoise.target_dbfs.is_finite()
        || !(-60.0..=0.0).contains(&config.denoise.target_dbfs)
        || !config.denoise.max_gain_db.is_finite()
        || config.denoise.max_gain_db < 0.0
        || config.denoise.max_gain_db > 60.0
        || !config.denoise.noise_reduction_strength.is_finite()
        || !(0.0..=1.0).contains(&config.denoise.noise_reduction_strength)
    {
        return Err(ConfigError::InvalidValue(
            "denoise controls must stay within their valid ranges",
        ));
    }
    Ok(())
}

/// Invalid profile selection or effective settings.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ConfigError {
    #[error("unknown profile {0}")]
    UnknownProfile(String),
    #[error("invalid configuration: {0}")]
    InvalidValue(&'static str),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposes_all_profiles_from_the_python_workflow() {
        let names: Vec<_> = profiles().into_iter().map(|profile| profile.name).collect();

        assert_eq!(
            names,
            [
                "balanced",
                "fast",
                "accurate",
                "tiny-vram",
                "vram-8gb",
                "cpu-only",
                "noisy",
                "persian",
                "verbatim",
                "gguf",
                "qwen-fa-text",
                "long-form",
            ]
        );
    }

    #[test]
    fn tiny_vram_does_not_assume_a_cuda_device() {
        let mut config = EffectiveConfig::default();

        apply_profile(&mut config, "tiny-vram").expect("profile is valid");

        assert_eq!(config.model.device, DevicePreference::Auto);
        assert_eq!(config.model.max_vram_gb, Some(4.0));
        assert_eq!(config.model.batch_size, 1);
        assert_eq!(config.chunking.parallel_chunks, 1);
    }

    #[test]
    fn eight_gb_profile_keeps_backend_selection_portable_and_sequential() {
        let mut config = EffectiveConfig::default();

        apply_profile(&mut config, "vram-8gb").expect("profile is valid");

        assert_eq!(config.model.device, DevicePreference::Auto);
        assert_eq!(config.model.max_vram_gb, Some(8.0));
        assert_eq!(config.model.batch_size, 1);
        assert_eq!(config.model.beam_size, 1);
        assert_eq!(config.chunking.parallel_chunks, 1);
        assert_eq!(config.chunking.target_seconds, 30.0);
        assert_eq!(config.chunking.max_seconds, 45.0);
    }

    #[test]
    fn long_form_keeps_model_and_backend_selection_open_with_bounded_chunks() {
        let mut config = EffectiveConfig::default();

        apply_profile(&mut config, "long-form").expect("profile is valid");

        assert_eq!(config.model.model_id, None);
        assert_eq!(config.model.runtime, Runtime::Auto);
        assert_eq!(config.model.device, DevicePreference::Auto);
        assert_eq!(config.chunking.target_seconds, 45.0);
        assert_eq!(config.chunking.max_seconds, 60.0);
        assert_eq!(config.chunking.context_before_seconds, 3.0);
        assert_eq!(config.chunking.context_after_seconds, 3.0);
        assert_eq!(config.chunking.parallel_chunks, 1);
        assert!(config.use_cache);
    }

    #[test]
    fn profile_overlay_preserves_unmentioned_project_values() {
        let mut config = EffectiveConfig::default();
        config.model.hotwords = vec!["Khwarizmi".to_owned()];
        config.chunking.context_before_seconds = 4.0;

        apply_profile(&mut config, "noisy").expect("profile is valid");

        assert_eq!(config.model.hotwords, ["Khwarizmi"]);
        assert_eq!(config.chunking.context_before_seconds, 4.0);
        assert_eq!(config.chunking.vad_backend, VadBackend::Energy);
    }

    #[test]
    fn rejects_unknown_profile_names() {
        let mut config = EffectiveConfig::default();

        assert_eq!(
            apply_profile(&mut config, "not-a-profile"),
            Err(ConfigError::UnknownProfile("not-a-profile".to_owned()))
        );
    }

    #[test]
    fn every_profile_produces_a_valid_effective_configuration() {
        for profile in profiles() {
            let mut config = EffectiveConfig::default();

            apply_profile(&mut config, profile.name).expect("named profile is valid");
            validate(&config).expect("effective profile settings are valid");
        }
    }

    #[test]
    fn old_effective_configuration_defaults_new_audio_pipeline_fields() {
        let mut value = serde_json::to_value(EffectiveConfig::default()).expect("serialize config");
        let chunking = value
            .get_mut("chunking")
            .and_then(serde_json::Value::as_object_mut)
            .expect("chunking object");
        chunking.remove("max_gap_seconds");
        chunking.remove("align_to_silence");
        chunking.remove("keep_silence_chunks");
        chunking.remove("overlap_dedup_tokens");
        for field in [
            "vad_energy_floor_db",
            "vad_energy_relative_db",
            "vad_min_speech_ms",
            "vad_min_silence_ms",
            "vad_speech_pad_ms",
        ] {
            chunking.remove(field);
        }
        let model = value
            .get_mut("model")
            .and_then(serde_json::Value::as_object_mut)
            .expect("model object");
        model.remove("base_url");
        model.remove("api_key_env");
        model.remove("request_timeout_seconds");
        model.remove("response_format");
        let denoise = value
            .get_mut("denoise")
            .and_then(serde_json::Value::as_object_mut)
            .expect("denoise object");
        for field in [
            "highpass_hz",
            "lowpass_hz",
            "preemphasis",
            "spectral_floor",
            "noise_percentile",
            "target_dbfs",
            "noise_reduction_strength",
            "denoise_only_speech",
        ] {
            denoise.remove(field);
        }
        let postprocess = value
            .get_mut("postprocess")
            .and_then(serde_json::Value::as_object_mut)
            .expect("postprocess object");
        postprocess.remove("filler_words");
        postprocess.remove("max_word_repeat");
        postprocess.remove("drop_music_tags");
        postprocess.remove("music_tag_patterns");
        postprocess.remove("hallucination_patterns");
        postprocess.remove("min_segment_chars");
        postprocess.remove("sentence_max_chars");
        value
            .as_object_mut()
            .expect("effective config object")
            .remove("export");

        let decoded: EffectiveConfig = serde_json::from_value(value).expect("legacy config loads");

        assert_eq!(decoded.chunking.max_gap_seconds, 6.0);
        assert!(decoded.chunking.align_to_silence);
        assert!(!decoded.chunking.keep_silence_chunks);
        assert_eq!(decoded.chunking.overlap_dedup_tokens, 24);
        assert_eq!(decoded.chunking.vad_energy_floor_db, -45.0);
        assert_eq!(decoded.chunking.vad_energy_relative_db, 8.0);
        assert_eq!(decoded.denoise.highpass_hz, 65.0);
        assert_eq!(decoded.denoise.preemphasis, 0.97);
        assert_eq!(decoded.denoise.target_dbfs, -20.0);
        assert!(decoded.denoise.denoise_only_speech);
        assert_eq!(decoded.postprocess.filler_words, default_filler_words());
        assert_eq!(decoded.postprocess.max_word_repeat, 3);
        assert!(decoded.postprocess.drop_music_tags);
        assert_eq!(
            decoded.postprocess.music_tag_patterns,
            default_music_tag_patterns()
        );
        assert_eq!(
            decoded.postprocess.hallucination_patterns,
            default_hallucination_patterns()
        );
        assert_eq!(decoded.postprocess.min_segment_chars, 1);
        assert_eq!(decoded.postprocess.sentence_max_chars, 180);
        assert_eq!(decoded.model.base_url, "http://127.0.0.1:8080/v1");
        assert_eq!(decoded.model.api_key_env, "LECTURETRON_ASR_API_KEY");
        assert_eq!(decoded.model.request_timeout_seconds, 600);
        assert_eq!(decoded.model.response_format, ResponseFormat::VerboseJson);
        assert_eq!(decoded.export, ExportSettings::default());
    }

    #[test]
    fn rejects_invalid_caption_layout_settings() {
        let mut config = EffectiveConfig::default();
        config.export.max_chars_per_line = 9;
        assert!(validate(&config).is_err());

        config.export = ExportSettings::default();
        config.export.min_caption_duration_seconds = f64::NAN;
        assert!(validate(&config).is_err());
    }

    #[test]
    fn validates_http_runtime_endpoint_and_timeout() {
        let mut config = EffectiveConfig::default();
        config.model.runtime = Runtime::Http;
        config.model.base_url = "not-a-url".to_owned();

        assert!(matches!(
            validate(&config),
            Err(ConfigError::InvalidValue(
                "HTTP ASR base URL must use http:// or https://"
            ))
        ));

        config.model.base_url = "http://localhost:8080/v1".to_owned();
        config.model.request_timeout_seconds = 0;
        assert!(matches!(
            validate(&config),
            Err(ConfigError::InvalidValue(
                "HTTP ASR request timeout must be positive"
            ))
        ));
    }

    #[test]
    fn rejects_non_finite_or_non_positive_chunk_gap() {
        let mut config = EffectiveConfig::default();
        config.chunking.max_gap_seconds = 0.0;

        assert_eq!(
            validate(&config),
            Err(ConfigError::InvalidValue(
                "maximum chunk gap must be finite and positive"
            ))
        );
    }

    #[test]
    fn rejects_out_of_range_denoise_controls() {
        let mut config = EffectiveConfig::default();
        config.denoise.noise_reduction_strength = 1.1;

        assert!(matches!(
            validate(&config),
            Err(ConfigError::InvalidValue(_))
        ));
    }

    #[test]
    fn validates_postprocess_repeat_threshold() {
        let mut config = EffectiveConfig::default();
        config.postprocess.max_word_repeat = 1;

        assert_eq!(
            validate(&config),
            Err(ConfigError::InvalidValue(
                "maximum repeated-character count must be at least two"
            ))
        );
    }

    #[test]
    fn rejects_invalid_postprocess_filter_patterns() {
        let mut config = EffectiveConfig::default();
        config.postprocess.hallucination_patterns = vec!["[".to_owned()];

        assert_eq!(
            validate(&config),
            Err(ConfigError::InvalidValue(
                "post-processing filters must contain valid regular expressions"
            ))
        );
    }

    #[test]
    fn validates_sentence_maximum_length() {
        let mut config = EffectiveConfig::default();
        config.postprocess.sentence_max_chars = 19;

        assert_eq!(
            validate(&config),
            Err(ConfigError::InvalidValue(
                "sentence maximum length must be at least twenty characters"
            ))
        );
    }
}
