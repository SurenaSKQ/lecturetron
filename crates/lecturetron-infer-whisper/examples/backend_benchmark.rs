use std::error::Error;
use std::path::Path;
use std::time::Instant;

use lecturetron_audio::stream_audio;
use lecturetron_domain::{ComputeApi, DevicePreference, ModelId};
use lecturetron_infer_whisper::WhisperCppEngine;
use lecturetron_inference::{AsrEngine, DecodeOptions};
use serde::Serialize;

#[derive(Serialize)]
struct BenchmarkResult {
    schema_version: u32,
    adapter: &'static str,
    model_id: String,
    model_path: String,
    audio_path: String,
    requested_device: String,
    actual_device: ComputeApi,
    load_ms: u128,
    audio_seconds: f64,
    inference_ms: u128,
    realtime_factor: f64,
    segment_count: usize,
    transcript: String,
}

fn main() -> Result<(), Box<dyn Error>> {
    // Keep benchmark stdout machine-readable; whisper.cpp's default C callback
    // prints model and token diagnostics directly to the terminal.
    whisper_rs::install_logging_hooks();

    let mut args = std::env::args_os().skip(1);
    let model_path = args.next().ok_or(
        "usage: cargo run -p lecturetron-infer-whisper --features whisper-cpp --example backend_benchmark -- <model.bin> <audio-file> <cpu|cuda[:index]|vulkan[:adapter-name]>",
    )?;
    let audio_path = args.next().ok_or(
        "usage: cargo run -p lecturetron-infer-whisper --features whisper-cpp --example backend_benchmark -- <model.bin> <audio-file> <cpu|cuda[:index]|vulkan[:adapter-name]>",
    )?;
    let requested_device = args
        .next()
        .and_then(|value| value.into_string().ok())
        .ok_or("device must be cpu, cuda[:index], or vulkan[:adapter-name]")?;
    if args.next().is_some() {
        return Err("too many arguments".into());
    }

    let preference = parse_device(&requested_device)?;
    let model_path = Path::new(&model_path);
    let audio_path = Path::new(&audio_path);
    let model_id = model_path
        .file_stem()
        .and_then(|name| name.to_str())
        .and_then(ModelId::new)
        .ok_or("model filename must contain a valid UTF-8 model identifier")?;

    let mut engine = WhisperCppEngine::new(model_id.clone(), preference);
    let load_started = Instant::now();
    engine.load(model_path)?;
    let load_ms = load_started.elapsed().as_millis();
    let descriptor = engine
        .descriptor()
        .ok_or("model load did not resolve an engine descriptor")?;
    let actual_device = descriptor.actual_compute_api.clone();
    ensure_requested_device(&requested_device, &actual_device)?;

    let mut audio_samples = 0_u64;
    let mut inference_ms = 0_u128;
    let mut segment_count = 0_usize;
    let mut transcript = Vec::new();
    stream_audio(audio_path, 30, |audio| {
        audio_samples += audio.samples.len() as u64;
        let inference_started = Instant::now();
        let segments = engine
            .transcribe(&audio, &DecodeOptions::default())
            .map_err(|error| error.to_string())?;
        inference_ms += inference_started.elapsed().as_millis();
        segment_count += segments.len();
        transcript.extend(segments.into_iter().map(|segment| segment.text));
        Ok(())
    })?;
    engine.unload()?;

    let audio_seconds = audio_samples as f64 / 16_000.0;
    let inference_seconds = inference_ms as f64 / 1000.0;
    let result = BenchmarkResult {
        schema_version: 1,
        adapter: "whisper_cpp",
        model_id: model_id.as_str().to_owned(),
        model_path: model_path.display().to_string(),
        audio_path: audio_path.display().to_string(),
        requested_device,
        actual_device,
        load_ms,
        audio_seconds,
        inference_ms,
        realtime_factor: inference_seconds / audio_seconds.max(f64::EPSILON),
        segment_count,
        transcript: transcript.join(" "),
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

fn parse_device(value: &str) -> Result<DevicePreference, Box<dyn Error>> {
    if value == "cpu" {
        return Ok(DevicePreference::Cpu);
    }
    if let Some(index) = value.strip_prefix("cuda") {
        let device_index = parse_optional_index(index)?;
        return Ok(DevicePreference::Cuda { device_index });
    }
    if let Some(adapter) = value.strip_prefix("vulkan") {
        let adapter_id = adapter
            .strip_prefix(':')
            .filter(|name| !name.trim().is_empty())
            .map(str::to_owned);
        if !adapter.is_empty() && adapter_id.is_none() {
            return Err("Vulkan adapter must follow ':' when specified".into());
        }
        return Ok(DevicePreference::Vulkan { adapter_id });
    }
    Err("device must be cpu, cuda[:index], or vulkan[:adapter-name]".into())
}

fn parse_optional_index(suffix: &str) -> Result<u32, Box<dyn Error>> {
    if suffix.is_empty() {
        return Ok(0);
    }
    let index = suffix
        .strip_prefix(':')
        .ok_or("CUDA device index must follow ':'")?
        .parse::<u32>()?;
    Ok(index)
}

fn ensure_requested_device(requested: &str, actual: &ComputeApi) -> Result<(), Box<dyn Error>> {
    let matches = match (requested, actual) {
        ("cpu", ComputeApi::Cpu) => true,
        (value, ComputeApi::Cuda { device_index }) if value.starts_with("cuda") => {
            let expected = parse_optional_index(value.strip_prefix("cuda").unwrap_or_default())?;
            expected == *device_index
        }
        (value, ComputeApi::Vulkan { adapter_id }) if value.starts_with("vulkan") => value
            .strip_prefix("vulkan:")
            .is_none_or(|expected| adapter_id.as_deref() == Some(expected)),
        _ => false,
    };
    if matches {
        Ok(())
    } else {
        Err(format!("requested {requested}, but runtime resolved {actual:?}").into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cpu_cuda_and_vulkan_requests() {
        assert_eq!(parse_device("cpu").unwrap(), DevicePreference::Cpu);
        assert_eq!(
            parse_device("cuda:2").unwrap(),
            DevicePreference::Cuda { device_index: 2 }
        );
        assert_eq!(
            parse_device("vulkan:AMD Radeon").unwrap(),
            DevicePreference::Vulkan {
                adapter_id: Some("AMD Radeon".to_owned())
            }
        );
        assert_eq!(
            parse_device("vulkan").unwrap(),
            DevicePreference::Vulkan { adapter_id: None }
        );
    }

    #[test]
    fn rejects_invalid_device_requests_and_runtime_fallbacks() {
        assert!(parse_device("cuda:not-a-number").is_err());
        assert!(parse_device("vulkan:").is_err());
        assert!(parse_device("metal").is_err());
        assert!(ensure_requested_device("vulkan", &ComputeApi::Cpu).is_err());
        assert!(ensure_requested_device("cuda:1", &ComputeApi::Cuda { device_index: 0 }).is_err());
    }
}
