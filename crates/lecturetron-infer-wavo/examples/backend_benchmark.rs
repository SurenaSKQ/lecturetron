use std::error::Error;
use std::path::Path;
use std::time::Instant;

use lecturetron_audio::stream_audio;
use lecturetron_domain::{ComputeApi, DevicePreference, ModelId};
use lecturetron_infer_wavo::WavoEngine;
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
    let mut args = std::env::args_os().skip(1);
    let model_path = args.next().ok_or(
        "usage: cargo run -p lecturetron-infer-wavo --example backend_benchmark -- <model.gguf> <audio-file> <cpu|vulkan>",
    )?;
    let audio_path = args.next().ok_or(
        "usage: cargo run -p lecturetron-infer-wavo --example backend_benchmark -- <model.gguf> <audio-file> <cpu|vulkan>",
    )?;
    let requested_device = args
        .next()
        .and_then(|value| value.into_string().ok())
        .ok_or("device must be cpu or vulkan")?;
    if args.next().is_some() {
        return Err("too many arguments".into());
    }

    let model_path = Path::new(&model_path);
    let audio_path = Path::new(&audio_path);
    let model_id = model_path
        .file_stem()
        .and_then(|name| name.to_str())
        .and_then(ModelId::new)
        .ok_or("model filename must contain a valid UTF-8 model identifier")?;
    let preference = match requested_device.as_str() {
        "cpu" => DevicePreference::Cpu,
        "vulkan" => DevicePreference::Vulkan { adapter_id: None },
        _ => return Err("device must be cpu or vulkan".into()),
    };

    let mut engine = WavoEngine::new(model_id.clone(), preference);
    let load_started = Instant::now();
    engine.load(model_path)?;
    let load_ms = load_started.elapsed().as_millis();
    let descriptor = engine
        .descriptor()
        .ok_or("model load did not resolve an engine descriptor")?;
    let actual_device = descriptor.actual_compute_api.clone();
    match (requested_device.as_str(), &actual_device) {
        ("cpu", ComputeApi::Cpu) | ("vulkan", ComputeApi::Vulkan { .. }) => {}
        (requested, actual) => {
            return Err(format!("requested {requested}, but runtime resolved {actual:?}").into());
        }
    }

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
        adapter: "wavo",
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
