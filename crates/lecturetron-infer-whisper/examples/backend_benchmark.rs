use std::collections::BTreeMap;
use std::error::Error;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use lecturetron_audio::stream_audio;
use lecturetron_domain::{ComputeApi, ComputeDevice, DevicePreference, ModelId};
use lecturetron_infer_whisper::{WhisperCppEngine, available_devices};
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
    language_hint: Option<String>,
    actual_device: ComputeApi,
    load_ms: u128,
    audio_seconds: f64,
    inference_ms: u128,
    realtime_factor: f64,
    device_memory_baseline_bytes: Option<u64>,
    device_memory_peak_bytes: Option<u64>,
    device_memory_peak_delta_bytes: Option<u64>,
    segment_count: usize,
    transcript: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MemorySample {
    baseline_bytes: u64,
    peak_bytes: u64,
}

struct MemorySampler {
    running: Arc<AtomicBool>,
    samples: Arc<Mutex<BTreeMap<String, MemorySample>>>,
    worker: Option<JoinHandle<()>>,
}

impl MemorySampler {
    fn start() -> Self {
        const SAMPLE_INTERVAL: Duration = Duration::from_millis(20);
        let running = Arc::new(AtomicBool::new(true));
        let samples = Arc::new(Mutex::new(BTreeMap::new()));
        sample_devices(&samples);

        let worker_running = Arc::clone(&running);
        let worker_samples = Arc::clone(&samples);
        let worker = thread::spawn(move || {
            while worker_running.load(Ordering::Acquire) {
                sample_devices(&worker_samples);
                thread::sleep(SAMPLE_INTERVAL);
            }
            sample_devices(&worker_samples);
        });

        Self {
            running,
            samples,
            worker: Some(worker),
        }
    }

    fn finish(mut self, device: &ComputeApi) -> (Option<u64>, Option<u64>) {
        self.stop();
        let devices = available_devices();
        let name = match device {
            ComputeApi::Vulkan {
                adapter_id: Some(name),
            } => name.as_str(),
            ComputeApi::Cuda { device_index } => {
                let Some(candidate) = devices.iter().find(|candidate| {
                    candidate.api
                        == (ComputeApi::Cuda {
                            device_index: *device_index,
                        })
                }) else {
                    return (None, None);
                };
                candidate.name.as_str()
            }
            _ => return (None, None),
        };
        self.samples
            .lock()
            .ok()
            .and_then(|samples| samples.get(&normalize_device_name(name)).copied())
            .map_or((None, None), |sample| {
                (
                    Some(sample.baseline_bytes),
                    Some(sample.peak_bytes.saturating_sub(sample.baseline_bytes)),
                )
            })
    }

    fn stop(&mut self) {
        self.running.store(false, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for MemorySampler {
    fn drop(&mut self) {
        self.stop();
    }
}

fn sample_devices(samples: &Mutex<BTreeMap<String, MemorySample>>) {
    record_memory_samples(samples, &available_devices());
}

fn record_memory_samples(
    samples: &Mutex<BTreeMap<String, MemorySample>>,
    devices: &[ComputeDevice],
) {
    let Ok(mut samples) = samples.lock() else {
        return;
    };
    for device in devices {
        let Some(used_bytes) = device.used_memory_bytes else {
            continue;
        };
        let sample = samples
            .entry(normalize_device_name(&device.name))
            .or_insert(MemorySample {
                baseline_bytes: used_bytes,
                peak_bytes: used_bytes,
            });
        sample.peak_bytes = sample.peak_bytes.max(used_bytes);
    }
}

fn normalize_device_name(name: &str) -> String {
    name.trim().to_lowercase()
}

fn main() -> Result<(), Box<dyn Error>> {
    // Keep benchmark stdout machine-readable; whisper.cpp's default C callback
    // prints model and token diagnostics directly to the terminal.
    whisper_rs::install_logging_hooks();

    let mut args = std::env::args_os().skip(1);
    let model_path = args.next().ok_or(
        "usage: cargo run -p lecturetron-infer-whisper --features whisper-cpp --example backend_benchmark -- <model.bin> <audio-file> <cpu|cuda[:index]|vulkan[:adapter-name]> [language]",
    )?;
    let audio_path = args.next().ok_or(
        "usage: cargo run -p lecturetron-infer-whisper --features whisper-cpp --example backend_benchmark -- <model.bin> <audio-file> <cpu|cuda[:index]|vulkan[:adapter-name]> [language]",
    )?;
    let requested_device = args
        .next()
        .and_then(|value| value.into_string().ok())
        .ok_or("device must be cpu, cuda[:index], or vulkan[:adapter-name]")?;
    let language_hint = args
        .next()
        .map(|value| {
            value
                .into_string()
                .map_err(|_| "language hint must be valid UTF-8")
        })
        .transpose()?;
    if args.next().is_some() {
        return Err("too many arguments".into());
    }

    let preference = parse_device(&requested_device)?;
    let decode_options = DecodeOptions {
        language_hint: language_hint.clone(),
        ..DecodeOptions::default()
    };
    let model_path = Path::new(&model_path);
    let audio_path = Path::new(&audio_path);
    let model_id = model_path
        .file_stem()
        .and_then(|name| name.to_str())
        .and_then(ModelId::new)
        .ok_or("model filename must contain a valid UTF-8 model identifier")?;

    let mut engine = WhisperCppEngine::new(model_id.clone(), preference);
    let memory_sampler = MemorySampler::start();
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
            .transcribe(&audio, &decode_options)
            .map_err(|error| error.to_string())?;
        inference_ms += inference_started.elapsed().as_millis();
        segment_count += segments.len();
        transcript.extend(segments.into_iter().map(|segment| segment.text));
        Ok(())
    })?;
    let (device_memory_baseline_bytes, device_memory_peak_delta_bytes) =
        memory_sampler.finish(&actual_device);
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
        language_hint,
        actual_device,
        load_ms,
        audio_seconds,
        inference_ms,
        realtime_factor: inference_seconds / audio_seconds.max(f64::EPSILON),
        device_memory_baseline_bytes,
        device_memory_peak_bytes: device_memory_baseline_bytes
            .zip(device_memory_peak_delta_bytes)
            .map(|(baseline, delta)| baseline.saturating_add(delta)),
        device_memory_peak_delta_bytes,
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
    fn memory_sampler_tracks_baseline_and_peak_by_device_name() {
        let samples = Mutex::new(BTreeMap::new());
        let mut device = ComputeDevice {
            name: "AMD Radeon RX 5700 XT".to_owned(),
            api: ComputeApi::Vulkan { adapter_id: None },
            kind: lecturetron_domain::DeviceKind::DiscreteGpu,
            driver: String::new(),
            total_memory_bytes: Some(8_000_000_000),
            free_memory_bytes: Some(7_500_000_000),
            used_memory_bytes: Some(500_000_000),
        };

        record_memory_samples(&samples, std::slice::from_ref(&device));
        device.used_memory_bytes = Some(2_000_000_000);
        record_memory_samples(&samples, std::slice::from_ref(&device));

        assert_eq!(
            samples
                .lock()
                .expect("memory samples lock")
                .get("amd radeon rx 5700 xt"),
            Some(&MemorySample {
                baseline_bytes: 500_000_000,
                peak_bytes: 2_000_000_000,
            })
        );
    }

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
