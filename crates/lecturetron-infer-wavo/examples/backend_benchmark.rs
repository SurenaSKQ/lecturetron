use std::collections::BTreeMap;
use std::error::Error;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use lecturetron_audio::stream_audio;
use lecturetron_domain::{ComputeApi, ComputeDevice, DevicePreference, ModelId};
use lecturetron_infer_wavo::{WavoEngine, available_devices};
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
        let name = match device {
            ComputeApi::Vulkan {
                adapter_id: Some(name),
            } => name,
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
    let Ok(devices) = available_devices() else {
        return;
    };
    record_memory_samples(samples, &devices);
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
    let mut args = std::env::args_os().skip(1);
    let model_path = args.next().ok_or(
        "usage: cargo run -p lecturetron-infer-wavo --example backend_benchmark -- <model.gguf> <audio-file> <auto|cpu|vulkan>",
    )?;
    let audio_path = args.next().ok_or(
        "usage: cargo run -p lecturetron-infer-wavo --example backend_benchmark -- <model.gguf> <audio-file> <auto|cpu|vulkan>",
    )?;
    let requested_device = args
        .next()
        .and_then(|value| value.into_string().ok())
        .ok_or("device must be auto, cpu, or vulkan")?;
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
    let preference = requested_device_preference(&requested_device)?;

    let mut engine = WavoEngine::new(model_id.clone(), preference);
    let memory_sampler = MemorySampler::start();
    let load_started = Instant::now();
    engine.load(model_path)?;
    let load_ms = load_started.elapsed().as_millis();
    let descriptor = engine
        .descriptor()
        .ok_or("model load did not resolve an engine descriptor")?;
    let actual_device = descriptor.actual_compute_api.clone();
    if !requested_device_matches(&requested_device, &actual_device) {
        return Err(format!(
            "requested {}, but runtime resolved {actual_device:?}",
            requested_device
        )
        .into());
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
    let (device_memory_baseline_bytes, device_memory_peak_delta_bytes) =
        memory_sampler.finish(&actual_device);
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

fn requested_device_preference(value: &str) -> Result<DevicePreference, &'static str> {
    match value {
        "auto" => Ok(DevicePreference::Auto),
        "cpu" => Ok(DevicePreference::Cpu),
        "vulkan" => Ok(DevicePreference::Vulkan { adapter_id: None }),
        _ => Err("device must be auto, cpu, or vulkan"),
    }
}

fn requested_device_matches(requested: &str, actual: &ComputeApi) -> bool {
    match requested {
        "auto" => matches!(actual, ComputeApi::Cpu | ComputeApi::Vulkan { .. }),
        "cpu" => matches!(actual, ComputeApi::Cpu),
        "vulkan" => matches!(actual, ComputeApi::Vulkan { .. }),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_auto_cpu_and_vulkan_preferences() {
        assert_eq!(
            requested_device_preference("auto").expect("auto preference"),
            DevicePreference::Auto
        );
        assert_eq!(
            requested_device_preference("cpu").expect("CPU preference"),
            DevicePreference::Cpu
        );
        assert_eq!(
            requested_device_preference("vulkan").expect("Vulkan preference"),
            DevicePreference::Vulkan { adapter_id: None }
        );
        assert!(requested_device_preference("cuda").is_err());
    }

    #[test]
    fn auto_accepts_only_a_real_cpu_or_vulkan_resolution() {
        assert!(requested_device_matches("auto", &ComputeApi::Cpu));
        assert!(requested_device_matches(
            "auto",
            &ComputeApi::Vulkan {
                adapter_id: Some("AMD Radeon RX 5700 XT".to_owned()),
            }
        ));
        assert!(!requested_device_matches(
            "auto",
            &ComputeApi::Other {
                name: "software renderer".to_owned(),
            }
        ));
    }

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
}
