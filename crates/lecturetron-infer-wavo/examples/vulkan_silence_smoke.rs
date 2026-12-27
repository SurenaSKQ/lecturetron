use std::cell::Cell;
use std::error::Error;
use std::ops::ControlFlow;
use std::path::Path;

use lecturetron_domain::{ComputeApi, DevicePreference, ModelId};
use lecturetron_infer_wavo::WavoEngine;
use lecturetron_inference::{AsrEngine, AudioBlock, DecodeOptions};
use wavo::hub::Hub;

fn main() -> Result<(), Box<dyn Error>> {
    let last_percent = Cell::new(None);
    let artifact = Hub::at(Path::new("models").join("wavo-hub"))
        .prepare(false)
        .pull("whisper-tiny", |progress| {
            if let Some(percent) = progress
                .done
                .checked_mul(100)
                .and_then(|done| done.checked_div(progress.total))
                && last_percent.replace(Some(percent)) != Some(percent)
            {
                eprint!("\rDownloading Whisper tiny: {percent}%");
            }
            ControlFlow::Continue(())
        })?;
    eprintln!();

    let model_id = ModelId::new("whisper-tiny")
        .ok_or_else(|| std::io::Error::other("empty model identifier"))?;
    let mut engine = WavoEngine::new(model_id, DevicePreference::Vulkan { adapter_id: None });
    engine.load(&artifact)?;
    let descriptor = engine
        .descriptor()
        .ok_or_else(|| std::io::Error::other("model load did not resolve an engine"))?;
    if !matches!(descriptor.actual_compute_api, ComputeApi::Vulkan { .. }) {
        return Err(std::io::Error::other("model did not load on Vulkan").into());
    }
    println!(
        "Loaded {} on {:?}.",
        artifact.display(),
        descriptor.actual_compute_api
    );

    let audio = AudioBlock {
        block_id: "vulkan-smoke-silence".to_owned(),
        start_seconds: 0.0,
        sample_rate_hz: 16_000,
        samples: vec![0.0; 16_000],
    };
    let transcript = engine.transcribe(&audio, &DecodeOptions::default())?;
    let text = transcript
        .iter()
        .map(|segment| segment.text.as_str())
        .collect::<Vec<_>>()
        .join(" | ");
    println!(
        "Processed one second of silence; output segments: {} ({text:?}).",
        transcript.len(),
    );
    Ok(())
}
