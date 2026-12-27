//! Bounded WAV decoding and conversion to LectureTron's canonical audio blocks.

use std::path::Path;

use lecturetron_inference::AudioBlock;
use thiserror::Error;

mod vad;
pub use vad::{EnergyVad, EnergyVadConfig, SpeechRegion};
mod plan;
pub use plan::{ChunkPlan, PlannedChunk, plan_chunks};
mod denoise;
pub use denoise::{AudioDenoiser, DenoiseError};
mod decode;
pub use decode::stream_audio;
mod waveform;
pub use waveform::{WaveformBucket, stream_waveform};

/// Default audio block size used by local ingestion.
pub const DEFAULT_BLOCK_SECONDS: u32 = 30;
const OUTPUT_RATE: u32 = 16_000;

/// Errors returned while converting a source into bounded inference blocks.
#[derive(Debug, Error)]
pub enum AudioError {
    #[error("could not open WAV source: {0}")]
    Open(#[from] hound::Error),
    #[error("WAV source has no channels or a zero sample rate")]
    InvalidFormat,
    #[error("WAV source uses unsupported integer sample width: {0} bits")]
    UnsupportedBitDepth(u16),
    #[error("audio block duration must be greater than zero")]
    InvalidBlockDuration,
    #[error("waveform bucket duration must be greater than zero")]
    InvalidWaveformBucket,
    #[error("could not decode audio source: {0}")]
    Decode(String),
    #[error("decoded sample is outside the supported finite range")]
    InvalidSample,
    #[error("audio stream consumer failed: {0}")]
    Consumer(String),
}

/// Streams a WAV as mono 16 kHz blocks without retaining the full recording.
///
/// Downmixing uses the arithmetic mean of all channels. Linear interpolation is
/// performed as decoded frames arrive, so the working audio buffer is bounded by
/// `block_seconds` plus one output sample.
pub fn stream_wav(
    path: impl AsRef<Path>,
    block_seconds: u32,
    mut consume: impl FnMut(AudioBlock) -> Result<(), String>,
) -> Result<u64, AudioError> {
    if block_seconds == 0 {
        return Err(AudioError::InvalidBlockDuration);
    }
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.channels == 0 || spec.sample_rate == 0 {
        return Err(AudioError::InvalidFormat);
    }
    if spec.sample_format == hound::SampleFormat::Int && !(8..=32).contains(&spec.bits_per_sample) {
        return Err(AudioError::UnsupportedBitDepth(spec.bits_per_sample));
    }

    let block_capacity = usize::try_from(block_seconds)
        .ok()
        .and_then(|seconds| seconds.checked_mul(OUTPUT_RATE as usize))
        .ok_or(AudioError::InvalidBlockDuration)?;
    let mut output = Vec::with_capacity(block_capacity);
    let mut prior = None;
    let mut frame_index = 0_u64;
    let mut next_output_index = 0_u64;
    let mut block_index = 0_u64;
    let channels = usize::from(spec.channels);
    let mut frame = Vec::with_capacity(channels);

    match spec.sample_format {
        hound::SampleFormat::Float => {
            for sample in reader.samples::<f32>() {
                frame.push(sample?);
                if frame.len() == channels {
                    let current = downmix(&frame)?;
                    emit_resampled(
                        current,
                        spec.sample_rate,
                        &mut prior,
                        &mut frame_index,
                        &mut next_output_index,
                        &mut output,
                        block_capacity,
                        block_seconds,
                        &mut block_index,
                        &mut consume,
                    )?;
                    frame.clear();
                }
            }
        }
        hound::SampleFormat::Int => {
            let scale = 2_f32.powi(i32::from(spec.bits_per_sample) - 1);
            for sample in reader.samples::<i32>() {
                frame.push(sample? as f32 / scale);
                if frame.len() == channels {
                    let current = downmix(&frame)?;
                    emit_resampled(
                        current,
                        spec.sample_rate,
                        &mut prior,
                        &mut frame_index,
                        &mut next_output_index,
                        &mut output,
                        block_capacity,
                        block_seconds,
                        &mut block_index,
                        &mut consume,
                    )?;
                    frame.clear();
                }
            }
        }
    }

    if let Some(last_sample) = prior
        && (next_output_index as f64) * f64::from(spec.sample_rate) / f64::from(OUTPUT_RATE)
            < frame_index as f64
    {
        output.push(last_sample);
        next_output_index += 1;
        if output.len() == block_capacity {
            flush_block(&mut output, block_index, block_seconds, &mut consume)?;
            block_index += 1;
        }
    }

    flush_block(&mut output, block_index, block_seconds, &mut consume)?;
    Ok(next_output_index)
}

fn downmix(frame: &[f32]) -> Result<f32, AudioError> {
    let value = frame.iter().copied().sum::<f32>() / frame.len() as f32;
    if !value.is_finite() {
        return Err(AudioError::InvalidSample);
    }
    Ok(value.clamp(-1.0, 1.0))
}

#[allow(clippy::too_many_arguments)]
fn emit_resampled(
    current: f32,
    input_rate: u32,
    prior: &mut Option<f32>,
    frame_index: &mut u64,
    next_output_index: &mut u64,
    output: &mut Vec<f32>,
    block_capacity: usize,
    block_seconds: u32,
    block_index: &mut u64,
    consume: &mut impl FnMut(AudioBlock) -> Result<(), String>,
) -> Result<(), AudioError> {
    if let Some(previous) = prior {
        let source_position = f64::from(input_rate) / f64::from(OUTPUT_RATE);
        let start = (*frame_index - 1) as f64;
        let end = *frame_index as f64;
        while (*next_output_index as f64) * source_position <= end {
            let position = (*next_output_index as f64) * source_position;
            if position < start {
                *next_output_index += 1;
                continue;
            }
            let fraction = (position - start) as f32;
            output.push(*previous + (current - *previous) * fraction);
            *next_output_index += 1;
            if output.len() == block_capacity {
                flush_block(output, *block_index, block_seconds, consume)?;
                *block_index += 1;
            }
        }
    }
    *prior = Some(current);
    *frame_index += 1;
    Ok(())
}

fn flush_block(
    samples: &mut Vec<f32>,
    block_index: u64,
    block_seconds: u32,
    consume: &mut impl FnMut(AudioBlock) -> Result<(), String>,
) -> Result<(), AudioError> {
    if samples.is_empty() {
        return Ok(());
    }
    let block_id = format!("audio-{block_index:08}");
    let start_seconds = block_index as f64 * f64::from(block_seconds);
    let block = AudioBlock {
        block_id,
        start_seconds,
        sample_rate_hz: OUTPUT_RATE,
        samples: std::mem::take(samples),
    };
    consume(block).map_err(AudioError::Consumer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn streams_stereo_48khz_into_bounded_mono_16khz_blocks() {
        let root = tempfile::tempdir().expect("temporary folder");
        let path = root.path().join("stereo.wav");
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&path, spec).expect("WAV writer");
        for _ in 0..96_000 {
            writer.write_sample(16_384_i16).expect("left sample");
            writer.write_sample(0_i16).expect("right sample");
        }
        writer.finalize().expect("valid WAV");

        let blocks = RefCell::new(Vec::new());
        let sample_count = stream_wav(&path, 1, |block| {
            blocks.borrow_mut().push(block);
            Ok(())
        })
        .expect("WAV stream");
        let blocks = blocks.into_inner();

        assert_eq!(sample_count, 32_000);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].samples.len(), 16_000);
        assert_eq!(blocks[1].start_seconds, 1.0);
        assert!((blocks[0].samples[0] - 0.25).abs() < 0.001);
    }

    #[test]
    fn rejects_zero_block_duration_before_opening_audio() {
        assert!(matches!(
            stream_wav("missing.wav", 0, |_| Ok(())),
            Err(AudioError::InvalidBlockDuration)
        ));
    }

    #[test]
    fn emits_a_sample_for_a_single_frame_recording() {
        let root = tempfile::tempdir().expect("temporary folder");
        let path = root.path().join("single.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: OUTPUT_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&path, spec).expect("WAV writer");
        writer.write_sample(16_384_i16).expect("sample");
        writer.finalize().expect("valid WAV");

        let blocks = RefCell::new(Vec::new());
        let sample_count = stream_wav(&path, 1, |block| {
            blocks.borrow_mut().push(block);
            Ok(())
        })
        .expect("WAV stream");

        assert_eq!(sample_count, 1);
        assert_eq!(blocks.borrow()[0].samples, [0.5]);
    }

    #[test]
    fn stops_when_the_consumer_reports_failure() {
        let root = tempfile::tempdir().expect("temporary folder");
        let path = root.path().join("mono.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&path, spec).expect("WAV writer");
        for _ in 0..16_001 {
            writer.write_sample(0_i16).expect("sample");
        }
        writer.finalize().expect("valid WAV");

        assert!(matches!(
            stream_wav(&path, 1, |_| Err("stop".to_owned())),
            Err(AudioError::Consumer(message)) if message == "stop"
        ));
    }
}
