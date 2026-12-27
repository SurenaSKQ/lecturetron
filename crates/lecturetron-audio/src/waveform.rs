//! Bounded waveform summaries for long recordings and timeline views.

use std::path::Path;

use serde::Serialize;

use crate::{AudioError, stream_audio};

/// Min, max, and RMS amplitude for one fixed-width canonical audio interval.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct WaveformBucket {
    pub start_seconds: f64,
    pub duration_seconds: f64,
    pub min: f32,
    pub max: f32,
    pub rms: f32,
}

/// Streams an audio source into waveform summaries without retaining PCM data.
///
/// The returned vector contains one bucket per `bucket_ms` interval, plus a
/// final shorter bucket when the source duration is not an exact multiple.
/// Memory usage is proportional to the number of requested display buckets.
pub fn stream_waveform(
    path: impl AsRef<Path>,
    bucket_ms: u32,
) -> Result<Vec<WaveformBucket>, AudioError> {
    if bucket_ms == 0 {
        return Err(AudioError::InvalidWaveformBucket);
    }
    let bucket_samples = u64::from(bucket_ms)
        .checked_mul(16)
        .ok_or(AudioError::InvalidWaveformBucket)?;
    let mut buckets = Vec::new();
    let mut sample_index = 0_u64;
    let mut count = 0_u64;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum_squares = 0.0_f64;

    stream_audio(path, 30, |block| {
        for sample in block.samples {
            min = min.min(sample);
            max = max.max(sample);
            sum_squares += f64::from(sample) * f64::from(sample);
            count += 1;
            sample_index += 1;
            if count == bucket_samples {
                buckets.push(WaveformBucket {
                    start_seconds: (sample_index - count) as f64 / 16_000.0,
                    duration_seconds: count as f64 / 16_000.0,
                    min,
                    max,
                    rms: (sum_squares / count as f64).sqrt() as f32,
                });
                count = 0;
                min = f32::INFINITY;
                max = f32::NEG_INFINITY;
                sum_squares = 0.0;
            }
        }
        Ok(())
    })?;

    if count > 0 {
        buckets.push(WaveformBucket {
            start_seconds: (sample_index - count) as f64 / 16_000.0,
            duration_seconds: count as f64 / 16_000.0,
            min,
            max,
            rms: (sum_squares / count as f64).sqrt() as f32,
        });
    }
    Ok(buckets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hound::{SampleFormat, WavSpec, WavWriter};

    #[test]
    fn streams_waveform_peaks_with_a_partial_final_bucket() {
        let root = tempfile::tempdir().expect("temporary folder");
        let path = root.path().join("waveform.wav");
        let spec = WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut writer = WavWriter::create(&path, spec).expect("WAV writer");
        for index in 0..24_000 {
            let sample = if index % 2 == 0 {
                16_384_i16
            } else {
                -8_192_i16
            };
            writer.write_sample(sample).expect("sample written");
        }
        writer.finalize().expect("WAV finalized");

        let buckets = stream_waveform(&path, 500).expect("waveform decoded");

        assert_eq!(buckets.len(), 3);
        assert_eq!(buckets[0].start_seconds, 0.0);
        assert_eq!(buckets[0].duration_seconds, 0.5);
        assert_eq!(buckets[1].start_seconds, 0.5);
        assert_eq!(buckets[2].start_seconds, 1.0);
        assert_eq!(buckets[2].duration_seconds, 0.5);
        assert!((buckets[0].min - (-0.25)).abs() < 0.001);
        assert!((buckets[0].max - 0.5).abs() < 0.001);
        assert!(buckets[0].rms > 0.3 && buckets[0].rms < 0.4);
    }

    #[test]
    fn rejects_zero_millisecond_buckets() {
        assert!(matches!(
            stream_waveform("unused.wav", 0),
            Err(AudioError::InvalidWaveformBucket)
        ));
    }
}
