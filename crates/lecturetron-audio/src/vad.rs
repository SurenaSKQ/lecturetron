//! Streaming energy VAD. Only one incomplete frame and scalar frame energies
//! are retained, so long recordings never need a second in-memory PCM copy.

use lecturetron_inference::AudioBlock;
use thiserror::Error;

/// Parameters matching the deterministic energy VAD used by Python workflows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyVadConfig {
    pub window_ms: u32,
    pub energy_floor_db: f32,
    pub energy_relative_db: f32,
    pub min_speech_ms: u32,
    pub min_silence_ms: u32,
    pub speech_pad_ms: u32,
    pub max_speech_seconds: f64,
}

impl Default for EnergyVadConfig {
    fn default() -> Self {
        Self {
            window_ms: 30,
            energy_floor_db: -45.0,
            energy_relative_db: 8.0,
            min_speech_ms: 250,
            min_silence_ms: 300,
            speech_pad_ms: 200,
            max_speech_seconds: 29.0,
        }
    }
}

/// Speech interval in seconds on the source timeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechRegion {
    pub start_seconds: f64,
    pub end_seconds: f64,
}

/// Incremental VAD state. Call `push` once per canonical 16 kHz block, then
/// `finish` once at end of stream.
#[derive(Debug)]
pub struct EnergyVad {
    config: EnergyVadConfig,
    frame_samples: usize,
    pending: Vec<f32>,
    levels_db: Vec<f32>,
    total_samples: u64,
    sample_rate_hz: Option<u32>,
}

impl EnergyVad {
    pub fn new(config: EnergyVadConfig) -> Result<Self, VadError> {
        if config.window_ms == 0
            || config.max_speech_seconds <= 0.0
            || !config.max_speech_seconds.is_finite()
            || !config.energy_floor_db.is_finite()
            || !config.energy_relative_db.is_finite()
        {
            return Err(VadError::InvalidConfig);
        }
        Ok(Self {
            config,
            frame_samples: 0,
            pending: Vec::new(),
            levels_db: Vec::new(),
            total_samples: 0,
            sample_rate_hz: None,
        })
    }

    pub fn push(&mut self, block: &AudioBlock) -> Result<(), VadError> {
        if block.sample_rate_hz == 0 {
            return Err(VadError::InvalidSampleRate);
        }
        if let Some(rate) = self.sample_rate_hz {
            if rate != block.sample_rate_hz {
                return Err(VadError::SampleRateChanged);
            }
        } else {
            self.sample_rate_hz = Some(block.sample_rate_hz);
            self.frame_samples =
                ((u64::from(block.sample_rate_hz) * u64::from(self.config.window_ms) + 500) / 1000)
                    .max(1) as usize;
            self.pending.reserve(self.frame_samples);
        }
        if block.samples.iter().any(|sample| !sample.is_finite()) {
            return Err(VadError::InvalidSample);
        }
        self.total_samples = self
            .total_samples
            .checked_add(block.samples.len() as u64)
            .ok_or(VadError::InvalidSample)?;
        let mut samples = block.samples.iter().copied();
        while self.pending.len() < self.frame_samples {
            let Some(sample) = samples.next() else {
                return Ok(());
            };
            self.pending.push(sample);
        }
        self.record_pending();
        for sample in samples {
            self.pending.push(sample);
            if self.pending.len() == self.frame_samples {
                self.record_pending();
            }
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<Vec<SpeechRegion>, VadError> {
        let Some(rate) = self.sample_rate_hz else {
            return Ok(Vec::new());
        };
        if !self.pending.is_empty() {
            self.record_pending();
        }
        if self.levels_db.is_empty() {
            return Ok(Vec::new());
        }
        let duration = self.total_samples as f64 / f64::from(rate);
        let peak = self
            .levels_db
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let threshold = self
            .config
            .energy_floor_db
            .max(peak - self.config.energy_relative_db);
        let flags: Vec<bool> = self
            .levels_db
            .iter()
            .map(|level| *level > threshold)
            .collect();
        let frame_seconds = self.frame_samples as f64 / f64::from(rate);
        let mut raw = Vec::new();
        let mut start = None;
        for (index, voiced) in flags
            .iter()
            .copied()
            .chain(std::iter::once(false))
            .enumerate()
        {
            match (start, voiced) {
                (None, true) => start = Some(index),
                (Some(begin), false) => {
                    let end = index;
                    let region_start = begin as f64 * frame_seconds;
                    let region_end = (end as f64 * frame_seconds).min(duration);
                    if region_end > region_start {
                        raw.push(SpeechRegion {
                            start_seconds: region_start,
                            end_seconds: region_end,
                        });
                    }
                    start = None;
                }
                _ => {}
            }
        }
        let bridged = merge_gaps(raw, f64::from(self.config.min_silence_ms) / 1000.0);
        let mut regions = Vec::new();
        let pad = f64::from(self.config.speech_pad_ms) / 1000.0;
        let min_speech = f64::from(self.config.min_speech_ms) / 1000.0;
        for region in bridged {
            if region.end_seconds - region.start_seconds < min_speech {
                continue;
            }
            let mut begin = (region.start_seconds - pad).max(0.0);
            let end = (region.end_seconds + pad).min(duration);
            while end - begin > self.config.max_speech_seconds {
                regions.push(SpeechRegion {
                    start_seconds: begin,
                    end_seconds: begin + self.config.max_speech_seconds,
                });
                begin += self.config.max_speech_seconds;
            }
            if end > begin {
                regions.push(SpeechRegion {
                    start_seconds: begin,
                    end_seconds: end,
                });
            }
        }
        Ok(regions)
    }

    fn record_pending(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let rms = (self
            .pending
            .iter()
            .map(|value| f64::from(*value).powi(2))
            .sum::<f64>()
            / self.pending.len() as f64)
            .sqrt();
        self.levels_db.push((20.0 * (rms + 1e-12).log10()) as f32);
        self.pending.clear();
    }
}

fn merge_gaps(regions: Vec<SpeechRegion>, max_gap: f64) -> Vec<SpeechRegion> {
    let mut merged: Vec<SpeechRegion> = Vec::new();
    for region in regions {
        if let Some(last) = merged.last_mut()
            && region.start_seconds - last.end_seconds <= max_gap
        {
            last.end_seconds = region.end_seconds;
        } else {
            merged.push(region);
        }
    }
    merged
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum VadError {
    #[error("energy VAD settings are invalid")]
    InvalidConfig,
    #[error("VAD received a zero sample rate")]
    InvalidSampleRate,
    #[error("VAD sample rate changed within one recording")]
    SampleRateChanged,
    #[error("VAD received a non-finite sample or sample count overflow")]
    InvalidSample,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(id: &str, start: f64, samples: Vec<f32>) -> AudioBlock {
        AudioBlock {
            block_id: id.to_owned(),
            start_seconds: start,
            sample_rate_hz: 1000,
            samples,
        }
    }

    #[test]
    fn detects_and_pads_speech_across_block_boundaries() {
        let config = EnergyVadConfig {
            window_ms: 10,
            energy_floor_db: -30.0,
            energy_relative_db: 8.0,
            min_speech_ms: 20,
            min_silence_ms: 20,
            speech_pad_ms: 10,
            max_speech_seconds: 10.0,
        };
        let mut vad = EnergyVad::new(config).expect("valid settings");
        vad.push(&block("a", 0.0, vec![0.0; 30]))
            .expect("first block");
        vad.push(&block("b", 0.03, vec![0.5; 40]))
            .expect("second block");
        vad.push(&block("c", 0.07, vec![0.0; 30]))
            .expect("third block");
        let regions = vad.finish().expect("VAD completes");
        assert_eq!(regions.len(), 1);
        assert!((regions[0].start_seconds - 0.02).abs() < 1e-12);
        assert!((regions[0].end_seconds - 0.08).abs() < 1e-12);
    }

    #[test]
    fn drops_short_speech_and_keeps_silence_empty() {
        let config = EnergyVadConfig {
            window_ms: 10,
            energy_floor_db: -30.0,
            energy_relative_db: 8.0,
            min_speech_ms: 30,
            min_silence_ms: 10,
            speech_pad_ms: 0,
            max_speech_seconds: 10.0,
        };
        let mut vad = EnergyVad::new(config).expect("valid settings");
        vad.push(&block("a", 0.0, vec![0.0; 10])).expect("silence");
        vad.push(&block("b", 0.01, vec![0.5; 20]))
            .expect("short voice");
        assert!(vad.finish().expect("VAD completes").is_empty());
    }
}
