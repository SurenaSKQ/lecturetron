//! Chunk-bounded audio conditioning for noisy lecture recordings.

use lecturetron_config::{DenoiseMethod, DenoiseSettings, Loudness};
use rustfft::{FftPlanner, num_complex::Complex};
use thiserror::Error;

const FFT_SIZE: usize = 1024;
const HOP_SIZE: usize = 256;

/// Stateful processor which estimates one project noise profile and reuses it
/// across independently processed speech chunks.
#[derive(Clone, Debug)]
pub struct AudioDenoiser {
    settings: DenoiseSettings,
    sample_rate_hz: u32,
    noise_profile: Option<Vec<f32>>,
}

impl AudioDenoiser {
    pub fn new(settings: DenoiseSettings, sample_rate_hz: u32) -> Result<Self, DenoiseError> {
        if sample_rate_hz == 0 {
            return Err(DenoiseError::InvalidSampleRate);
        }
        Ok(Self {
            settings,
            sample_rate_hz,
            noise_profile: None,
        })
    }

    pub fn is_active(&self) -> bool {
        self.settings.enabled && self.settings.method != DenoiseMethod::None
    }

    pub fn is_primed(&self) -> bool {
        self.noise_profile.is_some()
    }

    pub fn prime(&mut self, samples: &[f32]) -> Result<(), DenoiseError> {
        validate_samples(samples)?;
        if !self.is_active() || samples.is_empty() {
            return Ok(());
        }
        let maximum = (self.settings.noise_sample_seconds * f64::from(self.sample_rate_hz))
            .round()
            .max(1.0) as usize;
        self.noise_profile = Some(estimate_noise_profile(
            &samples[..samples.len().min(maximum)],
            self.settings.noise_percentile,
        ));
        Ok(())
    }

    pub fn process(&self, samples: &[f32]) -> Result<Vec<f32>, DenoiseError> {
        validate_samples(samples)?;
        if samples.is_empty() || !self.is_active() {
            return Ok(samples.to_vec());
        }
        let mut output = samples.to_vec();
        if self.settings.highpass_hz > 0.0 {
            output = frequency_filter(
                &output,
                self.sample_rate_hz,
                self.settings.highpass_hz,
                FilterKind::HighPass,
            );
        }
        if let Some(cutoff) = self.settings.lowpass_hz
            && cutoff < self.sample_rate_hz as f32 / 2.0
        {
            output = frequency_filter(&output, self.sample_rate_hz, cutoff, FilterKind::LowPass);
        }
        if self.settings.preemphasis > 0.0 && output.len() > 1 {
            let original = output.clone();
            for index in 1..output.len() {
                output[index] -= self.settings.preemphasis * original[index - 1];
            }
        }
        if self.settings.method == DenoiseMethod::SpectralGate && self.settings.spectral_floor > 0.0
        {
            let local_profile;
            let profile = if let Some(profile) = &self.noise_profile {
                profile.as_slice()
            } else {
                local_profile = estimate_noise_profile(&output, self.settings.noise_percentile);
                local_profile.as_slice()
            };
            output = spectral_gate(
                &output,
                profile,
                self.settings.spectral_floor,
                self.settings.noise_reduction_strength,
            );
        }
        normalize_loudness(
            &output,
            self.settings.loudness,
            self.settings.target_dbfs,
            self.settings.max_gain_db,
        )
    }
}

#[derive(Clone, Copy)]
enum FilterKind {
    HighPass,
    LowPass,
}

fn frequency_filter(
    input: &[f32],
    sample_rate_hz: u32,
    cutoff_hz: f32,
    kind: FilterKind,
) -> Vec<f32> {
    if input.len() < 2 || cutoff_hz <= 0.0 {
        return input.to_vec();
    }
    let mut planner = FftPlanner::<f32>::new();
    let forward = planner.plan_fft_forward(input.len());
    let inverse = planner.plan_fft_inverse(input.len());
    let mut spectrum: Vec<_> = input
        .iter()
        .map(|sample| Complex::new(*sample, 0.0))
        .collect();
    forward.process(&mut spectrum);
    for (index, bin) in spectrum.iter_mut().enumerate() {
        let folded_index = index.min(input.len() - index);
        let frequency = folded_index as f32 * sample_rate_hz as f32 / input.len() as f32;
        let safe_frequency = frequency.max(1e-6);
        let gain = match kind {
            FilterKind::HighPass => 1.0 / (1.0 + (cutoff_hz / safe_frequency).powi(2)),
            FilterKind::LowPass => 1.0 / (1.0 + (safe_frequency / cutoff_hz).powi(4)),
        };
        *bin *= gain;
    }
    inverse.process(&mut spectrum);
    let scale = 1.0 / input.len() as f32;
    spectrum.into_iter().map(|value| value.re * scale).collect()
}

fn estimate_noise_profile(samples: &[f32], percentile: f32) -> Vec<f32> {
    let frame_count = (samples.len() / FFT_SIZE).max(1);
    let window = (samples.len() >= FFT_SIZE).then(hann_symmetric_window);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);
    let mut magnitudes: Vec<Vec<f32>> = (0..=FFT_SIZE / 2)
        .map(|_| Vec::with_capacity(frame_count))
        .collect();
    for frame_index in 0..frame_count {
        let start = frame_index * FFT_SIZE;
        let mut frame = vec![Complex::new(0.0, 0.0); FFT_SIZE];
        for index in 0..FFT_SIZE {
            let sample = samples.get(start + index).copied().unwrap_or(0.0);
            frame[index].re = sample * window.as_ref().map_or(1.0, |values| values[index]);
        }
        fft.process(&mut frame);
        for (bin, values) in magnitudes.iter_mut().enumerate() {
            values.push(frame[bin].norm());
        }
    }
    let quantile = (percentile.clamp(0.0, 100.0) / 100.0) as f64;
    magnitudes
        .into_iter()
        .map(|mut values| {
            values.sort_by(f32::total_cmp);
            let position = quantile * (values.len().saturating_sub(1) as f64);
            let low = position.floor() as usize;
            let high = position.ceil() as usize;
            let fraction = (position - low as f64) as f32;
            values[low] + (values[high] - values[low]) * fraction
        })
        .collect()
}

fn spectral_gate(samples: &[f32], noise: &[f32], floor: f32, strength: f32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let window = hann_window();
    let padded = reflect_pad(samples, FFT_SIZE);
    let frame_count = 1 + (padded.len() - FFT_SIZE) / HOP_SIZE;
    let output_len = frame_count.saturating_sub(1) * HOP_SIZE + FFT_SIZE;
    let mut accumulated = vec![0.0_f32; output_len];
    let mut weights = vec![0.0_f32; output_len];
    let mut planner = FftPlanner::<f32>::new();
    let forward = planner.plan_fft_forward(FFT_SIZE);
    let inverse = planner.plan_fft_inverse(FFT_SIZE);
    for frame_index in 0..frame_count {
        let start = frame_index * HOP_SIZE;
        let mut frame: Vec<_> = padded[start..start + FFT_SIZE]
            .iter()
            .zip(window.iter())
            .map(|(sample, weight)| Complex::new(sample * weight, 0.0))
            .collect();
        forward.process(&mut frame);
        for (index, spectrum_bin) in frame.iter_mut().enumerate() {
            let bin = index.min(FFT_SIZE - index);
            let estimate = noise.get(bin).copied().unwrap_or(0.0);
            let threshold = (estimate * floor).max(1e-8);
            let magnitude = spectrum_bin.norm();
            let mask = ((magnitude - threshold) / (threshold + 1e-8))
                .clamp(0.0, 1.0)
                .powf(strength);
            *spectrum_bin *= mask;
        }
        inverse.process(&mut frame);
        let scale = 1.0 / FFT_SIZE as f32;
        for index in 0..FFT_SIZE {
            let weight = window[index];
            accumulated[start + index] += frame[index].re * scale * weight;
            weights[start + index] += 1.0;
        }
    }
    let pad = FFT_SIZE;
    let mut output: Vec<f32> = (0..samples.len())
        .map(|index| {
            let source_index = index + pad;
            if weights[source_index] > 0.0 {
                accumulated[source_index] / weights[source_index]
            } else {
                0.0
            }
        })
        .collect();
    let input_rms = rms(samples);
    let output_rms = rms(&output);
    if output_rms > 0.0 {
        let gain = input_rms / output_rms;
        for sample in &mut output {
            *sample = (*sample * gain).clamp(-1.0, 1.0);
        }
    }
    output
}

fn reflect_pad(samples: &[f32], padding: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(samples.len() + padding * 2);
    for distance in (1..=padding).rev() {
        let index = distance.min(samples.len().saturating_sub(1));
        output.push(samples[index]);
    }
    output.extend_from_slice(samples);
    for distance in 1..=padding {
        let index = samples
            .len()
            .saturating_sub(1 + distance.min(samples.len().saturating_sub(1)));
        output.push(samples[index]);
    }
    output
}

fn hann_window() -> Vec<f32> {
    (0..FFT_SIZE)
        .map(|index| {
            let ratio = index as f32 / FFT_SIZE as f32;
            0.5 - 0.5 * (std::f32::consts::TAU * ratio).cos()
        })
        .collect()
}

fn hann_symmetric_window() -> Vec<f32> {
    (0..FFT_SIZE)
        .map(|index| {
            let ratio = index as f32 / (FFT_SIZE - 1) as f32;
            0.5 - 0.5 * (std::f32::consts::TAU * ratio).cos()
        })
        .collect()
}

fn normalize_loudness(
    samples: &[f32],
    mode: Loudness,
    target_dbfs: f32,
    max_gain_db: f32,
) -> Result<Vec<f32>, DenoiseError> {
    if samples.is_empty() || mode == Loudness::None {
        return Ok(samples.to_vec());
    }
    let peak = samples.iter().copied().map(f32::abs).fold(0.0, f32::max);
    let gain_db = if mode == Loudness::Peak {
        20.0 * (0.98 / (peak + 1e-9)).log10()
    } else {
        target_dbfs - 20.0 * (rms(samples) + 1e-9).log10()
    }
    .clamp(-max_gain_db, max_gain_db);
    let mut gain = 10.0_f32.powf(gain_db / 20.0);
    let gained_peak = peak * gain;
    if gained_peak > 0.98 {
        gain *= 0.98 / gained_peak;
    }
    Ok(samples.iter().map(|sample| sample * gain).collect())
}

fn rms(samples: &[f32]) -> f32 {
    (samples.iter().map(|sample| sample * sample).sum::<f32>() / samples.len() as f32).sqrt()
}

fn validate_samples(samples: &[f32]) -> Result<(), DenoiseError> {
    if samples.iter().any(|sample| !sample.is_finite()) {
        Err(DenoiseError::InvalidSample)
    } else {
        Ok(())
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum DenoiseError {
    #[error("denoiser sample rate must be greater than zero")]
    InvalidSampleRate,
    #[error("denoiser input contains a non-finite sample")]
    InvalidSample,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> DenoiseSettings {
        DenoiseSettings {
            enabled: true,
            method: DenoiseMethod::SpectralGate,
            highpass_hz: 65.0,
            lowpass_hz: None,
            preemphasis: 0.0,
            spectral_floor: 0.06,
            noise_percentile: 15.0,
            noise_sample_seconds: 1.5,
            loudness: Loudness::Rms,
            target_dbfs: -20.0,
            max_gain_db: 18.0,
            noise_reduction_strength: 0.8,
            denoise_only_speech: true,
        }
    }

    #[test]
    fn keeps_length_finite_output_and_bounded_peak() {
        let source: Vec<f32> = (0..16_000)
            .map(|index| {
                let t = index as f32 / 16_000.0;
                0.08 * (std::f32::consts::TAU * 190.0 * t).sin()
                    + 0.03 * (std::f32::consts::TAU * 47.0 * t).sin()
            })
            .collect();
        let mut processor = AudioDenoiser::new(settings(), 16_000).expect("valid processor");
        processor.prime(&source[..4_000]).expect("noise profile");
        let output = processor.process(&source).expect("audio processes");

        assert_eq!(output.len(), source.len());
        assert!(output.iter().all(|sample| sample.is_finite()));
        assert!(output.iter().copied().map(f32::abs).fold(0.0, f32::max) <= 0.981);
        assert!(rms(&output) > 0.0);
    }

    #[test]
    fn disabled_or_none_method_is_a_bitwise_noop() {
        let source = vec![0.1, -0.2, 0.3];
        let mut config = settings();
        config.method = DenoiseMethod::None;
        let processor = AudioDenoiser::new(config, 16_000).expect("valid processor");
        assert_eq!(processor.process(&source).expect("no-op"), source);
    }

    #[test]
    fn highpass_reduces_low_frequency_rumble_relative_to_speech_band() {
        let source: Vec<f32> = (0..16_000)
            .map(|index| {
                let t = index as f32 / 16_000.0;
                0.1 * (std::f32::consts::TAU * 47.0 * t).sin()
                    + 0.1 * (std::f32::consts::TAU * 190.0 * t).sin()
            })
            .collect();
        let mut config = settings();
        config.loudness = Loudness::None;
        let processor = AudioDenoiser::new(config, 16_000).expect("valid processor");
        let output = processor.process(&source).expect("audio processes");
        let before_ratio = tone_amplitude(&source, 47.0) / tone_amplitude(&source, 190.0);
        let after_ratio = tone_amplitude(&output, 47.0) / tone_amplitude(&output, 190.0);

        assert!(
            after_ratio < before_ratio * 0.7,
            "{before_ratio} -> {after_ratio}"
        );
    }

    fn tone_amplitude(samples: &[f32], frequency: f32) -> f32 {
        let (mut sine, mut cosine) = (0.0, 0.0);
        for (index, sample) in samples.iter().copied().enumerate() {
            let phase = std::f32::consts::TAU * frequency * index as f32 / 16_000.0;
            sine += sample * phase.sin();
            cosine += sample * phase.cos();
        }
        2.0 * sine.hypot(cosine) / samples.len() as f32
    }
}
