//! Deterministic conversion from VAD regions to bounded model audio spans.

use lecturetron_config::ChunkingSettings;
use thiserror::Error;

use crate::SpeechRegion;

/// One independently transcribed span, including its speech core and context.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlannedChunk {
    pub ordinal: u32,
    pub core_start_seconds: f64,
    pub core_end_seconds: f64,
    pub audio_start_seconds: f64,
    pub audio_end_seconds: f64,
}

/// Stable ordered plan for one source and effective chunking configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkPlan {
    pub chunks: Vec<PlannedChunk>,
    pub speech_ratio: f64,
}

/// Packs nearby voiced regions, optionally preserves large silence, and applies
/// bounded context around each core. `window_seconds` is the adapter's actual
/// per-call limit and may be lower than the configured maximum.
pub fn plan_chunks(
    regions: &[SpeechRegion],
    total_duration: f64,
    settings: &ChunkingSettings,
    window_seconds: f64,
) -> Result<ChunkPlan, ChunkPlanError> {
    validate_settings(settings, total_duration, window_seconds)?;
    let context = settings.context_before_seconds + settings.context_after_seconds;
    let audio_limit = settings.max_seconds.min(window_seconds);
    let core_limit = (audio_limit - context).max(1.0);
    let target = settings.target_seconds.min(core_limit);
    let usable = normalize_regions(regions, total_duration);
    let speech_duration = usable
        .iter()
        .map(|region| region.end_seconds - region.start_seconds)
        .sum::<f64>();
    let cores = if usable.is_empty() {
        uniform_cores(total_duration, target)
    } else {
        build_cores(&usable, total_duration, settings, target, core_limit)
    };
    let cores = preserve_large_silence(cores, settings, target, core_limit);
    if cores.is_empty() {
        return Err(ChunkPlanError::EmptyPlan);
    }

    let mut chunks = Vec::with_capacity(cores.len());
    for (index, (core_start, core_end)) in cores.into_iter().enumerate() {
        let mut audio_start = (core_start - settings.context_before_seconds).max(0.0);
        let mut audio_end = (core_end + settings.context_after_seconds).min(total_duration);
        if audio_end - audio_start > audio_limit {
            let overflow = audio_end - audio_start - audio_limit;
            let before_room = core_start - audio_start;
            let trim_before = overflow.min(before_room);
            audio_start += trim_before;
            let remaining = overflow - trim_before;
            audio_end = (audio_end - remaining).max(core_end);
        }
        let ordinal = u32::try_from(index).map_err(|_| ChunkPlanError::TooManyChunks)?;
        chunks.push(PlannedChunk {
            ordinal,
            core_start_seconds: core_start,
            core_end_seconds: core_end,
            audio_start_seconds: audio_start,
            audio_end_seconds: audio_end,
        });
    }
    Ok(ChunkPlan {
        chunks,
        speech_ratio: (speech_duration / total_duration).clamp(0.0, 1.0),
    })
}

fn validate_settings(
    settings: &ChunkingSettings,
    total_duration: f64,
    window_seconds: f64,
) -> Result<(), ChunkPlanError> {
    if !total_duration.is_finite() || total_duration <= 0.0 {
        return Err(ChunkPlanError::InvalidDuration);
    }
    if !window_seconds.is_finite() || window_seconds <= 0.0 {
        return Err(ChunkPlanError::InvalidWindow);
    }
    if !settings.target_seconds.is_finite()
        || !settings.min_seconds.is_finite()
        || !settings.max_seconds.is_finite()
        || !settings.context_before_seconds.is_finite()
        || !settings.context_after_seconds.is_finite()
        || !settings.max_gap_seconds.is_finite()
        || settings.target_seconds <= 0.0
        || settings.min_seconds <= 0.0
        || settings.max_seconds <= 0.0
        || settings.max_gap_seconds <= 0.0
        || settings.context_before_seconds < 0.0
        || settings.context_after_seconds < 0.0
        || settings.min_seconds > settings.target_seconds
        || settings.max_seconds < settings.target_seconds
        || settings.context_before_seconds + settings.context_after_seconds
            >= settings.max_seconds.min(window_seconds)
    {
        return Err(ChunkPlanError::InvalidSettings);
    }
    Ok(())
}

fn normalize_regions(regions: &[SpeechRegion], duration: f64) -> Vec<SpeechRegion> {
    let mut sorted: Vec<_> = regions
        .iter()
        .filter_map(|region| {
            if !region.start_seconds.is_finite() || !region.end_seconds.is_finite() {
                return None;
            }
            let start = region.start_seconds.clamp(0.0, duration);
            let end = region.end_seconds.clamp(start, duration);
            (end - start > 0.05).then_some(SpeechRegion {
                start_seconds: start,
                end_seconds: end,
            })
        })
        .collect();
    sorted.sort_by(|left, right| left.start_seconds.total_cmp(&right.start_seconds));
    let mut merged: Vec<SpeechRegion> = Vec::with_capacity(sorted.len());
    for region in sorted {
        if let Some(previous) = merged.last_mut()
            && region.start_seconds <= previous.end_seconds
        {
            previous.end_seconds = previous.end_seconds.max(region.end_seconds);
        } else {
            merged.push(region);
        }
    }
    merged
}

fn uniform_cores(duration: f64, step: f64) -> Vec<(f64, f64)> {
    let mut cores = Vec::new();
    let mut start = 0.0;
    while start < duration {
        let end = (start + step).min(duration);
        cores.push((start, end));
        start = end;
    }
    cores
}

fn build_cores(
    regions: &[SpeechRegion],
    duration: f64,
    settings: &ChunkingSettings,
    target: f64,
    core_limit: f64,
) -> Vec<(f64, f64)> {
    let mut cores = Vec::new();
    let mut current: Option<(f64, f64)> = None;
    for region in regions {
        let mut start = region.start_seconds;
        while start < region.end_seconds {
            let end = (start + core_limit).min(region.end_seconds);
            if let Some((current_start, current_end)) = current {
                let gap = (start - current_end).max(0.0);
                let combined_end = end;
                let joined_span = combined_end - current_start;
                let can_join = settings.align_to_silence
                    && gap <= settings.max_gap_seconds
                    && joined_span <= core_limit;
                if can_join {
                    current = Some((current_start, combined_end));
                } else {
                    cores.push((current_start, current_end));
                    current = Some((start, end));
                }
            } else {
                current = Some((start, end));
            }
            if let Some((current_start, current_end)) = current
                && current_end - current_start >= target
            {
                cores.push((current_start, current_end));
                current = None;
            }
            start = end;
        }
    }
    if let Some(core) = current {
        cores.push(core);
    }
    merge_short_cores(cores, settings.min_seconds, core_limit)
        .into_iter()
        .map(|(start, end)| (start.max(0.0), end.min(duration)))
        .collect()
}

fn preserve_large_silence(
    speech_cores: Vec<(f64, f64)>,
    settings: &ChunkingSettings,
    target: f64,
    limit: f64,
) -> Vec<(f64, f64)> {
    if !settings.keep_silence_chunks || speech_cores.len() < 2 {
        return speech_cores;
    }
    let mut output = Vec::new();
    for (index, core) in speech_cores.iter().copied().enumerate() {
        if let Some(previous) = index.checked_sub(1).and_then(|i| speech_cores.get(i)) {
            let gap = core.0 - previous.1;
            if gap > settings.max_gap_seconds {
                let mut start = previous.1;
                while start < core.0 {
                    let end = (start + target.min(limit)).min(core.0);
                    output.push((start, end));
                    start = end;
                }
            }
        }
        output.push(core);
    }
    output
}

fn merge_short_cores(cores: Vec<(f64, f64)>, minimum: f64, limit: f64) -> Vec<(f64, f64)> {
    if cores.len() < 2 {
        return cores;
    }
    let mut output: Vec<(f64, f64)> = Vec::new();
    let mut index = 0;
    while index < cores.len() {
        let current = cores[index];
        if current.1 - current.0 >= minimum {
            output.push(current);
            index += 1;
            continue;
        }
        if let Some(previous) = output.last_mut()
            && current.1 - previous.0 <= limit
        {
            previous.1 = current.1;
            index += 1;
            continue;
        }
        if let Some(next) = cores.get(index + 1).copied()
            && next.1 - current.0 <= limit
        {
            output.push((current.0, next.1));
            index += 2;
            continue;
        }
        output.push(current);
        index += 1;
    }
    output
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ChunkPlanError {
    #[error("audio duration must be finite and greater than zero")]
    InvalidDuration,
    #[error("adapter window must be finite and greater than zero")]
    InvalidWindow,
    #[error("chunk planning settings are invalid or exceed the adapter window")]
    InvalidSettings,
    #[error("chunk planner produced no chunks")]
    EmptyPlan,
    #[error("chunk count exceeds the supported ordinal range")]
    TooManyChunks,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> ChunkingSettings {
        ChunkingSettings {
            target_seconds: 10.0,
            min_seconds: 3.0,
            max_seconds: 20.0,
            context_before_seconds: 1.0,
            context_after_seconds: 1.0,
            max_gap_seconds: 4.0,
            align_to_silence: true,
            keep_silence_chunks: false,
            parallel_chunks: 1,
            vad_backend: lecturetron_config::VadBackend::Energy,
            vad_threshold: 0.5,
            vad_energy_floor_db: -45.0,
            vad_energy_relative_db: 8.0,
            vad_min_speech_ms: 250,
            vad_min_silence_ms: 300,
            vad_speech_pad_ms: 200,
        }
    }

    fn region(start_seconds: f64, end_seconds: f64) -> SpeechRegion {
        SpeechRegion {
            start_seconds,
            end_seconds,
        }
    }

    #[test]
    fn packs_close_regions_but_splits_at_long_silence() {
        let plan = plan_chunks(
            &[region(2.0, 6.0), region(8.0, 12.0), region(30.0, 34.0)],
            40.0,
            &settings(),
            20.0,
        )
        .expect("plan builds");
        assert_eq!(plan.chunks.len(), 2);
        assert_eq!(
            (
                plan.chunks[0].core_start_seconds,
                plan.chunks[0].core_end_seconds
            ),
            (2.0, 12.0)
        );
        assert_eq!(
            (
                plan.chunks[1].core_start_seconds,
                plan.chunks[1].core_end_seconds
            ),
            (30.0, 34.0)
        );
    }

    #[test]
    fn preserves_large_silence_when_enabled_and_respects_audio_window() {
        let mut config = settings();
        config.target_seconds = 8.0;
        config.max_seconds = 12.0;
        config.min_seconds = 2.0;
        config.keep_silence_chunks = true;
        config.context_before_seconds = 1.0;
        config.context_after_seconds = 1.0;
        let plan = plan_chunks(&[region(2.0, 5.0), region(20.0, 23.0)], 25.0, &config, 12.0)
            .expect("plan builds");
        assert!(plan.chunks.len() >= 3);
        assert!(
            plan.chunks
                .iter()
                .all(|chunk| chunk.audio_end_seconds - chunk.audio_start_seconds <= 12.0)
        );
        assert!(
            plan.chunks
                .iter()
                .any(|chunk| chunk.core_start_seconds == 5.0 && chunk.core_end_seconds == 13.0)
        );
    }

    #[test]
    fn minimum_length_merges_short_cores_when_the_window_allows_it() {
        let mut config = settings();
        config.align_to_silence = false;
        config.min_seconds = 5.0;
        let plan = plan_chunks(&[region(1.0, 3.0), region(5.0, 7.0)], 10.0, &config, 20.0)
            .expect("plan builds");
        assert_eq!(plan.chunks.len(), 1);
        assert_eq!(
            plan.chunks[0].core_end_seconds - plan.chunks[0].core_start_seconds,
            6.0
        );
    }

    #[test]
    fn empty_vad_falls_back_to_uniform_chunks_and_obeys_adapter_limit() {
        let mut config = settings();
        config.target_seconds = 10.0;
        config.max_seconds = 20.0;
        config.context_before_seconds = 1.0;
        config.context_after_seconds = 1.0;
        let plan = plan_chunks(&[], 27.0, &config, 12.0).expect("plan builds");
        assert_eq!(plan.chunks.len(), 3);
        assert!(
            plan.chunks
                .iter()
                .all(|chunk| chunk.audio_end_seconds - chunk.audio_start_seconds <= 12.0)
        );
    }

    #[test]
    fn planner_uses_the_effective_target_from_a_named_profile() {
        let mut effective = lecturetron_config::EffectiveConfig::default();
        lecturetron_config::apply_profile(&mut effective, "fast").expect("profile applies");
        let plan = plan_chunks(&[region(0.0, 45.0)], 45.0, &effective.chunking, 30.0)
            .expect("profile-driven plan builds");

        assert_eq!(effective.chunking.target_seconds, 20.0);
        assert_eq!(plan.chunks.len(), 2);
        assert_eq!(plan.chunks[0].core_end_seconds, 26.0);
        assert!(
            plan.chunks
                .iter()
                .all(|chunk| { chunk.audio_end_seconds - chunk.audio_start_seconds <= 30.0 })
        );
    }
}
