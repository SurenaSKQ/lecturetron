//! Container-based streaming audio decode into the canonical ASR format.

use std::fs::File;
use std::path::Path;

use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::audio::well_known::CODEC_ID_OPUS;
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::common::Tier;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia_opus::OpusDecoder;

use crate::{AudioError, OUTPUT_RATE, downmix, emit_resampled, flush_block};
use lecturetron_inference::AudioBlock;

/// Streams a supported audio container into bounded mono 16 kHz blocks.
///
/// Supported formats are selected by the enabled Symphonia codecs: WAV, AIFF,
/// CAF, FLAC, Ogg/Vorbis/Opus, MP3, AAC/MP4, ALAC, PCM, and ADPCM.
pub fn stream_audio(
    path: impl AsRef<Path>,
    block_seconds: u32,
    mut consume: impl FnMut(AudioBlock) -> Result<(), String>,
) -> Result<u64, AudioError> {
    if block_seconds == 0 {
        return Err(AudioError::InvalidBlockDuration);
    }
    let path = path.as_ref();
    let file = File::open(path).map_err(|error| AudioError::Decode(error.to_string()))?;
    let media = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(extension) = path.extension().and_then(std::ffi::OsStr::to_str) {
        hint.with_extension(extension);
    }
    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            media,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|error| AudioError::Decode(error.to_string()))?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or(AudioError::InvalidFormat)?;
    let track_id = track.id;
    let codec_params = track
        .codec_params
        .as_ref()
        .and_then(|params| params.audio())
        .ok_or(AudioError::InvalidFormat)?;
    let is_opus = codec_params.codec == CODEC_ID_OPUS;
    let mut codecs = CodecRegistry::new();
    symphonia::default::register_enabled_codecs(&mut codecs);
    codecs.register_audio_decoder_at_tier::<OpusDecoder>(Tier::Fallback);
    let mut decoder = codecs
        .make_audio_decoder(codec_params, &AudioDecoderOptions::default())
        .map_err(|error| AudioError::Decode(error.to_string()))?;

    let block_capacity = usize::try_from(block_seconds)
        .ok()
        .and_then(|seconds| seconds.checked_mul(OUTPUT_RATE as usize))
        .ok_or(AudioError::InvalidBlockDuration)?;
    let mut output = Vec::with_capacity(block_capacity);
    let mut prior = None;
    let mut input_rate = None;
    let mut frame_index = 0_u64;
    let mut next_output_index = 0_u64;
    let mut block_index = 0_u64;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(SymphoniaError::IoError(error))
                if is_opus
                    && error.kind() == std::io::ErrorKind::UnexpectedEof
                    && frame_index > 0 =>
            {
                // Some otherwise decodable Ogg/Opus messages omit a clean final
                // page. Keep the packets already decoded instead of discarding
                // the entire recording.
                break;
            }
            Err(error) => {
                return Err(AudioError::Decode(format!("reading audio packet: {error}")));
            }
        };
        if packet.track_id != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(error) => {
                return Err(AudioError::Decode(format!(
                    "decoding audio packet: {error}"
                )));
            }
        };
        let sample_rate = decoded.spec().rate();
        let channels = decoded.spec().channels().count();
        if sample_rate == 0 || channels == 0 {
            return Err(AudioError::InvalidFormat);
        }
        if input_rate.is_some_and(|rate| rate != sample_rate) {
            return Err(AudioError::Decode(
                "sample rate changed within one audio track".to_owned(),
            ));
        }
        input_rate = Some(sample_rate);
        let mut samples = vec![0.0; decoded.samples_interleaved()];
        decoded.copy_to_slice_interleaved(&mut samples);
        for frame in samples.chunks_exact(channels) {
            let current = downmix(frame)?;
            emit_resampled(
                current,
                sample_rate,
                &mut prior,
                &mut frame_index,
                &mut next_output_index,
                &mut output,
                block_capacity,
                block_seconds,
                &mut block_index,
                &mut consume,
            )?;
        }
    }

    if let (Some(last_sample), Some(sample_rate)) = (prior, input_rate)
        && (next_output_index as f64) * f64::from(sample_rate) / f64::from(OUTPUT_RATE)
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

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    #[test]
    fn decodes_wav_containers_into_bounded_canonical_blocks() {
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
        writer.finalize().expect("WAV finalized");

        let blocks = RefCell::new(Vec::new());
        let sample_count = stream_audio(&path, 1, |block| {
            blocks.borrow_mut().push(block);
            Ok(())
        })
        .expect("audio stream");
        let blocks = blocks.into_inner();

        assert_eq!(sample_count, 32_000);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].sample_rate_hz, 16_000);
        assert_eq!(blocks[0].samples.len(), 16_000);
        assert_eq!(blocks[1].start_seconds, 1.0);
        assert!((blocks[0].samples[0] - 0.25).abs() < 0.001);
    }

    #[test]
    fn decodes_flac_mp3_and_aac_containers_in_bounded_blocks() {
        let fixture_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        for name in ["tone.flac", "tone.mp3", "tone.m4a"] {
            let path = fixture_dir.join(name);
            let blocks = RefCell::new(Vec::new());
            let sample_count = stream_audio(&path, 1, |block| {
                blocks.borrow_mut().push(block);
                Ok(())
            })
            .unwrap_or_else(|error| panic!("{name} decodes: {error}"));
            let blocks = blocks.into_inner();

            assert!(
                (15_000..=17_000).contains(&sample_count),
                "{name} yielded {sample_count} canonical samples"
            );
            assert!(blocks.iter().all(|block| block.samples.len() <= 16_000));
            assert!(
                blocks
                    .iter()
                    .flat_map(|block| &block.samples)
                    .all(|sample| sample.is_finite())
            );
        }
    }

    #[test]
    fn decodes_ogg_opus_containers_into_bounded_blocks() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tone.ogg.fixture");
        let blocks = RefCell::new(Vec::new());
        let sample_count = stream_audio(&path, 1, |block| {
            blocks.borrow_mut().push(block);
            Ok(())
        })
        .expect("Opus audio stream");
        let blocks = blocks.into_inner();

        assert!(
            (15_000..=17_000).contains(&sample_count),
            "Opus yielded {sample_count} canonical samples"
        );
        assert!(blocks.iter().all(|block| block.samples.len() <= 16_000));
        assert!(
            blocks
                .iter()
                .flat_map(|block| &block.samples)
                .all(|sample| sample.is_finite())
        );
    }
}
