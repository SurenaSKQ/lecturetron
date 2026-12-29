use hound::{SampleFormat, WavSpec, WavWriter};
use rodio::{Decoder, DeviceSinkBuilder, Player};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

enum Command {
    Play,
    Pause,
    Seek(Duration),
    Speed(f32),
    LoopRange(Option<(Duration, Duration)>),
    Stop,
}

pub struct AudioPlayback {
    commands: mpsc::Sender<Command>,
    position: Arc<AtomicU64>,
    playing: Arc<AtomicBool>,
    finished: Arc<AtomicBool>,
    error: Arc<Mutex<Option<String>>>,
    worker: Option<JoinHandle<()>>,
}

impl AudioPlayback {
    pub fn start(path: PathBuf, start_seconds: f64, speed: f32) -> Self {
        let (commands, receiver) = mpsc::channel();
        let position = Arc::new(AtomicU64::new(start_seconds.max(0.0).to_bits()));
        let playing = Arc::new(AtomicBool::new(true));
        let finished = Arc::new(AtomicBool::new(false));
        let error = Arc::new(Mutex::new(None));
        let worker_position = Arc::clone(&position);
        let worker_playing = Arc::clone(&playing);
        let worker_finished = Arc::clone(&finished);
        let worker_error = Arc::clone(&error);
        let worker = thread::Builder::new()
            .name("lecturetron-audio-playback".to_owned())
            .spawn(move || {
                let stream = match DeviceSinkBuilder::open_default_sink() {
                    Ok(stream) => stream,
                    Err(error) => {
                        if let Ok(mut shared_error) = worker_error.lock() {
                            *shared_error = Some(format!("Could not open audio output: {error}"));
                        }
                        worker_playing.store(false, Ordering::Release);
                        return;
                    }
                };
                let player = Player::connect_new(stream.mixer());
                let file = match File::open(&path) {
                    Ok(file) => file,
                    Err(error) => {
                        if let Ok(mut shared_error) = worker_error.lock() {
                            *shared_error = Some(format!("Could not open audio source: {error}"));
                        }
                        worker_playing.store(false, Ordering::Release);
                        return;
                    }
                };
                let mut temporary_wav = None;
                let decoder = match Decoder::try_from(file) {
                    Ok(decoder) => decoder,
                    Err(original_error) => {
                        let temporary_wav_path = match decode_to_temporary_wav(&path) {
                            Ok(temporary_wav) => temporary_wav,
                            Err(fallback_error) => {
                                if let Ok(mut shared_error) = worker_error.lock() {
                                    *shared_error = Some(format!(
                                        "Could not decode audio source: {original_error}; fallback failed: {fallback_error}"
                                    ));
                                }
                                worker_playing.store(false, Ordering::Release);
                                return;
                            }
                        };
                        let fallback_file = match File::open(&temporary_wav_path) {
                            Ok(file) => file,
                            Err(error) => {
                                if let Ok(mut shared_error) = worker_error.lock() {
                                    *shared_error = Some(format!(
                                        "Could not open decoded audio source: {error}"
                                    ));
                                }
                                worker_playing.store(false, Ordering::Release);
                                return;
                            }
                        };
                        let fallback_decoder = match Decoder::try_from(fallback_file) {
                            Ok(decoder) => decoder,
                            Err(error) => {
                                if let Ok(mut shared_error) = worker_error.lock() {
                                    *shared_error = Some(format!(
                                        "Could not read decoded audio source: {error}"
                                    ));
                                }
                                worker_playing.store(false, Ordering::Release);
                                return;
                            }
                        };
                        temporary_wav = Some(temporary_wav_path);
                        fallback_decoder
                    }
                };
                player.append(decoder);
                player.set_speed(speed.clamp(0.5, 2.0));
                if start_seconds > 0.0
                    && let Err(error) = player.try_seek(Duration::from_secs_f64(start_seconds))
                    && let Ok(mut shared_error) = worker_error.lock()
                {
                    *shared_error = Some(format!("Could not seek audio source: {error}"));
                }
                player.play();
                let mut loop_range = None;
                loop {
                    match receiver.recv_timeout(Duration::from_millis(40)) {
                        Ok(Command::Play) => {
                            player.play();
                            worker_playing.store(true, Ordering::Release);
                        }
                        Ok(Command::Pause) => {
                            player.pause();
                            worker_playing.store(false, Ordering::Release);
                        }
                        Ok(Command::Seek(position)) => {
                            if let Err(error) = player.try_seek(position)
                                && let Ok(mut shared_error) = worker_error.lock()
                            {
                                *shared_error = Some(format!("Could not seek audio: {error}"));
                            }
                        }
                        Ok(Command::Speed(speed)) => player.set_speed(speed.clamp(0.5, 2.0)),
                        Ok(Command::LoopRange(range)) => loop_range = range,
                        Ok(Command::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                    }
                    let current_position = player.get_pos();
                    if worker_playing.load(Ordering::Acquire)
                        && let Some((start, end)) = loop_range
                        && current_position >= end
                        && let Err(error) = player.try_seek(start)
                        && let Ok(mut shared_error) = worker_error.lock()
                    {
                        *shared_error = Some(format!("Could not loop audio range: {error}"));
                        loop_range = None;
                    }
                    worker_position
                        .store(player.get_pos().as_secs_f64().to_bits(), Ordering::Release);
                    if player.empty() {
                        worker_playing.store(false, Ordering::Release);
                        worker_finished.store(true, Ordering::Release);
                        break;
                    }
                }
                worker_playing.store(false, Ordering::Release);
                drop(player);
                drop(stream);
                drop(temporary_wav);
            })
            .ok();
        if worker.is_none()
            && let Ok(mut shared_error) = error.lock()
        {
            *shared_error = Some("Could not start the audio playback worker.".to_owned());
        }
        Self {
            commands,
            position,
            playing,
            finished,
            error,
            worker,
        }
    }

    pub fn is_playing(&self) -> bool {
        self.playing.load(Ordering::Acquire)
    }

    pub fn position_seconds(&self) -> f64 {
        f64::from_bits(self.position.load(Ordering::Acquire))
    }

    pub fn is_finished(&self) -> bool {
        self.finished.load(Ordering::Acquire)
    }

    pub fn error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|error| error.clone())
    }

    pub fn play(&self) {
        let _ = self.commands.send(Command::Play);
    }

    pub fn pause(&self) {
        let _ = self.commands.send(Command::Pause);
    }

    pub fn seek(&self, seconds: f64) {
        let _ = self
            .commands
            .send(Command::Seek(Duration::from_secs_f64(seconds.max(0.0))));
    }

    pub fn set_speed(&self, speed: f32) {
        let _ = self.commands.send(Command::Speed(speed));
    }

    pub fn set_loop_range(&self, range: Option<(f64, f64)>) {
        let range = range.and_then(|(start, end)| {
            (start.is_finite() && end.is_finite() && end > start).then(|| {
                (
                    Duration::from_secs_f64(start.max(0.0)),
                    Duration::from_secs_f64(end.max(0.0)),
                )
            })
        });
        let _ = self.commands.send(Command::LoopRange(range));
    }
}

fn decode_to_temporary_wav(path: &Path) -> Result<tempfile::TempPath, String> {
    let temporary_wav = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .map_err(|error| format!("could not create temporary WAV: {error}"))?
        .into_temp_path();
    let spec = WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(&temporary_wav, spec)
        .map_err(|error| format!("could not create temporary WAV writer: {error}"))?;
    let sample_count = lecturetron_audio::stream_audio(path, 30, |block| {
        for sample in block.samples {
            writer
                .write_sample(sample)
                .map_err(|error| error.to_string())?;
        }
        Ok(())
    })
    .map_err(|error| format!("could not decode source: {error}"))?;
    if sample_count == 0 {
        return Err("audio source contained no samples".to_owned());
    }
    writer
        .finalize()
        .map_err(|error| format!("could not finalize temporary WAV: {error}"))?;
    Ok(temporary_wav)
}

impl Drop for AudioPlayback {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Stop);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::decode_to_temporary_wav;
    use rodio::{Decoder, Source};
    use std::fs::File;
    use std::path::Path;

    #[test]
    fn converts_opus_to_a_seekable_rodio_source() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../lecturetron-audio/tests/fixtures/tone.ogg.fixture");
        let direct_file = File::open(&source).expect("Opus fixture opens");
        assert!(Decoder::try_from(direct_file).is_err());
        let temporary_wav = decode_to_temporary_wav(&source).expect("Opus converts to WAV");
        let file = File::open(&temporary_wav).expect("temporary WAV opens");
        let mut decoder = Decoder::try_from(file).expect("Rodio opens converted WAV");

        assert!(
            decoder
                .total_duration()
                .is_some_and(|duration| duration.as_secs_f64() >= 0.9)
        );
        decoder
            .try_seek(std::time::Duration::from_millis(500))
            .expect("converted source supports transcript seeking");
    }
}
