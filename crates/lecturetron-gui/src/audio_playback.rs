use rodio::{Decoder, DeviceSinkBuilder, Player};
use std::fs::File;
use std::path::PathBuf;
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
                let decoder = match Decoder::try_from(file) {
                    Ok(decoder) => decoder,
                    Err(error) => {
                        if let Ok(mut shared_error) = worker_error.lock() {
                            *shared_error = Some(format!("Could not decode audio source: {error}"));
                        }
                        worker_playing.store(false, Ordering::Release);
                        return;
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
                    {
                        if let Err(error) = player.try_seek(start)
                            && let Ok(mut shared_error) = worker_error.lock()
                        {
                            *shared_error = Some(format!("Could not loop audio range: {error}"));
                            loop_range = None;
                        }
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

impl Drop for AudioPlayback {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Stop);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
