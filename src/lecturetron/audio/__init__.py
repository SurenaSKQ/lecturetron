"""Audio package."""

from __future__ import annotations

from lecturetron.audio.io import AudioStore, decode_to_wav, load_audio, probe, read_slice, write_wav
from lecturetron.audio.plan import ChunkPlanner, plan_chunks
from lecturetron.audio.vad import SpeechRegion, VADResult, detect_speech, energy_profile

__all__ = [
    "AudioStore",
    "ChunkPlanner",
    "SpeechRegion",
    "VADResult",
    "decode_to_wav",
    "detect_speech",
    "energy_profile",
    "load_audio",
    "plan_chunks",
    "probe",
    "read_slice",
    "write_wav",
]
