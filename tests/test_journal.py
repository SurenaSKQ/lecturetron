"""The run journal has to report the chunks a run did, even when it stops."""

from pathlib import Path

import pytest

from lecturetron.backends.base import ASRBackend, BackendCapabilities, TranscribeResult
from lecturetron.pipeline.project import Project, SourceEntry
from lecturetron.pipeline.runner import PipelineRunner
from lecturetron.types import JobState, Segment, Word


class _InterruptAfterOne(ASRBackend):
    """A backend that answers once and then interrupts the run."""

    family = "fake"
    model_id = "fake"

    capabilities = BackendCapabilities(
        word_timestamps=True,
        long_form=True,
        languages=("fa",),
        persian="strong",
    )

    def __init__(self, settings) -> None:
        super().__init__(settings)
        self.calls = 0

    def _load(self) -> object:
        return {}

    def _transcribe(self, request: object) -> TranscribeResult:
        self.calls += 1
        if self.calls > 1:
            raise KeyboardInterrupt
        words = [Word(start=0.0, end=1.0, word="سلام")]
        segment = Segment(id="s1", start=0.0, end=1.0, text="سلام", words=words)
        return TranscribeResult(
            segments=[segment],
            model_id="fake",
            device="cpu",
            language="fa",
        )


def test_an_interrupted_run_reports_the_chunks_it_did(
    tmp_path: Path, wav_factory, settings
) -> None:
    """M2 of the 2026-10-06 audit: the run journal said nothing was done.

    The counter was filled in after the transcription loop, so a run that
    stopped in the middle reported zero chunks. The journal is what the
    status command reads, and a journal that says nothing was done hides
    the resumability the run has.
    """
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    audio = wav_factory(seconds=8.0)
    project = Project.create(tmp_path / "demo", name="demo")
    import shutil

    shutil.copy2(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(
            path=str(project.audio_dir / audio.name),
            original_name=audio.name,
            duration=8.0,
            size_bytes=audio.stat().st_size,
            copied=True,
        )
    )
    project.save()

    settings.denoise.enabled = False
    settings.denoise.method = "none"
    settings.chunking.target_seconds = 4.0
    settings.chunking.max_seconds = 6.0
    settings.chunking.min_seconds = 2.0

    backend = _InterruptAfterOne(settings)
    runner = PipelineRunner(project, settings, backend=backend)

    with pytest.raises(KeyboardInterrupt):
        runner.run()

    record = project.runs[-1]
    assert record.chunks_done == 1, record
    assert record.state is JobState.INTERRUPTED, record
