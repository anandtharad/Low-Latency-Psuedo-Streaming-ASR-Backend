"""Diagnostic recording of what the model saw.

Exists because of a specific failure: the frontend framed every STFT window
16 ms late, which decoded Hindi as fluent English. The transcript, the metrics
and the logs were all consistent with a working system giving a poor answer.
What was missing was the audio *as the model received it* alongside the
configuration that produced the features.

So the properties worth pinning are: it captures the exact array handed to the
model, it records the settings that change what a transcript means, and it
never breaks the stream it is observing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from streaming_asr.recognition import Recognition
from streaming_asr.recording import RecordingRecognizer, recording_context


class FakeRecognizer:
    """Returns fixed text and remembers what it was handed."""

    def __init__(self) -> None:
        self.seen: list[int] = []

    def recognize_partial(self, audio):
        self.seen.append(len(audio))
        return Recognition(text="partial", decoder="fake", inference_time=0.01)

    def recognize_authoritative(self, audio):
        self.seen.append(len(audio))
        return Recognition(text="final", decoder="fake-tdt", used_lm=True,
                           preprocess_time=0.1, inference_time=0.2, decode_time=0.3)


def _audio(seconds: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * 16000), dtype=np.float32) / 16000
    return (0.4 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


# ---- what gets written ---------------------------------------------------


def test_an_authoritative_span_is_recorded(tmp_path):
    inner = FakeRecognizer()
    rec = RecordingRecognizer(inner, tmp_path)
    assert rec.recognize_authoritative(_audio()).text == "final"

    wavs = list(rec.directory.glob("*.wav"))
    assert len(wavs) == 1
    meta = json.loads((rec.directory / (wavs[0].stem + ".json")).read_text(encoding="utf-8"))
    assert meta["text"] == "final"
    assert meta["decoder"] == "fake-tdt"
    assert meta["used_lm"] is True
    assert meta["audio_seconds"] == pytest.approx(0.5, abs=0.01)
    assert meta["inference_time"] == 0.2


def test_the_recorded_audio_is_what_the_model_received(tmp_path):
    """Not what arrived on the socket -- what reached the model, after
    resampling and segmentation. That distinction is the whole point."""
    import soundfile as sf

    audio = _audio(0.25)
    rec = RecordingRecognizer(FakeRecognizer(), tmp_path)
    rec.recognize_authoritative(audio)

    written, sr = sf.read(str(next(rec.directory.glob("*.wav"))), dtype="float32")
    assert sr == 16000
    assert len(written) == len(audio)
    # PCM_16 quantisation, so exact equality is not available.
    assert np.abs(written - audio).max() < 1e-3


def test_partials_are_not_recorded_by_default(tmp_path):
    """~240 per stream at the measured rate, and provisional by construction."""
    rec = RecordingRecognizer(FakeRecognizer(), tmp_path)
    rec.recognize_partial(_audio())
    rec.recognize_partial(_audio())
    assert list(rec.directory.glob("*.wav")) == []


def test_partials_can_be_turned_on(tmp_path):
    rec = RecordingRecognizer(FakeRecognizer(), tmp_path, save_partials=True)
    rec.recognize_partial(_audio())
    rec.recognize_authoritative(_audio())
    names = sorted(p.stem for p in rec.directory.glob("*.wav"))
    assert names == ["00001_partial", "00002_authoritative"]


def test_spans_are_numbered_in_order(tmp_path):
    rec = RecordingRecognizer(FakeRecognizer(), tmp_path)
    for _ in range(3):
        rec.recognize_authoritative(_audio())
    assert sorted(p.stem for p in rec.directory.glob("*.wav")) == [
        "00001_authoritative", "00002_authoritative", "00003_authoritative",
    ]


# ---- the manifest --------------------------------------------------------


def test_the_manifest_records_the_settings_that_change_a_transcript(tmp_path):
    """center and features raise no error when wrong, are invisible in the
    text, and change what every feature frame means. A recording without them
    cannot be reproduced."""
    rec = RecordingRecognizer(
        FakeRecognizer(), tmp_path,
        context={"preprocessing": {"center": False, "features": 128}},
    )
    manifest = json.loads((rec.directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["preprocessing"]["center"] is False
    assert manifest["config"]["preprocessing"]["features"] == 128
    assert manifest["sample_rate"] == 16000
    assert "started_utc" in manifest


def test_recording_context_captures_the_frontend_geometry():
    from streaming_asr.config import StreamingASRConfig

    config = StreamingASRConfig(onnx_model_path="m.onnx", frontend_path="fe.onnx")
    config.preprocessing.center = False
    config.preprocessing.features = 128

    class Engine:
        active_providers = ["CUDAExecutionProvider"]

    class Rec:
        engine = Engine()

    ctx = recording_context(config, Rec())
    assert ctx["preprocessing"]["center"] is False
    assert ctx["preprocessing"]["features"] == 128
    assert ctx["providers"] == ["CUDAExecutionProvider"]
    assert ctx["frontend_path"] == "fe.onnx"
    assert "segmentation" in ctx


def test_each_session_gets_its_own_directory(tmp_path):
    """The pool's recogniser is shared across streams; recordings must not be."""
    a = RecordingRecognizer(FakeRecognizer(), tmp_path, session_id="a")
    b = RecordingRecognizer(FakeRecognizer(), tmp_path, session_id="b")
    a.recognize_authoritative(_audio())
    b.recognize_authoritative(_audio())
    assert a.directory != b.directory
    assert len(list(a.directory.glob("*.wav"))) == 1
    assert len(list(b.directory.glob("*.wav"))) == 1


# ---- it must never break the stream --------------------------------------


def test_a_disk_failure_does_not_break_transcription(tmp_path, monkeypatch):
    """Recording is a diagnostic. It must never be the reason a caller goes
    untranscribed."""
    rec = RecordingRecognizer(FakeRecognizer(), tmp_path)

    def explode(*args, **kwargs):
        raise OSError("disk full")

    import soundfile
    monkeypatch.setattr(soundfile, "write", explode)

    assert rec.recognize_authoritative(_audio()).text == "final"
    assert rec.recognize_authoritative(_audio()).text == "final"


def test_an_unwritable_directory_disables_recording_quietly(tmp_path):
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")
    rec = RecordingRecognizer(FakeRecognizer(), blocker)
    assert rec.recognize_authoritative(_audio()).text == "final"


def test_the_span_cap_bounds_disk_use(tmp_path):
    """A long-lived session must not be able to fill a disk."""
    rec = RecordingRecognizer(FakeRecognizer(), tmp_path, max_spans=3)
    for _ in range(6):
        assert rec.recognize_authoritative(_audio(0.05)).text == "final"
    assert len(list(rec.directory.glob("*.wav"))) == 3


def test_the_inner_recognizer_still_sees_every_span(tmp_path):
    inner = FakeRecognizer()
    rec = RecordingRecognizer(inner, tmp_path, max_spans=1)
    for _ in range(3):
        rec.recognize_authoritative(_audio(0.05))
    assert len(inner.seen) == 3, "recording must not swallow calls"
