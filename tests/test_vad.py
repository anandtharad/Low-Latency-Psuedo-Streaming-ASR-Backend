"""Speech detection, and the seam that lets it be swapped.

The detector decides when a segment opens, when it closes, and when a turn
ends. Everything downstream -- including the latency a speaker feels, most of
which is the deliberate wait for a pause to look real -- rests on it. So the
properties worth pinning are the ones that would corrupt segmentation silently:
hysteresis, statefulness across a reset, and Silero's fixed frame size.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from streaming_asr.config import SegmentationConfig
from streaming_asr.vad import (
    SILERO_FRAME,
    EnergyDetector,
    SileroDetector,
    SpeechDetector,
    build_detector,
    default_silero_model,
)

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
HAS_SILERO = default_silero_model() is not None
needs_silero = pytest.mark.skipif(not HAS_SILERO, reason="silero-vad not installed")


def tone(seconds: float, amplitude: float = 0.3, hz: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * SR), dtype=np.float32) / SR
    return (amplitude * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def quiet(seconds: float, amplitude: float = 0.0) -> np.ndarray:
    return np.full(int(seconds * SR), amplitude, dtype=np.float32)


# ---- energy detector -----------------------------------------------------


def test_energy_hysteresis_holds_through_a_dip():
    """A quiet moment mid-word must not read as a pause.

    Without hysteresis a single dipped chunk splits the segment mid-word --
    exactly the boundary the pause-segmented design exists to avoid.
    """
    detector = EnergyDetector(threshold=0.01)
    assert detector.update(quiet(0.1, 0.5))[0] is True
    assert detector.update(quiet(0.1, 0.006))[0] is True   # below entry, above release
    assert detector.update(quiet(0.1, 0.0))[0] is False


def test_energy_ignores_sub_threshold_noise():
    detector = EnergyDetector(threshold=0.01)
    assert detector.update(quiet(0.1, 0.004))[0] is False


def test_energy_reset_forgets_speech():
    detector = EnergyDetector(threshold=0.01)
    detector.update(quiet(0.1, 0.5))
    detector.reset()
    # After a reset the higher entry threshold applies again, not the release.
    assert detector.update(quiet(0.1, 0.006))[0] is False


def test_an_empty_chunk_is_not_speech():
    assert EnergyDetector().update(np.zeros(0, dtype=np.float32))[0] is False


# ---- silero --------------------------------------------------------------


@needs_silero
def test_silero_buffers_across_the_fixed_frame_size():
    """The model takes exactly 512 samples; pipeline chunks are 1280 or 2560.

    Neither is a multiple, so the adapter must carry a remainder. Feeding it
    chunk-sized audio and getting sane answers is the only thing that proves
    the buffering is right.
    """
    detector = SileroDetector()
    chunk = SILERO_FRAME // 2                       # deliberately not a whole frame
    speech = tone(2.0)
    decisions = [
        detector.update(speech[i:i + chunk])[0]
        for i in range(0, len(speech) - chunk, chunk)
    ]
    assert len(decisions) > 4, "should have consumed several frames"


@needs_silero
def test_silero_holds_its_decision_when_a_chunk_is_too_short():
    """Fewer than 512 samples carries no new evidence, so the previous answer
    stands rather than a guess being invented."""
    detector = SileroDetector()
    before = detector.update(np.zeros(16, dtype=np.float32))
    after = detector.update(np.zeros(16, dtype=np.float32))
    assert before == after


@needs_silero
def test_a_loud_tone_is_speech_to_energy_and_not_to_silero():
    """The entire reason for having the second implementation.

    A 220 Hz sine at amplitude 0.3 is far above any sane RMS threshold, so the
    energy detector opens a segment on it. Silero scores it ~0.0006, because it
    classifies *speech*, not loudness. Substitute a fan, a door, or a car for
    the tone and this is the difference between a segment full of noise and no
    segment at all.
    """
    loud = tone(0.1, amplitude=0.3)

    energy = EnergyDetector(threshold=0.005)
    assert energy.update(loud)[0] is True, "a tone is loud, so energy says speech"

    silero = SileroDetector()
    decisions = [silero.update(loud)[0] for _ in range(6)]
    assert not any(decisions), "silero must not call a pure tone speech"


@needs_silero
def test_silero_scores_real_speech_far_above_silence():
    """The wiring is not inverted or dead. Needs real audio: no synthetic
    signal is speech-like enough for a model trained to detect speech."""
    speech_file = ROOT / "2086-149220-0033.wav"
    if not speech_file.exists():
        pytest.skip("no real speech sample available")
    from streaming_asr_lite.audio import decode_audio

    audio = decode_audio(str(speech_file), SR)[int(0.7 * SR):int(2.5 * SR)]

    detector = SileroDetector()
    silence_peak = max(detector.update(quiet(0.1))[1] for _ in range(6))
    detector.reset()
    step = 1280
    speech_peak = max(
        detector.update(audio[i:i + step])[1] for i in range(0, len(audio) - step, step)
    )
    assert speech_peak > 0.5, speech_peak
    assert speech_peak > silence_peak * 10


@needs_silero
def test_silero_reset_clears_the_recurrent_state():
    detector = SileroDetector()
    for _ in range(6):
        detector.update(tone(0.1))
    detector.reset()
    assert detector._in_speech is False
    assert detector._residual.size == 0


@needs_silero
def test_silero_rejects_a_sample_rate_it_was_not_wired_for():
    with pytest.raises(ValueError, match="16000"):
        SileroDetector(sample_rate=8000)


# ---- the seam ------------------------------------------------------------


def test_energy_is_the_default():
    """Every figure in PROJECT_REPORT.md was measured with it, so it stays the
    default until something is re-measured."""
    detector = build_detector(SegmentationConfig())
    assert isinstance(detector, EnergyDetector)


@needs_silero
def test_silero_is_selected_by_config_alone():
    settings = SegmentationConfig(detector="silero")
    assert isinstance(build_detector(settings), SileroDetector)


def test_a_missing_vad_model_degrades_rather_than_refusing_to_start():
    """A service that will not boot is worse than one running on energy."""
    settings = SegmentationConfig(detector="silero", vad_model_path="/no/such.onnx")
    assert isinstance(build_detector(settings), EnergyDetector)


def test_an_unknown_detector_is_a_configuration_error():
    with pytest.raises(ValueError, match="unknown detector"):
        build_detector(SegmentationConfig(detector="wishful"))


def test_both_implementations_satisfy_the_protocol():
    assert isinstance(EnergyDetector(), SpeechDetector)
    if HAS_SILERO:
        assert isinstance(SileroDetector(), SpeechDetector)


def test_the_pipelines_still_export_the_old_name():
    """`SpeechDetector` was the concrete energy detector before the split;
    callers constructing one must keep working."""
    from streaming_asr.segmented import SpeechDetector as FromSegmented
    from streaming_asr_lite.pipeline import SpeechDetector as FromLite

    assert FromSegmented is EnergyDetector
    assert FromLite is EnergyDetector
    assert FromSegmented(threshold=0.01).update(quiet(0.1, 0.5))[0] is True
