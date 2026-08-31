"""Speech/silence detection, behind one interface.

The segmenter asks one question of every chunk -- "is this speech?" -- and the
whole pipeline hangs off the answer: when a segment opens, when it closes, when
a turn ends, and how long the service waits before it will believe a pause is
real.

Two implementations:

``energy``
    RMS against a threshold, with hysteresis. Free, no dependencies, and works
    well on clean input. Its weakness is that ``energy_threshold`` is a magic
    number tied to a particular microphone, gain and room: too low and fans and
    door slams open segments, too high and quiet word onsets are clipped.
``silero``
    The Silero VAD, a small trained model. Costs ~1 ms per chunk and removes the
    per-environment tuning, because it classifies speech rather than loudness.

Why this matters beyond robustness
----------------------------------
``segment_silence`` -- how long a pause must last before a segment closes -- is
the largest single term in the latency a speaker feels. It is set to 0.3-0.5 s
not because a decision needs that long, but because **energy is a noisy signal**
and you need that much of it to be confident a gap is a real pause rather than a
breath or the closure of a plosive. A detector that is confident sooner permits
a shorter wait, so the VAD choice and the latency floor are the same question.

Hysteresis, in both
-------------------
Speech is entered at the threshold and left at a lower one. Without it a single
dipped chunk mid-word reads as a pause and splits the segment -- exactly the
mid-word boundary the pause-segmented design exists to avoid.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

#: Silero is fixed at 512 samples (32 ms) per call at 16 kHz -- not a tunable.
#: Pipeline chunks are 80-160 ms, so the adapter buffers and consumes whole
#: frames, carrying the remainder to the next chunk.
SILERO_FRAME = 512
#: ...but the tensor handed to the graph is 576, because the model expects the
#: last 64 samples of the *previous* frame prepended as context. Feeding it a
#: bare 512 does not fail -- it returns a probability near zero for everything,
#: including obvious speech, which reads as "the VAD does not work" rather than
#: "the input is malformed". Measured while getting this wrong: 0.003 on speech
#: at RMS 0.087.
SILERO_CONTEXT = 64
SILERO_SAMPLE_RATE = 16000


@runtime_checkable
class SpeechDetector(Protocol):
    """Per-chunk speech/silence classification."""

    def reset(self) -> None:
        """Forget any state. Called between turns."""

    def update(self, chunk: np.ndarray) -> tuple[bool, float]:
        """Return ``(is_speech, score)``.

        ``score`` is whatever the detector measures -- RMS for energy, speech
        probability for Silero -- and is for diagnostics only. Nothing in the
        pipeline branches on it, so the two are interchangeable.
        """


class EnergyDetector:
    """RMS against a threshold, with hysteresis.

    The original detector, unchanged: every measurement in
    ``PROJECT_REPORT.md`` was taken with it, and it stays the default so those
    figures keep meaning what they say.
    """

    name = "energy"

    def __init__(self, threshold: float = 0.005, sample_rate: int = 16000) -> None:
        self.threshold = threshold
        self.release = threshold * 0.5
        self.sample_rate = sample_rate
        self._in_speech = False

    def reset(self) -> None:
        self._in_speech = False

    def update(self, chunk: np.ndarray) -> tuple[bool, float]:
        if chunk.size == 0:
            return False, 0.0
        rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
        if self._in_speech:
            self._in_speech = rms >= self.release
        else:
            self._in_speech = rms >= self.threshold
        return self._in_speech, rms


class SileroDetector:
    """Silero VAD v5 over ONNX Runtime. No torch.

    Two things the energy detector does not have to deal with:

    * **A fixed frame size, plus context.** The model takes exactly 512 new
      samples, prepended with the last 64 of the previous frame -- 576 in all.
      A pipeline chunk is 1280 or 2560, neither a multiple, so samples are
      buffered and the remainder carried forward. A chunk yielding no complete
      frame leaves the decision unchanged rather than inventing one.
    * **Recurrent state.** The model carries an LSTM state between frames, which
      is what lets it tell a pause inside speech from silence between turns.
      ``reset()`` clears it, along with the context.

    The per-chunk decision is the **maximum** probability over that chunk's
    frames: speech anywhere in an 80 ms window makes the window speech, which
    matches how the energy detector behaves and keeps a soft word onset from
    being averaged away.
    """

    name = "silero"

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        threshold: float = 0.5,
        sample_rate: int = SILERO_SAMPLE_RATE,
        providers: Any = ("CPUExecutionProvider",),
    ) -> None:
        if sample_rate != SILERO_SAMPLE_RATE:
            raise ValueError(
                f"Silero here is wired for {SILERO_SAMPLE_RATE} Hz, got {sample_rate}"
            )
        import onnxruntime as ort

        path = Path(model_path) if model_path else default_silero_model()
        if path is None or not Path(path).exists():
            raise FileNotFoundError(
                "Silero VAD model not found. Install it with `pip install "
                "silero-vad`, or point ASR_VAD_MODEL at a silero_vad ONNX file."
            )
        # Tiny model: pinning one thread avoids it competing with the encoder
        # for cores on every chunk, which costs more than it saves.
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=list(providers)
        )
        self.threshold = threshold
        # Silero's own convention: release at 0.7x the entry threshold.
        self.release = threshold * 0.7
        self._sr = np.array(sample_rate, dtype=np.int64)
        self._residual = np.zeros(0, dtype=np.float32)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, SILERO_CONTEXT), dtype=np.float32)
        self._in_speech = False
        self._last_probability = 0.0
        logger.info("Silero VAD ready: %s (threshold %.2f)", path, threshold)

    def reset(self) -> None:
        self._residual = np.zeros(0, dtype=np.float32)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, SILERO_CONTEXT), dtype=np.float32)
        self._in_speech = False
        self._last_probability = 0.0

    def update(self, chunk: np.ndarray) -> tuple[bool, float]:
        if chunk.size:
            self._residual = np.concatenate(
                [self._residual, np.asarray(chunk, dtype=np.float32)]
            )

        probability = None
        while self._residual.size >= SILERO_FRAME:
            frame = self._residual[:SILERO_FRAME].reshape(1, SILERO_FRAME)
            self._residual = self._residual[SILERO_FRAME:]
            # 64 samples of the previous frame, then this one.
            windowed = np.concatenate([self._context, frame], axis=1)
            output, self._state = self._session.run(
                None,
                {"input": windowed, "state": self._state, "sr": self._sr},
            )
            self._context = windowed[:, -SILERO_CONTEXT:]
            value = float(output[0][0])
            probability = value if probability is None else max(probability, value)

        if probability is None:
            # Not enough audio for a frame yet: hold the previous decision
            # rather than guess, so a short chunk cannot close a segment.
            return self._in_speech, self._last_probability

        self._last_probability = probability
        if self._in_speech:
            self._in_speech = probability >= self.release
        else:
            self._in_speech = probability >= self.threshold
        return self._in_speech, probability


def default_silero_model() -> Optional[Path]:
    """The ONNX file shipped with the ``silero-vad`` package, if installed."""
    try:
        import silero_vad
    except ImportError:
        return None
    data = Path(silero_vad.__file__).parent / "data"
    for name in ("silero_vad_16k_op15.onnx", "silero_vad.onnx"):
        candidate = data / name
        if candidate.exists():
            return candidate
    return None


def build_detector(settings: Any, sample_rate: int = 16000) -> SpeechDetector:
    """Construct the detector named by ``settings.detector``.

    Falls back to energy with a loud warning rather than refusing to start: a
    missing VAD model should degrade the service, not prevent it from serving.
    """
    kind = (getattr(settings, "detector", "energy") or "energy").lower()

    if kind == "energy":
        return EnergyDetector(
            threshold=settings.energy_threshold, sample_rate=sample_rate
        )

    if kind == "silero":
        try:
            return SileroDetector(
                model_path=getattr(settings, "vad_model_path", "") or None,
                threshold=getattr(settings, "vad_threshold", 0.5),
                sample_rate=sample_rate,
            )
        except Exception as exc:
            logger.warning(
                "Silero VAD unavailable (%s); falling back to the energy "
                "detector. Segment boundaries will depend on "
                "energy_threshold=%.4f, which is specific to this microphone "
                "and room.", exc, settings.energy_threshold,
            )
            return EnergyDetector(
                threshold=settings.energy_threshold, sample_rate=sample_rate
            )

    raise ValueError(f"unknown detector {kind!r}; expected 'energy' or 'silero'")
