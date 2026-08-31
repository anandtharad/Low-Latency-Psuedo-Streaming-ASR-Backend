"""Record what the model actually saw, and what it said about it.

Not a product feature -- an audio archive for a conversation belongs in the
orchestrating service, which owns session state and, in a healthcare setting,
the retention and consent obligations that come with storing PHI. This is a
diagnostic: off unless asked for, and aimed at one question.

    When a transcript is wrong, what exactly did the model decode, and under
    what configuration?

That question was unanswerable for most of a day. The frontend was framing every
STFT window 16 ms late (``PreprocessingConfig.center``), which decoded a Hindi
recording as fluent English. Every artefact we had -- the transcript, the
metrics, the logs -- was consistent with a working system giving a poor answer.
What was missing was the audio *as the model received it* alongside the
configuration that produced the features. Either alone proves nothing; together
they reproduce the decode exactly.

So each recorded span carries both, and the manifest carries the settings that
are invisible in a transcript and change its meaning completely: ``center``,
``features``, the frontend file, the providers actually loaded.

Why it wraps the recogniser
---------------------------
It decorates any :class:`~streaming_asr.recognition.Recognizer`, which means:

* it sees audio **after** resampling and segmentation -- the exact array handed
  to the model, not what arrived on the socket;
* CTC and transducer are recorded identically, with no knowledge of either;
* neither pipeline changes, so the segmentation logic keeps its single
  implementation.

Partials are off by default. There are ~240 per stream at the measured rate,
and they are provisional by construction -- worth recording when chasing
instability, not by default.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from streaming_asr.recognition import Recognition, Recognizer

logger = logging.getLogger(__name__)


class RecordingRecognizer:
    """Wraps a recogniser and writes each span it decodes to disk.

    Args:
        inner: The recogniser doing the actual work.
        directory: Root for recordings. One subdirectory per session.
        context: Configuration to record in the manifest. Anything JSON-safe;
            the settings that change what a transcript *means* belong here.
        save_partials: Record provisional decodes too. Off by default -- see
            the module docstring.
        max_spans: Stop after this many, so a long-lived session cannot fill a
            disk. A stream that hits the cap says so once in the log.
    """

    def __init__(
        self,
        inner: Recognizer,
        directory: str | Path,
        context: Optional[dict[str, Any]] = None,
        save_partials: bool = False,
        sample_rate: int = 16000,
        max_spans: int = 2000,
        session_id: Optional[str] = None,
    ) -> None:
        self.inner = inner
        self.sample_rate = sample_rate
        self.save_partials = save_partials
        self.max_spans = max_spans

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        self.session_id = session_id or f"{stamp}_{id(self):x}"
        self.directory = Path(directory) / self.session_id
        self._index = 0
        self._capped = False
        self._failed = False
        self._started = time.time()

        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._write_manifest(context or {})
        except Exception as exc:
            # Recording is a diagnostic. It must never be the reason a caller
            # fails to be transcribed.
            logger.warning("recording disabled, could not prepare %s: %s",
                           self.directory, exc)
            self._failed = True

    # ---- Recognizer -----------------------------------------------------

    def recognize_partial(self, audio: np.ndarray) -> Recognition:
        result = self.inner.recognize_partial(audio)
        if self.save_partials:
            self._save(audio, result, kind="partial")
        return result

    def recognize_authoritative(self, audio: np.ndarray) -> Recognition:
        result = self.inner.recognize_authoritative(audio)
        self._save(audio, result, kind="authoritative")
        return result

    # ---- internals ------------------------------------------------------

    def _write_manifest(self, context: dict[str, Any]) -> None:
        manifest = {
            "session_id": self.session_id,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "sample_rate": self.sample_rate,
            # The point of the whole exercise: a transcript without the
            # configuration that produced it cannot be reproduced, and the
            # settings that matter most are the ones that raise no error when
            # wrong.
            "config": context,
        }
        (self.directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8"
        )

    def _save(self, audio: np.ndarray, result: Recognition, kind: str) -> None:
        if self._failed:
            return
        if self._index >= self.max_spans:
            if not self._capped:
                logger.warning(
                    "recording stopped at %d spans in %s; raise max_spans to "
                    "keep going", self.max_spans, self.directory,
                )
                self._capped = True
            return

        self._index += 1
        stem = f"{self._index:05d}_{kind}"
        try:
            import soundfile as sf

            samples = np.asarray(audio, dtype=np.float32).reshape(-1)
            sf.write(str(self.directory / f"{stem}.wav"), samples,
                     self.sample_rate, subtype="PCM_16")
            (self.directory / f"{stem}.json").write_text(
                json.dumps({
                    "index": self._index,
                    "kind": kind,
                    "text": result.text,
                    "decoder": result.decoder,
                    "used_lm": result.used_lm,
                    "audio_seconds": round(len(samples) / self.sample_rate, 3),
                    "offset_seconds": round(time.time() - self._started, 3),
                    "preprocess_time": round(result.preprocess_time, 4),
                    "inference_time": round(result.inference_time, 4),
                    "decode_time": round(result.decode_time, 4),
                }, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("recording span %s failed, continuing: %s", stem, exc)
            self._failed = True


def recording_context(config: Any, recognizer: Any) -> dict[str, Any]:
    """The settings worth knowing when a recorded decode looks wrong.

    Deliberately includes the frontend geometry. ``center`` and ``features``
    change what every feature frame means, produce no error when mismatched,
    and are invisible in a transcript -- which is exactly the combination that
    makes a bug survive days of testing.
    """
    pre = getattr(config, "preprocessing", None)
    context: dict[str, Any] = {
        "runtime": getattr(config, "runtime", None),
        "pipeline": getattr(config, "pipeline", None),
        "frontend_path": getattr(config, "frontend_path", None),
        "onnx_model_path": getattr(config, "onnx_model_path", None) or None,
        "vocab_size": len(getattr(config, "vocabulary", []) or []),
        "blank_id": getattr(config, "resolved_blank_id", None),
        "final_beam_decode": getattr(config, "final_beam_decode", None),
    }
    if pre is not None:
        context["preprocessing"] = {
            "features": pre.features,
            "center": pre.center,
            "sample_rate": pre.sample_rate,
            "n_fft": pre.n_fft,
            "window_size": pre.window_size,
            "window_stride": pre.window_stride,
            "preemph": pre.preemph,
            "normalize": pre.normalize,
        }
    # The config carries *requested* preprocessing; the frontend file carries
    # what is actually computed. They can disagree -- ASR_FRONTEND_PATH can
    # point at an export built with different geometry -- so record both.
    frontend = getattr(recognizer, "frontend", None)
    if frontend is not None and hasattr(frontend, "n_mels"):
        context["frontend_mel_bands"] = frontend.n_mels

    engine = getattr(recognizer, "engine", None)
    if engine is not None:
        context["providers"] = list(getattr(engine, "active_providers", []))
    segmentation = getattr(config, "segmentation", None)
    if segmentation is not None:
        context["segmentation"] = {
            "detector": segmentation.detector,
            "segment_silence": segmentation.segment_silence,
            "turn_silence": segmentation.turn_silence,
            "energy_threshold": segmentation.energy_threshold,
        }
    return context
