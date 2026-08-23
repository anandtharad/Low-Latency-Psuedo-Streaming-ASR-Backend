"""The seam between "cut the audio into spans" and "turn a span into text".

The segmenter -- trailing-silence tracking, forced cuts, leading-silence trim,
partial rate limiting -- is model-agnostic. Only three things in it ever cared
what kind of acoustic model was underneath, and all three are here now.

Why this exists
---------------
The pipeline previously reached straight for CTC logits: ``_decode`` returned a
``(1, T, V)`` matrix and the call sites ran ``argmax`` or a beam over it. That
is a CTC-shaped contract. A transducer has no such matrix -- it has an encoder
output, a prediction network and a joint, and decoding is a sequential loop --
so anything built on "logits are the universal currency" cannot accept one.

The contract here is text, not logits. What produces the text is the
implementation's business.

Partial vs authoritative
------------------------
Two methods rather than one flag, because the distinction is real and a hybrid
model exploits it directly. A partial is provisional, replaced wholesale on the
next chunk, and is emitted many times per segment -- measured at ~96% of all
compute in this pipeline, so it is the path that decides capacity. The
authoritative decode happens once per segment and is what the transcript is
built from.

For a CTC model both run the same forward pass and differ only in the decoder
(greedy vs beam+LM). For a hybrid RNNT-CTC checkpoint they need not share
anything: the cheap CTC head can serve partials while the transducer produces
the authoritative text, which is the whole reason for splitting them here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional, Protocol, runtime_checkable

import numpy as np

from streaming_asr.decoding.beam_ctc_lm import FinalDecoder
from streaming_asr.decoding.greedy_ctc import GreedyCTCDecoder

#: ``(audio,) -> (logits, preprocess_time, inference_time)``. The CTC-specific
#: forward pass, which each pipeline supplies because the two runtimes reach
#: the model differently (torchaudio features vs an ONNX mel frontend).
DecodeLogits = Callable[[np.ndarray], "tuple[np.ndarray, float, float]"]


@dataclass
class Recognition:
    """One span turned into text, with the timings the metrics need.

    The three timings are kept separate rather than summed because they are
    reported separately and diagnose different things: ``preprocess_time``
    tracks the frontend, ``inference_time`` the model, ``decode_time`` the
    decoder. A beam search shows up in the third and nowhere else, which is how
    ``PROJECT_REPORT.md`` 6.7 could price the beam against greedy at all.
    """

    text: str
    decoder: str = "greedy"
    used_lm: bool = False
    preprocess_time: float = 0.0
    inference_time: float = 0.0
    decode_time: float = 0.0


@runtime_checkable
class Recognizer(Protocol):
    """Turns a span of audio into text. The only model-aware object here.

    A Protocol rather than a base class: an implementation should not have to
    inherit anything, and a transducer recogniser shares no state with the CTC
    one.
    """

    def recognize_partial(self, audio: np.ndarray) -> Recognition:
        """Provisional text for the open segment. Called many times per segment."""

    def recognize_authoritative(self, audio: np.ndarray) -> Recognition:
        """Final text for a closed segment. Called once per segment."""


class CTCRecognizer:
    """CTC: one forward pass, then greedy or beam depending on the caller.

    Holds no model of its own -- the forward pass arrives as ``decode_logits``
    and the decoders are passed in already built, so a server constructs them
    once and every session shares them. ``final_decoder`` is a callable rather
    than an instance to preserve the existing laziness: building it can mean
    reading a multi-gigabyte KenLM binary, and a pipeline configured for greedy
    decoding must never pay that.
    """

    def __init__(
        self,
        decode_logits: DecodeLogits,
        greedy: GreedyCTCDecoder,
        final_decoder: Optional[Callable[[], FinalDecoder]] = None,
        use_final_beam: Callable[[], bool] = lambda: False,
    ) -> None:
        self._decode_logits = decode_logits
        self._greedy = greedy
        self._final_decoder = final_decoder
        # A predicate, not a bool: the pipelines read config.final_beam_decode
        # at call time and at least one test flips it on a live pipeline.
        # Capturing it at construction would silently change that.
        self._use_final_beam = use_final_beam

    def recognize_partial(self, audio: np.ndarray) -> Recognition:
        logits, preprocess_time, inference_time = self._decode_logits(audio)
        started = time.perf_counter()
        text = self._greedy.decode_text(logits)
        return Recognition(
            text=text,
            decoder="greedy",
            used_lm=False,
            preprocess_time=preprocess_time,
            inference_time=inference_time,
            decode_time=time.perf_counter() - started,
        )

    def recognize_authoritative(self, audio: np.ndarray) -> Recognition:
        logits, preprocess_time, inference_time = self._decode_logits(audio)
        started = time.perf_counter()

        if self._use_final_beam() and self._final_decoder is not None:
            result = self._final_decoder().decode(logits)
            text, decoder, used_lm = result.text, result.backend, result.used_lm
        else:
            text, decoder, used_lm = self._greedy.decode_text(logits), "greedy", False

        return Recognition(
            text=text,
            decoder=decoder,
            used_lm=used_lm,
            preprocess_time=preprocess_time,
            inference_time=inference_time,
            decode_time=time.perf_counter() - started,
        )
