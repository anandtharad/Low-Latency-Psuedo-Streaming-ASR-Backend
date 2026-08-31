"""A hybrid transducer-CTC recogniser for the pause-segmented pipeline.

Implements ``streaming_asr.recognition.Recognizer``, so it drops into the
existing segmenter with no changes to it -- the trailing-silence tracking,
forced cuts, leading-silence trim and partial rate limiting all carry over
unmodified, along with the measurements behind them.

The split this class exists to exploit
--------------------------------------
Partials are provisional, replaced wholesale on the next chunk, and emitted
many times per segment -- ~96% of all compute (``PROJECT_REPORT.md`` 6.3). The
authoritative decode happens once per segment and is what the transcript is
built from.

A hybrid checkpoint lets those use different heads:

* **partials** run the auxiliary CTC head -- one matmul over the encoder output
  and an argmax, no sequential loop;
* **segments** run greedy TDT, which is what the model is actually good at.

Both share an encoder forward, so the partial costs a matmul on work that had
to happen anyway. On a pure transducer the partial would pay a joint call per
frame instead, which is the cost that made transducer partials look unaffordable
in the first place.

Set ``partials_use_ctc=False`` to run TDT on both, which is the honest
comparison to measure that claim against rather than assume it.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from streaming_asr.decoding.greedy_ctc import GreedyCTCDecoder
from streaming_asr.recognition import Recognition
from streaming_asr.types import tokens_to_text
from streaming_asr_transducer.engine import TransducerEngine
from streaming_asr_transducer.greedy_tdt import TDTGreedyDecoder

logger = logging.getLogger(__name__)


class TDTRecognizer:
    """Greedy TDT for segments, the CTC head for partials.

    Args:
        engine: The three loaded graphs.
        frontend: Callable ``(audio (1, N)) -> (features (1, mels, T), lengths)``.
            ``streaming_asr_lite.frontend.OnnxMelFrontend`` satisfies this, and
            **must be exported at the model's mel count** -- 128 for SraVaani.
            A mismatch degrades accuracy silently, with no error anywhere.
        vocabulary: Token strings, blank last. Length must equal the CTC head's
            output width.
        blank_id: Defaults to the last index, matching NeMo's convention.
    """

    def __init__(
        self,
        engine: TransducerEngine,
        frontend,
        vocabulary: Sequence[str],
        blank_id: Optional[int] = None,
        durations: Sequence[int] = (0, 1, 2, 3, 4),
        max_symbols_per_step: int = 10,
        partials_use_ctc: bool = True,
    ) -> None:
        self.engine = engine
        self.frontend = frontend
        self.vocabulary = list(vocabulary)
        self.blank_id = blank_id if blank_id is not None else len(self.vocabulary) - 1
        # The token scores are vocab + blank wide, so the real vocabulary is one
        # shorter than the file. SraVaani: 5001 lines, blank 5000, vocab 5000.
        self.vocab_size = self.blank_id

        self._tdt = TDTGreedyDecoder(
            blank_id=self.blank_id,
            durations=durations,
            max_symbols_per_step=max_symbols_per_step,
        )
        self._greedy_ctc = GreedyCTCDecoder(
            vocabulary=self.vocabulary, blank_id=self.blank_id
        )
        self._check_frontend_matches_encoder()
        self.partials_use_ctc = partials_use_ctc and engine.ctc is not None
        if partials_use_ctc and engine.ctc is None:
            logger.warning(
                "partials_use_ctc was requested but this engine has no CTC head; "
                "partials will run the transducer, which costs a joint call per "
                "encoder frame"
            )

    def _check_frontend_matches_encoder(self) -> None:
        """Refuse an 80-mel frontend on a 128-mel model.

        This is the check that was missing. A mel-count or framing mismatch
        produces plausible features and no error -- the model simply answers
        badly, and on a checkpoint covering 65 languages it answers badly *in
        another language*, which reads as a model problem rather than a
        configuration one. It cost most of a day.

        The encoder declares its expected feature count in its own input shape,
        and the frontend knows what it emits, so this one is free to verify.
        """
        expected = None
        for tensor in self.engine.encoder.get_inputs():
            if len(tensor.shape) == 3 and isinstance(tensor.shape[1], int):
                expected = tensor.shape[1]
                break
        produced = getattr(self.frontend, "n_mels", None)
        if expected is None or produced is None:
            return
        if expected != produced:
            raise ValueError(
                f"frontend produces {produced} mel bands but the encoder expects "
                f"{expected}. Re-export it with "
                f"`--features {expected}`. Left alone this raises nothing and "
                f"silently degrades recognition."
            )
        logger.info("frontend matches encoder: %d mel bands", produced)

    # ---- Recognizer -----------------------------------------------------

    def recognize_partial(self, audio: np.ndarray) -> Recognition:
        if not self.partials_use_ctc:
            return self._recognize_tdt(audio, decoder="tdt-partial")

        features, preprocess_time, encoded = self._encode(audio)
        started = time.perf_counter()
        logprobs = self.engine.ctc_logprobs(encoded.outputs)
        # The head returns the padded width; trim to what the encoder called
        # real, or the tail of every short segment decodes as silence.
        text = self._greedy_ctc.decode_text(logprobs[:, : encoded.length, :])
        return Recognition(
            text=text,
            decoder="ctc-aux",
            used_lm=False,
            preprocess_time=preprocess_time,
            inference_time=encoded.inference_time,
            decode_time=time.perf_counter() - started,
        )

    def recognize_authoritative(self, audio: np.ndarray) -> Recognition:
        return self._recognize_tdt(audio, decoder="tdt")

    # ---- internals ------------------------------------------------------

    def _encode(self, audio: np.ndarray):
        started = time.perf_counter()
        features, lengths = self.frontend(audio.reshape(1, -1))
        preprocess_time = time.perf_counter() - started
        encoded = self.engine.encode(features, int(lengths[0]))
        return features, preprocess_time, encoded

    def _recognize_tdt(self, audio: np.ndarray, decoder: str) -> Recognition:
        features, preprocess_time, encoded = self._encode(audio)

        started = time.perf_counter()
        steps = self.engine.steps_for(encoded.outputs, self.vocab_size)
        hypothesis = self._tdt.decode(steps, encoded.length)
        text = tokens_to_text([self.vocabulary[i] for i in hypothesis.token_ids])

        if hypothesis.forced_advances:
            logger.debug(
                "%s: %d forced advance(s) over %d frames, %d joint calls",
                decoder, hypothesis.forced_advances, encoded.length,
                hypothesis.joint_calls,
            )
        return Recognition(
            text=text,
            decoder=decoder,
            used_lm=False,
            preprocess_time=preprocess_time,
            inference_time=encoded.inference_time,
            decode_time=time.perf_counter() - started,
        )


def build_sravaani_recognizer(
    onnx_dir: str | Path,
    vocabulary: Sequence[str],
    providers: str | Sequence[str] = "auto",
    frontend_path: str | Path = "fixtures/frontend_128.onnx",
    partials_use_ctc: bool = True,
    **kwargs,
) -> TDTRecognizer:
    """Wire up the standard SraVaani export directory.

    Expects ``encoder-sravaani.onnx``, ``decoder_joint-sravaani.onnx`` and
    ``ctc-sravaani.onnx``.
    """
    from streaming_asr_lite.frontend import OnnxMelFrontend

    directory = Path(onnx_dir)
    engine = TransducerEngine(
        encoder_path=directory / "encoder-sravaani.onnx",
        decoder_joint_path=directory / "decoder_joint-sravaani.onnx",
        ctc_path=directory / "ctc-sravaani.onnx",
        providers=providers,
    )
    frontend = OnnxMelFrontend(
        frontend_path, providers=engine.active_providers, hop_duration=0.01
    )
    return TDTRecognizer(
        engine=engine,
        frontend=frontend,
        vocabulary=vocabulary,
        partials_use_ctc=partials_use_ctc,
        **kwargs,
    )
