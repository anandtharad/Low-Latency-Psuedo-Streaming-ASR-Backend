"""ONNX sessions for a hybrid transducer-CTC export.

NeMo exports such a model as three graphs, and the split is not the textbook
one:

``encoder``
    ``(audio_signal (B, mels, T), length) -> (outputs (B, D, T'), encoded_lengths)``.
    Note the output is **channels-first**: frame ``t`` is ``out[:, :, t]``, not
    ``out[t]``.
``decoder_joint``
    The prediction network **and** the joint in one graph, so there is no
    separate predict call to make. Takes one encoder frame, the last emitted
    token and the LSTM state; returns scores and the new state.
``ctc``
    The auxiliary head. Takes the same encoder output and returns
    ``(B, T', V+1)`` log-probabilities, with the log-softmax already applied.

That last one is why a hybrid checkpoint is worth having here. Partials are
~96% of this pipeline's compute (``PROJECT_REPORT.md`` 6.3), and the CTC head
turns them into one extra matmul on an encoder pass the transducer needed
anyway -- instead of a sequential joint loop per update.

Outputs are resolved **by name**. The export publishes ``outputs``,
``prednet_lengths``, ``output_states_1`` and ``output_states_2``; indexing by
position works until an export reorders them, and then it silently feeds
lengths in as hidden state.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from streaming_asr_lite.execution import ensure_cuda_libraries, resolve_intra_op_threads

logger = logging.getLogger(__name__)


@dataclass
class EncoderResult:
    """One encoder forward pass."""

    #: (B, D, T') -- channels-first, as the export emits it.
    outputs: np.ndarray
    #: Valid frames. The tensor behind it is padded; decoding into the padding
    #: invents tokens for silence that was never spoken.
    length: int
    inference_time: float


class TransducerEngine:
    """Loads the three graphs once and runs them on demand."""

    def __init__(
        self,
        encoder_path: str | Path,
        decoder_joint_path: str | Path,
        ctc_path: Optional[str | Path] = None,
        providers: str | Sequence[str] = "auto",
        intra_op_threads: int = 0,
        max_concurrent_streams: int = 1,
    ) -> None:
        ensure_cuda_libraries()
        import onnxruntime as ort

        self._ort = ort
        resolved = self._resolve_providers(providers)
        threads, reason = resolve_intra_op_threads(
            intra_op_threads, resolved, max_concurrent_streams
        )
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads > 0:
            options.intra_op_num_threads = threads
            logger.info("intra_op_threads=%d (%s)", threads, reason)

        def load(path: str | Path, what: str):
            started = time.perf_counter()
            session = ort.InferenceSession(
                str(path), sess_options=options, providers=resolved
            )
            logger.info("loaded %s in %.1fs", what, time.perf_counter() - started)
            return session

        self.encoder = load(encoder_path, "encoder")
        self.decoder_joint = load(decoder_joint_path, "decoder_joint")
        self.ctc = load(ctc_path, "ctc head") if ctc_path else None

        self.active_providers = list(self.encoder.get_providers())

        # The state width is a property of the prediction network, not
        # something to hardcode: read it off the graph so a different
        # checkpoint does not need a code change.
        state = next(
            t for t in self.decoder_joint.get_inputs() if t.name == "input_states_1"
        )
        self.state_dim = int(state.shape[-1])
        self._encoder_input = self.encoder.get_inputs()[0].name
        self._ctc_input = self.ctc.get_inputs()[0].name if self.ctc else None
        logger.info(
            "transducer engine ready: providers=%s, prednet state %d, ctc head %s",
            self.active_providers, self.state_dim, "yes" if self.ctc else "no",
        )

    def _resolve_providers(self, providers: str | Sequence[str]) -> list[str]:
        available = self._ort.get_available_providers()
        if isinstance(providers, str) and providers == "auto":
            return (["CUDAExecutionProvider", "CPUExecutionProvider"]
                    if "CUDAExecutionProvider" in available
                    else ["CPUExecutionProvider"])
        if isinstance(providers, str):
            return [providers]
        return list(providers)

    # ---- forward passes -------------------------------------------------

    def encode(self, features: np.ndarray, length: int) -> EncoderResult:
        """Run the encoder over one span of mel features ``(B, mels, T)``."""
        started = time.perf_counter()
        outputs, encoded_lengths = self.encoder.run(
            None,
            {
                self._encoder_input: np.ascontiguousarray(features, dtype=np.float32),
                "length": np.array([length], dtype=np.int64),
            },
        )
        return EncoderResult(
            outputs=outputs,
            length=int(encoded_lengths[0]),
            inference_time=time.perf_counter() - started,
        )

    def ctc_logprobs(self, encoder_out: np.ndarray) -> np.ndarray:
        """Auxiliary CTC head: ``(B, T', V+1)`` log-probabilities."""
        if self.ctc is None:
            raise RuntimeError(
                "this engine was built without a CTC head; pass ctc_path to use "
                "the cheap path for partials"
            )
        return self.ctc.run(None, {self._ctc_input: encoder_out})[0]

    def steps_for(self, encoder_out: np.ndarray, vocab_size: int) -> "JointSteps":
        """A :class:`~streaming_asr_transducer.greedy_tdt.TransducerSteps` bound
        to one encoder output."""
        return JointSteps(self.decoder_joint, encoder_out, self.state_dim, vocab_size)


class JointSteps:
    """The decoder_joint graph, driven one step at a time.

    Bound to a single encoder output because it owns the frame extraction --
    the export is channels-first and the greedy loop should not have to know.
    """

    def __init__(
        self, session: Any, encoder_out: np.ndarray, state_dim: int, vocab_size: int
    ) -> None:
        self._session = session
        self._encoder_out = encoder_out
        self._state_dim = state_dim
        self._vocab_size = vocab_size
        self._batch = encoder_out.shape[0]

    def initial_state(self) -> tuple[np.ndarray, np.ndarray]:
        zeros = np.zeros((1, self._batch, self._state_dim), dtype=np.float32)
        return zeros, zeros.copy()

    def step(
        self, frame_index: int, last_token: int, state: tuple[np.ndarray, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
        hidden, cell = state
        outputs = self._session.run(
            None,
            {
                # (B, D, 1). Channels-first, so the frame is the last axis.
                "encoder_outputs": self._encoder_out[:, :, frame_index : frame_index + 1],
                "targets": np.array([[last_token]], dtype=np.int32),
                "target_length": np.array([1], dtype=np.int32),
                "input_states_1": hidden,
                "input_states_2": cell,
            },
        )
        named = {o.name: value for o, value in zip(self._session.get_outputs(), outputs)}
        scores = named["outputs"][0, 0, 0]
        # Tokens and durations arrive concatenated -- vocab + 1 blank, then the
        # durations. Split here because only this object knows the widths its
        # export used. SraVaani: 5006 = 5001 + 5.
        token_scores = scores[: self._vocab_size + 1]
        duration_scores = scores[self._vocab_size + 1 :]
        new_state = (named["output_states_1"], named["output_states_2"])
        return token_scores, duration_scores, new_state
