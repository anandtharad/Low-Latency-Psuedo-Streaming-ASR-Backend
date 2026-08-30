"""Greedy decoding for a Token-and-Duration Transducer.

SraVaani-1.0's primary head is a TDT, not an RNNT. Each step predicts a token
*and* a duration drawn from a small set (``{0,1,2,3,4}`` for that checkpoint),
and the frame pointer advances by the predicted duration instead of always by
one. The model decides how much audio it has just explained.

Why that matters here
---------------------
Transducer decoding is a sequential loop with a joint-network call per step, and
this pipeline re-decodes the open segment on every partial -- measured at ~96%
of all compute (``PROJECT_REPORT.md`` 6.3). An RNNT makes at least one joint
call per encoder frame. A TDT skips, so it makes fewer. On SraVaani that
compounds with 8x subsampling: half the frames of a 4x Conformer for the same
audio, then fewer steps per frame again.

Shape of the exported model
---------------------------
The NeMo export puts the **prediction network inside ``decoder_joint``**, so
there is no separate predict call to make: one session takes the encoder frame,
the last emitted token and the LSTM state, and returns scores plus the new
state. ``TransducerSteps`` is shaped to that reality rather than to the
textbook three-module diagram.

The joint returns tokens and durations **concatenated** -- ``vocab + 1 blank``
followed by ``len(durations)`` -- and only the implementation knows those
widths, so it does the split.

Termination
-----------
A duration of 0 legitimately means "stay on this frame", which is how several
tokens are emitted for one. It is also how a degenerate model fails to
terminate, in two distinct ways:

* **blank with duration 0** would spin without ever emitting. There is nothing
  to gain by re-scoring an unchanged history at an unchanged frame, so the
  pointer moves on immediately.
* **a real token with duration 0** may legitimately repeat, but only
  ``max_symbols_per_step`` times before the pointer is forced forward.

Advancing by the predicted duration on *every* step, blank or not, is load
bearing: the duration head is not conditional on blank. Advancing only on blank
pins the decoder to one frame after each token, where a confident model
re-emits the same token until the symbol cap -- observed in practice as a token
repeated ten times at a single frame.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TransducerHypothesis:
    """One decoded span.

    ``frame_indices`` holds the encoder frame each token was emitted at, which
    is what gives a transducer timestamps. Multiplied by the frame duration
    (hop x subsampling; 80 ms on SraVaani) it yields the absolute times the rest
    of the pipeline already understands.
    """

    token_ids: list[int] = field(default_factory=list)
    frame_indices: list[int] = field(default_factory=list)
    #: Joint calls made. Reported because it is the cost that decides whether
    #: transducer partials are affordable, and it is not inferable from the
    #: token count -- blanks and zero durations both cost a call.
    joint_calls: int = 0
    #: Times a duration-0 prediction had to be overridden to guarantee
    #: progress. Non-zero is a real signal that a decode went wrong.
    forced_advances: int = 0

    def __len__(self) -> int:
        return len(self.token_ids)


class TransducerSteps(Protocol):
    """The model for one utterance, reduced to the call the loop makes.

    An implementation is bound to a single encoder output and owns its layout --
    the ONNX export produces ``(B, D, T)``, so frame extraction is its business,
    not the loop's. Splitting it this way lets the loop be verified against a
    scripted transducer with no ONNX and no checkpoint.
    """

    def initial_state(self) -> Any:
        """State for an empty history. Zeroed ``(h, c)`` for an LSTM prednet."""

    def step(
        self, frame_index: int, last_token: int, state: Any
    ) -> tuple[np.ndarray, np.ndarray, Any]:
        """Score one (frame, history) pair.

        ``last_token`` is the blank id at the start of a hypothesis, which is
        how NeMo represents an empty history (``blank_as_pad``).

        Returns ``(token_scores, duration_scores, new_state)``. The caller
        decides whether to keep the state: a blank leaves the history untouched.
        """


class TDTGreedyDecoder:
    """Greedy TDT decoding.

    Args:
        blank_id: Index of blank within the token scores. NeMo appends it, so
            it equals the vocabulary size -- 5000 for SraVaani's shared 5k.
        durations: The duration set, in the order the duration head scores them.
        max_symbols_per_step: Emissions allowed at one frame before the pointer
            is forced forward. SraVaani's config says 10.
    """

    def __init__(
        self,
        blank_id: int,
        durations: Sequence[int] = (0, 1, 2, 3, 4),
        max_symbols_per_step: int = 10,
    ) -> None:
        if not durations:
            raise ValueError("durations must not be empty")
        if any(int(d) < 0 for d in durations):
            # A negative duration would move the pointer backwards and the loop
            # would never terminate. It can only come from a malformed config,
            # where a clear error beats a hang.
            raise ValueError(f"durations must be non-negative, got {tuple(durations)}")
        if max_symbols_per_step < 1:
            raise ValueError("max_symbols_per_step must be at least 1")
        self.blank_id = blank_id
        self.durations = tuple(int(d) for d in durations)
        self.max_symbols_per_step = max_symbols_per_step

    def decode(self, steps: TransducerSteps, num_frames: int) -> TransducerHypothesis:
        """Decode ``num_frames`` encoder frames.

        ``num_frames`` is the encoder's reported length, not the padded tensor
        width -- decoding into the padding produces tokens for silence that was
        never spoken.
        """
        if num_frames < 0:
            raise ValueError(f"num_frames must not be negative, got {num_frames}")

        hypothesis = TransducerHypothesis()
        state = steps.initial_state()
        last_token = self.blank_id
        frame = 0
        symbols_at_frame = 0

        while frame < num_frames:
            token_scores, duration_scores, new_state = steps.step(
                frame, last_token, state
            )
            hypothesis.joint_calls += 1

            token = int(np.argmax(token_scores))
            duration = self.durations[int(np.argmax(duration_scores))]

            if token != self.blank_id:
                hypothesis.token_ids.append(token)
                hypothesis.frame_indices.append(frame)
                # Commit the state only on emission: a blank leaves the history
                # untouched, which is what makes the output a sequence of
                # emitted tokens rather than a frame-aligned one.
                state = new_state
                last_token = token
                symbols_at_frame += 1

            advance = duration
            if advance == 0 and (
                token == self.blank_id or symbols_at_frame >= self.max_symbols_per_step
            ):
                advance = 1
                hypothesis.forced_advances += 1

            if advance > 0:
                frame += advance
                symbols_at_frame = 0

        if hypothesis.forced_advances:
            logger.debug(
                "TDT decode overrode a duration-0 prediction %d time(s) to "
                "guarantee progress", hypothesis.forced_advances,
            )
        return hypothesis
