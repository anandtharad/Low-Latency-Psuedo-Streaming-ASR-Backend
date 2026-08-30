"""TDT greedy decoding.

Verified against a scripted transducer rather than a checkpoint. The loop's
correctness lives entirely in how it advances the frame pointer and threads
prediction state, and both are observable without a model -- so these run
anywhere in milliseconds, and stay meaningful once the real SraVaani export
lands.

The interface mirrors the actual NeMo export: the prediction network is *inside*
``decoder_joint``, so one call takes a frame, the last emitted token and the
LSTM state and returns scores plus new state. There is no separate predict step
to test.

The properties that matter most are the termination guards. A TDT can
legitimately predict duration 0 ("stay on this frame") -- that is how it emits
several tokens for one -- and it is also how a degenerate model hangs the
service, in two different ways that need two different answers.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pytest

from streaming_asr_transducer.greedy_tdt import TDTGreedyDecoder

BLANK = 3
DURATIONS = (0, 1, 2, 3, 4)
VOCAB = 4  # 0, 1, 2 are real tokens; 3 is blank


class ScriptedSteps:
    """A transducer whose every decision is dictated by a list.

    Each entry is ``(token_id, duration)``, consumed one per step; the last
    repeats forever, which is what lets a one-entry script describe a model
    that stalls indefinitely.
    """

    def __init__(self, script: Sequence[tuple[int, int]]) -> None:
        self.script = list(script)
        self.calls: list[tuple[int, int, Any]] = []

    def initial_state(self) -> Any:
        return 0

    def step(self, frame_index: int, last_token: int, state: Any):
        index = min(len(self.calls), len(self.script) - 1)
        token, duration = self.script[index]
        self.calls.append((frame_index, last_token, state))

        token_scores = np.zeros(VOCAB, dtype=np.float32)
        token_scores[token] = 1.0
        duration_scores = np.zeros(len(DURATIONS), dtype=np.float32)
        duration_scores[DURATIONS.index(duration)] = 1.0
        # State is a counter, so a test can assert it only moves on emission.
        return token_scores, duration_scores, state + 1

    @property
    def frames_visited(self) -> list[int]:
        return [c[0] for c in self.calls]

    @property
    def tokens_fed_back(self) -> list[int]:
        return [c[1] for c in self.calls]

    @property
    def states_fed_in(self) -> list[Any]:
        return [c[2] for c in self.calls]


def _decode(script, frames: int, max_symbols: int = 10):
    steps = ScriptedSteps(script)
    decoder = TDTGreedyDecoder(
        blank_id=BLANK, durations=DURATIONS, max_symbols_per_step=max_symbols
    )
    return decoder.decode(steps, frames), steps


# ---- the ordinary path ---------------------------------------------------


def test_one_token_per_frame():
    hypothesis, _ = _decode([(0, 1)], frames=3)
    assert hypothesis.token_ids == [0, 0, 0]
    assert hypothesis.frame_indices == [0, 1, 2]
    assert hypothesis.joint_calls == 3


def test_blank_advances_without_emitting():
    hypothesis, _ = _decode([(BLANK, 1)], frames=3)
    assert hypothesis.token_ids == []
    assert hypothesis.joint_calls == 3, "blank still costs a joint call"
    assert hypothesis.forced_advances == 0, "duration 1 already made progress"


def test_a_duration_greater_than_one_skips_frames():
    """The whole point of TDT: the model says how much audio it just explained."""
    hypothesis, steps = _decode([(1, 2)], frames=6)
    assert hypothesis.frame_indices == [0, 2, 4]
    assert steps.frames_visited == [0, 2, 4], "frames 1, 3, 5 were never scored"
    assert hypothesis.joint_calls == 3, "an RNNT would have made 6"


def test_zero_duration_emits_several_tokens_at_one_frame():
    hypothesis, _ = _decode([(0, 0), (1, 0), (2, 1)], frames=2)
    assert hypothesis.token_ids[:3] == [0, 1, 2]
    assert hypothesis.frame_indices[:3] == [0, 0, 0]
    assert hypothesis.forced_advances == 0, "the model advanced on its own"


def test_decoding_stops_at_the_reported_length_not_the_tensor_width():
    """The encoder reports a real length; the tensor behind it is padded.

    Decoding into the padding invents tokens for silence that was never
    spoken, and the padding is often the longest part of a short segment.
    """
    hypothesis, steps = _decode([(0, 1)], frames=2)
    assert steps.frames_visited == [0, 1]
    assert len(hypothesis) == 2


# ---- termination: the two distinct hazards -------------------------------


def test_blank_with_zero_duration_advances_immediately():
    """Nothing is gained by re-scoring an unchanged history at an unchanged
    frame, so this must not consume the symbol budget before moving on."""
    hypothesis, _ = _decode([(BLANK, 0)], frames=3, max_symbols=10)
    assert hypothesis.token_ids == []
    assert hypothesis.joint_calls == 3, "one call per frame, not ten"
    assert hypothesis.forced_advances == 3


def test_a_repeating_token_at_one_frame_is_bounded():
    hypothesis, _ = _decode([(0, 0)], frames=1, max_symbols=4)
    assert len(hypothesis) == 4
    assert hypothesis.frame_indices == [0, 0, 0, 0]
    assert hypothesis.forced_advances == 1


def test_a_model_that_never_advances_still_terminates():
    hypothesis, _ = _decode([(0, 0)], frames=3, max_symbols=2)
    assert len(hypothesis) == 6, "2 emissions at each of 3 frames"
    assert hypothesis.forced_advances == 3


def test_a_healthy_decode_forces_nothing():
    hypothesis, _ = _decode([(0, 1)], frames=4)
    assert hypothesis.forced_advances == 0


# ---- prediction state ----------------------------------------------------


def test_blank_leaves_the_history_untouched():
    """What makes a transducer's output a sequence of emitted tokens rather
    than a frame-aligned one. Getting it wrong corrupts every later step
    rather than raising."""
    _, steps = _decode([(BLANK, 1)], frames=4)
    assert steps.tokens_fed_back == [BLANK] * 4, "history never moved off blank"
    assert steps.states_fed_in == [0, 0, 0, 0], "state never committed"


def test_state_and_history_thread_forward_on_each_emission():
    _, steps = _decode([(0, 1), (1, 1), (2, 1)], frames=3)
    # First step starts from blank (blank_as_pad), then each emitted token.
    assert steps.tokens_fed_back == [BLANK, 0, 1]
    assert steps.states_fed_in == [0, 1, 2]


# ---- configuration guards ------------------------------------------------


def test_negative_durations_are_rejected():
    """They would move the pointer backwards and hang. A config error should
    say so rather than appear as a stuck service."""
    with pytest.raises(ValueError, match="non-negative"):
        TDTGreedyDecoder(blank_id=BLANK, durations=(0, -1))


def test_empty_durations_are_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        TDTGreedyDecoder(blank_id=BLANK, durations=())


def test_max_symbols_must_allow_at_least_one_emission():
    with pytest.raises(ValueError, match="at least 1"):
        TDTGreedyDecoder(blank_id=BLANK, durations=DURATIONS, max_symbols_per_step=0)


def test_an_empty_encoder_output_decodes_to_nothing():
    hypothesis, steps = _decode([(0, 1)], frames=0)
    assert hypothesis.token_ids == []
    assert steps.calls == []


# ---- the cost claim ------------------------------------------------------


def test_tdt_makes_fewer_joint_calls_than_rnnt_would():
    """The reason TDT defuses the transducer partial-cost concern.

    An RNNT makes at least one joint call per encoder frame. Skipping frames is
    what buys the difference, and partials are ~96% of this pipeline's compute.
    """
    frames = 40
    rnnt_equivalent, _ = _decode([(0, 1)], frames=frames)
    tdt, _ = _decode([(0, 4)], frames=frames)

    assert rnnt_equivalent.joint_calls == frames
    assert tdt.joint_calls == frames // 4
