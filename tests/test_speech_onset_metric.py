"""Responsiveness measured from speech, not from the first byte of audio.

``first_partial_latency`` counts from the first audio received, so it includes
however long the speaker sat silent before saying anything. On a file with
640 ms of lead-in it read 778 ms while the actual gap between speech onset and
the first partial was ~160 ms. Both numbers are true; only one of them is
responsiveness.

The old metric is kept unchanged -- every figure in ``PROJECT_REPORT.md`` is
measured that way and would otherwise stop being comparable.
"""

from __future__ import annotations

import time

from streaming_asr.metrics import MetricsCollector


def test_speech_onset_is_not_recorded_until_speech_happens():
    metrics = MetricsCollector()
    metrics.mark_first_audio()
    assert metrics.speech_to_first_partial is None, "no speech, no figure"


def test_leading_silence_inflates_the_old_metric_but_not_the_new_one():
    """The whole reason the second metric exists."""
    metrics = MetricsCollector()
    metrics.mark_first_audio()
    time.sleep(0.05)          # stand-in for lead-in silence
    metrics.mark_first_speech()
    time.sleep(0.01)          # the part a speaker actually waits through
    metrics.mark_first_partial()

    assert metrics.first_partial_latency > metrics.speech_to_first_partial
    assert metrics.speech_to_first_partial < 0.05, (
        "silence before the speaker started must not count as latency"
    )


def test_both_anchors_are_idempotent():
    """Speech is detected on many chunks; only the first one anchors."""
    metrics = MetricsCollector()
    metrics.mark_first_speech()
    first = metrics.first_speech_wall
    time.sleep(0.01)
    metrics.mark_first_speech()
    assert metrics.first_speech_wall == first


def test_the_figure_never_goes_negative():
    """A partial cannot precede speech in practice, but a clamp beats a
    negative latency appearing in a report."""
    metrics = MetricsCollector()
    metrics.mark_first_partial()
    time.sleep(0.01)
    metrics.mark_first_speech()
    assert metrics.speech_to_first_partial == 0.0


def test_it_appears_in_the_snapshot_only_when_measured():
    metrics = MetricsCollector()
    metrics.mark_first_audio()
    metrics.mark_first_partial()
    assert "speech_to_first_partial" not in metrics.snapshot()

    metrics.mark_first_speech()
    assert "speech_to_first_partial" in metrics.snapshot()


def test_the_original_metric_is_unchanged():
    """Historical comparability: it still counts from first audio."""
    metrics = MetricsCollector()
    metrics.mark_first_audio()
    time.sleep(0.02)
    metrics.mark_first_partial()
    assert metrics.first_partial_latency >= 0.02
