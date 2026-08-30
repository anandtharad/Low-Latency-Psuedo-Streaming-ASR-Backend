"""Transducer decoding: TDT now, RNNT when the multilingual work resumes.

Kept in one package rather than two because the two share almost everything --
the encoder, the prediction network, the joint, the state threading, the
progress guards. They differ in one place: RNNT advances one encoder frame per
step, while TDT predicts *how far to advance* alongside the token. Splitting the
packages would duplicate the plumbing to isolate that difference.

Nothing here decodes CTC. The CTC head of a hybrid checkpoint is served by
``streaming_asr.recognition.CTCRecognizer``, which already exists and is
already measured -- that is the point of the hybrid, and why partials need not
pay transducer prices.
"""

from __future__ import annotations

__all__ = ["TDTGreedyDecoder", "TransducerHypothesis", "TransducerSteps"]

__version__ = "0.1.0"


def __getattr__(name: str):
    if name in __all__:
        from streaming_asr_transducer import greedy_tdt

        return getattr(greedy_tdt, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
