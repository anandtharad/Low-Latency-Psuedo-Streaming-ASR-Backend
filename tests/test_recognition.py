"""The seam between segmentation and the acoustic model.

The segmenter took a long time to get right -- trailing silence, forced cuts,
leading-silence trim, partial rate limiting -- and it is already duplicated
once (torch and lite runtimes). A transducer must not become the third copy.

These tests assert the property that prevents that: **the pipeline gets its
text from a `Recognizer` and knows nothing else about the model.** If a fake
recogniser that never touches ONNX can drive a full stream end to end, so can
an RNNT one.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from streaming_asr.audio.wav_source import InMemorySource
from streaming_asr.config import (
    BeamDecoderConfig,
    SegmentationConfig,
    StreamingASRConfig,
    load_vocabulary,
)
from streaming_asr.events import ASREventType
from streaming_asr.recognition import CTCRecognizer, Recognition, Recognizer

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"
VOCAB = FIXTURES / "vocabulary.txt"
SR = 16000


# ---- a recogniser that is not CTC at all ---------------------------------


class ScriptedRecognizer:
    """Returns fixed text and records what it was asked for.

    Deliberately shares nothing with `CTCRecognizer` -- no logits, no
    vocabulary, no engine. That is the point: it stands in for a transducer,
    whose decoding produces tokens directly and has no frame-level posterior
    matrix for anything upstream to inspect.
    """

    def __init__(self, partial: str = "partial text", final: str = "final text") -> None:
        self._partial, self._final = partial, final
        self.partial_calls: list[int] = []
        self.authoritative_calls: list[int] = []

    def recognize_partial(self, audio: np.ndarray) -> Recognition:
        self.partial_calls.append(len(audio))
        return Recognition(text=self._partial, decoder="scripted", inference_time=0.01)

    def recognize_authoritative(self, audio: np.ndarray) -> Recognition:
        self.authoritative_calls.append(len(audio))
        return Recognition(
            text=self._final, decoder="scripted-rnnt", used_lm=True, inference_time=0.02
        )


def _config(**overrides) -> StreamingASRConfig:
    vocab = load_vocabulary(VOCAB)
    kwargs = dict(
        onnx_model_path="unused-by-a-scripted-recognizer.onnx",
        vocabulary=vocab,
        blank_id=len(vocab) - 1,
        final_beam_decode=False,
        beam=BeamDecoderConfig(backend="pure_python", beam_size=5),
        segmentation=SegmentationConfig(
            segment_silence=0.5, turn_silence=1.5, max_segment_duration=10.0,
            energy_threshold=0.01,
        ),
    )
    kwargs.update(overrides)
    return StreamingASRConfig(**kwargs)


def _speech(seconds: float, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * SR), dtype=np.float32) / SR
    return (amplitude * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), dtype=np.float32)


# ---- the seam ------------------------------------------------------------


@pytest.mark.skipif(not VOCAB.exists(), reason="fixture not built")
def test_a_scripted_recognizer_drives_a_whole_stream(monkeypatch):
    """No ONNX session anywhere, yet segments and finals still come out."""
    from streaming_asr_lite import pipeline as lite_module

    recognizer = ScriptedRecognizer(partial="par", final="seg")
    config = _config()

    # Neutralise the two model-owning constructors; the segmenter needs
    # neither once a recogniser is supplied.
    monkeypatch.setattr(lite_module, "LiteONNXEngine", lambda **kw: _FakeEngine())
    monkeypatch.setattr(lite_module, "OnnxMelFrontend", lambda *a, **kw: None)

    pipeline = lite_module.LiteSegmentedPipeline(
        config, frontend_path="unused.onnx", recognizer=recognizer
    )
    audio = np.concatenate([_speech(1.2), _silence(2.0)])
    events = list(pipeline.stream(InMemorySource(audio, SR, config.chunk_samples)))

    segments = [e for e in events if e.type is ASREventType.SEGMENT]
    assert segments, "the scripted recogniser produced no segment"
    assert segments[0].text == "seg"
    assert segments[0].decoder == "scripted-rnnt"
    assert segments[0].used_lm is True
    assert recognizer.authoritative_calls, "authoritative path never ran"


@pytest.mark.skipif(not VOCAB.exists(), reason="fixture not built")
def test_partial_and_authoritative_are_separate_paths(monkeypatch):
    """The split a hybrid model needs: cheap CTC partials, RNNT segments.

    If the pipeline collapsed these into one call, a hybrid checkpoint could
    not use its CTC head for partials -- which is the whole reason the split
    is in the protocol.
    """
    from streaming_asr_lite import pipeline as lite_module

    recognizer = ScriptedRecognizer(partial="from-ctc-head", final="from-transducer")
    config = _config()
    monkeypatch.setattr(lite_module, "LiteONNXEngine", lambda **kw: _FakeEngine())
    monkeypatch.setattr(lite_module, "OnnxMelFrontend", lambda *a, **kw: None)

    pipeline = lite_module.LiteSegmentedPipeline(
        config, frontend_path="unused.onnx", recognizer=recognizer
    )
    audio = np.concatenate([_speech(1.2), _silence(2.0)])
    events = list(pipeline.stream(InMemorySource(audio, SR, config.chunk_samples)))

    partials = [e for e in events if e.type is ASREventType.PARTIAL]
    segments = [e for e in events if e.type is ASREventType.SEGMENT]

    assert partials and partials[0].partial_text == "from-ctc-head"
    assert segments and segments[0].text == "from-transducer"
    assert recognizer.partial_calls and recognizer.authoritative_calls


class _FakeEngine:
    active_providers = ["CPUExecutionProvider"]
    on_cuda = False

    def run(self, *a, **kw):  # pragma: no cover - never reached
        raise AssertionError("the scripted recogniser must not touch the engine")


# ---- CTCRecognizer behaviour ---------------------------------------------


def test_the_beam_flag_is_read_per_call_not_captured():
    """`final_beam_decode` is flipped on live pipelines; capturing it at
    construction would silently ignore that."""
    calls: list[str] = []
    use_beam = {"on": False}

    class _Greedy:
        def decode_text(self, logits):
            calls.append("greedy")
            return "greedy text"

    class _Beam:
        def decode(self, logits):
            calls.append("beam")
            from streaming_asr.decoding.beam_ctc_lm import BeamDecodeResult

            return BeamDecodeResult(text="beam text", backend="fake", used_lm=True)

    recognizer = CTCRecognizer(
        decode_logits=lambda audio: (np.zeros((1, 4, 3), dtype=np.float32), 0.0, 0.0),
        greedy=_Greedy(),
        final_decoder=lambda: _Beam(),
        use_final_beam=lambda: use_beam["on"],
    )

    assert recognizer.recognize_authoritative(np.zeros(16, np.float32)).text == "greedy text"
    use_beam["on"] = True
    result = recognizer.recognize_authoritative(np.zeros(16, np.float32))
    assert result.text == "beam text"
    assert result.used_lm is True
    assert calls == ["greedy", "beam"]


def test_partials_never_use_the_beam():
    """A beam per partial would stall the loop; partials are always greedy."""

    class _Greedy:
        def decode_text(self, logits):
            return "greedy"

    class _Beam:
        def decode(self, logits):  # pragma: no cover - must not be reached
            raise AssertionError("the beam must never run on a partial")

    recognizer = CTCRecognizer(
        decode_logits=lambda audio: (np.zeros((1, 4, 3), dtype=np.float32), 0.0, 0.0),
        greedy=_Greedy(),
        final_decoder=lambda: _Beam(),
        use_final_beam=lambda: True,
    )
    assert recognizer.recognize_partial(np.zeros(16, np.float32)).text == "greedy"


def test_timings_are_carried_through_for_the_metrics():
    """The three timings are reported separately and diagnose different
    things; a recogniser that dropped them would blank the report."""

    class _Greedy:
        def decode_text(self, logits):
            return "x"

    recognizer = CTCRecognizer(
        decode_logits=lambda audio: (np.zeros((1, 2, 2), dtype=np.float32), 0.25, 0.5),
        greedy=_Greedy(),
    )
    result = recognizer.recognize_partial(np.zeros(16, np.float32))
    assert result.preprocess_time == 0.25
    assert result.inference_time == 0.5
    assert result.decode_time >= 0.0


def test_a_scripted_recognizer_satisfies_the_protocol():
    assert isinstance(ScriptedRecognizer(), Recognizer)


# ---- the windowed pipeline is CTC-only -----------------------------------


def test_the_windowed_pipeline_refuses_a_recognizer():
    """It decodes logits directly for hypothesis stabilisation, so a
    recogniser returning only text cannot drive it. Better to say so than to
    accept the argument and ignore it."""
    from streaming_asr_lite.factory import build_pipeline

    with pytest.raises(ValueError, match="cannot take a recognizer"):
        build_pipeline(
            _config(runtime="torch", pipeline="windowed"),
            recognizer=ScriptedRecognizer(),
        )


# ---- the seam must not drag torch into the lite runtime ------------------


def test_the_recognition_module_is_torch_free():
    """It sits between the lite pipeline and the model; a torch import here
    would undo the torch-free runtime for every caller."""
    code = (
        f"import sys; sys.path.insert(0, r'{ROOT}');"
        " import streaming_asr.recognition;"
        " print('TORCH' if 'torch' in sys.modules else 'NO_TORCH')"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "NO_TORCH" in result.stdout, result.stdout
