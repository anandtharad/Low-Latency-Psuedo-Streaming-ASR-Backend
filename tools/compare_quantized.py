"""Decode one recording with two encoders and diff the result.

Quantisation drift is small compared with how differently the same sentence
comes out when a person says it twice, so reading a script once per model
measures the speaker, not the model. This records **once** and decodes the same
audio with both encoders, which is the only comparison where a difference can
be attributed to the weights.

Reports three things:

* the transcripts, segment by segment, marked where they diverge;
* character error rate between them -- drift, needing no reference transcript;
* whether each term from a watch-list survived, because in a healthcare setting
  a drug name is not worth the same as a filler word, and an aggregate CER
  hides exactly that.

Usage::

    python tools/compare_quantized.py --seconds 30
    python tools/compare_quantized.py --audio recording.wav
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

#: Terms from the suggested passage that matter clinically. Aggregate CER can
#: look fine while every one of these is wrong.
DEFAULT_TERMS = [
    "बुखार", "पैरासिटामोल", "डायबिटीज", "मेटफॉर्मिन", "एंटीबायोटिक",
    "डिग्री", "एमजी", "गोली", "सिर", "दर्द", "खराश",
]


def cer(reference: str, hypothesis: str) -> float:
    """Levenshtein over characters, normalised by the reference length."""
    m, n = len(reference), len(hypothesis)
    if m == 0:
        return 0.0 if n == 0 else 1.0
    previous = list(range(n + 1))
    for i in range(1, m + 1):
        current = [i] + [0] * n
        for j in range(1, n + 1):
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (reference[i - 1] != hypothesis[j - 1]),
            )
        previous = current
    return previous[n] / m


def transcribe(encoder: Path, audio: np.ndarray, args) -> tuple[list[str], float]:
    """Full segmented pipeline, so this measures what the service would do."""
    from streaming_asr.audio.wav_source import InMemorySource
    from streaming_asr.config import (
        SegmentationConfig, StreamingASRConfig, load_vocabulary,
    )
    from streaming_asr.events import ASREventType
    from streaming_asr_lite.factory import build_pipeline
    from streaming_asr_lite.frontend import OnnxMelFrontend
    from streaming_asr_transducer.engine import TransducerEngine
    from streaming_asr_transducer.recognizer import TDTRecognizer

    directory = Path(args.onnx_dir)
    vocabulary = load_vocabulary(args.vocabulary)
    engine = TransducerEngine(
        encoder_path=encoder,
        decoder_joint_path=directory / "decoder_joint-sravaani.onnx",
        ctc_path=directory / "ctc-sravaani.onnx",
        providers=args.providers,
    )
    frontend = OnnxMelFrontend(
        args.frontend, providers=engine.active_providers, hop_duration=0.01
    )
    recognizer = TDTRecognizer(
        engine=engine, frontend=frontend, vocabulary=vocabulary, blank_id=5000
    )
    config = StreamingASRConfig(
        onnx_model_path="", vocabulary=vocabulary, blank_id=5000,
        runtime="lite", pipeline="segmented", final_beam_decode=False,
        chunk_duration=args.chunk_ms / 1000.0,
        segmentation=SegmentationConfig(
            segment_silence=args.segment_silence, turn_silence=1.0,
            max_segment_duration=10.0, min_segment_speech=0.1,
            energy_threshold=args.threshold,
        ),
    )
    pipeline = build_pipeline(config, recognizer=recognizer)
    pipeline.warmup(iterations=2)

    started = time.perf_counter()
    segments = [
        event.text
        for event in pipeline.stream(
            InMemorySource(audio, 16000, config.chunk_samples)
        )
        if event.type is ASREventType.SEGMENT and event.text
    ]
    return segments, time.perf_counter() - started


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--onnx-dir", default="sravaani/sravaani_onnx")
    parser.add_argument("--vocabulary", default="vocab_sravaani.txt")
    parser.add_argument("--frontend", default="fixtures/frontend_128.onnx")
    parser.add_argument("--providers", default="CPUExecutionProvider",
                        help="int8 only helps on CPU; CUDA ignores it")
    parser.add_argument("--audio", help="decode this file instead of recording")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--save", default="quant_check.wav")
    parser.add_argument("--chunk-ms", type=float, default=80.0)
    parser.add_argument("--segment-silence", type=float, default=0.3)
    parser.add_argument("--threshold", type=float, default=0.005)
    parser.add_argument("--terms", default=",".join(DEFAULT_TERMS))
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    directory = Path(args.onnx_dir)
    fp32 = directory / "encoder-sravaani.onnx"
    int8 = directory / "encoder-sravaani-int8.onnx"
    for path in (fp32, int8):
        if not path.exists():
            print(f"missing: {path}", file=sys.stderr)
            return 1

    if args.audio:
        from streaming_asr_lite.audio import decode_audio

        audio = decode_audio(args.audio, 16000)
        print(f"loaded {args.audio}: {len(audio) / 16000:.1f}s")
    else:
        import sounddevice as sd
        import soundfile as sf

        print(f"\nrecording {args.seconds:.0f}s -- read the passage naturally\n")
        for n in (3, 2, 1):
            print(f"  {n}...", flush=True)
            time.sleep(0.7)
        print("  GO\n", flush=True)
        recorded = sd.rec(int(args.seconds * 16000), samplerate=16000,
                          channels=1, dtype="float32")
        sd.wait()
        audio = recorded[:, 0].astype(np.float32)
        sf.write(args.save, audio, 16000, subtype="PCM_16")
        print(f"saved {args.save} -- re-run with --audio {args.save} to "
              f"compare again without speaking\n")

    results = {}
    for label, path in (("fp32", fp32), ("int8", int8)):
        segments, elapsed = transcribe(path, audio, args)
        results[label] = segments
        size = path.stat().st_size / 1e6
        print(f"{label}: {len(segments)} segments, {elapsed:.1f}s wall, "
              f"{size:.0f} MB encoder")

    print("\n" + "=" * 74)
    print("SEGMENTS")
    print("=" * 74)
    a, b = results["fp32"], results["int8"]
    for index in range(max(len(a), len(b))):
        left = a[index] if index < len(a) else "(none)"
        right = b[index] if index < len(b) else "(none)"
        flag = "  " if left == right else "**"
        print(f"{flag} fp32 [{index}]: {left}")
        print(f"{flag} int8 [{index}]: {right}")
        print()

    joined_a, joined_b = " ".join(a), " ".join(b)
    print("=" * 74)
    print(f"DRIFT (CER int8 vs fp32): {cer(joined_a, joined_b) * 100:.2f}%")
    print(f"segment count            : fp32 {len(a)}  int8 {len(b)}")
    print(f"identical                : {joined_a == joined_b}")

    terms = [t.strip() for t in args.terms.split(",") if t.strip()]
    if terms:
        print("\nWATCH-LIST TERMS (aggregate CER hides these)")
        print(f"  {'term':<18} {'fp32':<6} {'int8'}")
        for term in terms:
            in_a = "yes" if term in joined_a else "-"
            in_b = "yes" if term in joined_b else "-"
            mark = "   <- differs" if in_a != in_b else ""
            print(f"  {term:<18} {in_a:<6} {in_b}{mark}")
        print("\nA term missing from BOTH is the acoustic model failing, not")
        print("quantisation. Only terms that differ between the columns are")
        print("attributable to int8.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
