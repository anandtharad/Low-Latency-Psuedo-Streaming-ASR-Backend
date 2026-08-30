"""Why does the first partial take as long as it does on *your* microphone?

`speech_to_first_partial` measures from the energy detector's first speech
chunk to the first partial carrying text. On a studio recording those are ~200
ms apart. On a live microphone the same figure has been observed at 700-800 ms,
and the gap is not the pipeline: warm-up, real-time pacing and client buffering
were each measured and ruled out.

What is left is acoustic, and it is specific to a voice and a room. A human
utterance does not begin at full amplitude the way a LibriSpeech clip does --
there is breath, lip noise, and a consonant ramp before the first vowel carries
enough signal for the model to commit to a token. The detector fires on the
first of those; the model emits on the last.

This records from the microphone and prints, per chunk, the energy the detector
sees and what the model has decoded, so the gap is visible rather than inferred:

    python tools/mic_onset.py --seconds 4

Read the DETECT and FIRST TEXT markers. If they are far apart and the chunks
between them are low-energy, the detector is opening on breath -- raise
``ASR_ENERGY_THRESHOLD`` towards the level where the vowel starts, or move to a
trained VAD, which does not confuse breath for speech at any gain.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--onnx-dir", default="sravaani/sravaani_onnx")
    parser.add_argument("--vocabulary", default="vocab_sravaani.txt")
    parser.add_argument("--frontend", default="fixtures/frontend_128.onnx")
    parser.add_argument("--providers", default="CUDAExecutionProvider")
    parser.add_argument("--threshold", type=float, default=0.005,
                        help="energy_threshold the detector would use")
    parser.add_argument("--chunk-ms", type=float, default=80.0)
    parser.add_argument("--seconds", type=float, default=4.0)
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    import sounddevice as sd

    from streaming_asr.config import load_vocabulary
    from streaming_asr_lite.pipeline import SpeechDetector
    from streaming_asr_transducer.recognizer import build_sravaani_recognizer

    vocabulary = load_vocabulary(args.vocabulary)
    recognizer = build_sravaani_recognizer(
        args.onnx_dir, vocabulary, providers=args.providers,
        frontend_path=args.frontend,
    )
    # Warm the shapes so the first real chunk is not an outlier.
    recognizer.recognize_partial(np.zeros(16000, dtype=np.float32))

    detector = SpeechDetector(threshold=args.threshold)
    chunk = int(16000 * args.chunk_ms / 1000.0)
    total = int(args.seconds * 16000 / chunk)

    print(f"\nthreshold {args.threshold}, {args.chunk_ms:.0f} ms chunks, "
          f"{args.seconds:.0f} s\n")
    print("say a short word after the countdown\n")
    for n in (3, 2, 1):
        print(f"  {n}...", flush=True)
        time.sleep(0.6)
    print("  GO\n", flush=True)

    buffer: list[np.ndarray] = []
    detected_at = None
    first_text_at = None
    started = time.perf_counter()

    print(f"{'t':>6}  {'rms':>8}  {'speech':>6}  {'cost':>6}  text")
    with sd.InputStream(samplerate=16000, blocksize=chunk, channels=1,
                        dtype="float32") as stream:
        for index in range(total):
            block, _ = stream.read(chunk)
            samples = block[:, 0].astype(np.float32)
            elapsed = time.perf_counter() - started

            is_speech, rms = detector.update(samples)
            if is_speech and detected_at is None:
                detected_at = elapsed
                print(f"{elapsed:6.2f}  {rms:8.5f}  {'DETECT':>6}"
                      f"  {'':>6}  <- detector opened here")

            text, cost = "", 0.0
            if detected_at is not None:
                buffer.append(samples)
                begin = time.perf_counter()
                text = recognizer.recognize_partial(np.concatenate(buffer)).text
                cost = time.perf_counter() - begin
                if text and first_text_at is None:
                    first_text_at = elapsed

            marker = ""
            if first_text_at is not None and abs(first_text_at - elapsed) < 1e-9:
                marker = "  <- FIRST TEXT"
            if detected_at is not None:
                print(f"{elapsed:6.2f}  {rms:8.5f}  {str(is_speech):>6}"
                      f"  {cost * 1000:5.0f}m  {text[:34]!r}{marker}")
            elif index % 4 == 0:
                print(f"{elapsed:6.2f}  {rms:8.5f}  {str(is_speech):>6}"
                      f"  {'':>6}  (below threshold)")

    print()
    if detected_at is None:
        print("the detector never fired -- your voice stayed under "
              f"{args.threshold}. Lower it, or check the input device.")
        return 1
    if first_text_at is None:
        print(f"detector opened at {detected_at:.2f}s but no text was ever "
              "decoded. Try speaking sooner, or for longer.")
        return 1

    gap = first_text_at - detected_at
    print(f"detector opened  : {detected_at:.2f}s")
    print(f"first text       : {first_text_at:.2f}s")
    print(f"GAP              : {gap * 1000:.0f} ms   <- this is "
          "speech_to_first_partial")
    print()
    if gap > 0.35:
        print("That gap is the model waiting for enough signal, not the")
        print("pipeline being slow. Look at the rms column between the two")
        print("markers: if those chunks are quiet, the detector opened on")
        print("breath. Raise --threshold until DETECT lands on the vowel and")
        print("re-run; whatever value works here is your ASR_ENERGY_THRESHOLD.")
    else:
        print("That gap is close to the decode cost, so the detector is")
        print("firing at about the right moment on this microphone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
