"""What does this checkpoint demand of the backend?

Point it at a ``.nemo``, a directory of ``.onnx`` exports, or both. It reports
the handful of facts that decide whether anything in this repository has to
change, and says so explicitly rather than leaving it to be inferred.

Written because the same questions came up three times across three
checkpoints -- IndicConformer multilingual, a monolingual variant, SraVaani --
and the answers live in awkward places: a YAML inside a tar for the
architecture, and the ONNX graph itself for the I/O contract a decoder must
bind to.

The checks that actually matter:

* **Mel feature count.** ``fixtures/frontend.onnx`` is exported from *our*
  preprocessing config. A model trained on 128 mels cannot use an 80-mel
  frontend, and nothing would raise -- the accuracy would just be wrong.
* **Subsampling factor.** Sets the CTC frame duration, and therefore every
  timestamp. Our engine probes it at runtime, but knowing it up front is how
  you tell a 40 ms model from an 80 ms one before wondering why word timings
  look coarse.
* **Blank index.** The vocabulary file must end with the blank and be exactly
  as long as the model's output width. Off by one and you get fluent garbage,
  not an error -- this has already happened twice in this project.
* **Head layout.** CTC, RNNT and TDT need different decoders, and a multi-head
  or multi-softmax joint needs a language selection that plain export does not
  provide.

Usage::

    python tools/inspect_checkpoint.py --nemo model.nemo
    python tools/inspect_checkpoint.py --onnx exports/
    python tools/inspect_checkpoint.py --nemo model.nemo --onnx exports/
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import tarfile
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _get(mapping: Any, *keys: str) -> Any:
    for key in keys:
        if isinstance(mapping, dict) and key in mapping:
            mapping = mapping[key]
        else:
            return None
    return mapping


# ---------------------------------------------------------------------------
# the .nemo side
# ---------------------------------------------------------------------------


def read_nemo_config(path: Path) -> dict[str, Any]:
    """A .nemo is a tar archive; the config is one small member inside it."""
    import yaml

    with tarfile.open(path) as archive:
        for name in ("./model_config.yaml", "model_config.yaml"):
            try:
                raw = archive.extractfile(name)
            except KeyError:
                continue
            if raw is not None:
                return yaml.safe_load(raw.read().decode("utf-8"))
    raise FileNotFoundError(f"no model_config.yaml inside {path}")


def describe_nemo(config: dict[str, Any]) -> None:
    encoder = config.get("encoder") or {}
    preproc = config.get("preprocessor") or {}
    decoder = config.get("decoder") or {}
    joint = config.get("joint") or {}
    aux = _get(config, "aux_ctc", "decoder") or {}

    print("\n--- encoder " + "-" * 55)
    factor = encoder.get("subsampling_factor")
    hop = preproc.get("window_stride")
    print(f"  type              : {encoder.get('_target_', '?').split('.')[-1]}")
    print(f"  layers / d_model  : {encoder.get('n_layers')} / {encoder.get('d_model')}")
    print(f"  subsampling       : {encoder.get('subsampling')} x{factor}")
    if factor and hop:
        print(f"  -> frame duration : {factor * hop * 1000:.0f} ms")
    context = encoder.get("att_context_size")
    style = "full context (offline)" if context in ([-1, -1], None) else f"limited {context}"
    print(f"  attention context : {context}  -> {style}")

    print("\n--- decoder heads " + "-" * 49)
    heads: list[str] = []
    if aux:
        heads.append(f"CTC ({aux.get('num_classes')} classes)")
    if joint:
        kind = "TDT" if joint.get("num_extra_outputs") else "RNNT"
        heads.append(f"{kind} (joint {joint.get('num_classes')} classes)")
    print(f"  heads             : {', '.join(heads) if heads else 'none found'}")
    if joint.get("num_extra_outputs"):
        print(f"  duration outputs  : {joint.get('num_extra_outputs')}"
              "   <- TDT: joint emits tokens THEN durations")
    prednet = decoder.get("prednet") or {}
    if prednet:
        print(f"  prediction net    : {prednet.get('pred_rnn_layers')} layer(s), "
              f"hidden {prednet.get('pred_hidden')}")

    langs = joint.get("language_keys")
    if decoder.get("multisoftmax") or joint.get("multilingual"):
        print(f"  !! multi-softmax  : {len(langs) if langs else '?'} languages")
        if langs and joint.get("num_classes"):
            per = joint["num_classes"] / len(langs)
            print(f"     per language   : {per:.0f} tokens -- joint emits LOCAL indices,")
            print(f"     the prediction embedding is GLOBAL. A remap is required.")

    print("\n--- vocabulary " + "-" * 53)
    vocab = aux.get("vocabulary") or joint.get("vocabulary") or []
    width = aux.get("num_classes") or joint.get("num_classes")
    if width:
        print(f"  model classes     : {width}")
        print(f"  vocab file needs  : {width + 1} lines (tokens + blank last)")
        print(f"  blank index       : {width}")
    print(f"  tokenizer         : {_get(config, 'tokenizer', 'type')}")
    if vocab:
        print(f"  first tokens      : {vocab[:6]}")

    print("\n--- preprocessing vs this repo " + "-" * 37)
    _compare_preprocessing(preproc)

    decoding = config.get("decoding") or {}
    if decoding:
        print("\n--- decoding defaults " + "-" * 46)
        print(f"  strategy          : {decoding.get('strategy')}")
        print(f"  greedy            : {json.dumps(decoding.get('greedy', {}))[:120]}")
        for key in ("durations", "model_type"):
            if key in decoding:
                print(f"  {key:18}: {decoding[key]}")


def _compare_preprocessing(preproc: dict[str, Any]) -> None:
    """The silent failure: a frontend that does not match training."""
    from streaming_asr.config import PreprocessingConfig

    ours = PreprocessingConfig()
    fields = [
        ("features", "features"), ("n_fft", "n_fft"),
        ("window_size", "window_size"), ("window_stride", "window_stride"),
        ("window", "window"), ("normalize", "normalize"), ("dither", "dither"),
    ]
    mismatches = []
    print(f"  {'field':<16} {'this repo':<14} {'checkpoint'}")
    for theirs_key, ours_key in fields:
        mine = getattr(ours, ours_key, "-")
        theirs = preproc.get(theirs_key, "-")
        flag = ""
        if theirs != "-" and mine != theirs:
            flag = "   <- MISMATCH"
            mismatches.append((ours_key, mine, theirs))
        print(f"  {theirs_key:<16} {str(mine):<14} {theirs}{flag}")

    if not mismatches:
        print("\n  OK: fixtures/frontend.onnx is reusable as-is.")
        return
    print("\n  ACTION: fixtures/frontend.onnx must be re-exported.")
    for name, mine, theirs in mismatches:
        print(f"    set PreprocessingConfig.{name} = {theirs!r} (was {mine!r})")
    print("    then: python -m streaming_asr_lite.export_frontend --out fixtures/frontend.onnx")


# ---------------------------------------------------------------------------
# the ONNX side
# ---------------------------------------------------------------------------


def describe_onnx(paths: list[Path]) -> None:
    import onnxruntime as ort

    for path in paths:
        try:
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        except Exception as exc:
            print(f"\n--- {path.name}: FAILED TO LOAD -- {exc}")
            continue

        print(f"\n--- {path.name} " + "-" * max(0, 60 - len(path.name)))
        for tensor in session.get_inputs():
            print(f"  in   {tensor.name:<28} {str(tensor.shape):<28} {tensor.type}")
        for tensor in session.get_outputs():
            print(f"  out  {tensor.name:<28} {str(tensor.shape):<28} {tensor.type}")

        names = {t.name for t in session.get_inputs()}
        states = [t.name for t in session.get_inputs() if "state" in t.name.lower()]
        if states:
            print(f"  -> transducer decoder+joint: {len(states)} state tensor(s) {states}")
            print("     these thread through the greedy loop and are restored on blank")
        elif {"audio_signal", "length"} & names:
            print("  -> encoder (audio in, encoded frames out)")


# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--nemo", help=".nemo checkpoint")
    parser.add_argument("--onnx", help="an .onnx file, or a directory of them")
    args = parser.parse_args(argv)

    if not args.nemo and not args.onnx:
        parser.error("give --nemo, --onnx, or both")

    if args.nemo:
        path = Path(args.nemo)
        print("=" * 68)
        print(f"NEMO  {path}")
        print("=" * 68)
        describe_nemo(read_nemo_config(path))

    if args.onnx:
        target = Path(args.onnx)
        files = sorted(Path(p) for p in glob.glob(str(target / "**" / "*.onnx"), recursive=True)) \
            if target.is_dir() else [target]
        print("\n" + "=" * 68)
        print(f"ONNX  {target}  ({len(files)} file(s))")
        print("=" * 68)
        if not files:
            print("  no .onnx files found")
        describe_onnx(files)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
