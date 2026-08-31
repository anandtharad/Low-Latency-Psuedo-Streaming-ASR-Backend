# Running SraVaani on a fresh Linux machine

From `git clone` to a microphone talking to the service. Every command is
copy-pasteable; the ones that can fail silently say so.

The checkpoint is **not** in the repository — it is gigabytes and licensed
separately. Everything else is.

---

## 1. Get the code

```bash
git clone https://github.com/anandtharad/Low-Latency-Psuedo-Streaming-ASR-Backend.git
cd Low-Latency-Psuedo-Streaming-ASR-Backend
git fetch origin
git checkout feat/sravaani-tdt
```

## 2. Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then the optional pieces this path actually uses:

```bash
pip install silero-vad          # trained speech detection (docs/PROJECT_REPORT.md 6.12)
pip install sounddevice         # microphone client; needs libportaudio2
pip install sentencepiece       # to regenerate the vocabulary
sudo apt-get install -y libportaudio2
```

**GPU only** — replace `onnxruntime` with the build matching your CUDA:

```bash
pip uninstall -y onnxruntime && pip install onnxruntime-gpu==1.20.2
```

A mismatched `onnxruntime-gpu` does **not** raise. `get_available_providers()`
still lists CUDA, the session silently falls back to CPU, and you lose the GPU
without being told. Step 6 checks this.

## 3. Put the model in place

```
sravaani/
├── SraVaani-nemo-checkpoint.nemo          (optional — only for inspection)
└── sravaani_onnx/
    ├── encoder-sravaani.onnx
    ├── decoder_joint-sravaani.onnx
    ├── ctc-sravaani.onnx
    └── tokenizer.model
```

That directory is gitignored, so it will not be committed by accident.

Confirm the export is what this code expects:

```bash
python tools/inspect_checkpoint.py --onnx sravaani/sravaani_onnx
```

Expect `encoder_outputs (B, 1024, 1)`, joint output width **5006**, two state
tensors, and a CTC head of **5001**.

## 4. Vocabulary

Model-derived, so gitignored. Regenerate it:

```bash
python -c "
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file='sravaani/sravaani_onnx/tokenizer.model')
pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())] + ['__']
open('vocab_sravaani.txt','w',encoding='utf-8').write('\n'.join(pieces))
print(len(pieces), 'tokens')
"
```

**Must print 5001.** The file has to end with the blank and be exactly as long
as the model's output width. 5000 puts the blank on a real token and you get
fluent garbage rather than an error.

## 5. Mel frontend

SraVaani is **128 mel**; the default export is 80. An 80-mel frontend does not
fail — it silently degrades accuracy.

```bash
python -m streaming_asr_lite.export_frontend --features 128 --out fixtures/frontend_128.onnx
```

It verifies itself against the torch reference and refuses to write on
mismatch.

## 6. Check it before starting a server

```bash
python -c "
from streaming_asr.config import load_vocabulary
from streaming_asr_lite.audio import decode_audio
from streaming_asr_transducer.recognizer import build_sravaani_recognizer
v = load_vocabulary('vocab_sravaani.txt')
r = build_sravaani_recognizer('sravaani/sravaani_onnx', v, providers='CPUExecutionProvider')
print('providers:', r.engine.active_providers)
print(r.recognize_authoritative(decode_audio('YOUR_AUDIO.wav', 16000)).text)
"
```

Swap `CPUExecutionProvider` for `CUDAExecutionProvider` to confirm the GPU. If
the providers line does not contain `CUDAExecutionProvider`, step 2's warning
applies.

## 7. Run the service

**CPU** (recommended — see §6.10 of the report on why):

```bash
ASR_TRANSDUCER_DIR=sravaani/sravaani_onnx \
ASR_VOCAB_PATH=vocab_sravaani.txt \
ASR_FRONTEND_PATH=fixtures/frontend_128.onnx \
ASR_PROVIDERS=CPUExecutionProvider \
ASR_VAD=silero \
ASR_SEGMENT_SILENCE=0.2 \
ASR_MIN_SEGMENT_SPEECH=0.1 \
ASR_CHUNK_MS=80 \
ASR_TURN_SILENCE=1.0 \
ASR_FINAL_BEAM=false \
ASR_PORT=8000 \
python -m streaming_asr.server.app
```

**GPU** — the same, with:

```bash
ASR_PROVIDERS=CUDAExecutionProvider ASR_KEEPALIVE_SEC=5
```

The keep-alive matters: without it the first request after an idle gap costs
~670 ms instead of ~40 ms.

Check it came up as intended:

```bash
curl -s localhost:8000/health | python -m json.tool | head -20
```

`runtime` should read `transducer-tdt` and `decoder_backend`
`tdt + ctc-aux partials`.

## 8. Test it

```bash
python examples/client.py --url http://localhost:8000 stream --audio YOUR_AUDIO.wav
python examples/client.py --url http://localhost:8000 mic
python examples/client.py --url http://localhost:8000 batch --audio YOUR_AUDIO.wav
```

Read the two latency figures differently:

* `speech_to_first_partial` — responsiveness.
* `first_partial_latency` — counts from the first audio byte, so it includes
  however long you sat silent before speaking. On a microphone that is mostly
  *you*, not the service.

## 9. Optional: INT8

2.8× smaller, ~1.2× faster end to end, 0.00 % drift measured on Hindi (§6.11).
CPU only — CUDA ignores it.

```bash
python -c "
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic('sravaani/sravaani_onnx/encoder-sravaani.onnx',
                 'sravaani/sravaani_onnx/encoder-sravaani-int8.onnx',
                 weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul'])
"
python tools/compare_quantized.py --seconds 35     # then read the passage aloud
```

**Verify before adopting.** It was byte-identical on Hindi here; a shared
5000-token vocabulary across 65 languages leaves thin per-language margins, so
check your own language. To use it, rename it over `encoder-sravaani.onnx`.

## 10. Verify the install

```bash
python -m pytest tests -q -m "not slow"
```

Expect **373 passed, 1 skipped**. Fewer means an optional dependency is
missing — Silero tests skip silently without `silero-vad`, which is easy to
miss.

---

## Tuning, in order of effect

| variable | default | effect |
|---|---|---|
| `ASR_SEGMENT_SILENCE` | 0.5 | **largest single latency term.** 0.2 is safe with Silero, risks mid-phrase cuts on energy |
| `ASR_VAD` | `energy` | `silero` removes the per-microphone threshold and permits the above |
| `ASR_CHUNK_MS` | 160 | 80 halves granularity; costs more partials, so needs the headroom |
| `ASR_MIN_SEGMENT_SPEECH` | 0.2 | speech required before the first partial |
| `ASR_KEEPALIVE_SEC` | 5 | GPU only; 0 disables |
| `ASR_ENERGY_THRESHOLD` | 0.005 | energy detector only; specific to microphone and room |
| `ASR_MAX_CONCURRENT_STREAMS` | 4 | admission cap. Size from measurement, not RTF |

## When something looks wrong

**Wrong script** (Telugu for Hindi): expected. One shared vocabulary across 65
languages with no language conditioning at inference. Not fixable by config —
see the SLM discussion in `docs/TODO.md`.

**Segments splitting mid-phrase**: `ASR_SEGMENT_SILENCE` too low for the
detector. Raise it, or switch to `ASR_VAD=silero`.

**First request slow, later ones fine**: GPU downclocking. Set
`ASR_KEEPALIVE_SEC=5`, or use CPU.

**Latency fine on files, bad on a microphone**: compare
`speech_to_first_partial`, not `first_partial_latency`. If it is genuinely high,
`python tools/mic_onset.py --seconds 4` shows per-chunk energy beside what the
model decoded.
