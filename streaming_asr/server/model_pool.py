"""Process-wide model residency.

The whole point of running as a service: load once, serve many.

Three things are expensive to construct and must be shared across requests:

* the ONNX session (seconds to load; on GPU it also owns a CUDA arena, and a
  second session would double GPU memory for no benefit),
* the KenLM decoder (the LM binary is routinely gigabytes),
* the mel frontend's filterbank matrices.

Everything else is per-stream conversation state -- the rolling buffer, the
hypothesis tracker, the metrics -- and must **not** be shared, or two callers
would interleave into one transcript.

Thread-safety
-------------
``session.Run()`` is thread-safe in ONNX Runtime, so the engine is shared
directly. The final decoder is not assumed to be: flashlight's decoder holds
internal beam state, so calls are serialised behind a lock. That is an
acceptable trade because finalisation happens once per utterance, not per
chunk -- whereas cloning the decoder per request would mean re-reading the LM.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from streaming_asr.config import StreamingASRConfig
from streaming_asr.decoding.beam_ctc_lm import (
    BeamDecodeResult,
    FinalDecoder,
    build_final_decoder,
)
from streaming_asr.device import gpu_name, resolve_device
from streaming_asr.inference.onnx_engine import ONNXASREngine

logger = logging.getLogger(__name__)


class LockedFinalDecoder(FinalDecoder):
    """Serialises access to a decoder that is not known to be thread-safe."""

    def __init__(self, inner: FinalDecoder) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self.name = inner.name
        self.used_lm = inner.used_lm

    def decode(self, logits: np.ndarray) -> BeamDecodeResult:
        with self._lock:
            return self._inner.decode(logits)


@dataclass
class PoolStatus:
    ready: bool
    model_path: str
    runtime: str
    frontend_device: str
    providers: list[str]
    gpu: Optional[str]
    zero_copy: bool
    decoder_backend: str
    used_lm: bool
    subsampling_factor: Optional[int]
    vocab_size: int
    stateless_graph: bool
    load_seconds: float
    active_streams: int
    max_concurrent_streams: int
    total_model_calls: int


class ModelPool:
    """Holds the loaded model for the lifetime of the process."""

    def __init__(
        self,
        config: StreamingASRConfig,
        max_concurrent_streams: int = 4,
        transducer_dir: Optional[str] = None,
        keepalive_seconds: float = 5.0,
        record_dir: Optional[str] = None,
        record_partials: bool = False,
    ) -> None:
        started = time.perf_counter()
        self.config = config
        self.max_concurrent_streams = max_concurrent_streams
        self.recognizer = None
        self.engine = None
        self._keepalive = None
        self._keepalive_stop: Optional[threading.Event] = None
        self.record_dir = record_dir
        self.record_partials = record_partials
        self.placement = None
        self._final_decoder: Optional[FinalDecoder] = None

        if transducer_dir:
            # A transducer export is three graphs, not one, so there is no
            # single `onnx_model_path` and no CTC engine to build. The
            # recogniser owns all of it and is shared across streams: ORT
            # sessions are thread-safe for run(), and nothing else in it is
            # mutable per call.
            self._init_transducer(transducer_dir)
            self._active = 0
            self._active_lock = threading.Lock()
            self.load_seconds = time.perf_counter() - started
            self._warmup()
            self._start_keepalive(keepalive_seconds)
            logger.info("Transducer ready in %.2fs", self.load_seconds)
            return

        if not config.onnx_model_path:
            raise ValueError("onnx_model_path is required")
        logger.info("Loading model: %s", config.onnx_model_path)

        from streaming_asr_lite.factory import build_engine, describe_runtime

        if config.runtime == "lite":
            # No torch device to place: the frontend is an ONNX graph running on
            # the encoder's providers. Calling resolve_device() here would import
            # torch and defeat the point of this runtime -- as would importing
            # anything from streaming_asr.pipeline at module scope, which is how
            # this module spent a while quietly loading torch anyway.
            self.placement = None
            self.engine = build_engine(
                config, max_concurrent_streams=max_concurrent_streams
            )
        else:
            self.placement = resolve_device(config.device, config.providers)
            logger.info("Placement: %s", self.placement.describe())
            self.engine = build_engine(
                config,
                providers=self.placement.providers,
                max_concurrent_streams=max_concurrent_streams,
            )

        logger.info("Runtime: %s", describe_runtime(config, self.engine))

        # Build the final decoder eagerly. Deferring it would move a
        # multi-second KenLM load onto the first user's request instead of
        # startup, and hide a missing-file error until then.
        if config.final_beam_decode:
            self._final_decoder = LockedFinalDecoder(build_final_decoder(config))
            logger.info(
                "Final decoder: %s (lm=%s)",
                self._final_decoder.name, self._final_decoder.used_lm,
            )

        self._active = 0
        self._active_lock = threading.Lock()
        self.load_seconds = time.perf_counter() - started

        self._warmup()
        self._start_keepalive(keepalive_seconds)
        logger.info("Model ready in %.2fs", self.load_seconds)

    def _start_keepalive(self, interval: float) -> None:
        """Hold the GPU's clocks up while no stream is running.

        A CUDA card downclocks hard when idle, and the first inference after a
        gap runs at the idle clock. Measured on a GTX 1650 after 30 s idle:
        **671 ms against 39 ms hot**, with the SM clock at 360 MHz instead of
        1590. It decays over the next few calls as the clock ramps.

        ``_warmup`` cannot help: it runs once at startup, and by the time a
        caller arrives a minute later the card has long since dropped. This is
        exactly the shape of a conversational service -- mostly idle, so *every*
        real user arrives after a gap and pays it. It is also invisible to any
        benchmark that runs back to back, which is why it went unnoticed until
        a live microphone showed 1.4 s where a file showed 0.2 s.

        Measured recovery after 30 s idle, by ping interval: 8 s -> 277 ms,
        5 s -> 202 ms, 2 s -> 142 ms. 5 s is the default: most of the benefit
        at roughly 1% duty cycle.

        CPU providers do not behave this way, so this does not start for them.
        """
        if interval <= 0:
            return

        providers = (
            self.recognizer.engine.active_providers if self.recognizer is not None
            else self.engine.active_providers
        )
        if not any("CUDA" in p or "Tensorrt" in p or "ROCM" in p for p in providers):
            logger.info("keep-alive not needed on %s", ", ".join(providers))
            return

        self._keepalive_stop = threading.Event()
        self._keepalive = threading.Thread(
            target=self._keepalive_loop, args=(interval,),
            name="asr-keepalive", daemon=True,
        )
        self._keepalive.start()
        logger.info(
            "keep-alive every %.1fs while idle (a cold GPU costs ~670ms on the "
            "first request)", interval,
        )

    def _keepalive_loop(self, interval: float) -> None:
        # Short enough to be nearly free, long enough that the card registers
        # work. The result is discarded; only the clock matters.
        silence = np.zeros(int(0.32 * self.config.sample_rate), dtype=np.float32)
        complained = False

        while not self._keepalive_stop.wait(interval):
            if self.active_streams:
                continue  # real traffic is keeping it warm already
            try:
                if self.recognizer is not None:
                    self.recognizer.recognize_partial(silence)
                else:
                    self.engine.warmup(
                        n_mels=self.config.preprocessing.features,
                        n_frames=32, iterations=1,
                    )
            except Exception as exc:  # pragma: no cover - defensive
                # Never let this kill the thread or spam the log: it is a
                # latency optimisation, not a correctness requirement.
                if not complained:
                    logger.warning("keep-alive ping failed, continuing: %s", exc)
                    complained = True

    def _warmup(self) -> None:
        """Run the model once so the first request is not an outlier.

        ORT allocates arenas and autotunes CUDA kernels lazily; without this the
        first caller pays for it and sees a latency spike that has nothing to do
        with their audio.
        """
        # Not recorded: warm-up decodes silence, and a session directory per
        # restart containing nothing but a manifest is noise.
        pipeline = self.new_pipeline(record=False)
        pipeline.warmup(iterations=2)

    # ---- per-stream state ------------------------------------------------

    def _init_transducer(self, onnx_dir: str) -> None:
        from streaming_asr_transducer.recognizer import build_sravaani_recognizer

        logger.info("Loading transducer export from %s", onnx_dir)
        self.recognizer = build_sravaani_recognizer(
            onnx_dir=onnx_dir,
            vocabulary=self.config.ensure_blank_in_vocabulary(),
            providers=self.config.providers,
            frontend_path=self.config.frontend_path or "fixtures/frontend_128.onnx",
        )
        logger.info(
            "Transducer: providers=%s, partials on the %s head",
            self.recognizer.engine.active_providers,
            "auxiliary CTC" if self.recognizer.partials_use_ctc else "transducer",
        )

    def new_pipeline(self, record: bool = True):
        """Create an isolated pipeline sharing the loaded model.

        The engine and decoder are shared; all per-stream state is not.
        """
        from streaming_asr_lite.factory import build_pipeline

        if self.recognizer is not None:
            pipeline = build_pipeline(self.config, recognizer=self.recognizer)
        else:
            pipeline = build_pipeline(
                self.config, engine=self.engine, final_decoder=self._final_decoder
            )

        if self.record_dir and record:
            # Wrapped after construction rather than passed in, because the CTC
            # path builds its own recogniser internally. Doing it here covers
            # both, and gives each stream its own session directory -- the pool's
            # recogniser is shared, so wrapping that would interleave callers.
            from streaming_asr.recording import RecordingRecognizer, recording_context

            pipeline.recognizer = RecordingRecognizer(
                pipeline.recognizer,
                directory=self.record_dir,
                context=recording_context(self.config, pipeline.recognizer),
                save_partials=self.record_partials,
                sample_rate=self.config.sample_rate,
            )
        return pipeline

    # ---- admission control ----------------------------------------------

    def try_acquire(self) -> bool:
        """Reserve a stream slot, or refuse.

        Concurrency has to be capped. Rolling-window inference reprocesses each
        sample ``buffer/chunk`` times -- 25 at the reference operating point --
        so N concurrent streams cost 25N times real time. Past the limit,
        accepting another stream does not slow one caller down politely; it
        pushes *every* caller past real time at once and they all fall
        permanently behind.
        """
        with self._active_lock:
            if self._active >= self.max_concurrent_streams:
                return False
            self._active += 1
            return True

    def release(self) -> None:
        with self._active_lock:
            self._active = max(0, self._active - 1)

    @property
    def active_streams(self) -> int:
        with self._active_lock:
            return self._active

    # ---- introspection ---------------------------------------------------

    def status(self) -> PoolStatus:
        if self.recognizer is not None:
            engine = self.recognizer.engine
            return PoolStatus(
                ready=True,
                model_path=str(getattr(engine.encoder, "_model_path", "transducer")),
                runtime="transducer-tdt",
                frontend_device="onnx",
                providers=engine.active_providers,
                gpu=None,
                zero_copy=False,
                decoder_backend=(
                    "tdt + ctc-aux partials" if self.recognizer.partials_use_ctc
                    else "tdt"
                ),
                used_lm=False,
                # The encoder reports its own subsampling only after a forward
                # pass; it is a property of the export, not of the pool.
                subsampling_factor=None,
                vocab_size=len(self.config.ensure_blank_in_vocabulary()),
                stateless_graph=True,
                load_seconds=round(self.load_seconds, 3),
                active_streams=self.active_streams,
                max_concurrent_streams=self.max_concurrent_streams,
                total_model_calls=0,
            )

        report = self.engine.graph_report
        decoder = self._final_decoder
        return PoolStatus(
            ready=True,
            model_path=str(self.config.onnx_model_path),
            runtime=self.config.runtime,
            frontend_device=(
                "onnx" if self.placement is None else self.placement.torch_device
            ),
            providers=self.engine.active_providers,
            gpu=(
                gpu_name(self.placement.device_id)
                if self.placement is not None and self.placement.on_cuda else None
            ),
            # Under the lite runtime both the frontend and the encoder are ONNX
            # sessions on the same providers, so features never leave the device.
            zero_copy=(
                self.engine.on_cuda if self.placement is None
                else (self.placement.zero_copy_possible and self.engine.on_cuda)
            ),
            decoder_backend=decoder.name if decoder else "disabled",
            used_lm=bool(decoder and decoder.used_lm),
            subsampling_factor=self.engine.subsampling_factor,
            vocab_size=len(self.config.ensure_blank_in_vocabulary()),
            stateless_graph=report.is_stateless,
            load_seconds=round(self.load_seconds, 3),
            active_streams=self.active_streams,
            max_concurrent_streams=self.max_concurrent_streams,
            total_model_calls=self.engine.call_count,
        )

    def close(self) -> None:
        if self._keepalive_stop is not None:
            self._keepalive_stop.set()
        if self._keepalive is not None:
            # Bounded: the loop only ever waits on the stop event or runs one
            # short inference, so this cannot hang shutdown.
            self._keepalive.join(timeout=10.0)
        if self.engine is not None:
            self.engine.close()
