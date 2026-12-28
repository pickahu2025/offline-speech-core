"""Shared paced inference path for single recordings, sessions and raw PCM."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = ("unified27", "stream27")


class PCMSource:
    def __init__(self, stream):
        self.stream = stream

    def __iter__(self):
        import numpy as np

        from .common import HOP

        stride = 6 * 2
        block_size = HOP * stride
        pending = bytearray()
        while True:
            chunk = self.stream.read(block_size - len(pending))
            if not chunk and not pending:
                return
            pending.extend(chunk)
            if chunk and len(pending) < block_size:
                continue
            if len(pending) % stride:
                raise ValueError("Incomplete six-channel sample")
            n = len(pending) // stride
            x = np.zeros((HOP, 6), dtype=np.float32)
            x[:n] = np.frombuffer(pending, dtype="<i2").reshape(n, 6) / np.float32(
                32768
            )
            yield x, n
            pending.clear()
            if not chunk:
                return


def build(models):
    import benchmark
    from run_v17 import asr_options, variant_args

    flags = [
        "--models",
        models,
        *asr_options(models),
        *variant_args(models, "both"),
        "--context20",
        "ambient",
        "--opening22",
        "dual",
    ]
    return benchmark.build_pipeline(benchmark.parse_args(list(map(str, flags))))


class Engine:
    def __init__(self, models, mode="unified27", *, with_stop=False):
        from run_v23 import verify_models

        from .common import limit_cpu

        if mode not in MODES:
            raise ValueError("Unknown runtime profile")
        limit_cpu()
        self.mode = mode
        self.fingerprint = verify_models(models)
        self.pipe = build(models)
        self.listener = None
        self.spot = None
        if with_stop:
            from .router import digest
            from .spot24 import Spot

            weights = models / "spot24.onnx"
            expected = json.loads((ROOT / "validation/v24/fit.json").read_text())[
                "sha256"
            ]
            if weights.is_symlink() or digest(weights) != expected:
                raise ValueError("Unexpected CNN model")
            self.spot = Spot(weights)
        if mode == "stream27":
            from .stream27 import StreamingFinal, english_model

            self.pipe.streaming_final = StreamingFinal(
                self.pipe.asr, english_model(models)
            )
            self.pipe.asr.streaming_final = self.pipe.streaming_final

    def process(self, path, emit=None, *, enable_stop=False):
        if enable_stop and self.spot is None:
            raise ValueError("Load stop model first")
        self.listener = None
        if self.spot is not None:
            from .stop27 import Listener

            self.listener = Listener(
                model=self.spot if enable_stop else None, emit=emit
            )
            emit = self.listener.forward
        return self.pipe.process_hold(
            path,
            trim_pause=True,
            pace=True,
            carry=True,
            brief_carry=True,
            emit=emit,
            listener=self.listener,
        )

    def row(self, key, turns):
        from .language24 import fallback
        from .pipeline import prediction

        return fallback(
            prediction(key, turns, address=True, gate=self.pipe.gate), self.pipe.trace
        )

    def stats(self):
        from .common import quantiles

        stats = self.pipe.stats()
        total = [
            f + w for f, w in zip(self.pipe.front_ms, self.pipe.waiting_ms, strict=True)
        ]
        if not total:
            raise ValueError("Empty recording")
        stats.update(
            mode=self.mode,
            context_weights_sha256=self.fingerprint,
            realtime=True,
            queues={},
            blocks=len(total),
            over_50ms=sum(int(x > 50) for x in total),
            front_with_queue_ms=quantiles(total),
        )
        if self.mode == "stream27":
            stats["stream27"] = dict(self.pipe.streaming_final.counts)
        return stats
