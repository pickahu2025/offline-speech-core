"""Replay a six-channel WAV or the fixed dev subset at real-time pace."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import benchmark
from speechlab.offline import isolate
from run_v19 import ROOT
from run_v19 import verify_models as verify_base


def verify_models(models):
    from speechlab.router import digest

    verify_base(models)
    expected = json.loads((ROOT / "validation/v20/training.json").read_text())["sha256"]
    if digest(models / "context20.npz") != expected:
        raise ValueError("Unexpected context weights")
    return expected


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--task", type=Path)
    source.add_argument("--wav", type=Path)
    parser.add_argument(
        "--mode",
        choices=(
            "background",
            "sync",
            "dual24",
            "cnn24",
            "early25",
            "late25",
            "hold25",
            "trimhold25",
            "pace26",
            "carry26",
            "briefcarry26",
        ),
        required=True,
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--emit", action="store_true")
    parser.add_argument(
        "--age",
        action="store_true",
        help="Run optional whole-clip voice classification after addressed turns in dual24",
    )
    args = parser.parse_args(argv)
    if args.age and args.mode != "dual24":
        parser.error("--age requires dual24")
    if args.emit and args.task:
        parser.error("--emit is for single WAV only")
    if args.out.exists() or args.out.is_symlink():
        parser.error("Use a new output directory")
    return args


def inputs(args, models):
    from speechlab.dataset import split
    from speechlab.splits import training_rows
    from qa import compare_dev as dev

    if args.wav:
        return [(args.wav.stem, args.wav)]
    task = args.task.resolve()
    dev.reference(task)
    folder = task / "data/dev"
    _, rows = split(training_rows(folder, models / "speechocean_train.txt"), 51, 0.15)
    dev.check_split({r["id"] for r in rows}, 214, dev.DEV)
    if len(rows) != 214:
        raise ValueError("Duplicate rows")
    return [(r["id"], folder / "mic" / (r["id"] + ".wav")) for r in rows]


def score(task, predictions, out):
    from speechlab.common import save_json, write_rows
    from qa import verify21

    control = ROOT / "validation/v20/ambient/predictions.csv"
    save_json(out / "quality.json", verify21.compare(task, control, predictions))
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        labels, _ = verify21.inputs(task, folder)
        rows, _ = verify21.decode(predictions.read_bytes(), control=False)
        valid = [labels[k] for k in sorted(rows)]
        write_rows(folder / "labels.csv", list(valid[0]), valid)
        verify21.official(folder, predictions.read_bytes())
        (folder / "metrics.json").replace(out / "metrics.json")


def replay(args, shard=0, count=1):
    isolate()
    from speechlab.common import PREDICTIONS, limit_cpu, save_json, write_rows
    from speechlab.pipeline import prediction
    from qa.stream19 import options

    limit_cpu()
    models = ROOT / "models"
    files = inputs(args, models)[shard::count]
    fingerprint = verify_models(models)
    options_list = options(models, "control") + ["--context20", "ambient"]
    if args.mode in {
        "dual24",
        "early25",
        "late25",
        "hold25",
        "trimhold25",
        "pace26",
        "carry26",
        "briefcarry26",
    }:
        options_list.extend(["--opening22", "dual"])
    pipe = benchmark.build_pipeline(benchmark.parse_args(options_list))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    spot = None
    if args.mode == "cnn24":
        from speechlab.spot24 import Spot
        from qa.ledger20 import file_hash, read

        path = models / "spot24.onnx"
        if file_hash(path) != read(ROOT / "validation/v24/fit.json")["sha256"]:
            raise ValueError("Unexpected CNN model")
        spot = Spot(path)
    age_model = None
    age_seconds = {}
    if getattr(args, "age", False):
        from time import perf_counter

        from speechlab.age25 import VoiceAge
        from speechlab.dataset import load_audio
        from qa.ledger20 import file_hash, read

        weights = models / "age25.npz"
        if (
            file_hash(weights)
            != read(ROOT / "validation/v25/age/fit.json")["weights_sha256"]
        ):
            raise ValueError("Unexpected age model")
        age_model = VoiceAge(models, weights)
    publications = {}
    traces = {}
    queues = {}

    def emit(msg):
        print(json.dumps(msg, ensure_ascii=False, allow_nan=False), flush=True)

    def forecasts():
        for key, path in files:
            callback = emit if args.emit else None
            if spot is not None:
                from speechlab.handoff24 import forecast, process

                turns, signals = process(pipe, path, spot, callback)
                queues[key] = pipe.background_stats
                publications[key] = signals
                traces[key] = pipe.trace
                yield forecast(key, turns, signals, pipe.gate)
                continue
            if args.mode in {
                "hold25",
                "trimhold25",
                "pace26",
                "carry26",
                "briefcarry26",
            }:
                turns = pipe.process_hold(
                    path,
                    emit=callback,
                    trim_pause=args.mode
                    in {"trimhold25", "pace26", "carry26", "briefcarry26"},
                    pace=args.mode in {"pace26", "carry26", "briefcarry26"},
                    carry=args.mode in {"carry26", "briefcarry26"},
                    brief_carry=args.mode == "briefcarry26",
                )
            elif args.mode in {"early25", "late25"}:
                turns = pipe.process_overlap(
                    path, emit=callback, early=args.mode == "early25"
                )
            elif args.mode == "background":
                turns = pipe.process_background(path, emit=callback)
                queues[key] = pipe.background_stats
            else:
                turns = pipe.process(path, emit=callback, realtime=True)
            traces[key] = pipe.trace
            row = prediction(key, turns, address=bool(pipe.boundary), gate=pipe.gate)
            if args.mode in {
                "dual24",
                "early25",
                "late25",
                "hold25",
                "trimhold25",
                "pace26",
                "carry26",
                "briefcarry26",
            }:
                from speechlab.language24 import fallback

                row = fallback(row, pipe.trace)
            if age_model is not None and row["addressed"] == "yes":
                started = perf_counter()
                row["age_group"] = age_model(load_audio(path))
                age_seconds[key] = perf_counter() - started
                if callback:
                    callback(
                        {
                            "type": "age",
                            "age_group": row["age_group"],
                            "elapsed_s": age_seconds[key],
                        }
                    )
            yield row

    predictions = out / "predictions.csv"
    write_rows(predictions, PREDICTIONS, forecasts())
    stats = pipe.stats()
    if age_model is not None:
        stats["age_after_asr"] = {
            "seconds_by_file": age_seconds,
            "included_in_asr_timing": False,
        }
    stats["context_weights_sha256"] = fingerprint
    from qa.compare_dev import fingerprint as split_hash

    if args.task:
        stats["split_sha256"] = split_hash(k for k, _ in files)
    from speechlab.common import quantiles

    total = [f + w for f, w in zip(pipe.front_ms, pipe.waiting_ms, strict=True)]
    stats["blocks"] = len(total)
    stats["over_50ms"] = sum(int(x > 50) for x in total)
    stats["front_with_queue_ms"] = quantiles(total)
    if args.mode in ("background", "cnn24", "early25"):
        stats.pop("front_cores", None)
    save_json(
        out / "profile.json",
        {**stats, "mode": args.mode, "realtime": True, "queues": queues},
    )
    save_json(out / "events.json", traces)
    if spot is not None:
        save_json(out / "signals.json", publications)
    if args.task and count == 1:
        score(args.task.resolve(), predictions, out)


if __name__ == "__main__":
    replay(parse_args())
