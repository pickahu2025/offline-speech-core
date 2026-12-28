from __future__ import annotations

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from speechlab.offline import isolate


def prepare(models, secondary, task, graph, jobs):
    from speechlab.bilingual import PARAKEET
    from speechlab.comparison import partition_id
    from speechlab.dataset import split
    from speechlab.fit_language import DEV
    from speechlab.fit_parakeet import init, record
    from speechlab.parakeet import expose
    from speechlab.splits import training_rows
    from speechlab.targets import Vocabulary

    folder = task / "data/dev"
    tr, va = split(training_rows(folder, models / "speechocean_train.txt"), 51, 0.15)
    if partition_id(va) != DEV or len(tr) != 1210:
        raise ValueError("Unexpected validation partition")
    examples = [
        r for r in tr if r["lang"] == "en" and r["kind"] in {"sentence", "command"}
    ]
    if len(examples) != 288:
        raise ValueError("Unexpected English training set")
    expose(models / PARAKEET, graph)
    vocab = Vocabulary(models / PARAKEET / "tokens.txt")
    samples = []
    with ProcessPoolExecutor(
        jobs, initializer=init, initargs=(models, secondary, folder, graph)
    ) as pool:
        iterator = pool.map(record, enumerate(examples, 51), chunksize=2)
        for i, (r, views) in enumerate(zip(examples, iterator, strict=True), 1):
            for logp, frames in views:
                target = vocab.targets(r["text"], logp)
                if target:
                    samples.append((logp, frames, target))
            if i % 20 == 0 or i == len(examples):
                print("utterances", i, len(examples), flush=True)
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--sentence-models", type=Path, required=True)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    isolate()
    if args.out.exists() or not 1 <= args.jobs <= 5:
        parser.error("Use a new output directory and 1..5 workers")
    import importlib.util

    if not importlib.util.find_spec("kaldi_native_fbank"):
        parser.error("Install requirements-adapter.txt for training")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        data = prepare(
            args.models,
            args.sentence_models,
            args.task,
            Path(temp) / "features.onnx",
            args.jobs,
        )
    from speechlab.ctc_train import fit

    print("CTC samples", len(data), "device", args.device, flush=True)
    fit(data, args.out, args.device)


if __name__ == "__main__":
    main()
