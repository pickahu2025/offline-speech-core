from __future__ import annotations

import argparse
from pathlib import Path

from speechlab.offline import isolate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, default=Path("speechlab-speech-test"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    isolate()
    import numpy as np

    from speechlab.recognition import RussianCTC
    from speechlab.router import BASE, GRAPH, prepare_graph, summarize

    prepare_graph(args.models)
    x = np.random.default_rng(23).normal(0, 0.025, 48000).astype("f")
    expected = RussianCTC(args.models / BASE, 1).infer(x)[0]
    outputs = RussianCTC(args.models / GRAPH, 1).infer(x)
    np.testing.assert_allclose(outputs[0], expected, atol=0.001, rtol=0.0001)
    print("Validated CTC output. Descriptor:", summarize(outputs).shape, flush=True)
    if args.fit:
        from speechlab.fit_router import extract, fit

        fit(extract(args.task, args.models, args.jobs), args.models / "router.npz")


if __name__ == "__main__":
    main()
