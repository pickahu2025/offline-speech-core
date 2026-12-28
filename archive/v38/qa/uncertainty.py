from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

from speechlab.common import save_json
from qa.compare_dev import DEV, benchmark, read, reference, require, stress


def upper_if_zero(n, alpha=0.05):
    if n <= 0 or not 0 < alpha < 1:
        raise ValueError("Invalid sample size or significance level")
    return -math.expm1(math.log(alpha) / n)


def wilson(successes, n):
    if not 0 <= successes <= n or n == 0:
        raise ValueError("Invalid counts")
    p = successes / n
    z = NormalDist().inv_cdf(0.975)
    width = z * math.sqrt(n * p * (1 - p) + z * z / 4)
    center = successes + z * z / 2
    return {
        "hits": successes,
        "n": n,
        "interval": [
            max(0, (center - width) / (n + z * z)),
            min(1, (center + width) / (n + z * z)),
        ],
    }


def paired(rows, seed=1616, rounds=10000):
    import numpy as np

    stats = defaultdict(lambda: np.zeros(3, dtype="i8"))
    for speaker, words, before, after in rows:
        require(
            bool(speaker) and words > 0 and min(before, after) >= 0,
            "Unexpected speaker or count",
        )
        stats[speaker] += (words, before, after)
    require(len(stats) > 1, "Not enough speakers")
    values = np.stack([stats[k] for k in sorted(stats)])
    n = len(values)
    rng = np.random.default_rng(seed)
    sums = rng.multinomial(n, [1 / n] * n, size=rounds) @ values
    differences = (sums[:, 2] - sums[:, 1]) * 100 / sums[:, 0]
    words, before, after = map(int, values.sum(0))
    return {
        "speakers": n,
        "words": words,
        "before": before,
        "after": after,
        "change_pp": 100 * (after - before) / words,
        "interval_pp": np.quantile(differences, [0.025, 0.975]).tolist(),
    }


def calculate(task, runs):
    labels, scorer = reference(task)
    a, b = [
        benchmark(runs / name, labels, scorer) for name in ("guarded", "filter_dev")
    ]
    x, y = [
        stress(read(runs / name), labels, scorer)
        for name in ("stress16.json", "wiener_pipe.json")
    ]

    def records(before, after):
        require(before.keys() == after.keys(), "Unpaired clips")
        for key, row in before.items():
            if row.words:
                yield labels[key]["speaker"], row.words, row.errors, after[key].errors

    alarms = [v for v in a.values() if not v.positive]
    require(
        not any(v.detected for v in alarms), "Expected zero development false alarms"
    )
    number = len(alarms)
    positives = [v for v in a.values() if v.positive]
    return {
        "split": DEV,
        "bootstrap_draws": 10000,
        "seed": 1616,
        "dev": paired(records(a, b)),
        "stress": paired(
            row
            for group in ("playback", "minus6", "minus12")
            for row in records(x[group], y[group])
        ),
        "stop_recall": wilson(sum(v.detected for v in positives), len(positives)),
        "false_alarms": {
            "negative_clips": number,
            "upper_if_independent_95": upper_if_zero(number),
            "minimum_for_1pct": math.ceil(math.log(0.05) / math.log(0.99)),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save_json(args.out, calculate(args.task, args.runs))
