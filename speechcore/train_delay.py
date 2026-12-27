"""Fit and evaluate a delay gate using exclusively procedural noise."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import expit

from .common import RATE
from .delay import FEATURES, LIMIT, MODEL, extract


def sample(rng, index, stress=False):
    lag = int(rng.integers(0, LIMIT + 1))
    size = RATE
    pole = rng.uniform(0.85, 0.98) if stress else rng.uniform(-0.4, 0.75)

    def noise():
        x = lfilter([1], [1, -pole], rng.normal(size=size))
        return x / x.std()

    def delayed(d):
        return np.pad(ref, (d, 0))[:size]

    ref = noise()
    level = 10 ** rng.uniform(-1.1, 0.55)
    echo = delayed(lag)
    group = index % 4
    if group == 1:
        other = (lag + int(rng.integers(40, 800))) % (LIMIT + 1)
        echo += rng.uniform(0.05, 0.5) * delayed(other)
    if group == 2:
        echo.fill(0)
    if group == 3:
        other = (lag + int(rng.integers(40, 800))) % (LIMIT + 1)
        echo[size // 2:] = delayed(other)[size // 2:]
    mic = noise() + level * echo
    candidate, vector = extract(mic, ref)
    stable = group < 2 and abs(candidate - lag) <= 2
    return vector, stable, group


def dataset(seed, count, stress=False):
    rng = np.random.default_rng(seed)
    rows = [sample(rng, i, stress) for i in range(count)]
    x, y, groups = map(np.asarray, zip(*rows))
    return np.column_stack([np.ones(count), x]), y.astype(float), groups


def fit():
    x, y, _ = dataset(2041, 1200)
    design = (x[:, 1:] - x[:, 1:].mean(0)) / x[:, 1:].std(0)
    z = np.column_stack([x[:, 0], design])

    def objective(w):
        logits = z @ w
        penalty = 0.5 * (w[1:] @ w[1:])
        loss = (np.logaddexp(0, logits) - y * logits).sum() + penalty
        gradient = z.T @ (expit(logits) - y) + np.r_[0, w[1:]]
        return loss, gradient

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    slope = result.x[1:] / x[:, 1:].std(0)
    intercept = result.x[0] - x[:, 1:].mean(0) @ slope
    return np.r_[intercept, slope].round(8)


def evaluate(weights, seed, stress=False):
    x, y, groups = dataset(seed, 400, stress)
    accepted = expit(x @ weights) >= 0.8
    usable = y.astype(bool)
    return {
        "usable_lags": int(usable.sum()),
        "accepted_usable": int((accepted & usable).sum()),
        "accepted_unusable": int((accepted & ~usable).sum()),
        "false_accepts_no_echo": int(accepted[groups == 2].sum()),
        "false_accepts_switch": int(accepted[groups == 3].sum()),
        "stable_within_two_samples": int(usable[groups < 2].sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    weights = fit()
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump({"features": FEATURES, "coefficients": weights.tolist()}, stream, indent=2)
            stream.write("\n")
    if MODEL.exists():
        stored = json.loads(MODEL.read_text(encoding="utf-8"))["coefficients"]
        print("Matches shipped weights within 1e-4:", np.allclose(weights, stored, atol=1e-4, rtol=0))
    for name, seed, stress in (("held_out", 3401, False), ("stress", 8203, True)):
        print(name, json.dumps(evaluate(weights, seed, stress)))


if __name__ == "__main__":
    main()
