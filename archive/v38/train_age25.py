from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from speechlab.age25 import GROUPS, WIDTH, Classifier, Extractor
from speechlab.common import save_json
from speechlab.dataset import identifiers, load_audio, split
from speechlab.offline import isolate
from speechlab.router import digest
from speechlab.splits import training_rows
from qa.compare_dev import DEV, SPOKEN, check_split, fingerprint, reference
from qa.verify_results import require

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"


def group(row):
    who = row["who"]
    age = (
        "child"
        if who.startswith("ребенок")
        else {"взрослый": "adult", "подросток": "teen"}[who]
    )
    return GROUPS.index(row["lang"] + "/" + age)


def partition(task):
    reference(task)
    train, valid = split(
        training_rows(task / "data/dev", MODELS / "speechocean_train.txt"), 51, 0.15
    )
    check_split({r["id"] for r in valid}, 214, DEV)
    require(len(train) == 1210 and len(valid) == 214, "Unexpected age split")
    seen = set().union(*(identifiers(r) for r in train))
    require(not any(seen & identifiers(r) for r in valid), "Age train and dev overlap")
    return [r for r in train if r["kind"] in SPOKEN], valid


def describe(rows):
    items = [r for r in rows if r["kind"] in SPOKEN]
    result = {}
    for i, name in enumerate(GROUPS):
        members = [r for r in items if group(r) == i]
        result[name] = {
            "items": len(members),
            "speakers": len({r["speaker"] for r in members}),
        }
    return result


def folds(rows):
    pending = rows
    sets = []
    for k in (4, 3, 2):
        pending, chosen = split(pending, 513 + k, 1 / k)
        sets.append(chosen)
    for chosen in [*sets, pending]:
        keys = {r["id"] for r in chosen}
        test = np.array([r["id"] in keys for r in rows])
        known = set().union(*(identifiers(r) for r in chosen))
        require(
            not any(known & identifiers(r) for r in rows if r["id"] not in keys),
            "Fold overlap",
        )
        yield test


def fit(x, y, mix, ridge):
    if not (0 <= mix <= 1 and np.isfinite(ridge) and ridge > 0):
        raise ValueError("Invalid regularization")
    if not np.isfinite(x).all() or x.shape != (len(y), WIDTH):
        raise ValueError("Invalid age training inputs")
    counts = np.bincount(y, minlength=4)
    if not counts.min() or len(counts) != 4:
        raise ValueError("Expected four age strata")
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    z = np.clip((x - center) / scale, -5, 5)
    w = np.sqrt(
        np.repeat(
            [mix / 2560, (1 - mix) * 0.8 / 96, (1 - mix) * 0.2 / 8], [2560, 96, 8]
        )
    )
    design = np.column_stack((z * w, np.ones(len(x))))
    kernel = design @ design.T
    kernel[np.diag_indices(len(y))] += ridge * counts[y] * 4 / len(y)
    coefficients = design.T @ solve(kernel, np.eye(4)[y], assume_a="pos")
    return Classifier(
        {
            "center": center,
            "scale": scale,
            "weight": w[:, None] * coefficients[:-1],
            "bias": coefficients[-1],
        }
    )


def calibrate(x, y, rows):
    splits = list(folds(rows))
    require((np.sum(splits, axis=0) == 1).all(), "Bad age fold coverage")
    labels = np.array(["adult", "teen", "adult", "child"])
    runs = []
    for mix in (0.85, 0.55, 1.0, 0.0):
        for ridge in (0.1, 1.0, 4.0):
            predictions = np.zeros((len(y), 4))
            for held in splits:
                model = fit(x[~held], y[~held], mix, ridge)
                predictions[held] = model.scores(x[held])
            for bonus in (0.0, -0.08, 0.08):
                scores = predictions + np.array([bonus, 0, bonus, 0])
                matches = labels[scores.argmax(1)] == labels[y]
                recall = [float(matches[y == i].mean()) for i in range(4)]
                runs.append(
                    {
                        "mix": mix,
                        "ridge": ridge,
                        "adult_offset": bonus,
                        "oof": float(np.mean(recall)),
                        "recall": dict(zip(GROUPS, recall, strict=True)),
                    }
                )
    best = max(runs, key=lambda v: v["oof"])
    final = fit(x, y, best["mix"], best["ridge"])
    final.parameters["bias"][[0, 2]] += best["adult_offset"]
    return final, {
        "selected": best,
        "trials": runs,
        "folds": [
            fingerprint(row["id"] for row, h in zip(rows, m, strict=True) if h)
            for m in splits
        ],
    }


def train(features, rows, weights, report):
    y = np.array([group(row) for row in rows])
    final, info = calibrate(np.array(features, dtype=np.float64), y, rows)
    weights.parent.mkdir(parents=True, exist_ok=True)
    with weights.open("xb") as f:
        np.savez(f, **final.parameters)
    save_json(
        report,
        {
            **info,
            "groups": describe(rows),
            "fit_examples": len(rows),
            "fit_sha256": fingerprint(row["id"] for row in rows),
            "validation_sha256": DEV,
            "weights_sha256": digest(weights),
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.weights.resolve() == args.report.resolve()
        or args.weights.exists()
        or args.report.exists()
    ):
        parser.error("Choose two distinct new output files")
    isolate()
    rows, _ = partition(args.task)
    extractor = Extractor(MODELS)
    features = [
        extractor(load_audio(args.task / "data/dev/mic" / (row["id"] + ".wav")))
        for row in rows
    ]
    train(features, rows, args.weights, args.report)


if __name__ == "__main__":
    main()
