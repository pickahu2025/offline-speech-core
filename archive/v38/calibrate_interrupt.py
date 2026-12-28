from __future__ import annotations

import argparse
import json
from pathlib import Path

from speechlab.offline import isolate


def first_match(history, threshold, repeats):
    previous = ""
    count = 0
    for p in history:
        word = (
            p["word"]
            if min(p["family"], p["binary"]) >= 0.9 and p["confidence"] >= 0.5
            else ""
        )
        count = count + 1 if previous == word else 1
        previous = word
        if word and count >= repeats and p["speech"] >= 0.8 and p["stop"] >= threshold:
            return word
    return ""


def grid(rows, events):
    from speechlab.evidence import key
    from speechlab.recognition import STOP

    if len({r["id"] for r in rows}) != len(rows) or set(events) != {
        r["id"] for r in rows
    }:
        raise ValueError("Events differ from validation split")
    result = []
    for limit in (0.0, 0.2, 0.4, 0.6, 0.8):
        for repeats in (1, 2):
            hits = false = wrong_word = 0
            for row in rows:
                for segment in events[row["id"]]:
                    word = first_match(segment.get("probes", []), limit, repeats)
                    if word:
                        if row["keyword"] in STOP:
                            hits += 1
                            wrong_word += key(word) != key(row["keyword"])
                        else:
                            false += 1
                        break
            result.append(
                {
                    "minimum_duplex": limit,
                    "prefixes": repeats,
                    "hits": hits,
                    "wrong_key": wrong_word,
                    "false": false,
                }
            )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--shadow", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/kws_grid.json"))
    args = parser.parse_args()
    isolate()
    from speechlab.common import save_json
    from speechlab.comparison import partition_id
    from speechlab.dataset import split
    from speechlab.fit_language import DEV
    from speechlab.splits import training_rows

    _, valid = split(
        training_rows(args.task / "data/dev", args.models / "speechocean_train.txt"),
        51,
        0.15,
    )
    profile = json.loads((args.shadow / "profile.json").read_text())
    if (
        len(valid) != 214
        or partition_id(valid) != DEV
        or profile.get("split_sha256") != DEV
        or profile.get("interrupt") != "shadow"
    ):
        raise ValueError("Expected dev shadow output")
    events = json.loads((args.shadow / "events.json").read_text())
    save_json(args.out, {"split": DEV, "grid": grid(valid, events)})


if __name__ == "__main__":
    main()
