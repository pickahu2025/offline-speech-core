"""Rescore two complete dev CSVs and verify paired quality changes without loading ASR."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from speechlab.common import PREDICTIONS, save_json
from qa import compare_dev as dev
from qa import context20, select17
from qa.verify_results import require, sha

ANCHORS = {
    "ed2b59529f4ace6430acd84ffcfca0d568c363ea62a3a9188c4f4665bfe53c0d": "control",
    "59fdcd1213fd7e077d7385baae1f81f7a6dba3046b8e744da767b186d878568d": "ambient",
}


def decode(raw, *, control):
    fingerprint = sha(raw)
    require(
        not control or fingerprint in ANCHORS,
        "Expected the original v20 control or ambient CSV",
    )
    require(b"\x00" not in raw, "Unexpected null byte")
    rows = select17.decode_rows(raw)
    require(
        next(iter(rows.values())).keys() == set(PREDICTIONS),
        "Unexpected prediction columns",
    )
    for row in rows.values():
        require(row["age_group"] in {"", "child", "teen", "adult"}, "Invalid age group")
        require(
            not row["keywords"] or all(x.strip() for x in row["keywords"].split(";")),
            "Blank keyword",
        )
    return rows, {
        "csv_only": True,
        "predictions_sha256": fingerprint,
        "v20_match": ANCHORS.get(fingerprint),
    }


def official(directory, raw):
    prediction = directory / "predictions.csv"
    prediction.write_bytes(raw.removeprefix(b"\xef\xbb\xbf"))
    result = directory / "metrics.json"
    result.unlink(missing_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "metrics.py",
            "labels.csv",
            prediction.name,
            "--json",
            result.name,
        ],
        cwd=directory,
        check=True,
        stdout=subprocess.DEVNULL,
        timeout=30,
    )
    metrics = dev.read(result)
    require(
        metrics["n_labels"] == metrics["n_pred"] == 214 and metrics["missing"] == 0,
        "Incomplete official evaluation",
    )
    return metrics


def inputs(task, directory):
    script = (task / "metrics.py").read_bytes()
    raw = (task / "data/dev/labels.csv").read_bytes()
    require(
        sha(script) == dev.SCORER and sha(raw) == dev.DEV_LABELS,
        "Unknown scorer or dev labels",
    )
    (directory / "metrics.py").write_bytes(script)
    data = directory / "data/dev"
    data.mkdir(parents=True)
    (data / "labels.csv").write_bytes(raw)
    return dev.reference(directory)


def signals(run, labels, scorer):
    result = {}
    for key, row in run.rows.items():
        lang = labels[key]["lang"]
        issued = {
            v[0] for kw in row["keywords"].split(";") if (v := scorer["norm"](kw, lang))
        }
        detected = (
            issued
            if row["keywords"].strip()
            else set(scorer["norm"](row["text"], lang))
        )
        result[key] = {
            "stop": bool(scorer["STOP"] & detected),
            "speechlab": bool(scorer["SPEECHLAB"] & detected),
            "issued": bool(scorer["STOP"] & issued),
        }
    return result


def commands(keys, labels, scorer, before, after):
    result = {}
    for name in ("stop", "issued", "speechlab"):
        words = scorer["SPEECHLAB" if name == "speechlab" else "STOP"]
        stats = {}
        for tag, truth in (("hits", True), ("false_alarms", False)):
            target = [k for k in keys if (labels[k]["keyword"] in words) == truth]
            values = select17.transition(
                *({k: s[k][name] for k in target} for s in (before, after))
            )
            for field in ("before", "after"):
                if tag == "false_alarms":
                    values[field + "_per_100"] = (
                        100 * values[field] / len(target) if target else None
                    )
                else:
                    values[field + "_recall"] = (
                        values[field] / len(target) if target else None
                    )
            stats[tag] = values
        result[name] = stats
    return result


def enrich(result, a, b, labels, scorer):
    groups = result["groups"]
    splits = defaultdict(list)
    cases = defaultdict(list)
    for k in sorted(labels):
        r = labels[k]
        cases["all"].append(k)
        cases["cond/" + r["condition"]].append(k)
        if k in a.edits:
            splits[r["lang"] + "/" + r["condition"]].append(k)
            if r["lang"] == "ru" and r["who"] != "подросток":
                splits["ru/adult"].append(k)
    for name, keys in splits.items():
        groups[name] = select17.summarize(
            a, b, keys, labels, groups["all"]["word_errors"]["words"]
        )
    groups["ru_teen"] = groups["ru/teen"]
    old, new = (signals(r, labels, scorer) for r in (a, b))
    result["commands"] = {
        name: commands(keys, labels, scorer, old, new) for name, keys in cases.items()
    }
    for name, field in (("stop", "hits"), ("stop", "false_alarms")):
        signals_group = result["commands"]["all"][name][field]
        check = groups["all"]["hits" if field == "hits" else "false_stops"]
        require(check.items() <= signals_group.items(), "Inconsistent stop counts")
    result["changes"] = {
        field: sum(a.rows[k][field] != b.rows[k][field] for k in labels)
        for field in ("text", "keywords", "lang", "addressed")
    }
    result["address_by_target"] = {
        name: select17.transition(
            *(
                {
                    k: r.rows[k]["addressed"] == "yes"
                    for k in labels
                    if labels[k]["addressed"] == truth
                }
                for r in (a, b)
            )
        )
        for name, truth in (("positive", "yes"), ("negative", "no"))
    }


def verify_official(result, metrics, field):
    context20.verify_metrics(result, metrics, field)
    require(
        all(
            round(v, 4) == metrics["addressed"][k]
            for k, v in result["addressed"][field].items()
        ),
        "Address score mismatch",
    )
    language = result["language_correct_including_noise"]
    require(
        language["n"]
        == metrics["language"]["n"]
        == metrics["language"]["answered"]
        == 193
        and round(language[field] / language["n"], 4)
        == metrics["language"]["accuracy"],
        "Language score mismatch",
    )
    noise = result["background_text"]
    require(
        noise["n"] == metrics["phantom_text"]["items"] == 31
        and noise[field] == metrics["phantom_text"]["with_text"],
        "Unexpected background output",
    )


def compare(task, control, candidate):
    raw = (control.read_bytes(), candidate.read_bytes())
    original, trial = (
        decode(data, control=index == 0) for index, data in enumerate(raw)
    )
    require(original[0].keys() == trial[0].keys(), "Unpaired IDs")
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        all_labels, scorer = inputs(task, directory)
        labels = {k: all_labels[k] for k in sorted(original[0])}
        with (directory / "labels.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(next(iter(labels.values()))))
            writer.writeheader()
            writer.writerows(labels.values())
        a, b = (
            select17.Run(rows, *select17.score(labels, rows, scorer), None, metadata)
            for rows, metadata in (original, trial)
        )
        require(
            len(a.edits) == 162 and sum(x.words for x in a.items.values()) == 725,
            "Wrong speech coverage",
        )
        result = select17.compare(a, b, labels)
        enrich(result, a, b, labels, scorer)
        for field, data in zip(("before", "after"), raw, strict=True):
            metrics = official(directory, data)
            verify_official(result, metrics, field)
    result["timing_measured"] = False
    result["official_rescore"] = True
    return result


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False)


def verify_saved(task, control, candidate, report):
    stored = dev.read(report)
    actual = compare(task, control, candidate)
    require(
        canonical(stored) == canonical(actual),
        "Saved report differs from the recomputed result",
    )
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("task", "control", "candidate"):
        parser.add_argument("--" + name, type=Path, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path)
    target.add_argument("--check", type=Path)
    args = parser.parse_args()
    try:
        if args.check:
            verify_saved(args.task, args.control, args.candidate, args.check)
            print("Verified", args.check)
        else:
            require(
                not args.out.exists() and not args.out.is_symlink(),
                "Use a new report path or --check",
            )
            save_json(args.out, compare(args.task, args.control, args.candidate))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        csv.Error,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
