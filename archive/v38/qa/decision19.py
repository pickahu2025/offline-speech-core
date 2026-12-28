"""Reproduce the v19 development decision using only saved dev measurements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from speechlab.common import save_json
from speechlab.router import digest
from qa.challenge18 import DEV, HASHES
from qa.compare19 import profile_check
from qa.stream19 import MIXES
from run_v19 import ROOT, VARIANTS

TRACKS = (
    *MIXES,
    "rapid",
    "robot_only",
    "background_only",
    "side_talk",
    "background_robot",
)
HERE = ROOT / "validation/v19"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_run(folder, name, model):
    profile = read(folder / "profile.json")
    require(
        profile["enhance19_model"] == model
        and profile["enhance19"] == ("off" if name == "control" else name),
        "Unexpected filter",
    )
    require(
        profile["scene_mode"] == "both"
        and profile["rescue18"] == "off"
        and profile["split_sha256"] == DEV,
        "Unexpected profile",
    )
    profile_check(profile, control=name == "control")
    ids = {}
    measurements = {}
    for filename, expected in [
        ("stream.json", set(TRACKS)),
        ("sparse.json", {"sparse"}),
    ]:
        obj = read(folder / filename)
        require(
            obj["variant"] == name
            and obj["scene"] == "both"
            and obj["enhance19_model"] == model
            and obj["split_sha256"] == DEV,
            "Mixed profiles",
        )
        require(set(obj["streams"]) == expected, "Incomplete experiment")
        require(
            obj["stop_grace_s"] == 0.8 and obj["levels_db"] == [0, 6, 12],
            "Different scoring protocol",
        )
        if filename == "sparse.json":
            require(obj["scorer_sha256"] == HASHES, "Unexpected scorer")
        for field in ("robot_sha256", "quiet_sha256"):
            require(
                ids.setdefault(field, obj[field]) == obj[field], "Mismatched sources"
            )
        for track, s in obj["streams"].items():
            ids[track] = s["sha256"]
            measurements[track] = s
    for track in (*MIXES, "rapid"):
        s = measurements[track]
        require(
            s["words"] == 205
            and s["utterances"] == 42
            and s["stop_clock"]["positives"] == 5,
            "Different dialog",
        )
        require(
            s["errors"]
            == sum(s[k] for k in ("deletions", "substitutions", "insertions")),
            "Invalid word counts",
        )
    sparse = measurements["sparse"]
    official = sparse["official"]
    require(
        official["n"] == 205
        and official["on"] == 94
        and sparse["windows"]["expanded"]["errors_with_extra"] == official["err"],
        "Different sparse dialog",
    )
    return ids, measurements


def counts(s):
    neg = [s[key] for key in ("robot_only", "background_only", "background_robot")]
    return {
        "mixes": [s[k]["errors"] for k in MIXES],
        "total": sum(s[k]["errors"] for k in MIXES),
        "stop": sum(s[k]["stop_clock"]["before_next_issue"] for k in MIXES),
        "mixes_false": sum(s[k]["stop_clock"]["false"] for k in MIXES),
        "rapid_false": s["rapid"]["stop_clock"]["false"],
        "side_false": s["side_talk"]["stop_events"],
        "sparse_hits": s["sparse"]["stop_clock"]["hits"],
        "rapid": s["rapid"]["errors"],
        "rapid_stop": s["rapid"]["stop_clock"]["before_next_issue"],
        "sparse": s["sparse"]["official"]["err"],
        "sparse_overlap": s["sparse"]["official"]["oerr"],
        "sparse_strict": s["sparse"]["windows"]["strict"]["errors_with_extra"],
        "sparse_false": s["sparse"]["stop_clock"]["false"],
        "background": sum(item["words"] for item in neg),
        "background_stop": sum(item["stop_events"] for item in neg),
        "side": s["side_talk"]["addressed_texts"],
    }


def reject(a, b):
    reasons = []
    for key in (
        "addressed",
        "all_words",
        "total",
        "rapid",
        "sparse",
        "sparse_overlap",
        "background",
        "background_stop",
        "side",
        "false",
        "sparse_false",
        "mixes_false",
        "rapid_false",
        "side_false",
        "issued_false",
    ):
        if b[key] > a[key]:
            reasons.append(key)
    if any(v > u for u, v in zip(a["mixes"], b["mixes"], strict=True)):
        reasons.append("mixes")
    for key in ("hits", "stop", "rapid_stop", "sparse_hits", "early", "issued"):
        if b[key] < a[key]:
            reasons.append(key)
    if (
        b["addressed"] == a["addressed"]
        and b["total"] == a["total"]
        and b["sparse"] == a["sparse"]
    ):
        reasons.append("no_gain")
    return reasons


def compute(root):
    model = digest(ROOT / "models/enhance19.npz")
    require(
        model == read(ROOT / "configs/v19.json")["enhance19.npz"], "Mismatched model"
    )
    rows = {}
    anchor = None
    for name in VARIANTS:
        ids, streams = verify_run(
            root / name, name, None if name == "control" else model
        )
        if name == "control":
            anchor = ids
        require(ids == anchor, "Not paired audio")
        rows[name] = counts(streams)
    for name in VARIANTS[1:]:
        p = read(root / name / "pairs.json")
        require(p["split_sha256"] == DEV, "Not the validation split")
        require(p["scorer_sha256"] == HASHES["metrics.py"], "Unknown prompt scorer")
        if name == "mask":
            require(
                not p["candidate"]["short_enhanced_segments"],
                "Unexpected short substitution",
            )
        for variant, tag, field in [
            ("control", "control", "before"),
            (name, "candidate", "after"),
        ]:
            folder = root / variant
            require(
                p[tag]["predictions_sha256"] == digest(folder / "predictions.csv"),
                "Predictions changed",
            )
            for file in ("metrics.json", "profile.json"):
                require(
                    p[tag]["sha256"][file] == digest(folder / file),
                    "Profile or metrics changed",
                )
            values = {}
            for key, source in (
                ("addressed", p["groups"]["all"]["word_errors"]),
                ("all_words", p["human"]["all"]["word_errors"]),
                ("side_errors", p["human"]["side"]["word_errors"]),
                ("echo", p["groups"]["echo"]["word_errors"]),
                ("early", p["commands"]["all"]["early"]["hits"]),
                ("issued", p["commands"]["all"]["issued"]["hits"]),
                ("issued_false", p["commands"]["all"]["issued"]["false_alarms"]),
                ("hits", p["groups"]["all"]["hits"]),
                ("false", p["groups"]["all"]["false_stops"]),
            ):
                values[key] = source[field]
            row = rows[variant]
            require(
                all(row.get(k, v) == v for k, v in values.items()), "Different baseline"
            )
            row.update(values)
        rows[name]["rejected_for"] = reject(rows["control"], rows[name])
    eligible = [k for k in VARIANTS[1:] if not rows[k]["rejected_for"]]
    selected = min(
        eligible,
        key=lambda v: (rows[v]["addressed"], rows[v]["total"], rows[v]["sparse"]),
        default="control",
    )
    settings = read(ROOT / "validation/v17/experiments.json")["settings"]
    settings.update(
        rescue18="off",
        rescue18_model=None,
        enhance19="off" if selected == "control" else selected,
        enhance19_model=None if selected == "control" else model,
    )
    return {
        "selected": selected,
        "settings": settings,
        "dev": rows,
        "audio_sha256": anchor,
        "independent_evaluation": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = compute(args.root)
    if args.out:
        save_json(args.out, result)
    print(json.dumps(result["dev"], indent=2))
    print("Selected", result["selected"])
