"""Portable, standard-library experiment register for the SpeechLab project."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AREAS = {
    "asr": "Распознавание",
    "echo": "Эхо и помехи",
    "endpoint": "Границы речи",
    "stop": "Команды",
    "tts": "Синтез",
    "language": "Язык",
    "performance": "Скорость",
    "evaluation": "Оценка",
}
DECISIONS = {
    "keep": "Принято тогда",
    "partial": "Частично",
    "reject": "Отклонено",
    "reference": "Контроль",
    "unverified": "Мало данных",
}
CARD_FIELDS = ("id", "area", "title", "hypothesis", "result", "decision", "revisit")
MEASURES = (
    "WER ru <",
    "WER en accented",
    "WER ru teens",
    "WER en children",
    "stop recall @",
    "stop false alarms",
    "end -> text",
    "language accuracy",
)
FORMAT = 1


def ensure(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(obj):
    return (
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        + "\n"
    )


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize(value):
    clean = unicodedata.normalize("NFKC", value).casefold().replace("ё", "е")
    return " ".join(re.findall(r"[a-zа-я0-9]+", clean))


def local(root, name):
    ensure(
        isinstance(name, str) and name and "\\" not in name,
        "Expected relative file name",
    )
    path = root / name
    ensure(
        not Path(name).is_absolute()
        and ".." not in Path(name).parts
        and path.resolve().is_relative_to(root.resolve())
        and path.is_file()
        and not path.is_symlink(),
        f"Missing or nonlocal evidence {name}",
    )
    return path


def cards(root):
    folder = root / "experiments"
    sources = [folder / "history.json", *sorted(folder.glob("v[0-9]*.json"))]
    items = []
    for src in sources:
        batch = read(src)
        ensure(isinstance(batch, list) and batch, f"Empty record set {src.name}")
        for entry in batch:
            ensure(
                isinstance(entry, dict) and type(entry.get("version")) is int,
                "Invalid card",
            )
            ensure(
                entry["version"] < 20
                if src.name == "history.json"
                else src.stem == f"v{entry['version']}" and entry["version"] >= 20,
                "Wrong version file",
            )
        items.extend(batch)
    seen = set()
    for entry in items:
        ensure(
            isinstance(entry, dict)
            and all(
                isinstance(entry.get(k), str) and entry[k].strip() for k in CARD_FIELDS
            ),
            "Incomplete experiment",
        )
        key = entry["id"]
        ensure(
            re.fullmatch(r"v[1-9][0-9]*-[a-z0-9]+(-[a-z0-9]+)*", key)
            and key.startswith(f"v{entry.get('version')}-")
            and type(entry.get("version")) is int,
            f"Invalid ID {key}",
        )
        ensure(key not in seen, f"Duplicate ID {key}")
        seen.add(key)
        ensure(
            entry["area"] in AREAS and entry["decision"] in DECISIONS,
            f"Unknown classification {key}",
        )
        refs = entry.get("evidence")
        ensure(type(refs) is list and refs, f"Missing evidence {key}")
        for ref in refs:
            local(root, ref)
    earlier = []
    for entry in sorted(items, key=lambda row: row["version"]):
        priors = entry.get("prior", [])
        ensure(
            type(priors) is list and all(type(v) is str for v in priors),
            "Invalid predecessors",
        )
        if entry["version"] >= 20:
            matches = duplicates(
                earlier, entry["id"], entry["title"], entry["hypothesis"]
            )
            ensure(
                not matches or set(priors).intersection(matches),
                f"Possible repeat in {entry['id']} of {matches}. Specify prior and change.",
            )
        if priors:
            ensure(
                set(priors) <= {r["id"] for r in earlier}
                and normalize(entry.get("change", "")),
                f"Missing predecessor or change in {entry['id']}",
            )
        earlier.append(entry)
    return sorted(items, key=lambda row: -row["version"])


def duplicates(entries, key, title, hypothesis=""):
    return [
        row["id"]
        for row in entries
        if normalize(row["title"]) == normalize(title)
        or row["id"].split("-", 1)[1] == key.split("-", 1)[1]
        or (hypothesis and normalize(hypothesis) == normalize(row["hypothesis"]))
    ]


def predictions_hash(file, split):
    if not file.is_file():
        return None
    with file.open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(
            tuple(r[k] for k in ("id", "text", "lang", "addressed", "keywords"))
            for r in csv.DictReader(stream)
        )
    ensure(len(rows) == len({r[0] for r in rows}) == 214, "Wrong dev predictions")
    if split:
        ensure(
            hashlib.sha256("\n".join(row[0] for row in rows).encode()).hexdigest()
            == split,
            "Unexpected dev IDs",
        )
    return hashlib.sha256(dump(rows).encode()).hexdigest()


def inventory(root):
    runs = []
    seen = {}
    predictions = {}
    directory = root / "validation"

    def order(file):
        parts = file.relative_to(directory).parts
        version = int(parts[0][1:]) if re.fullmatch("v[0-9]+", parts[0]) else 3
        return version, "selected" in parts, parts

    for path in sorted(directory.rglob("profile.json"), key=order):
        metric = path.with_name("metrics.json")
        if not metric.is_file():
            continue
        name = path.parent.relative_to(directory).as_posix()
        config = read(path)
        scores = read(metric)
        ensure(
            scores["n_labels"] == scores["n_pred"] == 214 and not scores["missing"],
            f"Unexpected dev protocol {name}",
        )
        pair = (file_hash(path), file_hash(metric))
        split = config.get("split_sha256")
        predicted = predictions_hash(path.with_name("predictions.csv"), split)
        values = [
            next(
                (
                    item["value"]
                    for key, item in scores["summary"].items()
                    if key.startswith(prefix)
                ),
                None,
            )
            for prefix in MEASURES
        ]
        runs.append(
            {
                "name": name,
                "profile_hash": pair[0],
                "metrics_hash": pair[1],
                "split": split,
                "values": values,
                "same_files": seen.get(pair),
                "outputs_hash": predicted,
                "same_outputs": predictions.get((split, predicted))
                if predicted and split
                else None,
            }
        )
        seen.setdefault(pair, name)
        if predicted and split:
            predictions.setdefault((split, predicted), name)
    return runs


def build(root=ROOT):
    entries = cards(root)
    refs = sorted({name for row in entries for name in row["evidence"]})
    study = root / "validation/v21/scores/report.json"
    detail = {}
    if study.is_file():
        report = read(study)
        detail = {
            "study21": {
                key: report[key]
                for key in (
                    "results",
                    "eligible",
                    "eligible_clips",
                    "best_by_errors",
                    "screened",
                )
            }
        }
    screen = root / "validation/v22/screen.json"
    journal = root / "docs/69-log.md"
    if screen.is_file() and journal.is_file():
        detail["work22"] = {
            "screen": read(screen),
            "log": journal.read_text(encoding="utf-8"),
        }
    work = root / "validation/v23"
    if (work / "chain.json").is_file():
        detail["work23"] = {
            "timing": read(work / "timing.json"),
            "chain": read(work / "chain.json"),
            "oracle": read(work / "oracle.json")["groups"],
            "extra": read(work / "whole.json")["groups"],
            "log": (root / "docs/74-log.md").read_text(encoding="utf-8"),
        }
    latest = root / "validation/v24"
    if (latest / "dual-audit.json").is_file():
        detail["work24"] = {
            "language": read(latest / "language.json"),
            "cnn": read(latest / "handoff.json")["cnn"]["pooled"],
            "log": (root / "docs/81-log.md").read_text(encoding="utf-8"),
        }
    revision = root / "validation/v25"
    if (revision / "audit.json").is_file():
        detail["work25"] = {
            "report": read(revision / "audit.json"),
            "age": {
                k: v["official"]
                for k, v in read(revision / "age/report.json").items()
                if k in ("raw", "addressed")
            },
            "log": (root / "docs/88-log.md").read_text(encoding="utf-8"),
        }
    latest26 = root / "validation/v26"
    if (latest26 / "brief_audit.json").is_file():
        from qa.journal26 import collect

        detail["work26"] = collect(latest26)
    latest27 = root / "validation/v27"
    if (latest27 / "summary.json").is_file():
        from qa.journal27 import collect as collect27

        detail["work27"] = collect27(latest27)
    latest28 = root / "validation/v28"
    if all(
        (latest28 / name).is_file() for name in ("audit.json", "stop.json", "wpe.json")
    ):
        from qa.journal28 import collect as collect28

        detail["work28"] = collect28(latest28)
    latest29 = root / "validation/v29"
    if all(
        (latest29 / name).is_file()
        for name in ("audit.json", "stop.json", "adapt/comparison.json", "paired.json")
    ):
        from qa.journal29 import collect as collect29

        detail["work29"] = collect29(latest29)
    latest30 = root / "validation/v30"
    if all(
        (latest30 / name).is_file()
        for name in (
            "audit.json",
            "memory_audit.json",
            "pad_audit.json",
            "clock.json",
            "impact.json",
            "dialog.json",
            "end/fit.json",
            "memory/fit.json",
        )
    ):
        from qa.journal30 import collect as collect30

        detail["work30"] = collect30(latest30)
    latest31 = root / "validation/v31"
    if all(
        (latest31 / f"{variant}_{stage}.json").is_file()
        for variant in ("hold", "rolling")
        for stage in ("audit", "reuse")
    ):
        from qa.journal31 import collect as collect31

        detail["work31"] = collect31(latest31)
    latest32 = root / "validation/v32"
    if all(
        (latest32 / f"{name}.json").is_file()
        for name in ("union_audit", "uni", "nemo", "coverage", "windows")
    ):
        from qa.journal32 import collect as collect32

        detail["work32"] = collect32(latest32)
    latest33 = root / "validation/v33"
    if all(
        (latest33 / f"{name}.json").is_file()
        for name in (
            "audit",
            "branches",
            "windows",
            "bands",
            "consensus_audit",
            "persistence",
        )
    ):
        from qa.journal33 import collect as collect33

        detail["work33"] = collect33(latest33)
    latest34 = root / "validation/v34"
    if all(
        (latest34 / f"{name}.json").is_file()
        for name in ("audit", "fit/fit", "dialog", "transfer", "windows", "io", "gain")
    ):
        from qa.journal34 import collect as collect34

        detail["work34"] = collect34(latest34)
    latest35 = root / "validation/v35"
    if all(
        (latest35 / f"{name}.json").is_file()
        for name in (
            "audit",
            "fit/fit",
            "transfer",
            "dialog",
            "windows",
            "io",
            "mono",
            "phase",
            "penalty",
            "asymmetry",
            "probe",
        )
    ):
        from qa.journal35 import collect as collect35

        detail["work35"] = collect35(latest35)
    latest36 = root / "validation/v36"
    if all(
        (latest36 / f"{name}.json").is_file()
        for name in (
            "audit",
            "fit/fit",
            "control_fit/fit",
            "transfer",
            "dialog",
            "windows",
            "io",
            "control",
            "probe",
            "depth",
            "english",
            "replay",
        )
    ):
        from qa.journal36 import collect as collect36

        detail["work36"] = collect36(latest36)
    latest37 = root / "validation/v37"
    if all(
        (latest37 / (n + ".json")).is_file()
        for n in (
            "runtime",
            "lex_runtime",
            "dialog",
            "lex_dialog",
            "choices",
            "audit",
            "matrix",
        )
    ):
        from qa.journal37 import collect as collect37

        detail["work37"] = collect37(latest37)
    latest38 = root / "validation/v38"
    if all(
        (latest38 / (n + ".json")).is_file()
        for n in (
            "audit",
            "route_runtime",
            "stack_runtime",
            "interactions",
            "route_dialog",
            "stack_dialog",
            "boundaries",
        )
    ):
        from qa.journal38 import collect as collect38

        detail["work38"] = collect38(latest38)
    return {
        **detail,
        "format": FORMAT,
        "areas": AREAS,
        "decisions": DECISIONS,
        "records": entries,
        "runs": inventory(root),
        "files": {ref: file_hash(local(root, ref)) for ref in refs},
    }


def search(entries, query, area=None):
    words = normalize(query).split()
    matches = []
    for row in entries:
        if area and row["area"] != area:
            continue
        text = normalize(
            " ".join(
                [
                    *(row[k] for k in CARD_FIELDS),
                    AREAS[row["area"]],
                    *row.get("prior", []),
                    row.get("change", ""),
                    *row["evidence"],
                ]
            )
        )
        if all(word in text for word in words):
            matches.append(row)
    return matches


def preflight(entries, key, title, area, prior=None, change=None):
    ensure(area in AREAS and normalize(title), "Specify a title and an area")
    ensure(
        re.fullmatch(r"v[1-9][0-9]*-[a-z0-9]+(-[a-z0-9]+)*", key),
        "Expected a new versioned ID",
    )
    known = {row["id"]: row for row in entries}
    ensure(key not in known, f"Already recorded {key}")
    version = int(key[1:].split("-", 1)[0])
    ensure(
        version >= max((r["version"] for r in entries), default=20) and version >= 20,
        "Choose the current or a later version",
    )
    matches = duplicates(entries, key, title)
    if matches:
        ensure(
            prior in matches,
            "Possible repeat of "
            + ", ".join(matches)
            + ". Specify --prior and --change",
        )
    if prior or change:
        ensure(
            prior in known and change and normalize(change),
            "Specify a known --prior and explain --change",
        )
    return {
        "id": key,
        "title": title,
        "area": area,
        "prior": [prior] if prior else [],
        "change": change or "",
    }


def render(data, template):
    serialized = (
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    ensure(template.count("@LEDGER@") == 1, "Bad ledger template")
    if "@WORK22@" in template:
        from qa.journal22 import overview
        from qa.journal23 import overview as current
        from qa.journal24 import overview as latest
        from qa.journal25 import overview as summary
        from qa.journal26 import overview as dialogs
        from qa.journal27 import overview as runtime
        from qa.journal28 import overview as early
        from qa.journal29 import overview as lazy
        from qa.journal30 import overview as timing
        from qa.journal31 import overview as speculate
        from qa.journal32 import overview as combined
        from qa.journal33 import overview as language_check
        from qa.journal34 import overview as postfilter
        from qa.journal35 import overview as array_filter
        from qa.journal36 import overview as teacher

        body = current(data.get("work23"), overview(data.get("work22")))
        body = latest(data.get("work24"), body)
        body = summary(data.get("work25"), body)
        body = dialogs(data.get("work26"), body)
        body = runtime(data.get("work27"), body)
        body = early(data.get("work28"), body)
        body = lazy(data.get("work29"), body)
        body = timing(data.get("work30"), body)
        body = speculate(data.get("work31"), body)
        body = combined(data.get("work32"), body)
        body = language_check(data.get("work33"), body)
        body = postfilter(data.get("work34"), body)
        body = array_filter(data.get("work35"), body)
        body = teacher(data.get("work36"), body)
        from qa.journal37 import overview as ranked

        body = ranked(data.get("work37"), body)
        from qa.journal38 import overview as combined38

        body = combined38(data.get("work38"), body)
        template = template.replace("@WORK22@", body)
    return template.replace("@LEDGER@", serialized)


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    for op in ("check", "build", "find", "plan"):
        sub = subs.add_parser(op)
        if op in ("check", "build"):
            sub.add_argument("--html", type=Path)
        if op == "find":
            sub.add_argument("query", nargs="?", default="")
        if op in ("find", "plan"):
            sub.add_argument("--area", choices=AREAS, required=op == "plan")
        if op == "plan":
            for k in ("id", "title", "prior", "change"):
                sub.add_argument("--" + k, required=k in ("id", "title"))
    args = parser.parse_args()
    folder = ROOT / "experiments"
    if args.command == "find":
        for row in search(cards(ROOT), args.query, args.area):
            print(row["id"], DECISIONS[row["decision"]], row["title"], sep=" · ")
            print(
                row["hypothesis"],
                *([", ".join(row["prior"]), row["change"]] if row.get("prior") else []),
                row["result"],
                row["revisit"],
                " ".join(row["evidence"]),
                sep="\n",
                end="\n\n",
            )
        return
    if args.command == "plan":
        rows = cards(ROOT)
        plan = preflight(rows, args.id, args.title, args.area, args.prior, args.change)
        print(dump(plan))
        for row in search(rows, "", args.area):
            print(row["id"], row["title"], row["decision"], sep=" · ")
        return
    data = build()
    target = folder / "index.json"
    html = (
        render(data, (folder / "template.html.in").read_text(encoding="utf-8"))
        if args.html
        else None
    )
    if args.command == "check":
        ensure(
            read(target) == data,
            "Ledger or evidence changed. Review before rebuilding.",
        )
        if html:
            ensure(
                args.html.read_text(encoding="utf-8") == html,
                "HTML does not match the register or template.",
            )
    else:
        target.write_text(dump(data), encoding="utf-8")
        if html:
            args.html.parent.mkdir(exist_ok=True, parents=True)
            args.html.write_text(html, encoding="utf-8")
    print(
        len(data["records"]),
        "decisions,",
        len(data["runs"]),
        "dev records,",
        len(data["files"]),
        "evidence files",
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
