"""Only the permitted sources contribute to either development partition."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections.abc import Iterable
from pathlib import Path

DEV = "a0bbbca6cb05347e2dda59578f69f0699b61fe14c03be029f0d5ff0db2037834"
DEV_LABELS = "204cc55ab872edddf710cc81dbbfe9252c4603dbf47ed2244075e293359ea933"
TRAIN_SHA = "e83546f91fa7444547b8c690ef004ad514eee1f7066d38ec87f7a6c847c84737"
PREDICTIONS = [
    "id",
    "text",
    "keywords",
    "keyword_s",
    "addressed",
    "lang",
    "age_group",
    "eos_s",
    "text_s",
]
SESSIONS = ["start_s", "end_s", "text"]
Row = dict[str, str]


def checked(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return data


def keyed(rows: Iterable[dict]) -> dict[str, dict]:
    result = {}
    for row in rows:
        key = row["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in result:
            raise ValueError("Invalid or duplicate recording ID")
        result[key] = row
    return result


def load_csv(data: bytes, delimiter: str = ",") -> dict[str, Row]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter=delimiter)
    return keyed(reader)


def csv_file(path: Path, columns: list[str], rows: Iterable[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def save(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")


def eligible(row: Row, train_ids: set[str]) -> bool:
    if row["split"] != "dev":
        raise ValueError("Only development data may enter partitioning")
    return all(
        item.partition(":")[2] in train_ids
        for item in row["source"].split("|")
        if item.partition(":")[0].lower() == "speechocean762"
    )


def identifiers(row: Row) -> set[str]:
    return {
        col + ":" + v
        for col in ("speaker", "source")
        for v in row[col].split("|")
        if v not in {"", "-"}
    }


def fingerprint(keys: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()


def split(
    rows: list[Row], seed: int = 51, ratio: float = 0.15
) -> tuple[list[Row], list[Row]]:
    parent: dict[str, str] = {}

    def root(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for key, row in keyed(rows).items():
        parent[key] = key
        for other in sorted(identifiers(row)):
            parent.setdefault(other, other)
            a, b = root(key), root(other)
            parent[max(a, b)] = min(a, b)
    train: list[Row] = []
    valid: list[Row] = []
    for row in rows:
        group = f"{seed}:{root(row['id'])}".encode()
        use_valid = (
            int.from_bytes(hashlib.sha256(group).digest()[:4], "big") / (2**32) < ratio
        )
        (valid if use_valid else train).append(row)
    if not train or not valid:
        raise ValueError("Empty partition")
    seen = set().union(*(identifiers(row) for row in train))
    if any(seen.intersection(identifiers(row)) for row in valid):
        raise ValueError("Overlapping sources or speakers")
    return train, valid


def partitions(task: Path, models: Path) -> tuple[list[Row], list[Row]]:
    manifest = models / "speechocean_train.txt"
    if not manifest.is_file():
        raise ValueError(
            "Missing development manifest. Run python scripts/prepare_models.py --profile dev"
        )
    data = checked(manifest, TRAIN_SHA)
    permitted = {line.split()[0] for line in data.decode().splitlines() if line.strip()}
    rows = load_csv(checked(task / "data/dev/labels.csv", DEV_LABELS))
    chosen = [r for r in rows.values() if eligible(r, permitted)]
    train, valid = split(chosen)
    if (len(rows), len(chosen), len(train), len(valid)) != (
        1661,
        1424,
        1210,
        214,
    ) or fingerprint(keyed(valid)) != DEV:
        raise ValueError("Unexpected development split")
    return train, valid


def recordings(
    task: Path, part: str, models: Path
) -> tuple[dict[str, Path], list[Row]]:
    if part == "dev":
        _, rows = partitions(task, models)
        return {r["id"]: task / "data/dev/mic" / (r["id"] + ".wav") for r in rows}, rows
    if part == "live":
        return {
            str(k): task / "live" / f"session_{k}" / "mic6.flac" for k in (1, 2)
        }, []
    if part != "test":
        raise ValueError("Unknown evaluation split")
    paths = sorted((task / "data/test/mic").glob("*.wav"))
    if len(paths) != 698:
        raise ValueError("Expected 698 test recordings")
    return {p.stem: p for p in paths}, []


def prompts(task: Path) -> dict[str, tuple[str, str]]:
    result: dict[str, tuple[str, str]] = {}
    for lang, count in (("ru", 35), ("en", 15)):
        rows = load_csv((task / "tts" / f"sentences_{lang}.tsv").read_bytes(), "\t")
        if len(rows) != count or result.keys() & rows.keys():
            raise ValueError("Unexpected TTS prompt set")
        result.update({key: (lang, r["text"]) for key, r in rows.items()})
    return result
