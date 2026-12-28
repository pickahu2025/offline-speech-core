from __future__ import annotations

import hashlib
from pathlib import Path

from .common import read_rows

TRAIN_SHA = "e83546f91fa7444547b8c690ef004ad514eee1f7066d38ec87f7a6c847c84737"


def eligible(row, train_ids):
    if row["split"] != "dev":
        raise ValueError("Only data/dev may be used to train the detector")
    sources = row["source"].split("|")
    return all(
        item.partition(":")[2] in train_ids
        for item in sources
        if item.partition(":")[0].lower() == "speechocean762"
    )


def training_rows(folder: Path, manifest: Path):
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != TRAIN_SHA:
        raise ValueError("Unexpected speechocean762 manifest")
    train_ids = {line.split()[0] for line in data.decode().splitlines() if line.strip()}
    rows = read_rows(folder / "labels.csv")
    chosen = [r for r in rows if eligible(r, train_ids)]
    print(
        f"dev: {len(chosen)} accepted, {len(rows) - len(chosen)} excluded", flush=True
    )
    return chosen
