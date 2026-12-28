"""Verify an unpacked SpeechLab runtime before importing its modules."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path


def verify(folder: Path) -> int:
    manifest = folder / "manifest.json"
    if manifest.is_symlink():
        raise ValueError("Unexpected symlink in manifest")
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    files = meta["files"]
    if (
        meta["format"] != 1
        or meta["architecture"] != "aarch64"
        or not isinstance(files, dict)
    ):
        raise ValueError("Unknown runtime bundle")
    actual = set()
    for p in folder.rglob("*"):
        if p.is_symlink():
            raise ValueError(f"Symlink found: {p}")
        if p.is_dir() or p == manifest:
            continue
        if not p.is_file():
            raise ValueError(f"Nonregular file: {p}")
        name = p.relative_to(folder).as_posix()
        if "__pycache__" in p.parts and p.suffix == ".pyc":
            continue
        actual.add(name)
        if name not in files:
            raise ValueError(f"Unlisted file: {name}")
        with p.open("rb") as data:
            if hashlib.file_digest(data, "sha256").hexdigest() != files[name]:
                raise ValueError(f"SHA-256 mismatch: {name}")
    required = {
        "speechlab/__main__.py",
        "models/manifest.json",
        "configs/default.toml",
        "verify.py",
        "requirements-runtime.txt",
    }
    missing = (required | set(files)) - actual
    if missing:
        raise ValueError(f"Missing content: {sorted(missing)}")
    return len(files)


def main() -> None:
    try:
        count = verify(Path(__file__).resolve().parent)
    except (ValueError, KeyError, TypeError, OSError) as error:
        sys.exit(f"Verification failed: {error}")
    print(f"Verified {count} files. Host architecture: {platform.machine()}.")


if __name__ == "__main__":
    main()
