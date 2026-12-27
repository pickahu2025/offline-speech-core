"""Download pinned external speech models only on explicit request."""

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

MANIFEST = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular model file at {path}")
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def verify(root, key):
    item = MANIFEST[key]
    if "folder" in item:
        model = root / item["folder"]
        if model.is_symlink() or not model.is_dir():
            raise ValueError(f"Missing model directory: {model}")
        entries = list(model.rglob("*"))
        files = {p.relative_to(model).as_posix() for p in entries if p.is_file()}
        if any(p.is_symlink() for p in entries) or files != set(item["files"]):
            raise ValueError(f"Unexpected files in {model}")
        for name, expected in item["files"].items():
            if digest(model / name) != expected:
                raise ValueError(f"Corrupt model file: {model / name}")
        return model
    model = root / item["name"]
    if digest(model) != item["sha256"]:
        raise ValueError(f"Corrupt model file: {model}")
    return model


def download(item, destination):
    remaining = item["bytes"]
    with urllib.request.urlopen(item["url"], timeout=120) as response, destination.open("xb") as dst:
        while remaining:
            block = response.read(min(remaining, 1024 * 1024))
            if not block:
                raise ValueError("Truncated model download")
            dst.write(block)
            remaining -= len(block)
        if response.read(1):
            raise ValueError("Model is larger than expected")
    if digest(destination) != item["sha256"]:
        raise ValueError("Model SHA-256 mismatch")


def fetch(root, key):
    item = MANIFEST[key]
    root.mkdir(parents=True, exist_ok=True)
    name = item.get("folder") or item["name"]
    target = root / name
    if target.exists() or target.is_symlink():
        return verify(root, key)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        staged = folder / name
        if "folder" in item:
            archive = folder / "model.zip"
            download(item, archive)
            with zipfile.ZipFile(archive) as package:
                for relative in item["files"]:
                    output = staged / relative
                    output.parent.mkdir(parents=True, exist_ok=True)
                    with package.open(f"{name}/{relative}") as src, output.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
        else:
            download(item, staged)
        verify(folder, key)
        if target.exists() or target.is_symlink():
            return verify(root, key)
        staged.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("fetch", "verify"))
    parser.add_argument("--group", choices=("asr", "tts", "all"), default="all")
    parser.add_argument("--lang", choices=("ru", "en", "both"), default="both")
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    action = fetch if args.operation == "fetch" else verify
    for key in MANIFEST:
        group, lang, *_ = key.split("_")
        if args.group in ("all", group) and args.lang in ("both", lang):
            print(f"{args.operation}: {key}", flush=True)
            try:
                print(action(args.models, key), flush=True)
            except (ValueError, OSError, zipfile.BadZipFile) as error:
                parser.error(str(error))


if __name__ == "__main__":
    main()
