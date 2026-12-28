"""Assemble Python runtime sources, profile-specific model files and checksums."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Any

from speechlab.core.config import load_config
from speechlab.models import ModelRegistry
from speechlab.models.registry import digest

ROOT = Path(__file__).resolve().parents[1]
TOP = "speechlab-arm64"
Content = Path | bytes


def encode(obj: dict[str, Any]) -> bytes:
    return (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()


def collect(root: Path, profile: str) -> dict[str, Content]:
    cfg = root / "configs" / f"{profile}.toml"
    if cfg.is_symlink():
        raise ValueError("Unsafe config")
    config = load_config(cfg)
    if config.models != (root / "models").resolve():
        raise ValueError("ARM bundle requires local models")
    registry = ModelRegistry(root / "models")
    keys = registry.required_models(profile)
    files: dict[str, Content] = {}
    for key in keys:
        model = registry.resolve(key)
        files[model.relative_to(root).as_posix()] = model
    files["models/manifest.json"] = encode(
        {"schema_version": 1, "models": {key: registry.models[key] for key in keys}}
    )
    for p in (root / "src/speechlab").rglob("*.py"):
        files[p.relative_to(root / "src").as_posix()] = p
    files["configs/default.toml"] = cfg
    files["licenses/Silero-LICENSE.txt"] = root / "models/Silero-LICENSE.txt"
    files["licenses/model_licenses.md"] = root / "docs/model_licenses.md"
    files["README.md"] = root / "docs/deployment.md"
    files["requirements-runtime.txt"] = root / "requirements-runtime.txt"
    files["verify.py"] = root / "scripts/verify_arm.py"
    if not {"speechlab/cli.py", "speechlab/__main__.py"} <= files.keys():
        raise ValueError("Missing runtime entry point")
    for src in files.values():
        if isinstance(src, Path) and (
            not src.is_file()
            or src.is_symlink()
            or not src.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError(f"Expected regular local file: {src}")
    return files


def package(files: dict[str, Content], profile: str, output: Path) -> None:
    checksums = {
        k: digest(v) if isinstance(v, Path) else hashlib.sha256(v).hexdigest()
        for k, v in files.items()
    }
    manifest = encode(
        {"format": 1, "architecture": "aarch64", "profile": profile, "files": checksums}
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        try:
            with (
                gzip.GzipFile(
                    filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=1
                ) as compressed,
                tarfile.open(fileobj=compressed, mode="w|") as archive,
            ):
                for name, src in sorted({**files, "manifest.json": manifest}.items()):
                    info = tarfile.TarInfo(f"{TOP}/{name}")
                    if isinstance(src, Path):
                        info.size = src.stat().st_size
                        with src.open("rb") as data:
                            archive.addfile(info, data)
                    else:
                        info.size = len(src)
                        archive.addfile(info, io.BytesIO(src))
        except BaseException:
            output.unlink(missing_ok=True)
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", default="default", choices=("default", "raspberry_pi")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        files = collect(ROOT, args.profile)
        package(files, args.profile, args.output)
    except (ValueError, OSError, tarfile.TarError) as exc:
        parser.exit(1, f"Cannot build package: {exc}\n")
    print(f"{digest(args.output)}  {args.output}")


if __name__ == "__main__":
    main()
