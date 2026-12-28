"""Validate the local model store without loading ASR, TTS or download clients."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


class ModelError(ValueError):
    """The configured model store cannot supply a verified resource."""


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(obj) != len(items):
        raise ModelError("Duplicate key in model manifest")
    return obj


def _relative(value: str) -> Path:
    path = Path(value)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != value
        or "\\" in value
        or ":" in value
    ):
        raise ModelError(f"Unsafe model location: {value!r}")
    return path


class ModelRegistry:
    def __init__(self, root: Path):
        self.root = Path(root).absolute()
        path = self.root / "manifest.json"
        if self.root.is_symlink() or path.is_symlink():
            raise ModelError("Expected a local model folder and manifest")
        try:
            doc = json.loads(
                path.read_text(encoding="utf-8"), object_pairs_hook=_unique
            )
            if doc["schema_version"] != 1:
                raise ModelError("Unsupported model manifest")
            self.models: dict[str, dict[str, Any]] = doc["models"]
            if not isinstance(self.models, dict) or not self.models:
                raise ModelError("Empty model manifest")
            paths = set()
            for key, record in self.models.items():
                if not re.fullmatch(r"[a-z][a-z_0-9]*", key):
                    raise ModelError(f"Unsafe model identifier: {key!r}")
                relative = _relative(record["path"])
                if relative in paths or relative.name == "manifest.json":
                    raise ModelError(f"Conflicting model path: {relative}")
                paths.add(relative)
                if not (
                    isinstance(record["profiles"], list)
                    and record["profiles"]
                    and all(isinstance(p, str) and p for p in record["profiles"])
                    and type(record["size"]) is int
                    and record["size"] > 0
                    and re.fullmatch("[0-9a-f]{64}", record["sha256"])
                    and record["format"] == relative.suffix.lstrip(".")
                ):
                    raise ModelError(f"Invalid model metadata: {key}")
            for key, record in self.models.items():
                for sidecar in record.get("sidecars", []):
                    if sidecar not in self.models or not set(record["profiles"]) <= set(
                        self.models[sidecar]["profiles"]
                    ):
                        raise ModelError(f"Missing companion file for {key}")
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ModelError(f"Cannot read {path}: {exc}") from exc

    def required_models(self, profile: str) -> tuple[str, ...]:
        ids = tuple(k for k, r in self.models.items() if profile in r["profiles"])
        if not ids:
            raise ModelError(f"Unknown model profile: {profile}")
        return ids

    def location(self, model_id: str) -> Path:
        if model_id not in self.models:
            raise ModelError(f"Unknown model identifier: {model_id}")
        path = self.root
        for part in _relative(self.models[model_id]["path"]).parts:
            path = path / part
            if path.is_symlink():
                raise ModelError(f"Unexpected symbolic link: {path}")
        return path

    def resolve(self, model_id: str) -> Path:
        path = self.location(model_id)
        record = self.models[model_id]
        if not path.is_file():
            raise ModelError(
                f"Missing {model_id}: {path}. Run scripts/prepare_models.py"
            )
        if path.stat().st_size != record["size"] or digest(path) != record["sha256"]:
            raise ModelError(f"Size or SHA-256 mismatch for {model_id}: {path}")
        return path

    def verify(self, profile: str) -> None:
        for model_id in self.required_models(profile):
            self.resolve(model_id)

    def load_onnx(self, model_id: str, threads: int = 1) -> Any:
        path = self.resolve(model_id)
        if path.suffix != ".onnx" or threads <= 0:
            raise ModelError("Expected an ONNX graph and a positive thread count")
        for sidecar in self.models[model_id].get("sidecars", []):
            self.resolve(sidecar)
        from speechlab.runtime.offline import session

        return session(path, threads)

    def load_numpy(self, model_id: str) -> Any:
        path = self.resolve(model_id)
        if path.suffix not in {".npy", ".npz"}:
            raise ModelError("Expected NumPy weights")
        import numpy as np

        return np.load(path, allow_pickle=False)
