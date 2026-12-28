from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from speechlab.models import ModelError, ModelRegistry
from scripts.prepare_models import prepare

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def _write(root: Path, name: str = "weights", **attrs: object) -> None:
    rec = {
        "path": "weights.txt",
        "format": "txt",
        "profiles": ["asr"],
        "size": 3,
        "sha256": hashlib.sha256(b"abc").hexdigest(),
        "preparation": {"method": "bundled"},
        **attrs,
    }
    (root / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "models": {name: rec}})
    )


def test_bundled_weights_are_present() -> None:
    registry = ModelRegistry(ROOT / "models")
    for key, record in registry.models.items():
        if record["preparation"]["method"] == "bundled":
            assert registry.resolve(key).is_file()
    assert (registry.root / "Silero-LICENSE.txt").is_file()


def test_profile_closure() -> None:
    registry = ModelRegistry(ROOT / "models")
    asr = set(registry.required_models("asr"))
    tts = set(registry.required_models("tts"))
    assert asr.isdisjoint(tts)
    assert asr | tts == set(registry.required_models("default"))
    assert asr | tts == set(registry.required_models("raspberry_pi"))
    assert asr | tts | {"development_sources"} == set(registry.required_models("dev"))
    assert (asr | tts).isdisjoint(registry.required_models("build"))
    assert {
        "speech_boundary",
        "context_selector",
        "acoustic_scene",
        "onset_activity",
        "release",
        "tdt_encoder_weights",
    } <= asr
    assert len(asr) == 31 and len(tts) == 4
    with pytest.raises(ModelError, match="Unknown model profile"):
        registry.required_models("mistake")


@pytest.mark.parametrize(
    "path",
    [
        "/root/file.txt",
        "../escape.txt",
        "a/../../../escape.txt",
        "a\\b.txt",
        "./file.txt",
        "",
        "models//file.txt",
        "C:/tmp/escape.txt",
    ],
)
def test_invalid_location(tmp_path: Path, path: str) -> None:
    _write(tmp_path, path=path)
    with pytest.raises(ModelError):
        ModelRegistry(tmp_path)


@pytest.mark.parametrize(
    "attrs",
    [
        {"name": "../file"},
        {"sidecars": ["missing"]},
        {"sha256": "00"},
        {"size": -1},
        {"format": "onnx"},
        {"profiles": []},
    ],
)
def test_invalid_metadata(tmp_path: Path, attrs: dict) -> None:
    _write(tmp_path, **attrs)
    with pytest.raises(ModelError):
        ModelRegistry(tmp_path)


@pytest.mark.parametrize("data", [b"abc", b"xyz", b"short file"])
def test_verify_each_time(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "weights.txt"
    _write(tmp_path)
    registry = ModelRegistry(tmp_path)
    with pytest.raises(ModelError, match="Missing"):
        registry.verify("asr")
    path.write_bytes(b"abc")
    assert registry.resolve("weights") == path
    path.write_bytes(data)
    if data == b"abc":
        registry.verify("asr")
    else:
        with pytest.raises(ModelError, match="mismatch"):
            registry.verify("asr")


def test_symlink_parent(tmp_path: Path) -> None:
    _write(tmp_path, path="alias/weights.txt")
    (tmp_path / "alias").symlink_to(tmp_path, target_is_directory=True)
    (tmp_path / "weights.txt").write_bytes(b"abc")
    with pytest.raises(ModelError, match="link"):
        ModelRegistry(tmp_path).verify("asr")


def test_verify_does_not_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    _write(
        tmp_path,
        source="https://github.com/example/weights.txt",
        preparation={"method": "download"},
    )
    registry = ModelRegistry(tmp_path)
    with pytest.raises(ModelError, match="Missing"):
        registry.verify("asr")
    with pytest.raises(ModelError, match="Missing verified"):
        prepare(tmp_path, "asr", offline=True)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "weights.txt").write_bytes(b"abc")
    prepare(tmp_path, "asr", cache, offline=True)
    registry.verify("asr")


def test_numpy_cannot_load_pickle(tmp_path: Path) -> None:
    path = tmp_path / "bad.npy"
    np.save(path, np.array([{"x": 1}], dtype=object))
    _write(
        tmp_path,
        path=path.name,
        format="npy",
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        size=path.stat().st_size,
    )
    with pytest.raises(ValueError, match="allow_pickle"):
        ModelRegistry(tmp_path).load_numpy("weights")


def test_local_session_and_scene() -> None:
    registry = ModelRegistry(ROOT / "models")
    session = registry.load_onnx("speech_boundary")
    assert session.get_inputs() and session.get_outputs()
    with registry.load_numpy("acoustic_scene") as data:
        assert data["echo"].shape == (321, 13, 13)
