from __future__ import annotations

import tarfile
from pathlib import Path

import pytest

from scripts.build_arm import TOP, package
from scripts.verify_arm import verify

pytestmark = pytest.mark.unit


def build_fixture(root: Path) -> Path:
    files = {
        name: b"content"
        for name in (
            "speechlab/__main__.py",
            "models/manifest.json",
            "configs/default.toml",
            "verify.py",
            "requirements-runtime.txt",
        )
    }
    archive = root / "dist" / "test.tar.gz"
    package(files, "default", archive)
    with tarfile.open(archive, "r:gz") as bundle:
        bundle.extractall(root, filter="data")
    return root / TOP


def test_verification(tmp_path: Path) -> None:
    root = build_fixture(tmp_path)
    assert verify(root) == 5
    with pytest.raises(FileExistsError):
        package({}, "default", tmp_path / "dist/test.tar.gz")


@pytest.mark.parametrize("issue", ["missing", "extra", "symlink", "changed"])
def test_corruption(tmp_path: Path, issue: str) -> None:
    root = build_fixture(tmp_path)
    path = root / "verify.py"
    if issue == "missing":
        path.unlink()
    elif issue == "extra":
        (root / "data.csv").write_text("abc")
    elif issue == "symlink":
        path.unlink()
        path.symlink_to(root / "configs/default.toml")
    else:
        path.write_text("different")
    with pytest.raises(ValueError):
        verify(root)
