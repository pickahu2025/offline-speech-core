"""Check a fresh checkout in a disposable virtual environment."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path
from venv import EnvBuilder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        type=Path,
        help="Local downloads for optional offline model preparation",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory() as temp:
        prefix = Path(temp) / "env"
        EnvBuilder(with_pip=True).create(prefix)
        python = prefix / "bin/python"

        def run(*argv: str) -> None:
            subprocess.run([python, *argv], check=True, env=env, cwd=root)

        run("-m", "pip", "install", ".[dev,prepare]")
        run("-m", "pip", "check")
        run("-m", "pytest", "-q", "-m", "not models and not dataset and not arm")
        if args.cache:
            run(
                "scripts/prepare_models.py",
                "--profile",
                "dev",
                "--offline",
                "--cache",
                str(args.cache.resolve()),
            )
            run("-m", "speechlab", "doctor")


if __name__ == "__main__":
    main()
