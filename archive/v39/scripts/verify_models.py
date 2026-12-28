"""Verify a model store using only local files."""

from __future__ import annotations

import argparse
from pathlib import Path

from speechlab.models import ModelError, ModelRegistry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", type=Path, default=Path(__file__).resolve().parents[1] / "models"
    )
    parser.add_argument(
        "--profile",
        default="default",
        choices=("default", "asr", "tts", "dev", "raspberry_pi"),
    )
    args = parser.parse_args()
    try:
        registry = ModelRegistry(args.models)
        registry.verify(args.profile)
    except (ModelError, OSError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
    print(
        f"Verified {len(registry.required_models(args.profile))} files in {args.profile}"
    )


if __name__ == "__main__":
    main()
