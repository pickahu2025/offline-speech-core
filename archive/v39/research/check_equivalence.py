"""Public aggregate comparison of paced and fast runs against one private control."""

import argparse
import json
from pathlib import Path

from evaluation.regression import paired


def summary(control: Path, runs: list[Path]) -> dict:
    results = [paired(control, folder) for folder in runs]
    return {
        "all_equivalent": all(r["equivalent"] for r in results),
        "runs": [
            {
                "items": r["items"],
                "segments": r["segments_after"],
                "changed": {k: len(v) for k, v in r["differences"].items()},
                "timing_checked": "clocks" in r,
            }
            for r in results
        ],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("candidates", type=Path, nargs="+")
    args = p.parse_args()
    result = summary(args.baseline, args.candidates)
    print(json.dumps(result, indent=2))
    if not result["all_equivalent"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
