from __future__ import annotations

import argparse
from pathlib import Path

from speechlab.offline import isolate

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/presence.json")
    args = parser.parse_args()
    isolate()
    from speechlab.common import limit_cpu, save_json
    from speechlab.presence_study import study
    from run_v12 import verify_models

    limit_cpu()
    verify_models(args.models)
    results = study(args.task, args.models)
    save_json(args.out, results)
    print(results["selected"])


if __name__ == "__main__":
    main()
