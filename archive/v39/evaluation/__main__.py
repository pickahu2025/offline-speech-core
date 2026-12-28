"""Evaluate a fixed configuration. The application has no dependency on this package."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from speechlab.core.config import Config

from .data import PREDICTIONS, csv_file, prompts, recordings, save
from .performance import distribution, environment, performance
from .quality import live_score, official
from .regression import paired
from .runner import replay


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("benchmark", "live", "tts"):
        sub = commands.add_parser(command)
        sub.add_argument("--config", type=Path, default=Path("configs/default.toml"))
        sub.add_argument("--task", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--debug", action="store_true")
        if command == "benchmark":
            sub.add_argument("--split", choices=["dev", "test"], default="dev")
            sub.add_argument("--baseline", type=Path)
            sub.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
            sub.add_argument(
                "--fast",
                action="store_true",
                help="Development quality only. No wall-clock latency scores.",
            )
        else:
            sub.set_defaults(split=command, baseline=None, jobs=1, fast=False)
    comparison = commands.add_parser(
        "compare", help="Compare two saved development runs"
    )
    comparison.add_argument("--baseline", type=Path, required=True)
    comparison.add_argument("--candidate", type=Path, required=True)
    comparison.add_argument("--debug", action="store_true")
    a = parser.parse_args(argv)
    if a.command == "compare":
        return a
    if a.split != "dev" and (a.fast or a.baseline or a.jobs != 1):
        parser.error("Only dev allows --fast, --baseline and multiple workers")
    if not a.task.is_dir():
        parser.error("Missing task directory")
    if a.output.exists() or a.output.is_symlink():
        parser.error("Choose a new directory for --output")
    return a


def synthesize(args: argparse.Namespace, config: Config) -> dict:
    from speechlab import SpeechSynthesizer

    requests = prompts(args.task)
    synth = SpeechSynthesizer(config)
    folder = args.output / "tts_out"
    folder.mkdir()
    reports = []
    for key, (lang, text) in requests.items():
        info = synth.say(text, lang, folder / (key + ".wav"))
        reports.append({"id": key, **info})
    csv_file(args.output / "synthesis.csv", list(reports[0]), reports)
    result = {
        "requests": len(reports),
        "first_s": distribution([r["first_s"] for r in reports]),
        "rtf": sum(r["wall_s"] for r in reports)
        / sum(r["duration_s"] for r in reports),
    }
    save(args.output / "performance.json", result)
    return result


def benchmark(args: argparse.Namespace, config: Config) -> dict:
    out = args.output
    files, labels = recordings(args.task, args.split, config.models)
    rows, events, shards = replay(args, files, config.resources.asr_cpu_cores)
    if args.split == "live":
        live_score(args.task, out)
        report: dict = {}
        quality = {"sessions": len(files)}
    else:
        target = "pi" if platform.machine().lower() in ("aarch64", "arm64") else "x86"
        path = out / (
            "predictions.csv" if args.split == "dev" else f"predictions_{target}.csv"
        )
        csv_file(path, PREDICTIONS, rows)
        report, quality = official(
            args.task, out, path, labels if args.split == "dev" else None
        )
    stats = performance(shards, events, report.get("endpoint", {}), not args.fast)
    stats["latency_s"] = quality.get("latency_s")
    save(out / "performance.json", stats)
    result = {
        "split": args.split,
        "recordings": len(files),
        "realtime": not args.fast,
        "quality": quality,
        "rtf": stats["rtf"],
        "peak_mib": stats["max_worker_peak_mib"],
    }
    if args.baseline:
        comparison = paired(args.baseline, out)
        save(out / "regression.json", comparison)
        result["equivalent"] = comparison["equivalent"]
    return result


def main(argv: list[str] | None = None) -> int:
    args = arguments(argv)
    try:
        from speechlab.runtime.offline import isolate

        isolate()
        if args.command == "compare":
            report = paired(args.baseline, args.candidate)
            print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
            return 0 if report["equivalent"] else 1
        from speechlab.core.config import load_config

        config = load_config(args.config)
        out = args.output
        out.mkdir(mode=0o700, parents=True)
        shutil.copyfile(args.config, out / "config.toml")
        shutil.copyfile(config.models / "manifest.json", out / "model_manifest.json")
        role = "tts" if args.command == "tts" else "asr"
        mode = "fast" if args.fast else args.split
        save(out / "environment.json", environment(config, role, mode))
        result = (
            synthesize(args, config)
            if args.command == "tts"
            else benchmark(args, config)
        )
        payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        (out / "summary.md").write_text(
            f"# SpeechLab · {args.split}\n\n```json\n{payload}\n```\n", encoding="utf-8"
        )
        print(payload)
        return 0 if result.get("equivalent", True) else 1
    except (
        OSError,
        ValueError,
        RuntimeError,
        MemoryError,
        KeyError,
        subprocess.SubprocessError,
    ) as exc:
        if args.debug:
            raise
        print(f"Evaluation failed. {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
