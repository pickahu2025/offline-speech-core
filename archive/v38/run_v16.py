from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from speechlab.offline import isolate

ROOT = Path(__file__).resolve().parent
SELECTED = "guarded"
VOICE = "precise_trim"
VARIANTS = (
    "control",
    "pulse",
    "guarded",
    "beam",
    "joint",
    "mask",
    "edge",
    "direct",
    "independent",
)
DEV_ONLY = ("beam", "joint")


def variant_args(folder, variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant}")
    args = [] if variant == "control" else ["--pulse"]
    if variant in ("guarded", "independent", "direct", "edge"):
        args.append("--consensus-pulse")
    if variant in ("control", "pulse", "guarded"):
        return args + [
            "--prefill",
            "guarded",
            "--release-policy",
            "guarded",
            "--release-model",
            folder / "release.onnx",
        ]
    return args + ["--focus", variant]


def verify_models(folder):
    from fetch_models import digest

    manifest = json.loads((ROOT / "configs/v16.json").read_text(encoding="utf-8"))
    for key, expected in manifest.items():
        path = folder / key
        if not path.is_file() or path.is_symlink() or digest(path) != expected:
            raise ValueError(
                f"Missing or changed v16 model: {path}. Prepare with fetch_final.py"
            )


def asr_options(
    folder, mode="density", interrupt="isolated", recovery="supported", cleanup="off"
):
    from speechlab.english import NAME

    return [
        "--recovery",
        recovery,
        "--cleanup",
        cleanup,
        "--interrupt",
        interrupt,
        "--profile",
        "balanced",
        "--aligned",
        "--sensitive",
        "--sentence-echo",
        "--sentence-models",
        folder / "sentence",
        "--short-model",
        folder / "commands.npz",
        "--short-language",
        "--language-head",
        folder / "lid_06.npz",
        "--en-context",
        "guarded",
        "--english-model",
        folder / "english_v8.onnx",
        "--boundary-model",
        folder / "boundary_12.onnx",
        "--duplex-model",
        folder / "duplex.onnx",
        "--duplex-mode",
        "array",
        "--address-gate",
        "--playback-guard",
        "--intent-model",
        folder / "intents.npz",
        "--english-large",
        folder / NAME,
        "--preview-model",
        folder / "preview.npz",
        "--preview-mode",
        "cascade",
        "--ru-adapter",
        folder / "russian.npz",
        "--ru-mode",
        "boost",
        "--presence-model",
        folder / "silero_vad.onnx",
        "--presence-mode",
        mode,
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "all",
            "measure",
            "evaluate",
            "report",
            "pack",
            "demo",
            "dev",
            "verify",
        ],
    )
    parser.add_argument(
        "--task", type=Path, default=ROOT.parent / "speechlab_v3/speechlab-speech-test"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "runs/final")
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default=SELECTED)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--name", default="")
    parser.add_argument("--hardware", default="")
    args = parser.parse_args()
    if args.stage != "dev" and (args.variant != SELECTED or args.variant in DEV_ONLY):
        parser.error("Experimental variants require dev")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.stage == "demo" and not args.audio:
        parser.error("--audio is required for demo")
    isolate()
    folder = ROOT / "models"
    task = args.task.resolve()
    out = args.out.resolve()
    base = ["--task", task, "--models", folder, "--out", out]

    def run(command, *extra):
        print(f"SpeechLab v16 · {command}", flush=True)
        entry = ["-m", "speechlab", command] if command != "dev" else ["benchmark.py"]
        subprocess.run(
            [sys.executable, "-u", *entry, *base, *extra], cwd=ROOT, check=True
        )

    if args.stage in {"all", "measure", "dev", "demo", "verify"}:
        verify_models(folder)
        options = asr_options(folder) + variant_args(folder, args.variant)
        if args.stage == "verify":
            print("Runtime weights verified")
            return
        if args.stage == "demo":
            run("demo", *options, "--audio", args.audio.resolve())
            return
        if args.stage == "dev":
            if out.exists() and any(out.iterdir()):
                parser.error("Use a fresh --out directory")
            run("dev", *options, "--exact-output")
            return
        if out.exists() and any(out.iterdir()):
            parser.error("Measurement requires a fresh --out directory")
        for part in ("test", "live"):
            run(part, *options)
        run("tts", "--voice", VOICE)
        run("listen")
    if args.stage in {"all", "evaluate"}:
        run("analyse")
        run("whisper", "--device", "cpu", "--jobs", str(args.jobs))
    if args.stage in {"all", "evaluate", "report", "pack"}:
        run(
            "pack" if args.stage == "pack" else "report",
            "--name",
            args.name,
            "--hardware",
            args.hardware,
        )
    print("Result directory", out)


if __name__ == "__main__":
    main()
