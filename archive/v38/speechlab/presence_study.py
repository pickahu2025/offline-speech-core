from __future__ import annotations

import runpy
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from .breakdown import alignment
from .comparison import partition_id
from .dataset import split
from .fit_language import DEV
from .presence import Presence, classify, evidence
from .recognition import stops, words
from .router import digest
from .scoring import HASHES
from .splits import training_rows

MODES = (
    "off",
    "channel0",
    "peak",
    "soft",
    "joint",
    "strict",
    "compact",
    "density",
    "steady",
)


def cohorts(task, models):
    dev = task / "data/dev"
    train, valid = split(training_rows(dev, models / "speechocean_train.txt"), 51, 0.15)
    if len(train) != 1210 or partition_id(valid) != DEV:
        raise ValueError("Unexpected validation groups")

    def labeled(rows):
        return [(dev / "mic" / (r["id"] + ".wav"), r) for r in rows]

    negative = [r for r in train if r["kind"] in {"background_only", "echo_only"}]
    speech = [
        r for r in train if r["kind"] in {"command", "sentence"} and r["lang"] == "ru"
    ][:128]
    robot = task / "robot_dev"
    paths = [
        robot / "silence.wav",
        *(robot / f"rec_v{v}.wav" for v in (60, 80, 100)),
        *(
            robot / "motors" / f"motors_{name}.wav"
            for name in ("normal", "fast", "big_amplitude")
        ),
    ]
    return {
        "validation": labeled(valid),
        "negative": labeled(negative),
        "speech": labeled(speech),
        "robot": [(p, None) for p in paths],
    }


def inspect(pipe, detector, path):
    candidates = {mode: [] for mode in MODES}

    def observe(end, audio, text, lang, route, address, accepted):
        if not text:
            return
        if accepted or stops(text):
            for dest in candidates.values():
                dest.append(text)
            return
        ch0 = sf.read(
            path,
            start=max(0, end - len(audio)),
            stop=end,
            dtype="float32",
            always_2d=True,
        )[0][:, 0]
        ch0 = np.pad(ch0, (max(0, len(audio) - len(ch0)), 0))[-len(audio) :]
        series = detector.probabilities(np.stack([audio, ch0]))
        filtered, board = map(evidence, series)
        original = (
            route.get("base_ru", "")
            if route["source"] == "adapted_ctc" and lang == "ru"
            else ""
        )
        for mode, dest in candidates.items():
            raw = mode == "channel0"
            action = classify(
                *(board if raw else filtered),
                address,
                route.get("confidence", 0.0),
                len(words(text)),
                len(words(original)),
                "peak" if raw else mode,
            )
            if action != "suppress":
                dest.append(original if action == "restore" else text)

    pipe.process(path, observe_segment=observe)
    return {mode: " ".join(values) for mode, values in candidates.items()}


def evaluate(counter, row, text, scorer):
    if row is None or row["kind"] in ("background_only", "echo_only"):
        counter["false_files"] += int(bool(text))
        counter["false_words"] += len(words(text))
        return
    if row["kind"] not in ("sentence", "command"):
        return
    lang = row["lang"]
    ref, hyp = (scorer["norm"](s, lang) for s in (row["text"], text))
    errors = scorer["edits"](ref, hyp)
    counter[lang + "_errors"] += errors
    counter[lang + "_words"] += len(ref)
    counter["teen_errors"] += errors * (row["who"] == "подросток")
    counter["command_errors"] += errors * (row["kind"] == "command")
    counter["empty"] += int(not text)
    counter["insertions"] += alignment(ref, hyp)[2]


def rank(metrics):
    def priority(mode):
        row = metrics[mode]
        valid = row["validation"]
        return (
            row["negative"]["false_words"] + row["robot"]["false_words"],
            valid["ru_errors"] + valid["en_errors"],
            row["speech"]["ru_errors"],
        )

    return min(MODES, key=priority)


def study(task: Path, models: Path):
    from benchmark import build_pipeline, parse_args
    from run_v11 import asr_options

    if digest(task / "metrics.py") != HASHES["metrics.py"]:
        raise ValueError("Unexpected scoring script")
    scorer = runpy.run_path(str(task / "metrics.py"))
    pipe = build_pipeline(
        parse_args(["--models", str(models), *map(str, asr_options(models, "boost"))])
    )
    pipe.asr.track_presence = True
    detector = Presence(models / "silero_vad.onnx")
    groups = cohorts(task, models)
    scores = {mode: {name: Counter() for name in groups} for mode in MODES}
    for name, pairs in groups.items():
        for i, (path, row) in enumerate(pairs, 1):
            values = inspect(pipe, detector, path)
            for mode, text in values.items():
                evaluate(scores[mode][name], row, text, scorer)
            if i % 20 == 0 or i == len(pairs):
                print(name, i, len(pairs), flush=True)
    return {
        "split": DEV,
        "files": {k: len(v) for k, v in groups.items()},
        "scores": scores,
        "selected": rank(scores),
    }
