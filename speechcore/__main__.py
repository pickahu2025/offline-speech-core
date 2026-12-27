"""Run a synthetic experiment or process an aligned six-channel WAV."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from .common import HOP, RATE
from .delay import align
from .residual import suppress
from .source import WavSource


def experiment(seed=42, delay_ms=20, strength=1.0, auto_align=False):
    rng = np.random.default_rng(seed)
    size = RATE * 4
    reference = rng.normal(0, 0.12, size).astype("f")
    delay = round(RATE * delay_ms / 1000)
    echo = np.zeros_like(reference)
    echo[delay:] = 0.7 * reference[:size - delay]
    local = np.zeros_like(echo)
    local[size // 2:] = rng.normal(0, 0.05, size // 2)
    mic = local + echo + rng.normal(0, 0.001, size).astype("f")
    alignment = {}
    if auto_align:
        reference, details = align(mic, reference)
        alignment["alignment"] = details
    cleaned = suppress(mic, reference, strength)
    first = slice(5 * HOP, size // 2 - HOP)
    second = slice(size // 2 + HOP, -HOP)

    def ratio_db(signal, noise):
        energy = np.sum(np.square(signal, dtype=np.float64))
        error = np.sum(np.square(noise, dtype=np.float64))
        return round(float(10 * np.log10(energy / max(1e-16, error))), 2)

    return {
        **alignment,
        "seed": seed,
        "delay_ms": delay_ms,
        "strength": strength,
        "echo_only_reduction_db": ratio_db(mic[first], cleaned[first]),
        "overlap_input_snr_db": ratio_db(local[second], mic[second] - local[second]),
        "overlap_output_snr_db": ratio_db(local[second], cleaned[second] - local[second]),
    }


def process_file(source: Path, destination: Path, strength: float, auto_align=False):
    blocks = np.concatenate([
        block.samples[:block.valid_samples, [0, 5]] for block in WavSource(source)
    ])
    reference = blocks[:, 1]
    details = None
    if auto_align:
        reference, details = align(blocks[:, 0], reference)
    result = suppress(blocks[:, 0], reference, strength)
    pcm = np.clip(np.rint(result * 32768), -32768, 32767).astype("<i2")
    with destination.open("xb") as raw, wave.open(raw, "wb") as output:
        output.setparams((1, 2, RATE, len(pcm), "NONE", "not compressed"))
        output.writeframes(pcm.tobytes())
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    demo = actions.add_parser("demo")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--delay-ms", type=int, choices=range(0, 101), metavar="0..100", default=20)
    clean = actions.add_parser("clean")
    clean.add_argument("source", type=Path)
    clean.add_argument("destination", type=Path)
    for command in (demo, clean):
        command.add_argument("--auto-align", action="store_true",
                             help="Estimate stable playback delay with the synthetic gate")
        command.add_argument("--strength", type=float, default=1.0)
    args = parser.parse_args()
    if not 0 <= args.strength <= 1:
        parser.error("strength must be in [0, 1]")
    try:
        if args.action == "demo":
            print(json.dumps(experiment(args.seed, args.delay_ms, args.strength, args.auto_align), indent=2))
        else:
            details = process_file(args.source, args.destination, args.strength, args.auto_align)
            if details is not None:
                print(json.dumps(details, indent=2))
    except (OSError, ValueError, EOFError, wave.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
