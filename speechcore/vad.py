"""Optional Silero VAD helper. Only the fetch command uses the network."""

import argparse
import hashlib
import json
import urllib.request
import wave
from pathlib import Path

import numpy as np

from .common import RATE

REVISION = "5cd7945676eb32225748052e2e6a0580e4686a08"
URL = (
    f"https://raw.githubusercontent.com/snakers4/silero-vad/{REVISION}/"
    "src/silero_vad/data/silero_vad.onnx"
)
SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
SIZE = 2327524
DEFAULT = Path("models/silero_vad.onnx")


def verify(data):
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Silero VAD checksum or size mismatch")
    return data


def read_model(path):
    with path.open("rb") as source:
        return verify(source.read(SIZE + 1))


def fetch(path):
    if path.exists():
        read_model(path)
        return
    with urllib.request.urlopen(URL, timeout=30) as response:
        data = verify(response.read(SIZE + 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as target:
        target.write(data)


def probabilities(source, session):
    if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (RATE, 1, 2):
        raise ValueError("Expected mono PCM16 WAV at 16 kHz")
    total = source.getnframes()
    if not total:
        raise ValueError("Empty recording")
    state = np.zeros((2, 1, 128), dtype="f")
    tail = np.zeros(64, dtype="f")
    for start in range(0, total, 512):
        count = min(512, total - start)
        raw = source.readframes(count)
        if len(raw) != count * 2:
            raise ValueError("Truncated WAV data")
        samples = np.frombuffer(raw, dtype="<i2").astype("f") / 32768
        block = np.concatenate((tail, np.pad(samples, (0, 512 - count))))
        score, state = session.run(
            None, {"input": block[None], "state": state, "sr": np.asarray(RATE, dtype=np.int64)}
        )
        tail = block[-64:]
        yield {
            "start_s": start / RATE,
            "end_s": (start + count) / RATE,
            "speech_probability": float(score[0, 0]),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "verify", "score"):
        command = actions.add_parser(name)
        command.add_argument("--model", type=Path, default=DEFAULT)
        if name == "score":
            command.add_argument("wav", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            fetch(args.model)
        data = read_model(args.model)
        if args.command != "score":
            print(f"Verified {args.model} ({SHA256})")
            return
        try:
            import onnxruntime as ort
        except ImportError:
            parser.error("Install optional runtime with python -m pip install onnxruntime==1.22.1")
        session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
        with wave.open(str(args.wav), "rb") as source:
            for row in probabilities(source, session):
                print(json.dumps(row, allow_nan=False))
    except (OSError, ValueError, EOFError, wave.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
