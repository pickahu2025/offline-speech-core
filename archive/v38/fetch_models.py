from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

GITHUB = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
HUB = "https://huggingface.co/"
PIPER = "rhasspy/piper-voices/resolve/97f2183611472245675bc257b5849a85ad0e853e/"
WHISPER = (
    "Systran/faster-whisper-large-v3/resolve/edaa852ec7e145841d8ffdb056a99866b5f0a478/"
)
GIGA = "istupakov/gigaam-v3-onnx/resolve/7f6d12bba540bd0b3bb1c198ad18d7e5b0f043c2/"
ASR = {
    "sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-80ms-int8": (
        "479759fbd5c69c909e7175d7773105a1bfabf82fa533de68c546c89d85f234e8",
        ("model.int8.onnx", "tokens.txt"),
    ),
    "sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8": (
        "17f945007b52ccd8b7200ffc7c5652e9e8e961dfdf479cefcabd06cf5703630b",
        ("model.int8.onnx", "tokens.txt"),
    ),
    "sherpa-onnx-nemo-fast-conformer-ctc-be-de-en-es-fr-hr-it-pl-ru-uk-20k-int8": (
        "2116eebbfc923ee3332a244e8c933ccc1b7e6783070f7bf842d0b5fc64f6ae33",
        ("model.int8.onnx", "tokens.txt"),
    ),
    "sherpa-onnx-streaming-zipformer-small-ru-vosk-int8-2025-08-16": (
        "6ba68a01ff3c5445aaf2d61e9b97b026f1149dcc9049d11af3f44f55176341d8",
        ("encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx", "tokens.txt"),
    ),
}
STUDIO = {
    "ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx": "9ed9941bac7373f2ec1be36627e0e71a349a59ca5522d4363fd50701db05193a",
    "ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx.json": "c3741c9c1558fc38e902fd80d39155c32a7d019d7d17e3a43eac66b7bd3fbe09",
}
VOICES = {
    "en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx": "6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22",
    "en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx.json": "141d612cc0a95ed7efc1ca936b845c2364967f2e9217c5dbfcf69fc4d6c65860",
    "ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx": "879bc365cb14d1380e3f5ed6044162ccf54c99f6161871569b7f830aec3ce841",
    "ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx.json": "5891b94580ae739a8cdc5d17591db6800333f85164d13599aca893883d99b9eb",
    "en/en_US/joe/medium/en_US-joe-medium.onnx": "abf4b998e34045cbd00eaf050de2de620f81ded6eb8b85a24b022a1c2b3f08d2",
    "en/en_US/joe/medium/en_US-joe-medium.onnx.json": "9b91a652090ffa8a49e36569afa9acc8ead2b3a22a950e8e6ca11914f3e85d56",
}
SCORER = {
    "config.json": "a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9",
    "tokenizer.json": "6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca",
    "vocabulary.json": "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
    "preprocessor_config.json": "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
    "model.bin": "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1",
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def obtain(url, target, expected):
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.is_file() and digest(target) == expected:
        return
    print("Downloading", target, flush=True)
    temp = target.with_name(target.name + ".part")
    start = temp.stat().st_size if temp.exists() else 0
    if not start or digest(temp) != expected:
        request = urllib.request.Request(
            url, headers={"Range": f"bytes={start}-"} if start else {}
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            mode = "ab" if response.status == 206 and start else "wb"
            with temp.open(mode) as f:
                shutil.copyfileobj(response, f, 1024 * 1024)
    if digest(temp) != expected:
        temp.unlink()
        raise ValueError(f"Checksum mismatch for {target}")
    os.replace(temp, target)


def prepare(directory, group):
    if group in ("robot", "balanced", "all"):
        obtain(
            "https://raw.githubusercontent.com/jimbozhang/speechocean762/613968e3b0b789fc33936fb5eba1973176ba7d11/train/utt2spk",
            directory / "speechocean_train.txt",
            "e83546f91fa7444547b8c690ef004ad514eee1f7066d38ec87f7a6c847c84737",
        )
        obtain(
            HUB + GIGA + "v3_ctc.int8.onnx",
            directory / "v3_ctc.int8.onnx",
            "ceb61454e2e1a2dec5872cbac1de0fe0a4271d1148f6b26b5bda53ff30a12acd",
        )
        for name, (sha, members) in ASR.items():
            if group == "balanced" and not ("parakeet" in name or "zipformer" in name):
                continue
            archive = name + ".tar.bz2"
            obtain(GITHUB + archive, directory / archive, sha)
            destination = directory / name
            destination.mkdir(exist_ok=True)
            with tarfile.open(directory / archive, "r:bz2") as tar:
                found = set()
                for item in tar:
                    if not item.isfile() or Path(item.name).name not in members:
                        continue
                    filename = Path(item.name).name
                    with (
                        tar.extractfile(item) as src,
                        (destination / filename).open("wb") as dst,
                    ):
                        shutil.copyfileobj(src, dst)
                    found.add(filename)
                if found != set(members):
                    raise ValueError(f"Missing entries in {archive}")
        for name, sha in VOICES.items():
            if group != "balanced":
                obtain(HUB + PIPER + name, directory / Path(name).name, sha)
    if group in ("whisper", "all"):
        for name, sha in SCORER.items():
            obtain(HUB + WHISPER + name, directory / "whisper" / name, sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=("all", "robot", "whisper", "balanced"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    prepare(args.models, args.group)
    if args.group != "whisper":
        import subprocess
        import sys

        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().with_name("prepare_router.py")),
                "--models",
                str(args.models),
            ],
            check=True,
        )
