from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .common import HOP, RATE, SEC, save_json
from .features import BANDS, KEYS, LANGS, WIDTH, training_features
from .splits import training_rows


def identifiers(row):
    return {
        col + ":" + v
        for col in ("speaker", "source")
        for v in row[col].split("|")
        if v not in {"", "-"}
    }


def split(rows, seed, ratio):
    parent = {}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for row in rows:
        key = row["id"]
        if key in parent or not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError("Invalid or duplicate ID")
        parent[key] = key
        for other in sorted(identifiers(row)):
            parent.setdefault(other, other)
            a, b = root(key), root(other)
            parent[max(a, b)] = min(a, b)
    train, valid = [], []
    for row in rows:
        group = f"{seed}:{root(row['id'])}".encode()
        use_valid = (
            int.from_bytes(hashlib.sha256(group).digest()[:4], "big") / (2**32) < ratio
        )
        (valid if use_valid else train).append(row)
    if not train or not valid:
        raise ValueError("Empty partition")
    return train, valid


def load_audio(path, start=0, frames=-1):
    with sf.SoundFile(path) as f:
        if f.samplerate != RATE or f.channels != 6 or f.subtype != "PCM_16":
            raise ValueError(str(path))
        f.seek(start)
        return f.read(frames, dtype="float32")


def read_background(folder, n, rng):
    paths = sorted(folder.glob("rec_v*.wav"))
    path = paths[int(rng.integers(len(paths)))]
    length = sf.info(path).frames
    first = min(int(12 * RATE), max(0, length - n))
    start = int(rng.integers(first, max(first + 1, length - n + 1)))
    data = load_audio(path, start, n)
    if len(data) != n:
        raise ValueError("Calibration file too short")
    data *= np.float32(10 ** (rng.uniform(-13, 0) / 20))
    if rng.random() < 0.45:
        motors = sorted((folder / "motors").glob("*.wav"))
        if motors:
            m = motors[int(rng.integers(len(motors)))]
            end = sf.info(m).frames
            data[:, 1:5] += load_audio(m, int(rng.integers(0, max(1, end - n))), n)[
                :, 1:5
            ] * rng.uniform(0.35, 1.1)
    return data


def augment(near, folder, rng):
    speed = int(rng.integers(91, 111))
    human = resample_poly(near, 100, speed, axis=0).astype("f")
    human *= np.float32(10 ** (rng.uniform(-5, 5) / 20))
    shift = int(rng.integers(0, 4800))
    human = np.pad(human, ((shift, 0), (0, 0)))
    noise = read_background(folder, len(human), rng)
    noise[:, 1:5] += human[:, 1:5]
    return np.clip(noise, -1, 1), human[:, 1:5].mean(axis=1), 100 / speed, shift / RATE


def labels(row, audio, n, factor, shift):
    t = np.arange(n) * SEC
    a = float(row["speech_start_s"] or 0) * factor + shift
    b = float(row["speech_end_s"] or 0) * factor + shift
    people = (t >= a) & (t < b)
    if row["kind"] in {"background_only", "echo_only"}:
        people[:] = False
    ref = np.pad(audio[:, 5], (0, n * HOP - len(audio))).reshape(n, -1)
    robot = np.mean(ref**2, axis=1) > 1e-6
    activity = people.astype("i") + 2 * robot.astype("i")
    lang = np.where(people, LANGS.index(row["lang"]) if row["lang"] in LANGS else 0, 0)
    keyword = np.zeros(n, dtype="i")
    if row["keyword"] in KEYS[1:]:
        keyword[(t >= max(a, b - 0.16)) & (t < b + 0.12)] = KEYS.index(row["keyword"])
    return np.stack((activity, lang, keyword), axis=1).astype("int16")


def build(item, task, weights):
    row, seed, mode = item
    audio = load_audio(task / "data/dev/mic" / (row["id"] + ".wav"))
    target = None
    factor, shift = 1.0, 0.0
    if mode == "mix":
        audio, target, factor, shift = augment(
            audio, task / "robot_dev", np.random.default_rng(seed)
        )
    elif mode == "gain":
        rng = np.random.default_rng(seed)
        speed = int(rng.integers(90, 112))
        factor = 100 / speed
        audio = resample_poly(audio, 100, speed, axis=0)
        audio = np.clip(audio * 10 ** (rng.uniform(-8, 3) / 20), -1, 1)
    elif row["kind"] in {"echo_only", "background_only"}:
        target = np.zeros(len(audio), "f")
    elif row["condition"] == "quiet":
        target = audio[:, 1:5].mean(1)
    x, mask = training_features(audio, weights, target)
    y = labels(row, audio, len(x), factor, shift)
    return np.column_stack((x, mask, y)).astype("float16")


def prepare(task, models, cache, cfg):
    rows = training_rows(task / "data/dev", models / "speechocean_train.txt")
    seed = cfg["seed"]
    tr, va = split(rows, seed, cfg["validation"])
    items = [(r, 0, "original") for r in tr]
    for r in tr:
        count = cfg["stop_copies"] if r["keyword"] in KEYS[1:] else 0
        clean = r["condition"] == "quiet" and r["kind"] in {"command", "sentence"}
        if clean:
            count += cfg["mixtures"]
        for _ in range(count):
            items.append((r, seed + len(items), "mix" if clean else "gain"))
    n_train = len(items)
    items.extend((r, 0, "validation") for r in va)
    weights = np.load(models / "frontend.npz", allow_pickle=False)["echo"]
    cache.mkdir(parents=True, exist_ok=True)
    records = []
    offset = 0
    with (
        (cache / "features.tmp").open("wb") as file,
        ProcessPoolExecutor(cfg["jobs"]) as pool,
    ):
        for i, arr in enumerate(
            pool.map(partial(build, task=task, weights=weights), items, chunksize=4)
        ):
            row, _, mode = items[i]
            arr.tofile(file)
            records.append(
                {
                    "id": row["id"],
                    "start": offset,
                    "frames": len(arr),
                    "mode": mode,
                    "keyword": row["keyword"] if row["keyword"] in KEYS else "",
                }
            )
            offset += len(arr)
            if (i + 1) % 200 == 0:
                print("features", i + 1, "/", len(items), flush=True)
    (cache / "features.tmp").replace(cache / "features.bin")
    metadata = {
        "train": len(tr),
        "valid": len(va),
        "train_augmented": n_train,
        "frames": offset,
        "records": records,
        "config": cfg,
        "echo": hashlib.sha256(weights.tobytes()).hexdigest(),
    }
    save_json(cache / "index.json", metadata)
    print("prepared", len(tr), len(va), n_train, offset, flush=True)


def load_cache(cache):
    meta = json.loads((cache / "index.json").read_text())
    data = np.memmap(
        cache / "features.bin",
        mode="r",
        dtype=np.float16,
        shape=(meta["frames"], WIDTH + BANDS + 3),
    )
    return data, meta
