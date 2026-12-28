from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import resample_poly

from .common import SEC
from .comparison import partition_id
from .dataset import split
from .frontend import blocks
from .language import features
from .recognition import RussianCTC
from .router import GRAPH
from .runtime import Detector
from .splits import training_rows

DEV = "a0bbbca6cb05347e2dda59578f69f0699b61fe14c03be029f0d5ff0db2037834"


def prepare_worker(models, sentence, folder):
    global primary, secondary, encoder, mic
    with np.load(models / "frontend.npz", allow_pickle=False) as state:
        echo = state["echo"]
    primary = Detector(models, echo)
    secondary = Detector(sentence, echo)
    for detector in (primary, secondary):
        if (detector.data["seed"], detector.data["validation"]) != (51, 0.15):
            raise ValueError("Expected the original split")
    encoder = RussianCTC(models / GRAPH, threads=1)
    mic = folder / "mic"


def embed(item):
    seed, row = item
    rng = np.random.default_rng(seed)
    start = max(0, int(float(row["speech_start_s"]) / SEC) - 12)
    end = int(float(row["speech_end_s"]) / SEC) + 15
    model = secondary if end - start > 82 else primary
    stream = model.stream()
    frames = []
    for i, (x, _) in enumerate(blocks(mic / (row["id"] + ".wav"))):
        if i >= end:
            break
        y = stream.push(x)
        if i >= start:
            frames.append(y.audio)
    audio = np.concatenate(frames)
    cut = int(rng.integers(0, min(3600, len(audio) // 6) + 1))
    variant = resample_poly(
        audio[cut:], 100, int(rng.choice([91, 96, 104, 110]))
    ).astype("f")
    return [features(encoder.infer(x)) for x in (audio, variant)], int(
        row["lang"] == "en"
    )


def extract(models, sentence, task, jobs):
    folder = task / "data/dev"
    rows = training_rows(folder, models / "speechocean_train.txt")
    train, dev = split(rows, 51, 0.15)
    if partition_id(dev) != DEV or len(train) != 1210:
        raise ValueError("Different development partition")
    sources = [
        r
        for r in train
        if r["kind"] in ("sentence", "command")
        and r["lang"] in ("ru", "en")
        and r["speech_start_s"]
        and r["speech_end_s"]
    ]
    samples = []
    with ProcessPoolExecutor(
        jobs, initializer=prepare_worker, initargs=(models, sentence, folder)
    ) as pool:
        for i, (views, label) in enumerate(
            pool.map(embed, enumerate(sources, 51), chunksize=3), 1
        ):
            samples.extend((v, label) for v in views)
            if i % 50 == 0 or i == len(sources):
                print("features", i, len(sources), flush=True)
    return samples
