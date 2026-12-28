from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import resample_poly

from .breakdown import alignment
from .common import SEC
from .comparison import partition_id
from .dataset import split
from .duplex import Duplex
from .echo import ResidualEcho
from .fit_language import DEV
from .frontend import blocks
from .recognition import ALPHABET, RussianCTC, words
from .router import GRAPH
from .runtime import Detector
from .spatial import suppress
from .splits import training_rows


def initialize(models, folder):
    global primary, secondary, duplex, decoder, spatial, mic
    mic = folder / "mic"
    with np.load(models / "frontend.npz", allow_pickle=False) as data:
        weights = data["echo"]
    primary = Detector(models, weights)
    secondary = Detector(models / "sentence", weights)
    duplex = Duplex(models / "duplex.onnx")
    spatial = np.load(models / "spatial.npy", allow_pickle=False)
    decoder = RussianCTC(models / GRAPH, threads=1)


def views(row, last):
    a = primary.stream()
    b = secondary.stream()
    d = duplex.stream()
    echo = ResidualEcho()
    clips = []
    for i, (x, _) in enumerate(blocks(mic / f"{row['id']}.wav")):
        if i >= last:
            break
        history = a.front.history
        f, residual = a.front.analyse(x)
        spectrum = a.front.spectra[0]
        _, active = d.push(f, spectrum)
        beam = suppress(spectrum, history, spatial) if active else None
        first = a.advance(f, residual)
        if active:
            residual = (residual + beam) * 0.5
        second = b.advance(f, echo.filter(residual, a.front.history[-1]))
        clips.append([first.audio, second.audio])
    return np.stack(clips).transpose(1, 0, 2).reshape(2, -1)


def example(item):
    idx, row, augment = item
    rng = np.random.default_rng(5011 + idx)
    target = " ".join(words(row["text"].replace("ё", "е").replace("Ё", "Е")))
    if not target or not set(target) <= set(ALPHABET):
        return []
    first = round(float(row["speech_start_s"]) / SEC)
    last = round(float(row["speech_end_s"]) / SEC)
    audio = views(row, last + 20)
    sentence = int(last - first >= 56)
    configs = [(sentence, 10, 14, 100)]
    if augment:
        configs.append(
            (
                1 - sentence,
                int(rng.integers(3, 14)),
                int(rng.integers(6, 19)),
                int(rng.choice([92, 96, 104, 108])),
            )
        )
    labels = np.array([ALPHABET.index(c) for c in target], dtype="i8")
    results = []
    for branch, left, right, speed in configs:
        x = audio[branch, max(0, first - left) * 320 : (last + right) * 320]
        if speed != 100:
            x = resample_poly(x, 100, speed)
        if len(x) < 640:
            continue
        logp, mid, late = decoder.infer(x)
        if len(logp[0]) < len(labels) + int((labels[1:] == labels[:-1]).sum()):
            continue
        results.append(
            (np.concatenate((logp[0], mid[0], late[0]), axis=-1).astype("f2"), labels)
        )
    return results


def prepare(task, models, folder, jobs):
    source = task / "data/dev"
    train, valid = split(
        training_rows(source, models / "speechocean_train.txt"), 51, 0.15
    )
    if partition_id(valid) != DEV or len(train) != 1210:
        raise ValueError("Unexpected validation split")
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(
        jobs, initializer=initialize, initargs=(models, source)
    ) as pool:
        for name, rows in [("valid", valid), ("train", train)]:
            items = [
                (i, r, name == "train")
                for i, r in enumerate(rows)
                if r["lang"] == "ru" and r["kind"] in {"command", "sentence"}
            ]
            print(name, len(items), flush=True)
            data = []
            for n, features in enumerate(pool.map(example, items, chunksize=2), 1):
                data.extend(features)
                if n % 50 == 0:
                    print(n, len(data), flush=True)
            x, y = zip(*data, strict=True)
            with (folder / (name + ".npz")).open("xb") as f:
                np.savez(
                    f,
                    x=np.concatenate(x),
                    y=np.concatenate(y),
                    nx=list(map(len, x)),
                    ny=list(map(len, y)),
                    split=DEV,
                )


def unpack(path):
    with np.load(path, allow_pickle=False) as data:
        if str(data["split"]) != DEV:
            raise ValueError("Unexpected validation partition")
        return list(
            zip(
                np.split(data["x"].astype("f"), np.cumsum(data["nx"])[:-1]),
                np.split(data["y"], np.cumsum(data["ny"])[:-1]),
                strict=True,
            )
        )


def evaluate(logits, valid):

    stats = np.zeros(4, dtype=int)
    for pred, (_, y) in zip(logits, valid, strict=True):
        truth = "".join(ALPHABET[i] for i in y).split()
        text = RussianCTC.decode(pred)[0].split()
        stats += np.array((*alignment(truth, text), len(truth)))
    return stats.tolist()


def fit(folder, models):
    import torch
    from torch import nn
    from torch.nn import functional as F

    from .common import save_json
    from .router import digest

    torch.set_num_threads(2)
    torch.manual_seed(1973)
    rng = np.random.default_rng(1973)
    train = unpack(folder / "train.npz")
    valid = unpack(folder / "valid.npz")
    features = np.concatenate([x[:, 34:] for x, _ in train])
    center = features.mean(0, dtype=np.float64).astype("f")
    scale = np.maximum(features.std(0, dtype=np.float64).astype("f"), 0.02)
    del features

    def tensors(data):
        return [
            (
                torch.from_numpy(np.clip((x[:, 34:] - center) / scale, -6, 6)),
                torch.from_numpy(x[:, :34]),
                torch.from_numpy(y),
            )
            for x, y in data
        ]

    samples = tensors(train)
    assessment = tensors(valid)
    report = {
        "train": len(train),
        "valid": len(valid),
        "split": DEV,
        "encoder": digest(models / GRAPH),
        "baseline": evaluate([x[:, :34] for x, _ in valid], valid),
        "epochs": [],
    }
    print(report, flush=True)
    net = nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(1536, 96),
        nn.Tanh(),
        nn.Dropout(0.2),
        nn.Linear(96, 34),
    )
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.025)
    batches = sorted(range(len(samples)), key=lambda i: len(samples[i][0]))
    for epoch in range(1, 13):
        net.train()
        losses = []
        order = [batches[i : i + 24] for i in range(0, len(samples), 24)]
        rng.shuffle(order)
        for indices in order:
            xs, ls, ys = zip(*(samples[i] for i in indices), strict=True)
            sizes = torch.tensor(list(map(len, xs)))
            mask = torch.arange(sizes.max())[:, None] < sizes[None, :]
            values = nn.utils.rnn.pad_sequence(xs)
            original = nn.utils.rnn.pad_sequence(ls)
            correction = net(values)
            scores = (original + correction).log_softmax(-1)
            ctc = F.ctc_loss(
                scores,
                torch.cat(ys),
                sizes,
                torch.tensor(list(map(len, ys))),
                blank=33,
                zero_infinity=False,
            )
            loss = ctc + 0.008 * correction[mask].square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Invalid CTC loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            losses.append(float(loss.detach()))
        net.eval()
        with torch.no_grad():
            corrections = [net(x).numpy() for x, _, _ in assessment]
        metrics = {}
        for power in (0.25, 0.5, 1.0):
            preds = [
                x[:, :34] + power * d
                for (x, _), d in zip(valid, corrections, strict=True)
            ]
            metrics[str(power)] = evaluate(preds, valid)
        log = {"epoch": epoch, "loss": float(np.mean(losses)), "edits": metrics}
        report["epochs"].append(log)
        print(log, flush=True)
        with (folder / f"epoch_{epoch:02d}.npz").open("xb") as f:
            np.savez_compressed(
                f,
                encoder=report["encoder"],
                alphabet=ALPHABET,
                center=center,
                scale=scale,
                w1=net[1].weight.detach().numpy().T,
                b1=net[1].bias.detach().numpy(),
                w2=net[4].weight.detach().numpy().T,
                b2=net[4].bias.detach().numpy(),
            )
        save_json(folder / "training.json", report)


def calibrate(folder, models):
    from .common import save_json
    from .router import digest
    from .russian import RussianAdapter, beam_search

    valid = unpack(folder / "valid.npz")
    encoder = digest(models / GRAPH)
    results = []
    for epoch in range(13):
        if epoch:
            adapter = RussianAdapter(folder / f"epoch_{epoch:02d}.npz", encoder)
            corrections = [adapter.correction(x[:, 34:]) for x, _ in valid]
        else:
            corrections = [0.0] * len(valid)
        for gain in (0.25, 0.5, 1.0) if epoch else (0.0,):
            for width in (1, 6):
                for penalty in (0.0, 0.5, 1.0, 1.5):
                    errors = np.zeros(4, dtype=np.int64)
                    for (x, y), delta in zip(valid, corrections, strict=True):
                        logits = x[:, :34] + gain * delta
                        logits[:, 33] -= penalty
                        ref = "".join(ALPHABET[i] for i in y).split()
                        text = (
                            beam_search(logits, width)
                            if width > 1
                            else RussianCTC.decode(logits)[0]
                        )
                        errors += (*alignment(ref, text.split()), len(ref))
                    results.append(
                        {
                            "epoch": epoch,
                            "gain": gain,
                            "width": width,
                            "blank_penalty": penalty,
                            "errors": int(errors[:3].sum()),
                            "counts": errors.tolist(),
                        }
                    )
        print("calibrated", epoch, flush=True)
    save_json(
        folder / "calibration.json",
        {
            "split": DEV,
            "fields": ["replacements", "deletions", "insertions", "words"],
            "results": results,
        },
    )
