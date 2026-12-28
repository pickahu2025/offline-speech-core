from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .boundary_train import DEV
from .common import HOP, SEC, save_json
from .comparison import partition_id
from .dataset import load_audio, read_background, split
from .duplex import HIDDEN, INPUT, descriptor
from .features import BANDS, BINS, POOL, analyse, spectrum
from .frontend import TAPS
from .network import batches
from .offline import session
from .recognition import STOP
from .splits import training_rows


def artificial(task, original, rng, silent):
    n = len(original)
    if silent:
        human = np.zeros((n, 4), "f")
    else:
        human = original[:, 1:5] * np.float32(10 ** (rng.uniform(-8, 4) / 20))
    background = read_background(task / "robot_dev", n, rng)
    mic = background[:, 1:5].copy()
    if rng.random() < 0.75:
        mic *= rng.uniform(0.65, 1.35, (1, 4))
        lag = int(rng.integers(30, 960))
        mic[lag:] += rng.uniform(-0.24, 0.24, (1, 4)) * mic[:-lag]
        mic += rng.normal(0, 10 ** (rng.uniform(-66, -46) / 20), mic.shape).astype("f")
        background[:, 5] *= np.float32(rng.uniform(0.65, 1.5))
    if rng.random() < 0.3:
        mic *= 0
        background[:, 5] = 0
        motors = sorted((task / "robot_dev/motors").glob("*.wav"))
        path = motors[int(rng.integers(len(motors)))]
        import soundfile as sf

        start = int(rng.integers(max(1, sf.info(path).frames - n)))
        noise = load_audio(path, start, n)
        mic[: len(noise)] += noise[:, 1:5] * rng.uniform(0.35, 1.4)
    background[:, 1:5] = np.clip(mic + human, -1, 1)
    return background, human


def stft(a):
    return spectrum(np.pad(a, ((HOP, (-len(a)) % HOP), (0, 0))))


def sample(spec, task, w):
    row, i, mode = spec
    rng = np.random.default_rng(i + 827)
    raw = load_audio(task / "data/dev/mic" / (row["id"] + ".wav"))
    silent = mode == "negative" or row["kind"] in {"background_only", "echo_only"}
    target = None
    if mode != "original":
        raw, target = artificial(task, raw, rng, silent)
    elif silent:
        target = np.zeros((len(raw), 4), "f")
    elif row["condition"] == "quiet":
        target = raw[:, 1:5]
    z = stft(raw[:, 1:])
    x, residual, _, _ = analyse(z, np.zeros((TAPS - 1, BINS), "F"), w)
    mask = np.full((len(x), BANDS), -1, "f")
    if target is not None:
        near = stft(target)
        s = near.mean(1)
        active = np.max(abs(z[:, 4]), axis=1) > 0.003
        active = np.convolve(active, np.ones(TAPS), "full")[: len(s)] > 0
        for j in range(3):
            s -= active[:, None] * (near[:, j] - near[:, 3]) * w[:, TAPS + j]
        power = (abs(s) ** 2) @ POOL
        noise = (abs(residual - s) ** 2) @ POOL
        mask = np.sqrt(power / (power + noise + 0.0002))
    t = np.arange(len(x)) * SEC
    a = float(row["speech_start_s"] or 0)
    b = float(row["speech_end_s"] or 0)
    human = (t >= a) & (t < b) & (not silent)
    addressed = human & (row["addressed"] == "yes")
    stop = (
        (t >= max(a, b - 0.16))
        & (t < b + 0.14)
        & (row["keyword"] in STOP and not silent)
    )
    return np.column_stack((descriptor(x, z), mask, human, addressed, stop)).astype(
        "float16"
    )


class Net(nn.Module):
    def __init__(self, mu, std):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("std", std.clamp_min(0.04))
        self.linear = nn.Sequential(nn.Linear(INPUT, 128), nn.SiLU(), nn.Dropout(0.10))
        self.memory = nn.GRU(128, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN + 128, BANDS + 3)

    def forward(self, x, h):
        features = self.linear(((x - self.mu) / self.std).clamp(-6, 6))
        seq, h = self.memory(features, h)
        return self.head(torch.cat((features, seq), dim=-1)).sigmoid(), h


def export(model, path):
    h = torch.zeros(1, 1, HIDDEN)
    x = torch.zeros(1, 1, INPUT)
    torch.onnx.export(
        model.eval(),
        (x, h),
        str(path),
        input_names=["x", "h"],
        output_names=["y", "hn"],
        opset_version=17,
        dynamo=False,
    )
    m = session(path, 1)
    probe = torch.randn(1, 51, INPUT) * model.std + model.mu
    a = h.numpy()
    parts = []
    for frame in probe.numpy()[0]:
        y, a = m.run(None, {"x": frame[None, None], "h": a})
        parts.append(y)
    np.testing.assert_allclose(
        np.concatenate(parts, 1), model(probe, h)[0].detach().numpy(), atol=2e-5
    )


def train(task, models, out, jobs, epochs):
    if jobs < 1 or epochs < 1:
        raise ValueError("Invalid training budget")
    torch.manual_seed(827)
    torch.set_num_threads(jobs)
    out.mkdir(exist_ok=True, parents=True)
    tr, va = split(
        training_rows(task / "data/dev", models / "speechocean_train.txt"), 51, 0.15
    )
    if partition_id(va) != DEV or len(tr) != 1210:
        raise ValueError("Unexpected dataset")
    jobspec = [(r, i, "original") for i, r in enumerate(tr)]
    for r in tr:
        if r["condition"] == "quiet" and r["kind"] in ("command", "sentence"):
            for _ in range(6 if r["keyword"] not in STOP else 14):
                jobspec.append((r, len(jobspec), "echo"))
        if r["kind"] in ("echo_only", "background_only"):
            for _ in range(2):
                jobspec.append((r, len(jobspec), "negative"))
    n = len(jobspec)
    jobspec.extend((r, i, "original") for i, r in enumerate(va))
    w = np.load(models / "frontend.npz", allow_pickle=False)["echo"]
    rec = []
    offset = 0
    cache = out / "frames.f16"
    with ProcessPoolExecutor(jobs) as pool, cache.open("wb") as file:
        for i, z in enumerate(
            pool.map(partial(sample, task=task, w=w), jobspec, chunksize=4)
        ):
            rec.append({"start": offset, "frames": len(z)})
            z.tofile(file)
            offset += len(z)
            if (i + 1) % 500 == 0:
                print("prepared", i + 1, offset, flush=True)
    data = torch.from_numpy(
        np.memmap(cache, mode="c", dtype="float16", shape=(offset, INPUT + BANDS + 3))
    )
    std, mu = torch.std_mean(data[: rec[n]["start"] : 4, :INPUT].float(), dim=0)
    net = Net(mu, std)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025)
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        losses = []
        for batch, valid in batches(data, rec[:n], 96, 112, 827 + epoch):
            opt.zero_grad(set_to_none=True)
            outp, _ = net(batch[:, :, :INPUT], torch.zeros(1, len(batch), HIDDEN))
            target = batch[:, :, INPUT:]
            known = (target[:, :, :BANDS] >= 0) & valid[:, :, None]
            loss = (
                5
                * ((outp[:, :, :BANDS] - target[:, :, :BANDS]).square() * known).sum()
                / known.sum().clamp_min(1)
            )
            y = target[:, :, -3:]
            weight = (1 + y * torch.tensor([1.5, 1.0, 45.0])) * torch.tensor(
                [1.0, 0.35, 0.4]
            )
            loss = (
                loss
                + (
                    F.binary_cross_entropy(outp[:, :, -3:], y, reduction="none")
                    * weight
                    * valid[:, :, None]
                ).sum()
                / valid.sum()
            )
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3)
            opt.step()
            losses.append(loss.item())
        stats = torch.zeros(3, 3)
        net.eval()
        with torch.no_grad():
            for batch, valid in batches(data, rec[n:], 32, None):
                pred = (
                    net(batch[:, :, :INPUT], torch.zeros(1, len(batch), HIDDEN))[0][
                        :, :, -3:
                    ]
                    > 0.5
                )
                truth = batch[:, :, -3:] > 0
                stats += torch.stack(
                    [
                        ((v & valid[:, :, None]).sum((0, 1)))
                        for v in (pred, truth, pred & truth)
                    ]
                )
        f1 = (2 * stats[2] / (stats[0] + stats[1]).clamp_min(1)).tolist()
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "frame_f1": f1})
        print(history[-1], flush=True)
        if epoch in {4, 8, epochs}:
            export(net, out / f"duplex_{epoch}.onnx")
        save_json(
            out / "history.json",
            {
                "train_examples": n,
                "validation": len(va),
                "partition": DEV,
                "history": history,
            },
        )
