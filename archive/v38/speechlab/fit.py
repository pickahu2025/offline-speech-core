from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import torch

from .common import save_json
from .dashboard import render
from .dataset import load_cache
from .features import WIDTH
from .network import AcousticNet, batches, objective, validate


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def fit(cache, models, run, cfg, resume):
    device = torch.device(cfg["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Install CUDA PyTorch or choose configs/cpu.yaml."
        )
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["data"]["seed"])
    run.mkdir(parents=True, exist_ok=True)
    data, meta = load_cache(cache)
    digest = hashlib.sha256((cache / "index.json").read_bytes()).hexdigest()
    echo = hashlib.sha256(
        np.load(models / "frontend.npz", allow_pickle=False)["echo"].tobytes()
    ).hexdigest()
    if meta["config"] != cfg["data"] or echo != meta["echo"]:
        raise ValueError("Incompatible cache")
    tr = meta["records"][: meta["train_augmented"]]
    va = meta["records"][len(tr) :]
    matrix = torch.tensor(data, dtype=torch.float16, device=device)
    std, mean = torch.std_mean(matrix[: va[0]["start"] : 4, :WIDTH].float(), dim=0)
    net = AcousticNet(cfg["hidden"], mean, std).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"])
    amp = cfg["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    weights = [
        torch.tensor(x, device=device, dtype=torch.float32)
        for x in ([1, 1.3, 1, 1.8], [0.15, 1, 1.5], [1, 40, 40, 40, 40])
    ]
    history = []
    best = -1
    best_epoch = 0
    if resume:
        state = torch.load(run / "last.pt", map_location=device, weights_only=True)
        for k, v in cfg.items():
            if k not in ("epochs", "patience") and state["config"][k] != v:
                raise ValueError(f"Changed {k}")
        if state["digest"] != digest:
            raise ValueError("Different cache")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
    print("Training", device, meta["train"], len(tr), len(va), flush=True)
    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        tic = time.perf_counter()
        net.train()
        losses = []
        for batch, valid in batches(
            matrix, tr, cfg["batch"], cfg["chunk"], cfg["data"]["seed"] + epoch
        ):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                out = net(batch[:, :, :WIDTH])[0]
                loss = objective(out, batch, valid, weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.detach())
        row = validate(net, matrix, va)
        row.update(
            epoch=epoch,
            loss=float(torch.stack(losses).mean()),
            seconds=round(time.perf_counter() - tic, 2),
        )
        if device.type == "cuda":
            row["gpu_peak_mib"] = round(
                torch.cuda.max_memory_allocated(device) / (1024**2), 1
            )
        print(json.dumps(row, allow_nan=False), flush=True)
        history.append(row)
        if cfg.get("snapshots", False):
            folder = run / "epochs"
            folder.mkdir(exist_ok=True)
            save(
                folder / f"{epoch:03d}.pt",
                {
                    "model": net.state_dict(),
                    "config": cfg,
                    "metrics": row,
                    "echo": echo,
                },
            )
        if row["score"] > best:
            best_epoch, best = epoch, row["score"]
            save(
                run / "best.pt",
                {
                    "model": net.state_dict(),
                    "config": cfg,
                    "metrics": row,
                    "echo": echo,
                },
            )
        save(
            run / "last.pt",
            {
                "model": net.state_dict(),
                "config": cfg,
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "best": best,
                "best_epoch": best_epoch,
                "digest": digest,
            },
        )
        save_json(
            run / "history.json",
            {
                "history": history,
                "best_epoch": best_epoch,
                "train": meta["train"],
                "valid": len(va),
                "augmented": len(tr),
                "config": cfg,
            },
        )
        render(run, history, best_epoch)
        if epoch - best_epoch >= cfg["patience"]:
            break
