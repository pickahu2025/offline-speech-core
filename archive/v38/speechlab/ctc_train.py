from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .common import save_json
from .parakeet import BLANK, MODEL_SHA, WIDTH


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(WIDTH, 32, bias=False)
        self.up = nn.Linear(32, BLANK + 1, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, h):
        return self.up(torch.tanh(self.down(h)))

    @torch.no_grad()
    def save(self, path):
        with path.with_suffix(".partial").open("wb") as file:
            np.savez_compressed(
                file,
                base=MODEL_SHA,
                down=self.down.weight.T.cpu().numpy(),
                up=self.up.weight.T.cpu().numpy(),
            )
        path.with_suffix(".partial").replace(path)


def objective(model, batch):
    logits, h, targets = zip(*batch, strict=True)
    lengths = torch.tensor([len(t) for t in logits], dtype=torch.long)
    sizes = torch.tensor([len(t) for t in targets], dtype=torch.long)
    x = pad_sequence(logits, batch_first=True)
    delta = model(pad_sequence(h, batch_first=True))
    prediction = F.log_softmax(x + delta, dim=-1)
    loss = F.ctc_loss(
        prediction.transpose(0, 1), torch.cat(targets), lengths, sizes, blank=BLANK
    )
    mask = (
        torch.arange(x.size(1), device=x.device)[None, :]
        < lengths.to(x.device)[:, None]
    )
    penalty = F.kl_div(prediction, x.exp(), reduction="none").sum(-1)
    return loss + 0.3 * penalty[mask].mean() + 0.02 * delta.square().mean()


def fit(samples, out, device, epochs=8):
    torch.manual_seed(51)
    torch.set_num_threads(2)
    if not samples or epochs < 1:
        raise ValueError("No training examples or epochs")
    out.mkdir(parents=True, exist_ok=False)
    data = [
        tuple(torch.as_tensor(item, device=device) for item in row) for row in samples
    ]
    data.sort(key=lambda t: len(t[0]))
    model = Correction().to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.03)
    rng = np.random.default_rng(51)
    history = {"device": device, "samples": len(data), "epochs": []}
    for epoch in range(1, epochs + 1):
        total = 0.0
        order = np.argsort(np.arange(len(data)) + rng.normal(0, 26, len(data)))
        batches = [order[i : i + 24] for i in range(0, len(data), 24)]
        rng.shuffle(batches)
        for group in batches:
            loss = objective(model, [data[i] for i in group])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True)
            optim.step()
            total += float(loss.detach()) * len(group)
        history["epochs"].append({"epoch": epoch, "train_loss": total / len(data)})
        if epoch in (2, 4, epochs):
            model.save(out / f"ctc_{epoch:02}.npz")
        save_json(out / "history.json", history)
        print(f"epoch {epoch}, train loss {total / len(data):.4f}", flush=True)
