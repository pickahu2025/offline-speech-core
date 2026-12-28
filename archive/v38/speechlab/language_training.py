import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

from .language import WIDTH


class AttentionPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(WIDTH, 64)
        self.attend = nn.Linear(64, 1, bias=False)
        self.predict = nn.Linear(128, 1)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x, valid):
        h = torch.tanh(self.project(self.dropout(x)))
        score = self.attend(h).squeeze(-1).masked_fill(~valid, -torch.inf)
        w = score.softmax(dim=1).unsqueeze(-1)
        avg = (w * h).sum(1)
        std = ((w * (h - avg[:, None]) ** 2).sum(1) + 1e-5).sqrt()
        return self.predict(self.dropout(torch.cat((avg, std), dim=-1))).squeeze(-1)

    @torch.no_grad()
    def export(self, path, mean, scale):
        state = {
            "mean": mean,
            "scale": scale,
            "projection": self.project.weight.T,
            "bias": self.project.bias,
            "attention": self.attend.weight[0],
            "out": self.predict.weight[0],
            "intercept": self.predict.bias,
        }
        with path.with_suffix(".partial").open("wb") as f:
            np.savez_compressed(f, **{k: v.cpu().numpy() for k, v in state.items()})
        path.with_suffix(".partial").replace(path)


def train(samples, out, device, epochs=10):
    torch.set_num_threads(2)
    torch.manual_seed(51)
    lengths = torch.tensor([len(x) for x, y in samples], device=device)
    starts = lengths.cumsum(0) - lengths
    y = torch.tensor([y for x, y in samples], device=device, dtype=torch.float32)
    if y.min() == y.max() or lengths.min() < 1:
        raise ValueError("Expected two languages and nonempty samples")
    x = torch.as_tensor(np.concatenate([x for x, y in samples]), device=device)
    std, mean = torch.std_mean(x, dim=0)
    scale = std.clamp_min(0.015)
    x = ((x - mean) / scale).clamp(-5, 5)
    model = AttentionPool().to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
    idx = torch.arange(int(lengths.max()), device=device)
    out.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0
        for ids in torch.randperm(len(y), device=device).split(48):
            valid = idx[None, :] < lengths[ids, None]
            data = x[(idx[None, :] + starts[ids, None]).masked_fill(~valid, 0)]
            logits = model(data, valid)
            loss = binary_cross_entropy_with_logits(logits, 0.96 * y[ids] + 0.02)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
            optim.step()
            total += float(loss.detach()) * len(ids)
        history.append({"epoch": epoch, "train_loss": total / len(y)})
        if epoch in {3, 6, epochs}:
            model.export(out / f"lid_{epoch:02}.npz", mean, scale)
        print(f"epoch {epoch} loss {total / len(y):.4f}", flush=True)
    return {
        "device": str(device),
        "samples": len(y),
        "english": int(y.sum()),
        "epochs": history,
    }
