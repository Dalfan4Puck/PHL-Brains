"""Fit 15 joint outcomes per state, preserving distinct forehand and backhand trajectories."""

from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

M = 15
S = np.array(
    [
        0.16,
        1.0,
        1.0,
        0.44,
        0.35,
        0.45,
        0.37,
        0.28,
        1.35,
        1.5,
        0.72,
        0.51,
        0.70,
        0.54,
        0.40,
        1.6,
        1.9,
        0.84,
        0.60,
        0.85,
        0.62,
        0.48,
        2.0,
        2.1,
        0.99,
        0.65,
        0.95,
        0.68,
    ],
    "f",
)


def examples(source):
    with np.load(source, allow_pickle=False) as z:
        x, y, g = z["x"], z["y"], z["g"]
    if not np.array_equal(np.unique(g), np.arange(1, 41)):
        raise ValueError("Expected all 40 source games")
    train = g % 8 != 0
    mean = x[train].mean(0, dtype="d").astype("f")
    std = x[train].std(0, dtype="d").astype("f").clip(0.04)
    v = y[:, :32].reshape(-1, 4, 8).copy()
    dx = v[:, 1, 3] - x[:, 0]
    turn = np.searchsorted([-0.39, -0.12, 0.12, 0.39], v[:, 2, 0])
    labels = 3 * turn + np.searchsorted([-0.36, 0.36], dx)
    mask = np.ones((len(v), 4, 7), "f")
    mask[:, :, 3:] = v[:, :, 7, None]
    v[:, :, 3:5] -= x[:, None, :2]
    v[:, :, 5:7] -= x[:, None, 4:6]
    target = (v[:, :, :7].reshape(len(v), -1) / S).clip(-4.0, 4.0)
    rare = y[:, -4]
    zone = np.clip((34.0 - y[:, -1]) / 10.0, 0.0, 1.0)
    value = 0.72 + 0.45 * v[:, 2, 7] + 0.15 * zone + 0.18 * np.tanh(y[:, -3] * 0.54) + 3.8 * rare
    z = ((x - mean) / std).clip(-5.0, 5.0)
    return z, labels, target, mask.reshape(len(v), -1), value, rare, train, dict(mu=mean, sd=std, scale=S)


def fit(source, dest, steps=2300, device="cuda"):
    torch.set_num_threads(1)
    if Path(dest).exists():
        raise FileExistsError(dest)
    if int(steps) < 16:
        raise ValueError("Need at least 16 training steps")
    x, label, y, mask, u, shot, train, params = examples(source)
    tr = torch.tensor(np.flatnonzero(train), device=device)
    ix = torch.tensor(np.flatnonzero(~train), device=device)
    a, b, c, d, w, sc = [torch.as_tensor(j, device=device) for j in [x, label, y, mask, u, shot]]

    def warm():
        return nn.Sequential(
            nn.Linear(x.shape[1], 160),
            nn.SiLU(),
            nn.Linear(160, 144),
            nn.SiLU(),
            nn.Linear(144, 128),
            nn.SiLU(),
            nn.Linear(128, M * 30),
        ).to(device)

    def losses(ids):
        t = model(a[ids]).view(-1, M, 30)
        l = b[ids]
        r = t[torch.arange(len(ids), device=device), l]
        p = F.cross_entropy(t[:, :, 0], l, reduction="none")
        move = (F.smooth_l1_loss(r[:, 1:-1], c[ids], reduction="none") * d[ids]).mean(1)
        shot = F.binary_cross_entropy_with_logits(r[:, -1], sc[ids], reduction="none", pos_weight=sw)
        return p, move, shot, t

    sw = torch.tensor(6.0, device=device)
    B = 768
    models = []
    for seed in range(2):
        torch.manual_seed(4891 + seed * 211)
        model = warm()
        opt = torch.optim.AdamW(model.parameters(), lr=0.0028, weight_decay=0.015)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0031, int(steps), pct_start=0.13)
        for j in range(int(steps)):
            ids = tr[torch.randint(len(tr), (B,), device=device)]
            p, m, h, _ = losses(ids)
            loss = ((p + 2.2 * m + 0.31 * h) * w[ids]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if j in {0, 249, 799, int(steps) - 1}:
                with torch.no_grad():
                    logs = []
                    for i in ix.split(3072):
                        p, m, h, r = losses(i)
                        z = r[:, :, 0].softmax(1).view(-1, 5, 3)
                        pred = (z.sum(2).argmax(1) == b[i] // 3).float()
                        logs.append(torch.stack([p, m, h, pred], 1))
                    avg = torch.cat(logs).mean(0).cpu().numpy()
                    print(seed, j, "validation CE, Huber, shot, turn match", avg.round(4), flush=True)
        models.append(model)
    for i in range(4):
        params["w" + str(i)] = np.stack([m[i * 2].weight.detach().cpu().numpy().T for m in models])
        params["b" + str(i)] = np.stack([m[i * 2].bias.detach().cpu().numpy() for m in models])
    with Path(dest).open("xb") as f:
        np.savez_compressed(f, **params)


if __name__ == "__main__":
    fit(*sys.argv[1:])
