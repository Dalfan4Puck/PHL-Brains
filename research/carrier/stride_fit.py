"""Fit a human motion prior and an outcome estimate for the chosen action."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .human import GAMES, DEV
from .stride import load, predict


def train(src, dest, device="cuda", steps=1500):
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.memory.set_per_process_memory_fraction(0.1)
    with np.load(src, allow_pickle=False) as a:
        if set(a["game"]) != set(GAMES):
            raise ValueError("Expect all training games")
        x, y, j, w, check = a["x"], a["y"], a["j"], a["w"], np.isin(a["game"], DEV)
    mean = x[~check].mean(axis=0, dtype="f8").astype("f")
    sd = x[~check].std(axis=0, dtype="f8").clip(min=0.01).astype("f")
    X = torch.from_numpy(((x[~check] - mean) / sd).clip(-5, 5)).to(device)
    Y = torch.from_numpy(y[~check]).to(device)
    J = torch.from_numpy(j[~check].astype("i8")).to(device)
    W = torch.from_numpy(w[~check]).to(device)
    models = []
    batch = 768
    r = torch.arange(batch, device=device)
    for seed in (415, 111):
        torch.manual_seed(seed)
        m = nn.Sequential(
            nn.Linear(X.shape[1], 120),
            nn.SiLU(),
            nn.Linear(120, 96),
            nn.SiLU(),
            nn.Linear(96, 80),
            nn.SiLU(),
            nn.Linear(80, 72 * 5),
        ).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.004)
        rate = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00016)
        for _ in range(steps):
            k = torch.randint(len(X), (batch,), device=device)
            u = m(X[k]).view(batch, 5, 72)
            imitate = F.cross_entropy(u[:, 0], J[k], reduction="none")
            follow = F.smooth_l1_loss(u[r, 1:, J[k]], Y[k], beta=0.18, reduction="none").mean(1)
            loss = (W[k] * imitate + 1.8 * follow).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            rate.step()
        models.append(m.cpu().eval())
        print(seed, round(float(loss.detach()), 3), flush=True)
    pars = dict(mean=mean, sd=sd)
    for i in range(4):
        pairs = [m[2 * i] for m in models]
        pars[f"w{i}"] = np.stack([m.weight.detach().numpy().T for m in pairs])
        pars[f"b{i}"] = np.stack([m.bias.detach().numpy()[None] for m in pairs])
    with dest.open("xb") as stream:
        np.savez(stream, **pars)
    wts = load(dest)
    xx = x[check]
    pred = np.vstack([predict(wts, xx[i : i + 2000]) for i in range(0, len(xx), 2000)])
    z = pred.reshape(len(xx), 5, 72)
    correct = z[:, 0].argmax(1) == j[check]
    hard = y[check, 1] > 0.25
    motion = z[np.arange(len(xx)), 1:, j[check]]
    print(
        "fit, check",
        len(X),
        len(xx),
        "accuracy",
        round(correct.mean(), 3),
        "moving",
        round(correct[hard].mean(), 3),
        "one key",
        round(np.mean(j[check] == np.argmax(np.bincount(j[~check]))), 3),
    )
    print(
        "MAE",
        np.round(abs(motion - y[check]).mean(0), 3),
        "vs train mean",
        np.round(abs(y[~check].mean(0) - y[check]).mean(0), 3),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    train(a.data, a.out, "cpu" if a.cpu else "cuda")
