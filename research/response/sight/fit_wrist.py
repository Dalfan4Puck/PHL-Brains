"""Fit only practice splits with genuine contact and a short controlled spell."""

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .wrist import features

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
t0 = time.monotonic()


def fit(path, dest, nmodels=3):
    with np.load(path, allow_pickle=False) as q:
        m, y, state = q["m"], q["y"], q["x"]
    if nmodels != 3:
        raise ValueError("Fit three independent wrists")
    assert (m[:, 1] % 10 != 0).all()
    train = np.flatnonzero(m[:, 0] < 95)
    valid = np.flatnonzero(m[:, 0] >= 95)
    assert set(m[train, 0]).isdisjoint(set(m[valid, 0]))
    print("rows, train, unseen", len(m), len(train), len(valid))
    a, at = features(state)
    mean = a[train].mean(0)
    sigma = a[train].std(0).clip(0.05)
    X = torch.from_numpy(((a - mean) / sigma).clip(-5, 5))
    del a
    # Correct the physical command in hand coordinates. The head estimates
    # the rest of this movement to prevent a degenerate copy of the current blade.
    y[:, :, 1:] -= at[:, None, :]
    scale = np.array([[2.0, 6.0, 11.0], [2.0, 8.0, 14.0], [2.0, 11.0, 20.0], [2.0, 14.0, 26.0]], "f")
    Y = torch.from_numpy((y / scale).reshape(len(y), -1))
    held, tick, turn = m[:, 4], m[:, 5], m[:, 6]
    # Preserve a whole, clean acquisition and the first half-second of the carry.
    # Downweight missed or short follow-through and strokes that end a spell.
    conf = np.where(held >= 15, 1.0, np.where(held >= 10, 0.68, 0.33))
    chance = np.where(m[:, 3] == 1, 1.4, 1.0)
    # Emphasize errors that the wrist can still close. Avoid training a correction for an unreachable puck.
    gap = np.linalg.norm(state[:, :3] - state[:, 3:6], axis=1)
    favor = 0.88 + 0.38 * np.exp(-(((tick + 2) / 5.0) ** 2))
    chance *= np.clip(1.3 - 0.22 * gap, 0.55, 1)
    W = torch.tensor(
        (favor * conf * chance)[:, None, None]
        * np.where(turn[:, None, None] > np.array([0, 1, 3, 5])[None, :, None], 1.0, 0.0)
        * np.array([1.0, 0.65, 0.48, 0.33])[None, :, None]
        * np.array([0.38, 1.0, 1.0])[None, None, :],
        dtype=torch.float32,
    ).reshape(len(m), -1)
    # Keep two halves of a pair in the same split. Never fit on held-out rows or the deflection probes.
    torch.manual_seed(511)
    result = dict(mean=mean, sigma=sigma, scale=scale)
    tr = torch.from_numpy(train)
    va = torch.from_numpy(valid)
    print("pitch/yaw if copying", np.round(abs(y[valid, 0, 1:]).mean(0), 3), flush=True)

    def score(z, t, w):
        diff = (z - t).abs()
        return (w * torch.where(diff < 0.4, diff**2 * 1.25, diff - 0.2)).sum() / w.sum().clamp(min=1)

    for index in range(nmodels):
        torch.manual_seed(903451 + index)
        net = nn.Sequential(
            nn.Linear(X.shape[1], 144),
            nn.SiLU(),
            nn.Linear(144, 144),
            nn.SiLU(),
            nn.Linear(144, 96),
            nn.SiLU(),
            nn.Linear(96, 12),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.022)
        best = float("inf")
        stop = 28
        for epoch in range(stop):
            opt.param_groups[0]["lr"] = 0.00012 + 0.0019 * (1 + math.cos(math.pi * epoch / stop)) * 0.5
            net.train()
            for idx in tr[torch.randperm(len(tr))].split(448):
                opt.zero_grad(set_to_none=True)
                z = net(X[idx] + 0.016 * torch.randn(len(idx), X.shape[1]))
                val = score(z, Y[idx], W[idx])
                val.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                z = net(X[va])
                val = float(score(z, Y[va], W[va]))
                if val < best:
                    best = val
                    best_epoch = epoch + 1
                    rows = z.numpy().copy()
                    for key, param in net.named_parameters():
                        result[str(index) + "_" + key] = param.detach().numpy().copy()
            if epoch in (0, 7, 15, 27):
                print("fit", index, epoch + 1, round(val, 4), round(time.monotonic() - t0, 2), flush=True)
        pred = rows.reshape(-1, 4, 3) * scale
        err = abs(pred[:, 0] - y[valid, 0]).mean(0)
        above = abs(y[valid, 0, 2]) >= 5
        print(
            "best",
            index,
            best_epoch,
            round(best, 5),
            "err roll pitch yaw",
            np.round(err, 3),
            "correct yaw sign >5",
            round((pred[above, 0, 2] * y[valid, 0, 2][above] > 0).mean(), 3),
            flush=True,
        )
    with dest.open("xb") as f:
        np.savez_compressed(f, **result)


if __name__ == "__main__":
    fit(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
