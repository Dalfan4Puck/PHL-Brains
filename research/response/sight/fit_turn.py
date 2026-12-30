"""Learn from alternatives tried at the same instant with real stick contact, CPU or CUDA."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from phl_brains.ctu import geometry
from research.brain.starts import frame

from .turn import importance, projected, target
from .turn_roll import chunks


def read(root, folder, limit):
    with np.load(root / "practice_offer1.npz", allow_pickle=False) as z:
        b = z["body"]
        coords = z["coords"]
    shots = []
    labels = []
    ix = []
    order = np.random.default_rng(710).permutation(np.flatnonzero(coords[:, 0] <= 40))[:limit]
    if len(order) != limit:
        raise ValueError("Incomplete practice set")
    locations = {}
    for a, e in chunks(limit):
        here = folder / f"{a:04d}-{e:04d}"
        group = [i for i in order[a:e] if frame(b[i, -1, 4], b[i, -1, 6]) >= 0.45]
        if int((here / "verified.txt").read_text()) != len(group) * 1350:
            raise ValueError(f"Unverified block at {here}")
        for i in group:
            locations[i] = here / f"{i:04d}.npz"
    for i, file in locations.items():
        if not file.exists():
            raise FileNotFoundError(file)
        with np.load(file, allow_pickle=False) as z:
            if not np.array_equal(coords[i], z["coord"]):
                raise ValueError("Unexpected practice start")
            x = z["x"]
            if x.shape != (10, 23):
                raise ValueError("Expected ten movement alternatives")
            shots.append(x)
            labels.append(target(z["score"], z["trace"]))
            ix.append(i)
    raw = np.stack(shots).astype("f")
    old = raw[:, 0, 15:20]
    x = raw.reshape(-1, 23).copy()
    hd = geometry.body_axes(b[ix, -2:])[1]
    w = (hd[:, 1, 0] * hd[:, 0, 1] - hd[:, 1, 1] * hd[:, 0, 0]) * b[ix, -1, 1] * 30
    x[:, 13] = np.repeat(w.clip(-5.8, 5.8), 10)
    feats = np.concatenate(
        [
            projected(u, p)
            for u, p in zip(np.array_split(x, 5), np.array_split(np.repeat(old, 10, axis=0), 5))
        ]
    )
    assert np.isfinite(feats).all() and np.isfinite(labels).all()
    return feats.reshape(len(raw), 10, -1), np.stack(labels).astype("f"), coords[ix, 0], np.asarray(ix)


def fit(root, folder, file, limit, device):
    n, iters = 4, 1800
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(3138)
    x, y, games, ix = read(root, folder, limit)
    if not np.any(games % 8 == 0) or not np.any(games % 8 != 0):
        raise ValueError("Need more data for the validation split")
    train = games % 8 != 0
    u = x[train].mean((0, 1))
    s = x[train].std((0, 1)).clip(0.05)
    x = ((x - u) / s).clip(-5, 5)
    print(x.shape, len(u), train.sum(), "train", len(np.unique(games[~train])), "held games")
    tr_x, tr_y, va_x, va_y = [
        torch.tensor(q, device=device) for q in (x[train], y[train], x[~train], y[~train])
    ]
    gain = torch.tensor(importance, device=device)
    v = va_y @ gain
    obs = torch.arange(len(v), device=device)

    def summary(criterion, label):
        scores = v[obs, criterion]
        print(
            label,
            "%.4f" % (scores.mean().item()),
            "moving %.2f" % va_y[obs, criterion, 2].mean().item(),
            "longest %.2f" % (80 * va_y[obs, criterion, 4].mean().item()),
            flush=True,
        )

    summary(torch.zeros_like(obs), "prior")
    summary(v.argmax(1), "oracle")
    models = []
    pred = []
    for j in range(n):
        mod = nn.Sequential(
            nn.Linear(x.shape[-1], 112),
            nn.SiLU(),
            nn.Linear(112, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, y.shape[-1]),
        ).to(device)
        opt = torch.optim.AdamW(mod.parameters(), lr=0.002, weight_decay=0.016, fused=device == "cuda")
        cycle = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.003, total_steps=iters, pct_start=0.12)
        best = 1000.0
        for k in range(iters):
            idx = torch.randint(len(tr_y), (42,), device=device)
            truth = tr_y[idx]
            actual = mod(tr_x[idx]).sigmoid()
            err = truth - actual
            within = err - err.mean(1, keepdim=True)
            loss = (
                err.square().mean() + 1.4 * within.square().mean() + 1.60 * (within @ gain).square().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            cycle.step()
            if k % 60 == 59 or k == iters - 1:
                with torch.no_grad():
                    py = mod(va_x).sigmoid()
                    d = (py - va_y) @ gain
                    diff = d - d.mean(1, keepdim=True)
                    mse = (diff.square().mean() + 0.25 * d.square().mean()).item()
                    if mse < best:
                        keep = {f: t.detach().cpu().numpy().copy() for f, t in mod.state_dict().items()}
                        best = mse
                        pred0 = (py @ gain).detach().clone()
                        bestiter = k
        models.append(keep)
        pred.append(pred0)
        print("fit", j, "best", bestiter, "mse %.6f" % best, int(time.monotonic() - start))
        summary(torch.stack(pred).mean(0).argmax(1), "joint")
    z = dict(u=u, s=s)
    for k in range(4):
        for w, nm in [("w", "weight"), ("b", "bias")]:
            z[w + str(k)] = np.stack([m[f"{2 * k}.{nm}"] for m in models])
    with file.open("xb") as f:
        np.savez_compressed(f, **z)
    torch.cuda.empty_cache()
    print("saved", file, "actual scenes", len(ix), flush=True)


if __name__ == "__main__":
    fit(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
