"""Fit either steering ensemble from the two public banks of measured shots."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import load, measure
from . import moving
from .train import targets


def training_table(version):
    # Always use the same development games for evaluation. Film used the
    # first 44 and 16 batches of 16 from the two reconstructed sources.
    d = moving.data()
    first = load()
    row = np.arange(len(d["source"]))
    if version == "film":
        keep = (row < 704) | ((row >= 1244) & (row < 1244 + 256))
    elif version == "mixed":
        keep = row >= 0
    else:
        raise ValueError("Choose film or mixed")
    synthetic = [first["obs"], first["arms"][:, :22], first["outcomes"][:, :22],
                 np.zeros(1152, "f"), first["split"][:, 1] > 0, np.zeros(1152, int)]
    real = [d["obs"], d["arms"], d["outcomes"], d["spin"], d["game"] >= 85, d["source"]]
    return tuple(np.concatenate((a, b[keep])) for a, b in zip(synthetic, real))


def labels(o, y):
    base = targets(o, y)
    _, hard, on, placed, _, speed, _, t, x, h, _ = np.moveaxis(y[..., :11], -1, 0)
    sign = np.where(o[:, 30] < o[:, 15], 1.0, -1.0).astype("f")
    err = x * sign[:, None]
    extra = np.stack([
        placed * (speed >= 31), on * (speed >= 30) * (t <= 18),
        on * (err > 0), on * (err < 0), on * (h > 0.58), hard * (abs(x) < 1.35),
        hard * (abs(x) < 2.75) * (h < 1.6), hard * (h > 1.55), on * (abs(x) > 0.80),
        on * (h > 0.15) * (abs(x) > 0.6), hard * (t <= 17), hard * (t <= 14),
    ], -1)
    lateral = np.stack([np.clip(err / 2.1, -3, 3), np.clip(abs(x) / 2.1, 0, 3)], -1)
    return np.concatenate((base[..., :10], extra, base[..., 10:], lateral), -1).astype("f")


def train(x, y, group, device, member, steps):
    torch.manual_seed(271 + member)
    kind = member % 3
    g = torch.as_tensor(group, dtype=torch.long, device=device)
    x, y = (torch.as_tensor(a, device=device) for a in (x, y))
    mu, sd = x.mean((0, 1)), x.std((0, 1)).clamp(min=0.035)
    x = ((x - mu) / sd).clamp(-5, 5)
    net = nn.Sequential(
        nn.Linear(108, 192), nn.SiLU(), nn.Linear(192, 192), nn.SiLU(),
        nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, 29),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0033, weight_decay=0.025, fused=device == "cuda")
    classification = torch.tensor([
        0.24, 0.40, 2.3, 1.8, 1.8, 1, 0.76, 0.68, 0.8, 1.06, 1.32, 1.15, 0.85, 0.85,
        0.79, 0.93, 1.12, 0.55, 1.28, 0.70, 0.87, 0.48,
    ], device=device)
    regression = torch.tensor([1, 1, 0.8, 1, 0.45, 0.84, 0.72], device=device)
    weight = torch.tensor([[1.0, 1, 1], [0.45, 1.1, 1.25], [0.75, 1.4, 0.96]], device=device)[kind][g]
    schedule = [int(steps * z) for z in (0.50, 0.75, 0.9)]
    for i in range(steps):
        if i in schedule:
            opt.param_groups[0]["lr"] *= 0.44
        ids = torch.randint(len(x), (32,), device=device)
        u, v = x[ids], y[ids]
        u = u + torch.randn_like(u) * (0.026 if kind != 1 else 0.045)
        # On a first observation the change in heading is unavailable.
        hidden = torch.rand((len(ids), 1), device=device) < 0.4
        u[:, :, 85] = torch.where(hidden, -mu[85] / sd[85], u[:, :, 85])
        pred = net(u)
        loss = F.binary_cross_entropy_with_logits(pred[:, :, :22], v[:, :, :22], reduction="none")
        err = F.smooth_l1_loss(pred[:, :, 22:], v[:, :, 22:], reduction="none", beta=0.29)
        touch, shot = v[:, :, :1], v[:, :, 1:2]
        mask = torch.cat([touch, touch, shot, shot, torch.ones_like(touch), shot, shot], 2)
        total = (loss * classification).mean((1, 2)) + 0.51 * (mask * regression * err).mean((1, 2))
        opt.zero_grad(set_to_none=True)
        (total * weight[ids]).mean().backward()
        opt.step()
    return dict(mu=mu.cpu().numpy(), sd=sd.cpu().numpy(), **{k: v.cpu().numpy() for k, v in net.state_dict().items()})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("version", choices=("film", "mixed"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int)
    p.add_argument("--out", type=Path, required=True, help="New .npz outside the checked-in weights")
    args = p.parse_args()
    steps = args.steps if args.steps is not None else {"film": 2480, "mixed": 3950}[args.version]
    if steps < 1 or args.out.exists() or args.out.suffix != ".npz":
        p.error("Use a positive step count and a fresh .npz path")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("No CUDA device available")
    torch.set_num_threads(1)
    obs, paths, results, spin, dev, groups = training_table(args.version)
    x = moving.inputs(obs, paths, spin)
    y = labels(obs, results)
    print(args.device, int(sum(~dev)), "training poses", steps, "steps per member", flush=True)
    models = []
    for i in range(6):
        models.append(train(x[~dev], y[~dev], groups[~dev], args.device, i, steps))
        print(i + 1, "of 6 trained", flush=True)
    nets = {k: np.stack([m[k] for m in models]) for k in models[0]}
    if not all(np.isfinite(v).all() for v in nets.values()):
        raise ValueError("Non-finite model")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez_compressed(f, **nets)
    d = moving.data()
    sel = d["game"] >= 85
    o, u = d["obs"][sel], d["arms"][sel]
    index, _ = moving.select(moving.inputs(o, u, d["spin"][sel]), o, u, nets)
    rows = d["outcomes"][sel][np.arange(len(index)), index]
    for k, name in [(1, "shot"), (2, "carry")]:
        print(name, measure(rows[d["source"][sel] == k]))


if __name__ == "__main__":
    main()
