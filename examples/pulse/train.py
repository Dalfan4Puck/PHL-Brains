"""Rebuild both timing and release models on CUDA or CPU.
Run from the repository root. New files only.
"""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from examples.release.train_moving import training_table, labels
from . import handles, swings, transfer, members
from .release import inputs


def train_timing(X, Y, seed, steps, device):
    torch.manual_seed(seed)
    a, b = [torch.as_tensor(x, device=device) for x in (X, Y)]
    mu = a.mean(0)
    sd = a.std(0).clamp(min=0.04)
    a = ((a - mu) / sd).clamp(-4, 4)
    width = (96, 128, 144)[seed % 3]
    mdl = nn.Sequential(
        nn.Linear(a.shape[1], width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, b[0].numel()),
    ).to(device)
    opt = torch.optim.AdamW(mdl.parameters(), lr=0.0038, weight_decay=0.07, fused=device == "cuda")
    aux = torch.tensor(
        [
            1.4,
            0.8,
            1.05,
            0.87,
            1.23,
            0.72,
            0.84,
            0.79,
            0.87,
            1.18,
            1.0,
            0.85,
            1.0,
            0.81,
            0.7,
            0.59,
            0.72,
            0.41,
            1.1,
            0.55,
            0.61,
            0.7,
        ],
        device=device,
    )
    for j in range(steps):
        if j in (int(0.62 * steps), int(0.88 * steps)):
            opt.param_groups[0]["lr"] *= 0.45
        index = torch.randint(len(a), (72,), device=device)
        x = a[index]
        y = b[index]
        z = mdl(x + torch.randn_like(x) * (0.055 + 0.024 * (seed % 3))).view_as(y)
        diff = z.sigmoid() - y
        relative = diff - diff.mean(1, keepdim=True)
        loss = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        opt.zero_grad(set_to_none=True)
        ((loss + 2.5 * relative.square()) * aux).mean().backward()
        opt.step()
    return dict(
        mu=mu.cpu().numpy(),
        sd=sd.cpu().numpy(),
        **{k: v.detach().cpu().numpy() for k, v in mdl.state_dict().items()},
    )


def table():
    o, u, r, w, m, g = training_table("mixed")
    # One row per candidate outcome. Keep every carry from a game together.
    x = inputs(o, u, w)
    y = labels(o, r)
    a = swings()
    z = inputs(a["obs"], a["arms"][:, None], a["spin"])[:, 0]
    t = labels(a["obs"], a["outcomes"][:, None])[:, 0]
    reliable = (a["drift"][:, 0] < 0.02) & (a["drift"][:, 1] < 0.45)
    choose = reliable & (a["game"] < 85)
    train = x[~m].reshape(-1, x.shape[-1]), y[~m].reshape(-1, y.shape[-1]), np.repeat(g[~m], 22)
    add = z[choose], t[choose], np.full(choose.sum(), 3)
    fit = tuple(np.concatenate(v) for v in zip(train, add))
    return fit


def train_power(X, Y, group, j, steps, width=192, device="cuda"):
    seed = 5834 + j
    torch.manual_seed(seed)
    g = torch.as_tensor(group, dtype=torch.long, device=device)
    a, b = (torch.as_tensor(q, device=device) for q in (X, Y))
    d = a.shape[1]
    mu = a.mean(0)
    sd = a.std(0).clamp(min=0.04)
    a = ((a - mu) / sd).clamp(-5, 5)
    mdl = nn.Sequential(
        nn.Linear(d, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, b.shape[1]),
    ).to(device)
    opt = torch.optim.AdamW(mdl.parameters(), lr=0.0032, weight_decay=0.06, fused=device == "cuda")
    aux = torch.tensor(
        [
            0.29,
            0.51,
            2.65,
            1.9,
            2.05,
            1.0,
            0.70,
            0.77,
            0.85,
            0.88,
            1.55,
            1.39,
            0.98,
            0.98,
            0.84,
            0.70,
            1.18,
            0.65,
            1.39,
            0.94,
            0.66,
            0.49,
        ],
        device=device,
    )
    reg = torch.tensor([1.0, 1.0, 0.82, 1.05, 0.43, 0.83, 0.75], device=device)
    ids0 = (g != 3).nonzero().flatten()
    ids1 = (g == 3).nonzero().flatten()
    w = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.55, 1.3, 1.11, 1.15], [0.7, 1.1, 1.2, 1.0]], device=device)[
        j % 3, g
    ]
    frac = [0.13, 0.21, 0.31][j % 3]
    n = 640
    k = int(n * frac)
    for i in range(steps):
        if i in (int(0.52 * steps), int(0.77 * steps), int(0.92 * steps)):
            opt.param_groups[0]["lr"] *= 0.42
        idx = torch.cat(
            [
                ids0[torch.randint(len(ids0), (n - k,), device=device)],
                ids1[torch.randint(len(ids1), (k,), device=device)],
            ]
        )
        x = a[idx]
        y = b[idx]
        noise = torch.randn_like(x) * (0.03 + 0.009 * (j % 3))
        pred = mdl(x + noise)
        prob = F.binary_cross_entropy_with_logits(pred[:, :22], y[:, :22], reduction="none")
        err = F.smooth_l1_loss(pred[:, 22:], y[:, 22:], reduction="none", beta=0.30)
        hit = y[:, 0]
        shot = y[:, 1]
        mask = torch.stack([hit, hit, shot, shot, torch.ones_like(shot), shot, shot], -1)
        loss = (prob * aux).mean(-1) + 0.50 * (mask * reg * err).mean(-1)
        opt.zero_grad(set_to_none=True)
        (loss * w[idx]).mean().backward()
        opt.step()
    return dict(
        mu=mu.cpu().numpy(),
        sd=sd.cpu().numpy(),
        **{k: v.detach().cpu().numpy() for k, v in mdl.state_dict().items()},
    )


def fit(which, steps, device):
    if which == "power":
        data = table()
        for j in range(6):
            yield train_power(*data, j, steps, device=device)
    else:
        d = handles()
        use = d["game"] < 85
        x = transfer.inputs(d["obs"][use])
        y = d["outcomes"][use]
        for j in range(9):
            yield train_timing(x, y, 803 + j, steps, device)


def main():
    from .check import timing_report, power_report

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("power", "timing"))
    p.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--steps", type=int)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    steps = args.steps if args.steps is not None else (3675 if args.model == "power" else 295)
    if steps < 1 or args.out.suffix != ".npz" or args.out.exists():
        p.error("Choose a positive duration and a new .npz path.")
    torch.set_num_threads(1)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            p.error("CUDA unavailable. Try --device cpu.")
        torch.cuda.set_per_process_memory_fraction(0.22)
    print(args.model, args.device, steps, "steps per member", flush=True)
    nets = []
    for net in fit(args.model, steps, args.device):
        nets.append(net)
        print(len(nets), "trained", flush=True)
    data = (
        {k: np.stack([m[k] for m in nets]) for k in nets[0]}
        if args.model == "power"
        else {f"{j}.{k}": v for j, net in enumerate(nets) for k, v in net.items()}
    )
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Non-finite model")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez_compressed(f, **data)
    if args.model == "power":
        power_report(data)
    else:
        timing_report(members(data))


if __name__ == "__main__":
    main()
