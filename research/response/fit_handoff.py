"""Train the classifier on whole games apart from the practice probes."""

import time
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

EXAMPLES = (13069883, "f78a153167ba52f0cac07025ea8c6ef46db8b3f8a442d41db71c52acd118b31f")
TRAIN = [60, 61, 67, 69, 73, 75, 81, 84, 90, 91, 93, 95, 96, 98, 103]
VAL = [68, 92, 94, 101]


def train(data, out, device="cuda"):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    started = time.monotonic()
    if Path(out).exists():
        raise ValueError("Choose a new file")
    data = Path(data)
    if data.stat().st_size != EXAMPLES[0]:
        raise ValueError("Get the examples from handoff-1")
    buf = data.read_bytes()
    if sha256(buf).hexdigest() != EXAMPLES[1]:
        raise ValueError("Unexpected training set")
    with np.load(BytesIO(buf), allow_pickle=False) as d:
        obs, y, mask, game = [d[k] for k in ("x", "y", "mask", "game")]
    train = np.flatnonzero(np.isin(game, TRAIN))
    dev = np.flatnonzero(np.isin(game, VAL))
    if set(TRAIN) & set(VAL) or (len(train), len(dev)) != (39458, 7101):
        raise ValueError("Examples must be split by source game")
    print("fit", len(train), "validation", len(dev), device, flush=True)
    x = torch.tensor(obs, dtype=torch.float32)
    mu = x[train].mean(0)
    std = x[train].std(0).clamp(min=0.09)
    x = ((x - mu) / std).clamp(-4.5, 4.5).to(device)
    y = torch.tensor(y, device=device)
    mask = torch.tensor(mask, device=device)
    train = torch.tensor(train, device=device)
    dev = torch.tensor(dev, device=device)
    weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.72, 1.22, 1.06, 1.0, 1.5, 1.0], device=device)
    print("validation average", ((y[dev] * mask[dev]).sum(0) / mask[dev].sum(0)).cpu().numpy().round(3))

    def loss(model, ids):
        pred = model(x[ids])
        cost = F.binary_cross_entropy_with_logits(pred, y[ids], reduction="none") * weights
        return (cost * mask[ids]).sum() / mask[ids].sum()

    def assess(p):
        s = mask[dev]
        truth = y[dev]
        return ((p - truth).square() * s).sum(0) / s.sum(0)

    prior = (y[train] * mask[train]).sum(0) / mask[train].sum(0)
    print("naive Brier", assess(prior).cpu().numpy().round(4))
    stack = []
    preds = []
    for seed in range(4):
        torch.manual_seed(12708 + seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 80),
            nn.SiLU(),
            nn.Linear(80, y.shape[1]),
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0021, weight_decay=0.011)
        top = float("inf")
        for n in range(20):
            if n in (10, 16):
                opt.param_groups[0]["lr"] *= 0.34
            for take in train[torch.randperm(len(train), device=device)].split(768):
                opt.zero_grad(set_to_none=True)
                cost = loss(net, take)
                cost.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                opt.step()
            with torch.no_grad():
                v = loss(net, dev).item()
                if v < top:
                    top = v
                    epoch = n + 1
                    best = {
                        f"{s}{i}": getattr(net[2 * i], attr).detach().cpu().numpy().copy()
                        for i in range(4)
                        for s, attr in [("w", "weight"), ("b", "bias")]
                    }
                    saved = net(x[dev]).sigmoid()
        stack.append(best)
        preds.append(saved)
        print(seed, epoch, round(top, 5), round(time.monotonic() - started, 1), flush=True)
    prob = torch.stack(preds).mean(0)
    print("validation Brier", assess(prob).cpu().numpy().round(4))
    for lo, hi in [(0, 0.35), (0.35, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.0)]:
        j = (prob[:, 6] >= lo) & (prob[:, 6] < hi) & (mask[dev, 6] > 0)
        if j.any():
            print(
                "hold 0.50",
                lo,
                hi,
                int(j.sum()),
                *np.round(
                    [float(prob[j, 6].mean()), float(y[dev[j], 6].mean()), float(y[dev[j], 8].mean())], 3
                ),
            )
    with open(out, "xb") as file:
        np.savez_compressed(
            file, mean=mu.numpy(), std=std.numpy(), **{k: np.stack([a[k] for a in stack]) for k in stack[0]}
        )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("examples", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    train(args.examples, args.out, args.device)


if __name__ == "__main__":
    main()
