"""Fit a small ensemble on recorded transitions. Export numeric arrays, with no executable model."""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .forward import BINARY, load, predict, SCALE


def fit(inputs, out, device="cuda", steps=950, seeds=(214, 407, 928)):
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.memory.set_per_process_memory_fraction(0.10)
    with np.load(inputs, allow_pickle=False) as z:
        x, y, weight, check = (z[k] for k in ("x", "y", "w", "check"))
    if not (check.any() and (~check).any() and np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Training and validation must be finite and nonempty")
    mean = x[~check].mean(axis=0, dtype="f8").astype("f")
    sd = x[~check].std(axis=0, dtype="f8").clip(min=0.01).astype("f")
    X = torch.from_numpy(((x[~check] - mean) / sd).clip(-5, 5)).to(device)
    Y = torch.from_numpy(y[~check]).to(device)
    W = torch.from_numpy(weight[~check]).to(device)
    ensemble = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Linear(96, y.shape[1]),
        ).to(device)
        optim = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.003)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=0.00015)
        for _ in range(steps):
            j = torch.randint(len(X), (640,), device=device)
            p, b = net(X[j]), Y[j]
            ce = F.binary_cross_entropy_with_logits(p[:, :BINARY], b[:, :BINARY], reduction="none").mean(1)
            spatial = F.smooth_l1_loss(p[:, BINARY:], b[:, BINARY:], beta=0.14, reduction="none").mean(1)
            loss = ((ce + 2.0 * spatial) * W[j]).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            schedule.step()
        ensemble.append([layer for layer in net.eval().cpu() if isinstance(layer, nn.Linear)])
        print(seed, round(float(loss.detach()), 4), flush=True)
    data = dict(mean=mean, sd=sd)
    for i, layers in enumerate(zip(*ensemble, strict=True)):
        data[f"w{i}"] = np.stack([layer.weight.detach().numpy().T for layer in layers])
        data[f"b{i}"] = np.stack([layer.bias.detach().numpy()[None] for layer in layers])
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as f:
        np.savez(f, **data)
    truth = y[check]
    guess = predict(load(out), x[check]).mean(0)
    ref = ((x[check][:64] - mean) / sd).clip(-5, 5)
    with torch.inference_mode():
        z = torch.stack(
            [
                nn.Sequential(
                    *[
                        item
                        for i, layer in enumerate(layers)
                        for item in ((layer, nn.SiLU()) if i < 3 else (layer,))
                    ]
                )(torch.from_numpy(ref))
                for layers in ensemble
            ]
        )
        z[:, :, :BINARY] = z[:, :, :BINARY].sigmoid()
        z[:, :, BINARY:] *= torch.from_numpy(SCALE)
        np.testing.assert_allclose(z.mean(0).numpy(), guess[:64], atol=2e-5, rtol=2e-4)

    def cm(a):
        dif = a[:, [0, 1, 5]] - truth[:, [BINARY, BINARY + 1, BINARY + 5]] * SCALE[[0, 1, 5]]
        return round(100 * float(np.linalg.norm(dif, axis=1).mean()), 2)

    p = guess[:, 0]
    print(
        json.dumps(
            dict(
                fit=len(X),
                check=len(p),
                contact=float(truth[:, 0].mean()),
                contactBrier=float(np.square(p - truth[:, 0]).mean()),
                meanOnlyBrier=float(np.square(y[~check, 0].mean() - truth[:, 0]).mean()),
                tipErrorCm=cm(guess[:, BINARY:]),
                unchangedCm=cm(np.zeros_like(guess[:, BINARY:])),
                peakMiB=round(torch.cuda.max_memory_allocated() / 1048576) if device == "cuda" else None,
            )
        )
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("frames", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--steps", type=int, default=950)
    a = p.parse_args()
    fit(a.frames, a.weights, "cpu" if a.cpu else "cuda", a.steps)
