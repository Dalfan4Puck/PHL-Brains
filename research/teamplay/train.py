"""Fit skating proposals from human training games on a CPU or CUDA device.

The supplied intent is a conditioning label when fitting. At inference the controller
requests an intent from its current observation. Never read future labels in play.
"""

from argparse import ArgumentParser
from pathlib import Path
import time

import numpy as np
from .lanes import features, signature
from .lessons import FIT, VALIDATE


def game(path):
    with np.load(path, allow_pickle=False) as f:
        z = f["z"]
        y = f["target"]
        u = f["u"]
        xy = f["xy"]
    take = (
        (z[:, 40] == 0)
        & (z[:, 9] == 0)
        & (z[:, 2] < 11.5)
        & (np.abs(z[:, 41]) < 5.75)
        & (z[:, 5] >= 0)
        & (z[:, 5] < 1.05)
    )
    # Never request a future direction. Ask how far to progress, how much mobility to keep, whether to meet the puck.
    z = z[take]
    y = y[take]
    u = u[take]
    xy = xy[take]
    near = np.minimum(z[:, 32], z[:, 35]) < 9.0
    came = (z[:, 17] - y[:, 0]) / (2.0 + np.minimum(8, z[:, 17]))
    hit = (y[:, 1] < 0.88) & (z[:, 29] > 1.0)
    intent = np.column_stack([came.clip(-0.15, 1.15), hit, y[:, 6] / 7.0, y[:, 5]])
    wt = 0.55 + 0.61 * near + 0.22 * (z[:, 36] < 4) + 0.45 * (z[:, 2] < 2) + 0.48 * hit + 0.22 * (came > 0.35)
    wt *= 1.0 - 0.57 * y[:, 8]
    return features(z, intent), u, wt.astype("f"), xy, np.full(len(z), int(path.stem[1:]), int)


def load(folder, ids):
    """Use the registered game IDs even when this folder contains other caches."""
    if tuple(ids) not in (FIT, FIT[:1], VALIDATE):
        raise ValueError("Use the public training games, smoke game or validation set")
    files = [Path(folder) / f"G{i:03d}.npz" for i in ids]
    return tuple(np.concatenate(col) for col in zip(*(game(p) for p in files), strict=True))


def embed(u):
    import torch

    w = u * u.new_tensor([1.85, 1.10, 0.74, 1.36, 1.16])
    v = w.view(len(w), 8, 4, 5)
    return torch.cat(
        (v.mean(2).flatten(1) * 1.3, w[:, :8:2].flatten(1), w.cumsum(1)[:, 3::4].flatten(1) * 0.20), 1
    )


def library(u, k, dev):
    import torch

    def T(z):
        return torch.as_tensor(z, device=dev, dtype=torch.float32)

    x = embed(T(u[np.random.default_rng(1720).choice(len(u), min(68000, len(u)), replace=False)]))
    cen = x[torch.randperm(len(x), device=dev)[:k]]
    for i in range(29):
        cl = (cen.square().sum(1)[None] - 2 * x @ cen.T).argmin(1)
        count = torch.bincount(cl, minlength=k)
        means = torch.zeros_like(cen).index_add_(0, cl, x) / count[:, None].clamp_min(1)
        cen = torch.where((count > 0)[:, None], means, cen)
    closest = torch.full((k,), float("inf"), device=dev)
    ids = torch.zeros(k, device=dev, dtype=torch.long)
    tags = []
    for j in range(0, len(u), 8192):
        obs = embed(T(u[j : j + 8192]))
        d = obs.square().sum(1, keepdim=True) + cen.square().sum(1)[None] - 2 * obs @ cen.T
        tags.append(d.argmin(1).cpu().numpy())
        q, ix = d.min(0)
        ids = torch.where(q < closest, ix + j, ids)
        closest = torch.minimum(q, closest)
    return cen.cpu().numpy(), u[ids.cpu().numpy()].copy(), np.concatenate(tags)


def fit(folder, output, *, steps=7400, device="cpu", smoke=False):
    import torch
    from torch import nn
    import torch.nn.functional as F

    torch.set_num_threads(1)
    dev = device
    if dev == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Pass --device cpu for local training.")
        torch.cuda.set_per_process_memory_fraction(0.13)
    torch.manual_seed(810233)
    tic = time.perf_counter()
    selected = FIT[:1] if smoke else FIT
    f, u, wt, xy, game = load(folder, selected)
    if set(np.unique(game)) != set(selected):
        raise ValueError("Unexpected training IDs")
    print("observations", f.shape, "games", len(np.unique(game)), flush=True)
    # Do not mix windows of the same game into the reference split.
    if not smoke:
        A, U, _, _, G = load(folder, VALIDATE)
        if np.intersect1d(game, G).size:
            raise ValueError("Validation overlap")
    else:
        A, U = f[:2048], u[:2048]
    k = 112

    def T(z):
        return torch.as_tensor(z, device=dev, dtype=torch.float32)

    _, menu, index = library(u, k, dev)
    print(
        "menu",
        menu.shape,
        len(np.unique(menu.reshape(k, -1), axis=0)),
        round(time.perf_counter() - tic, 2),
        flush=True,
    )
    mu = f.mean(0, dtype="f8").astype("f")
    std = (f.std(0, dtype="f8").clip(0.11)).astype("f")

    def scale(z):
        return np.clip((z - mu) / std, -5.0, 5.0).astype("f")

    # Predict course, immediate head changes and future target axes.
    out = 5 * 4 + 12
    model = nn.Sequential(
        nn.Linear(f.shape[1], 208),
        nn.SiLU(),
        nn.Linear(208, 208),
        nn.SiLU(),
        nn.Linear(208, 168),
        nn.SiLU(),
        nn.Linear(168, k + out),
    ).to(dev)
    optim = torch.optim.AdamW(model.parameters(), lr=0.0035, weight_decay=0.080, fused=(device == "cuda"))

    def label(U, Y):
        return np.column_stack(
            [
                U[:, [0, 2, 5, 10]].reshape(len(U), -1),
                Y[:, [1, 3, 5]].reshape(len(U), -1) / np.tile([3.0, 5.0, 1.0, 1.0], 3),
            ]
        ).astype("f")

    x = torch.as_tensor(scale(f), device=dev, dtype=torch.float16)
    y = T(label(u, xy))
    w = T(wt)
    idx = torch.as_tensor(index, device=dev, dtype=torch.long)
    missing = T(scale(np.array([mu], dtype="f")))[0]
    for i in range(steps):
        if i in [int(0.58 * steps), int(0.82 * steps), int(0.94 * steps)]:
            optim.param_groups[0]["lr"] *= 0.35
        ii = torch.randint(len(x), (992,), device=dev)
        z = x[ii].float()
        # Some formations are sparse. Hide allies and opponents independently.
        a = z[:, -76:-4].view(len(z), 4, 18)
        m = torch.rand((len(z), 4, 1), device=dev) < a.new_tensor([0.045, 0.23, 0.035, 0.035])[None, :, None]
        a.masked_fill_(m, 0.0)
        low = torch.rand((len(z), 1), device=dev) < 0.26
        z[:, -4:] = torch.where(low, missing[-4:], z[:, -4:])
        pred = model(z + 0.079 * torch.randn_like(z))
        loss = (
            w[ii]
            * (
                F.cross_entropy(pred[:, :k], idx[ii], label_smoothing=0.024, reduction="none")
                + 1.55 * F.smooth_l1_loss(pred[:, k:], y[ii], reduction="none", beta=0.34).mean(1)
            )
        ).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if i % max(1, steps // 4) == 0 or i == steps - 1:
            with torch.no_grad():
                q = model(T(scale(A[:19000])))
                j = q[:, :k].argmax(1).cpu().numpy()
                a = menu[j, :1]
                truth = U[: len(a), :1]
                label = "smoke training" if smoke else "validation sample"
                print(
                    label,
                    i,
                    round(float(loss.detach().cpu()), 4),
                    "conditional key agreement",
                    np.mean(a == truth, axis=(0, 1)).round(3),
                    round(time.perf_counter() - tic, 2),
                    "s",
                    flush=True,
                )

    payload = dict(
        mu=mu, sd=std, menu=menu, **{key: v.detach().cpu().numpy() for key, v in model.state_dict().items()}
    )
    for k, (dtype, shape) in signature().items():
        a = payload[k]
        if a.dtype.str != dtype or a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Unexpected {k} in trained weights")
    with Path(output).open("xb") as fp:
        np.savez_compressed(fp, **payload)
    return payload


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--smoke", action="store_true", help="One training game and a few updates")
    p.add_argument("--steps", type=int)
    a = p.parse_args()
    if a.steps is not None and a.steps <= 0:
        p.error("Choose a positive update count")
    if a.output.exists() or a.output.suffix != ".npz":
        p.error("Choose a fresh .npz output")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fit(a.folder, a.output, steps=a.steps or (8 if a.smoke else 7400), device=a.device, smoke=a.smoke)


if __name__ == "__main__":
    main()
