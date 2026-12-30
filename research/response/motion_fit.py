"""Fit blade motion using public training games and the inverse wrist map using CTU practice.

Inference only needs the two files from the motion-1 release. See MOTION.md.
"""

import json
import re
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .motion import angles, inputs, state


def inverse(stats, ridge=0.00067):
    """Solve for 18 angular offsets from the 59 input features."""
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Use a positive ridge penalty")
    with np.load(stats, allow_pickle=False) as z:
        sd, xtx, xty, n = (z[p] for p in ("sd", "xtx", "xty", "count"))
    if sd.shape != (59,) or xtx.shape != (59, 59) or xty.shape != (59, 18) or n.shape != () or int(n) < 1:
        raise ValueError("Wrong dimensions for the CTU fit")
    if not np.all(sd > 0) or not all(np.isfinite(q).all() for q in (sd, xtx, xty)):
        raise ValueError("Invalid CTU fit")
    return (np.linalg.solve(xtx + np.eye(len(sd)) * int(n) * ridge, xty) / sd[:, None]).astype("f")


def group(path):
    name = path.name
    meta = json.loads((path.parent.parent / "shifts" / name.replace("npz", "json")).read_bytes())
    m = re.search(r"G(\d+)", meta["start"])
    if not m or not 1 <= int(m[1]) <= 112:
        return
    gn = int(m[1])
    if gn in [63, 64, 65, 66, 71, 72, 79, 80, 97, 99, 102, 104]:
        return
    with np.load(path, allow_pickle=False) as z:
        b, p, h, roles, flag, cmd = [z[k] for k in ("body", "puck", "hand", "roles", "flag", "played")]
    close = (np.linalg.norm(b[:, :, [7, 8, 9]] - p[:, None, :3], axis=-1) < 2.2) & (b[:, :, 8] < 0.42)
    good = close & (roles[None] > 0) & (np.arange(10)[None] % 5 < 4) & (flag[:, :, 3] == 0)
    t, i = np.where(good[2:-9])
    if not len(i):
        return
    t += 2
    ix = t[:, None] + np.array([0, 3, 6, 9])
    samples = b[ix, i[:, None]]
    sign = h[i]

    def axes(m):
        f = m[..., 4:6]
        f = f / np.maximum(0.01, np.linalg.norm(f, axis=-1, keepdims=True))
        r = f[..., [1, 0]] * [1.0, -1.0]
        return f, r

    f, r = axes(samples)
    raw = samples[:, :, [7, 9]] - samples[:, :, :2]
    g = np.stack((sign[:, None] * (r * raw).sum(-1), (f * raw).sum(-1), samples[:, :, 8]), -1)
    old = axes(b[t - 1, i])[0]
    spin = (f[:, 0, 0] * old[:, 1] - f[:, 0, 1] * old[:, 0]) * sign / np.take([0.03, 0.03, 0.04], t % 3)

    def para(u):
        return np.column_stack([sign * (r[:, 0] * u).sum(1), (f[:, 0] * u).sum(1)])

    skates = para(b[t, i, 2:4])
    v = para(b[t, i][:, [10, 12]]) - skates
    rotation = np.column_stack((-g[:, 0, 1], g[:, 0, 0])) * spin[:, None]
    velocity = np.column_stack((v + rotation, b[t, i, 11]))
    u = cmd[t[:, None] + np.arange(-2, 9), i[:, None] // 5, i[:, None] % 5, 6:].copy()
    u[:, :, 1] *= sign[:, None]
    base = u[:, 1]
    delta = base - u[:, 0]
    x = inputs(g[:, 0], delta, velocity, skates, spin, base, g[:, 1:])
    y = u[:, 2:] - base[:, None]
    direct = angles(g[:, 1:]) - base[:, None]
    ok = (
        (np.max(np.abs(u[:, :, 1]), axis=1) < 92.6)
        & (np.max(np.abs(y), axis=(1, 2)) < 73.0)
        & (np.abs(spin) < 5.6)
        & (g[:, :, 1].min(1) > 0.15)
    )
    ok &= (
        (np.max(np.abs(x), 1) < 800.0)
        & np.isfinite(x).all(1)
        & np.isfinite(y).all((1, 2))
        & (np.max(np.abs(velocity), 1) < 30.0)
    )
    if ok.any():
        return gn, x[ok], y[ok].reshape(ok.sum(), 18), direct[ok]


def collect_inverse(folder, stats):
    """Derive anonymous sufficient statistics from local training shifts."""
    path = folder / "advice"
    tr = []
    dev = []
    for k, p in enumerate(sorted(path.glob("*.npz"))):
        v = group(p)
        if not v:
            continue
        gn, x, y, a = v
        (tr if gn % 5 else dev).append((x, y, a))
        if k % 100 == 0:
            print(k, len(tr), len(dev), flush=True)
    if not tr or not dev:
        raise ValueError(
            "Expected local Night 3 training shifts and their advice. Use the published normal equations if you only have the release."
        )
    x, y, _ = [np.concatenate(d, axis=0) for d in zip(*tr)]
    val, truth, direct = [np.concatenate(d, axis=0) for d in zip(*dev)]
    sd = x.std(0).clip(0.04)
    sd[0] = 1
    z = (x / sd).astype("d")
    xtx = z.T @ z
    with stats.open("xb") as f:
        np.savez_compressed(f, sd=sd, xtx=xtx, xty=z.T @ y, count=np.array(len(x), dtype="i8"))
    W = inverse(stats)
    print(x.shape, val.shape)
    pred = val @ W
    for name, e in [
        ("fixed", truth),
        ("angle", truth - direct.repeat(3, axis=1).reshape(-1, 18)),
        ("inverse", truth - pred),
    ]:
        print(name, np.round(np.mean(np.abs(e).reshape(-1, 9, 2), 0)[[0, 3, 6, 8]].flatten(), 2))


def data(game):
    if not 1 <= game <= 40:
        raise ValueError("Training uses G001–034 and development uses G035–040")
    from research import replays

    g = replays.load(f"G{game:03d}")
    from phl_brains.ctu import tracking

    for k, sl in enumerate(g.stretches()):
        b = g.body[sl]
        p = g.puck[sl]
        T = len(b)
        flags = g.flag[sl]
        if T < 16:
            continue
        gaps = np.linalg.norm(b[:, :, 7:10] - p[:, None, :3], axis=2)
        slip = np.linalg.norm(b[:, :, 2:4] - p[:, None, [3, 5]], axis=2)
        a, d = np.partition(gaps, 1, axis=1)[:, :2].T
        s = gaps.argmin(axis=1)
        time = np.arange(T)
        got = (
            (s % 5 != 4)
            & (a < 0.88)
            & (d - a > 0.12)
            & (slip[time, s] < 8)
            & (flags[time, s, 3] < 0.5)
            & (p[:, 1] < 0.5)
        )
        _, owner = tracking.spells(np.where(got, s, -1), gaps)
        r = np.lib.stride_tricks.sliding_window_view(owner, 10)
        t = np.flatnonzero((r[:, 0] >= 0) & np.all(r == r[:, :1], axis=1) & (np.arange(len(r)) >= 3))
        if not len(t):
            continue
        slot = owner[t].astype(int)
        hand = g.hand[k, slot]
        team = np.where(slot < 5, 1.0, -1.0)

        def features(j):
            m = b[j, slot]
            q = p[j]
            h = m[:, 4:6]
            h = h / np.maximum(0.01, np.linalg.norm(h, axis=1, keepdims=True))
            right = h[:, [1, 0]] * [1.0, -1.0]
            old = b[j - 1, slot, 4:6]
            old = old / np.maximum(0.01, np.linalg.norm(old, axis=1, keepdims=True))
            omega = 30 * (h[:, 0] * old[:, 1] - h[:, 1] * old[:, 0]) * hand

            def rotate(u):
                return np.column_stack((hand * (right * u).sum(1), (h * u).sum(1)))

            pos = rotate(q[:, [0, 2]] - m[:, :2])
            blade = rotate(m[:, [7, 9]] - m[:, :2])
            disk = rotate(q[:, [3, 5]] - m[:, 2:4])
            tip = rotate(m[:, [10, 12]] - m[:, 2:4])
            speed = np.column_stack(
                (
                    np.linalg.norm(m[:, 2:4], axis=1),
                    (m[:, 2:4] * h).sum(1),
                    hand * (m[:, 2:4] * right).sum(1),
                )
            )
            advance = np.column_stack((-h[:, 0] * team * hand, h[:, 1] * team))
            return pos, blade, disk, tip, speed, omega, advance

        p0, a0, v0, s0, m0, w0, front = features(t)
        p1, a1, v1, s1, m1, w1, front1 = features(t + 9)
        rival = 5 - (slot // 5) * 5
        far = b[t[:, None] - 3, rival[:, None] + np.arange(4)]
        own = b[t, slot, :2]
        dist = np.linalg.norm(far[:, :, :2] - own[:, None], axis=2)
        idx = dist.argmin(1)
        reach = np.linalg.norm(far[np.arange(len(t)), idx, 7:10] - p[t, :3], axis=1)
        pressure = np.minimum(np.column_stack((dist.min(1), reach)), 8.0)
        wall = np.minimum(13.5 - np.linalg.norm(np.maximum(np.abs(own) - [9.0, 33.0], 0), axis=1), 7.0)
        x = state(p0, a0, v0, s0, m0, w0, front, pressure, wall, b[t, slot, 8])
        # Human movement of the disk, the blade relative to the disk, and puck flow in the turning frame.
        relative = v1 + w1[:, None] * np.column_stack((-p1[:, 1], p1[:, 0]))
        future = []
        for dt in (3, 6, 9):
            future.extend((features(t + dt)[1] - a0, b[t + dt, slot, 8]))
        y = np.column_stack([p1 - p0, a1 - p1, relative, *future]).astype("f")
        ok = (
            (np.linalg.norm(v0, axis=1) < 9.0)
            & (np.abs(w0) < 5.8)
            & (np.abs(w1) < 5.8)
            & (m0[:, 0] > 2.0)
            & (m1[:, 0] > 2.0)
        )
        ok &= (
            (np.max(np.abs(y[:, :2]), 1) < 3.0)
            & (np.max(np.abs(relative), 1) < 9.0)
            & np.all(np.isfinite(x), axis=1)
            & (np.max(np.abs(y[:, 6:]), axis=1) < 3.6)
            & np.isfinite(y).all(axis=1)
        )
        yield x[ok], y[ok], np.full(ok.sum(), game, "i2")


def make(out, first=1, last=40):
    pieces = []
    for g in range(first, last + 1):
        pieces.extend(data(g))
        if g % 8 == 0:
            print(g, sum(len(x[0]) for x in pieces))
    x, y, g = map(np.concatenate, zip(*pieces))
    print(x.shape, y.shape, np.round(np.std(y, 0), 2), flush=True)
    with open(out, "xb") as f:
        np.savez_compressed(f, x=x, y=y, game=g)


def train(path, dest, device="cpu"):
    """Fit to recorded paths. Hold out six whole games before clustering."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Choose CPU or use a CUDA-enabled PyTorch installation")
    torch.set_num_threads(1)
    torch.manual_seed(27047)
    start = time.monotonic()
    with np.load(path, allow_pickle=False) as data:
        game = data["game"]
        if not np.array_equal(np.unique(game), np.arange(1, 41)):
            raise ValueError("Expected all 40 development games")
        x = torch.from_numpy(data["x"])
        y = torch.from_numpy(data["y"])
    tr = torch.from_numpy(np.flatnonzero(game < 35))
    va = torch.from_numpy(np.flatnonzero(game >= 35))
    print("examples", len(tr), len(va), flush=True)
    mean = x[tr].mean(0)
    std = x[tr].std(0).clamp(min=0.11)
    x.sub_(mean).div_(std).clamp_(-5, 5)
    scale = y[tr].std(0).clamp(min=0.13)
    scale[[8, 11, 14]] = scale[[8, 11, 14]].clamp(min=0.22)
    target = (y / scale).clamp(-3.9, 3.9)
    # Construct a vocabulary of moves from training plays alone. No locations or game IDs.
    M = 36
    c = target[tr[torch.randperm(len(tr))[:M]]]
    for step in range(20):
        some = target[tr[torch.randperm(len(tr))[:44000]]]
        code = torch.cdist(some, c).argmin(1)
        c = c.zero_().index_add_(0, code, some) / torch.bincount(code, minlength=M)[:, None].clamp(min=1)
    label = torch.cat([torch.cdist(q, c).argmin(1) for q in target.split(8192)])
    model = nn.Sequential(
        nn.Linear(x.shape[1], 144),
        nn.SiLU(),
        nn.Linear(144, 144),
        nn.SiLU(),
        nn.Linear(144, 112),
        nn.SiLU(),
        nn.Linear(112, M * 16),
    )
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0023, weight_decay=0.009)
    base = target[va].abs().mean(0) * scale
    prob = torch.bincount(label[tr], minlength=M).float() / len(tr)
    print(
        "empirical",
        round(float(-prob[label[va]].log().mean()), 3),
        "stationary MAE",
        (base.cpu().numpy()).round(3),
    )
    best = float("inf")
    x, target, c, scale, label, y = (v.to(device) for v in (x, target, c, scale, label, y))
    tr = tr.to(device)
    va = va.to(device)
    for e in range(20):
        if e in (10, 16):
            opt.param_groups[0]["lr"] *= 0.40
        for j in tr[torch.randperm(len(tr), device=device)].split(1024):
            pred = model(x[j]).view(-1, M, 16)
            idx = label[j]
            cost = F.cross_entropy(pred[:, :, 0], idx, label_smoothing=0.025)
            local = pred[torch.arange(len(j), device=device), idx, 1:] + c[idx]
            error = F.smooth_l1_loss(local, target[j], beta=0.30)
            loss = cost + 1.17 * error + 0.048 * pred[:, :, 1:].square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.4)
            opt.step()
        if e % 2 == 1 or e == 0:
            with torch.no_grad():
                res = torch.cat([model(x[j]) for j in va.split(2048)]).view(-1, M, 16)
                score = F.cross_entropy(res[:, :, 0], label[va]).item()
                average = torch.sum(
                    torch.softmax(res[:, :, :1], 1) * (c + res[:, :, 1:].clip(-1.8, 1.8)), 1
                )
                mae = (y[va] - average * scale).abs().mean(0).cpu().numpy()
                print(
                    e + 1,
                    round(time.monotonic() - start, 1),
                    round(float(score), 4),
                    mae[[0, 2, 6, 9, 12, 13, 14]].round(3),
                )
                if score < best:
                    best = score
                    parameters = dict(
                        mean=mean.cpu().numpy(),
                        std=std.cpu().numpy(),
                        centres=c.cpu().numpy(),
                        scale=scale.cpu().numpy(),
                    )
                    for n in range(4):
                        parameters["w" + str(n)] = model[2 * n].weight.detach().cpu().numpy().copy()
                        parameters["b" + str(n)] = model[2 * n].bias.detach().cpu().numpy().copy()
    with open(dest, "xb") as f:
        np.savez_compressed(f, **parameters)


def main():
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="job", required=True)
    make_data = sub.add_parser("sample", help="Read G001–G040 from the replay library")
    make_data.add_argument("out", type=Path)
    prior = sub.add_parser("fit", help="Train the path proposal network")
    prior.add_argument("data", type=Path)
    prior.add_argument("out", type=Path)
    prior.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    replay = sub.add_parser(
        "calibrate", help="Optional. Recreate the sufficient statistics with local Night 3 practice tapes"
    )
    replay.add_argument("practice", type=Path)
    replay.add_argument("out", type=Path)
    fit = sub.add_parser("inverse", help="Fit wrist orders from aggregate practice statistics")
    fit.add_argument("stats", type=Path)
    fit.add_argument("out", type=Path)
    fit.add_argument("--ridge", type=float, default=0.00067)
    opt = cli.parse_args()
    if opt.out.exists():
        cli.error("Choose a new output file")
    opt.out.parent.mkdir(exist_ok=True, parents=True)
    if opt.job == "sample":
        make(opt.out)
    elif opt.job == "fit":
        train(opt.data, opt.out, opt.device)
    elif opt.job == "calibrate":
        collect_inverse(opt.practice, opt.out)
    elif opt.job == "inverse":
        w = inverse(opt.stats, opt.ridge)
        with opt.out.open("xb") as f:
            np.savez_compressed(f, weight=w)


if __name__ == "__main__":
    main()
