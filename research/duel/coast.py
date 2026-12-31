"""Measure drift before teaching pursuit with a learned CTU skating model.

Coordinates are anchored at the present skater and mirrored into one
handedness. The opponent's live pose is available as a training target only.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch

from . import data, pool, stride

DT = stride.SECONDS
K = 5
HOPS = np.arange(1, K + 1) * stride.STRIDE
N = int(HOPS[-1])


def rot(s, c, x):
    a, b = x.unbind(-1)
    return torch.stack([c * a + s * b, c * b - s * a], -1)


def project(o, points):
    s, c = o[..., 13], o[..., 14]
    x, y = np.moveaxis(points - o[..., 11:13], -1, 0)
    return np.stack([c * x + s * y, c * y - s * x], -1)


def relative(o, next_player):
    return project(o, -next_player[..., 11:13])


def rate(o, two):
    return 15 * (two[..., 13] * o[..., 14] - two[..., 14] * o[..., 13])


def state(o, two):
    hand = o[..., 10]
    r = rate(o, two)
    z = np.zeros_like(r)
    return np.stack(
        (z, z, z, hand * o[..., 3], o[..., 4], r * hand, o[..., 5], o[..., 6], o[..., 7]), -1
    )


def move(net, initial, action):
    """Batched eight-decision motion in a fixed frame."""
    x, z, a, r, f, w, bar, boost, slide = initial.unbind(-1)
    v = stride.parameters(r, f, w, bar, boost, slide, action)
    dx, dz, dr, df, da, dw = net(v).unbind(-1)
    # Update stamina only to predict the next step. The player sees the
    # game's actual remaining bar at every decision.
    dash = boost > 0.5
    for k in range(4):
        effort = action[..., k, 2] > 0.5
        dash = effort & (bar > torch.where(dash, 0.0, 0.25))
        bar = (bar - (DT / 4) * torch.where(dash, 0.714, -0.10)).clamp(0, 1)
    s, c = torch.sin(a), torch.cos(a)
    dx = dx + DT * r
    dz = dz + DT * f
    return torch.stack(
        [
            x + c * dx + s * dz,
            z + c * dz - s * dx,
            a + w * DT + da,
            r + dr,
            f + df,
            w + dw,
            bar,
            dash.to(r),
            action[..., 3, 3],
        ],
        -1,
    )


def positions(o, ctrl, valid, game, device):
    # Demand valid positions for the entire test interval, free of contacts.
    clear = (
        (o[:, :, 36] > 0.85)
        & (o[:, :, 82] > 2)
        & (o[:, :, 35] > 2.1)
        & (o[:, :, 32] > 2.1)
        & (o[:, :, 9] < 0.5)
        & valid
    )
    ok = np.lib.stride_tricks.sliding_window_view(clear, N + 1, axis=1).all(-1)
    ok[:, :2] = False
    i, j = np.nonzero(ok & (game[:, None] % 7 == 0))
    here = o[i, j]
    future = o[i[:, None], j[:, None] + HOPS]
    hand = here[:, 10]
    point = (
        project(here[:, None], future[:, :, 11:13]) * np.stack([hand, np.ones_like(hand)], -1)[:, None]
    )
    init = state(here, o[i, j - 2])
    action = ctrl[i[:, None], j[:, None] + np.arange(N), 1, :5].copy()
    action[:, :, 0] *= hand[:, None]
    action = action.reshape(-1, K, 4, 2, 5).mean(3)
    return [torch.as_tensor(t, device=device) for t in (init, point, action, future[:, :, 5])]


def blocks(paths, extra=()):
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            d = {k: f[k] for k in ("row", "view", "controls", "valid", "owner", *extra)}
        if not np.isin(d["row"][:, 0], range(1, 41)).all():
            raise ValueError("Training only")
        keep = np.isin(d["row"][:, 0], pool.GROUPS["learn"])
        d = {k: v[keep] for k, v in d.items()}
        for start in range(0, len(d["row"]), 256):
            rows = {k: v[start : start + 256] for k, v in d.items()}
            pair = rows["row"]
            if (
                len(pair) % 2
                or np.any(pair[::2, :2] != pair[1::2, :2])
                or not (pair[::2, 2] == 0).all()
                or not (pair[1::2, 2] == 5).all()
            ):
                raise ValueError("Unpaired practice")
            o = data.expand(rows.pop("view"))
            # This check detects an incorrect rotation before any training.
            riv = o[np.arange(len(pair)) ^ 1]
            match = relative(o[:, 3:], riv[:, :-3])
            err = np.linalg.norm(match - o[:, 3:, 80:82], axis=-1)
            if (err[rows["valid"][:, 3:]] > 0.02).any():
                raise ValueError("Mismatched rival pose")
            yield o, riv, rows


@torch.no_grad()
def validate(a):
    net = stride.read(a.stride, a.device)
    batches = []
    for o, _, d in blocks(a.inputs):
        batches.append(positions(o, d["controls"], d["valid"], d["row"][:, 0], a.device))
    current, truth, actions, bar = [torch.cat(z) for z in zip(*batches)]
    report = {"n": len(current), "steps": []}
    print("paths", len(current), flush=True)
    initial = current
    for j in range(K):
        current = move(net, current, actions[:, j])
        target = truth[:, j]
        error = (current[:, :2] - target).norm(dim=-1).cpu().numpy()
        straight = (initial[:, 3:5] * ((j + 1) * DT) - target).norm(dim=-1).cpu().numpy()
        stamina = (current[:, 6] - bar[:, j]).abs().mean().item()
        row = dict(
            steps=int(HOPS[j]),
            median=float(np.median(error)),
            p90=float(np.quantile(error, 0.9)),
            coast=float(np.median(straight)),
            barMAE=stamina,
        )
        report["steps"].append(row)
        print(
            row["steps"],
            *[round(x, 4) for x in (row["median"], row["p90"], row["coast"], stamina)],
            flush=True,
        )
    with a.report.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stride", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    validate(p.parse_args())
