"""Change only the rival stick in a pair of observations. Never simulate a collision with these data."""

from pathlib import Path
import argparse
import numpy as np
import torch
from research.brain import openings
from phl_brains.ctu import geometry as g, skater
from . import sides, pool, run

VARIABLE = [42, 86, 87, 88]
ANGLES = np.radians(np.arange(-40, 41, 5))


def choices(op, x):
    me = int(op.focus)
    rival = 5 - me
    past = op.b[-sides.LOOK - skater.LAG : -skater.LAG, rival]
    right, fwd = g.body_axes(past)
    physical = right * past[:, 1:2]
    root = g.flat(past[:, 4:7]) - 0.50 * right + 0.30 * fwd
    tip = g.blade(past)[0]
    radial = g.flat(tip) - root
    size = np.linalg.norm(radial, axis=1)
    a0 = np.arctan2((radial * physical).sum(1), (radial * fwd).sum(1))
    a = a0[None] + ANGLES[:, None]
    positions = root + size[None, :, None] * (
        np.sin(a)[:, :, None] * physical + np.cos(a)[:, :, None] * fwd
    )
    distance = positions - g.flat(op.b[-sides.LOOK :, me, 4:7])
    right0, fwd0 = g.body_axes(op.b[-sides.LOOK :, me])
    right0 = right0 * op.b[-sides.LOOK :, me, 1:2]
    local = np.stack([(distance * right0).sum(-1), (distance * fwd0).sum(-1)], -1)
    if not np.allclose(local[len(ANGLES) // 2], x[:, 86:88], atol=0.0005, rtol=0):
        raise ValueError("Rival frame mismatch")
    return separate(x, a, local, tip[:, 1])


def separate(x, a, local, height):
    axis = local - x[:, 15:17]
    gaps = np.sqrt((axis**2).sum(-1) + (height - x[:, 18]) ** 2)
    allowed = (np.max(abs(a), axis=1) < np.radians(91)) & (gaps.min(1) > 0.20) & (gaps[:, -1] < 1.80)
    left = np.flatnonzero(allowed & (axis[:, -1, 0] < -0.34))
    right = np.flatnonzero(allowed & (axis[:, -1, 0] > 0.34))
    if not (len(left) and len(right)) or height[-1] > 0.40:
        return
    # Minimize imbalance in proximity. Greater horizontal clearance is not an artificial prize.
    cost = (
        abs(gaps[left, None, -1] - 0.94)
        + abs(gaps[None, right, -1] - 0.94)
        + 1.7 * abs(gaps[left, None, -1] - gaps[None, right, -1])
    ) + 0.06 * (abs(ANGLES[left, None]) + abs(ANGLES[None, right]))
    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    s = [left[i], right[j]]
    if abs(np.diff(gaps[s, -1]).item()) > 0.36:
        return
    new = np.stack([x, x])
    new[:, :, 86:88] = local[s]
    new[:, :, 88] = gaps[s]
    new[:, :, 42] = gaps[s]
    return new, ANGLES[s]


def taped(x, other):
    # Use the opposing view only to construct a consistent shoulder pivot
    # at the observed delay. The player gets no new sensors.
    a, b = x[:, 13:15].T
    c, d = other[:, 13:15].T
    forward = np.column_stack((b * c - a * d, -b * d - a * c))
    right = forward[:, [1, 0]] * np.array([1, -1])
    shoulder = x[:, 80:82] - 0.5 * right * other[:, 10:11] + 0.3 * forward
    radial = x[:, 86:88] - shoulder
    radius = np.linalg.norm(radial, axis=-1)
    yaw = np.arctan2((radial * right).sum(-1), (radial * forward).sum(-1))
    angle = yaw[None] + ANGLES[:, None]
    tips = shoulder + radius[None, :, None] * (
        np.sin(angle)[..., None] * right + np.cos(angle)[..., None] * forward
    )
    # The upright component of the delayed stick is unchanged.
    height = other[:, 26]
    previous = np.sqrt(((x[:, 86:88] - x[:, 15:17]) ** 2).sum(-1) + (height - x[:, 18]) ** 2)
    if not np.allclose(previous, x[:, 88], atol=0.002, rtol=0):
        return
    return separate(x, angle, tips, height)


def contests(a):
    from . import data

    rng = np.random.default_rng(a.seed)
    rows = []
    files = [p for root in a.sources for p in sorted(root.glob("ice-*/link-*.npz"))]
    seen = set()
    for n in rng.permutation(len(files)):
        with np.load(files[n], allow_pickle=False) as f:
            raw = dict(f)
        d = data.collate(raw)
        points = np.where(
            (d["row"][:, 0:1] % 7 == 0)
            & d["valid"]
            & (d["owner"] == 1)
            & (d["view"][:, :, 27] < 0.92)
            & (np.arange(data.N) >= sides.LOOK + skater.LAG - 1)
        )
        for k in rng.permutation(len(points[0])):
            i, t = points[0][k], points[1][k]
            game, tick = map(int, d["row"][i, :2])
            if (game, tick) in seen or game not in pool.GROUPS["learn"]:
                continue
            js = np.arange(t - sides.LOOK + 1, t + 1)
            x = raw["obs"][raw["cuts"][i] + js]
            other = raw["obs"][raw["cuts"][i ^ 1] + js - skater.LAG]
            if x[-1, 82] > 6.4 or x[-1, 17] > 3.25 or x[-1, 29] > 0.92:
                continue
            view = taped(x, other)
            if view is None:
                continue
            rows.append([*view, game, tick, t])
            seen.add((game, tick))
            if len(rows) >= a.count:
                break
        if len(rows) >= a.count:
            break
    if not rows:
        raise ValueError("No paired practice histories")
    d = {k: np.stack(v) for k, v in zip(("x", "angles", "game", "tick", "decision"), zip(*rows))}
    verify(d["x"])
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **d)
    print(
        "Contests",
        len(rows),
        np.unique(d["game"], return_counts=True),
        "median gap",
        np.median(d["x"][:, :, -1, 88], 0).round(3),
    )


def verify(v):
    if v.shape[1:] != (2, sides.LOOK, 152) or not np.isfinite(v).all():
        raise ValueError("Invalid blade pair")
    other = np.setdiff1d(np.arange(152), VARIABLE)
    if not np.array_equal(v[:, 0][:, :, other], v[:, 1][:, :, other]):
        raise ValueError("Changed a second cue")
    if not np.array_equal(v[:, :, :, 42], v[:, :, :, 88]):
        raise ValueError("Invalid pressure")
    gap = v[:, :, -1, 86] - v[:, :, -1, 15]
    if (gap[:, 0] >= 0).any() or (gap[:, 1] <= 0).any():
        raise ValueError("Both sticks must approach from opposite sides")


def gather(a):
    rng = np.random.default_rng(a.seed)
    d = [pool.load(x, "learn") for x in a.sources]
    poolings = [(j, i) for j, k in enumerate(d) for i in np.flatnonzero(k["game"] % 7 == 0)]
    rows = []
    seen = {}
    for p in rng.permutation(len(poolings)):
        j, i = poolings[p]
        game, tick = int(d[j]["game"][i]), int(d[j]["tick"][i])
        last = seen.setdefault(game, [])
        if any(abs(tick - g) < 20 for g in last):
            continue
        op = openings.built(d[j], i)
        x = sides.sensors(op)
        if x[-1, 17] > 3.25 or x[-1, 29] > 0.92 or x[-1, 82] > 6.4:
            continue
        z = choices(op, x)
        if z is None:
            continue
        rows.append([*z, game, tick])
        last.append(tick)
        if len(rows) >= a.count:
            break
    if not rows:
        raise ValueError("No plausible pairs")
    data = {k: np.stack(m) for k, m in zip(("x", "angles", "game", "tick"), zip(*rows))}
    verify(data["x"])
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **data)
    print("Pairs", len(rows), "median blade gap", np.median(data["x"][:, :, -1, 88], 0).round(3))


@torch.inference_mode()
def probe(a):
    torch.set_num_threads(1)
    team = run.Team(a.brain, a.wrist)
    with np.load(a.input, allow_pickle=False) as f:
        x = f["x"]
        games = f["game"]
        ticks = f["tick"]
    verify(x)
    if not np.isin(games, [7, 14, 21, 28, 35]).all():
        raise ValueError("Separate practice games only")
    ctrl = []
    for model in a.models:
        act = np.stack(
            [
                [sides.decisions(team, str(model), view, 672012 + i) for view in v]
                for i, v in enumerate(x)
            ]
        )
        delta = act[:, 0] - act[:, 1]
        feet = (delta[:, :, :5] != 0).any((1, 2))
        turn = delta[:, :, 0].mean(1)
        yaw = delta[:, -1, 7]
        print(
            model.name,
            len(delta),
            "feet",
            feet.sum(),
            "turn + / -",
            sum(turn > 0),
            sum(turn < 0),
            "roll",
            (delta[:, :, 5] != 0).any(1).sum(),
            "yaw",
            round(float(yaw.mean()), 4),
            "abs",
            round(float(abs(yaw).mean()), 4),
            "4+",
            (abs(yaw) > 4).sum(),
            flush=True,
        )
        ctrl.append(act)
    with a.out.open("xb") as f:
        np.savez_compressed(
            f,
            commands=np.stack(ctrl),
            signals=x,
            models=[run.digest(p) for p in a.models],
            game=games,
            tick=ticks,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("gather")
    a.add_argument("dest", type=Path)
    a.add_argument("sources", nargs="+", type=Path)
    a.add_argument("--seed", type=int, default=338936)
    a.add_argument("--count", type=int, default=112)
    a.set_defaults(fn=gather)
    c = sub.add_parser("contests")
    c.add_argument("dest", type=Path)
    c.add_argument("sources", nargs="+", type=Path)
    c.add_argument("--seed", type=int, default=730400)
    c.add_argument("--count", type=int, default=240)
    c.set_defaults(fn=contests)
    b = sub.add_parser("probe")
    for key in ("brain", "wrist", "input", "out"):
        b.add_argument(key, type=Path)
    b.add_argument("models", nargs="+", type=Path)
    b.set_defaults(fn=probe)
    opts = p.parse_args()
    opts.fn(opts)
