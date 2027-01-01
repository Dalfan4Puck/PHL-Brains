"""Record physical travel in the decision frame from randomized two-player sparring."""

import argparse
import json
from pathlib import Path

import numpy as np
from phl_brains.ctu import geometry as g
from . import breakup, contrast, pool, spar

LOOK = (20, 40, 60)
WINDOW = 75
FIELDS = "margin own other loose threat opportunity touched separate goals conceded payoff".split()
MOVES = 7 * len(LOOK)
VERSION = "catch-up-1"


def active(x):
    """Use only what the player estimated at the time of the original choice."""
    gap = x[..., -14] * 4
    return (
        (x[..., 2] > 0.54)
        & (x[..., 1] < 0.30)
        & (x[..., 29] < 1.35)
        & (gap > 2.1)
        & (gap < 10)
        & (x[..., -10] * 4 > 0.65)
        & (x[..., -9] * 8 > 2.7)
    )


def near(x):
    return (x[..., 29] < 1.5) & (x[..., -14] * 4 < 10.5) & (x[..., -14] * 4 > 1.2)


def grade(b, h, puck, owner, seat, start, goal):
    """Post-play only. Positive means the pursuit helped, apart from named totals."""
    me = 5 * seat
    target = 5 - me
    first = g.flat(b[:, me, 4:7])
    second = g.flat(b[:, target, 4:7])
    disk = g.flat(puck[:, :3])
    aim = g.unit(np.array([0.0, (1 if seat else -1) * g.NET]) - second)
    distance = g.length(first - disk)
    deficit = ((second - first) * aim).sum(1)
    speed = (g.flat(b[:, target, 11:14]) * aim).sum(1)
    ours = owner == me
    rival = owner == target
    threat = rival & (speed > 2.7) & (deficit > 0.65)
    available = (distance < 2.7) & (puck[:, 1] < 0.5) & (b[:, me, 3] < 0.5)
    tap = (h[:, me, 0] > 0.5) & (h[:, me, 1] > 0.003)
    t = start[:, None] + np.arange(WINDOW)
    valid = t < len(b)
    if (not goal and not valid.all()) or (not valid[:, 0].all()):
        raise ValueError("Incomplete approach")
    ix = t.clip(max=len(b) - 1)

    def secs(mask):
        return 0.01 * (mask[ix] & valid).sum(axis=1)

    gf = (goal * (1 - 2 * seat) > 0) & (t[:, -1] >= len(b) - 1)
    ga = (goal * (1 - 2 * seat) < 0) & (t[:, -1] >= len(b) - 1)
    own = secs(ours)
    other = secs(rival)
    pressure = secs(threat)
    contact = (tap[ix] & valid).any(1)
    early = secs(available)
    clear = secs(available & ~rival)
    score = own - other - 0.55 * pressure + 0.2 * clear + 1.8 * gf - 1.8 * ga
    return np.stack(
        [own - other, own, other, secs(owner < 0), pressure, early, contact, clear, gf, ga, score],
        axis=1,
    )


def project(b, puck, frame, slot, starts):
    """Return the displacement relative to our current body in the original stick axes."""
    if slot not in (0, 5) or len(starts) != len(frame):
        raise ValueError("Wrong seat or history")
    order = np.asarray(starts)[:, None] + np.asarray(LOOK)[None, :] - 1
    at = order.clip(max=len(puck) - 1)
    origin = g.flat(frame[:, slot, 4:7])
    right, front = g.body_axes(frame[:, slot])

    def relative(positions):
        return g.vector(positions[at] - origin[:, None], right[:, None], front[:, None])

    skater = relative(g.flat(b[:, slot, 4:7]))
    other = relative(g.flat(b[:, 5 - slot, 4:7]))
    disk = relative(g.flat(puck[:, :3]))
    return np.concatenate([skater, other, disk, (order < len(puck))[..., None]], axis=-1)


class Paths:
    width = MOVES + len(FIELDS)

    @staticmethod
    def measure(stage, b, h, puck, owner, seat, starts, decision, x, goal):
        slot = seat * 5
        frame = np.stack([stage.frames[j].b for j in decision])
        f = np.stack([stage.frames[j].f for j in decision])
        me = frame[:, slot]
        right, front = g.body_axes(me)

        def vector(v):
            return g.vector(g.flat(v), right, front)

        # Check parity with the policy, including red and blue, either handedness and first frame.
        for left, right_x, scale in (
            (vector(me[:, 11:14]), x[:, 49:51], 8),
            (vector(f[:, 4:7] - me[:, 4:7]), x[:, 63:65], 3),
            (vector(f[:, 7:10]), x[:, 51:53], 10),
            (vector(g.blade(me)[0] - me[:, 4:7]), x[:, 65:67], 2),
        ):
            if np.max(abs((left / scale).clip(-3, 3) - right_x)) > 2e-5:
                raise ValueError("History uses different stick axes")
        motion = project(b, puck, frame, slot, starts)
        metrics = grade(b, h, puck, owner, seat, starts, goal)
        return np.column_stack([motion.reshape(len(x), -1), metrics])


def export(folder, start, stop, dest):
    values, meta, counts = breakup.extract(folder, start, stop, selector=near, trajectory=Paths)
    if not np.isfinite(values["y"]).all() or not np.isin(values["game"], pool.GROUPS["learn"]).all():
        raise ValueError("Invalid recorded play")
    counts.update(active=int(active(values["x"]).sum()))
    print(start, stop, counts, flush=True)
    cfg = dict(start=start, stop=stop, config=meta, counts=counts, version=VERSION)
    with dest.open("xb") as f:
        np.savez(f, header=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"), **values)


def dataset(path):
    with np.load(path, allow_pickle=False) as f:
        info = json.loads(f["header"].tobytes())
        data = {k: f[k] for k in ("x", "scores", "mask", "act", "game", "base", "y")}
    n = len(data["game"])
    if (
        info.get("version") != VERSION
        or not 0 <= info["start"] < info["stop"]
        or info["stop"] != info["config"]["trained"]
        or info["counts"]["eligible"] != n
        or not np.isin(data["game"], pool.GROUPS["learn"]).all()
        or (data["game"] % 7 == 0).any()
        or data["x"].shape != (n, spar.INPUT)
        or data["y"].shape != (n, Paths.width)
        or not near(data["x"]).all()
        or int(active(data["x"]).sum()) != info["counts"]["active"]
        or data["mask"].shape != (n, 3)
        or data["act"].shape != (n, 3)
        or data["base"].shape != (n, 3)
        or data["scores"].shape != (n, contrast.COUNT)
        or not (data["mask"][:, :2] == 1).all()
        or not ((0 <= data["act"]) & (data["act"] < np.array(spar.SIZES))).all()
        or not all(np.isfinite(t).all() for t in data.values())
    ):
        raise ValueError("Invalid skating records")
    return data, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("begin", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    export(a.root, a.begin, a.end, a.out)


if __name__ == "__main__":
    main()
