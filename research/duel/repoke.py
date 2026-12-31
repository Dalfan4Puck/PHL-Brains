"""Judge a challenge by its continuation, keeping the first 1.4 seconds separately."""

import argparse
import sys
from pathlib import Path
import numpy as np
from phl_brains.ctu import score, geometry as g
from phl_brains.ctu.protocol import timing
from . import livehands, rake, relief, review, scrimmage

STOP = relief.STOP
HORIZON = 120
EARLY = 140
Sweep = rake.Follow
N = rake.N
ACTIONS = tuple("follow-" + k if j else k for j, k in enumerate(rake.ACTIONS))
EXTRA = (
    "earlyOwn earlyThem earlyGoal earlyDirect earlyClean nearRisk earlyDefense recovered "
    "comeback laterOwn laterThem laterMoving laterRisk"
).split()
FIELDS = relief.FIELDS + EXTRA
setup = relief.setup
record = relief.record


def race(mine, foe, hits, start):
    """Count the first sustained recovery after the first direct interruption."""
    for hit in hits:
        t = hit["tick"]
        if not start <= t < start + 35:
            continue
        for a, b in review.bursts(mine[t : t + 300]):
            if b - a >= 50:
                return True, True, bool(foe[t : t + a].any())
        return True, False, False
    return False, False, False


def detail(raw, frames, start, seat):
    """The early repeat check must be identical to the shorter lesson."""
    b, h = score.samples(frames, raw)
    i = seat * 5
    j = 5 - i
    ends = np.cumsum([timing(k) for k in range(len(frames) - 1)])
    decision = int(np.searchsorted(ends, start)) + 1
    if not 0 < start < len(raw) or ends[decision - 1] != start:
        raise ValueError("Expected a complete approach")
    short = frames[: decision + relief.HORIZON + 1]
    cut = min(start + EARLY, len(raw))
    y = scrimmage.outcome(short, raw[:cut], start, i)
    z = dict(zip(scrimmage.FIELDS_OUT, y, strict=True))
    first = relief.detail(raw[:cut], short, start, seat)
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    mine, foe = owner == i, owner == j
    goal = np.array([0, g.NET if i else -g.NET])
    line = goal - g.flat(puck[:, :3])
    depth = g.length(line)
    speed = (g.flat(puck[:, 3:]) * g.unit(line)).sum(1)
    me = g.flat(b[:, i, 4:7])
    rival = g.flat(b[:, j, 4:7])
    axis = g.unit(goal - rival)
    past = ((rival - me) * axis).sum(1) > 0.65
    fast = (g.flat(b[:, j, 11:14]) * axis).sum(1) > 2.7
    pace = g.length(g.flat(b[:, i, 11:14]))
    touch = (h[:, i, 0] > 0.5) & (h[:, i, 1] > 0.003)
    block = (h[:, :, 6:8] > 0).any((1, 2))
    hits = review.disruptions(foe, mine, touch, block, depth, speed, past)
    challenge = race(mine, foe, hits, start)
    danger = (foe & past & fast & (depth < 25)) | (~mine & (depth < 20) & (speed > 5))
    return [
        *first,
        z["own"],
        z["them"],
        z["goal"],
        z["direct"],
        z["clean"],
        danger[start - 1],
        *challenge,
        mine[cut:].sum(),
        foe[cut:].sum(),
        (mine & (pace >= 4))[cut:].sum(),
        danger[cut:].sum(),
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("brain", "wrist", "player", "rival", "motion", "source", "dest"):
        p.add_argument(k, type=Path)
    for k, v in (
        ("seed", 951732),
        ("parts", 1),
        ("shard", 0),
        ("count", 999999),
        ("start", 0),
        ("batch", 5),
        ("record", 0),
    ):
        p.add_argument("--" + k, type=int, default=v)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(seat="defender", protect=False)
    livehands.collect(p.parse_args(), sys.modules[__name__])
