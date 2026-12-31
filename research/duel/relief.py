"""Immediate interventions when a nearby carrier is escaping past the defender."""

import argparse
from pathlib import Path
import numpy as np
from phl_brains.ctu import geometry as g, score
from . import livehands, pool, rake, reach, review

STOP = 14
HORIZON = 42
ACTIONS = rake.ACTIONS
N = rake.N
Sweep = rake.Sweep
EXTRA = (
    "inPlay pastBlade earlyHit heldUnderPressure deniedFull wonFull clearedFull delayedFull "
    "denialTicks safeHit dangerousTicks gapAfter firstStop"
).split()
FIELDS = livehands.FIELDS + EXTRA


def observe(foe, mine, touch, blocked, depth, goalward, beaten, threat, gap, start, against):
    """A slow return still spoils the stop. The 100 ticks include the intervention itself."""
    if not 1 <= start < len(mine):
        raise ValueError("No approach")
    hits = [
        r
        for r in review.disruptions(foe, mine, touch, blocked, depth, goalward, beaten)
        if start <= r["tick"] < start + 35
    ]
    late = [r for r in hits if r["beaten"]]
    sustained = held = cleared = safe = False
    delay = gap_out = 0
    for hit in late:
        t = hit["tick"]
        u = t + 29
        denial = int(np.argmax(np.r_[foe[t : t + 100], True]))
        delay = max(delay, denial)
        if denial >= 30:
            gap_out = max(gap_out, min(gap[u], 4))
            safe |= hit["safe"]
        if denial == 100 and not against:
            sustained = True
            held |= hit["held"]
            cleared |= bool(
                not hit["held"] and gap[u] > 1.4 and depth[u] >= depth[t - 1] and goalward[u] <= 0
            )
    return [
        foe[start - 1],
        beaten[start - 1] and foe[start - 1],
        bool(late),
        any(r["held"] for r in late) and not against,
        sustained,
        held,
        cleared,
        sustained and not (held or cleared),
        delay,
        safe and not against,
        np.sum((foe & beaten & threat & (depth < 25))[start:]),
        gap_out,
        (late[0]["tick"] - start) if late else -1,
    ]


def detail(raw, frames, start, seat):
    b, h = score.samples(frames, raw)
    i = 5 * seat
    j = 5 - i
    sign = 1 if i == 0 else -1
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    goal = np.array([0, -sign * g.NET])
    line = goal - g.flat(puck[:, :3])
    depth = g.length(line)
    goalward = (g.flat(puck[:, 3:]) * line).sum(1) / depth.clip(0.1)
    rival = g.flat(b[:, j, 4:7])
    axis = g.unit(goal - rival)
    beaten = ((rival - g.flat(b[:, i, 4:7])) * axis).sum(1) > 0.65
    fast = (g.flat(b[:, j, 11:14]) * axis).sum(1) > 2.7
    gap = g.length(g.blade(b[:, j])[0] - puck[:, :3])
    touch = (h[:, i, 0] > 0.5) & (h[:, i, 1] > 0.003)
    blocked = (h[:, :, 6:8] > 0).any((1, 2))
    return observe(
        owner == j,
        owner == i,
        touch,
        blocked,
        depth,
        goalward,
        beaten,
        fast,
        gap,
        start,
        raw[-1, 11] * sign < 0,
    )


def setup(a):
    q = pool.load(a.source, "learn")
    if not np.array_equal(q["source"] > 0, (q["shift"] != 0).any(1)):
        raise ValueError("Missing practice labels")
    forward = reach.load_motion(a.motion, "cpu")
    return q, forward, [a.brain, a.wrist, a.player, a.rival, a.motion, a.source]


def record(row, q, j, tally):
    row["translated"] = np.int32(q["source"][j] > 0)
    row["offset"] = q["shift"][j]
    y = row["scores"]
    for key in ("inPlay", "pastBlade", "earlyHit", "deniedFull", "wonFull", "clearedFull"):
        value = y[:, FIELDS.index(key)]
        tally[key] += int(value[0])
        if key not in ("inPlay", "pastBlade"):
            tally[key + "Possible"] += int(value[:-1].any())


if __name__ == "__main__":
    import sys

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("brain", "wrist", "player", "rival", "motion", "source", "dest"):
        p.add_argument(k, type=Path)
    for key, val in [
        ("seed", 951732),
        ("parts", 1),
        ("shard", 0),
        ("count", 999999),
        ("start", 0),
        ("batch", 5),
        ("record", 0),
    ]:
        p.add_argument("--" + key, type=int, default=val)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--follow", action="store_true")
    p.add_argument("--smooth", action="store_true", help="Reduce acceleration while following through")
    p.set_defaults(seat="defender", protect=False)
    args = p.parse_args()
    if args.smooth:
        Sweep, ACTIONS = rake.SmoothFollow, rake.SMOOTH
    elif args.follow:
        Sweep = rake.Follow
        ACTIONS = tuple("follow-" + k if i else k for i, k in enumerate(ACTIONS))
    livehands.collect(args, sys.modules[__name__])
