"""Score a real attempt to take the puck away from a checking blade."""

import numpy as np
from phl_brains.ctu import geometry as g, score
from . import review, room

EXTRA = "had kept25 kept50 gapGain openGap puckTravel bladeMove handExit touched rivalHit rivalStrip opponentReturn".split()


def active(x):
    # First three inputs are the current loose, ours, rival estimates in compete.features.
    return x[1] > 0.53


def pull(start, mine, center, axes, disk, tip, rival, touch):
    t = start - 1
    u = t + 25
    if t < 0:
        raise ValueError("Missing pre-action frame")
    had = bool(mine[t])
    short = u >= len(mine) or not mine[t : u + 1].all()
    longer = t + 50 < len(mine) and mine[t : t + 51].all()
    if short:
        return [had, False, False, 0.0, False, 0.0, 0.0, False, False]
    lane = disk[t] - rival[t]
    away = g.unit(lane)
    initial = g.length(lane)
    opened = float(g.length(disk[u] - rival[u]) - initial)

    def shift(v):
        return room.change(v[t], v[u], center[t], center[u], axes[t], axes[u], away)[1]

    a, b = shift(disk), shift(tip)
    moved = bool(touch[t + 1 : u + 1].any())
    can = initial > 0.01 and initial <= 2.45 and opened >= 0.30
    return [had, True, longer, opened, can, a, b, bool(can and moved and min(a, b) >= 0.24), moved]


def detail(raw, frames, start, seat):
    i = seat * 5
    j = 5 - i
    b, h = score.samples(frames, raw)
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    mine = owner == i
    theirs = owner == j
    touch = (h[:, :, 0] > 0.5) & (h[:, :, 1] > 0.003)
    blocked = (h[:, :, 6:8] > 0).any((1, 2))
    center = g.flat(b[:, i, 4:7])
    tip = g.flat(g.blade(b[:, i])[0])
    rival = g.flat(g.blade(b[:, j])[0])
    axes = np.stack(g.body_axes(b[:, i]), axis=1)
    features = pull(start, mine, center, axes, g.flat(puck[:, :3]), tip, rival, touch[:, i])
    empty = np.zeros(len(mine))
    hits = review.disruptions(mine, theirs, touch[:, j], blocked, empty, empty, empty.astype(bool))
    events = [r for r in hits if start <= r["tick"] < start + 45]
    return [*features, bool(events), any(h["held"] for h in events), theirs[start : start + 50].any()]


def hints(y, names):
    d = {k: y[..., j] for j, k in enumerate(names)}
    moment = d["clock"] * 0.01
    net = (d["own"] - d["them"]) * moment
    exit = (
        0.23 * d["kept25"]
        + 0.32 * d["kept50"]
        + 0.20 * d["openGap"]
        + 0.18 * d["handExit"]
        + 0.12 * d["exit"]
        + 0.11 * d["crossed"]
    )
    cost = (
        0.31 * d["rivalHit"]
        + 0.28 * d["rivalStrip"]
        + 0.15 * d["opponentReturn"]
        + 0.07 * d["reversals"]
        + 0.018 * d["jerk"].clip(0, 9)
        + 0.14 * d["wall"]
        + 0.15 * d["chips"]
        + 0.12 * d["crowded"]
    )
    utility = (
        net
        + exit
        - cost
        + 0.28 * d["moving"] * moment
        + 0.11 * d["progress"].clip(-5, 5) / 5
        + 0.18 * (d["lastOwn"] - d["lastThem"])
        - 0.30 * d["breakaway"]
        + 3 * d["goal"]
    )
    return np.stack(
        [
            utility / 1.8,
            net,
            d["own"],
            d["them"],
            d["kept25"],
            d["kept50"],
            d["openGap"],
            d["handExit"],
            d["gapGain"].clip(-1, 1),
            d["touched"],
            d["rivalHit"],
            d["rivalStrip"],
            d["opponentReturn"],
            d["moving"],
            d["goal"],
            cost,
        ],
        -1,
    )


def passes(stats):
    a, b = stats["before"], stats["after"]
    return (
        stats["changed"] >= 10
        and stats["margin"] > 0.005
        and stats["reward"] > 0
        and b["goal"] >= a["goal"]
        and b["moving"] >= a["moving"]
        and b["handExit"] >= a["handExit"]
        and b["reversals"] <= a["reversals"] + 0.10 * stats["changed"]
    )
