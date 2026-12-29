"""Measure a shooting window before human releases. Uses public training replays only."""

from argparse import ArgumentParser
from itertools import groupby
import json
import math
from pathlib import Path

import numpy as np

from examples.pulse.player import PLANS, aperture, loading_angle, window
from phl_brains.challenge.archive import DEFAULT, blocks, catalog
from phl_brains.ctu.geometry import NET, length, vector
from phl_brains.ctu.reference import arrays, intervals

SKATERS = (0, 1, 2, 3, 5, 6, 7, 8)
OFFSETS = np.arange(4, 9)
COUNTS = (
    "releases",
    "pulse",
    "wide",
    "fast",
    "pulse_fast",
    "wide_fast",
    "other_pulse",
    "other_wide",
    "frames_pulse",
    "frames_wide",
    "extra_early",
)


def compare(x):
    """Present observation only. Preserve Pulse and add a longer backswing."""
    if aperture(x) < 5.0:
        return False, False
    if window(x, PLANS["quick"]):
        return True, True
    if not (
        0.72 <= x["stick.gap"] < 1.10
        and not x["fallen"]
        and 4.5 < x["goal.distance"] <= 23.5
        and x["goal.ahead"] > 1.0
        and x["puck.height"] < 0.27
        and math.hypot(x["puck.vr"] - x["vr"], x["puck.vf"] - x["vf"]) < 8.0
    ):
        return False, False
    side = 1 if x["goal.right"] < x["puck.right"] else -1
    r = (x["puck.right"] + 0.5 * x["hand"]) * side
    f = x["puck.ahead"] - 0.30
    blade = math.atan2((x["stick.right"] + 0.5 * x["hand"]) * side, x["stick.ahead"] - 0.30)
    return False, (
        0.81 < loading_angle(x) < 2.16 and blade - math.atan2(r, f) > 0.018 and 1.16 < math.hypot(r, f) < 2.52
    )


def screens(p, v, hand, side, gap):
    """Sparse evaluation. Read only the body, blade and puck at this observation."""
    result = np.zeros((len(p), 2), bool)
    candidates = np.flatnonzero(
        (gap < 1.10) & (p[:, 1] < 0.29) & (v[:, 19] < 0.5) & (np.hypot(v[:, 0], NET * side - v[:, 1]) <= 23.5)
    )
    if not len(candidates):
        return result
    q, b = p[candidates], v[candidates]
    forward = b[:, 4:6]
    forward = forward / np.maximum(length(forward)[:, None], 0.0001)
    right = forward[:, [1, 0]] * np.array([1, -1], "f")
    goal = [0.0, NET * side] - b[:, :2]

    def local(delta):
        return vector(delta, right, forward).T

    data = {}
    data["goal.right"], data["goal.ahead"] = local(goal)
    data["goal.distance"] = length(goal)
    data["attack_right"], data["attack_ahead"] = side * right[:, 1], side * forward[:, 1]
    data["puck.right"], data["puck.ahead"] = local(q[:, [0, 2]] - b[:, :2])
    data["puck.vr"], data["puck.vf"] = local(q[:, [3, 5]])
    data["vr"], data["vf"] = local(b[:, 2:4])
    data["stick.right"], data["stick.ahead"] = local(b[:, [7, 9]] - b[:, :2])
    data["stick.gap"] = gap[candidates]
    data["puck.height"] = q[:, 1]
    data["close_control"] = (gap[candidates] < 0.88) & (length(q[:, [3, 5]] - b[:, 2:4]) < 8.0)
    for i, row in enumerate(zip(*data.values())):
        obs = dict(zip(data, map(float, row)))
        result[candidates[i]] = compare(dict(obs, hand=float(hand), fallen=0.0))
    return result


def releases(p, b, gap):
    """One unique nearest non-goalie touch for each strong acceleration toward goal."""
    speed = length(p[:, 3:6])
    impulse = np.r_[0.0, length(np.diff(p[:, 3:6], axis=0))]
    good = (
        (speed >= 25)
        & (impulse > 13)
        & (speed > np.roll(speed, 1) + 9)
        & (impulse > np.roll(impulse, 1))
        & (impulse > np.roll(impulse, -1))
    )
    events = {}
    for t in np.flatnonzero(good):
        if t < 8 or t >= len(p) - 1:
            continue
        # At most one actor. A goalie or an ambiguous contact is left out.
        count = b[t - 1 : t + 2, :, 23:25].sum((0, 2))
        near = (gap[t] < 0.82) | (gap[t - 1] < 0.66)
        ids = np.flatnonzero((count > 0) & near)
        if len(ids) != 1 or ids[0] not in SKATERS:
            continue
        i = int(ids[0])
        side = 1 if i < 5 else -1
        dx, dz = -p[t, 0], NET * side - p[t, 2]
        r = math.hypot(dx, dz)
        vx, vz = p[t, 3], p[t, 5]
        if not (3 < r < 32 and side * p[t, 2] < 39 and side * vz > 5.5 and dx * vx + dz * vz > 0):
            continue
        if abs(dz * vx - dx * vz) < 0.31 * r * speed[t]:
            events.setdefault(i, []).append(int(t))
    return events, speed


def tally(screen, shots, speed):
    """Pair both decisions to each release. Never mix periods or players."""
    relevant = np.zeros(len(screen), bool)
    row = np.zeros(len(COUNTS), dtype=np.int64)
    for t in shots:
        frame = t - OFFSETS
        relevant[frame] = True
        seen = screen[frame].any(0)
        row[:3] += [1, *seen]
        if speed[t] >= 32:
            row[3:6] += [1, *seen]
        if seen.all():
            before = OFFSETS[screen[frame, 0]].max()
            after = OFFSETS[screen[frame, 1]].max()
            row[10] += int(after > before)
    # A full eight samples must remain to call a frame unrelated.
    unrelated = (~relevant) & (np.arange(len(screen)) + 8 < len(screen) - 1)
    row[6:8] += screen[unrelated].sum(0)
    row[8:10] += screen.sum(0)
    return row


def game(stream, name):
    sums = np.zeros(len(COUNTS), dtype=np.int64)
    examples = []
    for j, (roster, group) in enumerate(groupby(stream, key=lambda v: v.roster)):
        for section, part in enumerate(intervals(group)):
            if len(part) < 10:
                continue
            p, b = arrays(part)
            gap = length(b[:, :, 7:10] - p[:, None, :3])
            events, speed = releases(p, b, gap)
            for i in SKATERS:
                if not (gap[:, i] < 1.10).any():
                    continue
                side = 1 if i < 5 else -1
                check = screens(p, b[:, i], roster[i][1], side, gap[:, i])
                moments = events.get(i, [])
                sums += tally(check, moments, speed)
                for t in moments:
                    mask = check[t - OFFSETS].any(0)
                    if mask[0]:
                        continue
                    examples.append(
                        dict(
                            game=name,
                            lineup=j,
                            segment=section,
                            skater=i,
                            frame=t,
                            speed=round(float(speed[t]), 2),
                            gained=bool(mask[1]),
                            gaps=[round(float(gap[t - k, i]), 3) for k in OFFSETS[::-1]],
                        )
                    )
    return sums, examples


def measure(folder):
    rows = {}
    for pack in catalog()["packs"]:
        if pack["split"] != "train":
            continue
        expect = [g["id"] for g in pack["games"] if g["build"] == "1692"]
        if not expect:
            continue
        found = []
        for name, stream in groupby(blocks(pack["pack"], folder), key=lambda frame: frame.game):
            if name not in expect:
                continue
            found.append(name)
            rows[name] = game(stream, name)
        if found != expect:
            raise ValueError("Missing a training game")
    if len(rows) != 62:
        raise ValueError("Expected 62 B1692 games")
    return rows


def summarize(rows):
    counts = np.stack([row for row, _ in rows.values()])
    total = counts.sum(0)
    if not total[0] or not total[6]:
        raise ValueError("Too few outcomes for this comparison")
    rng = np.random.default_rng(812914)
    boot = counts[rng.integers(len(rows), size=(10000, len(rows)))].sum(1)
    ok = (boot[:, 0] > 0) & (boot[:, 6] > 0)
    boot = boot[ok]

    def stats(y):
        return np.stack(
            [(y[..., 2] - y[..., 1]) * 100 / y[..., 0], (y[..., 7] / y[..., 6] - 1) * 100], axis=-1
        )

    cases = [c for _, group in rows.values() for c in group]
    return dict(
        games=len(rows),
        counts=dict(zip(COUNTS, map(int, total))),
        change=stats(total).round(2).tolist(),
        interval=np.percentile(stats(boot), [2.5, 97.5], axis=0).round(2).T.tolist(),
        examples=[next((c for c in cases if c["gained"] == k), None) for k in (True, False)],
    )


def report(rows):
    groups = {
        "explore": {k: v for k, v in rows.items() if int(k[1:]) < 85},
        "development": {k: v for k, v in rows.items() if 85 <= int(k[1:]) <= 89},
        "replication": {k: v for k, v in rows.items() if int(k[1:]) >= 90},
    }
    return {name: summarize(data) for name, data in groups.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(json.dumps(report(measure(args.folder)), indent=2))


if __name__ == "__main__":
    main()
