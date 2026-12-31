"""Add an individual cost for losing contact with the play while nobody holds the puck."""

import argparse
import base64
import gzip
import json
from pathlib import Path
import numpy as np
from phl_brains.ctu import geometry as g, score
from . import review


def recent(signal, span):
    t = np.arange(len(signal))
    prev = np.maximum.accumulate(np.where(signal, t, -span))
    return t - prev < span


def cost(b, h, puck, owner, shots, k):
    i = k * 5
    j = 5 - i
    disk = g.flat(puck[:, :3])
    speed = g.flat(b[:, i, 11:14])
    me = g.flat(b[:, i, 4:7])
    them = g.flat(b[:, j, 4:7])
    u = g.flat(puck[:, 3:6])
    home = np.array([0, g.NET if k else -g.NET])
    danger = (g.unit(home - disk) * u).sum(-1)
    behind = ((them - me) * g.unit(home - them)).sum(-1) > 0.65
    depth = g.length(home - disk)
    contacted = (h[..., 0] > 0.5) & (h[..., 1] > 0.003)
    block = (h[..., 6:8] > 0).any((1, 2))
    hits = review.disruptions(owner == j, owner == i, contacted[:, i], block, depth, danger, behind)
    release = np.zeros(len(owner), bool)
    for key in shots:
        if key["actor"] == i and key["toward"]:
            release[key["tick"]] = True
    for hit in hits:
        if hit["beaten"] and hit["safe"]:
            release[hit["tick"]] = True
    grace = recent(release, 100) | recent(contacted[:, i], 36)
    loose = (~recent(owner >= 0, 18)) & (puck[:, 1] < 0.35) & (~grace)
    distance = g.length(disk - me)
    moving = ((u - speed) * g.unit(disk - me)).sum(1)
    opening = (moving / 8).clip(0, 1)
    watching = (1 - g.length(speed) / 2.2).clip(0, 1)
    # Increasing loss with distance, even after the blade-proximity score saturates.
    # No cost on a supported reach, or on making a tight turn to recover a loose puck.
    far = ((distance - 3) / 5).clip(0, 1.5)
    return (0.01 * loose * far * (0.19 + 0.28 * opening + 0.10 * watching)).astype("f")


def penalties(ice):
    raw = np.concatenate(ice.raw)
    b, h = score.samples(ice.frames, raw)
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    shots = score.shots(ice.frames[0], raw, b, h)
    return np.stack([cost(b, h, puck, owner, shots, k) for k in [0, 1]])


def physical(record, seat):
    """Use the body centre and both control tracks from the 100 Hz practice film."""
    loc = np.cumsum(np.asarray(record["track"], dtype=float), axis=0) / 1000.0
    start = 8 + seat * 28
    dist = np.linalg.norm(loc[:, [0, 2]] - loc[:, [start, start + 2]], axis=1)
    player = record["rows"][str(seat)]
    mine = np.asarray(player["hold"], dtype=bool)
    them = np.asarray(player["opp"], dtype=bool)
    if (mine & them).any() or len(dist) != len(mine):
        raise ValueError("Bad control trace")
    loose = ~(mine | them)
    opening = np.r_[False, np.diff(dist) > 0.02]
    return np.array(
        [
            len(loc),
            dist.sum(),
            mine.sum(),
            them.sum(),
            loose.sum(),
            (loose & (dist > 8)).sum(),
            (loose & (dist > 4) & opening).sum(),
            (dist > 8).sum(),
        ]
    )


def closing(tape, slot):
    """Along-track motion over each consecutive pair. This never enters the reward."""
    track = np.cumsum(np.asarray(tape["track"], float), 0) * 0.001
    me = 8 + slot * 28
    pos = track[:, [me, me + 2]]
    delta = track[:, [0, 2]] - pos
    dist = np.linalg.norm(delta, axis=1)
    axis = delta[:-1] / np.maximum(0.001, dist[:-1, None])
    movement = ((pos[1:] - pos[:-1]) * axis).sum(1) * 100
    facing = (track[:-1, me + 3 : me + 5] * axis).sum(1)
    speed = np.linalg.norm(np.diff(pos, axis=0), axis=1) * 100
    widening = np.diff(dist) * 100
    record = tape["rows"][str(slot)]
    theirs = np.asarray(record["opp"], bool)
    loose = ~(theirs | np.asarray(record["hold"], bool))
    if len(theirs) != len(track):
        raise ValueError("Control endpoints differ")
    out = []
    for state in (theirs, loose):
        use = state[:-1] & (dist[:-1] > 3)
        out.extend(
            [
                use.sum(),
                movement[use].sum(),
                speed[use].sum(),
                widening[use].sum(),
                facing[use].sum(),
                (movement[use] < -2).sum(),
                (movement[use] > 2).sum(),
            ]
        )
    return np.asarray(out, float)


def chase_report(sums):
    for j, key in [(0, "opponent"), (7, "loose")]:
        n, *data = sums[j : j + 7]
        print(
            key,
            int(n),
            "ticks",
            dict(
                zip(
                    ["toward", "speed", "gapGrowth", "facing", "awayRate", "towardRate"],
                    [round(float(x / n), 3) if n else None for x in data],
                    strict=True,
                )
            ),
        )


def trace(folder, seat, arm, record, velocity=False):
    file = folder / str(arm) / (folder.name + ".txt")
    tape = json.loads(gzip.decompress(base64.b64decode(file.read_bytes(), validate=True)))
    slot = record["meta"]["carrier"] // 5 ^ int(seat == "defender")
    data = physical(tape, slot)
    if (
        data[2] != record[seat]["control"]
        or data[3] != record[seat]["attackingTime"]
        or data[0] != record["ticks"]
    ):
        raise ValueError("Mismatched summary")
    return closing(tape, slot) if velocity else data


def show(folder, partial, velocity=False):
    from . import rounds

    overview = rounds.summary(folder, partial)
    bad = set(overview["early"])
    seat = overview["meta"]["seat"]
    plays = {}
    for path in sorted(folder.glob("part-*/????-*/report.json")):
        raw = json.loads(path.read_bytes())
        plays[raw["key"]] = np.stack(
            [trace(path.parent, seat, i, row, velocity) for i, row in enumerate(raw["rows"])]
        )
    print(folder.name, "shifts", len(plays), "early", len(bad))
    fields = ["ticks", "meanDistance", "ours", "theirs", "loose", "looseFar", "looseWidening", "far"]
    for label, exclude in [("all", set()), ("paired", bad)]:
        if label == "paired" and not bad:
            continue
        rows = [v for k, v in plays.items() if k not in exclude]
        if not rows:
            continue
        for i, a in enumerate(np.sum(rows, axis=0)):
            if velocity:
                print(label, i)
                chase_report(a)
                continue
            a[1] /= a[0]
            print(label, i, dict(zip(fields, [round(float(v), 3) for v in a], strict=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--partial", action="store_true")
    p.add_argument(
        "--closing", action="store_true", help="Skating speed toward the puck at range, by control"
    )
    a = p.parse_args()
    show(a.folder, a.partial, a.closing)
