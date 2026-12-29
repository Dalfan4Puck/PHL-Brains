"""Public PHL observation windows and outcomes. Future values are labels only."""

import time
from argparse import ArgumentParser
from itertools import groupby
from pathlib import Path

import numpy as np

from phl_brains.challenge.archive import blocks
from phl_brains.ctu import reference, tracking
from phl_brains.ctu.geometry import length, unit, vector
from progress.windows import games
from research.teamplay.lessons import FIT, VALIDATE, features

SKATERS = np.array([0, 1, 2, 3, 5, 6, 7, 8])


def events(p, b):
    n = len(p)
    t = np.arange(n)
    gap = length(b[:, :, 7:10] - p[:, None, :3])
    pace = length(b[:, :, 2:4])
    slip = length(b[:, :, 2:4] - p[:, None, [3, 5]])
    keep = gap.argmin(1)
    duel = np.partition(gap, 1, axis=1)
    ok = (
        (keep % 5 != 4)
        & (duel[:, 0] < 0.88)
        & (duel[:, 1] - duel[:, 0] > 0.12)
        & (slip[t, keep] < 8)
        & (b[t, keep, 19] < 0.5)
        & (p[:, 1] < 0.5)
    )
    seq, owner = tracking.spells(np.where(ok, keep, -1), gap)
    sent = np.full((n, 10), -1, "i")
    fail = np.zeros((n, 10), "i")
    for a, c in zip(seq, seq[1:]):
        _, end, i = a
        if tracking.pass_between(a, c, p, gap):
            sent[end - 1, i] = c[2]
        elif c[2] // 5 != i // 5 and c[0] - end <= 39:
            fail[end - 1, i] = 1
    shot = np.zeros((n, 10), "i")
    for r in tracking.shots(p, gap, pace, np.isin(np.arange(10), SKATERS)):
        shot[r["frame"], r["actor"]] = 1 + int(r["target"]) + int(r["placed"])
    return gap, owner, sent, shot, fail


def window(p, b, roster):
    gap, owner, sent, shot, turn = events(p, b)
    n = len(p)
    for i in SKATERS:
        start = i // 5 * 5
        other = 5 - start
        sign = 1 if i < 5 else -1
        v = b[:, i]
        h = roster[i][1]
        ix = np.arange(n)
        use = (
            (v[:, 19] < 0.5)
            & (ix >= 10)
            & (ix + 24 < n)
            & (gap[:, i] < 3.8)
            & (p[:, 1] < 1.0)
            & (length(v[:, 2:4]) < 12)
        )
        near = gap[:, i] < 1.6
        k = np.flatnonzero(use & (near | (ix % 3 == 0)))
        if not len(k):
            continue
        obs = features(p[k], v[k], h, sign)
        me = v[k]
        f = unit(me[:, 4:6])
        r = f[:, [1, 0]] * [1, -1]
        seen = b[k - 3]
        dx = seen[:, :, :2] - me[:, None, :2]

        def to(z):
            return vector(z, r[:, None, :], f[:, None, :])

        wing = to(seen[:, :, [7, 9]] - me[:, None, :2])
        dist = length(dx)
        tipgap = length(seen[:, :, 7:10] - p[k, None, :3])
        p_gap = length(seen[:, :, :2] - p[k, None, :][:, :, [0, 2]])
        allies = [j for j in range(start, start + 4) if i != j]
        rivals = list(range(other, other + 4))

        def order(ids):
            return np.asarray(ids)[np.argsort(dist[:, ids], axis=1, kind="stable")]

        mate = order(allies)
        foe = order(rivals)
        idx = np.column_stack([mate, foe, np.full(len(k), other + 4), np.full(len(k), start + 4)])
        # Archived skater slots are a proxy for position. Only live inputs carry exact roles.
        records = np.concatenate(
            [
                to(dx),
                dist[:, :, None],
                length(seen[:, :, 2:4])[:, :, None],
                to(seen[:, :, 2:4]),
                wing,
                tipgap[:, :, None],
                p_gap[:, :, None],
                seen[:, :, 19:20],
                np.broadcast_to((np.arange(10) % 5 < 2)[None, :, None], (len(k), 10, 1)),
            ],
            axis=2,
        )
        friends = records[np.arange(len(k))[:, None], idx]
        heads = np.column_stack(
            [friends[:, 3, 2], np.min(friends[:, 3:7, 8], axis=1), np.min(friends[:, :3, 8], axis=1)]
        )
        x = np.column_stack([obs, heads, friends.reshape(len(k), 108)]).astype("f")
        times = k[:, None] + np.arange(24)
        nextpass = sent[times, i]
        meeting = nextpass >= 0
        early = meeting[:, :10].any(1)
        passing = meeting.any(1)
        who = nextpass[np.arange(len(k)), meeting.argmax(1)]
        options = who[:, None] == mate
        shooting = shot[times, i]
        future = owner[times]
        has = future == i
        opponent = (future >= 0) & (future // 5 != i // 5)
        ally = (future // 5 == i // 5) & (~has)
        label = np.column_stack(
            [
                has[:, 0],
                has.mean(1),
                early,
                passing,
                shooting[:, :10].max(1),
                shooting.max(1),
                turn[times, i].any(1),
                opponent.mean(1),
                ally.mean(1),
                *options.T,
                meeting.argmax(1),
                has[:, -1],
            ]
        ).astype("f")
        if x.shape[1] != 152 or label.shape[1] != 14:
            raise ValueError("Invalid observation or label layout")
        yield x, label


def extract(source, target, smoke=False):
    timer = time.perf_counter()
    source, target = Path(source), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    allowed = set(FIT[:1] if smoke else FIT + VALIDATE)
    index = games()
    done = set()
    for m in sorted({index[f"G{i:03d}"] for i in allowed}):
        for key, sets in groupby(blocks(m, source), key=lambda b: b.game):
            i = int(key[1:])
            if i not in allowed or index.get(key) != m:
                continue
            file = target / (key + ".npz")
            entries = []
            for roster, sec in groupby(sets, key=lambda b: b.roster):
                for s in reference.intervals(sec):
                    if len(s) < 36:
                        continue
                    p, b = reference.arrays(s)
                    entries.extend(window(p, b, roster))
            obs, y = (np.concatenate(parts) for parts in zip(*entries))
            if not np.isfinite(obs).all() or not np.isfinite(y).all():
                raise ValueError("Non-finite observation or label")
            if file.exists():
                with np.load(file, allow_pickle=False) as cache:
                    if (
                        cache.files != ["obs", "y"]
                        or not np.array_equal(obs, cache["obs"])
                        or not np.array_equal(y, cache["y"])
                    ):
                        raise ValueError("Changed examples. Use a fresh output folder.")
            else:
                with file.open("xb") as f:
                    np.savez_compressed(f, obs=obs, y=y)
            done.add(i)
            print(
                key, len(y), "near-puck observations", round(time.perf_counter() - timer, 1), "s", flush=True
            )
    if done != allowed:
        raise ValueError("Incomplete replay selection")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Use the first training game alone")
    args = parser.parse_args()
    extract(args.source, args.target, args.smoke)


if __name__ == "__main__":
    main()
