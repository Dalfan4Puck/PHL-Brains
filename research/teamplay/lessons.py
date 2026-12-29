"""Build skating examples from the public training replays. No private simulator files."""

from argparse import ArgumentParser
from itertools import groupby
from pathlib import Path
import time

import numpy as np

from phl_brains.challenge.archive import blocks
from phl_brains.ctu import reference, geometry
from phl_brains.ctu.geometry import length, board, vector, unit
from progress.windows import games

DURATION = 32
FIT = tuple(range(59, 85)) + tuple(range(90, 105))
VALIDATE = tuple(range(85, 90))
IDS = tuple(sorted(FIT + VALIDATE))


def features(p, v, h, sign):
    n = len(p)
    z = np.zeros((n, 41), "f")
    f = v[:, 4:6]
    f = f / np.maximum(0.0001, length(f))[:, None]
    r = f[:, [1, 0]] * [1, -1]

    def rel(a):
        return geometry.vector(a, r, f)

    def point(a):
        delta = a - v[:, :2]
        return np.column_stack([rel(delta), length(delta)])

    z[:, 2] = length(v[:, 2:4])
    z[:, 3:5] = rel(v[:, 2:4])
    z[:, 5] = v[:, 6]
    z[:, 6:10] = v[:, 16:20]
    z[:, 10] = h
    z[:, 11:13] = v[:, :2] * sign
    z[:, 13] = r[:, 1] * sign
    z[:, 14] = f[:, 1] * sign
    z[:, 15:18] = point(p[:, [0, 2]])
    z[:, 18] = p[:, 1]
    z[:, 19:21] = rel(p[:, [3, 5]])
    z[:, 21] = p[:, 4]
    z[:, 22] = length(p[:, [3, 5]])
    z[:, 23] = ((v[:, 2:4] - p[:, [3, 5]]) * (p[:, [0, 2]] - v[:, :2])).sum(-1) / np.maximum(0.05, z[:, 17])
    z[:, 24:26] = rel(v[:, [7, 9]] - v[:, :2])
    z[:, 26] = v[:, 8]
    z[:, 27:29] = rel(v[:, [10, 12]])
    z[:, 29] = length(v[:, 7:10] - p[:, :3])
    z[:, 30:33] = point([0.0, sign * 40.25924])
    z[:, 33:36] = point([0.0, -sign * 40.25924])
    d, normal = board(v[:, :2])
    z[:, 36] = d
    z[:, 37:39] = rel(normal)
    z[:, 39] = (v[:, 2:4] * normal).sum(-1)
    slip = length(p[:, [3, 5]] - v[:, 2:4])
    z[:, 40] = (z[:, 29] < 0.88) & (p[:, 1] < 0.50) & (slip < 8.0)
    return z


def extract(source, target, *, step=5, limit=46):
    """Build the prefix in original replay order. Recompute the RNG even on a cache hit."""
    if not 1 <= limit <= len(IDS) or step < 1:
        raise ValueError("Expected 1 to 46 games and a positive sample stride")
    target = Path(target)
    allowed = IDS[:limit]
    recorded = set()
    catalog = games()

    rng = np.random.default_rng(343204)
    t = time.perf_counter()
    for m in range(6, 12):
        ks = [int(k[1:]) for k, w in catalog.items() if w == m]
        if not any(k in allowed for k in ks):
            continue
        for key, sets in groupby(blocks(m, Path(source)), key=lambda b: b.game):
            g = int(key[1:])
            if catalog.get(key) != m or g not in allowed:
                continue
            recorded.add(g)
            dest = target / ("G%03d.npz" % g)

            parts = []
            for roster, q in groupby(sets, key=lambda b: b.roster):
                for section in reference.intervals(q):
                    if len(section) < 42:
                        continue
                    p, b = reference.arrays(section)
                    for i in [0, 1, 2, 3, 5, 6, 7, 8]:
                        side = 1 if i < 5 else -1
                        v = b[:, i]
                        h = roster[i][1]
                        k = np.arange(5 + rng.integers(step), len(v) - DURATION - 1, step)
                        if len(k) == 0:
                            continue
                        obs = features(p[k], v[k], h, side)
                        valid = (
                            (v[k, 19] < 0.5)
                            & (obs[:, 2] < 13)
                            & (np.abs(obs[:, 11]) < 23)
                            & (np.abs(obs[:, 12]) < 47)
                        )
                        # Encourage coverage near both frames, at the rail, around players and loose pucks.
                        danger = (np.minimum(obs[:, 32], obs[:, 35]) < 9.75) | (obs[:, 36] < 3.25)
                        close = (obs[:, 17] < 11.5) | (obs[:, 29] < 2.0)
                        sel = valid & (
                            danger | (close & (rng.random(len(k)) < 0.73)) | (rng.random(len(k)) < 0.117)
                        )
                        if not sel.any():
                            continue
                        k = k[sel]
                        o = obs[sel]
                        me = v[k]
                        f = unit(me[:, 4:6])
                        r = f[:, [1, 0]] * [1, -1]
                        history = v[k - 1]
                        w = -30 * (history[:, 4] * f[:, 1] - history[:, 5] * f[:, 0])
                        slow = length(me[:, :2] - v[k - 5, :2]) * 6
                        prev = me[:, [20, 21, 16, 17, 18]]
                        future = k[:, None] + np.arange(1, DURATION + 1)
                        y = v[future]
                        u = y[:, :, [20, 21, 16, 17, 18]]
                        vel = y[:, :, 2:4]
                        path = y[:, :, [0, 1]] - me[:, None, :2]
                        goals = p[future][:, :, [0, 2]]
                        seen = b[k - 3]

                        def neighbour(j):
                            a = seen[np.arange(len(k)), j]
                            dx = a[:, :2] - me[:, :2]
                            return np.column_stack(
                                [
                                    vector(dx, r, f),
                                    vector(a[:, 2:4], r, f),
                                    vector(a[:, [7, 9]] - me[:, :2], r, f),
                                    length(a[:, [7, 9]] - p[k][:, [0, 2]]),
                                    a[:, 19],
                                ]
                            )

                        near = length(seen[:, :, :2] - me[:, None, :2])
                        near[:, [i, 4, 9]] = 120
                        foe = np.argmin(near[:, 5:], axis=1) + 5 if i < 5 else np.argmin(near[:, :5], axis=1)
                        mate = np.argmin(near[:, :5], axis=1) if i < 5 else np.argmin(near[:, 5:], axis=1) + 5
                        people = np.column_stack(
                            [neighbour(j) for j in [foe, mate, 9 if i < 5 else 4, 4 if i < 5 else 9]]
                        )
                        endpoint = y[:, [3, 7, 11, 15, 23, 31]]
                        dis = vector(endpoint[:, :, :2] - me[:, None, :2], r[:, None], f[:, None])
                        look = vector(endpoint[:, :, 4:6], r[:, None], f[:, None])
                        progress = length(y[:, :, :2] - goals)
                        face = length(y[:, :, 7:10] - p[future][:, :, :3])
                        loc = vector(goals - me[:, None, :2], r[:, None], f[:, None])
                        speed = length(vel)
                        # touch: the blade arrives near the puck. This is a geometric target only.
                        labels = np.column_stack(
                            [
                                progress.min(1),
                                face.min(1),
                                speed.mean(1),
                                speed.min(1),
                                speed[:, -1],
                                (speed < 1.2).mean(1),
                                length(path[:, -1]),
                                (face < 0.85).mean(1),
                                y[:, :, 19].max(1),
                                length((y[:, :, :2] - me[:, None, :2])[:, 15]),
                                loc[:, 15],
                                loc[:, -1],
                            ]
                        )
                        parts.append(
                            [
                                np.column_stack([o, w, slow, prev, people]),
                                u.astype("i1"),
                                np.concatenate([dis, look], axis=2),
                                labels,
                            ]
                        )
            arrays = dict(zip(["z", "u", "xy", "target"], [np.concatenate(cols) for cols in zip(*parts)]))
            assert arrays["z"].shape[1] == 80 and np.all(np.isin(arrays["u"], [-1, 0, 1]))
            assert all(np.isfinite(a).all() for a in arrays.values())
            dest.parent.mkdir(exist_ok=True)
            payload = {k: a.astype("f") if k != "u" else a for k, a in arrays.items()}
            if dest.exists():
                with np.load(dest, allow_pickle=False) as cache:
                    if sorted(cache.files) != sorted(payload) or any(
                        not np.array_equal(cache[k], v) for k, v in payload.items()
                    ):
                        raise ValueError(f"{dest} differs. Use another output directory.")
            else:
                with dest.open("xb") as fp:
                    np.savez_compressed(fp, **payload)
            print(key, len(arrays["u"]), round(time.perf_counter() - t, 1), flush=True)
    if recorded != set(allowed):
        raise ValueError("Incomplete selection of training games")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("replays", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--games", type=int, default=46)
    args = p.parse_args()
    extract(args.replays, args.output, limit=args.games)


if __name__ == "__main__":
    main()
