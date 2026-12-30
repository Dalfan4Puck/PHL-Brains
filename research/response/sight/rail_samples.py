"""Sample near-puck situations and later outcomes from non-reserved human shifts."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from phl_brains.ctu import geometry
from research.brain.starts import reserved


def ahead(a, b):
    return np.sum(a * b, axis=-1)


def read(n, folder):
    with np.load(folder / f"G{n:03d}.npz", allow_pickle=False) as z:
        blocked = reserved(SimpleNamespace(id=f"G{n:03d}", shift=z["shift"], offset=z["offset"]))
        d = np.cumsum(z["skaters"], axis=-1, dtype=np.int32).transpose(2, 0, 1)
        ice = z["ice"].astype("f") * 0.001
        hands = z["hand"]
        cut = z["start"]
    puck = ice[:, [0, 2]]
    u = ice[:, [3, 5]]
    pd, pn = geometry.board(puck)
    for i in [0, 1, 2, 3, 5, 6, 7, 8]:
        b = d[:, i, :13].astype("f") * 0.001
        xy, vel, forward = b[:, :2], b[:, 2:4], b[:, 4:6]
        right = forward[:, [1, 0]] * np.array([1.0, -1.0], "f")
        hand = hands[np.searchsorted(cut[1:], np.arange(len(b)), side="right"), i]
        rel = puck - xy
        dist = np.linalg.norm(rel, axis=1)
        bd, bn = geometry.board(xy)
        speed = np.linalg.norm(vel, axis=1)
        gap = np.linalg.norm(ice[:, :3] - b[:, 7:10], axis=1)
        slip = np.linalg.norm(vel - u, axis=1)
        close = (gap < 0.88) & (slip < 8.0) & (ice[:, 1] < 0.5)
        fast = (speed > 4.5) & close
        good = (dist < 4.25) & (bd < 6.0) & (ice[:, 1] < 0.2) & (pd < 4.0) & (dist > 0.24) & (speed > 0.8)
        # Lots of overlap in long carries. Keep one sample every four decisions.
        t = np.flatnonzero(good & ((np.arange(len(b)) + n + i) % 4 == 0))
        t = t[(t >= 15) & (t + 30 < len(b))]
        valid = (
            np.searchsorted(cut, t - 15, side="right") == np.searchsorted(cut, t + 30, side="right")
        ) & (~blocked[t[:, None] + np.arange(-15, 31)]).all(1)
        t = t[valid]
        if not len(t):
            continue
        hx, hy = right[t] * hand[t, None], forward[t]

        def local(p):
            return np.column_stack((ahead(p[t], hx), ahead(p[t], hy)))

        x = np.column_stack((local(rel), local(vel), local(u), local(bn), bd[t], pd[t], local(pn)))

        def freq(mask, l, h):
            return mask[t[:, None] + np.arange(l, h)].mean(1)

        y = np.column_stack(
            (
                gap[t],
                speed[t],
                close[t],
                freq(close, -15, 0),
                freq(close, 1, 10),
                freq(close, 10, 25),
                freq(fast, 1, 10),
                freq(fast, 10, 25),
                freq(bd < 0.64, 0, 24),
                freq(speed < 2.0, 1, 24),
                speed[t + 19],
                bd[t + 19],
                hand[t],
            )
        )
        yield x, y


if __name__ == "__main__":
    rows = []
    for n in range(1, 41):
        for x, y in read(n, Path(sys.argv[1])):
            rows.append((x, y, np.full(len(x), n)))
        if n % 10 == 0:
            print(n, sum(len(v[0]) for v in rows))
    x, y, g = map(np.concatenate, zip(*rows))
    print("rows", x.shape)
    with Path(sys.argv[2]).open("xb") as f:
        np.savez_compressed(f, x=x.astype("f"), y=y.astype("f"), g=g)
