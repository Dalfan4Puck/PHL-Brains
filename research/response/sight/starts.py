"""Read only public training replays G001-G048. Never use a pose of the deflection test."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from phl_brains.ctu import geometry, protocol
from research.brain import openings, starts
from research.more_starts import rebuild


def source(n, rng, rule, root, each=60):
    name = f"G{n:03d}"
    with np.load(root / (name + ".npz"), allow_pickle=False) as z:
        g = SimpleNamespace(id=name, shift=z["shift"], offset=z["offset"])
        keep = ~starts.reserved(g)
        d = np.cumsum(z["skaters"], axis=-1, dtype=np.int32).transpose(2, 0, 1)
        hand = z["hand"]
        cut = z["start"]
        disk = z["ice"] * 0.001
    # Human receiving motions, including misses and recoveries at the boards.
    all_ = []
    for i in range(4):
        b = d[:, i]
        gap = np.linalg.norm(b[:, 7:10] * 0.001 - disk[:, :3], axis=1)
        speed = np.linalg.norm(b[:, 2:4] * 0.001, axis=1)
        v = disk[:, [3, 5]] - 0.001 * b[:, 2:4]
        rel = disk[:, [0, 2]] - 0.001 * b[:, :2]
        front = (rel * b[:, 4:6]).sum(1) * 0.001
        slip = np.linalg.norm(v, axis=1)
        close = (rel * v).sum(1) / np.maximum(0.1, np.linalg.norm(rel, axis=1))
        focus = (gap < 0.75) & (disk[:, 1] < 0.26)
        arrive = np.flatnonzero(focus & ~np.r_[False, focus[:-1]])
        sampled = []
        for a in arrive:
            if a < 20 or focus[a - 14 : a].any():
                continue
            t = a - int(rng.integers(0, 10))
            sampled.append(t)
        # Include moments in controlled carries to learn when to give, when to pull.
        take = np.flatnonzero((b[:, 23] > 0) & (gap < 0.65) & (slip < 6.0))
        t = np.unique(
            np.r_[
                sampled, rng.choice(take, min(len(take), max(1, len(sampled) // 3)), replace=False)
            ].astype(int)
        )
        t = t[t >= 9]
        ok = (
            keep[t]
            & (g.shift[t] == g.shift[t - 8])
            & (g.offset[t] - g.offset[t - 8] == 8)
            & (speed[t] > 1.5)
            & (speed[t] < 13.4)
            & (np.linalg.norm(rel[t], axis=1) < 4.1)
            & (gap[t] < 3.2)
            & (disk[t, 1] < 0.25)
            & (abs(disk[t, 4]) < 2.8)
            & (slip[t] < 16)
            & (b[t, 19] == 0)
            & (front[t] > 0.24)
            & (close[t] < 3.4)
            & (starts.frame(disk[t, 0], disk[t, 2]) > 0.6)
            & (np.abs(disk[t, 2]) < 44.9)
        )
        for j in t[ok]:
            all_.append((int(j), i))
    out = []
    for r in rng.permutation(len(all_)):
        t, i = all_[r]
        e = np.searchsorted(cut, t, side="right") - 1
        if e < 0 or t - cut[e] < 8 or (hand[e] == 0).any():
            continue
        v = d[t - 7 : t + 1].astype("f8")
        v[:, :, :16] /= 1000.0
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = rebuild.rebuild(v, np.tile(hand[e], (8, 1)).astype("f8"), rule)
        q = raw[-4:, i].astype("f")
        if not np.isfinite(q).all() or abs(q[-1, 15]) > 6.2 or np.max(np.abs(q[-1, 29:32])) > 22.0:
            continue
        b = np.zeros((10, 48), "f")
        b[0] = q[-1]
        try:
            protocol.validate(b)
        except ValueError:
            continue
        assert np.linalg.norm(geometry.blade(b)[0][0] - v[-1, i, 7:10]) < 0.002
        out.append((q, disk[t].astype("f"), np.array([n, t, i], int)))
        if len(out) >= each:
            break
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if not 1 <= int(sys.argv[3]) <= 48:
        raise ValueError("Use the practice games 1–48")
    rows = []
    rules = openings.rules()
    for n in range(1, int(sys.argv[3]) + 1):
        rows.extend(source(n, np.random.default_rng(n * 461 + 219), rules, root))
        if n % 6 == 0 or n == 1:
            print(n, len(rows), flush=True)
    b, p, m = map(np.stack, zip(*rows))
    print(b.shape, p.shape, m.shape, np.unique(b[:, -1, 1], return_counts=True), flush=True)
    with open(sys.argv[2], "xb") as f:
        np.savez_compressed(f, body=b, puck=p, coords=m)
