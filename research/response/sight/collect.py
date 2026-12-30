"""Demonstrations of a real first touch, from deidentified LEVEL practice."""

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from .wrist import features

FILES = {
    "level-1.zip": "c1281f13942ef961c4d50f45bc18c6eba5ee29a76ae7e8a4ef0543b11a1b7c4f",
    "level-2.zip": "c1f77617bce6c393ff286a12c35124abd5a20ba75f3e8df99819103a11bbc085",
    "level-4.zip": "a7fad0560fc7d6625bfa02e09f2067bd7af73cda5bc97dbdf410e651f92d8d9b",
}


def inputs(q, j, t):
    h = q["hand"][j]
    b = q["body"][t, j]
    f = b[:, 4:6].astype(float)
    f = f / np.maximum(0.01, np.linalg.norm(f, axis=1, keepdims=True))
    prev = q["body"][t - 1, j, 4:6]
    prev = prev / np.maximum(0.01, np.linalg.norm(prev, axis=1, keepdims=True))
    right = f[:, ::-1] * [1.0, -1.0]

    def rotate(m):
        return np.stack((h * (right * m).sum(1), (f * m).sum(1)), 1)

    p = q["puck"][t]
    wrist = rotate(b[:, [7, 9]] - b[:, :2])
    speed = rotate(b[:, 2:4])
    turn = (f[:, 0] * prev[:, 1] - f[:, 1] * prev[:, 0]) * h * 30
    here = rotate(p[:, [0, 2]] - b[:, :2])
    wall = 13.5 - np.linalg.norm(np.maximum(0.0, abs(b[:, :2]) - [9.0, 33.0]), axis=1)
    feet = q["commands"][t, j, :5] * np.array([h, 1, 1, 1, 1])
    return np.column_stack(
        [
            here,
            p[:, 1],
            wrist,
            b[:, 8],
            rotate(p[:, [3, 5]] - b[:, 2:4]),
            p[:, 4],
            rotate(b[:, [10, 12]] - b[:, 2:4]),
            speed,
            turn,
            wall.clip(None, 6.0),
            feet,
        ]
    ).astype("f")


def collect(folder):
    result = []
    order = 0
    n = 0
    for filename, digest in FILES.items():
        path = folder / filename
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        with zipfile.ZipFile(path) as z:
            for item in sorted(n for n in z.namelist() if n.startswith("shifts/") and n.endswith(".npz")):
                order += 1
                if order % 10 == 0:
                    continue
                game = int(json.loads(z.read(item[:-4] + ".json"))["start"].split("-")[1][1:])
                if not (1 <= game < 85 or 90 <= game <= 104):
                    continue
                with np.load(io.BytesIO(z.read(item)), allow_pickle=False) as store:
                    q = {
                        k: store[k]
                        for k in ["hand", "roles", "body", "puck", "flag", "who", "commands", "hit", "busy"]
                    }
                b = q["body"]
                p = q["puck"]
                T = len(q["commands"])
                d = np.linalg.norm(b[..., 7:10] - p[:, None, :3], axis=2)
                d[:, q["roles"] == 0] = np.inf
                nearest = d.argmin(1)
                dist = np.partition(d, 1, axis=1)
                vel = np.linalg.norm(b[np.arange(len(b)), nearest, 2:4] - p[:, [3, 5]], axis=1)
                own = np.where(
                    (dist[:, 0] < 0.88)
                    & (dist[:, 1] - dist[:, 0] > 0.12)
                    & (vel < 8)
                    & (p[:, 1] < 0.5)
                    & (q["flag"][np.arange(len(b)), nearest, 3] < 0.5),
                    nearest,
                    -1,
                )
                for j in np.flatnonzero(np.isin(q["roles"], [1, 2])):
                    good = own == j
                    hits = q["hit"][:, j] > 0.003
                    # Require a real collision within this run of geometrical control.
                    active = good[:T]
                    start = np.flatnonzero(active & ~np.r_[False, active[:-1]])
                    end = np.flatnonzero(active & ~np.r_[active[1:], False]) + 1
                    for left, right in zip(start, end):
                        if left == 0 or good[max(0, left - 5) : left].any():
                            continue
                        first = np.flatnonzero(hits[max(0, left - 3) : right])
                        if not len(first):
                            continue
                        at = max(left - 1, max(0, left - 3) + first[0])
                        held = right - at - 1
                        if held < 5:
                            continue
                        t = np.arange(max(1, at - 15), min(T - 5, at + 16, right - 2))
                        ok = (
                            (d[t, j] < 3.35)
                            & (p[t, 1] < 0.31)
                            & (q["flag"][t, j, 3] == 0)
                            & ~np.isin(q["busy"][t, j], [2, 6])
                        )
                        t = t[ok]
                        if len(t) < 2:
                            continue
                        x = inputs(q, j, t)
                        u = q["commands"][t[:, None] + [0, 1, 3, 5], j, 5:8] * [
                            q["hand"][j],
                            1,
                            q["hand"][j],
                        ]
                        aft = np.clip(right - t, 0, 30)
                        meta = np.column_stack(
                            np.broadcast_arrays(game, order, n, q["who"][at, j], held, t - at, aft, t, j)
                        )
                        result.append((x, u.astype("f"), meta.astype("i4")))
                        n += 1
        print(filename, len(result), flush=True)
    return [np.concatenate(part) for part in zip(*result)]


if __name__ == "__main__":
    x, y, m = collect(Path(sys.argv[1]))
    print(
        x.shape,
        y.shape,
        m.shape,
        "held>=15",
        (m[:, 4] >= 15).sum(),
        np.unique(m[:, 3], return_counts=True),
        flush=True,
    )
    print("holdout games", np.unique(m[m[:, 0] >= 95, 0]))
    a, now = features(x)
    print(a.shape, "quantiles offset", np.quantile(abs(y[:, 0, 1:] - now), [0.25, 0.5, 0.75, 0.96], axis=0))
    assert np.isfinite(a).all() and np.isfinite(y).all()
    with Path(sys.argv[2]).open("xb") as f:
        np.savez_compressed(f, x=x, y=y, m=m)
