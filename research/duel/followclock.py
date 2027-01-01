"""When do reversals appear after a checking action? Audit the fitting clips only."""

import argparse
import base64
import gzip
import json
from pathlib import Path
import numpy as np

from . import duelnet as d, encounter


def clocks(cmd, start):
    """Clip pitch/yaw stored to the nearest hundredth of a degree."""
    a = np.asarray(cmd)
    if a.ndim != 2 or a.shape[1] != 8 or not 2 <= start < len(a):
        raise ValueError("Missing approach")
    v = np.diff(a[start - 2 :, 6:8].astype(np.int64), axis=0)
    turn = (v[1:] * v[:-1] < 0) & (np.minimum(abs(v[1:]), abs(v[:-1])) > 300)
    return np.flatnonzero(turn.any(-1))


def total(root):
    length = encounter.LENGTH + encounter.TAIL
    kept = np.zeros((2, 3), int)
    phase = np.zeros((2, 3, encounter.HORIZON), int)
    exact = np.zeros_like(kept)
    changed = np.zeros_like(kept)
    seen = set()
    for folder in sorted(root.glob("practice-*/case-*")):
        with np.load(folder / "trial.npz", allow_pickle=False) as f:
            game, _, seat, idx = f["route"]
            if idx in seen:
                raise ValueError("Duplicate case")
            seen.add(idx)
            step = int(f["step"])
            roles = f["roles"]
            scores = f["scores"]
            if game % 7 == 0 or not d.stable(scores[None], f["drift"][None])[0]:
                continue
        for side in (0, 1):
            # Rows use physical seat numbers. Scores list the initial checker first.
            j = (seat // 5) ^ (1 - side)
            role = roles[side] - 1
            for k in range(3):
                slot = k * (1 if side else 3)
                (file,) = list((folder / str(slot)).glob("*.txt"))
                row = json.loads(gzip.decompress(base64.b64decode(file.read_bytes(), validate=True)))[
                    "rows"
                ][str(j)]
                ticks = clocks(row["cmd"], step)
                phase[role, k, ticks] += 1
                n = int(scores[slot, side * len(d.ice.COLS) + d.COL("swings")])
                exact[role, k] += n
                changed[role, k] += int(n != len(ticks))
                kept[role, k] += 1
    result = {}
    for role, label in enumerate(("carrier", "checker")):
        result[label] = [
            dict(
                plays=int(kept[role, k]),
                exact=int(exact[role, k]),
                different=int(changed[role, k]),
                throughReturn=int(t[:length].sum()),
                nextThree=int(t[length : length + 3].sum()),
                later=int(t[length + 3 :].sum()),
                ticks=t.tolist(),
            )
            for k, t in enumerate(phase[role])
        ]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    q = total(a.source)
    with a.dest.open("x", encoding="utf8") as f:
        json.dump(q, f, indent=2)
    for role, r in q.items():
        for i, c in enumerate(r):
            print(role, i, *list(c.values())[:-1])
