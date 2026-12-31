"""Compare the two opposed screens and expose differences before the first new input."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

import numpy as np
from .outcomes import friction
from .screen import record


def count(traces):
    held, tap, fast, back, fore = traces.astype(bool).T
    hits = held & tap
    i = int(np.argmax(np.r_[hits, True]))
    n = int(np.argmax(np.r_[~held[i:], True]))
    stats = friction(held, tap, back ^ fore, fast)
    stats.setdefault("retouchClear", 0)
    stats.update(
        shifts=1,
        hit=int(hits.any()),
        hold=int(n >= 50),
        full=int(n >= 100),
        firstBack=int(i < len(hits) and back[i] and not fore[i]),
        control=int(held.sum()),
    )
    return {k: int(v) for k, v in stats.items()}


def rows(folder, version, wanted):
    out = {}
    for f in sorted(folder.glob(f"ice-{version}-*/link-*.npz")):
        with np.load(f, allow_pickle=False) as z:
            cuts, tcuts, obs, ctrl, trace = (z[k] for k in ("cuts", "tcuts", "obs", "ctrl", "trace"))
            for i, (g, t, s) in enumerate(z["coord"]):
                if wanted.get((g, t)) != s:
                    continue
                idx = [i, i ^ 1]
                x = np.stack([obs[cuts[j] : cuts[j + 1]] for j in idx], axis=1)
                y = np.stack([ctrl[cuts[j] : cuts[j + 1], 2] for j in idx], axis=1)
                if (
                    x.shape != (len(y), 2, 152)
                    or not len(y)
                    or y.shape[1:] != (2, 8)
                    or not np.isfinite(x).all()
                    or not np.isfinite(y).all()
                ):
                    raise ValueError("Bad practice vectors")
                out[g, t] = (count(trace[tcuts[i] : tcuts[i + 1]]), x, y)
    return out


def pair(left, right):
    """Check both skaters' input vectors up to and including the decision with different actions."""
    ca, xa, ya = left
    cb, xb, yb = right
    n = min(len(ya), len(yb))
    changed = np.flatnonzero((ya[:n] != yb[:n]).any(axis=(1, 2)))
    j = int(changed[0]) if len(changed) else None
    stop = n if j is None else j + 1
    clean = xa[:stop].tobytes() == xb[:stop].tobytes() and (j is not None or len(ya) == len(yb))
    return dict(
        left=ca,
        right=cb,
        startSame=xa[0].tobytes() == xb[0].tobytes(),
        maxStartDiff=float(abs(xa[0] - xb[0]).max()),
        firstChangedDecision=j,
        sameObservations=clean,
        firstChangeGuestOnly=None if j is None else np.array_equal(ya[j, 1], yb[j, 1]),
    )


def compare(pool, folder, left, right):
    with np.load(pool / "pool.npz", allow_pickle=False) as z:
        wanted = {
            (g, t): s for g, t, s in zip(z["game"], z["tick"], z["focus"], strict=True) if g % 8 == 0
        }
    if not wanted or not all(1 <= g <= 40 for g, t in wanted):
        raise ValueError("Need the held practice games")
    for version in (left, right):
        record(pool, folder, version)  # Includes an exact seat and coverage check.
    x, y = [rows(folder, z, wanted) for z in (left, right)]
    out = {
        f"G{g:03d}-{t}": dict(slot=int(wanted[g, t]), **pair(x[g, t], y[g, t]))
        for g, t in sorted(wanted)
    }
    pairs = {}
    for metric in ("hit", "hold", "full", "retouchClear"):
        mat = np.zeros((2, 2), int)
        for v in out.values():
            mat[v["left"][metric], v["right"][metric]] += 1
        pairs[metric] = mat.tolist()
    summary = dict(
        shifts=len(out),
        startSame=sum(r["startSame"] for r in out.values()),
        maxStartDiff=max(r["maxStartDiff"] for r in out.values()),
        sameObservations=sum(r["sameObservations"] for r in out.values()),
        firstChangeGuestOnly=sum(r["firstChangeGuestOnly"] is True for r in out.values()),
    )
    for tag in ("left", "right"):
        totals = Counter()
        for v in out.values():
            totals.update(v[tag])
        summary[tag] = dict(totals)
    return dict(versions=[left, right], summary=summary, matrices=pairs, byStart=out)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("pool", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("left", type=int)
    p.add_argument("right", type=int)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    results = compare(args.pool, args.folder, args.left, args.right)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")
    print(results["summary"])
    print(results["matrices"])
