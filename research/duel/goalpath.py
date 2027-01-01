"""Trace the last player contacts before native goals, without changing shot or goal credit."""

import argparse
from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np
from phl_brains.ctu import finish, score, geometry
from . import recount


def sequence(touched, shots, skater):
    """A goalie touch terminates an attempt even when the puck continues into the goal."""
    if skater not in (0, 5) or touched.ndim != 2 or touched.shape[1] != 10 or not len(touched):
        raise ValueError("Expected a 1v1 goal")
    attempts = [s for s in shots if s["actor"] == skater]
    shot = attempts[-1] if attempts else None
    events = []
    for slot, role in [
        (skater, "scorer side"),
        (5 - skater, "rival"),
        (9 - skater, "rival keeper"),
        (4 + skater, "own keeper"),
    ]:
        ticks = np.flatnonzero(touched[:, slot])
        if len(ticks):
            events.append(dict(role=role, tick=int(ticks[-1])))
    events.sort(key=lambda e: e["tick"])
    kind = "other"
    if shot is not None:
        after = touched[shot["tick"] + 1 :].any(axis=0)
        if shot["result"] == "goal":
            kind = "goal on attempt"
        elif shot["result"] == "keeper" and after.sum() == 1 and after[9 - skater]:
            kind = "only keeper after attempt"
        elif after[skater]:
            kind = "later attacking touch"
    return dict(last=events, shot=shot, path=kind, goalTick=len(touched) - 1)


def trace(folder, row, side):
    with np.load(folder / "tape.npz", allow_pickle=False) as f:
        t = f["ticks"]
        frames = [SimpleNamespace(b=x, f=y) for x, y in zip(f["b"], f["f"], strict=True)]
    b, h = score.samples(frames, t)
    if len(t) != row["ticks"] or t[-1, 11] != (1 if side == 0 else -1):
        raise ValueError("Wrong goal")
    touch = (h[..., 0] > 0) | (h[..., 1] > 0.002) | (h[..., 6:8] > 0).any(-1)
    result = sequence(touch, list(finish.attempts(t, b, h)), side)
    last = np.flatnonzero(touch[:, side])
    if len(last):
        result["depthAtLastTouch"] = round(
            float(geometry.NET - (1 if side == 0 else -1) * t[last[-1], 6]), 3
        )
    return result


def run(folder, reports):
    for tag in recount.LONG_SHIFT:
        rows = json.loads((reports / (tag + "All.json")).read_bytes())["byStart"]
        recount.check_set(rows, tag)
        for key, row in sorted(rows.items()):
            for role in ("carrier", "defender"):
                if not row[role]["gf"]:
                    continue
                slot = row["meta"]["carrier"] ^ (5 if role == "defender" else 0)
                result = trace(folder / tag / key, row, slot)
                print(tag, key, role, result["path"], flush=True)
                yield dict(leg=tag, key=key, role=role, **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "reports", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    data = list(run(a.raw, a.reports))
    with a.out.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
