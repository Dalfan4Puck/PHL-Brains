"""When do the strict stickhandling moves actually answer pressure? Read original shift records only."""

from pathlib import Path
import argparse
from types import SimpleNamespace
import json
import numpy as np
from phl_brains.ctu import geometry as g, score
from research.mentor.outcomes import stretches
from . import review


def classify(own, pressure, free, spans):
    """Both witness ticks count. Keep a shortened end of a shift out of follow-up rates."""
    held = review.bursts(own)
    for a, b in spans:
        if not (0 <= a < b < len(own) and own[a : b + 1].all()):
            raise ValueError("Missing controlled crossing")
        start, end = next((s, z) for s, z in held if s <= a and b < z)
        seen = pressure[a : b + 1]
        nearby = pressure[max(int(start), a - 25) : b + 1]
        after = b + 50
        full = after <= len(own)
        steady = full and end >= after
        open_run = stretches(free[b : min(end, after)], 25).any() if min(end, after) >= b + 25 else False
        yield dict(
            start=a,
            finish=b,
            pressure=int(seen.any()),
            recent=int(nearby.any()),
            pressureTicks=int(seen.sum()),
            full=int(full),
            steady=int(steady),
            out=int(steady and open_run),
            end=int(end),
        )


def records(folder, row):
    with np.load(folder / "tape.npz", allow_pickle=False) as f:
        t = f["ticks"]
        b, h = score.samples([SimpleNamespace(b=u, f=v) for u, v in zip(f["b"], f["f"], strict=True)], t)
    info = json.loads((folder / "duel.json").read_bytes())
    if info != row["meta"] or len(t) != row["ticks"]:
        raise ValueError("Wrong leg")
    puck = t[:, 4:10]
    owner = score.custody(puck, b, h)
    tip = g.blade(b)[0]
    distance = g.length(g.flat(b[:, 0, 4:7] - b[:, 5, 4:7]))
    for role, i in (("carrier", info["carrier"]), ("defender", 5 - info["carrier"])):
        pressure = (g.length(tip[:, 5 - i] - puck[:, :3]) <= 1.25) | (distance < 3)
        own = owner == i
        moving = g.length(g.flat(b[:, i, 11:14])) >= 4
        touch = own & (h[:, i, 0] > 0.5) & (h[:, i, 1] > 0.003)
        free = (~pressure) & moving & ~stretches(touch, 50)
        if (pressure & own).sum() != row[role]["under"]:
            raise ValueError("Pressure changed")
        rows = list(classify(own, pressure, free, row["events"][role]["spans"]))
        if len(rows) != row[role]["moves"]:
            raise ValueError("Wrong move count")
        yield role, rows


def totals(rows):
    q = [r for r in rows if r["pressure"]]
    f = [r for r in q if r["full"]]
    return dict(
        moves=len(rows),
        during=len(q),
        nearby=sum(r["recent"] for r in rows),
        withHalf=len(f),
        kept=sum(r["steady"] for r in f),
        clear=sum(r["out"] for r in f),
    )


def main(a):
    table = {}
    for tape in a.tapes:
        games = json.loads((a.reports / (tape + "All.json")).read_bytes())["byStart"]
        result = {k: dict(records(a.root / tape / k, v)) for k, v in games.items()}
        active = {}
        for role in ("carrier", "defender"):
            r = [event for v in result.values() for event in v[role]]
            active[role] = totals(r)
            print(tape, role, active[role], flush=True)
        table[tape] = dict(counts=active, plays=result)
    with a.out.open("x") as f:
        json.dump(table, f, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "reports", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("tapes", nargs="+")
    main(p.parse_args())
