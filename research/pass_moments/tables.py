"""What came of a pass and of keeping the puck, by how far the net is. NumPy, on the rows of rows.py.

    python -m research.pass_moments.tables people.npz tapes.npz          prints both tables and writes them into results.json

A pass of people counts from the last moment before it at which the puck lay on his stick, one of the house player from the decision in his log,
whether it worked or not. Kept is every other moment in which a mate was there. A goal within the three seconds counts as 100. Brackets are 90% intervals from drawing whole games or shifts.
"""
from pathlib import Path
import json
import sys

import numpy as np

from .rows import SOON, read

ZONES = (0, 12), (12, 20), (20, 40), (40, 60), (60, 120)
RESULT = Path(__file__).with_name("results.json")


def share(x, whole, rng, draws=1000):
    """Mean of x with an interval. whole says which game or shift a value comes from."""
    k = np.isfinite(x)
    ids, w = np.unique(whole[k], return_inverse=True)
    total, many = np.bincount(w, x[k], len(ids)), np.bincount(w, minlength=len(ids))
    pick = rng.integers(0, len(ids), (draws, len(ids)))
    b = total[pick].sum(1) / many[pick].sum(1)
    return [round(float(v), 1) for v in (x[k].mean(), *np.quantile(b, (.05, .95)))]


def table(d, tapes):
    rng, there = np.random.default_rng(0), d["ok"].any(1)
    if tapes:
        mine = there & (d["custom"] == 0)
        passed, near = mine & (d["planned"] > 0) & (d["plan_wait"] >= 0) & (d["plan_wait"] < 3), d["planned"] > 0
    else:
        mine, near = there, d["wait"] >= 0
        pass_, last = np.unique(np.column_stack([d["source"], d["leg"], d["side"], d["t"] + d["wait"]])[near], axis=0, return_inverse=True)
        least = np.full(len(pass_), 99.)
        np.minimum.at(least, last.ravel(), d["wait"][near])
        passed = np.zeros(len(near), bool)
        passed[near] = d["wait"][near] == least[last.ravel()]
        passed &= there
    goal = (d["won"] != 0) & (d["left"] <= SOON)
    came = 100 * (np.where(goal, d["won"], d["after3"]) - d["now"])
    ours, whole = np.where(goal, d["won"] > 0, d["ours3"]) * 100., d["source"] * 1000 + (d["leg"] if tapes else 0)
    out = {"passes": int(passed.sum()), "games": int(len(np.unique(whole[mine]))), "arrived": share(100 * d["arrived"][passed & (d["to"] >= 0)], whole[passed & (d["to"] >= 0)], rng), "zones": []}
    for a, b in ZONES:
        row = {"from": a, "to": b}
        for name, w in (("passed", passed), ("kept", mine & ~near)):
            w = w & (d["far"] >= a) & (d["far"] < b)
            row[name] = {"moments": int(w.sum()), **{k: share(v[w], whole[w], rng) for k, v in (("ours", ours), ("shot", 100 * d["shot5"]), ("came", came)) if w.sum() > 20}}
        out["zones"].append(row)
    return out


def lines(t):
    """The rows of the table on the page."""
    def say(q, k):
        if k not in q:
            return "too few"
        text = "{:+.1f} [{:+.1f}, {:+.1f}]" if k == "came" else "{:.0f}% [{:.0f}, {:.0f}]"
        return text.format(*q[k]).replace("-", "−")
    return ["| {from} to {to} m | {n:,} | ".format(n=z["passed"]["moments"], **z) + " | ".join(say(z[w], k) for w in ("passed", "kept") for k in ("ours", "shot", "came")) + " |" for z in t["zones"]]


def main(people, tapes):
    out = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    for name, path in (("people", people), ("house_player", tapes)):
        out[name] = t = table(read([path]), name != "people")
        print(f"\n{name}: {t['passes']:,} passes in {t['games']} games or shifts, {t['arrived']} % arrive\n", *lines(t), sep="\n")
    RESULT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
