"""Paired possession differential. Both duties use the same players and starts.

Run after recount. A changes no one, B changes only the defender, C only
the carrier. Orient all statistics from the seat that gets the candidate.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from . import recount, compare


def per_shift(record, seat):
    other = "carrier" if seat == "defender" else "defender"
    ours, theirs = (record[s] for s in (seat, other))
    loose = record["ticks"] - ours["control"] - theirs["control"]
    if loose < 0 or theirs["gf"] != ours["ga"]:
        raise ValueError("Inconsistent teams")
    # Report elapsed time, do not scale an early goal to a full shift.
    return dict(
        margin=(ours["control"] - theirs["control"]) * 0.01,
        seconds=ours["control"] * 0.01,
        against=theirs["control"] * 0.01,
        loose=loose * 0.01,
        goalDifference=ours["gf"] - ours["ga"],
        shots=ours["shots"],
        goals=ours["gf"],
        conceded=ours["ga"],
        targets=ours["targets"],
        escapes=ours["escape"],
        steals=ours["strip"],
        pressure=ours["pressureMoves"] * 0.01,
        moves=ours["moves"],
        pushing=ours["pushing"] * 0.01,
        wall=ours["wall"] * 0.01,
        urgent=ours["urgent"],
        rush=ours["danger"] * 0.01,
        stall=ours["stalls"] * 0.01,
    )


def summary(a, b, c, omit=()):
    keys, games = compare.pairs(a, b)
    if compare.pairs(a, c)[0] != keys:
        raise ValueError("Mismatched attacking starts")
    team = [t[keys[0]]["meta"]["players"] for t in (a, b, c)]
    (x, y), (u, v), (m, n) = team
    if x != u or y != n or m != v or x != y or x == m:
        raise ValueError("Need a mirror reference, same challenger in each seat")
    use = np.array([k not in omit for k in keys], bool)
    if not use.any():
        raise ValueError("No paired starts")
    games = np.asarray(games)[use]
    use = [k for i, k in enumerate(keys) if use[i]]
    categories = list(per_shift(a[use[0]], "defender"))

    def mat(table, side):
        return np.array([list(per_shift(table[k], side).values()) for k in use], float)

    old = np.stack([mat(a, "defender"), mat(a, "carrier")])
    new = np.stack([mat(b, "defender"), mat(c, "carrier")])
    old = np.concatenate([old, old.mean(0, keepdims=True)])
    new = np.concatenate([new, new.mean(0, keepdims=True)])
    unique = np.unique(games)
    groups = (games[None] == unique[:, None]).astype(float)
    r = np.random.default_rng(160408)
    w = r.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=10000)
    count = w @ groups.sum(1)
    result = dict(starts=len(games), games=len(unique), omitted=sorted(omit))
    for i, side in enumerate(("defender", "carrier", "both")):
        diff = new[i] - old[i]
        low, high = np.percentile(w @ (groups @ diff) / count[:, None], [2.5, 97.5], axis=0)
        result[side] = {
            name: dict(
                before=float(old[i, :, k].sum()),
                after=float(new[i, :, k].sum()),
                gain=float(diff[:, k].mean()),
                low=float(low[k]),
                high=float(high[k]),
                more=int((diff[:, k] > 1e-8).sum()),
                less=int((diff[:, k] < -1e-8).sum()),
            )
            for k, name in enumerate(categories)
        }
    return result


def run(opts):
    records = []
    for name in (opts.ref, opts.defending, opts.carrying):
        table = json.loads((opts.records / (name + "All.json")).read_bytes())["byStart"]
        recount.check_set(table, name)
        records.append(table)
    result = dict(all=summary(*records))
    # Screen sensitivity to differences before either policy changed a command.
    import csv

    omitted = set()
    for left, right in ((opts.ref, opts.defending), (opts.ref, opts.carrying)):
        tag = next(key for key, a, b in recount.PAIRS if a == left and b == right)
        with (opts.records / (tag + ".csv")).open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                if row["early"] not in ("False", "True", "0", "1"):
                    raise ValueError("Unrecognized drift flag")
                if row["early"] in ("True", "1"):
                    omitted.add(row["pair"])
    if omitted:
        result["matched"] = summary(*records, omit=omitted)
    for k, s in result.items():
        for side in ("defender", "carrier", "both"):
            m = s[side]["margin"]
            print(
                k,
                side,
                s["starts"],
                "gain in seconds",
                round(m["gain"], 3),
                [round(m[j], 3) for j in ("low", "high")],
            )
    with opts.dest.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--ref", default="exchangeA")
    p.add_argument("--defending", default="exchangeB")
    p.add_argument("--carrying", default="exchangeC")
    run(p.parse_args())
