"""Compare a single skater in both starting roles, keeping the opponents and goalies fixed."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import compare, crossover, recount

METRICS = (
    "ticks loose control attackingTime margin moving skating pushing strip lastResort "
    "direct escape danger moves flicks shots targets gf ga goalMargin"
).split()


def values(record, side, fields=METRICS):
    d = record[side]
    v = {**d, "ticks": record["ticks"]}
    v.update(
        margin=v["control"] - v["attackingTime"],
        loose=v["ticks"] - v["control"] - v["attackingTime"],
        goalMargin=v["gf"] - v["ga"],
    )
    if v["loose"] < 0 or v["ticks"] <= 0:
        raise ValueError("Overlapping possession clocks")
    return [v[k] for k in fields]


def summarize(records, fields=METRICS):
    out = dict(zip(fields, records.sum(0).tolist(), strict=True))
    out["percent"] = {k: 100 * out[k] / out["ticks"] for k in ("control", "attackingTime", "loose")}
    return out


def compare_roles(legs, extra=()):
    fields = [*METRICS, *extra]
    if len(set(fields)) != len(fields):
        raise ValueError("Repeated measure")
    if not legs:
        raise ValueError("Need a matchup")
    x, y = [], []
    for a, b, seat in legs:
        keys, games = compare.pairs(a, b)
        compare.pairs(a, legs[0][0])
        if seat not in ("carrier", "defender"):
            raise ValueError("Expected a starting role")
        for k in keys:
            before, after = a[k]["meta"]["players"], b[k]["meta"]["players"]
            fixed = 1 if seat == "carrier" else 0
            if before[fixed] != after[fixed] or before[1 - fixed] == after[1 - fixed]:
                raise ValueError("Expected to change one skater")
        x.append([values(a[k], seat, fields) for k in keys])
        y.append([values(b[k], seat, fields) for k in keys])
    x, y = map(lambda v: np.asarray(v, np.int64), (x, y))
    combined = x.reshape(-1, len(fields)), y.reshape(-1, len(fields))
    before, after = (summarize(v, fields) for v in combined)
    change = (y - x).sum(0)
    unique, group = np.unique(games, return_inverse=True)
    n = len(unique)
    rng = np.random.default_rng(160408)
    w = rng.multinomial(n, np.full(n, 1.0 / n), size=10000)
    scale = (w @ np.bincount(group)) * len(legs)
    # Fold together the same skater starting with and without the puck.
    sums = (np.arange(n)[:, None] == group[None]).astype("i") @ change
    low, high = np.percentile(w @ sums / scale[:, None], [2.5, 97.5], axis=0)
    delta = {
        field: dict(
            total=after[field] - before[field],
            mean=float(d.mean() / len(legs)),
            low=float(low[i]),
            high=float(high[i]),
        )
        for i, (field, d) in enumerate(zip(fields, change.T, strict=True))
    }
    passed = (
        after["margin"] > before["margin"]
        and after["ga"] <= before["ga"]
        and after["strip"] >= before["strip"]
        and after["moving"] >= before["moving"]
        and after["flicks"] <= before["flicks"]
    )
    return dict(
        shifts=len(keys) * len(legs), games=n, before=before, after=after, delta=delta, passed=passed
    )


def previous_owner(row, side, at):
    if not at:
        return "unknown"
    for role in ("defender", "carrier"):
        if any(start < at <= end for start, end in row["events"][role]["control"]):
            return "own" if side == role else "other"
    return "loose"


def read_changes(root, log, rows, seat):
    found = {}
    with log.open(encoding="utf-8", newline="") as f:
        for line in csv.DictReader(f):
            k = line["pair"]
            if int(line["early"]) or not line["earliestDifferentCommand"]:
                continue
            row = rows[k]
            n = int(line["earliestDifferentCommand"])
            frame = int(line["earliestPossibleTick"])
            slot = row["meta"]["carrier"] ^ (5 * int(seat == "defender"))
            if str(slot) != line["changedSeats"]:
                raise ValueError("Unexpected skater")
            with np.load(root / k / "views.npz", allow_pickle=False) as v:
                read = v["read_" + str(slot // 5)][n]
            active = read[81:85]
            found[k] = dict(
                step=n,
                frame=frame,
                previous=previous_owner(row, seat, frame),
                belief=read[:3].tolist(),
                intent=active.tolist(),
                skill="countercheck" if active[0] < 0 else "avoid" if active[0] > 0 else "other",
            )
    return found


def matchups(balance=False):
    trials = {
        "lead": ("A", "V", "carrier"),
        "trail": ("A", "W", "defender"),
        "hurryback": ("P", "V", "carrier"),
        "carryaway": ("N", "W", "defender"),
    }
    if balance:
        trials = {
            "gripcarry": ("V", "AL", "carrier"),
            "gripreturn": ("W", "AK", "defender"),
            "griplead": ("A", "AL", "carrier"),
            "gripbase": ("A", "AK", "defender"),
            "gripescape": ("P", "AL", "carrier"),
            "gripcheck": ("N", "AK", "defender"),
        }
        groups = dict(
            main=["gripcarry", "gripreturn"],
            reference=["griplead", "gripbase"],
            handoff=["gripescape", "gripcheck"],
        )
    else:
        groups = dict(main=["lead", "trail"], handoff=["hurryback", "carryaway"])
    return trials, groups


def build(source, folder, balance=False):
    trials, groups = matchups(balance)
    table = {}
    for label in sorted({name for a, b, _ in trials.values() for name in (a, b)}):
        tag = "exchange" + label
        vals = json.loads((folder / (tag + "All.json")).read_bytes())["byStart"]
        recount.check_set(vals, tag)
        table[label] = vals
    flags = {
        label: crossover.read_flags(folder, label, table[a]) for label, (a, b, side) in trials.items()
    }
    stages = {
        **groups,
        **{k: [k] for k in trials},
    }
    result = dict(early=flags)
    for name, legs in stages.items():
        cols = [trials[k] for k in legs]
        pairs = [(table[a], table[b], side) for a, b, side in cols]
        omit = {k for leg in legs for k in flags[leg]}
        clean = sorted(set(table["A"]) - omit)
        result[name] = dict(
            all=compare_roles(pairs),
            withoutEarly=compare_roles(
                [(*crossover.filtered([a, b], clean), side) for a, b, side in pairs]
            ),
        )
    result["changes"] = {
        k: read_changes(source / ("exchange" + b), folder / (k + ".csv"), table[b], side)
        for k, (_, b, side) in trials.items()
        if k in stages["handoff"] or (balance and k in stages["main"])
    }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "records", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--balance", action="store_true")
    a = p.parse_args()
    results = build(a.source, a.records, a.balance)
    with a.dest.open("x", encoding="utf8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    trials, groups = matchups(a.balance)
    for k in [*groups, *trials]:
        v = results[k]["all"]
        print(
            k,
            v["shifts"],
            v["passed"],
            *[
                v["delta"][f]["total"]
                for f in ("margin", "moving", "strip", "lastResort", "flicks", "gf", "ga")
            ],
        )
