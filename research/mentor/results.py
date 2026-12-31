"""Check all pairs before input, then compare complete shifts with the decision fixed in COMPARISON.md."""

from itertools import combinations
from pathlib import Path
import argparse
import json
import numpy as np

from phl_brains.ctu.protocol import timing
from .audit import planned, describe
from .outcomes import diagnose
from .paired import paired

PLAYERS = ("night", "learner3", "reduced", "taught", "aligned")
CHECKS = {("learner3", "reduced"): False, ("night", "taught"): True, ("night", "aligned"): True}
MEASURES = (
    "heldFromHitShift",
    "retouchClear",
    "combined",
    "moving",
    "movingOutside50",
    "held100",
    "won2s",
    "firstBack",
    "gf",
    "ga",
)


def first(a, b):
    """First row differing in value, including signed zero. A missing row also counts."""
    if a.dtype != b.dtype or a.shape[1:] != b.shape[1:]:
        raise ValueError("Incompatible recordings")
    n = min(len(a), len(b))
    if not n:
        raise ValueError("Empty recording")
    ua = np.ascontiguousarray(a[:n]).view("u1").reshape(n, -1)
    ub = np.ascontiguousarray(b[:n]).view("u1").reshape(n, -1)
    rows = np.flatnonzero(np.any(ua != ub, axis=1))
    return int(rows[0]) if len(rows) else (n if len(a) != len(b) else None)


def prefix(a, b, slot):
    """The pre-decision state must agree too. Only the house can use substep controls."""
    if slot not in (0, 5):
        raise ValueError("Expected red or blue guest")
    u, v = a["commands"], b["commands"]
    k = first(u, v)
    n = min(len(u), len(v))
    diff = {}
    if k is None or k >= n:
        for key in ("ticks", "wrists", "b", "f", "extra", "spin"):
            r = first(a[key], b[key])
            if r is not None:
                diff[key] = r
        if k is not None:
            diff["missingCommand"] = k
        return diff
    changed = np.flatnonzero(np.any(u[k].view("u1") != v[k].view("u1"), axis=1)).tolist()
    if changed != [slot]:
        diff["differentSlots"] = changed
    end = sum(timing(i) for i in range(k))
    for key in ("ticks", "wrists", "b", "f", "extra", "spin"):
        count = end if key in ("ticks", "wrists") else k + 1
        if not count:
            continue
        if min(len(a[key]), len(b[key])) < count:
            raise ValueError("Incomplete prefix")
        r = first(a[key][:count], b[key][:count])
        if r is not None:
            diff[key] = r
    if diff:
        diff.update(command=k, firstPossibleSample=end)
    return diff


def delta(a, b, omit=()):
    if a.keys() != b.keys() or set(omit) - set(a):
        raise ValueError("Mismatched seats")
    keys = sorted(set(a) - set(omit))
    if not keys:
        raise ValueError("Empty comparison")
    return {k: sum(b[s].get(k, 0) - a[s].get(k, 0) for s in keys) for k in MEASURES}


def passes(d, training):
    return (
        d["heldFromHitShift"] >= 4
        and d["retouchClear"] >= 0
        and d["combined"] >= int(training)
        and d["movingOutside50"] >= 0
        and (not training or d["moving"] >= 0)
    )


def contrast(a, b, drift, training=None):
    change = delta(a, b)
    clean = delta(a, b, drift)
    groups = {}
    for game in sorted({k.split("-")[1] for k in a}):
        keys = [k for k in a if k.split("-")[1] == game]
        groups[game] = delta({k: a[k] for k in keys}, {k: b[k] for k in keys})
    out = dict(
        shifts=len(a),
        prefixIssues=drift,
        delta=change,
        withoutAffectedSeats=clean,
        paired=paired(a, b),
        byGame=groups,
    )
    if training is not None:
        out.update(meetsPlan=passes(change, training), meetsWithoutAffectedSeats=passes(clean, training))
    return out


def recount(root, group="comparison", players=PLAYERS):
    data = {p: {} for p in players}
    issues = {k: {} for k in combinations(players, 2)}
    for name, seed, folder, slot in planned(root, group):
        tapes = {}
        side = "blue" if slot else "red"
        seat = name + ":" + side
        for p in players:
            path = root / p / group / folder / name
            x = json.loads((path / "response.json").read_bytes())
            if (x["opening"], x["side"], x["seconds"], x["seed"]) != (
                name,
                side,
                7,
                seed,
            ) or seat in data[p]:
                raise ValueError(f"Unexpected recording {p} {seat}")
            with np.load(path / "tape.npz", allow_pickle=False) as f:
                tapes[p] = dict(f)
            if np.any(tapes[p]["wrists"][:, slot, 0]):
                raise ValueError("Unexpected substep controls by guest")
            m = describe(path)
            extra = diagnose(path, slot)
            if (m["moving"], m["heldFromHitShift"], m["controlledHitShift"]) != (
                extra["moving"],
                extra["held50"],
                extra["controlled"],
            ):
                raise ValueError("Conflicting contact metrics")
            data[p][seat] = m | dict(extra)
        for pair, errors in issues.items():
            diff = prefix(tapes[pair[0]], tapes[pair[1]], slot)
            if diff:
                errors[seat] = diff
    totals = {}
    for p in players:
        totals[p] = {
            k: sum(x.get(k, 0) for x in data[p].values()) for k in sorted(set().union(*data[p].values()))
        }
    result = {
        a + " to " + b: contrast(
            data[a], data[b], e, CHECKS.get((a, b)) if group == "comparison" else None
        )
        for (a, b), e in issues.items()
    }
    return dict(group=group, tickHz=100, total=totals, pairs=result, bySeat=data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = recount(args.packet)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    for p, r in result["total"].items():
        print(p, [r.get(k, 0) for k in MEASURES])
    for pair, r in result["pairs"].items():
        if r["prefixIssues"] or "meetsPlan" in r:
            print(pair, r.get("meetsPlan"), r["prefixIssues"])
