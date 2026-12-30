"""Compare paired 1v1 shifts and flag results that precede any different input.

The paired opening and game-level resampling design follows Uriel's recount
for PHL-Brains #18. See EVIDENCE.md. No execution of either policy is needed.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np

from ..compare import metrics
from phl_brains.ctu.protocol import timing

COLUMNS = (
    "netControlSeconds",
    "netMovingSeconds",
    "looseSeconds",
    "firstHalfSecondHold",
    "faceChanges",
    "wristJumps",
    "netShots",
    "netTargets",
    "netPlaced",
    "netGoals",
)


def stats(path, slot):
    key, meta, s = metrics(path)
    q = json.loads((path / "score.json").read_bytes())
    if q["controlled"] != [slot] or q["mode"] != "1v1-g" or meta[2] != slot:
        raise ValueError(f"Expected one guest in a 1v1 at {key}")
    us, them = q["teams"] if slot == 0 else q["teams"][::-1]

    def net(name):
        return us[name] - them[name]

    score = [
        net("controlTicks") / 100,
        net("movingTicks") / 100,
        (s["ticks"] - s["control"] - s["their"]) / 100,
        s["heldFromHitShift"],
        s["faceChanges"],
        s["jumps"],
        net("shots"),
        net("targets"),
        net("placed"),
        net("gf"),
    ]
    return key, meta, np.asarray(score), q


def paths(roots):
    result = {}
    for root in roots:
        for seat in ("focus", "other"):
            if not (root / seat).is_dir():
                raise ValueError(f"Missing {seat} in {root}")
            for d in sorted((root / seat).iterdir()):
                if not d.is_dir():
                    continue
                a = json.loads((d / "response.json").read_bytes())
                key = a["opening"]
                if not re.fullmatch(r"1v1-G[0-9]+-[0-9]+", key) or d.name != key:
                    raise ValueError("Expected public development opening IDs")
                slot = {"red": 0, "blue": 5}[a["side"]]
                if (key, slot) in result:
                    raise ValueError(f"Duplicate {key} slot {slot}")
                result[key, slot] = d
    if not result or any((k, 5 - i) not in result for k, i in result):
        raise ValueError("Play both colours for every opening")
    return result


def first_difference(a, b, slot):
    for name in ("b", "f", "spin", "extra"):
        if not np.array_equal(a[name][0], b[name][0]):
            raise ValueError(f"Starting values differ in {name}")
    u, v = a["commands"][:, slot, :8], b["commands"][:, slot, :8]
    n = min(len(u), len(v))
    if not n or not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError("Missing or invalid command")
    changed = np.flatnonzero((u[:n] != v[:n]).any(1))
    if not len(changed):
        return None
    return int(changed[0])


def summarize(deltas, draws=10000):
    keys = sorted(deltas)
    if not keys:
        raise ValueError("No paired openings")
    grouped = defaultdict(list)
    for k in keys:
        grouped[k.split("-")[1]].append(deltas[k])
    points = np.asarray([deltas[k] for k in keys])
    totals = np.asarray([np.sum(items, axis=0) for items in grouped.values()])
    weights = np.asarray([len(items) for items in grouped.values()])
    n = len(grouped)
    rng = np.random.default_rng(20261230)
    samples = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    values = (samples @ totals) / (samples @ weights)[:, None]
    estimates = np.sort(values, axis=0)[[draws // 20, 19 * draws // 20]]
    return {
        "games": n,
        "openings": len(keys),
        "shiftsPerPlayer": 2 * len(keys),
        "changePerShift": {
            key: dict(
                mean=round(float(x.mean()), 5),
                low=round(float(lo), 5),
                high=round(float(hi), 5),
                up=int((x > 0).sum()),
                same=int((x == 0).sum()),
                down=int((x < 0).sum()),
            )
            for key, x, (lo, hi) in zip(COLUMNS, points.T, estimates.T, strict=True)
        },
    }


def compare(before, after):
    if set(before) != set(after):
        raise ValueError("Different schedules")
    shifts = {}
    flags = []
    for (k, i), a in sorted(before.items()):
        b = after[k, i]
        ka, ma, va, qa = stats(a, i)
        kb, mb, vb, qb = stats(b, i)
        if ka != kb or k != ka or ma != mb:
            raise ValueError(f"Start, role, seed, style or length mismatch at {k}")
        with (
            np.load(a / "tape.npz", allow_pickle=False) as left,
            np.load(b / "tape.npz", allow_pickle=False) as right,
        ):
            diff = first_difference(left, right, i)
            ticks = sum(timing(j) for j in range(diff)) if diff is not None else None
            same = np.array_equal(left["ticks"], right["ticks"])
            diverged_before_input = ticks is not None and not np.array_equal(
                left["ticks"][:ticks], right["ticks"][:ticks]
            )
            if diff is None and same and not np.array_equal(va, vb):
                raise ValueError("Identical physics with inconsistent metrics")
        shifts[k, i] = vb - va
        flags.append(
            dict(
                opening=k,
                slot=i,
                firstChangedCommand=diff,
                firstChangedTick=ticks,
                identicalPhysics=same,
                divergedBeforeInput=diverged_before_input,
                score=[qa["goal"], qb["goal"]],
            )
        )
    paired = {k: (shifts[k, 0] + shifts[k, 5]) / 2 for k, i in shifts if i == 0}
    report = summarize(paired)
    same = [r for r in flags if r["firstChangedCommand"] is None]
    report.update(
        noChange=len(same),
        divergedBeforeInput=sum(q["divergedBeforeInput"] for q in flags),
        unchangedInputsDifferentPhysics=sum(not r["identicalPhysics"] for r in same),
        goalsWithoutChangedInput=sum(any(r["score"]) for r in same),
        shifts=flags,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", nargs="+", required=True, type=Path)
    parser.add_argument("--after", nargs="+", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    r = compare(paths(a.before), paths(a.after))
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(r, f, indent=2, allow_nan=False)
    print(r["openings"], "openings,", r["games"], "games,", r["noChange"], "unchanged shifts")
    for k, row in r["changePerShift"].items():
        print(k, row["mean"], row["low"], row["high"], row["up"], row["same"], row["down"])


if __name__ == "__main__":
    main()
