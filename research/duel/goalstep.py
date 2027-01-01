"""Which first changes of skating line came while the carrier was already ahead?"""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from phl_brains.ctu import geometry as g, score
from phl_brains.ctu.protocol import timing

KEYS = "control attackingTime skating danger direct strip lastResort flicks gf ga".split()


def depth(o):
    """Existing beaten definition on the skater's delayed estimate. Positive behind."""
    rival = o[..., 80:82] + 0.1 * o[..., 84:86]
    line = o[..., 33:35] - rival
    return (rival * line).sum(-1) / np.maximum(0.05, np.linalg.norm(line, axis=-1))


def missed(directory, seat, tick):
    """Afterwards, measure every blade touch and the minimum remaining reach."""
    with np.load(directory / "tape.npz", allow_pickle=False) as z:
        raw = z["ticks"]
        b, h = score.samples(
            [SimpleNamespace(b=u, f=v) for u, v in zip(z["b"], z["f"], strict=True)], raw
        )
    puck = raw[:, 4:7]
    gap = g.length(g.blade(b[:, seat])[0] - puck)
    touches = (h[:, seat, 0] > 0.5) & (h[:, seat, 1] > 0.003)
    if not 0 <= tick < len(raw):
        raise ValueError("No later physics")
    return dict(
        end=len(raw),
        gap=round(float(gap[tick:].min()), 3),
        touches=int(touches.sum()),
        laterTouches=int(touches[tick:].sum()),
    )


def locate(raw, log, k1, k2, meta):
    """Use only matching histories before the first changed request to define a group."""
    key = log["pair"]
    if log["opening"] != meta["opening"] or int(log["carrier"]) != meta["carrier"]:
        raise ValueError("Mismatched opening")
    if log["early"] == "1":
        return "early", None
    if log["early"] != "0":
        raise ValueError("Unknown clock")
    at = log["earliestDifferentCommand"]
    if not at:
        if log["identical"] != "1":
            raise ValueError("Different ice with no command change")
        return "same", None
    i = int(at)
    seat = 5 - meta["carrier"]
    if (
        i < 0
        or log["changedSeats"] != str(seat)
        or sum(timing(j) for j in range(i)) != int(log["earliestPossibleTick"])
    ):
        raise ValueError("Unexpected clock or role")
    observed = []
    for name in (k1, k2):
        with np.load(raw / name / key / "views.npz", allow_pickle=False) as z:
            observed.append(z["obs"][i, seat // 5])
    if not np.array_equal(*observed) or not np.isfinite(observed[0]).all():
        raise ValueError("The players saw different approaches")
    metres = float(depth(observed[0]))
    return ("behind" if metres > 0.65 else "front"), metres


def study(raw, recounts, name):
    from . import compare, recount

    a, b = next((u, v) for k, u, v in recount.PAIRS if k == name)
    rows = []
    for tag in (a, b):
        row = json.loads((recounts / (tag + "All.json")).read_bytes())["byStart"]
        recount.check_set(row, tag)
        rows.append(row)
    pairs, _ = compare.pairs(*rows)
    with (recounts / (name + ".csv")).open(encoding="utf8", newline="") as f:
        logs = list(csv.DictReader(f))
    if sorted(x["pair"] for x in logs) != sorted(pairs):
        raise ValueError("Incomplete comparison")
    changes = {}
    goals = {}
    for log in logs:
        key = log["pair"]
        y, z = (r[key]["defender"] for r in rows)
        info = rows[0][key]["meta"]
        group, metres = locate(raw, log, a, b, info)
        change = {k: int(z[k] - y[k]) for k in KEYS}
        change["margin"] = change["control"] - change["attackingTime"]
        changes.setdefault(group, []).append(change)
        if y["ga"] != z["ga"]:
            detail = dict(group=group, before=y["ga"], after=z["ga"])
            if metres is not None:
                at = int(log["earliestPossibleTick"])
                detail.update(
                    metres=round(metres, 3),
                    at=at,
                    ice=[missed(raw / tag / key, 5 - info["carrier"], at) for tag in (a, b)],
                )
            goals[key] = detail
    groups = {k: dict(n=len(v), **{m: sum(x[m] for x in v) for m in v[0]}) for k, v in changes.items()}
    return dict(before=a, after=b, groups=groups, goals=goals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "recounts", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    result = {k: study(args.raw, args.recounts, k) for k in args.names}
    with args.dest.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    for k, v in result.items():
        print(k, v["groups"])
