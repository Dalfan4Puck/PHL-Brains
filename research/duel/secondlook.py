"""Count denial and recovery after checks. Keep every scheduled start in the denominator."""

from pathlib import Path
import argparse
import json
import numpy as np
from . import compare


def counts(row, role):
    rival = "carrier" if role == "defender" else "defender"
    other = row["events"][rival]["control"]
    hits = row["events"][role]["hits"]

    def outcome(hit):
        t = hit["tick"]
        full = t + 100 <= row["ticks"]
        lost = next((a - t for a, b in other if a >= t and a < t + 100), None)
        node = full and lost is None
        own = row["events"][role].get("control", [])
        held = any(start < t + 100 and end > t for start, end in own)
        ours = any(start <= t + 99 < end for start, end in own)
        return dict(
            tries=1,
            sustained=node,
            oursAtEnd=node and ours,
            looseAfterLoss=node and held and not ours,
            neverOurs=node and not held,
            onlyLoose=node and not ours,
            convert=node and hit["held"],
            heldAtEnd=node and hit["held"] and ours,
            heldEndedLoose=node and hit["held"] and not ours,
            sentAway=node and hit["separated"] and not hit["held"],
            returned=lost is not None,
            immediateReturn=lost is not None and lost < 30,
            returnedAfterHold=lost is not None and hit["held"],
            unfinished=not full and lost is None,
        )

    out = {}
    for name, pool in (("all", hits), ("late", [h for h in hits if h["beaten"]])):
        values = [outcome(h) for h in pool]
        for k in (
            "tries",
            "sustained",
            "oursAtEnd",
            "looseAfterLoss",
            "neverOurs",
            "onlyLoose",
            "convert",
            "heldAtEnd",
            "heldEndedLoose",
            "sentAway",
            "returned",
            "immediateReturn",
            "returnedAfterHold",
            "unfinished",
        ):
            out[name + "_" + k] = sum(int(q[k]) for q in values)
        if out[name + "_tries"] != sum(
            out[name + "_" + k] for k in ("sustained", "returned", "unfinished")
        ):
            raise ValueError("Unchecked outcome")
        if out[name + "_sustained"] != sum(
            out[name + "_" + k] for k in ("oursAtEnd", "looseAfterLoss", "neverOurs")
        ):
            raise ValueError("Unattributed denial")
    return out


def paired(base, after, role="defender"):
    """Count each shift once even when it contains several checks."""
    if base.keys() != after.keys():
        raise ValueError("Unmatched starts")
    result = {}
    for when in ("all", "late"):
        for name in ("sustained", "oursAtEnd", "convert", "heldAtEnd", "heldEndedLoose"):
            key = when + "_" + name
            before = {i for i, z in base.items() if z[role][key]}
            final = {i for i, z in after.items() if z[role][key]}
            result[key] = dict(
                beforeOnly=len(before - final),
                both=len(before & final),
                afterOnly=len(final - before),
                neither=len(base) - len(before | final),
            )
    return result


def table(path, tag):
    data = json.loads((path / (tag + "All.json")).read_bytes())["byStart"]
    for row in data.values():
        for seat in ("carrier", "defender"):
            row[seat].update(counts(row, seat))
            row[seat]["netControl"] = row[seat]["control"] - row[seat]["attackingTime"]
    return data


def actions(root, tag, rows):
    result = {}
    for seat in ("carrier", "defender"):
        n = total = alert = changed = shifts = 0
        for key, row in rows.items():
            with np.load(root / tag / key / "views.npz", allow_pickle=False) as f:
                k = row["meta"]["carrier"] // 5
                log = f["read_" + str(k if seat == "carrier" else 1 - k)]
            if log.shape[1] < 89:
                continue
            n += 1
            total += len(log)
            alert += int(log[:, 87].sum())
            changed += int(log[:, 88].sum())
            shifts += int(log[:, 88].any())
        if n:
            result[seat] = dict(games=n, decisions=total, early=alert, changed=changed, shifts=shifts)
    return result


def report(a):
    base = table(a.reports, a.before)
    after = table(a.reports, a.after)
    diff = compare.report(base, after, full=True)
    r = diff["all"]["defender"]
    decision = actions(a.root, a.after, after) if a.root else {}
    for k in (
        "late_sustained",
        "all_sustained",
        "all_convert",
        "late_sentAway",
        "strip",
        "hold",
        "netControl",
        "control",
        "danger",
        "moves",
        "gf",
        "ga",
    ):
        s = r[k]
        print(
            k,
            s["before"],
            s["after"],
            round(s["difference"], 4),
            round(s["low"], 4),
            round(s["high"], 4),
        )
    print("changed", decision)
    with a.out.open("x") as f:
        json.dump(
            dict(
                before=a.before,
                after=a.after,
                effect=diff,
                decisions=decision,
                paired={s: paired(base, after, s) for s in ("carrier", "defender")},
            ),
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("reports", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--root", type=Path)
    report(p.parse_args())
