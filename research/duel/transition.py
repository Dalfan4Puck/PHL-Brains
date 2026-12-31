"""Follow the first clean takeaway through the change of possession, from completed 1v1 tapes."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from phl_brains.ctu.protocol import timing
from . import compare, regains, review, recount

ROLES = ("carrier", "defender")


def recovery(owner, hit, skater):
    """The same held flag as review.disruptions, with the exact beginning of its hold."""
    t = hit["tick"]
    if skater not in (0, 5) or t < 8 or t >= len(owner) or not np.all(owner[t - 8 : t] == 5 - skater):
        raise ValueError("Unverified interruption")
    if owner[t] == 5 - skater:
        raise ValueError("No loss")
    window = owner[t : t + 100]
    for a, b in review.bursts(window == skater):
        if b - a >= 50 and not (window[:a] == 5 - skater).any():
            return int(t + a)
    return -1


def trace(owner, t, skater):
    """Hold starts on t. [t,t+200) is a maximum window, with no extrapolation."""
    if not 0 <= t < len(owner) or owner[t] != skater:
        raise ValueError("Expected a takeover")
    live = owner[t:]
    hold = int(np.argmax(np.r_[live != skater, True]))
    back = regains.first(owner, t, 5 - skater)
    end = min(t + 200, len(owner))
    span = owner[t:end]
    direct = int((span == skater).sum())
    opponent = int((span == 5 - skater).sum())
    return dict(
        start=t,
        hold=hold,
        available=len(live),
        returned=back,
        one=int(hold >= 100),
        two=int(hold >= 200),
        unobserved=int(len(live) < 200),
        lostInOne=int(back >= 0 and back < t + 100),
        lostInTwo=int(back >= 0 and back < t + 200),
        retained=direct,
        other=opponent,
        free=len(span) - direct - opponent,
    )


def signals(t, ticks, gained, lost, carrier_skill):
    """Read the first decision *after* the physical control tick, not the one that caused it."""
    if len(gained) != len(lost) or (carrier_skill and gained.shape[1] < 85):
        raise ValueError("Incomplete decision logs")
    clock = np.cumsum([0] + [timing(j) for j in range(len(gained))])
    if clock[-1] != ticks or not 0 <= t <= ticks - 50:
        raise ValueError("Mismatched clocks")
    now = clock[:-1]
    view = (now > t) & (now <= t + 50)
    changed = gained[:, 84] > 0.5 if carrier_skill else np.zeros(len(now), bool)

    def delay(p):
        when = now[view & (p >= 0.5)]
        return int(when[0] - t) if len(when) else -1

    return dict(
        recognized=delay(gained[:, 1]),
        opponentRecognized=delay(lost[:, 2]),
        turnsBefore=int(changed[now <= t].sum()),
        turnsAfter=int(changed[(now > t) & (now < t + 200)].sum()),
    )


def scan(book, path, role):
    skater = 5 * ROLES.index(role)
    output = {}
    for name, record in book.items():
        owner = regains.clocks(record)
        hits = record["events"][role]["hits"]
        candidate = []
        for r in hits:
            at = recovery(owner, r, skater)
            if (at != -1) != r["held"]:
                raise ValueError("Disagreement with official record")
            if at != -1:
                candidate.append((r["tick"], at))
        if bool(candidate) != bool(record[role]["strip"]):
            raise ValueError("Incorrect clean count")
        if not candidate:
            continue
        hit, t = min(candidate)
        seat = int(record["meta"]["carrier"] != skater)
        digest = record["meta"]["players"][skater // 5]
        skill = digest in (recount.EVADE, recount.BOTH_WAYS)
        with np.load(path / name / "views.npz", allow_pickle=False) as f:
            response = signals(t, len(owner), f["read_" + str(seat)], f["read_" + str(1 - seat)], skill)
        output[name] = dict(hit=hit, **trace(owner, t, skater), **response)
    return output


def common(a, b, prefix):
    """Require agreement on the first clean win up to and including its first control tick."""
    if (a["hit"], a["start"]) != (b["hit"], b["start"]):
        return False
    t = a["start"]
    return (
        not int(prefix["early"])
        and int(prefix["identicalPhysicsTicks"]) > t
        and int(prefix["earliestPossibleTick"]) > t
    )


def totals(records):
    fields = "one two lostInOne lostInTwo unobserved retained other free turnsBefore turnsAfter".split()
    rows = list(records.values())
    totals = {k: sum(r[k] for r in rows) for k in fields}
    totals["wins"] = len(rows)
    totals["turned"] = sum(r["turnsAfter"] > 0 for r in rows)
    totals["earlyTurn"] = sum(r["turnsBefore"] > 0 for r in rows)
    for key in ("recognized", "opponentRecognized"):
        seen = [x[key] for x in rows if x[key] >= 0]
        totals[key] = len(seen)
        totals[key + "MedianTicks"] = float(np.median(seen)) if seen else None
    totals["holdMedianTicks"] = float(np.median([x["hold"] for x in rows])) if rows else None
    return totals


def report(source, records, comparison, role):
    _, left, right = next(x for x in recount.PAIRS if x[0] == comparison)
    rows = []
    for tag in (left, right):
        book = json.loads((records / (tag + "All.json")).read_bytes())["byStart"]
        recount.check_set(book, tag)
        rows.append(book)
    names, _ = compare.pairs(*rows)
    with (records / (comparison + ".csv")).open(newline="") as f:
        check = list(csv.DictReader(f))
    pairs = {r["pair"]: r for r in check}
    if sorted(pairs) != names or len(check) != len(pairs):
        raise ValueError("Incomplete pair audit")
    for name, r in pairs.items():
        info = rows[0][name]["meta"]
        if r["opening"] != info["opening"] or int(r["carrier"]) != info["carrier"]:
            raise ValueError("Unexpected initial state")
    a, b = [scan(table, source / tag, role) for table, tag in zip(rows, (left, right), strict=True)]
    initial = sorted(k for k in a.keys() & b.keys() if common(a[k], b[k], pairs[k]))
    return dict(
        shifts=len(names),
        role=role,
        series=[left, right],
        all=[totals(a), totals(b)],
        same=[totals({k: u[k] for k in initial}) for u in (a, b)],
        matched=initial,
        details=[a, b],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "records", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("comparison", choices=[z[0] for z in recount.PAIRS])
    p.add_argument("--role", choices=ROLES, default="defender")
    a = p.parse_args()
    result = report(a.source, a.records, a.comparison, a.role)
    with a.dest.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    for group in ("all", "same"):
        for tag, r in zip(result["series"], result[group], strict=True):
            print(
                group,
                tag,
                *(
                    r[k]
                    for k in "wins one two lostInOne retained other recognized opponentRecognized turned".split()
                ),
            )
