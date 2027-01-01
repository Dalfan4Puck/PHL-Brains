"""Put a small neural correction into six-second shifts against the same other skater."""

import argparse
import json
from pathlib import Path

from . import breakout, compare, crossover, prefix, recount, regains, review

CARRY = "61ece7981314c05d6e33d645303e806e02ba297bb9cbae259a218dba07867a29"
CHECK = "80b8bd1476fcf93ada4bb10b873f87dd400c08790209a6994315157ba6cba594"
DRAWS = "3a2b0292372741c6069a55f88335d88df2ec20dd1ac76a421ba4dce6be155ff4"
PAIRS = {
    "entry": recount.EXCHANGE["exchangeQ"],
    "again": recount.EXCHANGE["exchangeQ"],
    "step": [CARRY, recount.ANGLECUT],
    "rush": [recount.EVADE, CHECK],
}
NAMES = {"step": "carrier", "rush": "defender"}


def keys(root):
    """Select the original six starts per held practice game. Never use outcomes."""
    from . import run

    wanted = [k for d, i, _, k, _ in run.schedule(root, "angle", True) if d["game"][i] <= 40]
    if len(wanted) != 60:
        raise ValueError("Wrong angle schedule")
    return wanted


def game(folder, name):
    book = review.report(folder)["byStart"]
    ids, _ = compare.pairs(book, book, False)
    if len(ids) != 60 or any(
        r["meta"]["players"] != PAIRS[name] or r["meta"]["seconds"] != 6 for r in book.values()
    ):
        raise ValueError("Incomplete or unexpected players")
    recount.check_schedule(book, DRAWS)
    recount.check_positions(book, ids, set(range(8, 41, 8)), 6, dict(close=18, facing=34, trailing=8))
    for key, r in book.items():
        recount.audit(folder / key)
        owner = regains.clocks(r)
        for role, seat in (("carrier", 0), ("defender", 5)):
            hits = r["events"][role]["hits"]
            # Exactly the same first continuous hold as the breakout report.
            # Full stride counts below come from the actual skating trajectories.
            clean = []
            for h in hits:
                if not h["held"]:
                    continue
                start = h["tick"]
                back = regains.first(owner, start, 5 - seat)
                stop = min(start + 100, len(owner), back if back >= 0 else len(owner))
                holds = review.bursts(owner[start:] == seat)
                first = next(
                    (int(end - a) for a, end in holds if int(start + a + 50) <= stop and end - a >= 50),
                    None,
                )
                if first is None:
                    raise ValueError("Unexpected hold")
                clean.append(first)
            r[role]["oneSecond"] = int(any(q >= 100 for q in clean))
            r[role].update(crossover.late(r, role))
            r[role]["margin"] = r[role]["control"] - r[role]["attackingTime"]
            r[role]["loose"] = r["ticks"] - r[role]["control"] - r[role]["attackingTime"]
        if any(r["events"][side]["hits"] for side in NAMES.values()):
            events = list(breakout.shift(folder / key, r))
        else:
            events = []
        for role in NAMES.values():
            our = [e for e in events if e["role"] == role]
            if r[role]["oneSecond"] != int(any(e["sustained"] for e in our)):
                raise ValueError("Clock disagreement")
            for fld in ("breakout", "withGap", "free"):
                r[role][fld] = int(any(e[fld] for e in our))
    return book


def better(v, b):
    return (
        v["skating"] > b["skating"]
        and v["margin"] > b["margin"]
        and v["ga"] <= b["ga"]
        and v["oneSecond"] >= b["oneSecond"]
        and v["flicks"] <= b["flicks"]
    )


def compare_one(left, right, flags, side):
    keys, _ = compare.pairs(left, right, False)
    if sorted(keys) != sorted(r["pair"] for r in flags):
        raise ValueError("Wrong shift flags")
    for f in flags:
        key = f["pair"]
        if not f["early"] and f["identical"] and (left[key][side] != right[key][side]):
            # Identical physical samples can have distinct commands. Reversals
            # concern the requests and are still charged in that case.
            if any(left[key][side][k] != right[key][side][k] for k in left[key][side] if k != "flicks"):
                raise ValueError("Same physics, different result")

    def group(which):
        a, b = [review.totals([book[k] for k in which])[side] for book in (left, right)]
        return dict(
            n=len(which), before=a, after=b, delta={k: b[k] - a[k] for k in b}, passed=better(b, a)
        )

    early = [f["pair"] for f in flags if f["early"]]
    changed = [f["pair"] for f in flags if not f["early"] and f["earliestDifferentCommand"] != ""]
    return dict(
        all=group(keys),
        aligned=group([k for k in keys if k not in early]),
        early=early,
        changed=changed,
        identical=sum(f["identical"] for f in flags),
    )


def build(root):
    sets = {name: game(root / name, name) for name in PAIRS}
    result = {}
    for left, right in [("entry", "again")] + [(i, j) for i in ("entry", "again") for j in NAMES]:
        flags = prefix.check(root / left, root / right)
        for side in [NAMES[right]] if right in NAMES else NAMES.values():
            v = compare_one(sets[left], sets[right], flags, side)
            result[left + "-" + right + "-" + side] = v
            delta = v["all"]["delta"]
            print(
                left,
                right,
                side,
                len(v["early"]),
                len(v["changed"]),
                v["identical"],
                *(
                    delta[k]
                    for k in "margin skating strip oneSecond breakout flicks targets gf ga".split()
                ),
                v["all"]["passed"],
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("report", nargs="?", type=Path)
    a = p.parse_args()
    if a.report is None:
        print(" ".join(keys(a.source)))
    else:
        result = build(a.source)
        with a.report.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
