"""What happens after a poke? Supplement to the strict takeaway rule, at 100 Hz.

Requires only the existing per-shift reports. Never changes a game score.
"""

import argparse
from collections import Counter
from pathlib import Path
import json


def follow(hits, ours, rival, ticks):
    """One full second at risk. The final, incomplete second is censored."""
    control = [0] * ticks
    for who, periods in ((1, ours), (-1, rival)):
        last = 0
        for a, b in periods:
            if not last <= a < b <= ticks or any(control[a:b]):
                raise ValueError("Invalid or overlapping control runs")
            control[a:b] = [who] * (b - a)
            last = b
    for tag in hits:
        t = tag["tick"]
        if not 0 < t < ticks or control[t - 1] != -1 or control[t] == -1:
            raise ValueError("Wrong control side at disruption")
        u = control[t : t + 100]
        first = u.index(-1) if -1 in u else len(u)
        acquired = u[:first].count(1)
        continuous = max(map(len, "".join("x" if a == 1 else " " for a in u[:first]).split()), default=0)
        if tag["held"] != (continuous >= 50):
            raise ValueError("Cannot reproduce strict recovery")
        full = len(u) == 100
        denied = full and first == 100
        yield dict(
            tick=t,
            late=bool(tag["beaten"]),
            separate=bool(tag["separated"]),
            full=full,
            recovery=tag["held"],
            back=first if first < len(u) else None,
            ourTicks=acquired,
            run=continuous,
            denied=denied,
            broken=denied and acquired >= 50 and continuous < 50,
        )


def detail(row, name):
    e = row["events"]
    other = e["defender" if name == "carrier" else "carrier"]
    return list(follow(e[name]["hits"], e[name]["control"], other["control"], row["ticks"]))


def examine(rows, role):
    groups = {g: Counter() for g in ("any", "behind")}
    out = {}
    for key, row in rows.items():
        hits = detail(row, role)
        out[key] = hits
        for g, count in groups.items():
            cases = [h for h in hits if g == "any" or h["late"]]
            eligible = [h for h in cases if h["full"]]
            stops = [h for h in eligible if h["denied"]]
            count.update(
                dict(
                    shifts=int(bool(cases)),
                    hits=len(cases),
                    eligible=len(eligible),
                    censored=len(cases) - len(eligible),
                    returned=len(eligible) - len(stops),
                    denied=len(stops),
                    deniedShifts=int(bool(stops)),
                    continuous=sum(h["recovery"] for h in stops),
                    broken=sum(h["broken"] for h in stops),
                    split=sum(h["broken"] and h["separate"] for h in stops),
                    endedAgainst=sum(bool(row[role]["ga"]) for h in cases if not h["full"]),
                    forUs=row[role]["gf"],
                    against=row[role]["ga"],
                )
            )
    return dict(summary=groups, records=out)


def audit(src):
    rows = json.loads(src.read_bytes())["byStart"]
    return {role: examine(rows, role) for role in ("carrier", "defender")}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("sets", nargs="+")
    a = p.parse_args()
    report = {}
    print(
        "series position contacts eligible no-return continuous split other shortened goals for against"
    )
    for label in a.sets:
        report[label] = item = audit(a.folder / (label + "All.json"))
        for name, m in item["defender"]["summary"].items():
            print(
                label,
                name,
                m["hits"],
                m["eligible"],
                m["denied"],
                m["continuous"],
                m["broken"],
                m["denied"] - m["continuous"] - m["broken"],
                m["censored"],
                m["forUs"],
                m["against"],
            )
    with a.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
