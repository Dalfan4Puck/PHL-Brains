"""Sensitivity to native drift. Keep every result, show exclusions AND whole-pair repeats.

The strict recount still rejects changes to even one event. This report is
descriptive when physics diverged before the first different decision. The
cold run is an additional observation, never an edit to the raw study.
"""

import argparse
import json
from pathlib import Path
from . import compare, review, recount, prefix


def report(source, records, repeat, dest, label, left, right):
    names = (left, right)
    original = []
    for name in names:
        book = json.loads((records / (name + "All.json")).read_bytes())["byStart"]
        recount.check_set(book, name)
        original.append(book)
    paired = prefix.check(source / left, source / right)
    flags = [row["pair"] for row in paired if row["early"]]
    if not flags:
        recount.table(dest, label + ".csv", paired)
        recount.write(dest, label + ".json", compare.report(*original))
        print(label, len(paired), "fully matched before first changed decision", flush=True)
        return
    subset = [{k: v for k, v in arm.items() if k not in flags} for arm in original]
    rerun = [dict(arm) for arm in original]
    changes = {}
    for key in flags:
        turns = []
        for i, name in enumerate(names):
            path = repeat / name / key
            recount.audit(path)
            rec = review.leg(path)
            old = original[i][key]
            if rec["meta"] != old["meta"] or rec["initial"] != old["initial"]:
                raise ValueError("Repeat changed the matchup")
            turns.append(dict(series=name, changed=[k for k in old if old[k] != rec[k]]))
            rerun[i][key] = rec
        current = prefix.check(repeat / left, repeat / right, only=key)
        changes[key] = dict(arms=turns, repeat=current[0])
    result = compare.report(*original)
    result["sensitivity"] = dict(
        flags=changes, withoutEarly=compare.report(*subset), coldBoth=compare.report(*rerun)
    )
    recount.table(dest, label + ".csv", paired)
    recount.write(dest, label + ".json", result)
    for arm in (result, result["sensitivity"]["withoutEarly"], result["sensitivity"]["coldBoth"]):
        a = arm["all"]
        print(
            label,
            a["n"],
            *[
                a[role][k]["after"] - a[role][k]["before"]
                for role, k in [
                    ("carrier", "pressureMoves"),
                    ("defender", "strip"),
                    ("defender", "hold"),
                ]
            ],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "records", "repeat", "dest"):
        p.add_argument(k, type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--rematch", action="store_true", help="Use the four rematch series")
    group.add_argument("--approach", action="store_true", help="Use the short approach series")
    group.add_argument("--slot", action="store_true", help="Use the goal defence series")
    group.add_argument("--exchange", action="store_true", help="Use the longer possession series")
    p.add_argument("--only", choices=[x[0] for x in recount.PAIRS])
    args = p.parse_args()
    args.dest.mkdir(exist_ok=False, parents=True)
    series = recount.ANGLE if args.approach else recount.REMATCH if args.rematch else recount.LONG
    if args.exchange:
        series = recount.EXCHANGE
    if args.slot:
        series = recount.SLOT
    found = False
    for tag, left, right in recount.PAIRS:
        if args.only and args.only != tag:
            continue
        if left in series and all(
            (args.records / (name + "All.json")).is_file() for name in (left, right)
        ):
            found = True
            report(args.source, args.records, args.repeat, args.dest, tag, left, right)
    if not found:
        raise ValueError("No complete pair of records for this group")
