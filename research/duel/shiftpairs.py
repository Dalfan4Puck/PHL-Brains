"""Follow the player that changed at both ends of the rink, including its losses."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from . import breakoutfilm, crossfilm, lessonboard, recount, shiftfilm, shiftstats


def moments(books, contacts, flags, role):
    """Same selection for each experiment. No unpaired frames in the clips."""
    other = {"carrier": "defender", "defender": "carrier"}[role]
    keys = sorted(k for k, f in flags.items() if f["acted"] and not f["early"] and not f["same"])
    if not keys:
        raise ValueError("No recorded change")
    hits = [
        {
            k: [h for h in tape if h["key"] == k and h["role"] == role and h["tick"] >= flags[k]["tick"]]
            for k in keys
        }
        for tape in contacts
    ]

    def metric(k, fld):
        return books[1][k][role][fld] - books[0][k][role][fld]

    def swing(k):
        return metric(k, "control") - books[1][k][other]["control"] + books[0][k][other]["control"]

    clips = []
    used = set()

    def add(k, title, when=None):
        if k not in used:
            used.add(k)
            t = flags[k]["tick"]
            seat = (
                books[0][k]["meta"]["carrier"]
                if role == "carrier"
                else 5 - books[0][k]["meta"]["carrier"]
            )
            side = "Blue" if seat else "Red"
            note = (
                f"Watch {side}. The first different input can take effect at {t / 100:.2f} s. "
                "Only this skater changes. Both players can react for the rest of the shift."
            )
            if when is not None:
                note += f" Look for the challenge at {when / 100:.2f} s."
            clips.append((k, max(0, (t if when is None else when) - 125) / 100, title, note))

    for n, side in ((1, "right"), (0, "left")):
        for field in ("breakout", "sustained", "held"):
            choices = [
                (h["tick"] - flags[k]["tick"], k, h["tick"])
                for k in keys
                for h in hits[n][k]
                if h[field] and not any(b[field] for b in hits[1 - n][k]) and k not in used
            ]
            if choices:
                _, k, t = min(choices)
                add(k, "Win the check on the " + side, t)
                break
    for field, label in (("clear", "Break up the rush"), ("held", "Recover from behind")):
        choices = [
            (h["tick"] - flags[k]["tick"], k, h["tick"], i)
            for i in (0, 1)
            for k in keys
            for h in hits[i][k]
            if h["beaten"] and h[field] and k not in used
        ]
        if choices:
            _, k, t, i = min(choices)
            add(k, label + " on the " + ("right" if i else "left"), t)
    ordered = sorted(keys, key=swing)
    add(ordered[-1], "Largest swing toward Two-way")
    add(ordered[0], "Largest swing toward Shooter")
    for n, side in ((1, "right"), (0, "left")):
        score = [
            k for k in keys if books[n][k][role]["gf"] > books[1 - n][k][role]["gf"] and k not in used
        ]
        if score:
            k = min(score, key=lambda k: books[n][k]["ticks"] - flags[k]["tick"])
            add(k, "Finish on the " + side)
    add(ordered[len(ordered) // 2], "Middle possession swing")
    return clips


def compare(folder, cache, tag, a, b, role):
    books, contacts = [], []
    for name in (a, b):
        data, tape = breakoutfilm.read(cache / (name + "-breakout.json"), folder, name)
        books.append(data)
        contacts.append(tape["rows"])
    flags = crossfilm.log(folder, tag, books[0])
    count = sum(v["early"] for v in flags.values())
    picks = moments(books, contacts, flags, role)
    labels = tuple("|".join(shiftfilm.NAMES[v] for v in recount.LONG_SHIFT[n]) for n in (a, b))
    opponent = labels[0].split("|")[int(role == "carrier")]
    attack = role == "carrier"
    title = "Carry" if attack else "Check"
    headline = (
        "Can the carrier protect it and get a shot?"
        if attack
        else "Can the checker take it away and escape?"
    )
    main = "control moves targets result" if attack else "wins breakout theirTargets result"
    note = (
        f"All 82 shifts count. {count} differed too early for a direct replay comparison. "
        "The films include both gains and losses. Each swing compares possession time minus the rival’s. "
        "The starting roles change whenever the puck changes hands."
    )
    return lessonboard.Study(tag, f"{title} vs {opponent}", headline, labels, role, main, note, picks)


def prepare(raw, records, cache):
    """Rebuild from untouched archives. Keep divergent trials and mark them explicitly."""
    from . import breakout, film

    if cache.exists() or records.exists() or cache.resolve() == records.resolve():
        raise FileExistsError("Choose two new folders for this comparison")
    recount.recount(raw, records, list(recount.LONG_SHIFT), [])
    cache.mkdir(parents=True)
    books = {}
    for tag in recount.LONG_SHIFT:
        books[tag] = json.loads((records / (tag + "All.json")).read_bytes())["byStart"]
        hits = breakout.audit(raw, records, tag)
        recount.write(cache, tag + "-breakout.json", hits)
        film.cache(raw / tag, cache / ("film" + tag), partial=True)
    for label, old, new, _ in shiftstats.SERIES:
        flags = recount.prefix.check(raw / old, raw / new)
        if len(flags) != 82:
            raise ValueError("Missing comparison")
        print(label, sum(int(z["early"]) for z in flags), "early", flush=True)
        recount.table(records, label + ".csv", flags)
        recount.write(records, label + ".json", recount.compare.report(books[old], books[new]))
    recount.write(records, "report.json", shiftstats.build(raw, records))


def build(a):
    studies = [compare(a.records, a.cache, *row) for row in shiftstats.SERIES]
    lessonboard.build(SimpleNamespace(exchange=a.records, cache=a.cache, dest=a.dest), studies)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "cache", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--from-tapes",
        type=Path,
        help="Reconstruct scores, contacts, prefix checks and film caches in two empty paths",
    )
    args = p.parse_args()
    if args.from_tapes:
        prepare(args.from_tapes, args.records, args.cache)
    build(args)
