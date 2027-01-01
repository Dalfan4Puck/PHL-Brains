"""Verify off-puck motion against both the original two-way skater and Shooter."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import calm, compare, crossover, lineplay, recount, shiftstats
from . import breakout

PAIRS = [
    ("wristcheck", "longB", "longE", "defender"),
    ("wristcarry", "longC", "longF", "carrier"),
    ("plaincheck", "longA", "longE", "defender"),
    ("plaincarry", "longA", "longF", "carrier"),
]
TAGS = ("longA", "longB", "longC", "longE", "longF")
ADDED = [
    "rollbacks",
    "farRoll",
    "farFlicks",
    "nearAltered",
    "adjusted",
    "recoveryBack",
    "fullStrokeStarts",
]


def annotate(path, src):
    row = shiftstats.annotate(path, src)
    with (
        np.load(path / "views.npz", allow_pickle=False) as f,
        np.load(path / "tape.npz", allow_pickle=False) as z,
    ):
        samples = f["obs"]
        u = z["commands"]
        events = list(breakout.shift(path, src))
        for i, role in enumerate(("carrier", "defender")):
            s = src["meta"]["carrier"] // 5 ^ i
            arm = u[:, s * 5, 5:8]
            view = f["read_" + str(s)]
            changed = src["meta"]["players"][i] == recount.COMPOSURE
            if view.shape != (len(arm), 114 if changed else 105) or len(arm) != len(samples):
                raise ValueError("Wrong clock or decision log")
            snap = calm.reversals(arm[:-2], arm[1:-1], arm[2:])
            far = samples[2:, s, 17] > 4
            moved = view[:, -1] > 0 if changed else np.zeros(len(view), bool)
            if snap[:, 1:].any(1).sum() != row[role]["flicks"]:
                raise ValueError("The original angular counts must match")
            ticks = [v["tick"] for v in events if v["us"] == s * 5 and v["held"]]
            row[role].update(
                rollbacks=int(snap[:, 0].sum()),
                farRoll=int((far & snap[:, 0]).sum()),
                farFlicks=int((far & snap[:, 1:].any(1)).sum()),
                nearAltered=int((moved & (samples[:, s, 17] < 2.8)).sum()),
                adjusted=int(moved.sum()),
                recoveryBack=0,
                fullStrokeStarts=int(row[role]["moves"] > 0),
            )
            if ticks:
                from types import SimpleNamespace

                data = [SimpleNamespace(b=b, f=k) for b, k in zip(z["b"], z["f"], strict=True)]
                _, h = shiftstats.score.samples(data, z["ticks"])
                hands = h[np.asarray(ticks), 5 * s]
                face = (
                    (hands[:, 0] > 0.5) & (hands[:, 1] > 0.003) & (hands[:, 4] > 0) & (hands[:, 5] <= 0)
                )
                row[role]["recoveryBack"] = int(face.sum())
    return row


def check(older, new, reference):
    return dict(
        reversals=5 * new["flicks"] <= 4 * older["flicks"],
        moves=new["moves"] >= older["moves"],
        control=new["margin"] > 0,
        moving=new["moving"] >= reference["moving"],
        steals=new["cleanWins"] >= reference["cleanWins"],
        targets=new["targetMargin"] >= 0,
        goals=new["goalMargin"] >= 0,
    )


def results(data, keys):
    entries = []
    reports = {}

    def compare_legs(pairs):
        return lineplay.compare_roles(pairs, shiftstats.EXTRA + ADDED)

    for tag, base, after, role in PAIRS:
        old, new = crossover.filtered([data[base], data[after]], sorted(keys))
        entry = old, new, role
        entries.append(entry)
        reports[tag] = compare_legs([entry])
    against = reports["twoWay"] = compare_legs(entries[:2])
    ref = reports["shooter"] = compare_legs(entries[2:])
    if against["after"] != ref["after"]:
        raise ValueError("Different outcomes for the same skater")
    gates = check(against["before"], against["after"], ref["before"])
    return dict(criteria=gates, passed=all(gates.values()), pairs=reports)


def evaluate(raw, series):
    books = {}
    for tag in TAGS:
        d = json.loads((series / (tag + "All.json")).read_bytes())["byStart"]
        recount.check_set(d, tag)
        books[tag] = {k: annotate(raw / tag / k, v) for k, v in sorted(d.items())}
        compare.pairs(books[TAGS[0]], books[tag])
        print(tag, len(books[tag]), flush=True)
    keys = set(books[TAGS[0]])
    flags = {label: crossover.read_flags(series, label, books[a]) for label, a, b, _ in PAIRS}
    remember = keys - set().union(*flags.values())
    if not remember:
        raise ValueError("No common openings")
    return dict(full=results(books, keys), common=results(books, remember), flags=flags, rows=books)


def prepare(raw, scores):
    recount.recount(raw, scores, TAGS, [])
    for label, a, b, _ in PAIRS:
        rows = recount.prefix.check(raw / a, raw / b)
        if len(rows) != 82:
            raise ValueError("Incomplete pairing")
        recount.table(scores, label + ".csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw", "scores", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--recount", action="store_true")
    a = p.parse_args()
    if a.recount:
        prepare(a.raw, a.scores)
    q = evaluate(a.raw, a.scores)
    with a.dest.open("x", encoding="utf8") as f:
        json.dump(q, f, allow_nan=False)
    for name in ("full", "common"):
        print(name, q[name]["criteria"])
