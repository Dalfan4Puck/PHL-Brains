"""Does changing how a skater defends change the benefit of a carrier's new skill?"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import compare, recount

# Columns: default/default, new defender/default, default/new carrier, both changed.
ARMS = {
    "coverage": (("A", "AI", "P", "AH"), ("coverbase", "evadebase", "insidepress", "coverevade")),
    "recovery": (("A", "AC", "AD", "AG"), ("quiet", "instride", "outpace", "guardstride")),
    "pursuit": ("AGPQ", ("anglecut", "evadebase", "evadepress", "pursuitpress")),
    "anticipation": ("ANPU", ("humancheck", "evadebase", "turnpress", "readturn")),
}
CONTRASTS = {
    "defendSwitch": [-1, 1, 0, 0],
    "defendEvade": [0, 0, -1, 1],
    "carrySwitch": [-1, 0, 1, 0],
    "carryNew": [0, -1, 0, 1],
    "interaction": [1, -1, -1, 1],
}
LATE = ["lateWin", "lateClear", "lateDelay", "lateWonFull", "lateClearFull", "lateShort"]
FIELDS = (
    "margin control attackingTime moving skating pressureMoves pushing strip direct lastResort urgent "
    "danger escape moves flicks shots targets gf ga"
).split() + LATE


def late(row, side):
    """Partition the old broad credit once per shift. Score the next second separately."""
    other = "defender" if side == "carrier" else "carrier"
    events = row["events"]
    late_hits = [v for v in events[side]["hits"] if v["beaten"] and v["safe"]]
    won = any(v["held"] for v in late_hits)
    gone = any(v["separated"] for v in late_hits)
    if (
        int(bool(late_hits)) != row[side]["lastResort"]
        or int(gone) != row[side]["urgent"]
        or won
        and not gone
    ):
        raise ValueError("Cannot reconcile emergency plays")
    full = []
    short = False
    for v in late_hits:
        t = v["tick"]
        if t + 100 > row["ticks"]:
            short = True
            continue
        if any(lo < t + 100 and hi > t for lo, hi in events[other]["control"]):
            continue
        full.append(v)
    full_win = any(v["held"] for v in full)
    full_clear = any(v["separated"] and not v["held"] for v in full)
    return dict(
        zip(
            LATE,
            map(
                int,
                (
                    won,
                    gone and not won,
                    bool(late_hits) and not gone,
                    full_win,
                    full_clear and not full_win,
                    short,
                ),
            ),
            strict=True,
        )
    )


def validate(rows):
    if len(rows) != 4:
        raise ValueError("Need all four series")
    for group in rows[1:]:
        pairs, games = compare.pairs(rows[0], group)
    (a, b), (c, d), (e, f), (g, h) = [r[pairs[0]]["meta"]["players"] for r in rows]
    if not (a == c and e == g and b == f and d == h and a != e and b != d):
        raise ValueError("Each factor must change one player only")
    return pairs, games


def filtered(rows, keys):
    return [{k: r[k] for k in keys} for r in rows]


def outcomes(rows, keys, side):
    def single(r):
        d = {**r[side], **late(r, side)}
        return [d["control"] - d["attackingTime"], *[d[f] for f in FIELDS[1:]]]

    return np.asarray([[single(r[k]) for r in rows] for k in keys], "i")


def paired(rows):
    keys, games = validate(rows)
    # Resample the same source games on all four arms within each replicate.
    unique, group = np.unique(games, return_inverse=True)
    m = len(unique)
    rng = np.random.default_rng(160408)
    w = rng.multinomial(m, np.full(m, 1.0 / m), size=10000)
    size = w @ np.bincount(group)
    membership = (group[None, :] == np.arange(m)[:, None]).astype("f")
    report = dict(starts=len(keys), games=m)
    for side in ("defender", "carrier"):
        values = outcomes(rows, keys, side)
        result = {"totals": dict(zip(FIELDS, values.sum(0).T.tolist(), strict=True))}
        for name, coeff in CONTRASTS.items():
            diff = np.einsum("ijk,j->ik", values, coeff)
            means = w @ (membership @ diff) / size[:, None]
            lo, hi = np.percentile(means, [2.5, 97.5], axis=0)
            result[name] = {
                metric: dict(
                    total=int(d.sum()),
                    mean=float(d.mean()),
                    low=float(lo[i]),
                    high=float(hi[i]),
                    positive=int((d > 0).sum()),
                    negative=int((d < 0).sum()),
                )
                for i, (metric, d) in enumerate(zip(FIELDS, diff.T, strict=True))
            }
        report[side] = result
    return report


def read_flags(folder, label, rows):
    with (folder / (label + ".csv")).open(encoding="utf-8", newline="") as f:
        table = list(csv.DictReader(f))
    if len(table) != len(rows) or {x["pair"] for x in table} != set(rows):
        raise ValueError("Incomplete change log")
    out = []
    for item in table:
        match = rows[item["pair"]]["meta"]
        if (
            item["opening"] != match["opening"]
            or int(item["carrier"]) != match["carrier"]
            or item["early"] not in ("0", "1")
        ):
            raise ValueError("Mismatched prefix")
        if item["early"] == "1":
            out.append(item["pair"])
    return out


def build(folder, mode):
    labels, logs = ARMS[mode]
    rows = []
    for letter in labels:
        name = "exchange" + letter
        entries = json.loads((folder / (name + "All.json")).read_bytes())["byStart"]
        recount.check_set(entries, name)
        rows.append(entries)
    keys, _ = validate(rows)
    flagged = {log: read_flags(folder, log, rows[0]) for log in logs}
    omit = set(k for cases in flagged.values() for k in cases)
    report = dict(arms=labels, flags=flagged, all=paired(rows))
    report["withoutEarly"] = paired(filtered(rows, [k for k in keys if k not in omit]))
    for kind in ("trailing", "facing", "close"):
        report[kind] = paired(filtered(rows, [k for k in keys if rows[0][k]["meta"]["kind"] == kind]))
    if mode == "coverage":
        # These examples led us to change the scope of the turn. Keep both colours and
        # every other start from the same games out of the second summary.
        influenced = {"0046-blue", "0063-blue", "0100-red", "0117-red"}
        sources = {rows[0][k]["meta"]["opening"].split("-")[1] for k in influenced}
        independent = [k for k in keys if rows[0][k]["meta"]["opening"].split("-")[1] not in sources]
        report["informedGames"] = sorted(sources)
        report["knownFour"] = paired(filtered(rows, sorted(influenced)))
        report["otherGames"] = paired(filtered(rows, independent))
        report["otherAligned"] = paired(filtered(rows, [k for k in independent if k not in omit]))
    if mode == "recovery":
        # First sixteen complete starts of AC and AD were available for
        # choosing the example footage. Keep their mirror out as well
        # when checking entirely different source games.
        first = {f"{i:04d}-{'blue' if 9 <= i <= 13 else 'red'}" for i in range(16)}
        film_games = {rows[0][k]["meta"]["opening"].split("-")[1] for k in first}
        report["afterFilm"] = paired(filtered(rows, [k for k in keys if k not in first]))
        independent = [k for k in keys if rows[0][k]["meta"]["opening"].split("-")[1] not in film_games]
        report["otherGames"] = paired(filtered(rows, independent))
        for label in ("all", "withoutEarly", "trailing", "facing", "close", "afterFilm", "otherGames"):
            for seat in ("defender", "carrier"):
                fields = report[label][seat]
                fields["defendStride"] = fields.pop("defendEvade")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--mode", choices=list(ARMS), required=True)
    a = p.parse_args()
    result = build(a.folder, a.mode)
    with a.dest.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    for label in ("all", "withoutEarly", "trailing", "facing", "close"):
        r = result[label]
        order = [
            ("defendStride" if a.mode == "recovery" and c == "defendEvade" else c) for c in CONTRASTS
        ]
        print(
            result["arms"],
            label,
            r["starts"],
            *[r["defender"][contrast]["margin"]["total"] for contrast in order],
        )
