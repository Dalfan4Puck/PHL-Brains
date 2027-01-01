"""Summarize the full two-player experiment. Keep both colours and both starting roles together."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from phl_brains.ctu import finish, geometry as g, score

from . import breakout, crossover, lineplay, recount, review

SERIES = (
    ("steadycheck", "longA", "longB", "defender"),
    ("steadycarry", "longA", "longC", "carrier"),
    ("twincheck", "longC", "longD", "defender"),
    ("twincarry", "longB", "longD", "carrier"),
)
EXTRA = (
    "speedSum spells first firstLong later laterLong laterTicks emergencyWin clearOnly "
    "cleanWins heldFullSecond skatingOut shotAfterCheck goalsAfterCheck allowedWins interruptions "
    "targetMargin shotsAgainst targetsAgainst corner placed distant shotGoals speedShots "
    "checksFromBehind exposed escapes pressureMoves wall net stalls nearStall kept sprint "
    "breakaway backhand forehand crowdLoss clearsShort"
).split() + crossover.LATE


def breakdown(clock, slot, hits, shots):
    """Each uninterrupted run, including very short touches. Use one shot at most once."""
    spans = review.bursts(clock == slot)
    first = int(spans[0, 1] - spans[0, 0]) if len(spans) else 0
    held = [h for h in hits if h["held"]]
    short = sum(h["short"] and h["beaten"] and not h["held"] for h in hits)
    reply = []
    for shot in shots:
        end = shot["tick"]
        # Attack off the same win, with at most 150 ms loose on release.
        if any(
            h["start"] <= end < h["start"] + 300
            and h["end"] + 15 >= end
            and not (clock[h["start"] : end + 1] == 5 - slot).any()
            for h in held
        ):
            reply.append(shot)
    return dict(
        spells=len(spans),
        first=first,
        firstLong=int(first >= 50),
        later=max(0, len(spans) - 1),
        laterLong=int((np.diff(spans[1:], axis=1) >= 50).sum()),
        laterTicks=int((clock == slot).sum()) - first,
        checksFromBehind=sum(int(h["beaten"]) for h in hits),
        emergencyWin=sum(int(h["beaten"]) for h in held),
        clearOnly=sum(int(h["clear"]) for h in hits),
        cleanWins=len(held),
        heldFullSecond=sum(int(h["sustained"]) for h in held),
        skatingOut=sum(int(h["breakout"]) for h in held),
        shotAfterCheck=len(reply),
        goalsAfterCheck=sum(int(r["result"] == "goal") for r in reply),
        clearsShort=int(short),
    )


def annotate(path, r):
    with np.load(path / "tape.npz", allow_pickle=False) as f:
        t = f["ticks"]
        frames = [SimpleNamespace(b=u, f=v) for u, v in zip(f["b"], f["f"], strict=True)]
    b, h = score.samples(frames, t)
    own = score.custody(t[:, 4:10], b, h)
    attempts = list(finish.attempts(t, b, h))
    contacts = list(breakout.shift(path, r))
    if len(own) != r["ticks"] or not 0 < len(own) <= 2400:
        raise ValueError("Different clock")
    result = dict(r)
    for role, other in (("carrier", "defender"), ("defender", "carrier")):
        us = r["meta"]["carrier"] ^ (5 * int(role == "defender"))
        team = r[role]
        rivals = r[other]
        mask = own == us
        if team["control"] != int(mask.sum()) or rivals["control"] != team["attackingTime"]:
            raise ValueError("Possession disagrees")
        speed = g.length(g.flat(b[:, us, 11:14]))
        shots = [q for q in attempts if q["actor"] == us]
        if len(shots) != team["shots"] or sum(q["onTarget"] for q in shots) != team["targets"]:
            raise ValueError("Shot count disagrees")
        checks = [z for z in contacts if z["us"] == us]
        if len(checks) != team["disruptions"]:
            raise ValueError("Different check count")
        taken = sum(int(z["held"]) for z in contacts if z["us"] != us)
        face = (h[:, us, 4] > 0) ^ (h[:, us, 5] > 0)
        pulse = face & (h[:, us, 0] > 0.5) & (h[:, us, 1] > 0.003)
        # A crowd loss is an actual interruption ending the recovered hold before a full second.
        # For the incumbent win use its end, not the moment at which the check was made.
        lost = {z["tick"] for z in contacts if z["us"] != us}
        hits = breakdown(own, us, checks, shots)
        result[role] = dict(
            team,
            **hits,
            **crossover.late(r, role),
            speedSum=int(round(1000 * float(speed[mask].astype(float).sum()))),
            allowedWins=taken,
            interruptions=rivals["disruptions"],
            targetMargin=team["targets"] - rivals["targets"],
            shotsAgainst=rivals["shots"],
            targetsAgainst=rivals["targets"],
            corner=sum(int(q["corner"]) for q in shots),
            placed=sum(int(q["placed"]) for q in shots),
            distant=sum(int(q["distant"]) for q in shots),
            shotGoals=sum(int(q["result"] == "goal") for q in shots),
            speedShots=sum(round(1000 * q["speed"]) for q in shots),
            exposed=team["beatenTicks"],
            crowdLoss=sum(
                int(z["end"] in lost and z["end"] - z["start"] < 100) for z in checks if z["held"]
            ),
            backhand=int((pulse & (h[:, us, 4] > 0)).sum()),
            forehand=int((pulse & (h[:, us, 5] > 0)).sum()),
        )
        if hits["emergencyWin"] + hits["clearOnly"] > hits["checksFromBehind"]:
            raise ValueError("Awarded a clearance twice")
    return result


def summary(legs):
    report = lineplay.compare_roles(legs, EXTRA)
    before, after = report["before"], report["after"]
    for row in (before, after):
        if row["first"] + row["laterTicks"] != row["control"]:
            raise ValueError("Incomplete clock")
        row["meanCarrySpeed"] = row["speedSum"] / (row["control"] * 1000) if row["control"] else None
        row["meanReleaseSpeed"] = row["speedShots"] / (row["shots"] * 1000) if row["shots"] else None
    gates = dict(
        advantage=after["margin"] > 0,
        moving=after["moving"] >= before["moving"],
        clean=after["cleanWins"] >= before["cleanWins"],
        smooth=after["flicks"] <= before["flicks"],
        goals=after["goalMargin"] >= before["goalMargin"],
        onTarget=after["targetMargin"] >= before["targetMargin"],
    )
    return dict(report, passed=all(gates.values()), criteria=gates)


def finish_report(books, kept):
    if not kept:
        raise ValueError("No shared fixtures left")
    pairs = {}
    for label, base, candidate, seat in SERIES:
        a, b = crossover.filtered([books[base], books[candidate]], sorted(kept))
        pairs[label] = (a, b, seat)
    out = {k: summary([v]) for k, v in pairs.items()}
    out["againstShooter"] = summary([pairs["steadycheck"], pairs["steadycarry"]])
    out["againstTwoWay"] = summary([pairs["twincheck"], pairs["twincarry"]])
    return out


def build(root, reports):
    books = {}
    for tag in ("longA", "longB", "longC", "longD"):
        raw = json.loads((reports / (tag + "All.json")).read_bytes())["byStart"]
        recount.check_set(raw, tag)
        books[tag] = {}
        for k, r in sorted(raw.items()):
            path = root / tag / k
            if json.loads((path / "duel.json").read_bytes()) != r["meta"]:
                raise ValueError("Different skater or fixture")
            books[tag][k] = annotate(path, r)
        print(tag, len(raw), flush=True)
    keys, _ = crossover.validate(list(books.values()))
    flags = {label: crossover.read_flags(reports, label, books[base]) for label, base, _, _ in SERIES}
    keep = set(keys) - set().union(*flags.values())
    full = finish_report(books, keys)
    clean = finish_report(books, keep) if set(keys) != keep else full
    return dict(full=full, flags=flags, common=clean, rows=books)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("root", "reports", "output"):
        p.add_argument(f, type=Path)
    a = p.parse_args()
    result = build(a.root, a.reports)
    with a.output.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False)
    for k, v in result["full"].items():
        x = v["after"]
        print(k, v["shifts"], x["margin"], x["cleanWins"], x["gf"], x["ga"], v["passed"])
