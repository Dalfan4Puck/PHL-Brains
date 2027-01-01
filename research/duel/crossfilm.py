"""Show what changes when either skater or both have a new skill, across the complete draw."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from . import crossover, film, recount


# carrier, checker, coaching examples (available only on the full draw)
SKILLS = {
    "anticipation": ("Evade", "Turn forecast"),
    "pursuit": ("Evade", "Pursuit"),
    "coverage": ("Evade", "Inside"),
    "recovery": ("Stride", "Window"),
}
# The four edges of A, B, C, D in crossover.ARMS, in its log order.
EDGES = ((0, 1, False), (0, 2, True), (1, 3, True), (2, 3, False))
COACH = {
    "coverage": [
        ("0051-red", "Blue wins it back and crosses the puck three times"),
        ("0031-red", "It takes two attempts by Blue"),
        ("0075-red", "Red gets room to carry"),
        ("0061-red", "A clean win that Blue gives up"),
        ("0092-red", "Blue recovers in the final second against Switch"),
        ("0002-blue", "Both players work the puck"),
        ("0008-red", "Red scores in the original matchup"),
    ],
    "recovery": [
        ("0005-red", "Blue turns the check into a long carry"),
        ("0017-blue", "Blue skates past the check"),
        ("0029-red", "A late recovery by Blue"),
        ("0003-blue", "Red takes it from Blue"),
        ("0026-blue", "Blue keeps Red off the puck"),
        ("0004-red", "Which carrier can Blue strip?"),
        ("0026-red", "Both players work the puck"),
    ],
    "anticipation": [
        ("0008-blue", "Blue tries to get through"),
        ("0015-blue", "Red chases a second touch"),
        ("0058-red", "Red protects the puck"),
        ("0020-blue", "Blue avoids a clean loss"),
        ("0100-red", "The backcheck misses"),
        ("0002-blue", "Both skaters transfer the puck"),
        ("0051-red", "Blue turns a steal into a carry"),
    ],
}
METRICS = (
    "control",
    "attackingTime",
    "margin",
    "strip",
    "lateWin",
    "lateClear",
    "escape",
    "moves",
    "gf",
    "ga",
)


def log(folder, label, rows):
    early = set(crossover.read_flags(folder, label, rows))
    with (folder / (label + ".csv")).open(encoding="utf8", newline="") as f:
        return {
            v["pair"]: dict(
                early=v["pair"] in early,
                same=bool(int(v["identical"])),
                tick=int(v["earliestPossibleTick"]),
                acted=bool(v["earliestDifferentCommand"]),
            )
            for v in csv.DictReader(f)
        }


def selected_edge(logs, keys):
    return [k for k in keys if all(v[k]["acted"] and not v[k]["early"] for v in logs)]


def check_cache(packs, rows):
    if len(packs) != 4:
        raise ValueError("Need four film caches")
    for collection, results in zip(packs, rows, strict=True):
        if set(collection) != set(results):
            raise ValueError("Incomplete film")
        for key, entry in collection.items():
            if entry["meta"] != results[key]["meta"] or entry["summary"] != film.summarize(results[key]):
                raise ValueError(f"Wrong recording or statistics for {key}")


def payload(rows, logs, mode):
    keys, _ = crossover.validate(rows)
    if len(logs) != 4 or any(set(x) != set(keys) for x in logs):
        raise ValueError("Need four paired logs")
    all_changes = selected_edge(logs, keys)
    t = crossover.paired(rows)
    carrier, checker = SKILLS[mode]
    names = ["Switch|Switch", "Switch|" + checker, carrier + "|Switch", carrier + "|" + checker]
    sets = []
    pairs = []
    for m, (a, b, attacking) in enumerate(EDGES):
        role = "carrier" if attacking else "defender"
        opp = names[a].split("|")[int(attacking)]
        target = carrier if attacking else checker
        label = ("Attack" if attacking else "Defend") + " against " + opp
        pair = t[role]["totals"]
        scores = {k: [pair[k][a], pair[k][b]] for k in METRICS}
        extra = t[role][
            ("carrySwitch" if m == 1 else "carryNew")
            if attacking
            else ("defendSwitch" if m == 0 else "defendEvade")
        ]["margin"]
        sets.append(
            dict(
                role=role,
                opponent=opp,
                target=target,
                counts=scores,
                reading=logs[m],
                flags=sum(z["early"] for z in logs[m].values()),
                interval=[extra["low"], extra["high"]],
            )
        )
        pairs.append((a, b, label))
    moves = {k: v for k, v in COACH.get(mode, []) if k in all_changes}
    if not moves:
        moves = {k: rows[0][k]["meta"]["opening"][4:] for k in all_changes[:6]}
    picks = [dict(key=k, title=v, role="defending", series=3) for k, v in moves.items()]
    return (
        names,
        pairs,
        picks,
        dict(
            sets=sets,
            keys=all_changes,
            carrier=carrier,
            defender=checker,
            total=t["starts"],
            games=t["games"],
        ),
    )


def assemble(a):
    labels, which = crossover.ARMS[a.mode]
    rows = []
    for t in labels:
        kind = "exchange" + t
        v = json.loads((a.records / (kind + "All.json")).read_bytes())["byStart"]
        recount.check_set(v, kind)
        rows.append(v)
    logs = [log(a.records, name, rows[0]) for name in which]
    sets = [a.cache / ("filmexchange" + k) for k in labels]
    check_cache([json.loads((p / "list.json").read_bytes()) for p in sets], rows)
    names, pairs, picks, cross = payload(rows, logs, a.mode)
    film.assemble(
        SimpleNamespace(
            sets=sets,
            labels=names,
            pair=pairs,
            partial=True,
            highlights=None,
            cross=cross,
            clips=picks,
            reel=False,
            title="One rush, four matchups",
            intro="Change one skater at a time. Each comparison keeps the opponent and the opening fixed.",
            note="Recorded CTU simulations with both goalies. Each skater keeps the same brain after a turnover. The figures cover every start, including the plays where the new skill stayed quiet. Featured examples illustrate gains and losses. The two players can disagree about possession.",
            view="hands",
            dest=a.dest,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("records", "cache", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--mode", choices=tuple(SKILLS), default="anticipation")
    assemble(p.parse_args())
