"""Recompute pair outcomes and the two clocks from the released match tapes.
Needs NumPy. No installed game, downloaded weights or PyTorch required.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np
from phl_brains.ctu import series
from phl_brains.ctu.protocol import timing
from research.teamplay.play import totals
from . import compare, insight, origin, prefix, review


PRESSURE = "5b85bfd3f186873d0f9ffdb66fb846f77a47086617f85c4ee3bd097a9348b1e2"
SHIELD = "caa28e85a3ef48d49692a12c1b3fc3c23d81dcf55f3428f971bcf85a9bc7f29d"
BOTH = "8998d5ca865df048b62da1b3889ec61d8ae3cfd51c08af8b9f17ed42641d4c09"
DRAW = {
    "drawA": ["six", "six"],
    "drawB": ["six", PRESSURE],
    "drawC": [SHIELD, PRESSURE],
    "drawD": [BOTH, BOTH],
}


TRACK = "68c884d425748107ba865490156525003823ebb6a6ea2235854e10c0fdde0cc6"
CALM = "4e78c252e3d123ac3e1127db5cf5e9a52a21140b6e63342bca4a5bcceb2ef9ed"
PARRY = "8e0183fd421cc59669b92f7dddf6d0fcaece2fc9e215bfbdd32b60ccbcd8ea47"
COMBINED = "a443e88f1a96a5a7088293b1f5f1ca8c94b3b121f2d360203221004b060a6cef"
SCREEN = {
    "chaseA": ["six", "six"],
    "chaseB": ["six", PRESSURE],
    "chaseC": ["six", TRACK],
    "chaseD": [CALM, TRACK],
    "chaseE": ["six", PARRY],
    "chaseF": [COMBINED, COMBINED],
}
RESPONSE = "0014a740dba569e7be5d851b0e4ac951be77e9056b9f3e174d9ea418bd35aefd"
LONG = {
    "returnA": [COMBINED, COMBINED],
    "returnB": [RESPONSE, COMBINED],
    "returnC": [COMBINED, RESPONSE],
}
POISED = "a733b0da99cb47b23342a15d9894bbc4dbc79e9437a770cd2e5f435aa971dfe1"
CARRY = "eb49d7456949bc32fa115061c7c440c53f041c805193f727cdf091d54e7c715c"
SWITCH = "f695e369bc73966ca9300f77a51f537dfbff10ed9b1cd2b609b417fb5cfce131"
REMATCH = {
    "roundA": ["six", "six"],
    "roundB": ["six", POISED],
    "roundC": [CARRY, POISED],
    "roundD": [SWITCH, SWITCH],
}
PLAYERS = DRAW | SCREEN | LONG | REMATCH
PAIRS = [
    ("readiness", "roundA", "roundB"),
    ("hands", "roundB", "roundC"),
    ("bothways", "roundA", "roundD"),
    ("carry", "returnA", "returnB"),
    ("deny", "returnA", "returnC"),
    ("first", "chaseA", "chaseB"),
    ("route", "chaseB", "chaseC"),
    ("settled", "chaseC", "chaseD"),
    ("sweep", "chaseC", "chaseE"),
    ("together", "chaseA", "chaseF"),
]


def audit(folder):
    receipt = json.loads((folder / "score.json").read_bytes())
    path = folder / "tape.npz"
    series.audit_tape(path, receipt)
    if receipt["teams"] != [totals(receipt, i) for i in (0, 1)]:
        raise ValueError("Incorrect totals")
    if (
        receipt["mode"] != "1v1-g"
        or receipt["controlled"] != [0, 5]
        or receipt["roles"] != [1, 0, 0, 0, 3] * 2
    ):
        raise ValueError("Wrong positions")
    n = receipt["frames"]
    duration = json.loads((folder / "duel.json").read_bytes())["seconds"] * 30
    if (
        receipt["duration"] != duration
        or not 0 < n <= duration
        or (n < duration and not receipt["goal"])
    ):
        raise ValueError("Wrong duration")
    if receipt["physics"]["ticks"] != sum(timing(i) for i in range(n)):
        raise ValueError("Wrong clock")
    with np.load(path, allow_pickle=False) as f:
        if np.any(f["wrists"][:, [0, 5], 0]):
            raise ValueError("Substep overrides on the skater")
        h = hashlib.sha256()
        for name in ("f", "b", "spin"):
            h.update(np.ascontiguousarray(f[name][0]).tobytes())
        if h.hexdigest() != receipt["initial"]:
            raise ValueError("Initial state differs from tape")
    with np.load(folder / "views.npz", allow_pickle=False) as f:
        if f["obs"].shape != (n, 2, 152) or not all(np.isfinite(x).all() for x in f.values()):
            raise ValueError("Invalid recorded view")


def check_rematch(rows, keys):
    from collections import Counter

    games = set(range(8, 41, 8)) | set(range(41, 49))
    positions = {g: set() for g in games}
    kind = Counter()
    for key in keys:
        m = rows[key]["meta"]
        _, game, tick = m["opening"].split("-")
        number = int(game[1:])
        if game != f"G{number:03d}" or number not in games:
            raise ValueError("Wrong development game")
        positions[number].add(int(tick))
        kind[m["kind"]] += 1
    if kind != {"close": 78, "facing": 82, "trailing": 74} or any(
        len(t) != 9 or np.any(np.diff(sorted(t)) < 285) for t in positions.values()
    ):
        raise ValueError("Wrong rematch mix or clearance")


def check_set(rows, tag):
    """Hold each seat and seed to one fixture, even without a second archive."""
    keys, _ = compare.pairs(rows, rows, tag in DRAW)
    if tag in REMATCH:
        check_rematch(rows, keys)
    elif tag not in DRAW:
        if tag not in (SCREEN | LONG) or len(keys) != (96 if tag in LONG else 240):
            raise ValueError("Unknown schedule")
        groups = {}
        for key in keys:
            m = rows[key]["meta"]
            groups.setdefault(int(m["opening"].split("-")[1][1:]), []).append(m["kind"])
        games = range(41, 49) if tag in LONG else range(49, 59)
        if set(groups) != set(games) or any(
            sum(a == k for a in group) != (4 if tag in LONG else 8)
            for group in groups.values()
            for k in ("trailing", "close", "facing")
        ):
            raise ValueError("Bad screen")
    n, base = (123, 718500) if tag in DRAW else (120, 718400)
    if tag in LONG:
        n, base = 48, 719300
    if tag in REMATCH:
        n, base = 117, 721700
    seen = {}
    for k in keys:
        m = rows[k]["meta"]
        i = m["index"]
        if m["players"] != PLAYERS[tag]:
            raise ValueError("Wrong neural players")
        if not 0 <= i < n or k != f"{i:04d}-" + ("red" if m["carrier"] == 0 else "blue"):
            raise ValueError("Wrong seat")
        if (
            m["seconds"] != (12 if tag in LONG else 6)
            or m["carrier"] not in (0, 5)
            or m["seed"] - base - i * 4 not in (0, 2)
        ):
            raise ValueError("Bad seed")
        seen.setdefault(i, []).append(m)
    if len(seen) != n:
        raise ValueError("Missing play")
    for pair in seen.values():
        if (
            len(pair) != 2
            or {m["carrier"] for m in pair} != {0, 5}
            or len({m["seed"] for m in pair}) != 2
            or len({(m["opening"], m["kind"]) for m in pair}) != 1
        ):
            raise ValueError("Expected both rotations")
    if len({a[0]["opening"] for a in seen.values()}) != n:
        raise ValueError("Repeated play")


def write(root, name, record):
    with (root / name).open("x", encoding="utf8") as f:
        json.dump(record, f, allow_nan=False, indent=2)
        f.write("\n")


def table(root, name, rows):
    with (root / name).open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify_repeats(source, old, new, entries, paired, repeat):
    """A repeat must remove the drift without changing a single scored event.
    Keep the original discrepancy, clock, scores and denominator visible.
    """
    flags = [r for r in paired if r["early"]]
    if flags and repeat is None:
        raise ValueError(f"Physics or seat mismatch in {old} / {new}")
    for row in flags:
        key = row["pair"]
        paths = []
        changed = False
        for name in (old, new):
            extra = repeat / name
            if not (extra / key / "duel.json").is_file():
                paths.append(source / name)
                continue
            audit(extra / key)
            if review.leg(extra / key) != entries[name][key]:
                raise ValueError(f"Repeat changed the result in {name} {key}")
            paths.append(extra)
            changed = True
        if not changed or prefix.check(*paths, only=key)[0]["early"]:
            raise ValueError(f"Unresolved pairing in {key}")
        print("Flagged original", old, new, key, "clean repeat, all event scores unchanged", flush=True)
    return len(flags)


def recount(source, out, sets, checks, repeat=None):
    out.mkdir(exist_ok=False, parents=True)
    entries = {}
    for name in sets:
        if name not in PLAYERS:
            raise ValueError("Unknown series")
        d = source / name
        raw = review.report(d)
        entries[name] = rows = raw["byStart"]
        check_set(rows, name)
        for k in rows:
            audit(d / k)
        write(out, name + "All.json", raw)
        table(out, name + "Origins.csv", origin.collect(d, rows))
        reads = insight.analyze(d, rows)
        if reads:
            write(out, name + "Read.json", reads)
        summary = raw["group"]["all"]
        print(
            name,
            len(rows),
            "defender",
            *[
                k + "=" + str(summary["defender"][k])
                for k in "hold durable direct strip urgent danger gf ga".split()
            ],
            flush=True,
        )
    for label, old, new in checks:
        if old not in entries or new not in entries:
            continue
        if not label.isalnum():
            raise ValueError("Invalid name")
        paired = prefix.check(source / old, source / new, old in DRAW)
        table(out, label + ".csv", paired)
        flags = verify_repeats(source, old, new, entries, paired, repeat)
        result = compare.report(entries[old], entries[new], old in DRAW)
        write(out, label + ".json", result)
        print(
            label,
            len(paired) - flags,
            "of",
            len(paired),
            "matched before first changed command",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sets", nargs="+", default=list(DRAW))
    parser.add_argument("--pair", nargs=3, action="append", metavar=("NAME", "LEFT", "RIGHT"))
    parser.add_argument("--repeat", type=Path, help="Audit a separate repeat for every flagged pair")
    options = parser.parse_args()
    comparisons = options.pair or [
        ("defense", "drawA", "drawB"),
        ("protection", "drawB", "drawC"),
        ("switch", "drawC", "drawD"),
        ("joint", "drawA", "drawD"),
    ]
    if not options.pair:
        comparisons.extend(PAIRS)
    recount(options.source, options.out, options.sets, comparisons, options.repeat)
