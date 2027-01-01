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
APPROACH = "7965ed395d1a417e825ab23c83a5ffcb6ca28594e58195ba2d8d8fd5a00969cc"
TRACKER = "2b2d8a9beb350c74c2cce958b1bcae77f39d695a469134c09cef634c1c702e53"
OUTLET = "bb8b80eed679e3f4efa42d9c75f2f892b1e5128ce6f1da49e3018a748b72a0f8"
RESCUE = "6c9c0049a251e065fa10106c7990902ee514ce8d36b630c6cd61704ea2a401a7"
ANGLE = {
    "pressE": [CARRY, RESCUE],
    "pressC": [OUTLET, APPROACH],
    "pressA": [CARRY, POISED],
    "pressB": [CARRY, APPROACH],
}
PURSUE = "a8beafe40d304b21abd2ffd66c08328f372575b5d4ff4c2c5dbe2c4ea23a7920"
WRIST = "15104a39fc774945918dfa90848f1e13c9d92174c724a45a83dff07dae16b998"
ANGLECUT = "aa7a565c03967def4f6e7710679c13e89113a3b749355c242a82b8babedcbf10"
SALVAGE = "6509f4d509887263de458292e1c87a66a22f826c8c899205e1226bbb4e1e8b20"
TWOWAY = "d792a15260d39b8ab97632a2eadf5a49f964054e53bdd1baa3a64f68c5e85858"
WRISTPATH = "2280054a484768978887729f25b1e6e7f72af453bc39466cb3ca6aaad802cec3"
DEEPER = "3a2efc8b5803c662d477c68b6a7075b175c661c194330522dc80114dae282c20"
ANTICIPATE = "bf2b3164361f8a68847490675cf6176261b5a4cfe538df6004ee23102e8b8c52"
URGENT = "85d03bc22cdddc32ffac30be05b0fd2d2d3658e45a915cec228678e38e8b4fbb"
EVADE = "97e49a7392955a6196f20dfeb8af47622f8dcc07c38f404254f6b280b59ec21b"
PAIRED = "67b948393d373f3e30553a3f23b0dff97124ec98efaa204bbb7499259acc4d6a"
BOTH_WAYS = "c8d7b17770e3e5328cf81971d52b7d227d7a779d3159c7513be7e3686dffa158"
LINE = "1e48438fd7a4fd429712d958341bae7f62f258209a89548c1778141abb308e5c"
RETURNING = "47931da0c65c04973cf7ca49e76223ed197478f90b2f2471fc6da93a02610e8e"
WINDOW = "9edf3562c57f9b945d1353161df9d2adda4a3a3b18334f2d6af5c2d59e778622"
STRIDE = "f76d09439ed0760218172500edd446799aef053a5ee707e3a5484c8884ae70d7"
ADDRESS = "a06c091fd8e0bdaf6511a1b372fcf09dce8a965c04b4086cba935f65779e4c49"
INSIDE = "261d102bdfdd61cbb758011083c6c3eb2db83fc1ae5d773e64d9253a2170cb25"
SEIZE = "c17b355cfb2b462d1e717d6b8e6f2f43cd3052481c3257daa5a26bc52626c8d2"
BALANCE = "a4b07e3c459b634db292e1631f4a99c47c4561cfa791a2808e20dda98bf230b0"
EXCHANGE = {
    "exchangeAK": [SWITCH, BALANCE],
    "exchangeAL": [BALANCE, SWITCH],
    "exchangeAJ": [EVADE, SEIZE],
    "exchangeAH": [EVADE, INSIDE],
    "exchangeAI": [SWITCH, INSIDE],
    "exchangeAG": [STRIDE, WINDOW],
    "exchangeAF": [SWITCH, ADDRESS],
    "exchangeAE": [SWITCH, STRIDE],
    "exchangeAD": [STRIDE, SWITCH],
    "exchangeAC": [SWITCH, WINDOW],
    "exchangeZ": [SWITCH, RETURNING],
    "exchangeY": [RETURNING, SWITCH],
    "exchangeV": [LINE, SWITCH],
    "exchangeW": [SWITCH, LINE],
    "exchangeU": [EVADE, ANTICIPATE],
    "exchangeT": [EVADE, BOTH_WAYS],
    "exchangeS": [EVADE, PAIRED],
    "exchangeR": [SWITCH, EVADE],
    "exchangeQ": [EVADE, ANGLECUT],
    "exchangeP": [EVADE, SWITCH],
    "exchangeO": [SWITCH, URGENT],
    "exchangeN": [SWITCH, ANTICIPATE],
    "exchangeJ": [SWITCH, DEEPER],
    "exchangeM": [WRISTPATH, SWITCH],
    "exchangeL": [SWITCH, WRISTPATH],
    "exchangeH": [SWITCH, TWOWAY],
    "exchangeK": [SWITCH, SALVAGE],
    "exchangeG": [SWITCH, ANGLECUT],
    "exchangeF": [WRIST, SWITCH],
    "exchangeE": [SWITCH, WRIST],
    "exchangeD": [SWITCH, PURSUE],
    "exchangeA": [SWITCH, SWITCH],
    "exchangeB": [SWITCH, TRACKER],
    "exchangeC": [TRACKER, SWITCH],
}
SAFETY = "2d8a9f372015628c038598ebb73ba24fc5995bcc7baf52d1ce76280cbf587098"
SHOOTING = "a7e10637c60471fd3b81ae79fc8f18e8f5086000bcf41d72c846998f2d826387"
BOTH_ENDS = "f7e203c2a392c5a00e5ce311be762173dfbb8d2c3aaee7b306553ec06717e6a0"
COVER = "7827c7ec3a25c73bf0b2b0923de01ecf7a5499ffa7dfb62968254e47af9e855a"
SLOT = {
    "slotA": [SWITCH, SWITCH],
    "slotB": [SWITCH, SAFETY],
    "slotC": [SHOOTING, SWITCH],
    "slotD": [SHOOTING, SAFETY],
    "slotE": [SWITCH, INSIDE],
    "slotF": [SHOOTING, INSIDE],
    "slotG": [BOTH_ENDS, BOTH_ENDS],
    "slotH": [BOTH_ENDS, COVER],
}
TIGHT = {"tightA": [SWITCH, SWITCH]}
LONG_MANIFEST = "ec20112b4ce2caea4e0a473125f8d445914a04ce1ab4c7086ceba782a2f6d14c"
LONG_SHIFT = {
    "longA": [SHOOTING, SHOOTING],
    "longB": [SHOOTING, BOTH_ENDS],
    "longC": [BOTH_ENDS, SHOOTING],
    "longD": [BOTH_ENDS, BOTH_ENDS],
}
COMPOSURE = "3bb81a799fe5efe0e55d2ab7cc677e33f35d88b169fd63ab246bef94ab71d2c5"
LONG_ALL = LONG_SHIFT | {
    "longE": [SHOOTING, COMPOSURE],
    "longF": [COMPOSURE, SHOOTING],
}
PLAYERS = DRAW | SCREEN | LONG | REMATCH | ANGLE | EXCHANGE | SLOT | TIGHT | LONG_ALL
PAIRS = [
    ("wristcheck", "longB", "longE"),
    ("wristcarry", "longC", "longF"),
    ("plaincheck", "longA", "longE"),
    ("plaincarry", "longA", "longF"),
    ("steadycheck", "longA", "longB"),
    ("steadycarry", "longA", "longC"),
    ("twincheck", "longC", "longD"),
    ("twincarry", "longB", "longD"),
    ("gripreturn", "exchangeW", "exchangeAK"),
    ("gripcarry", "exchangeV", "exchangeAL"),
    ("gripescape", "exchangeP", "exchangeAL"),
    ("griplead", "exchangeA", "exchangeAL"),
    ("gripcheck", "exchangeN", "exchangeAK"),
    ("gripbase", "exchangeA", "exchangeAK"),
    ("seize", "exchangeQ", "exchangeAJ"),
    ("seizebase", "exchangeP", "exchangeAJ"),
    ("coverevade", "exchangeP", "exchangeAH"),
    ("coverbase", "exchangeA", "exchangeAI"),
    ("stopturn", "exchangeU", "exchangeAH"),
    ("stopchase", "exchangeN", "exchangeAI"),
    ("insidepress", "exchangeAI", "exchangeAH"),
    ("guardstride", "exchangeAD", "exchangeAG"),
    ("outpace", "exchangeAC", "exchangeAG"),
    ("pickupstance", "exchangeA", "exchangeAF"),
    ("approachgrip", "exchangeAC", "exchangeAF"),
    ("chaseout", "exchangeA", "exchangeAE"),
    ("instride", "exchangeA", "exchangeAD"),
    ("quiet", "exchangeA", "exchangeAC"),
    ("offcheck", "exchangeA", "exchangeZ"),
    ("fullswing", "exchangeA", "exchangeY"),
    ("lead", "exchangeA", "exchangeV"),
    ("trail", "exchangeA", "exchangeW"),
    ("hurryback", "exchangeP", "exchangeV"),
    ("carryaway", "exchangeN", "exchangeW"),
    ("readturn", "exchangeP", "exchangeU"),
    ("turnpress", "exchangeN", "exchangeU"),
    ("turnchoice", "exchangeQ", "exchangeU"),
    ("pursuitpress", "exchangeP", "exchangeQ"),
    ("covernet", "exchangeQ", "exchangeS"),
    ("carryout", "exchangeS", "exchangeT"),
    ("evadeback", "exchangeA", "exchangeR"),
    ("evadepress", "exchangeG", "exchangeQ"),
    ("evadebase", "exchangeA", "exchangeP"),
    ("slotexit", "slotA", "slotB"),
    ("shooting", "slotA", "slotC"),
    ("shootsafe", "slotB", "slotD"),
    ("defendshot", "slotC", "slotD"),
    ("insidecarry", "slotA", "slotE"),
    ("insidesafety", "slotB", "slotE"),
    ("insidefire", "slotC", "slotF"),
    ("insidelane", "slotD", "slotF"),
    ("insideshoot", "slotE", "slotF"),
    ("netcover", "slotG", "slotH"),
    ("foresight", "exchangeA", "exchangeO"),
    ("humancheck", "exchangeA", "exchangeN"),
    ("pitch", "exchangeA", "exchangeJ"),
    ("phlcarry", "exchangeA", "exchangeM"),
    ("phlhands", "exchangeA", "exchangeL"),
    ("opposed", "exchangeB", "exchangeH"),
    ("recover", "exchangeA", "exchangeK"),
    ("linevalue", "exchangeG", "exchangeK"),
    ("anglecut", "exchangeA", "exchangeG"),
    ("protect", "exchangeC", "exchangeF"),
    ("wrist", "exchangeB", "exchangeE"),
    ("pursue", "exchangeB", "exchangeD"),
    ("emergency", "pressA", "pressE"),
    ("counter", "pressB", "pressC"),
    ("react", "exchangeA", "exchangeB"),
    ("read", "exchangeA", "exchangeC"),
    ("approach", "pressA", "pressB"),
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


def check_positions(rows, keys, games, per_game, mix):
    from collections import Counter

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
    if kind != mix or any(
        len(t) != per_game or np.any(np.diff(sorted(t)) < 285) for t in positions.values()
    ):
        raise ValueError("Wrong position mix or clearance")


def check_schedule(rows, expected):
    """Bind the game, source frame, seat, seed and situation of every start."""
    fields = ("seed", "carrier", "opening", "kind")
    manifest = sorted(tuple(r["meta"][k] for k in fields) for r in rows.values())
    enc = json.dumps(manifest, separators=(",", ":")).encode("ascii")
    if hashlib.sha256(enc).hexdigest() != expected:
        raise ValueError("Wrong fixture list")


def check_set(rows, tag):
    """Hold each seat and seed to one fixture, even without a second archive."""
    keys, _ = compare.pairs(rows, rows, tag in DRAW)
    if tag in ANGLE:
        check_positions(
            rows,
            keys,
            set(range(8, 41, 8)) | set(range(41, 59)),
            6,
            {"close": 90, "facing": 118, "trailing": 68},
        )
        check_schedule(rows, "f6ef61d0e627ccc809508a7050adbed36b6b3a1c428e1454a4849ccbe26bab17")
    elif tag in EXCHANGE:
        check_positions(
            rows,
            keys,
            set(range(59, 85)) | set(range(90, 105)),
            3,
            {"trailing": 82, "facing": 82, "close": 82},
        )
        check_schedule(rows, "583a57e05ddfc415d1803e9fa7d3fe54d01296b81dc0d47f2aeef966b79d4297")
    elif tag in SLOT:
        check_schedule(rows, "d17aab24bc528bb28890c58d87b4199083912f293f2a843cd88c8d3c7e0ecf6e")
    elif tag in LONG_ALL:
        check_positions(
            rows,
            keys,
            set(range(59, 85)) | set(range(90, 105)),
            1,
            {"close": 28, "facing": 26, "trailing": 28},
        )
        check_schedule(rows, LONG_MANIFEST)
    elif tag in TIGHT:
        check_schedule(rows, "fe2eea11387d2deea25478d4a585e939873f705e55fe5e8314b2ad64a66bdccb")
    elif tag in REMATCH:
        check_positions(
            rows,
            keys,
            set(range(8, 41, 8)) | set(range(41, 49)),
            9,
            {"close": 78, "facing": 82, "trailing": 74},
        )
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
    if tag in ANGLE:
        n, base = 138, 774400
    if tag in EXCHANGE:
        n, base = 123, 784500
    if tag in SLOT:
        n, base = 76, 774400
    if tag in TIGHT:
        n, base = 183, 774400
    if tag in LONG_ALL:
        n, base = 41, 784500
    duration = 24 if tag in LONG_ALL else 12 if tag in LONG else 9 if tag in EXCHANGE else 6
    seen = {}
    for k in keys:
        m = rows[k]["meta"]
        i = m["index"]
        if m["players"] != PLAYERS[tag]:
            raise ValueError("Wrong neural players")
        if not 0 <= i < n or k != f"{i:04d}-" + ("red" if m["carrier"] == 0 else "blue"):
            raise ValueError("Wrong seat")
        if (
            m["seconds"] != duration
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
    pair = parser.add_mutually_exclusive_group()
    pair.add_argument("--pair", nargs=3, action="append", metavar=("NAME", "LEFT", "RIGHT"))
    pair.add_argument(
        "--records-only",
        action="store_true",
        help="Validate each set and write records only. Use sensitivity to inspect pairs with divergent physics.",
    )
    parser.add_argument("--repeat", type=Path, help="Audit a separate repeat for every flagged pair")
    options = parser.parse_args()
    comparisons = options.pair or [
        ("defense", "drawA", "drawB"),
        ("protection", "drawB", "drawC"),
        ("switch", "drawC", "drawD"),
        ("joint", "drawA", "drawD"),
    ]
    if options.records_only:
        if options.repeat:
            parser.error("--repeat needs a comparison")
        comparisons = []
    elif not options.pair:
        comparisons.extend(PAIRS)
    recount(options.source, options.out, options.sets, comparisons, options.repeat)
