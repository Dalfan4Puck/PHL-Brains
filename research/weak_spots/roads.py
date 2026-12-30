"""Free roads: moments of real shifts in which a man has the puck and nobody stands between him and the net. To learn from, and to measure.

    from research.weak_spots.roads import roads
    deck = roads("3v1")                    finished phl_brains.ctu.openings.Opening objects, ready for the game (research.teamplay.play.leg) or the
                                           practice rink. p.focus is the place of the man with the puck, 0 to 8: our brain belongs on his side
    deck = roads("3v1", split="test")      a quarter of the shifts of each line-up, kept apart from the loop, ids begin with EXAM
    deck = roads("3v1", slow=True)         only those where he hardly moves to the net yet (under 1 m/s). There the first brain failed most

    python -m research.weak_spots.roads brain.npz --minutes 10      the free roads of the test in the practice rink, and the house player from the same ones
    python -m research.weak_spots.roads                             how many openings there are
    python -m research.weak_spots.roads --write --data local        cuts them again out of the 80 shifts of the zero line that do not begin at D01 or D02

"Taken" is the first question of starts.py: two seconds later the puck is six metres closer to the net, and they did not get it. In the game the
first brain of 30 December took 7 of 24 (standing 1 of 12, at speed 2 of 8), the house player 27 of 41 in the same shifts (7 of 15, 16 of 20).
NO CLEAN TEST: corpus.py teaches every brain the shifts from D03 to D06, and all 84 roads are cut from these. In the practice rink the first brain
took 20 of 46 and the house player 11 of 22 of the same ones. That is too few to say that there is no gap, and why it looks smaller than in the game
is not known. The judge is the game: python -m research.weak_spots.run --exam.
Needs NumPy, and for the test PyTorch and the house weights.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import tempfile
import time

import numpy as np

from research.weak_spots import starts

HERE = Path(__file__).resolve().parent
FILE = HERE / "roads.npz"
HALF = 15                                       # so many decisions the road must have been free
PAST, APART = 34, 90                            # pictures of an opening, decisions between two moments of one shift
PUCK = slice(4, 10)
SECONDS = 3                                     # a shift of the test. The answer comes after two
PACES = {"stands": 1, "moves": 4, "is fast": 99}   # m/s to the net at the start, the upper end


def pack(rows):
    """Pictures as differences of whole numbers, which a zip makes small. The unit of each column is its largest value / 32000."""
    unit = np.maximum(np.abs(rows).max(tuple(range(rows.ndim - 1))), 1e-6) / 32000
    whole = np.rint(rows / unit).astype("i2")
    return np.diff(whole, axis=1, prepend=np.zeros_like(whole[:, :1])), unit.astype("f8")


def unpack(steps, unit):
    return (np.cumsum(steps, axis=1, dtype="i2") * unit).astype("f4")


def pace(p):
    """How fast the man with the puck of an opening moves to the net, in m/s."""
    here = p.b[[-4, -1], p.focus][:, [4, 6]]
    way = np.array([0, starts.NET * (1 - 2 * (p.focus // 5))]) - here[1]
    return float((here[1] - here[0]) @ way / np.linalg.norm(way) * 10)


def roads(lineup=None, side=None, split="learn", slow=False):
    """The openings of a line-up ("3v1": red has the extra men, "5v5" full lines), always in the same order. side: 0 or 1, who has the puck."""
    from phl_brains.ctu.openings import Opening
    lineup = "5v5" if lineup == "4v4" else lineup
    with np.load(FILE, allow_pickle=False) as z:
        d = dict(z)
    b, ice, out = unpack(d["people"], d["people_unit"]), unpack(d["ice"], d["ice_unit"]), []
    for j in np.flatnonzero((d["test"] == (split == "test")) & (np.isin(d["lineup"], [lineup]) | (lineup is None))):
        if side is not None and d["focus"][j] // 5 != side:
            continue
        f, line = np.zeros((PAST, 12), "f4"), str(d["lineup"][j])
        f[:, 0], f[:, PUCK] = np.arange(1 - PAST, 1), ice[j]
        b[j, -1], f[-1, PUCK] = d["last"][j], d["puck"][j]          # the picture from which the game goes on is exact
        name = f"{'EXAM-' * (split == 'test')}ROAD-{line}-{d['film'][j]}-{d['sample'][j]}"
        out.append(Opening(name, "road", int(d["focus"][j]), f, b[j].copy(), d["roles"][j].astype("i4"), d["spin"][j].copy(), "5v5" if line == "5v5" else f"{line}-g"))
    return [p for p in out if pace(p) < 1] if slow else out


def cut(folder):
    """Every free road of the zero line, but at most one in three seconds, and none from a shift that begins at an exam start."""
    from research.brain.house import CLEAN
    from research.teamplay import stock
    from research.weak_spots import habits
    seen, out = set(), []
    for lineup in stock.FORMATS:
        for j, leg, tape in stock.shifts(lineup, folder):
            mark = tape["f"][:, 4:7].tobytes()
            if leg["start"] in CLEAN or mark in seen:
                continue
            seen.add(mark)
            shift = habits.taped(tape, leg, 0, lineup)
            for side in (0, 1):
                last = -APART
                for q, k, slot, taken in sorted(starts.moments(shift, side), key=lambda m: m[1]):
                    if q == "go" and taken is not None and k >= PAST - 1 and k - last >= APART:
                        p, last = starts.opening(tape, leg, k, "", "", slot), k
                        out.append(dict(lineup=lineup, film=j, sample=k, taken=taken, focus=slot, roles=p.roles, people=p.b, ice=p.f[:, PUCK], last=p.b[-1],
                                        puck=p.f[-1, PUCK], spin=p.spin))
    return out


def begins(puck, body, flag, roles):
    """T, 2: true at the decision at which red (0) or blue (1) has had a free road for half a second. The arrays of any stretch, puck T,6  body T,10,13
    flag T,10,7  roles 10. The same rule as "go" in starts.py, fast enough for whole games of people. They take 79% of them, the house player 61%."""
    from research.brain.exam import Shift
    s, out = Shift("", "", 0, np.asarray(puck, float), np.asarray(body, float), np.asarray(flag, float), np.asarray(roles), 0), np.zeros((len(puck), 2), bool)
    for side in (0, 1):
        v = starts.View(s, side)
        k = np.flatnonzero(v.we & (v.p[:, 1] > 0) & (v.p[:, 1] < starts.NET) & (v.far >= 12)) if v.ours and v.theirs else []
        if len(k):
            free = np.zeros(v.n, bool)
            free[k] = (starts.off_line(v.p[k], np.broadcast_to(v.net, (len(k), 2)), v.x[k][:, v.theirs]) > 2).all(1)
            for a, b in starts.runs(free):
                if b - a >= HALF:
                    out[a + HALF - 1, side] = True
    return out


def apart(lines, films):
    """A quarter of the shifts of each line-up, by lot, for the test. All roads of one shift stay together."""
    lot = lambda line, j: sha256(f"{line} {j}".encode()).hexdigest()
    chosen = {(line, j) for line in set(lines) for j in sorted({f for l, f in zip(lines, films) if l == line}, key=lambda j: lot(line, j))[::4]}
    return np.array([(line, j) in chosen for line, j in zip(lines, films)])


def write(folder):
    rows = cut(folder)
    d = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    for k in ("people", "ice"):
        d[k], d[f"{k}_unit"] = pack(d[k])
    d["test"] = apart(d["lineup"].tolist(), d["film"].tolist())
    d["roles"], d["focus"], d["film"], d["sample"] = (d[k].astype(t) for k, t in (("roles", "i1"), ("focus", "i1"), ("film", "i2"), ("sample", "i2")))
    np.savez_compressed(FILE, **d)
    print(f"{len(rows)} openings, {FILE.stat().st_size / 1e6:.2f} MB")


def taken(folder, roles, side):
    """The answer of a shift that began at a free road."""
    from research.brain import exam
    with np.load(Path(folder) / "tape.npz", allow_pickle=False) as t:
        tape = {k: t[k] for k in ("f", "b")}
    return starts.verdict("go", starts.View(exam.from_tape(tape, dict(roles=roles, start="", goal=0), side), side), 0)


def test(brain, minutes=None, dice=2, deck=None, leg=None, say=print, **way):
    """Our brain on the side of the man with the puck, the house player against it, and the house player in the same places.
    Returns {(who, how he moves): [taken, asked]}. The house player knows no dice, so he plays each opening once."""
    from research.brain.apprentice import pond_leg
    from research.brain.player import factory
    leg, begin, out = leg or pond_leg, time.time(), {(who, how): [0, 0] for who in ("brain", "house") for how in PACES}
    deck = sorted(deck or roads(split="test"), key=lambda p: sha256(p.id.encode()).hexdigest())        # by lot, so that a short test asks every line-up
    with tempfile.TemporaryDirectory() as folder:
        for n, (p, k) in enumerate((p, k) for k in range(dice) for p in deck):
            if minutes and time.time() - begin > 60 * minutes:
                break
            side, how = p.focus // 5, next(name for name, most in PACES.items() if pace(p) < most)
            said = {}
            for who in ("brain", "house") if k == 0 else ("brain",):
                where, line = Path(folder) / f"{n}-{who}", factory(brain, seed=k, **way)() if who == "brain" else None
                leg(where, p, SECONDS, *((None, line) if side else (line, None)))
                yes = said[who] = taken(where, p.roles, side)
                if yes is not None:
                    out[who, how][0], out[who, how][1] = out[who, how][0] + int(yes), out[who, how][1] + 1
            say(f"{p.id} {how}, dice {k}: " + ", ".join(f"{who} {yes}" for who, yes in said.items()), flush=True)
    for how in PACES:
        say(f"SUMMARY free roads in the practice rink, he {how}: brain {out['brain', how][0]} of {out['brain', how][1]}, "
            f"house player {out['house', how][0]} of {out['house', how][1]} from the same openings")
    return out


def table(say=print):
    with np.load(FILE, allow_pickle=False) as z:
        lines, sides, tests, yes = z["lineup"], z["focus"] // 5, z["test"], z["taken"]
    say(f"{len(lines)} free roads, {tests.sum()} of them for the test. In the recorded shifts {yes.sum()} were taken\n| Line-up | red has the puck | blue | test, red | blue |\n|:--|--:|--:|--:|--:|")
    c = Counter(zip(lines.tolist(), tests.tolist(), sides.tolist()))
    for line in dict.fromkeys(lines.tolist()):
        say(f"| {line} | " + " | ".join(str(c[line, t, s]) for t in (False, True) for s in (0, 1)) + " |")


def main():
    p = ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("brain", nargs="?", type=Path)
    p.add_argument("--minutes", type=float, help="start no new shift after this time")
    p.add_argument("--dice", type=int, default=2, help="how often the brain plays each opening")
    p.add_argument("--all", action="store_true", help="all 84 roads, not only those kept apart")
    p.add_argument("--way", default="calm", help="how it plays, a name in research/brain/exam.py: calm or odd")
    p.add_argument("--write", action="store_true")
    p.add_argument("--data", type=Path, default=Path("local"), help="the folder that holds stock/")
    a = p.parse_args()
    if a.write:
        write(a.data / "stock")
    if a.brain:
        from phl_brains.ctu import cli
        from research.brain.exam import WAYS
        cli.numerics()
        test(a.brain, a.minutes, a.dice, roads() + roads(split="test") if a.all else None, **WAYS[a.way])
        return
    table()


if __name__ == "__main__":
    main()
