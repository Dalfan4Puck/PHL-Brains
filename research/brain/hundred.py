"""The exam of 100 shifts, for brains that come close to the house player: 100 different openings in a fixed order.

    python -m research.brain.hundred FOLDER --brain FILE --way calm --minutes 70      plays (Windows). The same line goes on after a stop
    python -m research.brain.hundred FOLDER                                          the table of what is there
    python -m research.brain.hundred FOLDER OTHER                                    the first brain against the second, shift by shift

Every brain plays exactly these shifts in exactly this order against the plain house player, 30 seconds each. The list is "hundred" of
fixed.py: ten line-ups, ten openings each, every ten shifts hold each line-up once. So it may stop after any number of shifts and the
part that was played is still fair. The old exam, exam.py with its 56 shifts from D01 to D06, stays, so that old runs can be compared.

ONE NUMBER DECIDES: SHOTS ON TARGET FOR MINUS AGAINST, written for 100 shifts. A goal without a counted shot is one too. The range comes
from drawing whole shifts. A brain is better only if the range leaves out 0. Everything else is "not known", also when it looks good.

Why this number, from 406 shifts on tape (issue 15):
  * It saw every difference that we know to be there. With the house player's swings our brain is 23 shots on target better in 100 shifts
    than alone (DUET-1), three times the error of that number after 56 shifts.
  * All shots together see the same after half as many shifts, but a wild shot counts like a good one. They stand beside it.
  * Danger is blind to a brain that cannot shoot. Alone ours had 4.8 to 4.9 and lost 0 to 30 in shots. So it is not in the table.
  * The puck points the wrong way: alone he had it 436 s to 221, with the good swings 331 to 205.
  * Goals come last: 100 shifts see a difference of seven goals, and no two of our players are that far apart.

How small a difference in 100 shifts it sees, in 80 of 100 tries and with 5 false alarms in 100. Our brain alone is 29 behind:

    shifts      one brain against the house player      two brains, each against the house player
        56                      22                                          29
       100                      16                                          21
       200                      12                                          15

Decide how many shifts you play BEFORE you begin. Who looks after every shift and stops when it looks good finds a lie in time.
Do not play these shifts for anything else, do not choose between brains with them and do not look at their films to improve a brain.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from research.brain import exam, fixed
from research.brain import starts as lib
from research.brain.ladder import ahead, drawn

GROUPS = "equal numbers", "more men", "fewer men"


def plan(n=100):
    """The shifts for exam.play: (line-up, id, our side). Shift 101 to 200 are the same openings with the colours changed."""
    d, word = fixed.stored("hundred"), fixed.LISTS["hundred"][2]
    once = [(str(line), f"{word}{line}-G{game:03d}-{tick}", int(side)) for line, game, tick, side in zip(d["line"], d["game"], d["tick"], d["side"])]
    return (once + [(line, start, 1 - side) for line, start, side in once])[:n]


def play(out, brain=None, n=100, *, way="calm", **options):
    """Play the first n shifts, those that are not there yet. Returns how many are there. The options are those of exam.play."""
    return exam.play(out, brain, plan(n), way=way, **options)


def read(folder):
    """The marks of one brain, in the order of the list."""
    there = {(r["start"], r["side"]): r for r in exam.marks(folder)}
    rows = [there[start, side] for _, start, side in plan(200) if (start, side) in there]
    if len({(r["brain"], json.dumps(r["way"], sort_keys=True), r["game"]) for r in rows}) > 1:
        raise SystemExit("Shifts of two brains or two ways lie in this folder. They never mix")
    return rows


def number(values):
    """What decides, for 100 shifts, with its range, the word that the rule allows and how small a difference so many shifts can see."""
    if len(values) < 10:
        return "too few shifts"
    mean, low, high = (100 * v for v in drawn(values))
    word = "BETTER" if low > 0 else "WORSE" if high < 0 else "not known"
    return f"{mean:+.0f} ({low:+.0f} to {high:+.0f}): {word}. {len(values)} shifts can see a difference of {280 * np.std(values, ddof=1) / len(values) ** .5:.0f}"


def group(row):
    red, blue = lib.lineup(row["lineup"])
    return GROUPS[0] if red == blue else GROUPS[1 + row["side"]]


def table(rows):
    """The number that decides, and beside it what does not: goals, shots, puck. Apart for equal numbers, more men and fewer men."""
    if not rows:
        return ["No shift of the hundred is here"]
    out = [f"{len(rows)} shifts of the hundred against the house player" + ("" if rows[0]["game"] else ", IN OUR POND AND NOT IN THE GAME"),
           f"on target for minus against, in 100 shifts: {number([ahead(r) for r in rows])}",
           f"{'':14}{'shifts':>7}{'on target':>11}{'shots':>8}{'goals':>7}{'puck, s/min':>13}"]
    for name in ("all", *GROUPS):
        some = [r for r in rows if name in ("all", group(r))]
        if some:
            total = {k: [sum(r[who][k] for r in some) for who in ("mine", "theirs")] for k in exam.TOTALS}
            minutes = sum(r["frames"] for r in some) / exam.HZ / 60
            puck = "-".join(f"{v / 100 / minutes:.1f}" for v in total["controlTicks"])
            out.append(f"{name:14}{len(some):>7}{'-'.join(map(str, total['targets'])):>11}{'-'.join(map(str, total['shots'])):>8}{'-'.join(map(str, total['gf'])):>7}{puck:>13}")
    return out


def versus(rows, others):
    """The first brain against the second: the difference shift by shift, only where both have played."""
    there = {(r["start"], r["side"]): r for r in others}
    both = [(r, there[r["start"], r["side"]]) for r in rows if (r["start"], r["side"]) in there]
    return f"the first minus the second, from the same {len(both)} shifts, on target for minus against, in 100 shifts: {number([ahead(a) - ahead(b) for a, b in both])}"


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folder", type=Path, help="where the shifts are or shall go")
    p.add_argument("other", type=Path, nargs="?", help="the shifts of another brain, to compare")
    p.add_argument("--brain", type=Path, help="play this file of net.py")
    p.add_argument("--way", choices=exam.WAYS, default="calm")
    p.add_argument("--shifts", type=int, default=100, help="play the first so many, up to 200. Decide it before you begin")
    p.add_argument("--minutes", type=float, help="start no shift after this time. The same line goes on later")
    p.add_argument("--no-game", action="store_true", help="only the wires, see exam.rehearsal")
    a = p.parse_args()
    if a.brain:
        play(a.folder, a.brain, a.shifts, way=a.way, minutes=a.minutes, game=not a.no_game)
    rows = read(a.folder)
    text = table(rows) + ([versus(rows, read(a.other))] if a.other else [])
    print("\n".join(f"SUMMARY {line}" for line in text))


if __name__ == "__main__":
    main()
