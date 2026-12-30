"""The exam of a team made of two learned parts: our brain, and CODEX's Read hands for the man at the puck.

    python -m research.brain.team_exam local/exam-read --brain local/night-2-brain.npz --weights local/response     # 56 shifts in the real game (Windows), about 45 minutes. After a stop the same line goes on
    python -m research.brain.team_exam local/exam-read --table                                                       # what is there, without playing
    python -m research.brain.team_exam --smoke                                                                       # two starts of two seconds in our pond. Only the wires, WITHOUT Read, he needs the game

Nothing is chosen here. The hands were chosen on 50 other starts, by a rule that was written down before anybody had played (hands.py and issue 26,
https://github.com/Dalfan4Puck/PHL-Brains/issues/26#issuecomment-8228613935). Now exactly that team plays the 56 shifts of the exam once: the same
brain, the same weights, the same settings, and the dice that every brain had in its exam. The house player gives no order in our seats.

Read steers one of our men at most, the one who is close to the puck. All others play what our brain says. sheet.npz says for every decision who gave
the order in each of our seats: 0 our brain, 1 Read with a shot under way, 2 Read.

IS IT AS GOOD AS THE BAR (bar.py: a man alone is Link, everybody else the house player)? The rule, fixed before the first shift: the same shifts for
both, ours minus theirs, the limits of hands.py. Ahead or behind in shots on target by .8 * root(n) decides. If that is a draw, the seconds with the
puck decide by 5.5 * root(n). Within both limits they are level. Goals are too few to decide anything.
"""
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import time
import zipfile

import numpy as np

from . import bar, duet, exam, house, tonight
from .apprentice import NIGHT, pond_leg

LEAST = 24                                      # shifts in common with the bar, else there is no word about it
KEY = lambda r: (r["lineup"], r["start"], r["side"])


def rule(weights, brain, game=True):
    """Who plays, as exam.play wants it: a name that stands in every mark, and a function that plays one shift."""
    if game:
        from research.response.duet import rule as read
        name, hands = read(weights, brain)      # checks every file: only the parts that DUET-2 has played
    else:
        from .player import factory
        name, make = f"OUR POND, WITHOUT READ {exam.sha(brain)}", factory(brain, **NIGHT)

        def hands(where, opening, side, seconds, game, seed):
            line = make()
            return pond_leg(where, opening, seconds, *((None, line) if side else (line, None)))

    def leg(where, opening, side, seconds, game=True):
        result = hands(where, opening, side, seconds, game, 0)      # 0 is the seed of every brain in its exam
        with np.load(where / "tape.npz", allow_pickle=False) as t, np.load(where / "house.npz", allow_pickle=False) as h:
            s = house.sheet({k: t[k] for k in ("f", "b", "extra", "commands")}, opening, h["orders"], h["busy"], 0, result["duration"])
        gave = np.asarray(result.get("gave", np.zeros((result["frames"], 4))), "i1")
        if gave.shape != (result["frames"], 4):
            raise ValueError(f"gave has the shape {gave.shape}, not a row of our four seats for each of the {result['frames']} decisions")
        facts = dict(name=name, side=side, start=opening.id, events=result["events"])
        np.savez_compressed(where / "sheet.npz", **s, gave=gave, facts=np.array(json.dumps(facts)))
        return result

    return name, leg


def play(folder, who, shifts, *, seconds=30, minutes=None, game=True):
    """One shift after the other. True when all are there."""
    import torch
    from phl_brains.ctu import cli
    if game:
        cli.numerics()                          # below the loop that learns beside us
    torch.set_num_threads(1)
    begin, longest, wrong, ready = time.monotonic(), 0, 0, 0
    with house.listening() if game else nullcontext():
        for shift in shifts:
            clock, before = time.monotonic(), len(exam.marks(folder / "shifts"))
            if minutes and clock - begin + 1.2 * longest > 60 * minutes:
                duet.say("SUMMARY The time is over. The same line goes on")
                return False
            done = exam.play(folder / "shifts", None, [shift], seconds=seconds, game=game, way=dict(name="NIGHT with Read", **NIGHT), rule=who, say=duet.say)
            took, new = time.monotonic() - clock, len(exam.marks(folder / "shifts")) > before
            longest, wrong, ready = max(longest, took), 0 if done else wrong + 1, ready + new
            if wrong == 3:
                duet.say("SUMMARY THREE SHIFTS IN A ROW WENT WRONG, so I stop here")
                return False
            if new and ready == 1:
                duet.say(f"SUMMARY READY: Read plays the exam here, a shift takes {took:.0f} s")
    return True


def elsewhere(folder, code=None):
    """The exams that lie in the folders beside this one: the brain's own exam without Read, and the bar with the most shifts."""
    alone, bars = {}, {}
    for marks in {p.parent for depth in ("*/*-D*-*.json", "*/*/*-D*-*.json") for p in Path(folder).resolve().parent.glob(depth)}:
        rows = [r for r in exam.marks(marks) if r.get("game")]
        ruled, own = [r for r in rows if bar.is_rule(r)], [r for r in rows if r.get("brain") == code]
        bars, alone = max(bars, {KEY(r): r for r in ruled}, key=len), max(alone, {KEY(r): r for r in own}, key=len)
    return alone, bars


def verdict(mine, bars):
    """Our team against the bar, the rule of the first lines."""
    both = [k for k in mine if k in bars]
    if len(both) < LEAST:
        return f"The bar: only {len(both)} shifts in common, {LEAST} are needed. No word about it"
    net = lambda rows, key, one: sum(one * (rows[k]["mine"][key] - rows[k]["theirs"][key]) for k in both)
    said = []
    for what, key, one, limit in (("shots on target", "targets", 1, .8), ("seconds with the puck", "controlTicks", .01, 5.5)):
        gap, limit = net(mine, key, one) - net(bars, key, one), limit * len(both) ** .5
        said.append(f"{what} {gap:+.1f} (limit {limit:.1f})")
        if abs(gap) >= limit:
            return f"Against the bar in {len(both)} shifts, ours minus its: {', '.join(said)}. OUR TEAM IS {'AHEAD' if gap > 0 else 'BEHIND'}"
    return f"Against the bar in {len(both)} shifts, ours minus its: {', '.join(said)}. LEVEL"


def lines(folder, brain=None):
    """The tables. All lines of one table count the same shifts."""
    mine = {KEY(r): r for r in exam.marks(folder / "shifts")}
    if not mine:
        return ["No shift is there yet"]
    if len({r["brain"] for r in mine.values()}) > 1:
        return ["TWO TEAMS LIE IN THIS FOLDER"]
    from research.response.team import BRAIN
    alone, bars = elsewhere(folder, exam.sha(brain) if brain and Path(brain).exists() else BRAIN)
    team = "our brain with CODEX's Read hands"
    if not all(r["game"] for r in mine.values()):
        team = "our brain, WITHOUT Read"
    out = [f"{len(mine)} of {len(exam.plan())} shifts of the exam" + ("" if all(r["game"] for r in mine.values()) else ", IN OUR POND AND NOT IN THE GAME"),
           f"{'ours to theirs':56}{'shifts':>6}{'goals':>7}{'shots':>8}{'on goal':>8}{'passes':>9}{'puck s/min':>12}{'stuck':>10}", duet.line(team, list(mine.values()))]
    for name, there in (("our brain alone, in its own exam", alone), ("the bar: a man alone is Link, the others the house player", bars)):
        if both := [k for k in mine if k in there]:
            out += [f"The {len(both)} shifts that this one has too:", duet.line(team, [mine[k] for k in both]), duet.line(name, [there[k] for k in both])]
    out.append(verdict(mine, bars))
    gave = []
    for r in mine.values():
        with np.load(folder / "shifts" / r["folder"] / "sheet.npz", allow_pickle=False) as z:
            gave.append((z["gave"], 4 if r["lineup"] == "5v5" else int(r["lineup"][2 * r["side"]])))
    out.append(f"Read gave {sum((g > 0).sum() for g, _ in gave) / sum(len(g) * men for g, men in gave):.1%} of the orders in our seats, the house player none")
    base = [alone[k] for k in mine if k in alone]
    return [*out, "Place by place" + (", and in brackets our brain alone:" if base else ":"), *exam.lines(list(mine.values()), base or None)]


def pack(folder, table):
    """The tables, the marks and 30 states a second of every shift. The tapes stay here, they are ten times as big."""
    target = folder / f"{folder.name}.zip"
    with zipfile.ZipFile(target, "w") as z:
        z.writestr("table.txt", "\n".join(table))
        for mark in sorted((folder / "shifts").glob("*-D*-*.json")):
            z.write(mark, mark.name)
            z.write(folder / "shifts" / exam.read(mark)["folder"] / "sheet.npz", mark.with_suffix(".npz").name)
    return target


def main(argv=None):
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folder", type=Path, nargs="?", help="where the shifts go. Only the small run may leave it out")
    p.add_argument("--brain", type=Path, default=Path("local/night-2-brain.npz"))
    p.add_argument("--weights", type=Path, default=Path("local/response"), help="the folder with the weights of Read, as DUET-2 had it")
    p.add_argument("--limit-minutes", type=float, default=70)
    p.add_argument("--table", action="store_true", help="play nothing")
    p.add_argument("--smoke", action="store_true", help="two starts of two seconds in the pond, without Read")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    if a.smoke:
        from . import net
        with TemporaryDirectory(ignore_cleanup_errors=True) as box:
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), Path(box) / "new-brain.npz")
            return go(Path(box) / "team", Path(box) / "new-brain.npz", None, [("4v1", "D01", 0), ("1v1", "D01", 1)], seconds=2, game=False)
    if a.folder is None:
        p.error("a folder is needed")
    return go(a.folder, a.brain, a.weights, None if a.table else duet.plan(), minutes=a.limit_minutes)


def go(folder, brain, weights, shifts, **how):
    folder.mkdir(parents=True, exist_ok=True)
    held, all_ = tonight.lock(folder), True
    try:
        if shifts:
            all_ = play(folder, rule(weights, brain, how.get("game", True)), shifts, **how)
        table = lines(folder, brain)
        for text in table:
            print(f"SUMMARY {text}", flush=True)
        done = pack(folder, table)
        print(f"SUMMARY send back {done.name} from {done.parent.name} ({done.stat().st_size / 1e6:.1f} MB, SHA-256 {exam.sha(done)})", flush=True)
    finally:
        held.close()
    return 0 if all_ else 1


if __name__ == "__main__":
    raise SystemExit(main())
