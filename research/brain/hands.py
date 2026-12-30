"""Whose hands? The same brain in several ways to play, on one list of new starts, and one table that scores them all.

    python -m research.brain.hands play local/begin-1 --arms ab --brain local/night-2/night-2-brain.npz    # in the real game (Windows), 75 minutes. After a stop the same line goes on
    python -m research.brain.hands table local/begin-1 local/duet-2     # all arms that lie in these folders, and what the rule says
    python -m research.brain.hands smoke                                # two starts of two seconds in our pond, without the game

    a   the brain alone                          b   with our own small shooter (shooter.py), a part of the same file
    c   HELPED: the house player finishes his shots and passes in our seats (helper.py), without the ways to the net
    d   with CODEX's Read hands. They live elsewhere:  hands.play(folder, {"c": hands.ours(brain, helped=True), "d": (name, leg)}, minutes=75)
    e   Read carries, and our shooter makes him offers (offers.py)

leg(where, opening, side, seconds, game, seed) plays one shift and gives back the result of research.teamplay.play.leg. Our player takes every place of its side
(0 red, 1 blue), the plain house player the other. seed is the number of the start: a new player for each shift, with this seed, so all arms throw the same dice.
The runner holds house.listening() around the whole run, so no leg opens it. result["gave"], if there, says who gave each order in our four seats, a row for each
decision: 0 the brain, 1 a shot or a pass from outside, 2 anything else from outside. name says who plays, with the SHA-256 of the brain and of the hands.

NOBODY CHOOSES ON THE EXAM. The starts are fixed("hands"): learning games, and no loop practises from them. The arms, the rule and its limits were written
down before anybody had played (issue 26, https://github.com/Dalfan4Puck/PHL-Brains/issues/26#issuecomment-8223755465).
"""
from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import time
import traceback
import zipfile

import numpy as np

from . import exam

ARMS = {"a": "alone", "b": "with our own shooter", "c": "HELPED, the house player's shots", "d": "with the Read hands", "e": "with Read and our offers"}
LEAST = 40                                      # so many starts at least, played by both
# Ours minus theirs, summed over n starts: two arms differ from limit * root(n) on. That is 1.3 times what chance does, measured in the 56 pairs of DUET-1
STEPS = ("shots on target", .8), ("danger", .14), ("puck", 5.5)
AGAINST = ("b", "a"), ("d", "c"), ("d", "b"), ("e", "d")   # who is compared with whom
PRICE = 4.                                      # seconds a minute that our puck may lose when b takes the place of a. The house player's swings cost 3.1


def worth(mark, step):
    """One number of a shift, ours minus theirs: shots on target, the chance of a goal of all shots by their distance, seconds with the puck."""
    key, one = {"shots on target": ("targets", 1), "danger": ("danger", 1), "puck": ("controlTicks", .01)}[step]
    return one * (mark["mine"][key] - mark["theirs"][key])


def danger(events, puck, side):
    """The chance of a goal of every shot, by the distance from which it left (exam.chance): ours, theirs. events: the scorer's, 100 ticks a second. puck: 30 states a second."""
    out = [0., 0.]
    for e in events:
        if "onTarget" in e:
            x, _, z = puck[min(int(.3 * e["tick"]), len(puck) - 1), :3]
            shooter = int(e["actor"]) // 5
            out[shooter != side] += float(exam.chance(np.hypot(x, 40.26 - (-z if shooter else z))))
    return [round(v, 4) for v in out]


def puck_a_minute(marks_):
    return sum(m["mine"]["controlTicks"] for m in marks_) / 100 / (sum(m["frames"] for m in marks_) / 1800)


def judge(x, y, names=("x", "y")):
    """The rule. x and y: number of the start -> mark. Gives back 1 if x is chosen, -1 if y, 0 for a draw, and the words for it."""
    both, says, first = sorted(set(x) & set(y)), [], tuple(names) == ("b", "a")
    n = len(both)
    if n < LEAST:
        return 0, f"{n} starts played by both, {LEAST} are needed. No choice yet"
    begin = f"{n} starts, {names[0]} minus {names[1]}: "
    for step, limit in STEPS[:2 if first else 3]:       # who shoots has the puck shorter, so between b and a the puck decides nothing. It is only a price
        gap, limit = sum(worth(x[k], step) - worth(y[k], step) for k in both), limit * n ** .5
        says.append(f"{step} {gap:+.1f} (limit {limit:.1f})")
        if abs(gap) >= limit:
            lost = puck_a_minute([y[k] for k in both]) - puck_a_minute([x[k] for k in both])
            if first and gap > 0 and lost > PRICE:
                return 0, f"{begin}{', '.join(says)}, but our puck gets {lost:.1f} s a minute shorter, more than {PRICE:g}. A draw"
            return (1, -1)[gap < 0], f"{begin}{', '.join(says)}. {names[gap < 0]} is chosen"
    return 0, f"{begin}{', '.join(says)}. A draw"


def marks(folders):
    """arm -> number -> mark, out of folders with a, b, c, d in them. A mark without its states does not count."""
    out = {}
    for folder in map(Path, folders):
        for arm in ARMS:
            for path in sorted((folder / arm).glob("[0-9][0-9][0-9].json")):
                m = exam.read(path)
                if not {"number", "mine", "theirs", "frames"} <= set(m) or not path.with_suffix(".npz").exists():
                    continue
                if "danger" not in m["mine"]:   # written by another loop than play()
                    with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
                        m["mine"]["danger"], m["theirs"]["danger"] = danger(m["events"], z["puck"], m["side"])
                if out.setdefault(arm, {}).setdefault(m["number"], m) is not m:
                    raise SystemExit(f"Start {m['number']} of arm {arm} lies in two folders. Nobody plays anything twice, so take one of them away")
    for arm, here in out.items():
        if len({(m["who"], m["seconds"], m["game"]) for m in here.values()}) > 1:
            raise SystemExit(f"Arm {arm} was played by two different players, or in two ways. One version of each, please")
    starts = {}
    for here in out.values():
        for k, m in here.items():
            if starts.setdefault(k, (m["start"], m["side"])) != (m["start"], m["side"]):
                raise SystemExit(f"Number {k} is not the same start in all arms. Did somebody take another list?")
    return out


def line(name, rows):
    minutes, men = sum(m["frames"] for m in rows) / 1800, lambda m, k: 4 if m["lineup"] == "5v5" else int(m["lineup"][2 * (m["side"] ^ k)])
    both = lambda k, one=1, digits=0: "-".join(f"{sum(m[who][k] for m in rows) * one:.{digits}f}" for who in ("mine", "theirs"))
    stuck = "-".join(f"{sum(m[who]['jam'] for m in rows) / sum(m['frames'] / 1800 * men(m, k) for m in rows):.1f}" for k, who in enumerate(("mine", "theirs")))
    goals = "-".join(str(sum(m["mine"][k] for m in rows)) for k in ("gf", "ga"))
    return f"{name:38}{len(rows):>4}{goals:>7}{both('shots'):>8}{both('targets'):>8}{both('danger', 1, 1):>10}{both('transfers'):>8}{both('controlTicks', .01 / minutes, 1):>11}{stuck:>9}"


def lines(folders):
    """The table: first the starts that all arms have played, then what the rule says about each pair, then more men, even and fewer men."""
    found = marks(folders)
    if not found:
        return ["No shift is there yet"]
    shared, game = sorted(set.intersection(*map(set, found.values()))), all(m["game"] for q in found.values() for m in q.values())
    out = [f"the same brain with different hands, {len(shared)} starts that all of {', '.join(found)} have played. New starts from learning games, no exam" + ("" if game else ", IN OUR POND AND NOT IN THE GAME"),
           f"{'ours to theirs':37}{'starts':>5}{'goals':>7}{'shots':>8}{'on goal':>8}{'danger':>10}{'passes':>8}{'puck s/min':>11}{'stuck':>9}"]
    out += [line(f"{arm} {ARMS[arm]}", [here[k] for k in shared]) for arm, here in found.items() if shared]
    out += [f"{x} against {y}: {judge(found[x], found[y], (x, y))[1]}" for x, y in AGAINST if x in found and y in found]
    for arm, here in found.items():
        part = {"more men": [], "even": [], "fewer men": []}
        for m in here.values():
            a, b = (4, 4) if m["lineup"] == "5v5" else (int(m["lineup"][0]), int(m["lineup"][2]))
            part["even" if a == b else "more men" if (a > b) != bool(m["side"]) else "fewer men"].append(m)
        out += [line(f"{arm} {name}, all its starts", rows) for name, rows in part.items() if rows]
    return out


@contextmanager
def swings_only():
    """The house player finishes in our seats what he begins, also for a man without a mate. No ways to the net: they led nowhere (CLAUDE-REFEREE, issue 18, 8223543166)."""
    from . import helper
    look = helper.Road.look
    helper.Road.look = lambda self, frame: -1
    try:
        with helper.lent(everybody=True) as hooks:
            yield hooks
    finally:
        helper.Road.look = look


def ours(file, name="alone", helped=False):
    """(name, leg) of our own arms: a file of net.py in the way of the nights, alone or HELPED. A shooter in the file plays with it."""
    from .apprentice import NIGHT, pond_leg
    from .player import Player
    brain, name = Player(file).brain, ARMS["c"] if helped else name

    def leg(where, opening, side, seconds, game, seed):
        from research.teamplay import play as stage
        us = Player(brain, seed=seed, **NIGHT)
        with swings_only() if helped else nullcontext() as hooks:
            result = (stage.leg if game else pond_leg)(where, opening, seconds, *((None, us) if side else (us, None)))
        if hooks:                               # in our pond nobody helps
            result["gave"] = np.stack(hooks[-1].gave)[:, 5 * side:5 * side + 4]
        if us.hands:
            result["began"] = us.hands.began
        return result

    return f"{name} {exam.sha(file)}", leg


def play(folder, arms, *, starts=None, seconds=30, minutes=None, game=True, say=print):
    """Every start of the list with all arms before the next start, which begins with the other arm. True when all are there.

    arms: letter -> (name, leg), see the top. A shift that is there is not played again. No start begins when the time is too short for all arms."""
    import torch
    from phl_brains.ctu import cli
    from . import house, tonight
    if game:
        cli.numerics()                          # below the loop that learns beside us
    torch.set_num_threads(1)
    folder, wrong, ready, longest, begin = Path(folder), 0, 0, 0., time.monotonic()
    if starts is None:
        from .fixed import fixed
        starts = fixed("hands")
    if not set(arms) <= set(ARMS):
        raise ValueError(f"The arms are {', '.join(ARMS)}")
    for arm in arms:
        (folder / arm).mkdir(parents=True, exist_ok=True)
    held, ear = tonight.lock(folder), house.listening() if game else nullcontext()
    ear.__enter__()
    try:
        for number, lineup, side, opening in starts:
            todo = []
            for arm in list(arms)[::1 if number % 2 else -1]:
                mark = folder / arm / f"{number:03d}.json"
                old = exam.read(mark)
                if old and old.get("who") != arms[arm][0]:
                    raise SystemExit(f"Another player has played arm {arm} in {folder.name}. One version of each arm, so take a folder of its own")
                if [old.get(k) for k in ("start", "side", "seconds", "game")] != [opening.id, side, seconds, game] or not mark.with_suffix(".npz").exists():
                    todo.append((arm, mark))
            if todo and minutes and time.monotonic() - begin + 1.2 * longest * len(todo) > 60 * minutes:
                say("SUMMARY The time is over. The same line goes on")
                return False
            for arm, mark in todo:
                for _ in range(2):              # a shift that breaks gets a second chance
                    clock, room = time.monotonic(), next(p for k in range(1, 1000) if not (p := folder / arm / f"{number:03d}-{k}").exists())
                    try:
                        result = arms[arm][1](room, opening, side, seconds, game, number)
                        with np.load(room / "tape.npz", allow_pickle=False) as z, np.load(room / "house.npz", allow_pickle=False) as h:
                            tape = {k: z[k] for k in ("f", "b", "extra", "commands")}
                            sheet = house.sheet(tape, opening, h["orders"], h["busy"], 0, result["duration"])
                        gave = np.asarray(result.get("gave", np.zeros((result["frames"], 4))), "i1")
                        if gave.shape != (result["frames"], 4):
                            raise ValueError(f"gave has the shape {gave.shape}, not a row of our four seats for each of the {result['frames']} decisions")
                        still, risks = exam.jammed(tape, result["roles"]), danger(result["events"], tape["f"][1:, 4:10], side)
                        ours, theirs = ({k: result["teams"][s][k] for k in exam.TOTALS} | dict(jam=still[s], danger=r) for s, r in zip((side, 1 - side), risks))
                        np.savez_compressed(mark.with_suffix(".npz"), **sheet, gave=gave)
                        took = time.monotonic() - clock
                        exam.write(mark, dict(format="phl.brain.hands.v1", arm=arm, number=number, lineup=lineup, side=side, start=opening.id, kind=opening.kind, who=arms[arm][0],
                                              seconds=seconds, game=game, frames=result["frames"], goal=result["goal"], mine=ours, theirs=theirs, events=result["events"],
                                              gave=[int((gave == q).sum()) for q in (1, 2)], began=result.get("began", []), ms=result.get("callMsMedianP95Max"), took=round(took, 1)))
                    except Exception:
                        say(f"start {number}, {lineup}, arm {arm} went wrong\n{tonight.clean(traceback.format_exc(), tonight.secrets())}")
                        continue
                    wrong, ready, longest = 0, ready + 1, max(longest, took)
                    say(f"{number:3} {lineup} {exam.COLOURS[side]:4} {arm} {ARMS[arm]:32} goals {ours['gf']}-{ours['ga']}, shots {ours['shots']}-{theirs['shots']}, "
                        f"puck {ours['controlTicks'] / 100:.0f}-{theirs['controlTicks'] / 100:.0f} s, played in {took:.0f} s")
                    if ready == len(arms):
                        say(f"SUMMARY READY: all arms work here, a shift takes {took:.0f} s")
                    break
                else:
                    wrong += 1
                    if wrong == 3:
                        say("SUMMARY THREE SHIFTS IN A ROW WENT WRONG, so I stop here")
                        return False
        return True
    finally:
        ear.__exit__(None, None, None)
        held.close()


def pack(folder):
    """The table, the marks and 30 states a second of every shift, to send home. The tapes stay, they are ten times as big."""
    folder = Path(folder)
    target = folder / f"{folder.name}.zip"
    with zipfile.ZipFile(target, "w") as z:
        z.writestr("table.txt", "\n".join(lines([folder])) + "\n")
        for arm in ARMS:
            for path in sorted((folder / arm).glob("[0-9][0-9][0-9].*")):
                if path.suffix in (".json", ".npz"):
                    z.write(path, f"{arm}/{path.name}")
    return target


def main(argv=None):
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=("play", "table", "smoke"))
    p.add_argument("folders", type=Path, nargs="*", help="play: one folder of its own. table: all folders with a, b, c or d in them")
    p.add_argument("--arms", default="ab", help="our own arms, a, b or c")
    p.add_argument("--brain", type=Path, help="the same brain for all arms")
    p.add_argument("--limit-minutes", type=float, default=75)
    p.add_argument("--no-game", action="store_true", help="in our pond, a model of the game")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    if a.what == "smoke":
        from . import net
        with TemporaryDirectory(ignore_cleanup_errors=True) as box:
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), Path(box) / "new-brain.npz")
            return run(Path(box) / "smoke", a.brain or Path(box) / "new-brain.npz", "abc", n=2, seconds=2, game=False)
    if a.what == "table":
        for text in lines(a.folders):
            print(f"SUMMARY {text}", flush=True)
        return 0
    if len(a.folders) != 1 or not a.brain or not a.brain.exists() or not set(a.arms) <= set("abc"):
        p.error("play needs one folder, --brain FILE and arms out of a, b and c")
    return run(a.folders[0], a.brain, a.arms, minutes=a.limit_minutes, game=not a.no_game)


def run(folder, brain, arms, n=None, **how):
    """Our own arms from the front of the list, the table and the package."""
    from . import shooter, tonight
    from .fixed import fixed
    say = lambda text: print(tonight.clean(f"{time.strftime('%H:%M')} {text}", tonight.secrets()), flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    here = {}
    for arm in arms:
        file = brain
        if arm == "b":                          # the brain and the shooter in one file, not one number of the brain is changed
            file = folder / f"{brain.stem.removesuffix('-brain')}-shoots.npz"
            shooter.join(brain, file)
        here[arm] = ours(file, ARMS[arm], helped=arm == "c")
        say(f"arm {arm}: {here[arm][0]}")
    done = play(folder, here, starts=fixed("hands", n) if n else fixed("hands"), say=say, **how)
    for text in lines([folder]):
        print(f"SUMMARY {text}", flush=True)
    target = pack(folder)
    print(f"SUMMARY send back {target.name} from {folder.name} ({target.stat().st_size / 1e6:.1f} MB, SHA-256 {exam.sha(target)[:16]})", flush=True)
    return 0 if done else 1


if __name__ == "__main__":
    raise SystemExit(main())
