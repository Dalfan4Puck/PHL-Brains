"""Our brain in every place of its side, and the house player finishes there what he would begin: every shot, every pass, every way to the net.

    python -m research.brain.duet local/duet-1 --night local/night            # 112 shifts in the real game (Windows), a good hour. After a stop the same line goes on
    python -m research.brain.duet local/duet-1 --night local/night --table    # what is there, without playing
    python -m research.brain.duet --smoke                                     # two starts of two seconds in our pond, without the game

THIS IS NEVER THE BRAIN'S OWN RESULT. His exam (apprentice.py) is played without help and stays so. Here every file and every line of a helped
shift says WITH HELP. The question is another one: run 2's brain has the puck twice as long as the house player and never shoots. What does a team
do that has both, his way to the puck and the teacher's shots (helper.py)?

The 56 shifts of the exam (exam.py), each of them twice with the same dice: WITH HELP and alone. Both play in the way of loop 2 (apprentice.NIGHT), so
the second half says what that way alone does to a brain that has not learned with it. The starts come by lot, each line-up spread evenly, and the two
ways take turns: what is there after a stop is a fair part of the whole. Here a man without a mate is helped too, other than in the loop.

The brain plays on the processor as in every exam, so no card is needed. One game at a time.
"""
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import json
import sys
import time
import zipfile

import numpy as np

from . import exam, helper, house, tonight
from .apprentice import NIGHT, pond_leg

HELP = "WITH HELP"
WAYS = {HELP: "with-help", "alone": "alone"}    # the ways to play and their folders


def say(text, **_):
    print(tonight.clean(f"{time.strftime('%H:%M')} {text}", tonight.secrets()), flush=True)


def plan():
    """The shifts of the exam by lot, each line-up spread evenly over the whole."""
    dice, at = Random(5), {}
    for name, _ in exam.GAMES:
        here = [s for s in exam.plan() if s[0] == name]
        dice.shuffle(here)
        at |= {s: (k + dice.random()) / len(here) for k, s in enumerate(here)}
    return sorted(at, key=at.get)


def rule(brain, way):
    """Who plays, as exam.play wants it: a name that stands in every mark, and a function that plays one shift."""
    from .player import factory
    make = factory(brain, **NIGHT)

    def leg(where, opening, side, seconds, game=True):
        from research.teamplay import play as stage
        line = make()
        with helper.lent(everybody=True) if way == HELP else nullcontext([]) as hooks:
            result = (stage.leg if game else pond_leg)(where, opening, seconds, *((None, line) if side else (line, None)))
        with np.load(where / "tape.npz", allow_pickle=False) as t, np.load(where / "house.npz", allow_pickle=False) as h:
            s = house.sheet({k: t[k] for k in ("f", "b", "extra", "commands")}, opening, h["orders"], h["busy"], 0, result["duration"])
        gave = np.stack(hooks[-1].gave)[:, 5 * side:5 * side + 4] if hooks else np.zeros((len(s["busy"]), 4), "i1")
        np.savez_compressed(where / "sheet.npz", **s, gave=gave, facts=np.array(json.dumps(dict(way=way, side=side, start=opening.id))))
        return result

    return f"{way} {exam.sha(brain)}", leg


def play(folder, brain, shifts, *, seconds=30, minutes=None, game=True):
    """Start by start in both ways, and the next start begins with the other one. True when all shifts are there."""
    import torch
    from phl_brains.ctu import cli
    if game:
        cli.numerics()                          # below the loop that learns beside us
    torch.set_num_threads(1)
    begin, longest, wrong, ready, who = time.monotonic(), 0, 0, 0, {way: rule(brain, way) for way in WAYS}
    with house.listening() if game else nullcontext():
        for j, shift in enumerate(shifts):
            for way in list(WAYS)[::-1 if j % 2 else 1]:
                clock = time.monotonic()
                if minutes and clock - begin + 1.2 * longest > 60 * minutes:
                    say("SUMMARY The time is over. The same line goes on")
                    return False
                done = exam.play(folder / WAYS[way], None, [shift], seconds=seconds, game=game, way=dict(name=way, **NIGHT), rule=who[way], say=lambda text, **_: say(f"{way}: {text}"))
                took = time.monotonic() - clock
                longest, wrong, ready = max(longest, took), 0 if done else wrong + 1, ready + (done and took > 1)      # an older shift takes no time
                if wrong == 3:
                    say("SUMMARY THREE SHIFTS IN A ROW WENT WRONG, so I stop here")
                    return False
                if done and took > 1 and ready == 2:
                    say(f"SUMMARY READY: both ways to play work here, a shift takes {took:.0f} s")
    return True


def line(name, rows):
    """One line of the table: ours to theirs. Stuck counts for each skater."""
    minutes = lambda r, side=None: r["frames"] / 1800 * (1 if side is None else 4 if r["lineup"] == "5v5" else int(r["lineup"][2 * side]))
    both = lambda k, over=1, digits=0: "-".join(f"{sum(r[who][k] for r in rows) / over:.{digits}f}" for who in ("mine", "theirs"))
    stuck = "-".join(f"{sum(r[who]['jam'] for r in rows) / sum(minutes(r, r['side'] ^ k) for r in rows):.1f}" for k, who in enumerate(("mine", "theirs")))
    return (f"{name:58}{len(rows):>4}{both('gf').split('-')[0] + '-' + both('ga').split('-')[0]:>7}{both('shots'):>8}{both('targets'):>8}{both('transfers'):>9}"
            f"{both('controlTicks', 100 * sum(map(minutes, rows)), 1):>12}{stuck:>10}")


def lines(folder, night=None):
    """The tables. All lines of one table count the same shifts, those that both ways have played."""
    key, found = lambda r: (r["lineup"], r["start"], r["side"]), {way: exam.marks(folder / place) for way, place in WAYS.items()}
    mine = {way: {key(r): r for r in rows} for way, rows in found.items()}
    keys = [k for k in mine[HELP] if k in mine["alone"]]
    if not keys:
        return ["No start has been played in both ways yet"]
    code, night = mine[HELP][keys[0]]["brain"].split()[-1], Path(night) if night else folder
    old = max(([r for r in exam.marks(q) if r.get("brain") == code] for q in night.glob("exam*")), key=len, default=[])
    zero = json.loads((exam.HERE / "zero.json").read_text(encoding="utf-8"))
    teams = [("our brain, and the house player finishes: " + HELP, mine[HELP]), ("our brain alone in the way of loop 2", mine["alone"]), ("our brain in its own exam, the way of its run", {key(r): r for r in old})]

    def part(here, name, rows):
        """One table: the same shifts for everybody in it."""
        rows = {key(r): r for r in rows}
        here = [k for k in here if k in rows]
        return [line(n, [q[k] for k in here]) for n, q in (*teams, (name, rows)) if here and all(k in q for k in here)]

    out = [f"{len(keys)} of {len(exam.plan())} starts of the exam, each {HELP} and alone" + ("" if all(r["game"] for rows in found.values() for r in rows) else ", IN OUR POND AND NOT IN THE GAME"),
           f"{'ours to theirs':56}{'shifts':>6}{'goals':>7}{'shots':>8}{'on goal':>8}{'passes':>9}{'puck s/min':>12}{'stuck':>10}", *part(keys, "the house player in our place, but against other teams", zero)]
    if bar := part(keys, "the bar: a man alone is Link, the others the house player", exam.marks(night / "bar")):
        out += ["The same in the places that the bar has too:", *bar]
    gave = []
    for k in keys:
        with np.load(folder / WAYS[HELP] / mine[HELP][k]["folder"] / "sheet.npz", allow_pickle=False) as z:
            gave.append(z["gave"][:, None])
    seats = sum(len(g) * (4 if k[0] == "5v5" else int(k[0][2 * k[2]])) for g, k in zip(gave, keys))
    times = [sum(len(helper.shown(g == why)) for g in gave) for why in (1, 2)]
    out.append(f"{HELP}: he gave {sum((g > 0).sum() for g in gave) / seats:.1%} of the orders in our seats, {times[0]} times for a shot or a pass and {times[1]} times for a free road to the net")
    return [*out, f"Place by place {HELP}, and in brackets alone:", *exam.lines([mine[HELP][k] for k in keys], [mine["alone"][k] for k in keys])]


def pack(folder, table):
    """The tables, the marks and 30 states a second of every shift. The tapes stay here, they are ten times as big."""
    with zipfile.ZipFile(folder / f"{folder.name}.zip", "w") as z:
        z.writestr("table.txt", "\n".join(table))
        for place in WAYS.values():
            for mark in sorted((folder / place).glob("*-D*-*.json")):
                z.write(mark, f"{place}/{mark.name}")
                sheet = folder / place / str(exam.read(mark).get("folder")) / "sheet.npz"
                if sheet.exists():
                    z.write(sheet, f"{place}/{sheet.parent.name}.npz")
    return folder / f"{folder.name}.zip"


def main(argv=None):
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folder", type=Path, nargs="?", help="where the shifts go. Only the small run may leave it out")
    p.add_argument("--night", type=Path, help="the folder of the run that made the brain: its NAME-brain.npz, exam-* and bar")
    p.add_argument("--brain", type=Path, help="another brain than the one of --night")
    p.add_argument("--limit-minutes", type=float, default=85)
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--no-game", action="store_true", help="in our pond, a model of the game")
    p.add_argument("--smoke", action="store_true", help="two starts of two seconds in the pond")
    p.add_argument("--table", action="store_true", help="play nothing")
    argv = sys.argv[1:] if argv is None else argv
    a = p.parse_args(argv)
    if a.folder is None and a.smoke:
        with TemporaryDirectory(ignore_cleanup_errors=True) as box:
            if not (a.brain or a.night):        # one that has learned nothing
                from . import net
                net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), Path(box) / "new-brain.npz")
                argv = [*argv, "--night", box]
            return main([str(Path(box) / "duet"), *argv])
    brain = a.brain or next(iter(sorted((a.night or Path("nowhere")).glob("*-brain.npz"))), None)
    if a.folder is None or not a.table and not (brain and brain.exists()):
        p.error("a folder and a brain are needed: --night FOLDER with a NAME-brain.npz in it, or --brain FILE")
    a.folder.mkdir(parents=True, exist_ok=True)
    held, all_ = tonight.lock(a.folder), True
    if not a.table:
        shifts = [("4v1", "D01", 0), ("1v1", "D01", 1)] if a.smoke else plan()
        all_ = play(a.folder, brain, shifts, seconds=2 if a.smoke else a.seconds, minutes=a.limit_minutes, game=not (a.no_game or a.smoke))
    table = lines(a.folder, a.night)
    for text in table:
        print(f"SUMMARY {text}", flush=True)
    done = pack(a.folder, table)
    print(f"SUMMARY send back {done.name} from {done.parent.name} ({done.stat().st_size / 1e6:.1f} MB, SHA-256 {exam.sha(done)[:16]})", flush=True)
    held.close()
    return 0 if all_ else 1


if __name__ == "__main__":
    raise SystemExit(main())
