"""Our brain alone in every place of its side, and it decides itself to shoot: the brain with the part of shooter.py, in the 56 shifts of the exam.

    python -m research.brain.shoots local/shoots-1 --night local/night            # 56 shifts in the real game (Windows), about 35 minutes. After a stop the same line goes on
    python -m research.brain.shoots local/shoots-1 --night local/night --table    # what is there, without playing
    python -m research.brain.shoots --smoke                                       # two starts of two seconds in our pond, without the game

NO HELP. The house player gives no order in our places. He is only asked what he would do there, for the table and for later lessons.

It takes the brain of a night, puts the shooter beside it (one file, NAME-shoots.npz, not one number of the brain is changed) and plays the shifts of the exam in the
way of the night (apprentice.NIGHT), with the same dice. So until its first shot every shift is the one that the brain played in its own exam, and the two tables can stand
side by side, also with those of duet.py.

For every swing the table says what became of it: a goal, a shot on target, a shot wide, a pass by accident, or who had the puck afterwards.
"""
from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import zipfile

import numpy as np

from . import exam, house, shooter, tonight
from .apprentice import NIGHT, pond_leg
from .duet import line, plan, say

NAME, HOLDS = "shoots", .6                    # the way to play in every mark, and the puck is at the blade up to so many metres
ENDS = "goal", "on target", "wide or blocked", "a pass by accident", "he still had it", "loose", "lost"


def became(began, tape, result, side):
    """What each swing became, from the scorer's events and from who has the puck next. t is the decision, the scorer counts 100 a second."""
    s = exam.from_tape(tape, result, side)
    runs = exam.spells(s.puck, s.body, s.flag, s.roles)[0]
    for b in began:
        t, slot = b["t"], 5 * side + b["who"]
        shot = next((e for e in result["events"] if "onTarget" in e and e["actor"] == slot and t - 1 <= .3 * e["tick"] <= t + shooter.WAIT), None)
        after = next((i for a, end, i in runs if end > t + shooter.SWING and a < t + shooter.SWING + 60), None)       # within two seconds after the swing
        if shot:
            b["end"] = "goal" if shot["result"] == "goal" else "on target" if shot["onTarget"] else "wide or blocked"
        else:
            b["end"] = "loose" if after is None else "he still had it" if after == slot else "a pass by accident" if after // 5 == side else "lost"
    return began


def rule(brain):
    """Who plays, as exam.play wants it: a name that stands in every mark, and a function that plays one shift."""
    from .player import factory
    make = factory(brain, **NIGHT)

    def leg(where, opening, side, seconds, game=True):
        from research.teamplay import play as stage
        us = make()
        result = (stage.leg if game else pond_leg)(where, opening, seconds, *((None, us) if side else (us, None)))
        with np.load(where / "tape.npz", allow_pickle=False) as t, np.load(where / "house.npz", allow_pickle=False) as h:
            tape = {k: t[k] for k in ("f", "b", "extra", "commands")}
            s = house.sheet(tape, opening, h["orders"], h["busy"], 0, result["duration"])
        events = [{k: v for k, v in e.items() if isinstance(v, (int, float, str, bool))} for e in result["events"]]
        facts = dict(way=NAME, side=side, start=opening.id, began=became(us.hands.began, tape, result, side), events=events)
        np.savez_compressed(where / "sheet.npz", **s, facts=np.array(json.dumps(facts)))
        return result

    return f"{NAME} {exam.sha(brain)}", leg


def play(folder, brain, shifts, *, seconds=30, minutes=None, game=True):
    """True when all shifts are there."""
    import torch
    from phl_brains.ctu import cli
    if game:
        cli.numerics()
    torch.set_num_threads(1)
    ready = []

    def told(text, **_):
        say(text)
        if " played in " in text:
            ready.append(text)
            if len(ready) == 2:
                say("SUMMARY READY: two shifts are played, it works here")
        elif "three shifts in a row" in text.lower():
            say("SUMMARY THREE SHIFTS IN A ROW WENT WRONG, so I stop here")

    with house.listening() if game else nullcontext():
        n = exam.play(folder / "shifts", None, shifts, seconds=seconds, minutes=minutes, game=game, way=dict(name=NAME, **NIGHT), rule=rule(brain), say=told)
    return n == len(shifts)


def swings(folder, rows):
    """Every begin of these shifts, as it stands in the sheets."""
    out = []
    for r in rows:
        with np.load(folder / "shifts" / r["folder"] / "sheet.npz", allow_pickle=False) as z:
            facts, busy = json.loads(str(z["facts"])), z["busy"]
        his = lambda b: bool((busy[max(b["t"] - 15, 0):b["t"] + 16, r["side"], b["who"]] == 6).any())
        out += [{**b, "shift": f"{r['lineup']}-{r['start']}", "his": his(b)} for b in facts["began"]]
    return out


def lines(folder, night=None):
    """The tables. All lines of the first one count the same shifts."""
    rows, key = exam.marks(folder / "shifts"), lambda r: (r["lineup"], r["start"], r["side"])
    if not rows:
        return ["No shift has been played yet"]
    keys, zero = {key(r) for r in rows}, json.loads((exam.HERE / "zero.json").read_text(encoding="utf-8"))
    code = folder / "brain.txt"
    code = code.read_text(encoding="utf-8").split()[0] if code.exists() else ""
    old = max(([r for r in exam.marks(q) if r.get("brain") == code] for q in Path(night or folder).glob("exam*")), key=len, default=[])
    out = [f"{len(rows)} of {len(exam.plan())} starts of the exam, no help" + ("" if all(r["game"] for r in rows) else ", IN OUR POND AND NOT IN THE GAME"),
           f"{'ours to theirs':56}{'shifts':>6}{'goals':>7}{'shots':>8}{'on goal':>8}{'passes':>9}{'puck s/min':>12}{'stuck':>10}", line("our brain, and it shoots", rows)]
    for name, more in (("the same brain without the shooter, its own exam", old), ("the house player in our place, but against other teams", zero)):
        here = [r for r in more if key(r) in keys]
        if len({key(r) for r in here}) == len(keys):
            out.append(line(name, here))
    began, minutes = swings(folder, rows), sum(r["frames"] for r in rows) / 1800
    if began:
        ends, n = Counter(b["end"] for b in began), len(began)
        still = [b for b in began if len(b["gap"]) > 3 and b["gap"][3] <= HOLDS]
        out.append(f"It began {n} shots in {minutes:.0f} minutes. Three decisions later the puck was still at the blade (up to {HOLDS} m) in {len(still)}")
        out.append("What became of them: " + ", ".join(f"{ends[k]} {k}" for k in ENDS))
        out.append(f"The house player would have begun a shot within half a second in {sum(b['his'] for b in began)} of them")
    else:
        out.append(f"It began no shot in {minutes:.0f} minutes")
    return [*out, "Place by place, and in brackets the house player:", *exam.lines(rows, zero)]


def pack(folder, table):
    """The tables, the marks and 30 states a second of every shift. The tapes stay here, they are ten times as big."""
    with zipfile.ZipFile(folder / f"{folder.name}.zip", "w") as z:
        z.writestr("table.txt", "\n".join(table))
        for r in exam.marks(folder / "shifts"):
            z.write(folder / "shifts" / f"{r['lineup']}-{r['start']}-{exam.COLOURS[r['side']]}.json", f"shifts/{r['lineup']}-{r['start']}-{exam.COLOURS[r['side']]}.json")
            z.write(folder / "shifts" / r["folder"] / "sheet.npz", f"shifts/{r['folder']}.npz")
    return folder / f"{folder.name}.zip"


def main(argv=None):
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folder", type=Path, nargs="?", help="where the shifts go. Only the small run may leave it out")
    p.add_argument("--night", type=Path, help="the folder of the run that made the brain: its NAME-brain.npz and exam-*")
    p.add_argument("--brain", type=Path, help="another brain than the one of --night")
    p.add_argument("--limit-minutes", type=float, default=55)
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
            return main([str(Path(box) / NAME), *argv])
    brain = a.brain or next(iter(sorted((a.night or Path("nowhere")).glob("*-brain.npz"))), None)
    if a.folder is None or not a.table and not (brain and brain.exists()):
        p.error("a folder and a brain are needed: --night FOLDER with a NAME-brain.npz in it, or --brain FILE")
    a.folder.mkdir(parents=True, exist_ok=True)
    held, all_ = tonight.lock(a.folder), True
    if not a.table:
        both = a.folder / f"{brain.stem.removesuffix('-brain')}-shoots.npz"
        code = shooter.join(brain, both)
        (a.folder / "brain.txt").write_text(f"{exam.sha(brain)} {brain.name}\n{exam.sha(both)} {both.name}\n", encoding="utf-8")
        say(f"{both.name}: {brain.name} and the shooter in one file, SHA-256 {code}")
        shifts = [("4v1", "D01", 0), ("1v1", "D01", 1)] if a.smoke else plan()
        all_ = play(a.folder, both, shifts, seconds=2 if a.smoke else a.seconds, minutes=a.limit_minutes, game=not (a.no_game or a.smoke))
    table = lines(a.folder, a.night)
    for text in table:
        print(f"SUMMARY {text}", flush=True)
    done = pack(a.folder, table)
    print(f"SUMMARY send back {done.name} from {done.parent.name} ({done.stat().st_size / 1e6:.1f} MB, SHA-256 {exam.sha(done)[:16]})", flush=True)
    held.close()
    return 0 if all_ else 1


if __name__ == "__main__":
    raise SystemExit(main())
