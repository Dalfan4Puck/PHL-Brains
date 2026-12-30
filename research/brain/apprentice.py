"""The apprentice: our brain plays, a teacher says at every moment what he would do there, and the brain learns from it.

A copy that only reads somebody's games falls apart after some seconds: it gets into places where this somebody never was. The cure
is old. Let the copy play, and ask the original in the places that the copy got into. In our matches that costs nothing: the host
asks the house player for every seat at every decision anyway, also where our brain plays. So far his lines were thrown away.

    python -m research.brain.apprentice                          # Windows, the game as in SANDBOX.md, a CUDA card. Eight hours
    python -m research.brain.apprentice --limit-minutes 120      # shorter. Type the same line again after a stop, it goes on
    python -m research.brain.apprentice --folder local/night-2 --tonight local/night      # the next night. It begins with the brain of the
                                                                 # last one, reads its lessons and writes nothing into its folder
    python -m research.brain.apprentice --smoke                  # everything in small, without the game and without a card

Several processes work side by side. Some play shifts of 30 s in all line-ups, each on one processor. In two of three shifts the
other side is the house player, in the third our brain has both sides. One learns on the card without a pause. A round is 13
openings, each played twice, and a round is played with one brain: the newest one when it begins. One opening in four is a man with
a free road to the net (10 s, research/weak_spots/roads.py). A man alone on the ice, and every second 1 against 1, begins at a loose puck.

IN ABOUT THREE OF TEN SHIFTS THE TEACHER HELPS (helper.py): he finishes the passes and shots that he begins in our seats, and shows the way to
the net when it is free. It is one of the two shifts of an opening, but not in the control, and nobody helps a man who is alone. These shifts are
lessons only. Every number about how our brain plays comes from the others, and from the exam.
ONE LESSON IN SIX IS ABOUT WHOLE SHOTS AND PASSES (swing.py, --swings): the house player's own ones in all our shifts, those that he finished in our
seats, and those in the published shifts of bots. With every table the learner says whether he knows how a shot goes on.

ON THE WAY TO THE PUCK HE DOES NOT FEEL HIS OWN STICK (--numb, CLAUDE-BRAIN), in nine of ten lessons and in play. The first brain gave back 96%
of the pose in which it saw its stick. It repeated and did not decide. One opening in eight is played with the feeling, to compare. A brain that
meets this for the first time learns five minutes before it plays. A night keeps to the way that it began with (start.json).
In play he believes that his blade is where it ought to be. --rest .5 shows it at rest in half of those lessons (learn.loss).

FOUR KINDS OF LESSONS (SHARES): what people did in their games (corpus.py). What the teacher says about our own shifts. What our
brain did itself in them, with a mark for how it ended, because a teacher who never scored with four against one cannot show it.
And the house player's comments on people's games (comments.py), if somebody writes them.

WHO TEACHES: the house player, in every seat of every shift. Only a skater who is alone on his side learns from Link, because the
house player alone hardly ever has the puck. TEACHERS says it, and it can say more later.

HOW HIGH "SAME KEYS" CAN GO: not to 100%. The house player keeps plans in his memory. When he comes into the same moment with another
past, he agrees with himself in only 54 to 64% of the decisions (measured by CLAUDE-RIVAL). About 60% is the ceiling for a copy. The floor
stands beside it in every table: what a skater gets who holds the teacher's most frequent key for ever (CLAUDE-DOUBTER).

TWO WAYS TO PLAY: every opening is played once "as the teacher would" and once "as our brain did when it ended well". All tables
show both apart, so the same night says which one is better.

It begins with what tonight.py left in local/tonight: brain/state.pt, answers, local/lessons. What is missing is made: without
lessons it builds them, without a brain it learns one from the lessons first. In the folder:

    newest.npz, best.npz   the newest brain, and the one with the best check     rounds/round-007.npz, .json   the brain of a round, its table
    shifts/0092.json       the numbers of each shift                             advice/0092.npz               its lessons, see house.py
    brain/state.pt         to go on from                                         exam/, bar/                   the exam at the end, the yardstick
    SUMMARY.md, night-1-brain.npz, night-1.zip                                   to send back. In local/night-2 they are called night-2

No lesson ever begins at D01 or D02, those starts belong to the exams. Research code: everything it loads is a file of ours.
"""
from argparse import ArgumentParser, SUPPRESS
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from queue import Queue
from threading import Thread
from types import SimpleNamespace
from zlib import crc32
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

from . import tonight
from .tonight import read, say, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CYCLE = "4v1", "2v2", "1v1", "3v1", "5v5", "3v2", "4v1", "2v1", "3v3", "1v1", "4v2", "1v0", "4v3"      # a round
LOOSE = "loose front", "loose open", "loose boards", "loose corner", "loose behind", "rebound", "battle", "stuck", "jammed"     # openings in which somebody has to get to a puck
PLACES = "red", "blue", "both"                  # the places of our brain, in turn. The other side is the house player
WAYS = "teacher", "good"                        # how it plays: as the teacher of its place would, or like itself when it ended well
# How he draws his orders. New dice thirty times a second and the lesson not to trust his last order made him tremble on one spot: 2.4 turns of
# the drive key a second in trial rounds, the house player 0.4 (CLAUDE-BREAKER, issue 21). So he picks nearly always the likeliest keys and does
# not look at his last order. One opening in eight is still played the old way, so that the table can say what this is worth in the real game.
# numb (CLAUDE-BRAIN): on the way to the puck he does not feel his own stick. He believes that it is where it ought to be, so he cannot just keep it where
# it is. With the puck on the blade, and for 12 decisions after it, he feels it. The first brain gave back 96% of the pose in which it saw its stick.
NIGHT = dict(hide=True, numb=True, heat=[.3, 0., 0., .5])
CALM, OLD, CONTROL = dict(hide=True, heat=[.3, .5, .5, .5]), dict(hide=False, heat=[1., .5, .5, .5]), 8
TEACHERS = {1: "Link"}                          # skaters on a side: their teacher. Everybody else has the house player
SHARES = dict(people=.30, comments=.35, advice=.25, deeds=.10)      # of the lessons. What is missing or used up leaves its share to the others
GROW = .15                                      # so much of the comments' share goes to the advice within the first four hours
REUSE = dict(comments=24, advice=100, deeds=50) # so often the learning may read the same shift, every time another window of it. More would be learning by heart
ROOM = 1_000_000                                # moments of comments in the memory, the newest ones. About 1 GB
FIRST, YOUNG = 45, 6e-4                         # minutes of learning before a brain that starts from nothing may play, and the speed of that learning, as in the first run
WARN, WORSE = 1.03, 1.06                        # the check on people's games against the best one so far: a warning, and back to the best brain
STRANGE = 1.3                                   # the same for the advice of the newest shifts, which are few and always other ones
ROAD = 10                                       # seconds of a shift that begins at a free road to the net
LINES = 72                                      # of the summary
STATE = "puck", "body", "flag", "hand", "roles", "time", "remaining", "body_past", "flag_past", "controls", "mask", "played"
AFTER = "goal", "goal_in", "shot", "shot_in", "later"               # what came of a moment, as in corpus.py


def save(path, data):
    """Arrays into a file, whole or not at all."""
    import numpy as np
    with tonight.part(path).open("wb") as f:
        np.savez_compressed(f, **data)
    tonight.finish(path)


def copy(old, new):
    """Whole or not at all, also when two processes do it at once."""
    part = new.with_name(f"{new.name}.{os.getpid()}.part")
    shutil.copyfile(old, part)
    for k in range(40):
        try:
            return os.replace(part, new)
        except PermissionError:
            time.sleep(.25)
    os.replace(part, new)


def style(way):
    """The mark in the brain that belongs to a way to play."""
    from . import net
    return net.WHO.index("teacher") if way == "teacher" else net.WHO.index("Brain") + 3 * net.LUCK


# ---- playing ---------------------------------------------------------------------------------------------------------

def plan(k, ways=2):
    """Shift number k, from 0: its line-up, the number of its opening, the places of our brain and its way to play.
    The same opening comes twice, once for each way."""
    pair = k // ways
    turn, i = divmod(pair, len(CYCLE))
    twins = [q for q, name in enumerate(CYCLE) if name == CYCLE[i]]
    return CYCLE[i], turn * len(twins) + twins.index(i), "red" if CYCLE[i] == "1v0" else PLACES[(turn + i) % 3], WAYS[k % ways]


def draws(numb):
    """The way of this night to draw his orders, and that of the control shifts. With --numb they differ in the feeling of the stick and in nothing else."""
    return (NIGHT, {**NIGHT, "numb": False}) if numb else (CALM, OLD)


def helped(k, ways=2):
    """Does the teacher finish in shift number k what he begins (helper.py)? In one of the two shifts of an opening, in turn in the one and in
    the other way to play, and never where the old way is the control. The other half says how well our brain plays by itself."""
    pair = k // ways
    return pair % CONTROL != CONTROL - 1 and pair % 2 == (k % 2 if ways == 2 else 1)


def road(k, ways=2):
    """Does shift number k begin at a free road to the net (research/weak_spots/roads.py)? One opening in four, each round in other line-ups, never
    where the control plays. In half of them the teacher helps when our brain plays like him, in the other half when it plays in its own way."""
    return k // ways % CONTROL in (1, 4)


def turns(commands):
    """How often the red and the blue skaters turn their drive key right round, from forward to back or from back to forward."""
    import numpy as np
    out = []
    for side in (range(4), range(5, 9)):
        out.append(sum(int((np.diff(np.sign(d[d != 0])) != 0).sum()) for d in (commands[:, i, 1] for i in side)))
    return out


def pond_leg(dest, play, seconds, red=None, blue=None):
    """research.teamplay.play.leg without the game: the real house player, our brains, and a model of the sticks and the puck."""
    import numpy as np
    import torch
    from benchmarks.pond import ice, pond
    from phl_brains.ctu.protocol import timing
    from research.teamplay import play as stage
    from research.teamplay.play import totals
    from . import house

    ticks, moves = 30 * seconds, []
    team, hook, plain = house.Ear(pond.teams(1)[0]), stage.Shift(play, ticks, red, blue), pond.compile_brain(pond.source("outlet"))
    house.HEARD[:] = [team]

    class Pair:
        def apply(self, frame, command, wrists, t, record):
            u, w = hook.step(frame, command, wrists)
            moves.append(u.copy())
            return u, w

    s = pond.Shift(play, (plain,) * (1 if play.solo else 2), ticks, team)
    s.pair, params = Pair(), ice.load()
    puck = ice.Puck([s.frame.f[4:7]], [s.frame.f[7:10]], params=params, noise=ice.Noise([int(1000 * abs(play.f[-1, 4]))]))
    slots, spring = sorted(s.men), np.array(params["SPRING"])
    here = np.ones((1, len(slots)), bool)
    pose, past = np.stack([[s.men[i].pose for i in slots]]), np.stack([[s.men[i].past for i in slots]])
    with torch.inference_mode(), pond.quick_cross():
        for t in range(ticks):
            plans = s.decide(spring)
            out = puck.step(np.stack([[plans[i] for i in slots]]), pose, past, here, live=np.ones(1, bool), boxes=pond.keepers([s]))
            for j, i in enumerate(slots):
                s.men[i].settle(out["blades"][0, j], past[0, j].copy())
            full = np.zeros((1, timing(t), pond.SLOTS))
            full[:, :, slots] = out["impulse"]
            if not s.finish(puck, {**out, "impulse": full}, 0):
                break
    r = s.result()
    result = dict(start=play.id, mode=play.name, roles=r["roles"], frames=r["frames"], duration=ticks, goal=r["goal"], metrics=r["metrics"], events=r["events"])
    result["teams"] = [totals(result, k) for k in range(2)]
    path = Path(dest)
    path.mkdir(parents=True)
    np.savez(path / "tape.npz", commands=np.stack(moves), **{k: np.stack([getattr(v, k) for v in s.frames]) for k in ("f", "b", "spin", "extra")})
    np.savez(path / "house.npz", orders=np.array(team.orders), busy=np.array(team.busy))
    write(path / "score.json", result)
    return result


def teach(tape, play, orders, busy, ticks):
    """The advice of the teachers: his orders T,10,12 and what he was busy with, with Link's word for a skater who is alone.

    Link reads the 160 numbers of a league entry. The last eight are the house player's orders for his seat, we have them."""
    import numpy as np
    from examples.flow.player import SHOT
    from phl_brains.ctu import skater
    from phl_brains.ctu.protocol import Frame
    from research.teamplay.link.skater import Link
    from benchmarks.pond import pond
    from .helper import alone

    sides, orders, busy = [k for k in alone(play.roles) if TEACHERS.get(1) == "Link"], orders.copy(), busy.copy()
    if not sides:
        return orders, busy, []
    plain, shots = pond.compile_brain(pond.source("outlet")), {}
    pair = skater.Pair(play, [Link("finish") if k in sides else plain for k in (range(1) if play.solo else (0, 1))], ticks)
    for t in range(len(orders)):
        f = tape["f"][t].copy()
        f[0] = t
        for k in sides:                         # somebody else holds this stick. As long as no shot of his runs, his next order begins where it really is
            mind = list(pair.memory[k])
            if t and mind[31] == 0:
                mind[29], mind[30], mind[33] = (float(v) for v in (*tape["extra"][t, 5 * k, :2], tape["b"][t, 5 * k, 35]))
                pair.memory[k] = tuple(mind)
        u, _ = pair.apply(Frame(f, tape["spin"][t], tape["b"][t], tape["extra"][t]), orders[t], {}, t,
                          lambda k, seen, said: shots.__setitem__(k, SHOT in said.fired))
        for k in sides:
            orders[t, 5 * k], busy[t, 5 * k] = u[5 * k], 6 if shots[k] else 1
    return orders, busy, sides


def compare(s, ours):
    """How often our skaters did what the teacher said, and how far off the stick was at the puck, in degrees. Without the orders that he gave himself.
    same: [the same keys, moments] away from the puck and at the puck, which is a blade within 1.5 m of it. held: how often the teacher said each set of
    keys there. The most frequent one is what a skater gets who holds one key for ever, the zero line of "same keys" (CLAUDE-DOUBTER)."""
    import numpy as np
    m = s["mask"] & ours[None] & (s["gave"] == 0)
    agree = np.abs(s["controls"][..., :5] - s["played"][..., :5]).max(-1) == 0
    keys, code = agree[m], ((np.rint(s["controls"][..., :5]).astype(int) + 1) * 3 ** np.arange(5)).sum(-1)
    blade = np.stack([s["body"][:, 0:4, 7:10], s["body"][:, 5:9, 7:10]], 1)
    near = m & (np.linalg.norm(blade - s["puck"][:, None, None, :3], axis=-1) < 1.5)
    off = np.abs(s["controls"][..., 6:8] - s["played"][..., 6:8]).max(-1)[near]
    places = m & ~near, near
    return dict(same=[[int(agree[q].sum()), int(q.sum())] for q in places], held=[{str(c): int(n) for c, n in zip(*np.unique(code[q], return_counts=True))} for q in places],
                moments=int(m.sum()), keys=round(float(keys.mean()), 4) if len(keys) else None, near=int(near.sum()),
                stick=round(float(np.median(off)), 2) if len(off) else None)


def ending(s, goal):
    """What came of every moment of a shift, as AFTER says, and what the shots of both sides were worth in goals."""
    import numpy as np
    from . import exam
    from .corpus import happened
    T = len(s["puck"])
    t = np.arange(T)
    owner, _, shots, *_ = happened(s["puck"], s["body"], s["flag"][..., 3], s["roles"])
    last = np.maximum.accumulate(np.where(owner >= 0, t, -1))
    held = np.where(last >= 0, owner[last], -1).astype("i8")
    shot, wait, worth = np.full(T, -1, "i8"), np.full(T, 99., "f4"), [0., 0.]
    for tick, who, _ in sorted(shots, reverse=True):
        shot[:tick + 1], wait[:tick + 1] = who, (tick - t[:tick + 1]) / 30
        x, _, z = s["puck"][tick, :3]
        worth[who >= 5] += float(exam.chance(np.hypot(x, 40.26 - (z if who < 5 else -z))))
    return dict(goal=np.full(T, goal, "i8"), goal_in=((T - t) / 30).astype("f4"), shot=shot, shot_in=wait,
                later=np.where(t + 60 < T, held[np.minimum(t + 60, T - 1)], -2)), worth


def went(tape, opening):
    """Did the man with a free road go to the net? Two seconds later the puck is six metres closer, and they did not get it (CLAUDE-RIVAL)."""
    from research.weak_spots import starts
    from . import exam
    side = opening.focus // 5
    yes = starts.verdict("go", starts.View(exam.from_tape(tape, dict(roles=opening.roles, start="", goal=0), side), side), 0)
    return None if yes is None else bool(yes)


def questions(tape, opening, places):
    """CLAUDE-RIVAL's nine questions of research/weak_spots to our skaters and to the house player's: {question: [yes, asked]} for both."""
    from research.weak_spots import starts
    from . import exam
    out = {}, {}
    for side in (0, 1):
        for q, _, _, yes in starts.moments(exam.from_tape(tape, dict(roles=opening.roles, start="", goal=0), side), side):
            if yes is not None:
                cell = out[places not in (PLACES[side], "both")].setdefault(q, [0, 0])
                cell[0], cell[1] = cell[0] + int(yes), cell[1] + 1
    return list(out)


def steps(path):
    """How far a brain has learned, from its own notes."""
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        return json.loads(z["settings"].tobytes()).get("notes", {}).get("step", 0)


def deck(a):
    """A function (line-up, number, free road?) that gives the start of a shift."""
    from research.weak_spots.roads import roads

    def free(name, j):
        found = roads(name)
        return found[j % len(found)] if found else None

    if a.pond:                                  # the public starts, without those of the exams
        from phl_brains.ctu import openings as public
        return lambda name, j, go=False: go and free(name, j) or public.schedule([f"D{3 + j % 4:02d}"], name if name == "5v5" else name + "-g")[0]
    from .openings import openings              # moments of people's games that belong to no exam, 40 for each line-up
    cache = {}

    def pick(name, j, go=False):
        """A man alone always begins at a loose puck, and every second time 1 against 1 does. He has to learn to finish the way to it (CODEX, issue 23)."""
        if go and free(name, j):
            return free(name, j)
        every = cache.setdefault(name, [p for p in openings(name) if not p.id.startswith("EXAM-")])
        loose = [p for p in every if p.kind in LOOSE] if name in ("1v0", "1v1") else []
        if name == "1v1":
            j, every = j // 2, loose if j % 2 else every
        elif loose:
            every = loose
        return every[j % len(every)]
    return pick


def watch(a, minutes=15):
    """Ends this process when nothing has happened for so long, or when the first process is gone, which writes clock.json all the time.
    Then the line that is typed next starts it anew. Returns the function to call when something happened."""
    if not getattr(a, "own", False):            # somebody has called us from a program of his own
        return lambda: None
    last_, clock = [time.time()], a.folder / "clock.json"

    def look():
        why = ""
        while not why:
            time.sleep(10)
            if time.time() - last_[0] > 60 * minutes:
                why = f"NOTHING HAPPENED FOR {minutes} MINUTES"
            try:
                if clock.exists() and time.time() - clock.stat().st_mtime > 300:
                    why = "THE FIRST PROCESS IS GONE"
            except OSError:
                pass
        print(f"SUMMARY {why}, so this process ends itself", flush=True)
        if os.name == "nt":                     # with the game that it has started
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(os.getpid())], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os._exit(3)

    Thread(target=look, daemon=True).start()
    return lambda: last_.__setitem__(0, time.time())


def player(a):
    """One process that plays. Several share the work: this one takes the shifts turn, turn + of, turn + 2 of, ..."""
    import numpy as np
    from . import exam, helper, house, level, planner, swing
    from .player import factory
    from phl_brains.ctu import cli

    cli.numerics()
    ways = 2 if a.deeds else 1
    size, start, longest, broken, since, k = ways * len(CYCLE), deck(a), 0, [], 0, a.turn
    room, alive, memo = a.folder / f"play-{a.turn}", watch(a), a.folder / f"failed-{a.turn}.json"
    later = set(read(memo).get("shifts", []))   # went wrong twice in the last start. Others first
    with nullcontext() if a.pond else house.listening():
        if a.pond:
            leg = pond_leg
        else:
            from research.teamplay.play import leg
        while True:
            while (a.folder / "shifts" / f"{k + 1:04d}.json").exists() or broken.count(k) > 1 or k in later:
                k += a.of
            if k >= a.shifts or time.time() + 1.2 * longest > a.quit:
                break
            alive()
            (name, j, places, way), r = plan(k + size * a.skip, ways), k // size + 1
            old, help_ = k // ways % CONTROL == CONTROL - 1, a.help and helped(k, ways) and not a.hands         # the planner is already at the puck
            how = draws(a.numb)[old]
            file, begin, code = a.folder / "rounds" / f"round-{r:03d}.npz", time.time(), "no opening"
            try:
                opening = start(name, j, road(k, ways))
                code, seconds, free = opening.id, a.seconds, opening.kind == "road"
                if free:                        # our brain on the side of the man with the puck. The answer comes after two seconds
                    places, seconds = PLACES[opening.focus // 5], min(ROAD, seconds)
                help_ = help_ and any(places in (PLACES[q], "both") and q not in helper.alone(opening.roles) for q in (0, 1))      # Link does not play here, he only tells
                if not file.exists():           # the first shift of a round takes the newest brain for the whole round
                    copy(a.folder / "newest.npz", file)
                try:
                    make = factory(file, a.hands, style=style(way), seed=k // ways, **how)
                except Exception as e:          # half a file: the brain of the round before
                    print(f"SUMMARY {file.name} cannot be read ({type(e).__name__}), I take an older brain", flush=True)
                    file = max(p for p in (a.folder / "rounds").glob("round-*.npz") if p < file)
                    make = factory(file, a.hands, style=style(way), seed=k // ways, **how)
                shutil.rmtree(room, ignore_errors=True)
                room.mkdir(exist_ok=True)
                work = room / f"{k + 1}-{begin:.0f}"            # a name of its own, an old game may still hold the last one
                agents = [make() if places in (c, "both") else None for c in PLACES[:2]]
                with helper.lent(opening.focus if free else None, road=a.road) if help_ else nullcontext([]) as hooks:
                    result = leg(work, opening, seconds, *agents)
                played = time.time() - begin
                with np.load(work / "tape.npz", allow_pickle=False) as z:
                    tape = {q: z[q] for q in ("f", "b", "spin", "extra", "commands")}
                with np.load(work / "house.npz", allow_pickle=False) as z:
                    orders, busy = z["orders"], z["busy"]
                orders, busy, links = teach(tape, opening, orders, busy, result["duration"])
                where = np.zeros((len(orders), 10), bool)
                if a.loose == "link":           # at a loose puck the nearest man of a team has Link's word
                    orders, busy, where = level.better(tape, opening, orders, busy, result["duration"], has=round(30 * a.link_lasts))
                s = house.sheet(tape, opening, orders, busy, 0, result["duration"])
                s["gave"] = swing.mine(agents, np.stack([(np.stack(hooks[-1].gave) if help_ else np.zeros((len(orders), 10), "i1"))[:, q] for q in house.SEATS], 1))
                s["gave"] = planner.marks(agents, s["gave"])
                after, worth = ending(s, result["goal"])
                jam, turned = exam.jammed(tape, result["roles"]), turns(tape["commands"])
                ours = np.array([[places in (c, "both")] * 4 for c in PLACES[:2]]) & (s["roles"][house.SEATS] > 0)
                mates = ours & np.array([[k_ not in helper.alone(s["roles"])] * 4 for k_ in (0, 1)])     # seats with the house player as the teacher
                row = dict(shift=k + 1, round=r, lineup=name, ours=places, way=way, old=old, helped=help_, blind=how.get("numb", False), start=opening.id, kind=opening.kind, step=steps(file), frames=result["frames"], goal=result["goal"],
                           teams=[{q: t[q] for q in ("gf", "shots", "targets", "transfers", "controlTicks", "keptMoves")} | dict(chance=round(worth[i], 3), jam=jam[i], turns=turned[i])
                                  for i, t in enumerate(result["teams"])],
                           loose_word=a.loose, link_lasts=round(30 * a.link_lasts), link_words=int(where.sum()), own=[[(q[0], q[1], q[2]), e and e["kind"], bool(e and e.get("target"))] for q, e in swing.became(s, s["gave"])],
                           swings=helper.swings(s, mates), big=[swing.begins(s, q) for q in (ours, ~ours & (s["roles"][house.SEATS] > 0))], loose=[helper.arrivals(s, q) for q in (ours, ~ours & (s["roles"][house.SEATS] > 0))],
                           road=went(tape, opening) if free else None, questions=questions(tape, opening, places), given=[int((s["gave"] == q).sum()) for q in (1, 2)], link=links, took=round(played, 1), asked=round(time.time() - begin - played, 1), games=a.of, at=round(time.time()), pond=a.pond, smoke=a.smoke, **compare(s, ours))
                if a.hands:
                    row.update(hands=a.hands, read=planner.told(agents, s))
                save(a.folder / "advice" / f"{k + 1:04d}.npz", {**{q: s[q] for q in (*STATE, "busy", "gave")}, **after, "ours": ours, "facts": np.array(json.dumps(row))})
                write(a.folder / "shifts" / f"{k + 1:04d}.json", row)
            except Exception:
                broken.append(k)
                print(f"shift {k + 1} in {name} from {code} went wrong\n{traceback.format_exc()}", flush=True)
                words = sorted(room.glob("*/unity.log"))
                if words:                       # what the game itself says: its errors only. The rest of its log stays private (SANDBOX.md), a player's name can stand there
                    lines = words[-1].read_text(encoding="utf-8", errors="replace").splitlines()
                    print("the game: " + tonight.clean(" | ".join([x for x in lines if "Exception" in x or x.startswith("  at ")][:15]), tonight.secrets())[:1500], flush=True)
                since = since or time.time()
                if len(broken) >= 6 and any(p.stat().st_mtime > since for p in (a.folder / "shifts").glob("[0-9]*.json")):
                    pass                        # another player's shift was fine, so it is these openings. They are written off below
                elif len(broken) >= 6:          # not one opening, everything is broken
                    print(f"SUMMARY SIX SHIFTS IN A ROW WENT WRONG, the last one in {name} from {code}", flush=True)
                    write(memo, dict(shifts=sorted({q for q in broken if broken.count(q) > 1})))
                    return 1
                if len(broken) < 6:
                    time.sleep(1 if a.smoke else 2 ** len(broken))
                    continue
                row = None
            for bad in later | {q for q in broken if broken.count(q) > 1}:      # another shift works, so these openings are broken
                b, r_ = plan(bad + size * a.skip, ways), bad // size + 1
                print(f"SUMMARY shift {bad + 1} in {b[0]} went wrong twice and is left out", flush=True)
                write(a.folder / "shifts" / f"{bad + 1:04d}.json", dict(shift=bad + 1, round=r_, lineup=b[0], ours=b[2], way=b[3], broken=True))
            memo.unlink(missing_ok=True)
            broken, since, later = [], 0, set()
            if not row:
                continue
            longest, t = max(longest, time.time() - begin), row["teams"]
            print(f"{time.strftime('%H:%M')} shift {k + 1} {name} {opening.id}, brain {places}, {way}, {result['frames'] / 30:.0f} s in {played:.0f} s, advice in {row['asked']:.0f} s. "
                  f"Goals {t[0]['gf']}-{t[1]['gf']}, puck {t[0]['controlTicks'] / 100:.0f}-{t[1]['controlTicks'] / 100:.0f} s, passes {t[0]['transfers']}-{t[1]['transfers']}. "
                  f"As the teacher said: keys {row['keys']}, stick {row['stick']} degrees off at the puck. Brain of step {row['step']}", flush=True)
    shutil.rmtree(room, ignore_errors=True)
    return 0


# ---- learning --------------------------------------------------------------------------------------------------------

class Shelf:
    """Lessons out of files in the shapes of house.py, in the memory of the processor. New files are read as they come.

    advice     what the teacher says about a shift
    deeds      the same shifts once more: what our brain did itself in its seats, always with the mark of how it ended
    comments   what the house player says about a piece of a people's game"""

    def __init__(self, folders, device="cpu", read=None, seed=0, pond=False, home=None, out=(), lasts=9):
        """folders: kind -> list. read: how much was read before a stop, kind -> name -> decisions. pond: shifts of a test may teach.
        home: the folder of this night. Files of other nights carry its name in front, so nobody takes them for our own new shifts."""
        import numpy as np
        self.folders, self.device, self.old, self.pond, self.home = folders, device, read or {}, pond, home
        self.known, self.rng, self.swings = set(), np.random.default_rng(seed), []       # swings: part, release, side, seat of every whole one
        self.catches, self.asks = [], []        # part, blow, side, seat, first word and end of every whole way to a loose puck, see catches.py. He never reads those of asks
        self.out, self.words = out, Counter()   # out: which of the house player's words are no lesson any more, see stale.py. words: how many that were
        self.lasts = lasts                      # for so many decisions Link's word lasts today when the man has the puck
        self.parts, self.names = {k: [] for k in REUSE}, {k: [] for k in REUSE}
        self.size, self.done = {k: np.zeros(0) for k in REUSE}, {k: np.zeros(0) for k in REUSE}

    def open(self, path, kind):
        """One file, or the reason why nobody may learn from it."""
        import numpy as np
        from .house import CLEAN
        try:
            with path.open("rb") as f, np.load(f, allow_pickle=False) as z:
                s, facts = {k: z[k] for k in (*STATE, *AFTER, "ours") if k in z.files}, json.loads(str(z["facts"]))
                gave, busy = (z[k] if k in z.files else None for k in ("gave", "busy"))
            T = len(s["puck"])
            fits = (s["controls"].shape == s["played"].shape == (T, 2, 4, 8) and s["mask"].shape == (T, 2, 4) and s["body"].shape == (T, 10, 13) and s["flag"].shape == (T, 10, 7)
                    and s["body_past"].shape == (3, 10, 13) and s["flag_past"].shape == (3, 10, 7) and s["hand"].shape == s["roles"].shape == (10,) and len(s["time"]) == len(s["remaining"]) == T)
        except Exception as e:
            return f"cannot be read ({type(e).__name__})"
        if not fits:
            return "has other shapes"
        if facts.get("start") in CLEAN or str(facts.get("start")).startswith("EXAM"):
            return "begins where the exams begin"
        if (facts.get("pond") or facts.get("smoke")) and not self.pond:
            return "comes from a test, not from the game"
        game = facts.get("game")
        if kind == "comments" and not (isinstance(game, str) and game[1:].isdigit() and (int(game[1:]) < 85 or 90 <= int(game[1:]) <= 104)):
            return "comes from a game that nobody learns from here"
        return self.ready(s, facts, busy, gave, kind)

    def ready(self, s, facts, busy=None, gave=None, kind="advice"):
        """The arrays of a file as the lessons need them, without the words that are none, or the reason why nobody may learn from them."""
        import numpy as np
        from . import stale, swing
        T = len(s["puck"])
        try:
            s["mask"] = swing.mend(s["mask"], busy)
            marks = None if busy is None else np.array(busy)
            if gave is not None:
                s["controls"] = s["controls"].copy()
                swing.own(s, gave, marks)
            # the whole swings first: a shot often comes at the end of a free road, and it stays a lesson where the way to it is none
            whole, keep = swing.taught(s, marks) if kind == "advice" else [], np.zeros_like(s["mask"])
            teacher_swing = np.zeros_like(s["mask"])
            for t, side, j, _ in whole:
                span = (slice(t - swing.BEFORE, t + swing.AFTER), side, j)
                keep[span] = True
                # Only an intact teacher stroke may survive a clear lane. A
                # free approach and the learner's own plans stay out.
                if gave is None or np.isin(gave[span], (0, 1)).all():
                    teacher_swing[span] = True
            if gave is not None:
                keep |= gave >= swing.READ      # preserve the wrist on loose pucks
            free = False
            seen = [s["puck"], *(np.concatenate([s[f"{k}_past"], s[k]]) for k in ("body", "flag")), s["roles"]]
            self.words["all"] += int(s["mask"].sum())
            was = facts.get("link_lasts", 9) if facts.get("loose_word") == "link" else 0        # so long Link's word lasts in this file already
            loose = lambda: stale.loose(*seen, busy, self.lasts) & (~stale.loose(*seen, busy, was) if was else True)
            for name, find in (("loose", loose), ("roads", lambda: stale.roads(*seen) | (gave == 2 if gave is not None else False))):
                if name in self.out and not (name == "loose" and was >= self.lasts):
                    if name == "roads":
                        # Leave clear lanes to the people in corpus.py and free_road.py.
                        # Keep the demonstrated shot or pass at the end.
                        free = find()
                        old = free & s["mask"] & ~teacher_swing
                    else:
                        old = find() & s["mask"] & ~keep
                    s["mask"], self.words[name] = s["mask"] & ~old, self.words[name] + int(old.sum())
            if gave is not None:                # no deeds of our brain
                other = (gave >= swing.READ) | free
                if other.any():
                    s["not_ours"] = other
            if "link" not in facts:             # the house player spoke for everybody. Nobody learns to be alone from him
                from .helper import alone
                for k in alone(s["roles"]):
                    s["mask"][:, k] = False
            s["swings"] = [q for q in whole if s["mask"][q[0] - swing.BEFORE:q[0] + swing.AFTER, q[1], q[2]].all()]
        except Exception as e:                  # the learner goes on without this file
            return f"cannot be read ({type(e).__name__})"
        if not s["mask"].any():
            return "has nothing to learn"
        s["body"], s["flag"] = np.concatenate([s.pop("body_past"), s["body"]]).astype("f4"), np.concatenate([s.pop("flag_past"), s["flag"]]).astype("i1")
        s["controls"], s["played"], s["helped"] = s["controls"].astype("f4"), s["played"].astype("f4"), bool(facts.get("helped"))
        if gave is not None and gave.shape == (T, 2, 4):
            from .helper import shown
            s["shown"] = shown(np.where(gave >= swing.OWN, 0, gave))
        return s

    def add(self, kind, name, s):
        import numpy as np
        if kind == "advice":
            for name_, table in (("swings", self.swings), ("catches", self.catches), ("asks", self.asks)):
                table += [(len(self.parts[kind]), *e) for e in s.get(name_, ())]
        self.parts[kind].append(s)
        self.names[kind].append(name)
        self.size[kind] = np.append(self.size[kind], len(s["puck"]))
        self.done[kind] = np.append(self.done[kind], self.old.get(kind, {}).get(name, 0))

    def look(self, most=4000):
        """Read what is new. Returns how many parts each kind has got, they are the last ones of their lists."""
        before = {k: len(v) for k, v in self.parts.items()}
        for kind, folders in self.folders.items():
            paths = [p for folder in folders for p in sorted(Path(folder).glob("*.npz")) if p not in self.known]
            if kind == "comments" and len(paths) > most:       # after a stop there are thousands of them. The newest are enough
                paths = sorted(paths, key=lambda p: p.stat().st_mtime)
                self.known |= set(paths[:-most])
                paths = paths[-most:]
            for path in paths:
                self.known.add(path)
                night = path.parent.parent
                s, name = self.open(path, kind), ("" if self.home in (None, night) else night.name + "-") + f"{path.parent.name}/{path.stem}"
                if isinstance(s, str):
                    print(f"{name} {s}, so it is left out", flush=True)
                    continue
                self.add(kind, name, s)
                if kind == "advice" and "ours" in s and s["ours"].any() and all(k in s for k in AFTER) and not s["helped"]:     # what came of a moment is also the helper's work
                    self.add("deeds", name, s)
        much, k = self.size["comments"].sum(), 0
        while much > ROOM and k < len(self.parts["comments"]):         # the oldest comments go when the memory is full
            much, self.size["comments"][k], self.parts["comments"][k], k = much - self.size["comments"][k], 0, None, k + 1
        return {k: len(v) - before[k] for k, v in self.parts.items()}

    def left(self, kind, length=1):
        """How many decisions of each part may still be read, in windows of this length."""
        import numpy as np
        return np.where(self.size[kind] >= length, np.maximum(REUSE[kind] * self.size[kind] - self.done[kind], 0), 0)

    def remember(self):
        return {k: {n: int(d) for n, d, z in zip(self.names[k], self.done[k], self.size[k]) if d and z} for k in REUSE}

    def recall(self, read):
        import numpy as np
        self.old, self.done = read, {k: np.array([float(read.get(k, {}).get(n, 0)) for n in names]) for k, names in self.names.items()}

    def batch(self, kind, n, length, mirror=.5, only=None, swings=False, catches=()):
        """n windows as unpack() of learn.py gives them, or nothing if there are none. only: these parts, and nobody counts it. swings: a whole swing in each.
        catches: self.catches or self.asks, one of them in each.

        The last order is always the one that was really given. A teacher's word is learned under two names, half and half: as the
        teacher's, and as our own way when it ends well. Our own deeds are learned only under our name, with the mark of their end."""
        import numpy as np
        import torch
        from . import catches as catching, learn, net, swing
        from .house import SEATS
        table = self.swings if swings else catches
        w = np.array([self.size[kind][q[0]] >= length for q in table], float) if swings or table else self.left(kind, length) if only is None else np.where(self.size[kind] >= length, np.isin(np.arange(len(self.size[kind])), only), 0).astype(float)
        if not w.sum():
            return None
        if swings:                              # which swing. Passes come no more often than shots, he makes three times as many
            shot = np.array([len(q) < 5 or q[4] == 6 for q in self.swings])
            w = np.where(shot, w, w * min(1., w[shot].sum() / max(1., w[~shot].sum()))) if w[shot].any() else w
        deeds = kind == "deeds"
        rows = {k: [] for k in ("puck", "body", "flag", "hand", "roles", "body3", "flag3", "time", "remaining", "controls", "mask", "played", "before", "first", *(AFTER if deeds else ()))}
        words, read_keys = [], []
        for j in self.rng.choice(len(w), n, p=w / w.sum()):
            if table:
                j, a, side, seat, *rest = table[j]
            s = self.parts[kind][j]
            most = len(s["puck"]) - length
            t = int(self.rng.integers(most + 1))
            if s.get("shown") and self.rng.random() < .5:       # half of the windows from such a shift have in them what the teacher has shown (CODEX)
                begin, end = s["shown"][self.rng.integers(len(s["shown"]))]
                t = int(np.clip(self.rng.integers(min(begin, end - length), max(begin, end - length) + 1), 0, most))
            if swings:                          # the release stands between the first quarter and the last four words
                t = int(np.clip(a - self.rng.integers(length // 4, length - 4), 0, most))
                words.append((a - t, side, seat))
            elif catches:
                t = catching.start(a, *rest, length, most, self.rng)
                words.append((max(rest[0] - t, 0), rest[1] - t, side, seat))
            elif only is None:
                self.done[kind][j] += length
            for k in ("puck", "time", "remaining", "played", *(AFTER if deeds else ())):
                rows[k].append(s[k][t:t + length])
            for k in ("body", "flag"):
                rows[k].append(s[k][t + 3:t + 3 + length]), rows[k + "3"].append(s[k][t:t + length])
            for k in ("hand", "roles"):
                rows[k].append(np.broadcast_to(s[k], (length, 10)))
            rows["controls"].append(s["played" if deeds else "controls"][t:t + length])
            read_keys.append(s["read_keys"][t:t + length] if not deeds and "read_keys" in s else None)
            if deeds:                           # nothing from a skater who lies on the ice, or falls in the next moment
                lies = s["flag"][t + 3:t + 4 + length, :, 3][:, SEATS] != 0
                rows["mask"].append(s["ours"] & ~(lies[:length] | np.concatenate((lies[1:], lies[-1:]))[:length]) & (~s["not_ours"][t:t + length] if "not_ours" in s else True))
            else:
                rows["mask"].append(s["mask"][t:t + length])
            rows["before"].append(s["played"][t - 1] if t else 0 * s["played"][0]), rows["first"].append(t == 0)
        b = {k: torch.from_numpy(np.stack(v)).to(self.device) for k, v in rows.items()}
        b = SimpleNamespace(**{k: v.float() if v.dtype == torch.int8 else v for k, v in b.items()}, who=torch.zeros((n, 2, 4), dtype=torch.long, device=self.device))
        b.look = lambda: learn.look(b)
        flip = torch.from_numpy(self.rng.random(2 * n) < mirror).to(self.device)
        x, played = learn.unpack(b, flip), learn.team(b.played)
        played = torch.where(flip[:, None, None], played * net.mirror(torch.ones_like(x.obs[0, 0, 0]), torch.ones_like(played[0, 0, 0]))[1], played)
        actual = net.encode(played)
        x.last[1:] = actual[:-1] + 1
        if any(k is not None for k in read_keys):
            none = np.zeros((length, 2, 4), "i1")
            mask = np.stack([k if k is not None else none for k in read_keys])
            source = learn.team(torch.from_numpy(mask).to(self.device))
            # The yaw/pitch/roll labels were produced under the played feet.
            # Use their mirrored tokens in the conditional head, never as new labels.
            x.context = x.tokens.clone()
            x.context[..., 0] = torch.where(source != 0, actual[..., 0], x.tokens[..., 0])
            x.valid_feet = source >= 0
        x.last[0] *= ~b.first.repeat_interleave(2)[:, None, None]
        if deeds:
            x.who, x.luck = (net.WHO.index("Brain") + net.LUCK * x.luck)[..., None].expand(-1, -1, 4), None
        else:
            mine = torch.from_numpy(self.rng.random(2 * n) < .5).to(self.device)
            x.who = torch.where(mine, style("good"), style("teacher"))[:, None].expand(-1, 4)
        if swings:
            x.heavy = learn.team(torch.from_numpy(swing.heavy(length, words, n)).to(self.device))
        elif catches:
            x.heavy = learn.team(torch.from_numpy(catching.heavy(length, words, n)).to(self.device))
        return x


def total(parts):
    """One number for how far a brain is from a lesson, weighed as in learn.py."""
    return parts["feet"] + .5 * (parts["yaw"] + parts["pitch"] + parts["roll"])


def shares(hours):
    """What the next lesson is about, kind -> chance. With the hours our own shifts tell him more than comments on other people's."""
    more = GROW * min(1., hours / 4)
    return SHARES | dict(comments=SHARES["comments"] - more, advice=SHARES["advice"] + more)


def teacher(a):
    """The process that learns. It never waits for a game."""
    import math
    import torch
    from . import free_road, learn, matches, net, swing

    class School(learn.School):
        shelf, more, tried, ways, goal, new_best = None, None, None, None, a.rate, False

        def pace(self, left, young=None):
            """The speed of learning: softly up when it begins, and in the end softly down, so that the last brain is a calm one. left: seconds.
            young: how much of its first lessons a brain has behind it that begins from nothing, 0 to 1."""
            if young is not None:
                self.rate = YOUNG * (.02 + .49 * (1 + math.cos(math.pi * min(1., young))))
                return
            up, down = min(1., (self.now["spent"] - self.now["began"]) / 300), min(1., max(left, 0) / max(60., min(2400., .2 * (a.until - begin))))
            self.rate = self.goal * (up if not a.smoke else 1.) * (.05 + .95 * down)

        def lesson(self, n):
            """People, comments, advice or our own deeds, by the dice. One lesson in four has windows four times as long, as in learn.py."""
            if self.shelf is None:              # the card is measured
                return super().lesson(n)
            long = n >= 8 and self.now["step"] % 4 == 3
            size = (n // 4, 4 * self.length) if long else (n, self.length)
            x, there = None, dict(people=a.people, deeds=a.deeds)
            books = [q for q in (self.shelf, self.more) if q is not None]
            many = [*(len(q.swings) for q in books), len(self.stored[0]) if self.stored else 0]
            often = a.swings * (1 if self.now.get("swung", 0) < a.read * sum(many) else 4)       # when he has read them all so often, only so many that he does not forget
            won = [len(q.catches) for q in books] if a.catches and any(q.catches for q in books) else []
            if a.swings and sum(many) and self.now["step"] % often == 0:
                size, k = (n, self.length), int(self.shelf.rng.choice(len(many), p=[m / sum(many) for m in many]))
                x = books[k].batch("advice", *size, swings=True) if k < len(books) else swing.lesson(self.book, self.stored, *size, self.shelf.rng)
                self.now["swung"], self.now["lessons"]["swings"] = self.now.get("swung", 0) + n, self.now["lessons"].get("swings", 0) + 1
            elif won and self.now["step"] % (hold := a.catches * (1 if self.now.get("caught", 0) < a.read * sum(won) else 4)) == 4 % hold:
                book = books[int(self.shelf.rng.choice(len(books), p=[c / sum(won) for c in won]))]
                x = book.batch("advice", n, self.length, catches=book.catches)
                self.now["caught"], self.now["lessons"]["catches"] = self.now.get("caught", 0) + n, self.now["lessons"].get("catches", 0) + 1
            elif self.ways and self.now["step"] % a.ways == 2 % a.ways:
                x = free_road.lesson(self.book, self.ways, n, self.length, self.shelf.rng)
                self.now["lessons"]["ways"] = self.now["lessons"].get("ways", 0) + 1
            kinds = {} if x else {k: w for k, w in shares((self.now["spent"] - self.now["began"]) / 3600).items() if there.get(k, True) and (k == "people" or self.shelf.left(k, size[1]).any())}
            if kinds:
                kind = str(self.shelf.rng.choice(list(kinds), p=[w / sum(kinds.values()) for w in kinds.values()]))
                x = None if kind == "people" else self.shelf.batch(kind, *size)
                self.now["lessons"][kind] = self.now["lessons"].get(kind, 0) + 1
            if x is None:
                x = learn.unpack(self.book.batch(*size))
            with self.amp():
                value, parts = learn.loss(self.brain, x, numb=self.numb, rest=self.rest)
            self.scaler.scale(value).backward()
            return parts, int(x.mask.sum())

        def sated(self):
            """Nothing new is there to read, and people's games were half of all lessons. Then waiting is better than learning by heart."""
            n = self.now["lessons"]
            return n.get("people", 0) > .5 * sum(n.values()) + 2000 and not any(self.shelf.left(k, self.length).any() for k in REUSE)

        def surprise(self, which):
            """How far this brain is from the advice of these shifts. Lower is closer."""
            x = self.shelf.batch("advice", 48 if self.cuda else 8, self.length, only=list(which))
            return None if x is None else self.away(x)

        def away(self, x):
            with torch.no_grad(), self.amp():
                parts = learn.loss(self.slow, x, torch.Generator(self.device).manual_seed(0), numb=float(self.numb > 0))[1]     # as he plays
            return {k: float(v) for k, v in parts.items()}

        def news(self):
            """Read what is new. The brain is asked about new shifts before it learns from them."""
            came, there = self.shelf.look()["advice"], len(self.shelf.parts["advice"])
            # after a new start all files are new to this process. Only what he has never read, and only our own shifts, says how well he agrees
            unread = [j for j in range(there - came, there) if self.shelf.names["advice"][j].startswith("advice/") and not self.shelf.done["advice"][j]
                      and not self.shelf.parts["advice"][j]["helped"]]
            n, fresh = len(unread), self.surprise(unread) if unread else None
            if fresh:
                self.now["fresh"] = (self.now["fresh"] + [[n, round(total(fresh), 4)]])[-200:]
                older = self.surprise([j for j in range(max(0, there - came - 200), there) if j not in unread])
                text = lambda q: f"{total(q):.2f} (" + " ".join(f"{k} {q[k]:.2f}" for k in net.HEADS) + ")"
                say(f"{there} shifts with advice, {(self.shelf.size['comments'] > 0).sum()} pieces with comments. How far he is from the advice of the {n} new ones, before he learns from them: "
                    + text(fresh) + (f". Of the older ones: {text(older)}" if older else ""))

        def recent(self, shifts=26):
            """That distance for the newest round."""
            much = found = 0
            for n, v in self.now["fresh"][::-1]:
                if found < shifts:
                    much, found = much + n * v, found + n
            return much / found if found >= shifts // 2 or a.smoke and found else None

        def judge(self):
            """A check that costs nothing: people's games that nobody learns from, and the newest shifts before he learned from them.
            Keeps the best brain, and goes back to it when the learning goes the wrong way."""
            now = dict(step=self.now["step"], people=total(self.now["log"][-1]["numb" if self.numb else "hidden"]), advice=self.recent())
            best = self.now.get("best")
            over = lambda k: now[k] / best[k] if best and now[k] is not None and best[k] else 1.
            text = f"check games {now['people']:.3f}" + (f", newest round {now['advice']:.3f}" if now["advice"] else "") + ", lower is closer"
            self.now["bad"] = self.now.get("bad", 0) + 1 if over("people") > WORSE or over("advice") > STRANGE else 0
            if not now["people"] < 1e9 or self.now["bad"] >= 2:
                return self.back(text + (f", at the best brain {best['people']:.3f}" + (f" and {best['advice']:.3f}" if best["advice"] else "") if best else ""))
            self.now["worse"] = over("people") > WARN or over("advice") > STRANGE
            if not best or best["advice"] is None and now["advice"] is not None or now["people"] + (now["advice"] or 0) < best["people"] + (best["advice"] or 0):
                self.now["best"], self.new_best = now, True
            say(text + (f". WORSE THAN AT THE BEST BRAIN by {max(over('people'), over('advice')) - 1:.0%}" if self.now["worse"] else "")
                + f". The best brain so far: step {self.now['best']['step']}")

        def back(self, why):
            """The best state once more, with half the speed."""
            path, step = self.out / "best.pt", self.now["step"]
            self.goal, self.now["skipped"], self.now["bad"] = self.goal / 2, 0, 0
            if not path.exists():
                return say(f"SUMMARY THE LEARNING GOES THE WRONG WAY ({why}) and there is no better state yet. On with half the speed")
            s = torch.load(path, map_location="cpu", weights_only=True)
            for k in ("brain", "slow", "opt", "scaler"):
                getattr(self, k).load_state_dict(s[k])
            old = json.loads(s["now"])
            self.shelf.recall(old["shelf"])     # what he has forgotten now, he may read again
            self.now.update(step=old["step"], fresh=old["fresh"], back=self.now.get("back", 0) + 1, worse=False)
            say(f"SUMMARY THE LEARNING WENT THE WRONG WAY ({why}). Back from step {step} to step {self.now['step']}, on with half the speed")

        def publish(self):
            """The state to go on from and the newest brain. It plays as the teachers say, unless somebody asks for another way."""
            if not self.now.get("named"):       # the two new ways to play begin as the house player's way
                with torch.no_grad():
                    for q in (self.brain, self.slow):
                        for name in ("teacher", "Brain"):
                            q.whose.weight[net.WHO.index(name)] = q.whose.weight[net.WHO.index("house")]
            self.now.update(named=True, shelf=self.shelf.remember(), goal=self.goal)
            self.keep()
            self.slow.style, self.slow.shooter = style("teacher"), part         # the shooter goes into the files and never into the lessons
            net.save(self.slow, a.folder / "newest.npz", step=self.now["step"], decisions=self.now["read"], minutes=round(self.now["spent"] / 60, 1), advice=len(self.shelf.parts["advice"]))
            self.slow.shooter = None
            if self.new_best:
                copy(self.state, self.out / "best.pt"), copy(a.folder / "newest.npz", a.folder / "best.npz")
                self.new_best = False
            write(a.folder / "verdict.json", dict(last=self.now["step"], best=self.now.get("best", {}).get("step"), worse=self.now.get("worse", False)))

    def whole(path, look):
        """What is in a file, or nothing if it is not there or only half there."""
        try:
            return look(path)
        except Exception as e:
            if path.exists():
                say(f"SUMMARY {path.name} in {path.parent.name} cannot be read ({type(e).__name__}), I go on without it")

    out, begin, first, part = a.folder / "brain", time.time(), a.tonight / "brain", None
    if a.shooter:
        from . import shooter
        part = shooter.load()
    out.mkdir(exist_ok=True)
    settings, state = lambda p: dict(net.load(p).config), lambda p: torch.load(p, map_location="cpu", weights_only=True)["now"]
    came = ""                                   # with a brain of the last night, that plays at once
    if not whole(out / "state.pt", state):      # the first start: what the first run left. After a broken state: the best one
        (out / "state.pt").unlink(missing_ok=True)
        if whole(out / "best.pt", state):
            copy(out / "best.pt", out / "state.pt")
        else:
            # the brain that played the exam of that night and went home, not a later and worse one (CLAUDE-BREAKER)
            good = read(a.tonight / "verdict.json").get("exam") == "best" and whole(first / "best.pt", state) and whole(a.tonight / "best.npz", settings)
            source = first / ("best.pt" if good else "state.pt")
            for name, path, look in (("brain.npz", a.tonight / "best.npz" if good else first / "brain.npz", settings), ("state.pt", source, state)):
                if whole(path, look):
                    write(out / "came.json", dict(step=json.loads(whole(source, state) or "{}").get("step"), night=a.tonight.name))
                    copy(path, out / name)
                    came = f"It is the {'best' if good else 'last'} brain of {a.tonight.name}. "
    size = whole(out / "brain.npz", settings) or whole(a.folder / "newest.npz", settings)
    weights = None if (out / "state.pt").exists() or not size else next(q for q in (whole(out / "brain.npz", net.load), whole(a.folder / "newest.npz", net.load)) if q).state_dict()
    if weights:
        weights = {k: v for k, v in weights.items() if not k.startswith("shooter.")}
    if getattr(a, "blade_gap", False):
        spec = size or a.size or ("middle" if torch.cuda.is_available() else "small")
        size = dict(net.SHAPES[spec] if isinstance(spec, str) else spec, feedback=True)
    s = School(a.lessons_shown, out, 1e9, a.memory_gb, a.device or None, windows=a.windows, length=a.length, rate=a.rate, seed=a.seed, size=size or a.size or None,
               say=lambda text, flush=True: say(text), numb=a.numb, rest=a.rest)
    if weights:                                 # a brain without its state: the learning begins anew from there
        say("There is a brain and no state to go on from, so I begin with its weights")
        for q in (s.brain, s.slow):
            q.load_state_dict(net.grown(weights, q.state_dict()))
        s.now["spent"] = 60. * a.first
    holds = s.fit() if s.cuda and not a.windows else 0

    def small():
        """A quarter of what the card can hold: new shifts are few, so they shall give many small lessons and not some big ones."""
        if holds:
            s.now["windows"] = s.now["fit"] = max(16, holds // 4)
            say(f"The card holds {holds} windows of {a.length} decisions, a lesson has {s.now['windows']} from now on")

    if not s.cuda and not a.smoke:              # a card checks more moments than this
        s.quiz = [s.exam.batch(8, a.length) for _ in range(6)]
    if came or read(out / "came.json").get("step", -1) == s.now["step"]:        # another night has taught this brain. Here its lessons, its best state and its speed begin anew
        for k in ("lessons", "fresh", "shelf", "began", "goal", "best", "bad", "worse", "back", "skipped", "swung", "caught"):
            s.now.pop(k, None)
    s.now = dict(lessons={}, fresh=[], shelf={}, began=s.now["spent"], goal=a.rate) | s.now
    s.goal, base = s.now["goal"], s.now["spent"]
    new = not (came or weights or s.now.get("named")) and base < 60 * a.first
    counted = {k: {f"{a.tonight.name}-{n}" if n.startswith("answers/") else n: d for n, d in v.items()} for k, v in s.now["shelf"].items()}   # the older names
    s.shelf = Shelf(dict(advice=[*(q / n for q in earlier(a) for n in ("answers", "advice")), a.folder / "advice"], comments=[*(q / "comments" for q in earlier(a)), a.folder / "comments"]),
                    s.device, counted, a.seed + s.now["step"], a.pond or a.smoke, home=a.folder, out=[*(["loose"] if a.loose == "link" else []), *([] if a.road else ["roads"])],
                    lasts=round(30 * a.link_lasts))
    if (a.swings or a.catches) and a.more:
        s.more = Shelf({}, s.device, {}, a.seed + 1, out=s.shelf.out, lasts=s.shelf.lasts)
        try:                                    # the first time it fetches three files, 97 MB
            say(f"{matches.fill(s.more, a.more)} shifts of LEVEL's matches hold {len(s.more.swings)} whole shots and passes of the house player, and {len(s.more.catches)} whole ways of Link and Pickup to a loose puck")
        except Exception as e:
            say(f"SUMMARY LEVEL's matches cannot be read ({type(e).__name__}: {str(e)[:80]}), I learn without them")
    s.stored, s.asked = swing.stored(s.book, never=("stock-",), T=a.length), swing.quiz(s.exam)
    s.ways = free_road.good(s.book, a.length) if a.ways else None
    if a.catches and s.more and s.more.asks:    # the same windows every time, and only the words of the catch
        s.tried = s.more.batch("advice", len(s.more.asks), a.length, mirror=0, catches=s.more.asks)
        s.tried.mask, s.tried.heavy = s.tried.mask & (s.tried.heavy > 1), None
    s.news()
    here, begin = base, time.time()             # reading all these files was no learning, also not after a stop (CLAUDE-BREAKER)
    if a.numb:                                  # since when he has to do without the feeling of his stick
        s.now.setdefault("blind", here)
    begins = max(60 * a.first * new, s.now["blind"] + 60 * a.warm if a.numb else 0)      # from here on he may play, counted like spent
    ready = here >= begins
    say(f"The brain has learned {s.now['step']} steps. {came}" + ("It can play" if ready else f"It learns {(begins - here) / 60:.0f} min before it plays")
        + (f". In {a.numb:.0%} of its lessons it does not feel its own stick on the way to the puck, and it plays that way too" if a.numb else "")
        + (f". In {a.rest:.0%} of these lessons the hidden blade seems to be at rest" if a.numb and a.rest else "")
        + ". The house player's words " + ", ".join(f"{words} are no lesson: {s.shelf.words[k] / max(1, s.shelf.words['all']):.1%}" for k, words in (("loose", "of older shifts at a loose puck, where Link speaks now,"), ("roads", "for a man with a free road")) if k in s.shelf.out)
        + (f". People went {len(s.ways[0]):,} ways to the net on a free road, {s.ways[3]:,} of them from a slow start: one lesson in {a.ways} is about these" if s.ways else "")
        + (". Our own shooter goes with every brain" if part else ""))
    def knows():
        """CLAUDE-DOUBTER's number. When it stands still, nobody has to wait for a shot."""
        if not s.asked:
            return ""
        with s.amp():
            parts, stored, match = s.shelf.parts["advice"], len(s.stored[0]) if s.stored else 0, len(s.more.swings) if s.more else 0
            here = sum("ours" in parts[q] and bool(parts[q]["ours"][side, seat]) for q, _, side, seat, *_ in s.shelf.swings)          # the files of house.py do not say it
            more = stored + match
            shots = sum(q[4] == 6 for book in (s.shelf, s.more) if book for q in book.swings)
            text = (f"swing: the right yaw in the middle of the teacher's shots {swing.knows(s.slow, s.asked, a.numb > 0):.1%} ({len(s.asked[1]) // 3} shots that he has never read). "
                    f"He learns from {len(s.shelf.swings) + more} whole shots and passes, {len(s.shelf.swings) - here} of the house player against us, {here} in our seats, {match} in LEVEL's matches, {stored} published, "
                    f"each read {s.now.get('swung', 0) / max(1, len(s.shelf.swings) + more):.0f} times. {shots} of the first three kinds are shots")
        if s.tried is not None:
            text += (f". way to the puck: {total(s.away(s.tried)):.3f} away from the orders on {len(s.more.asks)} whole ways that he has never read, lower is closer. He learns from {len(s.more.catches)} others, "
                     f"each read {s.now.get('caught', 0) / max(1, len(s.more.catches)):.0f} times")
        say(text)
        return ". " + text

    if not new:
        small()
    elif holds:
        s.now["windows"] = s.now["fit"] = holds
    if ready:
        s.publish()
    kept, mark, alive, idle = time.time(), (time.time(), s.now["read"]), watch(a), 0
    while True:
        end = time.time() >= a.quit or (a.folder / "stop").exists()
        try:
            if not end and s.sated():
                time.sleep(2)
                idle += 2
                s.news()
            elif not end:
                s.pace(a.until - time.time(), s.now["spent"] / (60 * a.first) if s.now["spent"] < 60 * a.first else None)
                s.step()
        except FloatingPointError as e:
            s.back(str(e))
        now = time.time()
        alive()
        s.now["spent"] = base + now - begin
        first_time = not ready and s.now["spent"] >= begins
        if end or first_time or now - kept > a.every:
            if first_time and new:              # from here on he plays, and the shares of the lessons count from here
                small()
                s.now.update(began=s.now["spent"], lessons={})
            ready |= first_time or end
            s.line((s.now["read"] - mark[1]) / max(now - mark[0], 1e-3))
            s.judge()
            if ready:
                s.publish()
                write(a.folder / "others.json", dict(step=s.now["step"], line=others(s) + knows()))
            else:                               # a stop in the first minutes does not cost them, and life() sees that he learns
                s.now.update(shelf=s.shelf.remember(), goal=s.goal)
                s.keep()
            s.news()
            s.heard, s.lots, kept, mark = {}, 0, time.time(), (time.time(), s.now["read"])
        if end:
            break
    n = {k: int((v > 0).sum()) for k, v in s.shelf.size.items()}
    say(f"SUMMARY learning: {s.now['step']:,} steps, {s.now['read'] / 1e6:.1f} million decisions, {s.now['spent'] / 60:.0f} min on {s.device}, lessons "
        + ", ".join(f"{k} {v:,}" for k, v in s.now["lessons"].items()) + f". Shifts with advice {n['advice']}, with our own deeds {n['deeds']}, pieces with comments {n['comments']}. "
        f"Went back {s.now.get('back', 0)} times, waited {idle / 60:.0f} min for new shifts. Best brain: step {s.now['best']['step']}")
    return 0


def earlier(a):
    """The folders of the runs before: the one that this night begins with, the one that that night began with, and so on, and the first run, which lies beside them."""
    out = [a.tonight]
    while (out[-1] / "advice").exists():
        before = out[-1].parent / (read(out[-1] / "start.json").get("before") or "tonight")
        if before in out:
            break
        out.append(before)
    return out


def others(s):
    """CLAUDE-RIVAL's question: the puck is on his stick and only the others change. Does he do something else?"""
    try:
        try:
            from research.weak_spots import notice
        except ImportError:                     # his page is not there: the smaller test of learn.py
            from . import learn
            r = learn.notice(s.slow, s.quiz[:4], s.amp)
            return "puck on his stick, only the others change. Chance that moves to other keys: " + ", ".join(f"{k} {v['feet']:.0%}" for k, v in r.items())
        return " ".join(str(notice.line(s.slow)).removeprefix("SUMMARY ").split())[:600]
    except Exception as e:                      # a test must not stop the learning
        return f"the test with the others failed: {type(e).__name__}"


# ---- the first process -------------------------------------------------------------------------------------------------

def rows(a):
    out = [read(p) for p in sorted((a.folder / "shifts").glob("[0-9]*.json"))]
    return [r for r in out if r and not r.get("broken")]


men = lambda r, side: 4 if r["lineup"] == "5v5" else int(r["lineup"][2 * side])


def each(part, what, ours=True):
    """Something of the teams for each skater and minute: of the skaters with our brain, or of the house player's."""
    much = time_ = 0
    for r in part:
        for side in (0, 1):
            if (r["ours"] in (PLACES[side], "both")) == ours:
                much, time_ = much + r["teams"][side].get(what, 0), time_ + men(r, side) * r["frames"] / 1800
    return much / time_ if time_ else 0.


def table(part, name):
    """Some lines about some shifts, one for each way to play: our brain against the house player, as the many, as many, and as the few.
    Stuck: a skater holds a key and does not move (exam.jammed). Turns: of the drive key, right round. The last line: the way of this night
    against that of the control shifts (draws)."""
    mean = lambda x: sum(v * n for v, n in x) / max(1, sum(n for _, n in x))
    out = []

    def same(part, places):
        """Our share of the teacher's keys at these places, and the share of one key held for ever."""
        if not all("held" in r for r in part):  # a night from before 30 December, 10:00
            return f"{mean([(r['keys'], r['moments']) for r in part if r['moments']]):.1%}"
        most = Counter()
        for r in part:
            for q in places:
                most.update(r["held"][q])
        n = sum(r["same"][q][1] for r in part for q in places)
        return f"{sum(r['same'][q][0] for r in part for q in places) / n:.1%} ({'one key held for ever ' * (len(places) == 2)}{max(most.values()) / n:.1%})" if n else "no moments"
    # our man has the puck from the first moment there, so these shifts count in their own line and with the help, and nowhere else (CLAUDE-REFEREE)
    roads, part = ([r for r in part if (r.get("kind") == "road") == yes] for yes in (True, False))
    for way in WAYS:
        here = [r for r in part if r["way"] == way and not r.get("old") and not r.get("helped")]
        if not here:
            continue
        near = [(r["stick"], r["near"]) for r in here if r["stick"] is not None]
        text = [f"{name} {'played like the teacher' if way == 'teacher' else 'played in his own good way'}: same keys as the teacher {same(here, (0, 1))}, at the puck {same(here, (1,))}, away from it {same(here, (0,))}, stick {mean(near):.1f} degrees off, "
                f"stuck {each(here, 'jam'):.1f} s a minute for each skater (house player {each(here, 'jam', False):.1f}), "
                f"{each(here, 'turns') / 60:.1f} turns of his drive key a second ({each(here, 'turns', False) / 60:.1f})"]
        duel = [(r, int(r["ours"] == "blue")) for r in here if r["ours"] != "both"]
        for word, fits in (("more men", lambda a, b: a > b > 0), ("even", lambda a, b: a == b), ("fewer", lambda a, b: a < b), ("nobody against him", lambda a, b: b == 0)):
            pairs = [(r["teams"][k], r["teams"][1 - k]) for r, k in duel if fits(men(r, k), men(r, 1 - k))]
            both = lambda q, digits=0: "-".join(f"{sum(t[j][q] for t in pairs):.{digits}f}" for j in (0, 1))
            here_ = [r for r, k in duel if fits(men(r, k), men(r, 1 - k))]
            if pairs:
                minutes = sum(r["frames"] for r in here_) / 1800
                puck = "-".join(f"{sum(t[j]['controlTicks'] for t in pairs) / 100 / minutes:.1f}" for j in (0, 1))
                text.append(f"{word} ({len(pairs)}) goals {both('gf')} shots {both('shots')} chance {both('chance', digits=1)} passes {both('transfers')} puck {puck} s a minute, "
                            f"stuck {each(here_, 'jam'):.1f}-{each(here_, 'jam', False):.1f} s a minute for each skater")
        out.append(" | ".join(text))
    plain, lent = ([r for r in part if not r.get("old") and bool(r.get("helped")) == h] for h in (False, True))
    if plain:
        what = lambda ours: ", ".join(f"{sum(r['teams'][k][q] for r in plain for k in (0, 1) if (r['ours'] in (PLACES[k], 'both')) == ours)} {word}" for q, word in (("shots", "shots"), ("transfers", "passes")))
        long = lambda ours: sum(r["frames"] for r in plain for k in (0, 1) if (r["ours"] in (PLACES[k], "both")) == ours) / 1800
        out.append(f"{name} BY HIMSELF, {len(plain)} shifts without help: {what(True)} in {long(True):.0f} minutes. House player in the same shifts: {what(False)} in {long(False):.0f} minutes. "
                   f"In 26 shifts of 30 s ours would be {26 * sum(r['teams'][k][q] for r in plain for q in ('shots', 'transfers') for k in (0, 1) if r['ours'] in (PLACES[k], 'both')) / (sum(r['frames'] for r in plain) / 900):.1f} together")
        if any("loose" in r for r in plain):
            came = lambda i: "{} times, had it within half a second {} times, blade above 15 cm all the while {} times".format(*(sum(r["loose"][i][q] for r in plain if "loose" in r) for q in range(3)))
            out.append(f"{name} without help he came to a loose puck {came(0)}. The house player {came(1)}")
        play = [r["questions"] for r in plain if "questions" in r]
        if play:                                # run 1: 7 of 24, the house player 27 of 41
            go = lambda who: " of ".join(str(sum(q[who].get("go", [0, 0])[i] for q in play)) for i in (0, 1))
            out[-1] += f". With the puck and a free road to the net he went there in {go(0)} cases, the house player in {go(1)}"
        if any("big" in r for r in plain):
            big = lambda i, j: sum(r["big"][i][j] for r in plain if "big" in r)
            out[-1] += f". With the puck on his blade he began a big swing {big(0, 0)} times, the teacher in his place {big(0, 1)} times. The house player {big(1, 0)} times"
        own = [q for r in plain for q in r.get("own", ())]
        if own:                                 # shooter.py: a part of our brain with its own die
            shot = [target for _, kind, target in own if kind == "shot"]
            out[-1] += f". His own shooter began {len(own)} swings by himself: {len(shot)} became shots, {sum(shot)} on target, {sum(kind == 'pass' for _, kind, _ in own)} became passes"
    if roads:
        free = [[r["road"] for r in roads if r.get("road") is not None and bool(r.get("helped")) == h] for h in (False, True)]
        own = [r["teams"][k] for r in roads if not r.get("helped") for k in (0, 1) if r["ours"] == PLACES[k]]
        out.append(f"{name} from a free road to the net, {len(roads)} shifts of {ROAD} s: he went there by himself in {sum(free[0])} of {len(free[0])}, with the teacher in {sum(free[1])} of {len(free[1])}. "
                   f"By himself {sum(t['shots'] for t in own)} shots, {sum(t['transfers'] for t in own)} passes, {sum(t['gf'] for t in own)} goals there")
    lent += [r for r in roads if r.get("helped")]
    if lent:
        begun, whole = (sum(r["swings"][i] for r in lent) for i in (0, 1))
        far, close = (sum(r["swings"][i] for r in plain if "swings" in r) for i in (0, 1))
        out.append(f"{name} with help, {len(lent)} shifts: the teacher began {begun} shots and passes in our seats, {whole} are whole lessons (without help {close} of {far}). "
                   + (f"That is {whole / begun:.0%}: " + ("enough, 80% was wanted. " if whole >= .8 * begun else "too few to say anything. " if begun < 10 else "80% was wanted. " if whole >= .5 * begun
                      else "UNDER 50%. Please press Ctrl+C (no file stop, that begins the exam) and type the same line with --no-help. ") if begun else "") +
                   f"He gave {sum(r['given'][0] for r in lent)} orders for them and {sum(r['given'][1] for r in lent)} on a free road to the net")
    new, old = plain, [r for r in part if r.get("old")]
    if new and old:
        two = lambda f, form: " against ".join(f"{f(q):{form}}" for q in (new, old))
        ways = ("on the way to the puck he does not feel his own stick, as in this night, against with that feeling" if new[-1].get("blind")
                else "orders drawn as in this night (nearly always the likeliest, last order hidden) against the old way")
        out.append(f"{name} {ways}, {len(new)} and {len(old)} shifts: "
                   f"same keys {two(lambda q: mean([(r['keys'], r['moments']) for r in q if r['moments']]), '.0%')}, stuck {two(lambda q: each(q, 'jam'), '.1f')} s a minute for each skater, "
                   f"turns {two(lambda q: each(q, 'turns') / 60, '.1f')} a second, puck {two(lambda q: each(q, 'controlTicks') / 100, '.1f')} s a minute for each skater")
    steered = [r["read"] for r in roads + part if r.get("read") and not r.get("old")]
    if steered:
        from . import planner
        out.append(f"{name} {planner.line(steered)}")
    return out


def rounds(a, told):
    """The table of every round that is complete and has no table yet."""
    size, every = len(CYCLE) * (2 if a.deeds else 1), {}
    for r in rows(a):
        every.setdefault(r["round"], []).append(r)
    for k, part in sorted(every.items()):
        path, first, last_ = a.folder / "rounds" / f"round-{k:03d}.json", (k - 1) * size, min(k * size, a.shifts)
        if not path.exists() and all((a.folder / "shifts" / f"{i + 1:04d}.json").exists() for i in range(first, last_)):
            lines, seen = table(part, f"round {k}, step {part[0]['step']},"), read(a.folder / "others.json").get("line")
            write(path, dict(format="phl.brain.apprentice.v1", round=k, lines=lines, others=seen, shifts=part))
            for line in lines + ([seen] if seen else []):
                told(line)


def commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()[:10] or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def memory():
    """Free memory of the machine in GB. 16 where nobody tells it."""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [(k, ctypes.c_ulong) for k in ("length", "load")] + [(k, ctypes.c_ulonglong) for k in ("total", "free", "pages", "free_pages", "room", "free_room", "more")]

            s = Status(ctypes.sizeof(Status))
            return s.free / 1e9 if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)) else 16.
        with open("/proc/meminfo") as f:
            return int(dict(line.split(":") for line in f)["MemAvailable"].split()[0]) / 1e6
    except Exception:
        return 16.


def label(a):
    """The name that this night carries in everything that goes home. The first folder was called night."""
    return "night-1" if a.folder.name == "night" else a.folder.name


def home(a):
    """The brain that goes home."""
    return a.folder / f"{label(a)}-brain.npz"


def yardstick(a):
    """The folder of CLAUDE-MATCH's yardstick. The house player plays today as in the last night, so a complete one is taken from there."""
    from . import bar, exam
    return next((q / "bar" for q in earlier(a) if (q / "bar").exists() and len(exam.marks(q / "bar")) >= len(bar.plan())), a.folder / "bar")


def chosen(a):
    """Which brain goes home and plays the exam, in words."""
    v = read(a.folder / "verdict.json")
    return f"the best brain (step {v.get('best')}), because the check says that the last one (step {v.get('last')}) is worse," if v.get("exam") == "best" else f"the last brain (step {v.get('last')})"


def summary(a, names):
    """At most LINES lines that can be pasted. Each starts with SUMMARY."""
    from . import exam
    found, all_ = read(a.folder / "found-check.json"), rows(a)
    lost = len(list((a.folder / "shifts").glob("[0-9]*.json"))) - len(all_)
    out = [f"{label(a)}, commit {commit()}" + (". WITHOUT THE GAME" if a.pond else "") + (". SMALL" if a.smoke else ""),
           f"Python {found.get('python')}, PyTorch {found.get('torch')}, {found.get('card', 'NO CARD')}, {found.get('processors')} processors, game {found.get('game', 'not found')}"]
    if a.lessons_shown != "toy":
        from .corpus import choose
        games = len(choose(a.lessons, "people")) if a.lessons.exists() else 0
        out.append(f"Lessons from {games} of the 107 games of people that he may learn from" + (". NOT ALL OF THEM" if games < 100 else ""))
    logs = sorted((a.folder / "logs").glob("learn.old-*.txt"), key=lambda p: int(p.stem.split("-")[-1])) + [a.folder / "logs" / "learn.txt"]
    log = [line for p in logs for line in tonight.tail(p, 100000)]
    if all_:
        took = lambda which: [r["took"] * 900 / max(r["frames"], 1) for r in all_ if which(r)]
        middle = lambda x: f"{sorted(x)[len(x) // 2]:.0f} s" if x else "none"
        out.append(f"{len(all_)} shifts in {all_[-1]['round']} rounds, {lost} broken. A whole shift takes {middle(took(lambda r: r['ours'] != 'both'))} with our brain on one side, "
                   f"{middle(took(lambda r: r['ours'] == 'both'))} on both, the advice {middle([r['asked'] for r in all_])} more. Games side by side: {all_[-1]['games']}")
        begin, hours = min(r["at"] for r in all_), {}
        for r in all_:                          # one part of the table for each hour, eight at most
            hours.setdefault(int((r["at"] - begin) // 3600), []).append(r)
        for h in sorted(hours) if len(hours) < 4 else [min(hours), *sorted(hours)[-2:]]:
            out += table(hours[h], f"hour {h + 1}, step {hours[h][-1]['step']},")
    seen = read(a.folder / "others.json").get("line")
    out += [seen] if seen else []
    steered = [r["read"] for r in sorted(rows(a), key=lambda r: r["shift"]) if r.get("read") and not r.get("old")]
    if len(steered) > 1:                        # does the brain come nearer to the planner? The first shifts against the last ones
        from . import planner
        half = len(steered) // 2
        out.append(f"DOES HE LEARN FROM READ? How near our brain alone would have been to his orders, the same keys and degrees of the stick: in the first {half} shifts {planner.near(steered[:half])}, "
                   f"in the last {half} {planner.near(steered[-half:])}")
    out += [x.split("SUMMARY ", 1)[1] for x in log if "SUMMARY THE LEARNING" in x][-2:] + [x.split("SUMMARY ", 1)[1] for x in log if "SUMMARY learning" in x][-1:]
    out += [x[6:] for x in log if "How far he is" in x][-1:] + [x[6:] for x in log if "The best brain so far" in x][-1:]
    marks = exam.marks(hall(a)) if hall(a).exists() else []
    if marks:
        first = next((m for q in sorted(a.tonight.glob("exam*"), key=lambda q: -q.stat().st_mtime) if (m := exam.marks(q))), [])
        ways, now = {r.get("way", {}).get("name", "odd") for r in first}, draws(read(a.folder / "start.json").get("numb", 0))[0]
        out += [f"exam: {chosen(a)} in every place of its side against the house player, {len(marks)} shifts" + ", WITH READ AT THE PUCK: CODEX's planner played the one man of ours who had it or nearly had it"
                * any(r.get("way", {}).get("hands") for r in marks),
                f"In this exam he never sees his last order{', does not feel his own stick on the way to the puck' * bool(now.get('numb'))} "
                f"and draws his keys at heat {now['heat'][0]}, as in the night. " + (
                    "" if len(ways) != 1 else "In run 1 it was heat 1, and he saw it in D02, D04 and D06" if ways == {"odd"} else "In the run before it was the same" if ways == {"blind" if now is NIGHT else "calm"}
                    else f"In the run before he felt his stick, and drew its angles at heat {CALM['heat'][1]}, not {now['heat'][1]:g}" if ways == {"calm"} else ""),
                *exam.told(marks)]
    try:
        from . import bar
        out += bar.lines(yardstick(a))
    except Exception as e:                      # not there, or not ready
        out.append(f"No yardstick here ({type(e).__name__})")
    return ["SUMMARY " + tonight.clean(line, names).encode("ascii", "replace").decode()[:1000] for line in out[:LINES - 2]]


def pack(a):
    """The brain alone, and one file with the tables, the logs, some brains, the last lessons and the exam. Below 95 MB.
    Whatever is broken, the rest gets into the package, and the summary is there before it begins."""
    import zipfile
    names, target, alone_, left = tonight.secrets(), a.folder / f"{label(a)}.zip", home(a), []
    try:
        told = summary(a, names)
    except Exception as e:
        traceback.print_exc()
        told = [f"SUMMARY the summary fell over: {type(e).__name__}. The numbers are in the package"]
    write(a.folder / "SUMMARY.md", "\n".join(told) + "\n")
    texts = [*sorted((a.folder / "rounds").glob("*.json")), *sorted((a.folder / "shifts").glob("*.json")), a.folder / "brain" / "learn.json", a.folder / "found-check.json",
             a.folder / "verdict.json", a.folder / "start.json", *(p for p in sorted((a.folder / "logs").glob("*.txt")) if "setup" not in p.name)]
    brains = sorted((a.folder / "rounds").glob("round-*.npz"))
    big = [alone_, a.folder / "best.npz", *brains[::max(1, len(brains) // 6)]]
    exams = [p for q in (hall(a), a.folder / "bar") for p in sorted(q.rglob("*")) if p.is_file()]

    def text(p):
        """Without the names. A table is opened for that: in a finished JSON text each stroke of a path stands twice."""
        raw = p.read_text(encoding="utf-8", errors="replace")
        return json.dumps(tonight.scrub(json.loads(raw), names), indent=1) if p.suffix == ".json" else tonight.clean(raw, names)

    with zipfile.ZipFile(tonight.part(target), "w", zipfile.ZIP_DEFLATED) as z:
        for p in [*texts, *(p for p in exams if p.suffix == ".json"), *big, *(p for p in exams if p.name == "tape.npz"), *sorted((a.folder / "advice").glob("*.npz"))[:-27:-1]]:
            name = p.relative_to(a.folder).as_posix()
            try:
                if not p.exists():
                    continue
                if p.suffix in (".json", ".txt"):
                    z.writestr(name, text(p))
                elif tonight.part(target).stat().st_size + p.stat().st_size > tonight.SIZE:
                    left.append(f"{name} too big")
                elif p.name == "tape.npz":
                    z.writestr(name, tonight.small(p), zipfile.ZIP_LZMA)
                else:
                    z.write(p, name)
            except Exception as e:              # half a file, or somebody holds it
                left.append(f"{name} {type(e).__name__}")
        z.writestr("SUMMARY.md", "\n".join(told) + "\n")
    tonight.finish(target)
    back = [f"{a.shown}/{p.name} ({p.stat().st_size / 1e6:.1f} MB, SHA-256 {tonight.name_of(p)[:16]})" for p in (alone_, target) if p.exists()]
    told.append("SUMMARY send back " + tonight.clean(", ".join(back), names) + (f". Left out: {len(left)}, {', '.join(left[:3])}" if left else ""))
    write(a.folder / "SUMMARY.md", "\n".join(told) + "\n")
    return 0


def life(a):
    """One line that says when each part last finished something."""
    def ago(paths):
        at = max((p.stat().st_mtime for p in paths if p.exists()), default=None)
        return "never" if at is None else f"{max(0, time.time() - at):,.0f} s ago"

    shifts = sorted((a.folder / "shifts").glob("[0-9]*.json"))
    games = ", ".join(ago(p for p in shifts if (int(p.stem) - 1) % a.of == i) for i in range(a.of))
    comments, own = list((a.folder / "comments").glob("*.npz")), a.folder / "brain" / "brain.npz"
    step = read(a.folder / "verdict.json").get("last") or own.exists() and steps(own)
    wait = "" if (a.folder / "newest.npz").exists() else f". Nobody plays yet, he learns first: {a.warm:g} minutes, or {a.first:g} if he begins from nothing"
    return (f"ALIVE: learner {ago([a.folder / 'newest.npz', a.folder / 'brain' / 'state.pt'])}, step {step or 'unknown'}{wait} | {len(shifts)} shifts, last one of each game {games} | "
            f"{len(comments):,} comments, {ago(comments[-50:])} | {shutil.disk_usage(a.folder).free / 1e9:.0f} GB free")


def wires(a, found, names):
    """The dangerous things first, and small: three steps of learning, then an untrained brain in two games side by side. A loose wire shows
    in the first minutes, not after an hour. False when nobody can learn here."""
    for _ in range(2):                          # a card that is busy for a moment gets a second chance
        wrong = tonight.run(a, "try-learn", ["research.brain.learn", "--smoke", "--out", f"{a.shown}/try-learn", "--memory-gb", a.memory_gb, *(["--device", a.device] if a.device else [])], 8)
        if not wrong:
            break
    else:
        print(f"SUMMARY NOTHING WAS STARTED. Three steps of learning do not work on {found.get('card', 'the processor')}, tried twice. "
              + tonight.clean(" | ".join(tonight.tail(a.folder / "logs" / "try-learn.txt", 8)), names)[-900:])
        return False
    games = lambda i: tonight.run(a, f"try-{i}", ["research.brain.tonight", "--part", "hook", "--folder", f"{a.shown}/try-{i}", *(["--no-game"] if a.pond else [])], 8)
    n = min(2, a.of)
    for _ in range(2):                          # two games that load for the first time may need longer than their limit
        bad = {}
        tests = [Thread(target=lambda i=i: bad.update({i: games(i)}), daemon=True) for i in range(n)]
        for t in tests:
            t.start()
        while any(t.is_alive() for t in tests):
            time.sleep(.2)
        if not any(bad.get(i, "nothing came back") for i in range(n)):
            say(f"Three steps of learning work, and an untrained brain has played in {n} games side by side" + (". Without the game" if a.pond else ""))
            return True
    text = tonight.clean(" | ".join(bad.get(i, "nothing came back") for i in range(n)), names)[:500]
    if n > 1 and not games(n):
        a.of = 1
        write(a.folder / "wires.json", dict(of=1))
        say(f"SUMMARY ONLY ONE GAME AT A TIME WORKS HERE, so one plays: {text}")
    else:
        say(f"SUMMARY THE BRAIN COULD NOT PLAY IN THE GAME: {text}. The learning goes on, and the games are tried again")
        if a.smoke:
            return False
    return True


def beginning(a):
    """How this night began, in start.json: its --numb and --rest, and the rounds of openings that the nights before have played. This one goes on behind them.
    A folder from before this file began with the feeling of the stick. It keeps that, so that all its shifts can be compared."""
    path = a.folder / "start.json"
    if not read(path) and any((a.folder / "shifts").glob("[0-9]*.json")):
        write(path, dict(numb=0., rest=0., skip=0))
    elif not read(path):                        # not there, or without a byte after a power cut
        seen = max((read(p).get("round", 0) for p in (a.tonight / "shifts").glob("[0-9]*.json")), default=0)
        write(path, dict(numb=a.numb, rest=a.rest, skip=seen + read(a.tonight / "start.json").get("skip", 0), before=a.tonight.name))
    began = read(path)
    for k in ("numb", "rest"):
        if began.get(k, 0.) != getattr(a, k):
            say(f"This night began with --{k} {began.get(k, 0.):g} and keeps to it. Take another --folder for --{k} {getattr(a, k):g}")
            setattr(a, k, began.get(k, 0.))
    a.skip = began["skip"]


class Voice:
    """Stands in for the output of the first process. A window that somebody has clicked into, or a pipe that nobody reads any more, stops
    whoever writes into it. So one thread writes there, and everybody else goes on. Every line also goes into logs/first.txt."""

    def __init__(self, out, path):
        self.out, self.lines, self.encoding = out, Queue(), "utf-8"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a", encoding="utf-8")
        Thread(target=self.speak, daemon=True).start()

    def speak(self):
        while True:
            text = self.lines.get()
            try:
                self.out.write(text)
                self.out.flush()
            except (OSError, ValueError):       # nobody is there any more
                pass
            self.lines.task_done()

    def write(self, text):
        try:
            self.file.write(text)
            self.file.flush()
        except (OSError, ValueError):           # a full disk
            pass
        self.lines.put(text)
        return len(text)

    def flush(self):
        pass

    def done(self, seconds):
        """True when everything has been said."""
        end = time.monotonic() + seconds
        while self.lines.unfinished_tasks and time.monotonic() < end:
            time.sleep(.05)
        return not self.lines.unfinished_tasks


def together(a):
    """Starts everything, starts again what fell over, writes the tables, and ends with the clock."""
    try:
        from phl_brains.ctu import house
        house.load()
    except ValueError as error:
        if a.smoke:                             # a machine without the game has no house player either
            print(f"SUMMARY {error} So nobody can teach or play here, and nothing was tried")
            return 0
    if not (a.smoke or a.tonight == (ROOT / "local/tonight").resolve() or any((q / "brain" / n).exists() for q in (a.folder, a.tonight) for n in ("state.pt", "brain.npz"))):
        print(f"SUMMARY NOTHING WAS STARTED. There is no brain in --tonight {a.tonight.name} (brain/state.pt or brain/brain.npz). Is this the name of the folder of the last night?")
        return 1
    if not a.smoke and (a.tonight / "lock").exists():
        try:
            tonight.lock(a.tonight).close()
        except SystemExit:
            print("SUMMARY The first run (research.brain.tonight) still runs. Type this line again when it has ended")
            return 1
    for name in ("rounds", "shifts", "advice", "comments", "logs"):
        (a.folder / name).mkdir(parents=True, exist_ok=True)
    held, clock, halt = tonight.lock(a.folder), a.folder / "clock.json", a.folder / "stop"
    if os.name == "nt":                         # ask Windows to stay awake as long as this process lives, as in tonight.py. It changes no setting
        import ctypes
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        except (AttributeError, OSError, ValueError, ctypes.ArgumentError):
            say("Windows may fall asleep in between. The same line goes on afterwards")
    free = shutil.disk_usage(a.folder).free / 1e9
    if free < 12 and not a.smoke:
        say(f"SUMMARY ONLY {free:.0f} GB ARE FREE on this disk. A night writes about 6 GB")
    spent, a.until, a.kids, quit_, trouble = read(clock).get("minutes", 0.), time.monotonic() + 1e6, [], [], []
    halt.unlink(missing_ok=True)
    begin, names, complaint = time.monotonic(), tonight.secrets(), ""
    told = begin

    def tick():
        """The clock of the night. The other processes end themselves when it stands still for five minutes, so nothing else may stop this thread."""
        while True:
            try:
                write(clock, dict(minutes=round(spent + (time.monotonic() - begin) / 60, 2)))
            except OSError:
                pass
            time.sleep(1 if a.smoke else 15)

    Thread(target=tick, daemon=True).start()
    wrong = tonight.run(a, "check", ["research.brain.tonight", "--part", "check", "--folder", a.shown], 8)
    found = read(a.folder / "found-check.json")
    if not a.pond and "card" in found and "game" not in found:
        say("The isolated copy of the game is not there. I make it with python -m phl_brains match setup, as in SANDBOX.md")
        tonight.run(a, "setup", ["phl_brains", "match", "setup"], 15)
        tonight.run(a, "check", ["research.brain.tonight", "--part", "check", "--folder", a.shown], 8)
        found = read(a.folder / "found-check.json")
    if "torch" not in found or not a.pond and ("card" not in found or "game" not in found):
        what = "no PyTorch" if "torch" not in found else "no card that PyTorch can use" if "card" not in found else "no copy of the game"
        print(f"SUMMARY There is {what} here, so nothing runs. {tonight.clean(wrong, names)[:300]}")
        return 1
    many, room = found.get("processors") or 4, memory()
    a.of = a.of or max(1, min(4, many // 4, int((room - 6) // 2.5)))                # a game with its brains needs a good two processors and 2 GB
    commenting = a.comments if a.comments >= 0 else max(1, min(8, many - 4, int((room - 5 - 2.5 * a.of) // .7)))
    if "card" in found and not a.device:        # on the card or not at all. A quiet move to the processor would look like a result
        a.device = "cuda"
    if not any((a.folder / "shifts").glob("[0-9]*.json")) and not wires(a, found, names):
        return 1
    beginning(a)
    single = read(a.folder / "wires.json").get("of") == 1
    a.of = 1 if single else a.of
    test = 0 if a.no_exam else min(.3 * a.limit_minutes, 8 + 56 * .7 / a.of)       # 56 shifts. With two games they took 17 minutes, the pack too
    brain, alone_ = a.folder / "newest.npz", home(a)
    left = a.limit_minutes - spent - (time.monotonic() - begin) / 60 - test - (0 if a.smoke else 5)
    if alone_.exists() and left < 5:            # the exam had begun already. The same line with more minutes goes on playing and learning
        left = 0
    end = time.time() + 60 * left
    common = ["--folder", a.shown, "--tonight", a.tonight, "--lessons", a.lessons_shown, "--memory-gb", a.memory_gb, "--windows", a.windows, "--length", a.length, "--rate", a.rate,
              "--seed", a.seed, "--shifts", a.shifts, "--seconds", a.seconds, "--every", a.every, "--first", a.first, "--until", f"{end:.0f}",
              "--numb", a.numb, "--rest", a.rest, "--warm", a.warm, "--skip", a.skip, "--swings", a.swings, "--catches", a.catches, "--more", a.more or "none", "--ways", a.ways, "--read", a.read, "--loose", a.loose,
              "--link-lasts", a.link_lasts, *(["--blade-gap"] if a.blade_gap else []), *(["--hands", a.hands] if a.hands else []),
              *(f"--{k}" for k in ("pond", "smoke", "road", "shooter") if getattr(a, k)), *([] if a.deeds else ["--no-deeds"]), *([] if a.help else ["--no-help"]), *(["--device", a.device] if a.device else []), *(["--size", a.size] if a.size else [])]
    me = lambda part, *more: ["research.brain.apprentice", "--part", part, *more, *([] if "--games" in more else ["--games", a.of]), *common]

    def lessons():
        """How many of people's games are there that this version can read."""
        from .corpus import choose
        return len(choose(a.lessons, "people")) if a.lessons_shown != "toy" and a.lessons.exists() else 0

    over = lambda: bool(quit_) or halt.exists() or time.time() > end - 1
    ready = []                                  # the lessons are there

    def again(name, argv, wait=lambda: True, most=1000):
        """Keep one process alive until the end. It gives up only when most starts in a row lived shorter than ten minutes."""
        tries = 0
        while True:
            while not over() and not wait():
                time.sleep(1)
            if over():
                return
            born = time.time()
            try:
                wrong = tonight.run(a, name, argv(), (end - born) / 60 + 6)
            except Exception as e:              # an old one of the same name still lives, or Windows did not let us start it
                wrong = f"{type(e).__name__} {e}"
            if not wrong or not a.smoke and time.time() > end - 30:
                return
            tries = 1 if time.time() - born > 600 else tries + 1
            trouble.append(f"{name}: {tonight.clean(wrong, names)[:300]}")
            pause = 1 if a.smoke else min(300, 5 * 2 ** tries)
            say(f"SUMMARY {name.upper()} FELL OVER. " + ("The learning goes on with what is there. " if name.startswith("play") else "")
                + (f"Next try in {pause} s. " if tries < most else "I leave it. ") + trouble[-1][:300])
            if tries >= most:
                return
            stop_at = time.time() + pause
            while time.time() < stop_at and not over():
                time.sleep(1)

    def learn():
        few, many_ = (2, len(a.only) - 1) if a.only else (tonight.FEW, 100)     # there are 107 games to learn from. What is there stays
        there = any((q / n).exists() for q in (a.folder / "brain", a.tonight / "brain") for n in ("state.pt", "brain.npz"))
        build = lambda: tonight.run(a, "lessons", ["research.brain.corpus", "build", "--out", a.lessons_shown, "--limit-minutes", 40, *(["--only", *a.only] if a.only else [])], 55)
        if a.lessons_shown != "toy" and few <= lessons() < many_ and there:
            say(f"There are lessons from {lessons()} of people's games and a brain. It plays and learns with them now. The others are made beside it, for the next start")
            Thread(target=build, daemon=True).start()
        elif a.lessons_shown != "toy" and lessons() < many_:
            say(f"There are lessons from {lessons()} of people's games. I make the others, that takes up to 40 minutes")
            wrong = build()
            if lessons() < few:
                say(f"SUMMARY NO LESSONS FROM PEOPLE: {wrong[:200]}")
                if not there:
                    return quit_.append("SUMMARY Neither lessons nor a brain, so nobody can learn")
                common[common.index("--lessons") + 1] = "toy"           # only the advice then
        ready.append(lessons())
        again("learn", lambda: me("learn"), most=2 if a.smoke else 1000)

    def helpers():
        """CLAUDE-RIVAL's comments on people's games, on the processors that are left, and CLAUDE-MATCH's yardstick. Without them nothing else changes."""
        while not ready and not over():
            time.sleep(1)
        n = commenting
        if not HERE.joinpath("comments.py").exists():
            say("comments.py is not there, so nobody comments on people's games")
        elif n and ready and ready[0]:
            say(f"{n} processes comment on people's games")
            for i in range(n):
                Thread(target=again, daemon=True, args=(f"comments-{i}", lambda i=i: ["research.brain.comments", "--out", f"{a.shown}/comments", "--lessons", a.lessons_shown, "--turn", i, "--of", n, "--seed", crc32(label(a).encode()) % 9973 if label(a) != "night-1" else 0,
                                                                                     "--until", f"{end:.0f}", "--loose", a.loose, "--link-lasts", a.link_lasts]), kwargs=dict(most=3)).start()
        if not HERE.joinpath("bar.py").exists():
            say("bar.py is not there, so there is no yardstick")
        elif single:
            say("Only one game at a time works here, so there is no yardstick beside it")
        elif yardstick(a) != a.folder / "bar":
            say(f"The yardstick of {a.tonight.name} is complete, so nobody plays it again")
        elif not a.smoke:
            for _ in range(2):                  # it ends without an error only when all of its 48 shifts are there
                room = min(60., (end - time.time()) / 60)
                try:
                    wrong = room > 1 and not over() and tonight.run(a, "bar", ["research.brain.bar", f"{a.shown}/bar", "--minutes", f"{room:.0f}", *(["--no-game", "--seconds", a.seconds] if a.pond else [])], room + 5)
                except Exception as e:
                    wrong = f"{type(e).__name__} {e}"
                if wrong:
                    say(f"The yardstick is not complete. {tonight.clean(wrong, names)[:200]}")

    learner = Thread(target=learn, daemon=True)
    players = [Thread(target=again, args=(f"play-{i}", lambda i=i: me("play", "--turn", i), brain.exists, 2 if a.smoke else 1000), daemon=True) for i in range(a.of)]
    try:
        if left > 0:
            say(f"Until {time.strftime('%H:%M', time.localtime(end))} the brain plays and learns, {a.of} games side by side ({many} processors, {room:.0f} GB of memory free), then its exam. "
                f"{spent:.0f} min are done already")
            for t in (learner, Thread(target=helpers, daemon=True), *players):
                t.start()
        while any(t.is_alive() for t in (learner, *players)) and time.time() < end + 400:
            for _ in range(1 if a.smoke else 20):
                if any(t.is_alive() for t in (learner, *players)):
                    time.sleep(1)
            try:
                rounds(a, say)
                if time.monotonic() - told > (300 if time.monotonic() - begin < 1500 else 900):
                    told = time.monotonic()
                    say(life(a))
            except Exception as e:              # a full disk, or somebody holds a file. The others work on
                if repr(e) != complaint:
                    complaint = repr(e)
                    say(f"SUMMARY THE TABLES CANNOT BE WRITTEN, the rest goes on: {tonight.clean(complaint, names)[:200]}")
            if not any(t.is_alive() for t in players) and not halt.exists() and all((a.folder / "shifts" / f"{k + 1:04d}.json").exists() for k in range(a.shifts)):
                say("All shifts are played")
                halt.touch()
        for line in quit_:
            print(line, flush=True)
        for p in a.kids:                        # the yardstick or a comment that is not ready. Nothing plays on behind the exam
            if p.poll() is None:
                tonight.stop(p)
        marks = []
        if brain.exists():
            from . import exam
            seen = read(a.folder / "verdict.json")
            better = seen.get("worse") and (a.folder / "best.npz").exists()
            chosen_ = a.folder / "best.npz" if better else brain
            if tonight.learned(alone_) != tonight.learned(chosen_):     # another brain than in the exam before, if there was one
                copy(chosen_, alone_)
            write(a.folder / "verdict.json", {**seen, "exam": "best" if better else "last"})
            if test:
                say(f"{chosen(a)} plays its exam")
                a.until = time.monotonic() + 60 * (test + 30)

                def one(i, of):
                    try:
                        x = tonight.run(a, f"exam-{i}", me("exam", "--turn", i, "--games", of, "--minutes", test), test + 5)
                    except Exception as e:
                        x = f"{type(e).__name__} {e}"
                    if x:
                        trouble.append(f"exam: {tonight.clean(x, names)[:300]}")

                rooms = [Thread(target=one, args=(i, a.of), daemon=True) for i in range(a.of)]
                for t in rooms:
                    t.start()
                while any(t.is_alive() for t in rooms):
                    time.sleep(1)
                marks = lambda: exam.marks(hall(a)) if hall(a).exists() else []
                want = 2 if a.smoke else len(exam.plan())
                if len(marks()) < want:
                    one(a.of, 1)                # what is missing, one after the other
                marks = marks()
                if len(marks) < want:
                    say(f"SUMMARY THE EXAM HAS ONLY {len(marks)} OF {want} SHIFTS. " + " | ".join(x for x in trouble if x.startswith("exam"))[-600:])
        for name in ("SUMMARY.md", f"{label(a)}.zip"):          # what an earlier start sent home never looks like the result of this one
            if (a.folder / name).exists():
                try:
                    os.replace(a.folder / name, a.folder / "-before.".join(name.rsplit(".", 1)))
                except OSError as e:
                    say(f"SUMMARY {name} of an earlier start is still open somewhere ({type(e).__name__}). Please look at the time of the file")
        wrong = tonight.run(a, "8-pack", me("pack"), 20)
    except KeyboardInterrupt:
        quit_.append("stopped")
        say("Stopped. The same line goes on from here")
        time.sleep(3)
        raise SystemExit(1) from None
    for line in tonight.tail(a.folder / "SUMMARY.md", LINES, "SUMMARY") if (a.folder / "SUMMARY.md").exists() else []:
        print(line, flush=True)
    if wrong:
        print(f"SUMMARY THE PACK FAILED: {tonight.clean(wrong, names)[:600]}", flush=True)
    held.close()
    if a.smoke and (trouble or wrong):
        print("SUMMARY SOMETHING FAILED: " + " | ".join([*trouble, wrong])[:900])
        return 1
    return 0 if rows(a) and not wrong and (marks or not test) else 1


def hall(a):
    """The folder of the exam of the brain that goes home. Every brain has its own."""
    return a.folder / f"exam-{tonight.learned(home(a))}"


def last(a):
    """The exam of MATCH, 56 shifts, with the brain that goes home, his orders drawn as in the night. Several processes share the shifts."""
    from . import exam
    shifts = ([("4v1", "D01", 0), ("1v1", "D01", 1)] if a.smoke else exam.plan())[a.turn % a.of::a.of]
    now = draws(a.numb)[0]
    if a.hands:
        now = {**now, "hands": a.hands}
    done = exam.play(hall(a), home(a), shifts, seconds=a.seconds, minutes=a.minutes, game=not a.pond, way=next((k for k, v in exam.WAYS.items() if v == now), dict(name="blind", **now)))
    return 0 if done == len(shifts) else 1


def main(argv=None):
    for out in (sys.stdout, sys.stderr):        # an old Windows window does not know every character
        if hasattr(out, "reconfigure"):
            out.reconfigure(errors="replace")
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--folder", "--out", dest="folder", type=Path, default=Path("local/night"))
    p.add_argument("--limit-minutes", type=float, default=480, help="for everything together, also over several starts")
    p.add_argument("--memory-gb", type=float, default=8, help="limit for the memory of the card")
    p.add_argument("--games", dest="of", type=int, default=0, help="games side by side. Without it one for every four processors, four at most")
    p.add_argument("--tonight", type=Path, default=Path("local/tonight"), help="the folder of the first run: a brain to begin with and its answers")
    p.add_argument("--lessons", type=Path, default=Path("local/lessons"), help="the folder of corpus.py, or the word toy")
    p.add_argument("--pond", action="store_true", help="play in the pond, a model of the game")
    p.add_argument("--smoke", action="store_true", help="some shifts of two seconds in the pond, some steps of learning, everything else in small")
    p.add_argument("--no-exam", action="store_true")
    p.add_argument("--no-help", dest="help", action="store_false", help="the teacher never takes a seat of our brain (helper.py)")
    p.add_argument("--blade-gap", action="store_true", help="Add the actual puck-to-blade error and closing speed alongside the masked approach pose")
    p.add_argument("--numb", type=float, default=.9, help="the part of the lessons in which he does not feel his own stick on the way to the puck. He then plays that way too. 0: as in run 2")
    p.add_argument("--rest", type=float, default=.5, help="the part of those lessons in which his hidden blade seems to be at rest. 0: always where it ought to be, as in play")
    p.add_argument("--loose", choices=("link", "house"), default="link", help="whose word counts for the nearest man at a loose puck. link: 23 of 100 more pucks in the real game (LEVEL-1)")
    p.add_argument("--link-lasts", type=float, default=.3, help="for how many seconds Link's word lasts when the man has the puck. In LEVEL-1 it was 0.3 s")
    p.add_argument("--road", action="store_true", help="the house player takes the seat of our man at every free road to the net, and his words there are lessons. Without it he has the way only in the shifts that begin with such a road, and people are the teacher (free_road.py)")
    p.add_argument("--shooter", action="store_true", help="the small part that begins shots by itself (shooter.py) goes into every brain file, so it plays in practice and in the exam")
    p.add_argument("--hands", choices=("read",), help="CODEX's planner Read plays the man of ours at the puck, in the practice shifts and in the exam, and his orders are lessons (planner.py). "
                   "Then neither the teacher nor the shooter takes a seat of ours")
    p.add_argument("--read", type=int, default=100, help="so often is every whole swing read on average, then only one lesson in four of these goes on")
    p.add_argument("--swings", type=int, default=6, help="every so many lessons one with a whole shot or pass in each window, see swing.py. 0: none")
    p.add_argument("--catches", type=int, default=0, help="6: every sixth lesson is about the whole way to a loose puck that Link or Pickup won in LEVEL's matches, and the half second after it, see catches.py. After eight minutes with it a brain got to 68 of 100 loose pucks in the slow rink, without it to 59")
    p.add_argument("--more", default="", help="the folder with LEVEL's matches, in which the learner finds more whole shots and passes (matches.py), local/matches without it. none: without them, as in the pond")
    p.add_argument("--ways", type=int, default=24, help="every so many lessons one about people's ways to the net on a free road, half of them from a slow start, see free_road.py. 0: none")
    p.add_argument("--warm", type=float, default=5, help="minutes of learning before a brain plays that has to do without that feeling for the first time")
    p.add_argument("--no-deeds", dest="deeds", action="store_false", help="learn only from others, not from our brain's own deeds, and play only as the teacher would")
    p.add_argument("--comments", type=int, default=-1, help="processes that comment on people's games. Without it all processors but four, eight at most")
    p.add_argument("--shifts", type=int, default=100000, help="end after so many shifts")
    p.add_argument("--seconds", type=int, default=30, help="length of a shift")
    p.add_argument("--first", type=float, default=FIRST, help="minutes of learning before a new brain may play")
    p.add_argument("--every", type=float, default=240, help="seconds between two new brains")
    p.add_argument("--size", default="", help="small, middle or big, for a new brain")
    p.add_argument("--windows", type=int, default=0)
    p.add_argument("--length", type=int, default=48)
    p.add_argument("--rate", type=float, default=1.5e-4)
    p.add_argument("--device", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--only", nargs="*", help=SUPPRESS)          # for a test: build only these lessons
    p.add_argument("--part", choices=("play", "learn", "exam", "pack"), help=SUPPRESS)
    p.add_argument("--skip", type=int, default=0, help=SUPPRESS)        # rounds of openings that an earlier night has played
    p.add_argument("--turn", type=int, default=0, help=SUPPRESS)
    p.add_argument("--until", type=float, default=0, help=SUPPRESS)
    p.add_argument("--minutes", type=float, default=0, help=SUPPRESS)
    a = p.parse_args(argv)
    if a.smoke:
        a.pond, a.seconds, a.shifts, a.windows, a.length, a.every, a.first, a.warm, a.size, a.of = True, 2, 4, 2, 16, 3, 0, 0, "small", 2
        a.lessons, a.device, a.limit_minutes = Path("toy"), "cpu", min(a.limit_minutes, 12)
        if not a.folder.name.endswith("-smoke"):       # what a test leaves behind never lies in the folder of a night
            a.folder = a.folder.with_name(a.folder.name + "-smoke")
        if not a.part:
            shutil.rmtree(ROOT / a.folder, ignore_errors=True)
    show = lambda path: path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()
    a.folder, a.tonight = (ROOT / a.folder).resolve(), (ROOT / a.tonight).resolve()
    a.lessons_shown = "toy" if str(a.lessons) == "toy" else show((ROOT / a.lessons).resolve())
    a.lessons, a.shown, a.people = ROOT / a.lessons, show(a.folder), a.lessons_shown != "toy" or a.smoke
    a.more = None if a.more == "none" or not a.more and (a.pond or a.smoke) else (ROOT / (a.more or "local/matches")).resolve()
    a.folder.mkdir(parents=True, exist_ok=True)
    if a.hands and not a.part:                  # before anything else begins
        from . import planner
        try:
            planner.weights()
        except Exception as e:
            raise SystemExit(f"SUMMARY I DO NOT START: the nine files of the planner Read are not in {planner.FOLDER}, or not the right ones ({type(e).__name__}: {e})") from None
    if not a.part:
        real = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = voice = Voice(real[0], a.folder / "logs" / "first.txt")
        try:
            code = together(a)
        except tonight.Halt as e:               # something from an earlier start still lives
            print(f"SUMMARY NOTHING WAS STARTED. {tonight.clean(str(e), tonight.secrets())}", flush=True)
            code = 1
        except Exception as e:
            traceback.print_exc()
            print(f"SUMMARY THE FIRST PROCESS FELL OVER: {tonight.clean(f'{type(e).__name__} {e}', tonight.secrets())}. Please type the same line again", flush=True)
            code = 1
        finally:
            heard = voice.done(120)
            sys.stdout, sys.stderr = real
        if not heard:                           # the window or the pipe is still stopped, and Python would wait for it for ever
            os._exit(code)
        return code
    a.own = argv is None                        # this process is ours alone, see watch()
    a.quit = min(a.until or 1e18, time.time() + 60 * (a.minutes or 1e6))         # the end of this process. until: the end of the learning, before the exam
    a.until, a.of = a.until or a.quit, a.of or 1
    if a.part in ("play", "learn", "exam"):
        import torch
        torch.set_num_threads(1)
    return dict(play=player, learn=teacher, exam=last, pack=pack)[a.part](a)


if __name__ == "__main__":
    raise SystemExit(main())
