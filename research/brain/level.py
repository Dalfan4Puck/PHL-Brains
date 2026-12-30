"""The house player in every seat, and somebody else for a moment. Level by definition, and it finds out where to do better (issue 36).

    python -m research.brain.level local/level-1 --limit-minutes 75   # dice at every loose puck, in the real game (Windows). The same line goes on after a stop
    python -m research.brain.level local/level-1 --table              # what came of it, without playing
    python -m research.brain.level --smoke                            # everything in small, without the game

A puck is loose. Each team throws a die for its nearest man: who plays him until he has the puck? In the box are

    house   the house player himself. Nothing is touched, also not the 10 ms paths of his stick
    link    Link as he plays alone. With mates he leaves a loose puck to the house player (research/teamplay/link), here he goes himself
    pickup  the loose-puck skater of research/carrier, who looks ahead with his feet and his blade
    lines   Gather Lines, a pickup network that knows about mates (research/line_pickup). Not in the first run, he has played his matches already

When the man has had the puck for 0.3 s, or somebody else has it, the house player is back. Then we look what came of it: a real pickup (control
and a hit of the blade), whose puck it is after 3 s, and the chances for minus against within 5 s. One die is one lesson, and both teams throw.
A team sees its own men now and the others 0.1 s late, like every brain here. No lesson begins at D01 or D02 or at an opening of an exam, and the
last twelve openings of every line-up are kept for a test (TEST).

A shift is one file NNNN.npz with the states at 30 Hz, all orders, those of the house player for every seat, and who played whom.
"""
from argparse import ArgumentParser
from collections import Counter, deque
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import os
import shutil
import sys
import time
import traceback

import numpy as np

from phl_brains import CONTROLS, FIELDS
import research.teamplay as hook

ROOT = Path(__file__).resolve().parents[2]
HZ = 30
BOX = "house", "link", "pickup", "lines"
ODDS = .4, .3, .3, 0.
CYCLE = "2v2", "4v1", "3v3", "5v5", "2v1", "4v2", "3v2", "3v1", "4v3"             # a round of shifts. In 1v1 the answer is known: a man alone is Link
TEST = 12                                       # so many of the 40 openings of a line-up are for the test and in no lesson
FORMAT = "phl.brain.level.v1"
LOOSE, FAST, NEAR = 5, 9., 12.                  # decisions without an owner, metres a second, metres: when a puck is loose and somebody's
HAS, GONE, LATE = 9, 5, 150                     # decisions: he has it, somebody else has it, nobody gets it
SWING = 2, 6                                    # what the house player is busy with: a pass, a shot. 3 is a catch of his mate's pass
LINES = ROOT / "research" / "line_pickup" / "gather-lines.brain.json"


# ---- the eyes of a team --------------------------------------------------------------------------------------------

class Eyes:
    """What one team knows of the puck: who has it and since when. Its own men now, the others three decisions late, moved on by their speed."""

    def __init__(self, side, roles):
        self.side, self.roles = side, np.asarray(roles)
        self.own = np.arange(10) // 5 == side
        self.skater, self.here = np.isin(self.roles, (1, 2)), self.roles != 0
        self.men = np.flatnonzero(self.own & self.skater)
        self.last, self.had, self.free = -1, 0, 0

    def look(self, puck, body, flag, body3, flag3):
        """The arrays of the contract (README.md) for one moment: puck 6, body 10 x 13, flag 10 x 7."""
        own = self.own[:, None]
        self.puck, self.at = puck, np.where(own, body[:, :2], body3[:, :2] + .1 * body3[:, 2:4])
        self.v, tip = np.where(own, body[:, 2:4], body3[:, 2:4]), np.where(own, body[:, 7:10], body3[:, 7:10] + .1 * body3[:, 10:13])
        self.down = np.where(self.own, flag[:, 3], flag3[:, 3]) > .5
        self.gap = np.where(self.here, np.linalg.norm(tip - puck[:3], axis=1), np.inf)
        self.speed = float(np.hypot(puck[3], puck[5]))
        soon = puck[[0, 2]] + .3 * puck[[3, 5]]
        self.reach = np.where(self.here, np.hypot(*(self.at + .3 * self.v - soon).T), np.inf)      # metres to the puck in 0.3 s
        i, two = int(self.gap.argmin()), np.partition(self.gap, 1)[:2]
        has = (self.skater[i] and two[0] < .88 and two[1] - two[0] > .12 and np.hypot(*(self.v[i] - puck[[3, 5]])) < 8
               and not self.down[i] and puck[1] < .5)                                              # the rule of phl_brains/ctu/tracking.py
        if has:
            self.had, self.last, self.free = self.had + 1 if i == self.last else 1, i, 0
        else:
            self.free += 1
            if self.free > 2:
                self.last, self.had = -1, 0
        keepers = self.here & ~self.skater
        self.kept = bool(keepers.any() and np.hypot(*(self.at[keepers] - puck[[0, 2]]).T).min() < 1.5)
        return self

    def nearest(self):
        """Our man who is nearest to the puck and stands on his feet, or -1."""
        reach = np.where(self.own & self.skater & ~self.down, self.reach, np.inf)
        i = int(reach.argmin())
        return i if np.isfinite(reach[i]) else -1

    def loose(self):
        return self.free >= LOOSE and self.speed < FAST and self.puck[1] < 1 and not self.kept


class Dice:
    """The switch of one team. At every loose puck it draws who plays the nearest man, by the odds or by choose(eyes, seat, busy) -> odds.

    decide() gives the seat and the name of the player who has it now, or None. The house player has every other seat."""

    def __init__(self, odds=ODDS, seed=0, choose=None):
        self.odds, self.choose = np.asarray(odds, float) / np.sum(odds), choose
        self.dice, self.notes, self.now, self.wait = np.random.default_rng(seed), [], None, 0

    def begin(self, side, roles, past):
        """past: (puck, body, flag) of the pictures before the start, oldest first."""
        self.side, self.eyes = side, Eyes(side, roles)
        puck, body, flag = past
        for k in range(max(3, len(puck) - 12), len(puck)):
            self.eyes.look(puck[k], body[k], flag[k], body[k - 3], flag[k - 3])

    def over(self, n):
        """Why this moment is over, or nothing."""
        e, d = self.eyes, self.now
        if e.last == d["seat"] and e.had >= HAS:
            return "his"
        if e.last >= 0 and e.last != d["seat"] and e.had >= GONE:
            return "mate" if e.own[e.last] else "rival"
        d["far"] = d["far"] + 1 if e.speed > 12 and e.reach[d["seat"]] > 3 else 0
        d["keeper"] = d["keeper"] + 1 if e.kept else 0
        return "gone" if d["far"] >= 3 else "goalie" if d["keeper"] >= 5 else "late" if n - d["n"] >= LATE else ""

    def decide(self, n, puck, body, flag, body3, flag3, busy=None, bound=lambda seat, name: False):
        """bound: is this player in the middle of a shot, or the house player in the middle of a swing that he did not make? Then nobody changes."""
        e = self.eyes.look(puck, body, flag, body3, flag3)
        d, self.wait = self.now, max(0, self.wait - 1)
        if d and not d["why"]:
            other = e.nearest()                 # another man of ours is clearly nearer now, so he goes
            d["swap"] = d["swap"] + 1 if other not in (-1, d["seat"]) and (e.reach[other] < e.reach[d["seat"]] - 2 or e.down[d["seat"]]) else 0
            if d["swap"] >= 3 and e.last != d["seat"]:
                d.update(seat=other, swap=0, seats=d["seats"] + [[n, other]])
            d["why"] = self.over(n)
            if d["why"]:
                d["end"] = n
        if d and d["why"] and (n - d["end"] >= 14 or not bound(d["seat"], d["who"])):
            d["back"], self.now, self.wait = n, None, 10 if d["why"] in ("late", "gone", "goalie") else 0
            d = None
        if not self.now and not self.wait and e.loose():
            i = e.nearest()
            own = busy is not None and np.isin(busy[e.men], (2, 3, 6)).any()        # a pass or a shot of ours is on its way
            if i >= 0 and e.reach[i] < NEAR and not own:
                odds = self.odds if self.choose is None else np.asarray(self.choose(e, i, busy), float)
                k = int(self.dice.choice(len(odds), p=odds))
                others = [e.reach[j] for j in np.flatnonzero(e.skater & ~e.own)]
                self.now = dict(n=n, side=self.side, seat=i, seats=[[n, i]], who=BOX[k], odds=[round(float(p), 4) for p in odds], why="", end=-1, back=-1,
                                reach=round(float(e.reach[i]), 2), rival=round(float(min(others, default=99.)), 2), speed=round(e.speed, 2),
                                far=0, keeper=0, swap=0)
                self.notes.append(self.now)
        return (self.now["seat"], self.now["who"]) if self.now else None


# ---- the players in the box ----------------------------------------------------------------------------------------

class Guest:
    """A player of one skater who takes a seat for a moment. He reads the 160 numbers of the league for this seat, and he begins where the stick really is."""

    def __init__(self, name):
        self.name, self.memory = name, None
        if name == "link":
            from research.teamplay.exit import Exit
            self.player = Exit(release="finish", lanes=True)                       # what Link does when he is alone
            self.digest = self.player.digest
        elif name == "pickup":
            from research.carrier import pickup
            self.player = pickup.Pickup()
            self.digest = sha256(b"".join((pickup.HERE / f).read_bytes() for f in ("tracking.npz", "skating.npz"))).hexdigest()
        elif name == "lines":
            from phl_brains import compile_brain
            self.player = compile_brain(LINES.read_bytes())
            self.digest = self.player.digest
        else:
            raise ValueError(f"No player {name}")

    def sit(self, x, aim):
        """The first decision in this seat. aim: the last pitch and yaw that this stick was told, and the roll it has."""
        pitch, yaw, roll = map(float, aim)
        if self.name == "lines":
            self.memory = (x["attack_right"], x["attack_ahead"], 0., pitch, yaw, 0., 0., 0.)
            return
        motor = self.player if self.name == "link" else self.player.player.motor
        self.memory = tuple(map(float, motor.reset((x["attack_right"], x["attack_ahead"], 9., pitch, yaw, 0., 0., roll)))) + tuple(motor.initial)
        if self.name == "pickup":
            self.player.reset()
            self.player.player.mem = self.memory

    def step(self, x):
        """His orders for this decision, by the name of the control."""
        if self.name == "pickup":
            u = self.player(np.array([x[k] for k in FIELDS], "f"))
            self.memory = self.player.player.mem
            return dict(zip(CONTROLS, map(float, u)))
        said = self.player.step(x, self.memory)
        self.memory = said.memory
        return {k: said.controls[k] for k in said.assigned if k in CONTROLS}

    def shooting(self):
        return self.name != "lines" and self.memory is not None and self.memory[31] > 0


def seen(b, lag, puck, roles, seat, order, t, ticks):
    """The 160 numbers of a league entry for any seat. The frozen code only knows the first seat of a team, so he stands there for this call."""
    from phl_brains.ctu import skater
    first, index = seat // 5 * 5, np.arange(10)
    index[first], index[seat] = seat, first
    role = np.asarray(roles)[index]
    role[first] = 1
    return skater.view(b[index], lag[index], puck, role, first, order, t, ticks)


class Line(hook.Shift):
    """The hook of research/teamplay with a switch for each team. A seat that nobody takes keeps every order and every 10 ms path of the house player."""

    ears = None                                 # a list, the last one has heard the house player of this shift, see listening()

    def __init__(self, opening, ticks, red=None, blue=None, *, entry_only=False):
        from research.brain.see import compact
        super().__init__(opening, ticks)
        self.switches, self.compact = (red, blue), compact
        self.who, self.his, self.guests, self.sat = np.zeros((ticks, 10), "i1"), 0, {}, {}
        body, flag, _ = compact(opening.b)
        self.past = deque(zip(body[-4:-1], flag[-4:-1]), maxlen=3)
        for side, switch in enumerate(self.switches):
            if switch:
                switch.begin(side, self.roles, (opening.f[:-1, 4:10], body[:-1], flag[:-1]))

    def step(self, frame, commands, wrists, record=None):
        n = self.n
        if n >= self.ticks or frame.f[0] != n:
            raise ValueError("Missing, duplicate or late decision")
        out, path = np.array(commands, copy=True), {k: np.array(v, copy=True) for k, v in wrists.items()}
        (body,), (flag,), _ = self.compact(frame.b[None])
        ear = self.ears[-1] if self.ears else None
        busy, before = (ear.busy[-1], ear.busy[-2] if n else ear.busy[-1]) if ear else (None, None)

        def bound(seat, name):
            """He is in a shot of his own, or the house player is in a swing that this stick has not followed (FOLLOW in house.py)."""
            if name == "house":
                return False
            stuck = self.guests[seat // 5, name].shooting() if self.sat.get(seat // 5) == (seat, name) else False
            swing = ear is not None and busy[seat] in SWING and before[seat] == busy[seat]
            return stuck or bool(swing and np.abs(frame.extra[seat, :2] - ear.orders[-2][seat, 6:8]).max() > 5)

        for side, switch in enumerate(self.switches):
            now = switch and switch.decide(n, frame.f[4:10], body, flag, *self.past[0], busy, bound)
            if not now or now[1] == "house":
                self.sat[side] = None
                continue
            seat, name = now
            if (side, name) not in self.guests:
                self.guests[side, name] = Guest(name)
            guest = self.guests[side, name]
            x = seen(frame.b, self.lag[0], frame.f[4:10], self.roles, seat, commands[seat], n, self.ticks)
            if self.sat.get(side) != now:
                guest.sit(x, (*frame.extra[seat, :2], frame.b[seat, 35]))
                self.sat[side] = now
            said = guest.step(x)
            for k, key in enumerate(CONTROLS):      # the rule of the league, phl_brains/ctu/skater.py: what he does not order stays with the house player
                if key in said:
                    if not np.isfinite(said[key]):
                        raise ValueError(f"{name} gave an order that is no number")
                    out[seat, k] = said[key]
                    if k >= 5 and seat in path:
                        path[seat][:, k - 5] = said[key]
            self.who[n, seat], self.mask[seat] = BOX.index(name), True
        for seat in np.flatnonzero(self.roles != 0):        # the proof goes with every shift
            if not self.who[n, seat]:
                if not np.array_equal(out[seat], commands[seat]) or (seat in path) != (seat in wrists) or seat in path and not np.array_equal(path[seat], wrists[seat]):
                    raise AssertionError(f"Seat {seat} belongs to the house player, and his order was changed")
                self.his += 1
        self.lag.append(frame.b.copy())
        self.past.append((body, flag))
        self.n += 1
        return out, path


@contextmanager
def line():
    """play.leg() and pond_leg() put Line on the ice and hear what the house player is busy with. Gives the list of the lines of all shifts."""
    from research.brain import house
    from research.teamplay import play
    keep, ear, lines, ears = hook.Shift, house.Ear, [], []

    class Ear(ear):
        def __init__(self, team):
            super().__init__(team)
            ears.append(self)

    class Now(Line):
        def __init__(self, *args, **more):
            super().__init__(*args, **more)
            self.ears = ears
            lines.append(self)

    hook.Shift = play.Shift = Now
    house.Ear = Ear
    try:
        yield lines
    finally:
        hook.Shift = play.Shift = keep
        house.Ear = ear


# ---- playing -------------------------------------------------------------------------------------------------------

def leg(where, opening, seconds, red=None, blue=None, game=True):
    """One shift with a switch for each team. Returns its result, its line and its tape."""
    from research.brain import house
    with line() as lines:
        if game:
            from research.teamplay import play
            with house.listening():
                result = play.leg(where, opening, seconds, red, blue)
        else:
            from research.brain.apprentice import pond_leg
            result = pond_leg(where, opening, seconds, red, blue)
    with np.load(Path(where) / "tape.npz", allow_pickle=False) as z:
        tape = {k: z[k] for k in z.files}
    with np.load(Path(where) / "house.npz", allow_pickle=False) as z:
        tape |= {k: z[k] for k in ("orders", "busy")}
    return result, lines[-1], tape


def hits(tape):
    """The hardest hit of every blade on the puck in every decision, T, 10. Nothing in the pond, which keeps no 100 Hz film."""
    from phl_brains.ctu.protocol import timing
    T = len(tape["commands"])
    if "ticks" not in tape:
        return np.zeros((T, 10), "f4")
    from types import SimpleNamespace
    from phl_brains.ctu import score
    _, events = score.samples([SimpleNamespace(b=b, f=f) for b, f in zip(tape["b"], tape["f"])], tape["ticks"])
    first = np.cumsum([0] + [timing(k) for k in range(T - 1)])
    return np.maximum.reduceat(events[..., 1] * (events[..., 0] > .5), first, axis=0).astype("f4")


def sheet(result, one, tape):
    """What stays of a shift. The states have one picture more than there are decisions, the last one is the end."""
    from research.brain.see import compact
    body, flag, hand = compact(tape["b"])
    round_ = lambda a: (np.round(np.asarray(a, "f8") * 512) / 512).astype("f4")        # 2 mm, and it packs well
    T = len(tape["commands"])
    return dict(puck=round_(tape["f"][:, 4:10]), body=round_(body), flag=flag.astype("i1"), hand=hand[0], roles=np.asarray(result["roles"], "i1"),
                aim=round_(tape["extra"][..., :2]), commands=round_(tape["commands"][..., :8]), other=round_(tape["orders"][:T, :, :8] - tape["commands"][..., :8]),
                busy=tape["busy"][:T].astype("i1"), who=one.who[:T], hit=hits(tape))


def deck(test=False):
    """A function (line-up, number) that gives a start of a shift: openings of open games in an order by lot. The last TEST of each line-up are the test."""
    from research.brain import openings
    d, rows = openings.stored("learn"), {}
    for name in CYCLE:
        here = np.flatnonzero(d["line"] == name)
        here = here[np.argsort(openings.by_lot(d, here))]
        rows[name] = here[-TEST:] if test else here[:-TEST]

    def pick(name, j):
        return openings.finished(int(rows[name][j % len(rows[name])]))
    return pick


def plan(k):
    """Shift number k, from 0: the line-up and the number of its opening."""
    return CYCLE[k % len(CYCLE)], k // len(CYCLE)


def tries(folder, start, game, seconds=4):
    """The dangerous things first and small, from a loose puck. Two shifts are the proof: the plain hook against a line with both switches on the
    house player, every number of both films. In a third one Link and the pickup player take their seats."""
    opening, films, guests = next(o for o in (start("2v2", j) for j in range(40)) if o.kind.startswith("loose")), [], {}
    for name in ("plain", "house", "guests"):
        where = folder / "tries" / f"{name}-{int(time.time())}"
        where.parent.mkdir(parents=True, exist_ok=True)
        if name == "plain":
            if game:
                from research.teamplay import play
                play.leg(where, opening, seconds)
            else:
                from research.brain.apprentice import pond_leg
                pond_leg(where, opening, seconds)
            with np.load(where / "tape.npz", allow_pickle=False) as z:
                films.append({q: z[q] for q in z.files})
        elif name == "house":
            _, one, tape = leg(where, opening, seconds, Dice(only("house")), Dice(only("house")), game)
            films.append(tape)
        else:
            _, other, tape = leg(where, opening, seconds, Dice(only("link")), Dice(only("pickup")), game)
            guests = {q: int((other.who == k).sum()) for k, q in enumerate(BOX) if k and (other.who == k).any()}
            sheet(dict(roles=opening.roles), other, tape)
    shutil.rmtree(folder / "tries", ignore_errors=True)
    a, b = films
    first = {q: next((k for k in range(min(len(a[q]), len(b[q]))) if not np.array_equal(a[q][k], b[q][k])), None) for q in ("commands", "f", "b", "wrists") if q in a}
    return dict(start=opening.id, decisions=len(a["commands"]), his=one.his, guests=guests, first=first,
                same=len(a["commands"]) == len(b["commands"]) and all(v is None for v in first.values()))


def only(name):
    return tuple(float(q == name) for q in BOX)


def play(folder, *, game=True, seconds=30, minutes=None, shifts=10 ** 6, odds=ODDS, turn=0, of=1, start=None, say=print):
    """Play the shifts that are not there yet. Returns how many there are."""
    from research.brain.exam import read, write
    start, begin, longest, wrong = start or deck(), time.monotonic(), 0, 0
    there, room = 0, folder / f"room-{turn}"
    for k in range(turn, shifts, of):
        mark, file = folder / "shifts" / f"{k + 1:04d}.json", folder / "shifts" / f"{k + 1:04d}.npz"
        if read(mark).get("format") == FORMAT and file.exists():
            there += 1
            continue
        if minutes is not None and time.monotonic() - begin + 1.2 * longest >= 60 * minutes:
            break
        name, j = plan(k)
        clock, opening = time.monotonic(), start(name, j)
        for turn_ in range(2):                  # a shift that breaks gets a second chance
            shutil.rmtree(room, ignore_errors=True)
            room.mkdir(parents=True, exist_ok=True)
            try:
                switches = [Dice(odds, [k, side]) for side in (0, 1)]
                result, one, tape = leg(room / f"{k + 1}-{turn_}-{int(time.time())}", opening, seconds, *switches, game)
                notes = [{q: v for q, v in d.items() if q not in ("far", "keeper", "swap")} for s in switches for d in s.notes]
                facts = dict(format=FORMAT, shift=k + 1, lineup=name, start=opening.id, kind=opening.kind, seconds=seconds, game=game, frames=result["frames"], goal=result["goal"],
                             his=one.his, guest=int((one.who > 0).sum()), players={g: v.digest for (_, g), v in one.guests.items()}, ms=result.get("callMsMedianP95Max"),
                             teams=[{q: t[q] for q in ("gf", "shots", "targets", "transfers", "controlTicks")} for t in result["teams"]], dice=sorted(notes, key=lambda d: d["n"]),
                             took=round(time.monotonic() - clock, 1))
                part = file.with_suffix(".part")
                file.parent.mkdir(parents=True, exist_ok=True)
                with part.open("wb") as f:
                    np.savez_compressed(f, **sheet(result, one, tape))
                os.replace(part, file)
                write(mark, facts)
            except Exception:
                say(f"shift {k + 1} in {name} from {opening.id} went wrong\n{traceback.format_exc()}", flush=True)
                continue
            there, longest, wrong = there + 1, max(longest, time.monotonic() - clock), 0
            told = Counter(d["who"] for d in facts["dice"])
            t = facts["teams"]
            say(f"{time.strftime('%H:%M')} shift {k + 1} {name} {opening.id}: {len(facts['dice'])} dice ({', '.join(f'{q} {told[q]}' for q in BOX)}), goals {t[0]['gf']}-{t[1]['gf']}, "
                f"shots {t[0]['shots']}-{t[1]['shots']}, puck {t[0]['controlTicks'] / 100:.0f}-{t[1]['controlTicks'] / 100:.0f} s, {result['frames'] / HZ:.0f} s in {facts['took']:.0f} s", flush=True)
            break
        else:
            wrong += 1
            if wrong == 3:
                say("SUMMARY THREE SHIFTS IN A ROW WENT WRONG, so I stop here", flush=True)
                break
    shutil.rmtree(room, ignore_errors=True)
    return there


# ---- what came of it -----------------------------------------------------------------------------------------------

WHAT = dict(one="real pickup within 1 s", two="within 2 s", puck="whose puck after 3 s", chance="chances within 5 s", goal="goals within 5 s", way="metres to their net after 3 s")


def load(folder):
    """The finished shifts of a folder: (facts, arrays)."""
    from research.brain.exam import read
    for mark in sorted((Path(folder) / "shifts").glob("[0-9]*.json")):
        facts, file = read(mark), mark.with_suffix(".npz")
        if facts.get("format") == FORMAT and file.exists():
            with np.load(file, allow_pickle=False) as z:
                yield facts, {k: z[k] for k in z.files}


def came(facts, s):
    """One row for every die: who played, and what came of it. For our team plus, for theirs minus, 0 for nobody, None when the shift was over before.

    A real pickup is control by the rule of phl_brains/ctu/tracking.py together with a hit of the same blade (CODEX, research/loose_puck). It is
    there as soon as both are there, and the hit may be up to half a second older than the control.
    A goal ends the shift. Then the puck and the rest of the time belong to those who scored."""
    from research.brain import exam
    puck, body, flag, roles, T, goal = s["puck"][1:], s["body"][1:], s["flag"][1:], s["roles"], len(s["who"]), facts["goal"]
    runs, _ = exam.spells(puck, body, flag, roles)
    _, events = exam.count(exam.Shift(facts["lineup"], facts["start"], 0, puck, body, flag, roles, goal))
    shots = [(e["sample"], e["slot"], float(exam.chance(e["metres"]))) for e in events if e["kind"] == "shot"]
    real = []
    for a, b, i in runs:
        begin = max(0, a - 15)
        touched = begin + np.flatnonzero(s["hit"][begin:b, i] > .001) if facts["game"] else [a]
        if len(touched):
            real.append((max(a, int(touched[0])), i))
    real.sort()
    for d in facts["dice"]:
        t, side, us = d["n"], d["side"], lambda i: 1 if i // 5 == d["side"] else -1
        scored = 0 if not goal else 1 if (goal > 0) == (side == 0) else -1
        known = lambda w: t + w <= T or goal
        first = lambda w: next((us(i) for a, i in real if t <= a < t + w), 0) if known(w) else None
        last = [us(i) for a, _, i in runs if t <= a < t + 90]
        end = goal and t + 90 > T
        yield dict(shift=facts["shift"], lineup=facts["lineup"], side=side, who=d["who"], odds=d["odds"], why=d["why"], n=t,
                   ours=int((roles[5 * side:5 * side + 4] > 0).sum()), theirs=int((roles[5 - 5 * side:9 - 5 * side] > 0).sum()), reach=d["reach"], rival=d["rival"], speed=d["speed"],
                   one=first(30), two=first(60), puck=None if not known(90) else scored if end else last[-1] if last else 0,
                   chance=sum(us(i) * c for a, i, c in shots if t <= a < t + 150) if known(150) else None, goal=(scored if t + 150 > T else 0) if known(150) else None,
                   way=float((puck[t + 89, 2] - puck[max(t - 1, 0), 2]) * (1 - 2 * side)) if t + 90 <= T else None)


def rows(folder):
    return [r for facts, s in load(folder) for r in came(facts, s)]


def against(table, who, what, draws=1000, seed=0):
    """The mean of a player, of the house player, and the difference with its 90% range from redrawing whole shifts. Every die counts by 1 / its odds."""
    of = {}
    for r in table:
        if r[what] is not None and r["who"] in (who, "house"):
            q = of.setdefault(r["shift"], np.zeros(4))
            k, w = 0 if r["who"] == who else 2, 1 / r["odds"][BOX.index(r["who"])]
            q[k], q[k + 1] = q[k] + w * r[what], q[k + 1] + w
    if not of:
        return None
    a = np.array(list(of.values()))
    total = a.sum(0)
    if not total[1] or not total[3]:
        return None
    mean = lambda t: (t[..., 0] / np.maximum(t[..., 1], 1e-9), t[..., 2] / np.maximum(t[..., 3], 1e-9))
    x, y = mean(total)
    u, v = mean(a[np.random.default_rng(seed).integers(0, len(a), (draws, len(a)))].sum(1))
    low, high = np.quantile(u - v, [.05, .95])
    return dict(his=float(x), house=float(y), more=float(x - y), low=float(low), high=float(high))


GROUPS = (("all", lambda r: True), ("4 of ours", lambda r: r["ours"] == 4), ("2 or 3 of ours", lambda r: r["ours"] in (2, 3)), ("a lone man", lambda r: r["ours"] == 1),
          ("more men than they", lambda r: r["ours"] > r["theirs"] > 0), ("nearer by a metre", lambda r: r["rival"] - r["reach"] > 1), ("not nearer", lambda r: r["rival"] - r["reach"] <= 1))


def told(folder):
    """The lines of the summary. Per 100 dice, ours minus theirs."""
    from research.brain.apprentice import commit
    from research.brain.exam import read
    folder, marks = Path(folder), []
    table = []
    for facts, s in load(folder):
        marks.append(facts)
        table += list(came(facts, s))
    if not marks:
        return ["no shift is there yet"]
    out = [f"{folder.name}, commit {commit()}: {len(marks)} shifts from {len({m['start'] for m in marks})} openings, {sum(m['frames'] for m in marks) / HZ / 60:.0f} minutes, {len(table)} dice"
           + ("" if all(m["game"] for m in marks) else ", IN OUR POND AND NOT IN THE GAME")]
    proof = read(folder / "proof.json")
    if proof:
        out.append(f"proof: two shifts of {proof['decisions']} decisions, the plain house player and the switch on house player. "
                   + ("Every number of both films is the same" if proof["same"] else f"First difference {proof['first']}"))
    out.append(f"{sum(m['his'] for m in marks):,} decisions of a seat by the house player, every order and stick path exactly his. {sum(m['guest'] for m in marks):,} by a guest")
    out.append("per 100 loose pucks, ours minus theirs. In brackets the 90% range of the difference to the house player, whole shifts drawn again")
    for label, fits in GROUPS:
        part = [r for r in table if fits(r)]
        for who in BOX[1:]:
            count = Counter(r["who"] for r in part)
            cells = {k: against(part, who, k) for k in ("one", "two", "puck", "chance")}
            if min(count[who], count["house"]) < 5 or None in cells.values():
                continue
            out.append(f"{label:18} {who:5} {count[who]:3} : house {count['house']:3} | " + " | ".join(
                f"{ {'one': 'pickup 1 s', 'two': 'pickup 2 s', 'puck': 'puck 3 s', 'chance': 'chances 5 s'}[k]} {100 * c['his']:+.1f} : {100 * c['house']:+.1f} ({100 * c['low']:+.1f} to {100 * c['high']:+.1f})"
                for k, c in cells.items()))
    for who in BOX:
        mine = [r for r in table if r["who"] == who]
        ends = Counter(r["why"] or "end of the shift" for r in mine)
        out.append(f"{who:5} so it ended: " + ", ".join(f"{k} {v}" for k, v in ends.most_common()) + f". Goals within 5 s {sum((r['goal'] or 0) > 0 for r in mine)}:{sum((r['goal'] or 0) < 0 for r in mine)}")
    t = [sum(m["teams"][s][k] for m in marks for s in (0, 1)) for k in ("gf", "shots", "targets", "transfers", "controlTicks")]
    out.append(f"both teams together: goals {t[0]}, shots {t[1]}, on target {t[2]}, passes {t[3]}, puck {t[4] / 100:.0f} s")
    if marks[-1]["ms"]:
        out.append(f"one decision of the switch and its guests: {np.median([m['ms'][0] for m in marks]):.1f} ms in the middle, {max(m['ms'][2] for m in marks):.0f} ms at most. "
                   f"A shift took {np.median([m['took'] for m in marks]):.0f} s")
    return out


def pack(folder, shown):
    """One file with everything that goes home, below 95 MB and without names."""
    import zipfile
    from research.brain import tonight
    names, target, left = tonight.secrets(), folder / f"{folder.name}.zip", 0
    text = tonight.clean("\n".join(f"SUMMARY {x}" for x in told(folder)), names).splitlines()
    with zipfile.ZipFile(tonight.part(target), "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("SUMMARY.md", "\n".join(text) + "\n")
        for p in [folder / "proof.json", *sorted((folder / "shifts").glob("*.json")), folder / "log.txt"]:
            if p.exists():
                z.writestr(p.relative_to(folder).as_posix(), tonight.clean(p.read_text(encoding="utf-8", errors="replace"), names))
        for p in sorted((folder / "shifts").glob("*.npz")):
            if tonight.part(target).stat().st_size + p.stat().st_size > tonight.SIZE:
                left += 1
            else:
                z.write(p, p.relative_to(folder).as_posix(), zipfile.ZIP_STORED)
    tonight.finish(target)
    text.append(f"SUMMARY send back {shown}/{target.name} ({target.stat().st_size / 1e6:.1f} MB, SHA-256 {tonight.name_of(target)[:16]})" + (f". {left} shifts did not fit" if left else ""))
    return text


def main(argv=None):
    for s in (sys.stdout, sys.stderr):          # an old Windows window does not know every character
        if hasattr(s, "reconfigure"):
            s.reconfigure(errors="replace")
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folder", type=Path, nargs="?", help="where everything goes. Only the small run may leave it out")
    p.add_argument("--limit-minutes", type=float, default=75, help="of playing, over all starts together")
    p.add_argument("--seconds", type=int, default=30, help="length of a shift")
    p.add_argument("--shifts", type=int, default=10 ** 6)
    p.add_argument("--odds", type=float, nargs=len(BOX), default=ODDS, metavar=BOX, help="how often each of them")
    p.add_argument("--no-game", action="store_true", help="in our pond, which is a model of the game")
    p.add_argument("--smoke", action="store_true", help="three shifts of three seconds without the game")
    p.add_argument("--table", action="store_true", help="play nothing")
    a = p.parse_args(argv)
    if a.folder is None and not a.smoke:
        p.error("the following arguments are required: folder")
    if a.smoke:
        a.no_game, a.seconds, a.shifts, a.folder = True, 3, min(a.shifts, 3), a.folder or Path("local/level-smoke")
    folder = (ROOT / a.folder).resolve()
    if a.smoke:
        shutil.rmtree(folder / "shifts", ignore_errors=True)
        (folder / "proof.json").unlink(missing_ok=True)
    if a.table:
        print("\n".join(f"SUMMARY {x}" for x in told(folder)))
        return 0
    from phl_brains.ctu import cli, house
    try:
        house.load()
    except ValueError as error:
        if a.smoke:                             # a machine without the game has no house player either
            print(f"SUMMARY {error} So nothing was tried")
            return 0
    from research.brain import tonight
    from research.brain.exam import read, write
    folder.mkdir(parents=True, exist_ok=True)
    held, names = tonight.lock(folder), tonight.secrets()
    shown = folder.relative_to(ROOT).as_posix() if folder.is_relative_to(ROOT) else folder.name
    if os.name == "nt":                         # ask Windows to stay awake as long as this process lives. It changes no setting
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        except (AttributeError, OSError, ValueError):
            pass

    def say(text, **_):
        text = tonight.clean(str(text), names)
        print(text, flush=True)
        with (folder / "log.txt").open("a", encoding="utf-8") as f:
            f.write(text + "\n")

    try:
        cli.numerics()
        game, spent = not a.no_game, sum(read(m).get("took", 0) for m in (folder / "shifts").glob("[0-9]*.json")) / 60
        if not (folder / "proof.json").exists():
            proof = tries(folder, deck(), game, 1 if a.smoke else 4)
            write(folder / "proof.json", proof)
            say(f"SUMMARY READY. {'The game' if game else 'The pond'} and all players work. {proof['decisions']} decisions of the plain house player and of the switch on house player: "
                + ("every number is the same" if proof["same"] else f"first difference {proof['first']}") + f". Guests had {proof['guests']} decisions")
        n = play(folder, game=game, seconds=a.seconds, minutes=max(0., a.limit_minutes - spent), shifts=a.shifts, odds=a.odds, say=say)
    except KeyboardInterrupt:
        say("Stopped. The same line goes on from here")
        return 1
    except Exception as e:
        say(traceback.format_exc())
        say(f"SUMMARY IT DOES NOT WORK HERE: {type(e).__name__} {e}. Please send the last 30 lines and leave the rest")
        return 1
    for text in pack(folder, shown):
        say(text)
    held.close()
    return 0 if n else 1


if __name__ == "__main__":
    raise SystemExit(main())
