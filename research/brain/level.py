"""The house player in every seat, and somebody else for a moment. Level by definition, and it finds out where to do better (issue 36).

    python -m research.brain.level local/level-1 --limit-minutes 75   # dice at every loose puck, in the real game (Windows). The same line goes on after a stop
    python -m research.brain.level local/level-1 --table              # what came of it, without playing
    python -m research.brain.level local/level-4 --first 134 --odds 0 1 0 0 0 --stay .5 .5 0 0 0    # Link takes every loose puck, a second die says who plays on
    python -m research.brain.level --smoke                            # everything in small, without the game

A puck is loose. Each team throws a die for its nearest man: who plays him until he has the puck? In the box are

    house   the house player himself. Nothing is touched, also not the 10 ms paths of his stick
    link    Link as he plays alone. With mates he leaves a loose puck to the house player (research/teamplay/link), here he goes himself
    pickup  the loose-puck skater of research/carrier, who looks ahead with his feet and his blade
    lines   Gather Lines, a pickup network that knows about mates (research/line_pickup). Not in the first run, he has played his matches already
    brain   our own brain (--brain FILE), as it plays in the nights of apprentice.py. It thinks along for its whole team from the first decision and
            hears which orders its seats really got, and its own orders count only where and as long as the die says so
    search  no network: he imagines 128 ways to play the next 0.9 s in our fast rink and does the best one (imagine.py). He has the sixth place of --odds
    better  Link, and something else where 128 tries of the next two seconds say that it is better than Link (Better in imagine.py). The seventh place

When the man has had the puck for 0.3 s, or somebody else has it, the house player is back. Then we look what came of it: a real pickup (control
and a hit of the blade), who was the last to get the puck within 3 s (he may have lost it again), who has it on his blade exactly 3 s after the die,
the seconds with the puck until then, and the chances for minus against within 5 s. One die is one lesson, and both teams throw.
A team sees its own men now and the others 0.1 s late, like every brain here. No lesson begins at D01 or D02 or at an opening of an exam, and the
last twelve openings of every line-up are kept for a test (TEST).

A shift is one file NNNN.npz with the states at 30 Hz, all orders, those of the house player for every seat, and who played whom.
"""
from argparse import ArgumentParser
from collections import Counter, deque
from contextlib import contextmanager
from functools import cache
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
BOX = "house", "link", "pickup", "lines", "brain", "search", "better"
ODDS = .4, .3, .3, 0., 0.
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
    """The switch of one team. It draws who plays one of its men, by the odds or by choose(eyes, seat, busy) -> odds. There are two kinds of moments:

    loose   nobody has the puck, and this is our nearest man. Over when he has had it for 0.3 s, when somebody else has it, or when it is far away
    his     he has had the puck for 0.3 s: who plays on? Over when he has lost, passed or shot it. Only with stay, the odds for it. Without them the
            house player plays on

    decide() gives the seat and the name of the player who has it now, or None. The house player has every other seat."""

    def __init__(self, odds=ODDS, seed=0, choose=None, brain=None, stay=None):
        """brain: a net.Brain or its file, for a team in which our own brain may play. Without it nobody thinks along."""
        self.odds, self.choose, self.seed, self.brain = np.asarray(odds, float) / np.sum(odds), choose, seed, brain
        self.stay = None if stay is None else np.asarray(stay, float) / np.sum(stay)
        self.dice, self.notes, self.now, self.wait, self.asked = np.random.default_rng(seed), [], None, 0, False

    def begin(self, side, roles, past):
        """past: (puck, body, flag) of the pictures before the start, oldest first."""
        self.side, self.eyes = side, Eyes(side, roles)
        puck, body, flag = past
        for k in range(max(3, len(puck) - 12), len(puck)):
            self.eyes.look(puck[k], body[k], flag[k], body[k - 3], flag[k - 3])

    def over(self, n):
        """Why this moment is over, or nothing."""
        e, d = self.eyes, self.now
        if d["kind"] == "loose" and e.last == d["seat"] and e.had >= HAS:
            return "his"
        if e.last >= 0 and e.last != d["seat"] and e.had >= GONE:
            return "mate" if e.own[e.last] else "rival"
        if d["kind"] == "his":
            lost = e.free >= 10 and (e.gap[d["seat"]] > 1.5 or e.free >= HZ)
            return "down" if e.down[d["seat"]] else "lost" if lost else "late" if n - d["n"] >= 2 * LATE else ""
        d["far"] = d["far"] + 1 if e.speed > 12 and e.reach[d["seat"]] > 3 else 0
        d["keeper"] = d["keeper"] + 1 if e.kept else 0
        return "gone" if d["far"] >= 3 else "goalie" if d["keeper"] >= 5 else "late" if n - d["n"] >= LATE else ""

    def throw(self, n, kind, i, odds):
        e, k = self.eyes, int(self.dice.choice(len(odds), p=odds))
        others = [e.reach[j] for j in np.flatnonzero(e.skater & ~e.own)]
        self.now = dict(n=n, kind=kind, side=self.side, seat=i, seats=[[n, i]], who=BOX[k], odds=[round(float(p), 4) for p in odds], why="", end=-1, back=-1,
                        reach=round(float(e.reach[i]), 2), rival=round(float(min(others, default=99.)), 2), speed=round(e.speed, 2),
                        far=0, keeper=0, swap=0)
        self.notes.append(self.now)

    def decide(self, n, puck, body, flag, body3, flag3, busy=None, bound=lambda seat, name: False):
        """bound: is this player in the middle of a shot, or the house player in the middle of a swing that he did not make? Then nobody changes."""
        e = self.eyes.look(puck, body, flag, body3, flag3)
        d, self.wait = self.now, max(0, self.wait - 1)
        if e.had < HAS:
            self.asked = False                  # the next man who has it for so long gets a die of his own
        if d and not d["why"]:
            other = e.nearest()                 # another man of ours is clearly nearer now, so he goes
            d["swap"] = d["swap"] + 1 if d["kind"] == "loose" and other not in (-1, d["seat"]) and (e.reach[other] < e.reach[d["seat"]] - 2 or e.down[d["seat"]]) else 0
            if d["swap"] >= 3 and e.last != d["seat"]:
                d.update(seat=other, swap=0, seats=d["seats"] + [[n, other]])
            d["why"] = self.over(n)
            if d["why"]:
                d["end"] = n
        free = not d or bool(d["why"]) and (n - d["end"] >= 14 or not bound(d["seat"], d["who"]))
        if d and free:
            d["back"], self.now, self.wait = n, None, 10 if d["why"] in ("late", "gone", "goalie") else 0
        if free and self.stay is not None and e.last >= 0 and e.free == 0 and e.own[e.last] and e.had >= HAS and not self.asked:
            if busy is None or busy[e.last] not in SWING:       # he finishes what he has begun
                self.asked = True
                self.throw(n, "his", e.last, self.stay)
        elif not self.now and not self.wait and e.loose():
            i = e.nearest()
            own = busy is not None and np.isin(busy[e.men], (2, 3, 6)).any()        # a pass or a shot of ours is on its way
            if i >= 0 and e.reach[i] < NEAR and not own:
                self.throw(n, "loose", i, self.odds if self.choose is None else np.asarray(self.choose(e, i, busy), float))
        return (self.now["seat"], self.now["who"]) if self.now else None


# ---- the players in the box ----------------------------------------------------------------------------------------

@cache
def lone_link():
    """What Link does when he is alone. He keeps nothing between two decisions but the memory that he gives back, so one is enough for all seats."""
    from research.teamplay.exit import Exit
    return Exit(release="finish", lanes=True)


class Guest:
    """A player of one skater who takes a seat for a moment. He reads the 160 numbers of the league for this seat, and he begins where the stick really is."""

    def __init__(self, name):
        self.name, self.memory = name, None
        if name == "link":
            self.player = lone_link()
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

    def hold(self, aim):
        """Somebody else holds this stick, he only says what he would do. As long as no shot of his runs, his next order begins where the stick really is."""
        if self.memory[31] == 0:
            mind = list(self.memory)
            mind[29], mind[30], mind[33] = map(float, aim)
            self.memory = tuple(mind)
            if self.name == "pickup":
                self.player.player.mem = self.memory


def planner(seed, name="search"):
    """The man who imagines (imagine.py). Without a C++ compiler or a graphics card there is no fast rink, and he says so."""
    from research.brain import imagine
    return (imagine.Better if name == "better" else imagine.Planner)(seed=int(np.random.default_rng(seed).integers(1 << 30)))


class Ours:
    """Our own brain for a whole team. It thinks along all the time, and it remembers the orders that its seats really got (as in helper.py)."""

    read = {}                                   # the files that were read, so that all teams with the same brain can think together

    def __init__(self, brain, side, roles, seed=0):
        """brain: a net.Brain, or a file. FILE@teacher and FILE@good say in whose way it plays, else it is the way that stands in the file."""
        from research.brain import net
        from research.brain.apprentice import NIGHT, style
        from research.brain.player import Player
        self.digest, way = "made up", ""
        if not isinstance(brain, net.Brain):
            file, _, way = str(brain).partition("@")
            path = Path(file).resolve()
            if path not in self.read:
                self.read[path] = net.load(path), sha256(path.read_bytes()).hexdigest()
            brain, self.digest = self.read[path]
        self.player, self.side, self.roles, self.n = Player(brain, seed=int(np.random.default_rng(seed).integers(1 << 30)), **NIGHT), side, roles, -1
        self.player.style, self.digest = style(way) if way else self.player.style, self.digest[:16] + (f"@{way}" if way else "")

    def think(self, frame, late, n, ticks):
        obs, four = hook.observe(frame.b, late, frame.f[4:10], self.roles, self.side, n, ticks)
        self.said, self.n = hook.checked(self.player.step(obs.copy(), four.copy()), four), n

    @staticmethod
    def together(some, n, ticks):
        """The same for several teams with the same brain in one go, which costs little more than one. some: (ours, frame, late). They share the dice of the first."""
        import torch
        obs, four = (np.stack(v) for v in zip(*(hook.observe(f.b, late, f.f[4:10], o.roles, o.side, n, ticks) for o, f, late in some)))
        p = some[0][0].player
        with torch.inference_mode():
            memory = torch.cat([o.player.memory for o, _, _ in some])
            c, _, _, _, memory = p.brain.act(torch.from_numpy(obs.astype("f4")), torch.from_numpy(four.astype("i8")), memory, p.style, p.heat, p.dice, hide=p.hide, fine=p.fine, numb=p.numb)
        out = np.where(four[..., None] > 0, np.nan_to_num(c.numpy(), nan=0., posinf=0., neginf=0.), 0).astype("f4")
        for k, (o, _, _) in enumerate(some):
            o.player.memory, o.said, o.n = memory[k:k + 1].clone(), hook.checked(out[k], four[k]), n

    def hear(self, orders):
        """orders: 4, 8, what the four seats really did."""
        import torch
        from research.brain import net
        cells = self.player.brain.cells
        with torch.inference_mode():
            given = net.encode(torch.from_numpy(np.array(orders, "f4"))) + 1
            self.player.memory[0, :, cells:cells + 4] = given.to(self.player.memory) * (self.player.memory[0, :, cells:cells + 4] > 0)


def unfollowed(busy, before, stick, order):
    """Is the house player in the middle of a pass or a shot, and the stick is not where he had told it to be? stick: pitch and yaw. order: his last one."""
    return bool(busy in SWING and before == busy and np.abs(stick - order[6:8]).max() > 5)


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
                if switch.brain is not None:
                    self.guests[side, "brain"] = Ours(switch.brain, side, self.roles, switch.seed)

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
            stuck = name != "brain" and self.sat.get(seat // 5) == (seat, name) and self.guests[seat // 5, name].shooting()
            return stuck or ear is not None and n > 0 and unfollowed(busy[seat], before[seat], frame.extra[seat, :2], ear.orders[-2][seat])

        for side, switch in enumerate(self.switches):
            ours = self.guests.get((side, "brain"))
            if ours and ours.n != n:
                ours.think(frame, self.lag[0], n, self.ticks)
            now = switch and switch.decide(n, frame.f[4:10], body, flag, *self.past[0], busy, bound)
            if not now or now[1] == "house":
                self.sat[side] = None
                continue
            seat, name = now
            self.who[n, seat], self.mask[seat] = BOX.index(name), True
            if name == "brain":                 # his stick glides from order to order, as in the nights. There are no 10 ms paths of his
                out[seat, :8], out[seat, 8:] = ours.said[seat % 5], 0
                path.pop(seat, None)
                self.sat[side] = now
                continue
            if (side, name) not in self.guests:
                self.guests[side, name] = planner(switch.seed, name) if name in ("search", "better") else Guest(name)
            guest, before_ = self.guests[side, name], self.sat.get(side)
            if name == "search":                # he needs the whole ice and not the 160 numbers of a league entry. His wrist is at once where he wants it
                out[seat, :8] = guest.step(n, frame.b, self.lag[0], frame.f[4:10], frame.extra[:, :2], frame.extra[:, 3], self.roles, seat, commands, self.sat.get(side) != now)
                if seat in path:
                    path[seat][:] = out[seat, 5:8]
                self.sat[side] = now
                continue
            x = seen(frame.b, self.lag[0], frame.f[4:10], self.roles, seat, commands[seat], n, self.ticks)
            stick = *frame.extra[seat, :2], frame.b[seat, 35]
            if name == "better":                # Link thinks along in this seat, and his next order begins where the stick really is
                link = self.guests.setdefault((side, "link"), None) or Guest("link")
                self.guests[side, "link"] = link
                if before_ in ((seat, "better"), (seat, "link")):
                    link.hold(stick)
                else:
                    link.sit(x, stick)
                word, said = commands[seat, :8].copy(), link.step(x)
                for k, key in enumerate(CONTROLS[:8]):
                    word[k] = said.get(key, word[k])
                out[seat, :8] = guest.step(n, frame.b, self.lag[0], frame.f[4:10], frame.extra[:, :2], frame.extra[:, 3], self.roles, seat, commands, word, link.shooting(), before_ != now)
                if seat in path:
                    path[seat][:] = out[seat, 5:8]
                self.sat[side] = now
                continue
            if before_ == (seat, "better") and name == "link":
                guest.hold(stick)               # the same Link goes on alone
            elif before_ != now:
                guest.sit(x, stick)
            self.sat[side] = now
            said = guest.step(x)
            for k, key in enumerate(CONTROLS):      # the rule of the league, phl_brains/ctu/skater.py: what he does not order stays with the house player
                if key in said:
                    if not np.isfinite(said[key]):
                        raise ValueError(f"{name} gave an order that is no number")
                    out[seat, k] = said[key]
                    if k >= 5 and seat in path:
                        path[seat][:, k - 5] = said[key]
        for side in (0, 1):
            if (side, "brain") in self.guests:
                self.guests[side, "brain"].hear(out[5 * side:5 * side + 4, :8])
        for seat in np.flatnonzero(self.roles != 0):        # the proof goes with every shift
            if not self.who[n, seat]:
                if not np.array_equal(out[seat], commands[seat]) or (seat in path) != (seat in wrists) or seat in path and not np.array_equal(path[seat], wrists[seat]):
                    raise AssertionError(f"Seat {seat} belongs to the house player, and his order was changed")
                self.his += 1
        self.lag.append(frame.b.copy())
        self.past.append((body, flag))
        self.n += 1
        return out, path


def better(tape, play, orders, busy, ticks, sides=None, who="link"):
    """A better teacher for team play than the house player alone: at every loose puck Link's word for our nearest man. One line behind apprentice.teach:

        orders, busy, links = teach(tape, opening, orders, busy, ticks)
        orders, busy, where = level.better(tape, opening, orders, busy, ticks)

    tape: f, b and extra of any shift, whoever has played it. orders T,10,12 and busy T,10: what the house player would have done. ticks: how long the shift
    was meant to be. sides: the teams, 0 and 1. Without it those with two skaters or more, because teach() has Link for a man who is alone anyway.
    Gives orders and busy with Link's word in its places, and these places, T,10 true or false. Everywhere else both are what they were.

    WHEN. The rule that was measured in the real game (LEVEL-1: within 3 s the last to get the puck in 23 of 100 cases more), by the same code, Eyes and Dice:
    begin   nobody has had the puck for 5 decisions, it is slower than 9 m/s, lower than 1 m and not at a goalie, no pass and no shot of ours is on its way.
            Then our man on his feet who is nearest to where it will be in 0.3 s, if that is less than 12 m. When a mate is 2 m nearer for 3 decisions, he goes
    end     he has had it for 9 decisions (0.3 s), a mate or a rival for 5, it is gone (faster than 12 m/s and 3 m away) or at a goalie, or 5 s are over.
            Not in the middle of a shot of Link, nor in a swing of the house player that this stick has not followed, but 14 decisions later at the latest

    MEMORY. The house player has thought along since the first decision of the shift. Link begins anew at each moment, with the stick where it really is, as in
    LEVEL-1. And because somebody else holds the stick, his next order begins there every time, as in teach(), as long as no shot of his runs."""
    from research.brain.helper import alone
    from research.brain.see import compact
    roles, T, word, his = np.asarray(play.roles), len(orders), np.array(orders), np.array(busy)
    out, busy, where = word.copy(), his.copy(), np.zeros((T, 10), bool)
    b, first = np.concatenate([play.b[-4:-1], tape["b"][:T]]), compact(play.b)
    body, flag, _ = compact(b)
    for side in [k for k in (0, 1) if k not in alone(roles) and np.isin(roles[5 * k:5 * k + 4], (1, 2)).any()] if sides is None else sides:
        switch, guest, sat = Dice(only(who)), Guest(who), -1
        switch.begin(side, roles, (play.f[:-1, 4:10], first[0][:-1], first[1][:-1]))
        for t in range(T):
            puck, stick = tape["f"][t, 4:10], tape["extra"][t, :, :2]
            now = switch.decide(t, puck, body[t + 3], flag[t + 3], body[t], flag[t], his[t],
                                lambda seat, name: sat == seat and guest.shooting() or t > 0 and unfollowed(his[t, seat], his[t - 1, seat], stick[seat], word[t - 1, seat]))
            if not now:
                sat = -1
                continue
            seat, aim = now[0], (*stick[now[0]], tape["b"][t, now[0], 35])
            x = seen(tape["b"][t], b[t], puck, roles, seat, word[t, seat], t, ticks)
            if sat != seat:
                guest.sit(x, aim)
                sat = seat
            else:
                guest.hold(aim)
            for key, v in guest.step(x).items():
                out[t, seat, CONTROLS.index(key)] = v
            busy[t, seat], where[t, seat] = 6 if guest.shooting() else 1, True
    return out, busy, where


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


def rinks(jobs, seconds, seed=0):
    """Several shifts side by side in the slow rink (slow.py), the most exact model of the game that we have. jobs: (opening, switches) of each.
    Gives for each what leg() gives."""
    import random

    import torch
    from benchmarks.pond.pond import quick_cross, teams
    from phl_brains.ctu import score
    from research.brain import foretell, house, slow
    from research.teamplay.play import totals
    ticks, rink, lines = HZ * seconds, slow.Rink(len(jobs), seed=seed), []
    torch.set_num_threads(1)
    ears = [house.Ear(team) for team in teams(len(jobs))]

    def seated(ear, switches):
        def ready(opening):
            one = Line(opening, ticks, *switches)
            one.ears = [ear]
            lines.append(one)
            return lambda frame, u, w, t: one.step(frame, u, w)
        return ready

    random.seed(seed), np.random.seed(seed % (1 << 32))         # the house player throws these
    with torch.inference_mode(), quick_cross():
        shifts = [foretell.Shift(opening, None, ear, seated(ear, switches), rink, k) for k, ((opening, switches), ear) in enumerate(zip(jobs, ears))]
        open_, u, paths = np.ones(len(jobs), bool), np.zeros((len(jobs), 10, 12)), [{} for _ in jobs]
        for t in range(ticks):
            teams_ = {}                          # those with the same brain and the same way to play think in one go
            for k in np.flatnonzero(open_):
                for ours in lines[k].guests.values():
                    if isinstance(ours, Ours):
                        teams_.setdefault((id(ours.player.brain), ours.player.style), []).append((ours, shifts[k].frames[-1], lines[k].lag[0]))
            for some in teams_.values():
                Ours.together(some, t, ticks)
            for k in np.flatnonzero(open_):
                u[k], paths[k] = shifts[k].ask(t)
            rink.step(u[:, slow.SEATS, :8].reshape(len(jobs), 2, 4, 8), goalies=u[:, slow.GOALIES], paths=paths)
            for k in np.flatnonzero(open_):
                shifts[k].write(rink, u[k], t)
            open_ &= rink.goal == 0
            if not open_.any():
                break
    out = []
    for s, one, ear in zip(shifts, lines, ears):
        ticks_ = np.concatenate(s.raw)
        metrics, events = score.measure(s.frames, ticks_)
        result = dict(start=s.play.id, roles=s.play.roles.tolist(), frames=len(s.commands), goal=int(s.frames[-1].f[11]), metrics=metrics, events=events)
        result["teams"] = [totals(result, side) for side in (0, 1)]
        out.append((result, one, dict(commands=np.stack(s.commands), ticks=ticks_, orders=np.array(ear.orders), busy=np.array(ear.busy),
                                      **{q: np.stack([getattr(f, q) for f in s.frames]) for q in ("f", "b", "extra")})))
    return out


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


def tries(folder, start, game, seconds=4, brain=None, search=()):
    """The dangerous things first and small, from a loose puck. Two shifts are the proof: the plain hook against a line with both switches on the
    house player, every number of both films. In a third one Link and the pickup player take their seats, then our own brain and the men who imagine. search: their names."""
    opening, films, guests, more = next(o for o in (start("2v2", j) for j in range(40)) if o.kind.startswith("loose")), [], {}, {}
    if search:                                  # he first shows that his rink plays here as it does with us
        from research.brain.imagine import check
        more = dict(imagines=check())
    for name in ("plain", "house", "guests", *(("brain",) if brain else ()), *search):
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
            red, blue = ("link", "pickup") if name == "guests" else (name, name)
            _, other, tape = leg(where, opening, seconds, Dice(only(red), brain=brain if red == "brain" else None), Dice(only(blue), brain=brain if red == "brain" else None), game)
            guests |= {q: int((other.who == k).sum()) for k, q in enumerate(BOX) if k and (other.who == k).any()}
            sheet(dict(roles=opening.roles), other, tape)
    shutil.rmtree(folder / "tries", ignore_errors=True)
    a, b = films
    first = {q: next((k for k in range(min(len(a[q]), len(b[q]))) if not np.array_equal(a[q][k], b[q][k])), None) for q in ("commands", "f", "b", "wrists") if q in a}
    return dict(start=opening.id, decisions=len(a["commands"]), his=one.his, guests=guests, first=first, **more,
                same=len(a["commands"]) == len(b["commands"]) and all(v is None for v in first.values()))


def only(name):
    return tuple(float(q == name) for q in BOX)


def dice(k, odds=ODDS, brains=(None,), stay=None):
    """The cast of a shift of lessons: both teams throw. brains: which of our own brains sit in the box, in turn."""
    return (*plan(k), [Dice(odds, [k, side], brain=brains[(k // len(CYCLE) + k + side) % len(brains)], stay=stay) for side in (0, 1)], None)


def match(k, choose, brain=None, stay=None):
    """The cast of a shift of the test: every opening twice, the switch in red and then in blue, against the plain house player."""
    ours = k % 2
    return (*plan(k // 2), [Dice(seed=[k, side], choose=choose, brain=brain, stay=stay) if side == ours else None for side in (0, 1)], ours)


def begun(folder, cast):
    """The first start writes what plays into cast.json. Gives the names of what is different now, or None for a folder with shifts and no such file.
    As long as nothing was played, the next start writes it anew: the first one may have ended at a wrong file. The parts of --rink begin together, so not there."""
    from contextlib import suppress
    from research.brain.exam import read, write
    file, some = folder / "cast.json", any((folder / "shifts").glob("[0-9]*.json"))
    if some and not read(file):
        return None
    if not read(file) or not some and not (folder / "proof.json").exists() and not read(file).get("rink"):
        with suppress(FileNotFoundError):       # another part of --rink has written it in the same moment
            write(file, cast)
    then = {"first": 0, **read(file)}           # an older file does not say with which number it began. It was 0
    return [k for k in cast if then.get(k) != cast[k]]


def small(folder):
    """May --smoke begin anew here? Only where nothing is lost: no shifts, no proof and no archive, or those of a small run."""
    from research.brain.exam import read
    marks = list((folder / "shifts").glob("[0-9]*.json"))
    facts = [read(p) for p in (folder / "cast.json", *marks) if p.exists()]
    if not any((folder / name).exists() for name in ("shifts", "proof.json", f"{folder.name}.zip")):
        return True
    return bool(facts) and len(marks) <= 3 and all(f.get("seconds") == 3 and not f.get("game", True) for f in facts)


def keep(folder, k, name, opening, seconds, where, ours, switches, result, one, tape, took):
    """Write shift number k down: its arrays first, then its facts, which say that it is done."""
    from research.brain.exam import write
    mark, file = folder / "shifts" / f"{k + 1:04d}.json", folder / "shifts" / f"{k + 1:04d}.npz"
    notes = [{q: v for q, v in d.items() if q not in ("far", "keeper", "swap")} for s in switches if s for d in s.notes]
    facts = dict(format=FORMAT, shift=k + 1, lineup=name, start=opening.id, kind=opening.kind, seconds=seconds, game=where == "game", rink=where == "rink", ours=ours, frames=result["frames"], goal=result["goal"],
                 his=one.his, guest=int((one.who > 0).sum()), players={g: v.digest for (_, g), v in one.guests.items()},
                 brains=[one.guests[side, "brain"].digest if (side, "brain") in one.guests else None for side in (0, 1)], ms=result.get("callMsMedianP95Max"),
                 teams=[{q: t[q] for q in ("gf", "shots", "targets", "transfers", "controlTicks")} for t in result["teams"]], dice=sorted(notes, key=lambda d: d["n"]), took=round(took, 1))
    part = file.with_suffix(".part")
    file.parent.mkdir(parents=True, exist_ok=True)
    with part.open("wb") as f:
        np.savez_compressed(f, **sheet(result, one, tape))
    os.replace(part, file)
    write(mark, facts)
    return facts


def line_of(facts):
    """What the window says about a finished shift."""
    told, t = Counter(d["who"] for d in facts["dice"]), facts["teams"]
    return (f"{time.strftime('%H:%M')} shift {facts['shift']} {facts['lineup']} {facts['start']}: {len(facts['dice'])} dice ({', '.join(f'{q} {told[q]}' for q in BOX if told[q])}), goals {t[0]['gf']}-{t[1]['gf']}, "
            f"shots {t[0]['shots']}-{t[1]['shots']}, puck {t[0]['controlTicks'] / 100:.0f}-{t[1]['controlTicks'] / 100:.0f} s, {facts['frames'] / HZ:.0f} s in {facts['took']:.0f} s")


def rink_play(folder, *, seconds=30, minutes=None, shifts=10 ** 6, cast=dice, batch=6, turn=0, of=1, start=None, say=print):
    """play() in the slow rink, batch shifts at a time. Several processes may share the batches: turn is the number of this one, of how many there are."""
    from research.brain.exam import read
    start, begin, longest, there = start or deck(), time.monotonic(), 0, 0
    for a in range(turn * batch, shifts, of * batch):
        some = range(a, min(a + batch, shifts))
        if all(read(folder / "shifts" / f"{k + 1:04d}.json").get("format") == FORMAT for k in some):
            there += len(some)                  # a batch that was broken off is played again as a whole
            continue
        if minutes is not None and time.monotonic() - begin + 1.2 * longest >= 60 * minutes:
            break
        clock, casts = time.monotonic(), [cast(k) for k in some]
        done = rinks([(start(name, j), switches) for name, j, switches, _ in casts], seconds, 1000003 * (a + 1))
        took = (time.monotonic() - clock) / len(some)
        for k, (name, j, switches, ours), (result, one, tape) in zip(some, casts, done):
            say(line_of(keep(folder, k, name, start(name, j), seconds, "rink", ours, switches, result, one, tape, took)), flush=True)
        there, longest = there + len(some), max(longest, time.monotonic() - clock)
    return there


def play(folder, *, game=True, seconds=30, minutes=None, shifts=10 ** 6, cast=dice, turn=0, of=1, start=None, say=print):
    """Play the shifts that are not there yet. cast(number) gives the line-up, which of its openings, the switch of each team, and our team if it is a match.
    Returns how many shifts there are."""
    from research.brain.exam import read
    start, begin, longest, wrong = start or deck(), time.monotonic(), 0, 0
    there, room = 0, folder / f"room-{turn}"
    for k in range(turn, shifts, of):
        mark, file = folder / "shifts" / f"{k + 1:04d}.json", folder / "shifts" / f"{k + 1:04d}.npz"
        if read(mark).get("format") == FORMAT and file.exists():
            there += 1
            continue
        if minutes is not None and time.monotonic() - begin + 1.2 * longest >= 60 * minutes:
            break
        name, j, _, ours = cast(k)
        clock, opening = time.monotonic(), start(name, j)
        for turn_ in range(2):                  # a shift that breaks gets a second chance
            shutil.rmtree(room, ignore_errors=True)
            room.mkdir(parents=True, exist_ok=True)
            try:
                switches = cast(k)[2]
                result, one, tape = leg(room / f"{k + 1}-{turn_}-{int(time.time())}", opening, seconds, *switches, game)
                facts = keep(folder, k, name, opening, seconds, "game" if game else "pond", ours, switches, result, one, tape, time.monotonic() - clock)
            except Exception:
                say(f"shift {k + 1} in {name} from {opening.id} went wrong\n{traceback.format_exc()}", flush=True)
                continue
            there, longest, wrong = there + 1, max(longest, time.monotonic() - clock), 0
            say(line_of(facts), flush=True)
            break
        else:
            wrong += 1
            if wrong == 3:
                say("SUMMARY THREE SHIFTS IN A ROW WENT WRONG, so I stop here", flush=True)
                break
    shutil.rmtree(room, ignore_errors=True)
    return there


# ---- what came of it -----------------------------------------------------------------------------------------------

# A real pickup, who was the last to get the puck within 3 s, who has it on his blade at 3 s, the seconds with it within 3 s, chances and danger until then
WHAT = dict(one="pickup 1 s", two="pickup 2 s", puck="last to get it in 3 s", blade="on a blade at 3 s", held="seconds with it in 3 s", chance="chances 5 s", risk="danger 5 s")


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
        touched = begin + np.flatnonzero(s["hit"][begin:b, i] > .001) if facts["game"] or facts.get("rink") else [a]
        if len(touched):
            real.append((max(a, int(touched[0])), i))
    real.sort()
    from research.danger.danger import AHEAD, SCALE
    risk = np.r_[0, np.cumsum(danger(puck, body, roles, 0) - danger(puck, body, roles, 1))] * SCALE / HZ / AHEAD
    for d in facts["dice"]:
        t, side, us = d["n"], d["side"], lambda i: 1 if i // 5 == d["side"] else -1
        scored = 0 if not goal else 1 if (goal > 0) == (side == 0) else -1
        known = lambda w: t + w <= T or goal
        first = lambda w: next((us(i) for a, i in real if t <= a < t + w), 0) if known(w) else None
        # A man who has the puck at his die may simply keep it, so there the spell that is going on counts too. At a loose die only a spell that begins
        # after it is an answer: one that is going on is a rival's, whom this team sees 0.1 s late. The published numbers count like this.
        last = [us(i) for a, b, i in runs if a < t + 90 and (a >= t or d.get("kind") == "his" and b >= t)]
        end = goal and t + 90 > T
        # his first hit in this moment, and who has the puck on his blade half a second later
        stop, seats = d["end"] if d.get("end", -1) >= 0 else T, d.get("seats") or [[t, d["seat"]]]
        blow = next((k for (a, i), (b, _) in zip(seats, [*seats[1:], [stop, -1]]) for k in range(a, min(b, T)) if s["hit"][k, i] > .001), None)
        held = sum(us(i) * max(0, min(b, t + 90) - max(a, t)) for a, b, i in runs) + (scored * (t + 90 - T) if end else 0)
        yield dict(shift=facts["shift"], kind=d.get("kind", "loose"), depth=float((1 - 2 * side) * s["puck"][t, 2]), lineup=facts["lineup"], side=side, who=d["who"], odds=d["odds"], why=d["why"], n=t,
                   brain=facts.get("brains", (None, None))[side], risk=float((1 - 2 * side) * (risk[min(t + 150, T)] - risk[t])) if known(150) else None,
                   ours=int((roles[5 * side:5 * side + 4] > 0).sum()), theirs=int((roles[5 - 5 * side:9 - 5 * side] > 0).sum()), reach=d["reach"], rival=d["rival"], speed=d["speed"],
                   one=first(30), two=first(60), puck=None if not known(90) else scored if end else last[-1] if last else 0,
                   blade=None if not known(90) else scored if end else next((us(i) for a, b, i in runs if a <= t + 89 < b), 0), held=held / HZ if known(90) else None,
                   chance=sum(us(i) * c for a, i, c in shots if t <= a < t + 150) if known(150) else None, goal=(scored if t + 150 > T else 0) if known(150) else None,
                   kept=None if blow is None or not (blow + 15 < T or goal) else scored if blow + 15 >= T else next((us(i) for a, b, i in runs if a <= blow + 15 < b), 0),
                   way=float((puck[t + 89, 2] - puck[max(t - 1, 0), 2]) * (1 - 2 * side)) if t + 90 <= T else None)


def rows(folder):
    return [r for facts, s in load(folder) for r in came(facts, s)]


def against(table, who, what, draws=1000, seed=0, base="house"):
    """The mean of a player, of the house player (or another base), and the difference with its 90% range from redrawing whole shifts. Every die counts by 1 / its odds."""
    of = {}
    for r in table:
        if r[what] is not None and r["who"] in (who, base):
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
          ("more men than they", lambda r: r["ours"] > r["theirs"] > 0), ("nearer by a metre", lambda r: r["rival"] - r["reach"] > 1), ("not nearer", lambda r: r["rival"] - r["reach"] <= 1),
          ("a rival within 5 m", lambda r: r["rival"] < 5), ("no rival there", lambda r: r["rival"] >= 5), ("his way under 4 m", lambda r: r["reach"] < 4), ("his way is longer", lambda r: r["reach"] >= 4))
PLAYS_ON = ("has it, all", lambda r: True), ("has it, their end", lambda r: r["depth"] > 7.5), ("has it, elsewhere", lambda r: r["depth"] <= 7.5)


def told(folder):
    """The lines of the summary. Per 100 dice, ours minus theirs."""
    from research.brain.apprentice import commit
    from research.brain.exam import read
    folder, marks = Path(folder), []
    first = next((read(m) for m in sorted((folder / "shifts").glob("[0-9]*.json"))), {})
    if first.get("ours") is not None:
        return [f"{folder.name}, commit {commit()}", *played(folder)]
    table = []
    for facts, s in load(folder):
        marks.append(facts)
        table += list(came(facts, s))
    after, table = [r for r in table if r["kind"] == "his"], [r for r in table if r["kind"] == "loose"]
    if not marks:
        return ["no shift is there yet"]
    out = [f"{folder.name}, commit {commit()}: {len(marks)} shifts from {len({m['start'] for m in marks})} openings, {sum(m['frames'] for m in marks) / HZ / 60:.0f} minutes, {len(table)} dice" + (f" and {len(after)} for who plays on" if after else "")
           + ("" if all(m["game"] for m in marks) else ", IN OUR SLOW RINK AND NOT IN THE GAME" if all(m.get("rink") for m in marks) else ", IN OUR POND AND NOT IN THE GAME")]
    proof = read(folder / "proof.json")
    if proof:
        out.append(f"proof: two shifts of {proof['decisions']} decisions, the plain house player and the switch on house player. "
                   + ("Every number of both films is the same" if proof["same"] else f"First difference {proof['first']}"))
    out.append(f"{sum(m['his'] for m in marks):,} decisions of a seat by the house player, every order and stick path exactly his. {sum(m['guest'] for m in marks):,} by a guest")
    base = {id(some): next((q for q in BOX if any(r["who"] == q for r in some)), "house") for some in (table, after)}       # the first one in the box who has played
    names = " and ".join(dict.fromkeys({"house": "the house player", "link": "Link"}.get(base[id(some)], base[id(some)]) for some in (table, after) if some)) or "nobody"
    out.append(f"per 100 dice, ours minus theirs. In brackets the 90% range of the difference to {names}, whole shifts drawn again")
    for label, fits, whole in [(*g, table) for g in GROUPS] + [(*g, after) for g in PLAYS_ON]:
        part, first_ = [r for r in whole if fits(r)], base[id(whole)]
        for who in BOX[BOX.index(first_) + 1:]:
            count = Counter(r["who"] for r in part)
            cells = {k: against(part, who, k, base=first_) for k in WHAT if label == "all" or k not in ("one", "two")}
            if min(count[who], count[first_]) < 5 or None in cells.values():
                continue
            out.append(f"{label:18} {who:5} {count[who]:3} : {first_} {count[first_]:3} | " + " | ".join(
                f"{WHAT[k]} {100 * c['his']:+.1f} : {100 * c['house']:+.1f} ({100 * c['low']:+.1f} to {100 * c['high']:+.1f})"
                for k, c in cells.items()))
    for who in BOX:
        mine = [r for r in table if r["who"] == who]
        if not mine:
            continue
        ends = Counter(r["why"] or "end of the shift" for r in mine)
        two = Counter(r["two"] for r in mine if r["two"] is not None)
        out.append(f"{who:5} picked up within 2 s, of 100: ours {100 * two[1] / max(sum(two.values()), 1):.0f}, theirs {100 * two[-1] / max(sum(two.values()), 1):.0f}, nobody {100 * two[0] / max(sum(two.values()), 1):.0f}")
        kept = Counter(r["kept"] for r in mine if r.get("kept") is not None)
        if kept:
            gain = against(table, who, "kept", base=base[id(table)]) if who != base[id(table)] else None
            out.append(f"{who:5} hit it himself {sum(kept.values())} times. Half a second later it is, of 100, on our blade {100 * kept[1] / sum(kept.values()):.0f}, on theirs {100 * kept[-1] / sum(kept.values()):.0f}"
                       + (f". Ours minus theirs against {base[id(table)]} {100 * gain['more']:+.0f} ({100 * gain['low']:+.0f} to {100 * gain['high']:+.0f})" if gain else ""))
        out.append(f"{who:5} so it ended: " + ", ".join(f"{k} {v}" for k, v in ends.most_common()) + f". Goals within 5 s {sum((r['goal'] or 0) > 0 for r in mine)}:{sum((r['goal'] or 0) < 0 for r in mine)}")
    t = [sum(m["teams"][s][k] for m in marks for s in (0, 1)) for k in ("gf", "shots", "targets", "transfers", "controlTicks")]
    out.append(f"both teams together: goals {t[0]}, shots {t[1]}, on target {t[2]}, passes {t[3]}, puck {t[4] / 100:.0f} s")
    if marks[-1]["ms"]:
        out.append(f"one decision of the switch and its guests: {np.median([m['ms'][0] for m in marks]):.1f} ms in the middle, {max(m['ms'][2] for m in marks):.0f} ms at most. "
                   f"A shift took {np.median([m['took'] for m in marks]):.0f} s")
    return out


# ---- a small network that chooses ----------------------------------------------------------------------------------

SEES = ("my way", "their way", "my mate's way", "their second's way", "puck fast", "puck up the ice", "puck to the boards", "depth", "off the middle", "my pace", "his pace",
        "ours", "theirs", "my blade", "he handles", "he checks")


def situation(e, seat, busy=None):
    """What the switch sees of a loose puck: 16 numbers of about 1, for a team that attacks up the ice."""
    s, at, v = 1 - 2 * e.side, e.puck[[0, 2]], e.puck[[3, 5]]
    ours, theirs = e.skater & e.own & ~e.down, e.skater & ~e.own & ~e.down
    way = lambda men, k: float(np.r_[np.sort(np.minimum(e.reach[men], 15)), 15., 15.][k])
    pace = lambda i: float(e.v[i] @ (at - e.at[i]) / max(np.hypot(*(at - e.at[i])), .5))
    mine, he, code = way(ours, 0), int(np.where(theirs, e.reach, np.inf).argmin()), -1 if busy is None else int(busy[seat])
    return np.array([mine / 5, (way(theirs, 0) - mine) / 5, (way(ours, 1) - mine) / 5, (way(theirs, 1) - mine) / 5, e.speed / 5, s * v[1] / 5, np.sign(at[0]) * v[0] / 5,
                     s * at[1] / 30, abs(at[0]) / 10, pace(seat) / 5, pace(he) / 5 if theirs.any() else 0, (e.own & e.skater).sum() / 2 - 1, (~e.own & e.skater).sum() / 2 - 1,
                     min(e.gap[seat], 9) / 5, code == 1, code == 5], "f4")


class Chooser:
    """The choose() of Dice. Some small networks say how much better a guest is than the house player here, and the best one plays if he is better at all."""

    def __init__(self, nets, arms, margin=0.):
        self.nets, self.arms, self.margin = [[np.asarray(w, "f8") for w in net] for net in nets], tuple(arms), margin

    def gain(self, x):
        """N x 4: how much better than the house player, in the mean of all networks."""
        x, out = np.atleast_2d(np.asarray(x, "f8")), np.zeros((len(np.atleast_2d(x)), len(BOX)))
        out[:, 1:] = -np.inf
        out[:, [BOX.index(a) for a in self.arms]] = np.mean([np.tanh(x @ a + b) @ c + d for a, b, c, d in self.nets], 0) - self.margin
        return out

    def __call__(self, eyes, seat, busy):
        return np.eye(len(BOX))[self.gain(situation(eyes, seat, busy))[0].argmax()]

    def save(self, path, **facts):
        from research.brain.exam import write
        write(Path(path), dict(format="phl.brain.level.net.1", sees=SEES, arms=self.arms, margin=self.margin, nets=[[np.round(w, 5).tolist() for w in net] for net in self.nets], **facts))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("format") != "phl.brain.level.net.1" or tuple(d["sees"]) != SEES:
            raise ValueError("This network was made for another switch")
        return cls(d["nets"], d["arms"], d["margin"])


def danger(puck, body, roles, side):
    """research/danger/danger.py for any number of men and all moments at once: the chance of a goal of this team within 3 s. Who is not there does not count."""
    from research.danger.danger import HALF, NET, WEIGHTS
    s, skater, own = 1 - 2 * side, np.isin(roles, (1, 2)), np.arange(10) // 5 == side
    x, z, vx, vz = (s * puck[:, k] for k in (0, 2, 3, 5))
    bx, bz, bvx, bvz, tx, tz = (s * body[..., k] for k in (0, 1, 2, 3, 7, 9))
    away = NET - z
    far, deep, gap = np.hypot(x, away), np.hypot(bx, NET - bz), np.hypot(tx - x[:, None], tz - z[:, None])
    near = lambda men: gap[:, men].min(1) if men.any() else np.full(len(x), 99.)
    view = np.where(away > 0, np.arctan2(HALF - x, away) + np.arctan2(HALF + x, away), 0)
    f = (np.log(np.maximum(view, .02)), np.maximum(far - 20, 0), np.clip((away * vz - x * vx) / np.maximum(far, .3), -10, 10), np.log(near(own & skater) + .5),
         np.log(near(~own & skater) + .5), (deep[:, ~own & skater] < far[:, None]).sum(1),
         np.clip((((NET - bz) * bvz - bx * bvx) / np.maximum(deep, .3))[:, skater].mean(1), -10, 10))
    return 1 / (1 + np.exp(-WEIGHTS[0] - np.stack(f, 1) @ np.array(WEIGHTS[1:])))


def moments(facts, s):
    """Red's view of every picture of a shift: T x 5 numbers (whose puck it was last, whose it is, danger, depth, puck up the ice), and the chances of each picture."""
    from research.brain import exam
    puck, body, flag, roles = (np.asarray(s[k], "f8") for k in ("puck", "body", "flag", "roles"))
    runs, _ = exam.spells(puck, body, flag, roles)
    last, now, chances = np.zeros(len(puck)), np.zeros(len(puck)), np.zeros(len(puck))
    for a, b, i in runs:
        last[a:] = now[a:b] = 1 if i < 5 else -1
    for e in exam.count(exam.Shift(facts["lineup"], facts["start"], 0, puck, body, flag, roles, facts["goal"]))[1]:
        if e["kind"] == "shot":
            chances[e["sample"]] += (1 if e["slot"] < 5 else -1) * float(exam.chance(e["metres"]))
    return np.stack([last, now, danger(puck, body, roles, 0) - danger(puck, body, roles, 1), puck[:, 2] / 40, puck[:, 5] / 10], 1), chances


def worth(shifts, ahead=300, every=15, stiff=20.):
    """What a moment is worth: the five numbers of moments() against the chances of the next ten seconds. shifts: (goal, numbers, chances) of each shift."""
    X, y = [], []
    for goal, x, c in shifts:
        total = np.r_[np.cumsum(c), np.full(ahead, c.sum())]
        t = np.arange(0, len(x) - 1 if goal else max(len(x) - ahead, 0), every)
        X.append(x[t])
        y.append(total[t + ahead] - total[t])
    X, y = np.concatenate(X), np.concatenate(y)
    return np.linalg.solve(X.T @ X + stiff * np.diag((X ** 2).mean(0)), X.T @ y)


def lessons(folder, value=None, ahead=90, kind="loose"):
    """All dice of one kind in a folder with what the switch saw, and the payment: the danger for minus against within 3 s, and what the moment after that is worth.

    Chances of shots would be the same in the mean and carry much more luck. Where the answer is known (Link alone against the house player, 287 moments of
    link-duel), chances within 3 s show it with 2.8 standard errors and this payment with 9."""
    from research.danger.danger import AHEAD, SCALE
    every = [(f, s, *moments(f, s)) for f, s in load(folder)]
    value = worth([(f["goal"], x, c) for f, _, x, c in every]) if value is None else value
    out = []
    for f, s, x, c in every:
        total, T = np.cumsum(x[:, 2]) * SCALE / HZ / AHEAD, len(s["who"])
        for d, r in zip(f["dice"], came(f, s)):
            n, sign = d["n"], 1 - 2 * d["side"]
            if n + ahead > T and not f["goal"] or r["kind"] != kind:
                continue
            e, late = Eyes(d["side"], s["roles"]), max(0, n - 3)
            e.look(s["puck"][n], s["body"][n], s["flag"][n], s["body"][late], s["flag"][late])
            end = min(n + ahead, T)
            later = 0. if n + ahead > T else float(x[end] @ value)       # after a goal nothing more comes
            out.append(dict(r, sees=situation(e, d["seat"], s["busy"][n]), pay=sign * float(total[end] - total[n] + later)))
    return out, value


def learn(table, arms=("link", "pickup"), what="pay", hidden=12, nets=20, stiff=(.03, .3, 3., 30.), steps=400, seed=0, folds=5):
    """Small networks for how much better each guest is than the house player, from dice alone. The stiffness that chooses best in shifts it has not seen is taken.

    Returns the Chooser and what it gained there: for each stiffness and for always the same guest, the payment more than the house player gets, with its 90% range."""
    import torch
    table = [r for r in table if r[what] is not None]
    x, y = np.stack([r["sees"] for r in table]).astype("f8"), np.array([r[what] for r in table], "f8")
    group, a = np.array([r["shift"] for r in table]), np.array([BOX.index(r["who"]) for r in table])
    p, ks = np.array([r["odds"] for r in table], "f8"), [BOX.index(k) for k in arms]
    fold = np.random.default_rng(seed).permutation(group.max() + 1)[group] % folds
    here = np.stack([(a == k) - p[:, k] for k in ks], 1)                       # who played, against how often he plays: 0 in the mean, whatever the situation is
    size = y.std() or 1.

    def base(train):
        A = np.c_[x, x ** 2, np.ones(len(x))]
        return A @ np.linalg.solve(A[train].T @ A[train] + 30 * np.eye(A.shape[1]), A[train].T @ y[train])

    def fit(train, hard, seed):
        rng, rest, out = np.random.default_rng(seed), (y - base(train)) / size, []
        for _ in range(nets):                   # each from shifts drawn anew
            some = rng.choice(np.unique(group[train]), len(np.unique(group[train])))
            w = np.bincount(some, minlength=group.max() + 1)[group] * train
            X, H, R, W = (torch.tensor(np.asarray(q[w > 0], "f4")) for q in (x, here, rest, w))
            torch.manual_seed(int(rng.integers(1 << 30)))
            net = [torch.randn(x.shape[1], hidden) * .5, torch.randn(hidden) * .5, torch.zeros(hidden, len(ks)), torch.zeros(len(ks))]
            for q in net:
                q.requires_grad_(True)
            step = torch.optim.Adam(net, .02)
            for _ in range(steps):
                step.zero_grad()
                gain = torch.tanh(X @ net[0] + net[1]) @ net[2] + net[3]
                loss = (W * (R - (H * gain).sum(1)) ** 2).sum() / W.sum() + hard / len(X) * ((net[2] ** 2).sum() * 10 + (net[0] ** 2).sum() + net[3].square().sum())
                loss.backward()
                step.step()
            net = [q.detach().numpy().astype("f8") for q in net]
            out.append([net[0], net[1], net[2] * size, net[3] * size])
        return out

    def gained(choice, rest):
        """The payment more than the house player's, from the dice that fell as we would have chosen."""
        rows = np.arange(len(y))
        one = ((a == choice) / p[rows, choice] - (a == 0) / p[:, 0]) * rest
        sums = np.array([(one[group == g].sum(), (group == g).sum()) for g in np.unique(group)])
        draw = sums[np.random.default_rng(seed).integers(0, len(sums), (2000, len(sums)))].sum(1)
        low, high = np.quantile(draw[:, 0] / draw[:, 1], [.05, .95])
        return dict(gain=float(one.mean()), low=float(low), high=float(high), guests=float((choice > 0).mean()))

    rest, told = np.zeros(len(y)), {}
    for f in range(folds):
        rest[fold == f] = (y - base(fold != f))[fold == f]
    for name, k in zip(arms, ks):
        told[f"always {name}"] = gained(np.full(len(y), k), rest)
    for hard in stiff:
        choice = np.zeros(len(y), int)
        for f in range(folds):
            choice[fold == f] = Chooser(fit(fold != f, hard, seed + f), arms).gain(x[fold == f]).argmax(1)
        told[f"network {hard:g}"] = gained(choice, rest)
    best = max(stiff, key=lambda h: told[f"network {h:g}"]["gain"])
    return Chooser(fit(np.ones(len(y), bool), best, seed + 99), arms), told


def played(folder):
    """The table of a match: what our team did more than theirs in a shift, with the 90% range from drawing the openings anew. In the uneven line-ups the
    first shift of an opening has our switch on the bigger side, so an opening counts only when both of its shifts are there."""
    from research.danger.danger import AHEAD, SCALE
    got, facts = {}, []
    for f, s in load(folder):
        x, c = moments(f, s)
        sign, us = 1 - 2 * f["ours"], f["teams"][f["ours"]]
        them = f["teams"][1 - f["ours"]]
        got.setdefault((f["lineup"], f["start"]), {})[f["ours"]] = [us["controlTicks"] / 100 - them["controlTicks"] / 100, us["shots"] - them["shots"], sign * c.sum(),
                                                                   sign * x[:, 2].sum() * SCALE / HZ / AHEAD, us["gf"] - them["gf"], us["transfers"] - them["transfers"]]
        facts.append(f)
    if not facts:
        return ["no shift is there yet"]
    names, both = ("seconds with the puck", "shots", "chances", "danger", "goals", "passes"), {m: np.mean(list(v.values()), 0) for m, v in got.items() if len(v) == 2}
    sums = [sum(f["teams"][f["ours"] if ours else 1 - f["ours"]][k] for f in facts) for k in ("gf", "shots", "targets", "transfers", "controlTicks") for ours in (True, False)]
    out = [f"the switch against the house player: {len(facts)} shifts from {len(got)} openings where no die of ours has fallen, {sum(f['frames'] for f in facts) / HZ / 60:.0f} minutes, "
           f"{sum(d.get('kind', 'loose') == 'loose' for f in facts for d in f['dice'])} dice at loose pucks, a guest at {sum(d['who'] != 'house' for f in facts for d in f['dice'] if d.get('kind', 'loose') == 'loose')}",
           "ours:theirs goals {}:{}, shots {}:{}, on target {}:{}, passes {}:{}, seconds with the puck {:.0f}:{:.0f}".format(*sums[:8], sums[8] / 100, sums[9] / 100)]
    if len(both) < len(got):
        out.append(f"openings that were played from one side only: {len(got) - len(both)} of {len(got)}. They are left out of the comparison below")
    if not both:
        return out
    pairs = np.array(list(both.values()))
    draw = pairs[np.random.default_rng(0).integers(0, len(pairs), (4000, len(pairs)))].mean(1)
    low, high = np.quantile(draw, [.05, .95], 0)
    out += [f"more than they in a shift of {facts[0]['seconds']} s, {n}: {m:+.3f} ({a:+.3f} to {b:+.3f})" for n, m, a, b in zip(names, pairs.mean(0), low, high)]
    for k in sorted({m[0] for m in both}):
        part = np.array([v for m, v in both.items() if m[0] == k])
        out.append(f"  {k}: " + ", ".join(f"{n} {m:+.2f}" for n, m in zip(names, part.mean(0))))
    who = sorted({f"{q} {v}" for f in facts for q, v in f.get("players", {}).items()})
    out.append("who sat down: " + (", ".join(who) or "nobody") + f". {sum(f.get('guest', 0) for f in facts):,} decisions of a seat by a guest, {sum(f.get('his', 0) for f in facts):,} by the house player, every order and stick path of these exactly his")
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
    p.add_argument("folder", type=Path, nargs="?", help="where everything goes. Only the small run may leave it out, and it never deletes a longer run")
    p.add_argument("--limit-minutes", type=float, default=75, help="of playing, over all starts together")
    p.add_argument("--seconds", type=int, default=30, help="length of a shift")
    p.add_argument("--shifts", type=int, default=10 ** 6)
    p.add_argument("--first", type=int, default=0, metavar="K", help="begin at number K of the openings and of the dice, for a second run that shall not repeat the first. Not for a match")
    p.add_argument("--odds", type=float, nargs="+", default=ODDS, metavar="SHARE", help=f"how often each of them: {', '.join(BOX)}. Who is not named never plays")
    p.add_argument("--stay", type=float, nargs="+", metavar="SHARE", help="a second die, when a man has had the puck for 0.3 s: how often each of them plays on. Without it always the house player")
    p.add_argument("--match", metavar="NET", help="a match against the plain house player from the 108 openings of the test. A network (.json), or the name of a guest who always goes")
    p.add_argument("--brain", nargs="+", default=[], metavar="FILE", help="our own brains for the box, in turn. A match takes the first. FILE@teacher: it plays in the teacher's way")
    p.add_argument("--no-game", action="store_true", help="in our pond, which is a model of the game")
    p.add_argument("--rink", action="store_true", help="in the slow rink of slow.py, the most exact model of the game that we have")
    p.add_argument("--part", default="1/1", help="with --rink: 2/3 plays the second third, so that three processes can share the work and the folder")
    p.add_argument("--smoke", action="store_true", help="three shifts of three seconds without the game")
    p.add_argument("--table", action="store_true", help="play nothing")
    a = p.parse_args(argv)
    if a.folder is None and not a.smoke:
        p.error("the following arguments are required: folder")
    if a.first and (a.match or a.first < 0):
        p.error("--first is for the dice, a match has its own openings, and it counts from 0")
    if any(v is not None and (len(v) > len(BOX) or min(v) < 0 or sum(v) <= 0) for v in (a.odds, a.stay)):
        p.error(f"--odds and --stay need a share for each of {', '.join(BOX)}")
    a.odds, a.stay = (v and (*v, *(0.,) * (len(ODDS) - len(v))) for v in (a.odds, a.stay))      # five places at least, as in every folder that was begun before
    if not a.brain and (a.odds[BOX.index("brain")] > 0 or a.match == "brain" or a.stay and a.stay[BOX.index("brain")] > 0):
        p.error("--brain FILE is missing")
    part, parts = (int(v) for v in a.part.split("/"))
    if a.smoke:
        a.no_game, a.seconds, a.shifts, a.folder = True, 3, min(a.shifts, 3), a.folder or Path("local/level-smoke")
    folder = (ROOT / a.folder).resolve()
    if a.smoke and not a.table and not small(folder):
        print(f"{folder.name} holds more than a small run, so the small run goes to local/level-smoke")
        folder = (ROOT / "local/level-smoke").resolve()
        if not small(folder):
            p.error("local/level-smoke holds more than a small run too. Give --smoke a new folder")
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
    room = folder / f"part-{part}" if a.rink else folder
    room.mkdir(exist_ok=True)
    held, names = tonight.lock(room), tonight.secrets()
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
        with (room / "log.txt").open("a", encoding="utf-8") as f:
            f.write(text + "\n")

    try:
        cli.numerics()
        if a.smoke:
            shutil.rmtree(folder / "shifts", ignore_errors=True)
            for name in ("proof.json", "cast.json"):
                (folder / name).unlink(missing_ok=True)
        game = not (a.no_game or a.rink)
        files = [str(b).partition("@") for b in a.brain]
        name_of = lambda file: sha256(Path(file).read_bytes()).hexdigest()
        other = begun(folder, dict(match=name_of(a.match) if a.match and a.match.endswith(".json") else a.match,
                                   brains=[name_of(file) + at + way for file, at, way in files], odds=list(a.odds), stay=a.stay and list(a.stay), seconds=a.seconds, game=game, rink=a.rink, first=a.first))
        if other is None:
            say("This folder was begun before level.py wrote down who plays. It goes on, but nobody checks that these are the same players")
        elif other:
            say(f"SUMMARY This folder was begun with other values for {', '.join(other)}. "
                "Two ways never mix, so give this one a folder of its own. Nothing was played")
            held.close()
            return 1
        spent = 0 if a.rink else sum(read(m).get("took", 0) for m in (folder / "shifts").glob("[0-9]*.json")) / 60
        if not a.rink and not (folder / "proof.json").exists():
            proof = tries(folder, deck(), game, 1 if a.smoke else 4, a.brain[0] if a.brain else None, [q for k, q in enumerate(BOX) if q in ("search", "better") and (a.match == q or any(v and len(v) > k and v[k] > 0 for v in (a.odds, a.stay)))])
            write(folder / "proof.json", proof)
            say(f"SUMMARY READY. {'The game' if game else 'The pond'} and all players work. {proof['decisions']} decisions of the plain house player and of the switch on house player: "
                + ("every number is the same" if proof["same"] else f"first difference {proof['first']}") + f". Guests had {proof['guests']} decisions"
                + (". The man who imagines plays his tries on: {}, {} of 15 fixed ones end as they should".format(*proof["imagines"]) if "imagines" in proof else ""))
        cast, start = lambda k: dice(k + a.first, a.odds, a.brain or (None,), a.stay), None
        if a.match:                             # against the plain house player from openings where no die of ours has fallen. A brain's own loop may have practised there
            choose = Chooser.load(a.match) if a.match.endswith(".json") else lambda eyes, seat, busy: only(a.match)
            cast, start = lambda k: match(k, choose, a.brain[0] if a.brain else None, a.stay), deck(True)
            a.shifts = min(a.shifts, 2 * TEST * len(CYCLE))
        if a.rink:
            n = rink_play(folder, seconds=a.seconds, minutes=a.limit_minutes, shifts=a.shifts, cast=cast, start=start, turn=part - 1, of=parts, say=say)
            say("\n".join(f"SUMMARY {x}" for x in told(folder)))
            return 0 if n else 1
        n = play(folder, game=game, seconds=a.seconds, minutes=max(0., a.limit_minutes - spent), shifts=a.shifts, cast=cast, start=start, say=say)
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
