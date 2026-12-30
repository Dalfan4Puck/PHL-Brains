"""Learning to win: one brain plays itself, its older versions and others in a fast rink, in every line-up at once.

    python -m research.brain.selfplay OUT --start brain.npz --minutes 240 --memory 8
    python -m research.brain.selfplay OUT --smoke              a test of a minute, on a processor too
    python -m research.brain.selfplay OUT --toy --minutes 3    the toy rink and the small network of toy.py

The same command again goes on where it stopped. OUT gets state.npz (everything, every five minutes), log.jsonl (one
line of numbers per minute), older/ (earlier versions) and at the end brain.npz with its SHA-256 and summary.txt.

The method is proximal policy optimisation. A piece is T decisions of all rinks. The network plays it, then learns from it
a few times. A goal counts +1 or -1 for the whole team. The helpers are differences of a potential: whatever a player does,
their sum over a shift, each later one worth a bit less, is minus the potential of the start. So nobody can collect them.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from research.brain.see import FAR, NET, look

HZ, TOKENS = 30, 4                                  # tokens of a skater: feet, yaw, pitch, roll
SKATERS = [0, 1, 2, 3, 5, 6, 7, 8]
KINDS = ("self", "older", "first", "people", "house")   # who sits on the other bench
COUNTS = ("shifts", "minutes", "goals", "puck", "shots", "passes", "steals", "falls", "stuck", "skaters", "asked", "yes")
WEIGHTS = (.3, .1)                                  # of the two helpers. A goal is 1


@dataclass
class Plan:
    """Every number that somebody may want to change."""
    rinks: int = 2048
    piece: int = 32             # decisions between two lessons
    hold: int = 1               # the feet choose again every so many decisions, the stick always
    half_life: float = 5.       # seconds after which a goal counts half. The value of net.py has learned with the same number
    lam: float = .95
    rate: float = 3e-4          # of learning. It moves by itself, so that a lesson changes the play by about `change`
    change: float = .01
    top_rate: float = 1e-3
    judge: float = 1e-3         # the same for the part that says how good a moment is
    epochs: int = 2
    batches: int = 4
    clip: float = .2
    entropy: float = .001       # pay for staying curious. The price below does the same work
    value: float = .5
    helpers: float = 1.         # at the start. Zero after `helpers_end` minutes
    helpers_end: float = 80.
    price: float = .05          # of playing unlike the network that learned from people. Halves every `price_half` minutes
    price_half: float = 60.
    price_floor: float = .005   # never less than this
    older: float = .2           # share of the rinks against older versions
    first: float = .05          # against the frozen first version
    people: float = .05         # against the first version in other styles
    house: float = .0           # against the copy of the house player
    slots: int = 4              # older versions on the ice at the same time
    keep: int = 40              # older versions remembered
    snapshot: int = 100         # lessons between two snapshots
    swap: int = 25              # lessons between two changes of an older version on the ice
    goalies: float = .85        # share of the shifts with goalies
    seconds: float = 30.        # longest shift
    short: float = .5           # share of the shifts that end earlier, at any time after a fifth of it
    styles: tuple = ()          # for the people's bench, numbers of net.py
    question: str = ""          # a name in QUESTIONS: short tasks with a yes or no instead of whole shifts
    drill: float = .75          # share of the rinks that get the question. In the others he plays whole shifts and nothing pays: there he only
    reach: float = 8.           # the nearest skater is at most so many metres from the puck when a question begins. The quiz always has 8
    rest: float = 20.           # has to stay as he was, and the price of being unlike his first version is so many times higher
    calm: int = 0               # 1: he plays in the way `calm` of exam.py, without a look at his last order and with cooler dice
    heads: int = 0              # 1: only the last layers learn, those that turn thoughts into keys and angles. Needs calm=1. His thoughts are
                                # then the same in the lesson as in play, so they are kept and a lesson costs almost nothing
    film: int = 4               # keep one rink of every so many lessons in moments/, so that a teacher can say later what he would do
    seed: int = 0


# ------------------------------------------------------------------------------------------------ rewards and returns

def helpers(puck, body, roles):
    """Two potentials between -1 and 1, seen from red. A function of the moment alone, so nothing can be collected twice."""
    ahead = puck[:, [0, 2]] + .4 * puck[:, [3, 5]]                      # where the puck will be in .4 s
    ahead = ahead.clamp(ahead.new_tensor((-22., -46.)), ahead.new_tensor((22., 46.)))
    far = [(ahead - ahead.new_tensor((0., way * NET))).norm(dim=-1) for way in (1, -1)]
    near = torch.exp(-far[0] / 12) - torch.exp(-far[1] / 12)
    gap = (body[:, SKATERS, 7:10] - puck[:, None, :3]).norm(dim=-1)
    gap = torch.where(roles[:, SKATERS] > 0, gap, FAR).view(-1, 2, 4).amin(-1)
    ours = torch.exp(-gap[:, 0] / 3) - torch.exp(-gap[:, 1] / 3)
    return torch.stack((near, ours), -1)


def gains(reward, value, last, over, gamma, lam):
    """How much better than expected each decision went. reward, value, over: T, B. last: B, the value after the piece."""
    out, ahead, after = torch.zeros_like(value), torch.zeros_like(last), last
    for t in range(len(reward) - 1, -1, -1):
        on = (~over[t]).to(value)
        ahead = reward[t] + gamma * on * after - value[t] + gamma * lam * on * ahead
        out[t], after = ahead, value[t]
    return out


def mean(x, there):
    """The mean over the skaters who are there."""
    return (x * there).sum(-1) / there.sum(-1).clamp(min=1)


class Loose:
    """The loose puck: which side gets it? A side has got it when the blade of one of its skaters has really hit the puck and he has then kept
    control for 11 decisions (0.35 s). Control is the rule of research/loose_puck (CODEX, pull request 35): the puck is within 0.88 m of his
    blade, 0.12 m nearer than to any other, not 8 m/s faster or slower than he is, low, and he stands on his feet. He may lose it for four
    decisions while it stays within 1.45 m and nobody else has it. A puck in the net or on its roof is never his: in the rink a stick goes
    through the net."""

    kinds = ("loose open", "loose boards", "loose corner", "loose behind", "loose front")
    seconds, held, blow, half_life = 3., 11, .001, 2.
    often = {(1, 0): 1., (1, 1): 1.5, (2, 1): 1., (1, 2): 1., (2, 2): 1., (3, 1): .3, (1, 3): .3, (3, 2): .5, (2, 3): .5, (3, 3): .7,
             (4, 1): .5, (1, 4): .5, (4, 2): .2, (2, 4): .2, (4, 3): .3, (3, 4): .3, (4, 4): .7}

    def __init__(self, n, device):
        self.run, self.miss, self.hit = (torch.zeros(n, 8, dtype=torch.long, device=device) for _ in range(3))
        self.reset(slice(None))

    def reset(self, rows):
        self.run[rows], self.miss[rows], self.hit[rows] = 0, 0, 99

    def __call__(self, r):
        """1 where red has got it in this moment, -1 where blue has, else 0."""
        body, puck = r.body, r.puck
        gap = torch.where(r.roles > 0, (body[..., 7:10] - puck[:, None, :3]).norm(dim=-1), FAR)
        (first, second), who = gap.topk(2, 1, largest=False).values.unbind(1), gap.argmin(1, keepdim=True)
        slip = (body.gather(1, who[..., None].expand(-1, 1, 13))[:, 0, 2:4] - puck[:, [3, 5]]).norm(dim=-1)
        fallen = r.flag[..., 3].gather(1, who)[:, 0] > .5
        caged = (puck[:, 0].abs() < 1.5) & (puck[:, 2].abs() > NET - .1) & (puck[:, 2].abs() < NET + 1.4)
        fine = (first < .88) & (second - first > .12) & (slip < 8) & ~fallen & (puck[:, 1] < .5) & ~caged
        own = torch.zeros_like(gap, dtype=torch.bool).scatter(1, who, fine[:, None])[:, SKATERS]
        blows = r.touch[:, SKATERS] > self.blow
        other = blows.sum(1, keepdim=True) > blows.long()               # somebody else has hit it, so an old blow of mine is worth nothing
        self.hit = torch.where(blows, 0, torch.where(other, 99, self.hit + 1))
        wait = (self.run > 0) & ~own & (gap[:, SKATERS] < 1.45) & (self.miss < 4) & ~own.any(1, keepdim=True) & ~caged[:, None]
        self.run = torch.where(own & ((self.run > 0) | (self.hit <= 5)), self.run + 1, torch.where(wait, self.run, 0))
        self.miss = torch.where(wait, self.miss + 1, 0)
        got = (self.run >= self.held).view(-1, 2, 4).any(-1).long()
        return got[:, 0] - got[:, 1]

    @staticmethod
    def fits(s, reach=8.):
        """Which starts are such a question: the puck lies or slides slower than 8 m/s (the rule of research/weak_spots), it is not in the air,
        and the nearest skater is 1.5 m to `reach` away. NumPy arrays of starts.py."""
        far = np.linalg.norm(s["body"][:, SKATERS, :2] - s["puck"][:, None, [0, 2]], axis=-1)
        far = np.where(s["roles"][:, SKATERS] > 0, far, FAR).min(1)
        return (far > 1.5) & (far < reach) & (np.linalg.norm(s["puck"][:, 3:], axis=1) < 8) & (s["puck"][:, 1] < .5)

    @staticmethod
    def near(puck, body, roles):
        """A potential between -1 and 1, seen from red: whose best blade is nearer to the puck."""
        gap = (body[:, SKATERS, 7:10] - puck[:, None, :3]).norm(dim=-1)
        gap = torch.where(roles[:, SKATERS] > 0, gap, FAR).view(-1, 2, 4).amin(-1)
        worth = .5 * torch.exp(-gap / 3) + .5 * torch.exp(-gap / .7)
        return .5 * (worth[:, 0] - worth[:, 1])


QUESTIONS = {"loose": Loose}
CALM = (.3, .5, .5, .5)                                                 # the dice of the way `calm` in exam.py, for feet, yaw, pitch and roll


def cool(brain, heat):
    """The same network with its scores divided by these heats. At heat 1 it now draws exactly as the old one did at `heat`."""
    with torch.no_grad():
        for part, h in zip(brain.pick, heat):
            part[-1].weight /= h
            part[-1].bias /= h
    return brain


# ------------------------------------------------------------------------------------------------ many shifts at once

class Bench:
    """One network and the sides that it plays. Side 2 r is red in rink r, side 2 r + 1 is blue."""

    def __init__(self, net, sides, hold=1, style=None, hide=False, numb=False, heat=1.):
        """hide: he does not know his last order. numb: he does not feel his own stick on the way to the puck, see net.numbed."""
        self.net, self.sides, self.hold, self.style, self.thought, self.heat = net, sides, hold, style, None, heat
        self.more = {**({"hide": True} if hide else {}), **({"numb": numb} if numb else {})}
        self.memory = net.start(len(sides), sides.device)
        self.tokens = torch.zeros(len(sides), 4, TOKENS, dtype=torch.long, device=sides.device)

    def act(self, obs, roles, clock, rng):
        """The orders of this bench, and which tokens were really drawn."""
        roles, held = roles[self.sides], torch.zeros_like(self.tokens, dtype=torch.bool)
        held[..., 0] = (clock[self.sides // 2] % self.hold != 0)[:, None]
        keep = (held, self.tokens) if self.hold > 1 else None
        orders, self.tokens, logp, value, self.memory = self.net.act(
            obs[self.sides], roles, self.memory, self.style, self.heat, rng, keep, **self.more)
        there = roles > 0
        return orders, logp, mean(value, there), there[..., None] & ~held

    def cut(self, over):
        """A new shift begins in these rinks: nobody remembers the old one."""
        self.memory = self.memory * ~over[self.sides // 2].view(-1, *[1] * (self.memory.dim() - 1))


class Arena:
    """The rinks, who plays in them, the clocks and the counters."""

    def __init__(self, plan, rink, starts, brain, older=(), first=None, house=None, drills=None):
        self.plan, self.rink, self.starts, self.drills = plan, rink, starts, drills
        n, dev = plan.rinks, rink.puck.device
        self.question = QUESTIONS[plan.question](n, dev) if plan.question else None
        self.asked = torch.rand(n, generator=torch.Generator().manual_seed(plan.seed + 4)).to(dev) < plan.drill * bool(plan.question)
        self.n, self.device, self.rng = n, dev, torch.Generator(dev).manual_seed(plan.seed + 1)
        rows, begin = torch.arange(n, device=dev), 0
        self.kind = torch.zeros(n, dtype=torch.long, device=dev)
        self.slot = torch.full((n,), -1, device=dev)
        self.benches, tail = [], n
        for k, net, share in (*[(1, net, plan.older / len(older)) for net in older], (2, first, plan.first),
                              (3, first, plan.people if plan.styles else 0), (4, house, plan.house)):
            part = rows[tail - int(n * share):tail] if net is not None else rows[:0]
            if len(part):
                tail -= len(part)
                self.kind[part] = k
                self.slot[part] = len(self.benches) if k == 1 else -1
                self.benches.append(Bench(net, 2 * part + 1 - part % 2, plan.hold if k < 3 else 1, hide=plan.calm))
                if k == 3:
                    self.benches[-1].style = torch.full((len(part),), plan.styles[0], device=dev)
        both, one = rows[:tail], rows[tail:]
        self.me = Bench(brain, torch.cat((2 * both, 2 * both + 1, 2 * one + one % 2)).sort().values, plan.hold, hide=plan.calm)
        self.hook = brain.register_forward_hook(lambda net, given, out: setattr(self.me, "thought", out[0])) if plan.heads else None
        self.side = torch.where(self.kind == 0, 0, rows % 2)            # the side whose numbers are counted
        self.clock, self.limit, self.owner, self.since, self.lost = (torch.zeros(n, dtype=torch.long, device=dev) for _ in range(5))
        self.line = torch.zeros(n, 2, dtype=torch.long, device=dev)
        self.fresh, self.shot = (torch.zeros(n, dtype=torch.bool, device=dev) for _ in range(2))
        self.fell, self.spot = torch.zeros(n, 8, dtype=torch.bool, device=dev), torch.zeros(n, 2, device=dev)
        self.weight = torch.stack([self.lineups(solo=k == 0) for k in range(len(KINDS))]).to(dev)
        self.task = torch.zeros(5, 5, device=dev)                       # how often the question gets each line-up
        for (a, b), w in (self.question.often if self.question is not None else {}).items():
            self.task[a, b] = w
        self.tally = torch.zeros(len(KINDS), 5, 5, 2, len(COUNTS), dtype=torch.float64, device=dev)
        self.score = torch.zeros(max(1, len(older)), 2, dtype=torch.float64, device=dev)
        self.shown = 0                                                  # the rink that is filmed
        self.refill(rows, first=True)
        self.phi = self.potential()

    @staticmethod
    def lineups(solo):
        """How often each line-up is drawn, [mine, theirs]. Later the hard ones come more often."""
        w = torch.zeros(5, 5)
        for a in range(1, 5):
            for b in range(1, 5):
                w[a, b] = 1. if abs(a - b) < 2 else .6
            w[a, 0] = solo * (1.5 if a == 1 else .3)
        return w

    def rand(self, n):
        return torch.rand(n, generator=self.rng, device=self.device)

    def potential(self):
        now = self.rink.puck, self.rink.body, self.rink.roles
        h = helpers(*now)
        h = (h * h.new_tensor(WEIGHTS)).sum(-1)
        return h if self.question is None else torch.where(self.asked, self.question.near(*now), h)

    def refill(self, rows, first=False):
        """New shifts for these rinks: a line-up, a start and a clock. first: some are half over already, so that not all end at the same moment."""
        n, kind = len(rows), self.kind[rows]
        weight = self.weight[kind]
        if self.question is not None:                                   # nobody is alone where somebody else is to play against him
            task = self.task * ((torch.arange(5, device=self.device) > 0) | (kind == 0)[:, None])[:, None]
            weight = torch.where(self.asked[rows][:, None, None], task, weight)
        pick = torch.multinomial(weight.flatten(1), 1, generator=self.rng)[:, 0]
        mine, theirs = pick // 5, pick % 5
        flip = torch.where(kind == 0, self.rand(n) < .5, self.side[rows] == 1)
        line = torch.stack((torch.where(flip, theirs, mine), torch.where(flip, mine, theirs)), -1)
        self.line[rows] = line
        top = int(self.plan.seconds * HZ)
        short = (top * (.2 + .8 * self.rand(n))).long()
        limit = torch.where(self.rand(n) < self.plan.short, short, top)
        asked, left, goalie = self.asked[rows], limit, self.rand(n) < self.plan.goalies
        if self.question is not None:                                   # he does not know that a question ends: his clock shows a normal shift
            limit = torch.where(asked, int(self.question.seconds * HZ), limit)
            left = torch.where(asked, limit + ((top - limit) * self.rand(n)).long(), limit)
            self.question.reset(rows)
        self.limit[rows] = limit = (limit * self.rand(n)).long().clamp(min=10) if first else limit
        left = torch.where(asked, left, limit)
        start = self.starts(line, goalie, self.rng) if not asked.all() else None
        if asked.any():
            task = self.drills(line, goalie, self.rng)
            start = task if start is None else {k: torch.where(asked.view(-1, *[1] * (v.dim() - 1)), task[k], v) for k, v in start.items()}
        self.rink.reset(rows, dict(start, remaining=left / HZ) if hasattr(self.rink, "look") else start)
        if self.question is not None:
            self.rink.time[rows] = (top - left).to(self.rink.time) / HZ * asked
        self.clock[rows], self.owner[rows], self.since[rows], self.lost[rows] = 0, -1, 0, 0
        self.fresh[rows], self.shot[rows], self.fell[rows] = True, False, False
        for b in self.benches:
            if b.style is not None:                                     # another style for the people's bench
                ways = torch.tensor(self.plan.styles, device=self.device)
                new = ways[(self.rand(self.n) * len(ways)).long()][b.sides // 2]
                again = torch.zeros(self.n, dtype=torch.bool, device=self.device)
                again[rows] = True
                b.style = torch.where(again[b.sides // 2], new, b.style)

    def seen(self):
        r = self.rink
        obs = r.look() if hasattr(r, "look") else \
            look(r.puck, r.body, r.flag, r.hand, r.roles, r.body3, r.flag3, self.clock / HZ, (self.limit - self.clock) / HZ)
        return obs.flatten(0, 1), r.roles[:, SKATERS].view(-1, 4)

    @torch.no_grad()
    def play(self, scale=0., film=None):
        """One piece. Returns everything that the lesson needs, only for the sides that the brain played itself.
        film: a list that gets the plain state and the orders of one rink, decision by decision."""
        me, r, d = self.me, self.rink, {}
        gamma = .5 ** (1 / (self.plan.half_life * HZ))
        if self.question is not None:
            gamma = torch.where(self.asked, .5 ** (1 / (self.question.half_life * HZ)), gamma)
        begin, rows, way = me.memory, me.sides // 2, 1. - 2 * (me.sides % 2)
        fresh = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        for _ in range(self.plan.piece):
            obs, roles = self.seen()
            out = torch.zeros(2 * self.n, 4, 8, device=self.device)
            out[me.sides], logp, value, drawn = me.act(obs, roles, self.clock, self.rng)
            if self.plan.heads:
                d.setdefault("thought", []).append(me.thought[0].float())
            for b in self.benches:
                out[b.sides] = b.act(obs, roles, self.clock, self.rng)[0]
            if film is not None:
                film.append({k: getattr(r, k)[self.shown].clone() for k in ("puck", "body", "flag", "hand", "roles", "body3", "flag3")}
                            | {"played": out.view(self.n, 2, 4, 8)[self.shown].clone(), "fresh": fresh[self.shown]})
            r.step(out.view(self.n, 2, 4, 8))
            self.clock += 1
            answer = self.question(r) * self.asked if self.question is not None else torch.zeros_like(self.clock)
            x, y, z = r.puck[:, 0].abs(), r.puck[:, 1], r.puck[:, 2].abs()
            self.lost = torch.where((x < 1.6) & (z > NET + .15) & (z < NET + 1.5) & (r.goal == 0), self.lost + 1, 0)
            over = (r.goal != 0) | (answer != 0) | (self.clock >= self.limit) | (self.lost > 20)    # on the roof or in the net without a goal: no pay
            reward = torch.where(answer != 0, answer.to(r.goal), r.goal) + scale * (gamma * self.potential() * ~over - self.phi)
            self.watch(over, answer)
            for k, v in dict(obs=obs[me.sides], roles=roles[me.sides], tokens=me.tokens, logp=logp, value=value, drawn=drawn,
                             fresh=fresh[rows], reward=reward[rows] * way, over=over[rows]).items():
                d.setdefault(k, []).append(v)
            again = over.nonzero()[:, 0]
            if len(again):
                self.refill(again)
                for b in (me, *self.benches):
                    b.cut(over)
            self.phi, fresh = self.potential(), over
        obs, roles = self.seen()
        last = me.net.act(obs[me.sides], roles[me.sides], me.memory, me.style, 1., self.rng, **me.more)[3]
        d = SimpleNamespace(**{k: torch.stack(v) for k, v in d.items()}, memory=begin)
        d.gain = gains(d.reward, d.value, mean(last, roles[me.sides] > 0), d.over, gamma[rows] if torch.is_tensor(gamma) else gamma, self.plan.lam)
        d.back, d.team = d.gain + d.value, (d.roles > 0).any(-1)
        d.strict = torch.ones(len(rows), device=self.device)
        if self.question is not None:
            d.strict[~self.asked[rows]] = self.plan.rest
            d.mute = ~self.asked[rows]
        return d

    def watch(self, over, answer):
        """Count goals, time with the puck, shots, passes, falls and time stuck, for each kind of rival and line-up."""
        r, me = self.rink, self.side
        body, puck, here = r.body[:, SKATERS], r.puck, r.roles[:, SKATERS] > 0
        at, v = puck[:, [0, 2]], puck[:, [3, 5]]
        gap = torch.where(here, (body[..., 7:10] - puck[:, None, :3]).norm(dim=-1), FAR)
        near, who = gap.min(-1)
        slip = (body[torch.arange(self.n, device=self.device), who, 2:4] - v).norm(dim=-1)
        has = (near < .88) & (slip < 8) & (puck[:, 1] < .5)
        new = has & (self.owner >= 0) & (who != self.owner)
        mate = who // 4 == self.owner // 4
        passed = new & mate & (self.since < 90) & ((at - self.spot).norm(dim=-1) > 2)
        way = 1. - 2 * (self.owner // 4)                                # the last man with the puck attacks that way
        fast = v[:, 1] * way
        cross = at[:, 0] + v[:, 0] * (NET - at[:, 1] * way) / fast.clamp(min=1e-3)
        shoot = ~has & (self.owner >= 0) & (self.since < 10) & (fast > 8) & (cross.abs() < 1.9) & ~self.shot
        self.shot = (self.shot | shoot) & ~has
        team = torch.where(has, who, self.owner) // 4
        self.owner = torch.where(has, who, self.owner)
        self.since = torch.where(has, 0, self.since + 1)
        self.spot = torch.where(has[:, None], at, self.spot)
        down = r.flag[:, SKATERS, 3] > .5
        p = body[..., :2].abs()
        edge = (p[..., 0] > 21.2) | (p[..., 1] > 45.2) | ((p - p.new_tensor((9., 33.))).clamp(min=0).norm(dim=-1) > 12.2)
        net = (p[..., 0] < 2.6) & (p[..., 1] > 39.2) & (p[..., 1] < 42.3)
        stuck = here & (edge | net) & (body[..., 2:4].norm(dim=-1) < 1)
        seat, tick, out = torch.arange(8, device=self.device) // 4, 1 / HZ / 60, []
        for s in (me, 1 - me):
            own = seat == s[:, None]
            out.append(torch.stack((over, over * 0 + tick, r.goal == 1 - 2 * s, (has & (team == s)) * tick, shoot & (team == s),
                                    passed & (team == s), new & ~mate & (team == s), (down & ~self.fell & own).sum(-1),
                                    (stuck & own).sum(-1) * tick, (here & own).sum(-1) * tick, over & self.asked, answer == 1 - 2 * s), -1).double())
        self.fell = down
        mine, theirs = self.line.gather(1, me[:, None])[:, 0], self.line.gather(1, 1 - me[:, None])[:, 0]
        self.tally.index_put_((self.kind, mine, theirs), torch.stack(out, 1), accumulate=True)
        done = over & self.fresh & (self.slot >= 0)
        res = torch.stack((.5 + .5 * r.goal * (1 - 2 * me), torch.ones_like(near)), -1) * done[:, None]
        self.score.index_add_(0, self.slot.clamp(min=0), res.double())

    KEPT = ("clock", "limit", "lost", "line", "fresh", "owner", "since", "spot", "shot", "fell", "weight", "tally", "score", "phi")

    def state(self):
        return {k: getattr(self, k) for k in self.KEPT} | {
            "rink": self.rink.state(), "rng": self.rng.get_state(),
            "question": {} if self.question is None else {k: v for k, v in vars(self.question).items() if torch.is_tensor(v)},
            "benches": [{k: getattr(b, k) for k in ("memory", "tokens", "style") if getattr(b, k) is not None}
                        for b in (self.me, *self.benches)]}

    def load(self, state):
        self.rink.load(state["rink"])
        self.rng.set_state(state["rng"].cpu())
        for k in self.KEPT:
            setattr(self, k, state[k].to(self.device).clone())
        for k, v in state.get("question", {}).items():
            setattr(self.question, k, v.to(self.device).clone())
        for b, one in zip((self.me, *self.benches), state["benches"], strict=True):
            for k, v in one.items():
                setattr(b, k, v.to(self.device).clone())


# ------------------------------------------------------------------------------------------------ one lesson

def reading(net, obs, roles, memory, tokens, fresh, hide=False):
    """What another network thinks of a piece, and its memory after the last decision."""
    if not hasattr(net, "before"):
        out = net.evaluate(obs, roles, memory, tokens, fresh, None, True)
        return out[3], out[4]
    x, cells = net(obs, roles, memory, net.before(memory, tokens, fresh), fresh, None, roles > 0 if hide else None)
    return net.scores(x, tokens), torch.cat((cells, (tokens[-1] + 1).to(cells)), -1) * (roles[-1] > 0)[..., None]


class Teacher:
    """Turns pieces of play into better weights."""

    def __init__(self, plan, brain, people=None):
        self.plan, self.brain, self.people, self.chunk = plan, brain, people, 10 ** 9
        if plan.heads:
            if not plan.calm:
                raise ValueError("heads=1 needs calm=1: a brain that sees his last order thinks something else when he plays differently")
            for name, p in brain.named_parameters():
                p.requires_grad_(name.split(".")[0] in ("pick", "after", "good"))
        self.weights = [p for p in brain.parameters() if p.requires_grad]
        judge = {id(p) for p in getattr(brain, "good", torch.nn.Identity()).parameters()}
        parts = [[p for p in self.weights if id(p) not in judge], [p for p in self.weights if id(p) in judge]]
        self.weights = [p for part in parts for p in part]              # the same order as in the optimiser
        self.adam = torch.optim.Adam([dict(params=part, lr=lr) for part, lr in zip(parts, (plan.rate, plan.judge)) if part], eps=1e-5)
        self.rng = torch.Generator().manual_seed(plan.seed + 2)
        self.memory = None                                              # of the network that learned from people

    def loss(self, d, j, price, q=None):
        """The loss of the sides j and what to report. Only tokens that somebody really drew count."""
        p = self.plan
        if p.heads:
            return self.short(d, j, price, q)
        logp, _, value, tables = self.brain.evaluate(
            d.obs[:, j], d.roles[:, j], d.memory[j], d.tokens[:, j], d.fresh[:, j], None, True, **({"hide": True} if p.calm else {}))[:4]
        drawn, there, up = d.drawn[:, j], d.roles[:, j] > 0, d.gain[:, j, None]
        man = drawn.any(-1)
        step = ((logp - d.logp[:, j]) * drawn).sum(-1)
        ratio = step.exp()
        play = -torch.minimum(ratio * up, ratio.clamp(1 - p.clip, 1 + p.clip) * up) * man
        curious = torch.stack([-(z.exp() * z).sum(-1) for z in tables], -1) * drawn
        away = torch.zeros_like(play)
        if q is not None:
            away = (torch.stack([(z.exp() * (z - o[:, j])).sum(-1) for z, o in zip(tables, q)], -1) * drawn).sum(-1) * d.strict[j][:, None]
        wrong = (value - d.back[:, j, None]).square() * there
        total = (play.sum() - p.entropy * curious.sum() + price * away.sum()) / d.men + p.value * wrong.sum() / d.all
        info = torch.stack((*(curious.sum((0, 1, 2)) / d.men), away.sum() / d.men, wrong.sum() / d.all,
                            ((ratio - 1 - step) * man).sum() / d.men, (((ratio - 1).abs() > p.clip) * man).sum() / d.men))
        return total, info.detach()

    def short(self, d, j, price, q):
        """The same loss from the kept thoughts, only for the skaters that are there."""
        p, at = self.plan, d.roles[:, j] > 0
        z, tokens, drawn = d.thought[:, j][at], d.tokens[:, j][at], d.drawn[:, j][at]
        up, back = (x[:, j, None].expand(at.shape)[at] for x in (d.gain, d.back))
        tables, value = self.brain.scores(z, tokens), self.brain.value(z)
        logp = torch.stack([t.gather(-1, tokens[:, k:k + 1])[:, 0] for k, t in enumerate(tables)], -1)
        step, man = ((logp - d.logp[:, j][at]) * drawn).sum(-1), drawn.any(-1)
        ratio = step.exp()
        play = -torch.minimum(ratio * up, ratio.clamp(1 - p.clip, 1 + p.clip) * up) * man
        curious, away = torch.stack([-(t.exp() * t).sum(-1) for t in tables], -1) * drawn, torch.zeros_like(play)
        if q is not None:
            away = (torch.stack([(t.exp() * (t - o[:, j][at])).sum(-1) for t, o in zip(tables, q)], -1) * drawn).sum(-1)
            away = away * d.strict[j][None, :, None].expand(at.shape)[at]
        wrong = (value - back).square()
        total = (play.sum() - p.entropy * curious.sum() + price * away.sum()) / d.men + p.value * wrong.sum() / d.all
        info = torch.stack((*(curious.sum(0) / d.men), away.sum() / d.men, wrong.sum() / d.all,
                            ((ratio - 1 - step) * man).sum() / d.men, (((ratio - 1).abs() > p.clip) * man).sum() / d.men))
        return total, info.detach()

    INFO = ("feet", "yaw", "pitch", "roll", "unlike", "miss", "change", "clipped", "push")

    def lesson(self, d, price=0.):
        """All epochs over one piece. d comes from Arena.play. Returns numbers for the report."""
        p, B, team = self.plan, d.value.shape[1], d.team
        gain, back = d.gain[team], d.back[team]
        trust = 1 - gain.square().mean() / (back - back.mean()).square().mean().clamp(min=1e-9)
        d.gain = (d.gain - gain.mean()) / (gain.std() + 1e-6)
        if hasattr(d, "mute"):                                          # whole shifts next to a question: nothing to win there
            d.gain = d.gain * ~d.mute
        q = self.like_people(d) if price > 0 and self.people is not None else None
        infos = []
        for _ in range(p.epochs):
            for j in torch.randperm(B, generator=self.rng).tensor_split(p.batches):
                j = j.to(team.device)
                d.men, d.all = d.drawn[:, j].any(-1).sum().clamp(min=1), (d.roles[:, j] > 0).sum().clamp(min=1)
                infos.append(self.step(d, j, price, q))
        info = torch.stack(infos)
        out = dict(zip(self.INFO, info.mean(0).tolist())) | dict(
            trust=float(trust), rate=self.adam.param_groups[0]["lr"], change=float(info[-p.batches:, self.INFO.index("change")].mean()))
        rate = out["rate"] * (1.5 if out["change"] < p.change / 2 else 1 / 1.5 if out["change"] > p.change * 2 else 1)
        self.adam.param_groups[0]["lr"] = min(max(rate, 1e-6), p.top_rate)
        return out

    def step(self, d, j, price, q):
        """One step of the optimiser. If the card is full, the batch is cut into smaller parts and starts again."""
        while True:
            try:
                self.adam.zero_grad(set_to_none=True)
                info = 0
                for part in j.split(self.chunk):
                    total, one = self.loss(d, part, price, q)
                    total.backward()
                    info = info + one
                break
            except torch.OutOfMemoryError:
                total = one = None
                self.adam.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                self.chunk = min(self.chunk, len(j)) // 2
                if self.chunk < 8:
                    raise
        push = torch.nn.utils.clip_grad_norm_(self.weights, .5)
        self.adam.step()
        return torch.cat((info, push.detach()[None]))

    @torch.no_grad()
    def like_people(self, d):
        """What the network that learned from people would have done in the same moments: a table for every token."""
        B = d.value.shape[1]
        if self.plan.heads:                                             # the thoughts are the same, only the last layers differ
            return self.people.scores(d.thought, d.tokens)
        if self.memory is None:
            self.memory = self.people.start(B, d.obs.device)
        tables, memory = [], []
        for j in torch.arange(B, device=d.obs.device).split(min(self.chunk, 1024)):
            table, after = reading(self.people, d.obs[:, j], d.roles[:, j], self.memory[j], d.tokens[:, j], d.fresh[:, j], bool(self.plan.calm))
            tables.append(table), memory.append(after)
        self.memory = torch.cat(memory) * ~d.over[-1].view(-1, *[1] * (memory[0].dim() - 1))
        return [torch.cat(t, 1) for t in zip(*tables)]


# ------------------------------------------------------------------------------------------------ files without pickle

def flat(tree, at=""):
    """A tree of dicts, lists, tensors and numbers as named plain arrays."""
    if isinstance(tree, (dict, list, tuple)):
        for k, v in tree.items() if isinstance(tree, dict) else enumerate(tree):
            yield from flat(v, f"{at}{k}/")
    else:
        yield at[:-1], tree.detach().cpu().numpy() if torch.is_tensor(tree) else np.asarray(tree)


def nest(arrays, device="cpu"):
    """The tree again. Numbers in names become lists."""
    tree = {}
    for name, a in arrays.items():
        *way, last = name.split("/")
        spot = tree
        for k in way:
            spot = spot.setdefault(k, {})
        spot[last] = a if a.dtype.kind in "US" else torch.from_numpy(a.copy()).to(device)

    def lists(t):
        if not isinstance(t, dict):
            return t
        t = {k: lists(v) for k, v in t.items()}
        return [t[str(i)] for i in range(len(t))] if t and all(k.isdigit() for k in t) else t
    return lists(tree)


def write(path, tree):
    """The old file stays until the new one is complete."""
    part = path.with_name(path.name + ".part")
    with part.open("wb") as f:
        np.savez(f, **dict(flat(tree)))
    for wait in (0, 1, 5, 20):                                          # a virus scanner may hold the file for a moment
        time.sleep(wait)
        try:
            return os.replace(part, path)
        except PermissionError:
            pass
    raise PermissionError(f"Cannot replace {path.name}. Is it open somewhere?")


def read(path, device="cpu"):
    with np.load(path, allow_pickle=False) as z:
        return nest({k: z[k] for k in z.files}, device)


# ------------------------------------------------------------------------------------------------ the training

class Explosion(Exception):
    """The training went wrong. The text says how."""


class Training:
    """Everything together. turn() is one piece of play and one lesson."""

    def __init__(self, out, plan, brain, make, starts, house=None, device="cpu", drills=None):
        self.out, self.plan, self.device = Path(out), plan, torch.device(device)
        (self.out / "older").mkdir(parents=True, exist_ok=True)
        self.brain, self.house = brain.to(self.device).train(), house
        still = lambda: self.copy(brain)
        self.first, self.others = still(), [still() for _ in range(plan.slots if plan.older > 0 else 0)]
        self.arena = Arena(plan, make(plan.rinks, self.device, plan.seed), starts, self.brain, self.others, self.first, house, drills)
        self.teacher = Teacher(plan, self.brain, self.first if plan.price > 0 else None)
        self.dice = np.random.default_rng(plan.seed + 3)
        self.lessons, self.minutes, self.decisions = 0, 0., 0
        self.pool, self.ice, self.history, self.recent, self.films = [], [0] * len(self.others), [], [], []
        self.snapshot()

    def copy(self, brain):
        import copy
        return copy.deepcopy(brain).to(self.device).eval().requires_grad_(False)

    # how strong the helpers and the price are after so many minutes

    def helper(self):
        return self.plan.helpers * max(0., 1 - self.minutes / max(self.plan.helpers_end, 1e-9))

    def price(self):
        return max(self.plan.price * .5 ** (self.minutes / self.plan.price_half), self.plan.price_floor) if self.plan.price > 0 else 0.

    # older versions

    def snapshot(self):
        """Remember the brain as it is now. The easiest one leaves when there are too many, never the first."""
        weights = {k: v.detach().cpu().clone() for k, v in self.brain.state_dict().items()}
        self.pool.append(dict(name=f"{self.lessons:06d}", weights=weights, score=.5, shifts=0.))
        write(self.out / "older" / f"{self.lessons:06d}.npz", weights)
        if len(self.pool) > self.plan.keep:
            free = [k for k in range(1, len(self.pool) - 1) if k not in self.ice]
            k = max(free, key=lambda k: self.pool[k]["score"])
            self.pool.pop(k)
            self.ice = [i - (i > k) for i in self.ice]

    def swap(self):
        """Write down how the older versions did, then change one of them. Hard ones come more often."""
        for slot, (points, shifts) in enumerate(self.arena.score[:len(self.others)].tolist()):
            if shifts:
                one = self.pool[self.ice[slot]]
                weight = 200 / (200 + shifts)
                one["score"], one["shifts"] = one["score"] * weight + points / shifts * (1 - weight), one["shifts"] + shifts
        self.arena.score.zero_()
        slot = self.lessons // self.plan.swap % len(self.others)
        p = np.array([(1 - one["score"]) ** 2 + .02 for one in self.pool])
        self.ice[slot] = int(self.dice.choice(len(p), p=p / p.sum()))
        self.others[slot].load_state_dict(self.pool[self.ice[slot]]["weights"])
        self.arena.fresh &= self.arena.slot != slot                     # shifts with two different rivals do not count
        for b in self.arena.benches:
            if b.net is self.others[slot]:
                b.memory = b.memory * 0

    def turn(self, minutes=None):
        """One piece, one lesson. minutes: how long it took, for tests that must not depend on the clock."""
        begin = time.perf_counter()
        film = [] if self.plan.film and self.lessons % self.plan.film == 0 else None
        self.arena.shown = self.lessons * 7919 % self.plan.rinks
        d = self.arena.play(self.helper(), film)
        if film:
            self.films.append({k: torch.stack([one[k] for one in film]).cpu().numpy() for k in film[0]})
        middle = time.perf_counter()
        info = self.teacher.lesson(d, self.price())
        self.lessons += 1
        self.decisions += int((d.roles > 0).sum())
        if self.others and self.lessons % self.plan.swap == 0:
            self.swap()
        if self.lessons % self.plan.snapshot == 0:
            self.snapshot()
        end = time.perf_counter()
        self.minutes += (end - begin) / 60 if minutes is None else minutes
        info |= dict(playing=(middle - begin) / (end - begin), men=int((d.roles > 0).sum()), seconds=end - begin,
                     paid=float(d.reward[d.team].abs().mean()))
        self.recent.append(info)
        self.guard(info)
        return info

    def guard(self, info):
        """Better a stop with a clear line than four lost hours."""
        bad = [k for k in ("feet", "yaw", "miss", "change", "push", "trust") if not math.isfinite(info[k])]
        if bad:
            raise Explosion(f"{', '.join(bad)} is not a number after {self.lessons} lessons")
        curious = info["feet"] + info["yaw"] + info["pitch"]
        if self.lessons == 1:
            self.begin = curious
        if curious < .05 * self.begin:
            raise Explosion(f"the play has frozen: curiosity {curious:.3f}, at the start {self.begin:.3f}")
        lately = [i["change"] for i in self.recent[-10:]]
        if len(lately) == 10 and min(lately) > 20 * self.plan.change:
            raise Explosion(f"ten lessons in a row changed the play by more than {min(lately):.2f}")
        if self.lessons % 50 == 0 and len(self.history) > 2:            # what nobody can do is a hole in the rink or in the pay
            t = sum(self.history[-5:])[:, :, :].sum((0, 1, 2))
            goals = t[:, 2].sum() / max(t[0, 1], 1e-9)
            yes = (t[:, 11].sum() / t[0, 10]) if t[0, 10] > 1000 else 0.
            if t[0, 1] > 100 and goals > 4 or yes > .98:
                raise Explosion(f"too good to be true: {goals:.1f} goals a minute, {yes:.0%} of the questions end with a yes. Look at his films before you believe it")

    # numbers for people

    def report(self):
        """One line of numbers about the time since the last one, and the same in log.jsonl."""
        a, r, names = self.arena, self.recent, [k for k in self.recent[-1] if k not in ("men", "seconds")]
        t = a.tally.cpu().numpy().copy()
        a.tally.zero_()
        self.history = [*self.history, t][-60:]
        mean_ = {k: float(np.mean([i[k] for i in r])) for k in names}
        men, seconds = sum(i["men"] for i in r), sum(i["seconds"] for i in r)
        self.recent = r[-10:]
        for i in self.recent:
            i["men"] = i["seconds"] = 0
        now = dict(minutes=round(self.minutes, 2), lessons=self.lessons, decisions=self.decisions, speed=round(men / max(seconds, 1e-9)),
                   helper=round(self.helper(), 4), price=round(self.price(), 5), **{k: float(f"{v:.4g}") for k, v in mean_.items()})
        now["against"] = {KINDS[k]: self.numbers(t[k].sum((0, 1))) for k in range(len(KINDS)) if t[k].sum()}
        with (self.out / "log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(now | {"lineups": self.lineups(t)}) + "\n")
        long = sum(self.history[-10:])                                  # goals are rare, so these are of the last ten lines
        old, me = long[1:4].sum((0, 1, 2)), t.sum((0, 1, 2))
        n = self.numbers(me)
        self.weigh(sum(self.history[-20:]))
        asked = f" | asked {me[0, 10]:.0f}, yes {me[0, 11] / max(me[0, 10], 1):.0%} : {me[1, 11] / max(me[0, 10], 1):.0%}" if self.plan.question else ""
        return (f"{self.minutes:6.1f} min | {self.decisions / 1e6:.2f}M decisions, {now['speed']:,}/s{asked} | against older ones {int(old[0, 2])}-{int(old[1, 2])}"
                f" in {old[0, 1]:.0f} min | an hour: goals {n['goals'][0]:.0f}, shots {n['shots'][0]:.0f}, passes {n['passes'][0]:.0f}, falls {n['falls'][0]:.0f}"
                f" | puck {n['puck'][0]:.0%}, stuck {n['stuck'][0]:.1%} | curious {mean_['feet']:.2f} {mean_['yaw']:.2f} {mean_['pitch']:.2f}"
                f", unlike {mean_['unlike']:.3f}, trust {mean_['trust']:.2f}, change {mean_['change']:.4f}, rate {mean_['rate']:.1e}, helpers {now['helper']:.2f}")

    @staticmethod
    def numbers(t):
        """[mine, theirs] of everything: goals, shots, passes, steals and falls in 60 minutes of play, puck and stuck as shares."""
        out, minutes = {}, max(t[0, 1], 1e-9)
        for k, name in enumerate(COUNTS):
            by = np.array([1, 1]) if name in ("shifts", "minutes", "skaters") else np.array([minutes, minutes]) if name == "puck" else \
                np.maximum(t[:, 9], 1e-9) if name == "stuck" else np.array([minutes, minutes]) / 60
            out[name] = [round(float(v), 4) for v in t[:, k] / by]
        return out

    @staticmethod
    def lineups(t):
        """Goals for, goals against and minutes of every line-up, against others than itself, and of itself."""
        table = {}
        for name, part in (("others", t[1:]), ("self", t[:1])):
            part = part.sum(0)
            table[name] = {f"{a}v{b}": [int(part[a, b, 0, 2]), int(part[a, b, 1, 2]), round(float(part[a, b, 0, 1]), 2)]
                           for a in range(1, 5) for b in range(5) if part[a, b, 0, 1] > 0}
        return table

    def weigh(self, t):
        """The line-ups that go badly against older ones come more often. A line-up is judged from both sides together."""
        t = t[1:].sum(0)
        diff, time_ = t[:, :, 0, 2] - t[:, :, 1, 2], t[:, :, 0, 1]
        diff, time_ = diff + diff.T, time_ + time_.T
        rate = diff / (time_ + 20)                                      # goals a minute, near zero while there is little play
        spread = max(float(np.abs(rate[1:, 1:]).max()), .1)
        hard = torch.from_numpy(np.exp(-np.clip(rate / spread, -1, 1))).float().to(self.device)
        for k in range(len(KINDS)):
            self.arena.weight[k] = Arena.lineups(k == 0).to(self.device) * hard

    # stop and go on

    def state(self):
        adam = self.teacher.adam.state_dict()
        return dict(
            plan=json.dumps(asdict(self.plan)), lessons=self.lessons, minutes=self.minutes, decisions=self.decisions, begin=getattr(self, "begin", 0.),
            brain=self.brain.state_dict(), first=self.first.state_dict(), others=[o.state_dict() for o in self.others], ice=np.array(self.ice, int),
            adam={f"n{i}": one for i, one in adam["state"].items()}, rate=adam["param_groups"][0]["lr"],
            pool=[dict(name=one["name"], score=one["score"], shifts=one["shifts"]) for one in self.pool],
            dice=json.dumps(self.dice.bit_generator.state), order=self.teacher.rng.get_state(), arena=self.arena.state(),
            memory=self.teacher.memory if self.teacher.memory is not None else [], chunk=self.teacher.chunk,
            history=[h for h in self.history[-60:]], recent=[{k: v for k, v in i.items()} for i in self.recent[-10:]])

    def save(self):
        write(self.out / "state.npz", self.state())
        if self.films:                                                  # pieces, decisions, ...: the arrays of README.md and `played`
            (self.out / "moments").mkdir(exist_ok=True)
            np.savez_compressed(self.out / "moments" / f"{self.lessons:06d}.npz",
                                **{k: np.stack([f[k] for f in self.films]) for k in self.films[0]})
            self.films = []

    def load(self):
        s = read(self.out / "state.npz", self.device)
        self.lessons, self.minutes, self.decisions, self.begin = int(s["lessons"]), float(s["minutes"]), int(s["decisions"]), float(s["begin"])
        self.brain.load_state_dict(s["brain"])
        self.first.load_state_dict(s["first"])
        for net, one in zip(self.others, s.get("others", [])):
            net.load_state_dict(one)
        self.ice = s["ice"].tolist()
        if "adam" in s:
            adam = self.teacher.adam.state_dict()
            adam["state"] = {int(i[1:]): one for i, one in s["adam"].items()}
            self.teacher.adam.load_state_dict(adam)
        self.teacher.adam.param_groups[0]["lr"] = float(s["rate"])
        self.pool = [dict(name=str(one["name"]), score=float(one["score"]), shifts=float(one["shifts"]),
                          weights=read(self.out / "older" / f"{one['name']}.npz")) for one in s["pool"]]
        for one in self.pool:                                           # names with points are no lists
            one["weights"] = {k: v for k, v in one["weights"].items()}
        self.dice.bit_generator.state = json.loads(str(s["dice"]))
        self.teacher.rng.set_state(s["order"].cpu())
        self.arena.load(s["arena"])
        self.teacher.memory, self.teacher.chunk = s.get("memory"), int(s["chunk"])
        self.history = [h.cpu().numpy() for h in s.get("history", [])]
        self.recent = [{k: float(v) for k, v in i.items()} for i in s.get("recent", [])]


# ------------------------------------------------------------------------------------------------ the exam and the command

def exam(plan, brain, other, make, starts, rinks, decisions, device="cpu", seed=77):
    """brain against other in every line-up, shifts of 30 s to the first goal, both on both sides. Learns nothing.

    Returns counts [mine, theirs, brain and other, COUNTS] for real contests, and the same for brain and other alone on the ice."""
    alone, tables = [], None
    for nets in ((brain, other), (brain, None), (other, None)):
        p = replace(plan, rinks=rinks if nets[1] is not None else max(8, rinks // 8), older=0., first=float(nets[1] is not None), people=0.,
                    house=0., short=0., seed=seed, piece=30, goalies=1.)
        a = Arena(p, make(p.rinks, device, seed), starts, nets[0], (), nets[1])
        if nets[1] is None:
            a.weight[0, 1:, 1:] = 0
            a.refill(torch.arange(p.rinks, device=device))
        a.tally.zero_()
        for _ in range(decisions // 30):
            a.play()
        if nets[1] is not None:
            tables = a.tally[2].cpu().numpy()
        else:
            alone.append(a.tally[0, :, 0].cpu().numpy())
    return tables, alone


def table(tables, alone, names=("brain", "first")):
    """The exam as text. Both sides of a line-up are added up, so the brain was as often the many as the few."""
    lines = [f"{'line-up':8} {'minutes':>8} {'goals':>11} {'an hour':>13} {'shots':>11} {'passes':>11} {'puck':>11}   {names[0]} : {names[1]}"]
    put = lambda a, b, f="{:.0f}": f"{f.format(a)} : {f.format(b)}"
    total = np.zeros((2, len(COUNTS)))
    row = lambda name, me, him, m: lines.append(
        f"{name:8} {m:8.0f} {put(me[2], him[2]):>11} {put(me[2] / m * 60, him[2] / m * 60, '{:.1f}'):>13} {put(me[4], him[4]):>11}"
        f" {put(me[5], him[5]):>11} {put(100 * me[3] / m, 100 * him[3] / m, '{:.0f}%'):>11}")
    for a in range(1, 5):
        for b in range(1, a + 1):
            t = tables[a, b] + (tables[b, a] if a != b else 0)
            if t[0, 1]:
                row(f"{a}v{b}", t[0], t[1], t[0, 1])
                total += t
    if total[0, 1]:
        row("all", total[0], total[1], total[0, 1])
        g = total[:, 2]
        wide = 1.96 * math.sqrt(max(g.sum(), 1))
        lines.append(f"goals for minus against: {g[0] - g[1]:+.0f}, chance alone gives up to {wide:.0f} either way")
    for a in range(1, 5):
        me, him = (t[a, 0] for t in alone)
        if me[1] and him[1]:
            lines.append(f"{a}v0      {me[1]:8.0f} minutes alone, goals an hour {me[2] / me[1] * 60:.1f} : {him[2] / him[1] * 60:.1f}")
    return "\n".join(lines), total


def pool(path, *more):
    """Openings, made once and then read from a file."""
    if not path.exists():
        one = Openings(*more)
        write(path, dict(all=one.all, at=one.at, each=one.each, gifts=one.gifts))
    one, got = Openings.__new__(Openings), read(path, more[0])
    one.all, one.at, one.each, one.gifts = got["all"], got["at"], int(got["each"]), int(got["gifts"])
    return one


class Openings:
    """Starts from people's games (starts.py), a pool of `each` for every line-up. Half of them as often as in play, the other half
    near a net or with the puck on a stick, because goals are rare. With a question: moments that fit it.
    Games with a number that five divides are only for its quiz (test=True), no lesson sees them.
    Starts that score by themselves are thrown out: they teach only noise."""

    HOT = {"rush": 3, "breakaway": 3, "carry": 2, "loose front": 2, "rebound": 2, "shot": 2, "battle": 1, "pass": 1, "loose open": 1}

    def __init__(self, device, each=1024, seed=0, folder=None, question=None, test=False, make=None, lines=None, reach=8.):
        from research.brain import starts as book
        self.each, more, pools, dice = each, {} if folder is None else {"folder": folder}, [], np.random.default_rng(seed)
        self.at = torch.full((5, 5), -1, dtype=torch.long, device=device)
        keys = ("puck", "body", "flag", "hand", "roles", "body3", "flag3")
        mixes = [((30 if test else 8) * each + 600, {k: 1 for k in QUESTIONS[question].kinds})] if question else [(each // 2, None), (each - each // 2, self.HOT)]
        for red in range(5):
            for blue in range(5):
                if red + blue and (lines is None or (red, blue) in lines or (blue, red) in lines):
                    name = f"{red}v{blue}" if red else f"{blue}v0"
                    got = [book.starts(name, n, seed=seed + 100 * red + 10 * blue + k, kind=kind, **more) for k, (n, kind) in enumerate(mixes)]
                    got = got if red else [book.turned(s) for s in got]
                    pool = {k: np.concatenate([s[k] for s in got]) for k in (*keys, "game")}
                    if question:
                        good = np.flatnonzero(QUESTIONS[question].fits(pool, reach) & ((pool["game"] % 5 == 0) == test))
                        if len(good) < 20:
                            raise ValueError(f"Only {len(good)} starts of {question} for {name}")
                        good = good[:each] if len(good) >= each else dice.choice(good, each)
                        pool = {k: v[good] for k, v in pool.items()}
                    self.at[red, blue] = len(pools) * each
                    pools.append({k: pool[k] for k in keys})
        self.all = {k: torch.as_tensor(np.concatenate([q[k] for q in pools]), device=device) for k in keys}
        self.all = {k: v.float() if v.is_floating_point() else v.long() for k, v in self.all.items()}
        self.gifts = self.fair(make, device, seed) if make is not None else 0

    @torch.no_grad()
    def fair(self, make, device, seed):
        """Throw out the starts whose puck finds an empty net within 2 s although nobody does anything, and those with a skater faster than
        9 m/s (nobody in the recordings is). Returns how many there were."""
        n = len(self.all["puck"])
        rink, rows = make(n, device, seed), torch.arange(n, device=device)
        man = torch.arange(10, device=device) % 5 != 4
        rink.reset(rows, {k: v if k == "puck" else v * man.view(1, 10, *[1] * (v.dim() - 2)).to(v) for k, v in self.all.items()})
        gift = (self.all["body"][..., 2:4].norm(dim=-1) * (self.all["roles"] > 0)).amax(1) > 9
        for _ in range(2 * HZ):
            rink.step(torch.zeros(n, 2, 4, 8, device=device))
            gift |= rink.goal != 0
        good = (~gift).view(-1, self.each)
        other = torch.multinomial(good.float() + 1e-9, self.each, True, generator=torch.Generator(device).manual_seed(seed))
        other = (other + torch.arange(len(good), device=device)[:, None] * self.each).flatten()
        self.all = {k: v[torch.where(gift, other, rows)] for k, v in self.all.items()}
        return int(gift.sum())

    def __call__(self, line, goalie, rng):
        pick = (torch.rand(len(line), generator=rng, device=line.device) * self.each).long().clamp(max=self.each - 1)
        out = {k: v[self.at[line[:, 0], line[:, 1]] + pick] for k, v in self.all.items()}
        keep = goalie[:, None] | (torch.arange(10, device=line.device) % 5 != 4)
        for k, v in out.items():
            if k != "puck":
                out[k] = v * keep.view(*keep.shape, *[1] * (v.dim() - 2)).to(v)
        return out


QUIZ = (1, 0), (1, 1), (2, 1), (1, 2), (2, 2), (3, 3), (4, 1), (1, 4), (4, 4)      # with goalies: 4 against 4 is the 5v5 of the game


@torch.no_grad()
def free(ask, r, near=0.):
    """Where nobody has the puck and it can be asked who gets it: it is slow, low, not in or on a net, and the nearest skater is less than 8 m
    and at least `near` m away."""
    puck = r.puck
    gap = torch.where(r.roles[:, SKATERS] > 0, (r.body[:, SKATERS, :2] - puck[:, None, [0, 2]]).norm(dim=-1), FAR).amin(1)
    caged = (puck[:, 0].abs() < 1.5) & (puck[:, 2].abs() > NET - .1) & (puck[:, 2].abs() < NET + 1.4)
    return (ask.run.amax(1) == 0) & (puck[:, 3:].norm(dim=-1) < 8) & (puck[:, 1] < .5) & (gap < 8) & (gap >= near) & ~caged


@torch.no_grad()
def quiz(plan, brain, rival, make, drills, shifts=48, lines=QUIZ, device="cpu", seed=88, seconds=8., numb=(False, False), heat=(1., 1.)):
    """Who gets the loose pucks? The shifts begin with one, so that his clock and his memory begin together as in the game, and they go on: every
    later loose puck with the nearest skater 1.5 m away or more is a question too. brain is red and blue in turn, rival plays the other side.
    numb: who of the two does not feel his stick. heat: how freely each of them picks. Returns {line-up: [yes of brain, yes of rival, questions, the same three for the questions
    after the first 3 s, seconds to the yes of brain, metres of brain's second man to the puck]}."""
    out = {}
    for mine, theirs in lines:
        rng, rows = torch.Generator(device).manual_seed(seed), torch.arange(shifts, device=device)
        rink, ask, side, clock = make(shifts, device, seed), QUESTIONS[plan.question](shifts, device), rows % 2, torch.zeros_like(rows)
        line = torch.stack((torch.where(side == 0, mine, theirs), torch.where(side == 0, theirs, mine)), -1)
        rink.reset(rows, dict(drills(line, rows >= 0, rng), remaining=torch.full((shifts,), 30., device=device)))
        benches = [Bench(brain, 2 * rows + side, plan.hold, None, plan.calm, numb[0], heat[0])]
        benches += [Bench(rival, 2 * rows + 1 - side, plan.hold, None, plan.calm, numb[1], heat[1])] if theirs else []
        on, since, play, late, sign = rows >= 0, torch.zeros_like(rows), rows >= 0, rows < 0, 1 - 2 * side
        tally, when, far = torch.zeros(6, device=device), [], []
        tally[2] += shifts
        for _ in range(int(seconds * HZ)):
            obs, roles, orders = rink.look().flatten(0, 1), rink.roles[:, SKATERS].view(-1, 4), torch.zeros(2 * shifts, 4, 8, device=device)
            for b in benches:
                orders[b.sides] = b.act(obs, roles, clock, rng)[0]
            rink.step(orders.view(shifts, 2, 4, 8))
            clock, since, answer = clock + 1, since + 1, ask(rink) * sign
            play = play & (rink.goal == 0)                              # a goal ends the shift and says nothing about the question
            for k, won in enumerate((answer > 0, answer < 0)):
                here = won & on & play
                tally[k] += here.sum()
                tally[k + 3] += (here & late).sum()
                when += (since[here] / HZ).tolist() if k == 0 else []
            if mine > 1:
                gap = torch.where(rink.roles[:, SKATERS] > 0, (rink.body[:, SKATERS, :2] - rink.puck[:, None, [0, 2]]).norm(dim=-1), FAR)
                far.append(gap.view(-1, 2, 4)[rows, side].topk(2, 1, largest=False).values[:, 1][on & play].mean())
            on = on & (answer == 0) & (since < int(ask.seconds * HZ))
            new = ~on & play & free(ask, rink, 1.5)
            if new.any():
                ask.reset(new)
                on, since, late = on | new, torch.where(new, 0, since), torch.where(new, clock >= 3 * HZ, late)
                tally[2] += new.sum()
                tally[5] += (new & late).sum()
        out[f"{mine}v{theirs}"] = [*(int(x) for x in tally), round(sum(when) / max(len(when), 1), 2), round(float(torch.stack(far).nanmean()), 1) if far else 0.]
    return out


def marks(before, after=None):
    """The quiz as a table. before: the first version against itself. after: the brain against the first version. In brackets the questions after 3 s."""
    show = lambda q: f"{q[0] / max(q[2], 1):6.0%} : {q[1] / max(q[2], 1):4.0%} of {q[2]:3} ({q[3] / max(q[5], 1):4.0%} : {q[4] / max(q[5], 1):4.0%} of {q[5]:3}), {q[6]:.1f} s, second man {q[7]:4.1f} m"
    lines, tables = ["line-up   " + "   |   ".join(["first version : himself", "brain : first version"][:1 + bool(after)])], [t for t in (before, after) if t]
    every = [[sum(q[k] for q in t.values()) for k in range(6)] + [0., 0.] for t in tables]
    return "\n".join([*lines, *(f"{k:8} " + "   |   ".join(show(t[k]) for t in tables) for k in before), "all      " + "   |   ".join(show(q) for q in every)])


def finish(t, make, starts, rinks, decisions, name="brain.npz", note="", drills=None, ask=True):
    """The exam against the first version, the result file and a summary that can be pasted."""
    was, text, total = t.brain.training, [], 0
    t.brain.eval()
    if ask and t.plan.question:
        known = t.out / f"quiz-first-{rinks}.json"                      # the first version against itself is always the same
        if not known.exists():
            known.write_text(json.dumps(quiz(t.plan, t.first, t.first, make, drills, rinks, device=t.device)), encoding="utf-8")
        ask = [json.loads(known.read_text(encoding="utf-8")), quiz(t.plan, t.brain, t.first, make, drills, rinks, device=t.device)]
        text.append(f"The question `{t.plan.question}`, with starts from games that no lesson has seen. Yes for the one : yes for the other\n{marks(*ask)}")
        total = sum(q[0] - q[1] for q in ask[1].values())
        share = [sum(q[0] for q in one.values()) / sum(q[2] for q in one.values()) for one in ask]
        text.append(f"All line-ups together: {share[0]:.1%} yes before, {share[1]:.1%} after")
        text.append("In brackets the questions later than 3 s after the start of a shift")
        (t.out / "quiz.json").write_text(json.dumps(dict(minutes=t.minutes, before=ask[0], after=ask[1])), encoding="utf-8")
    if ask and starts is not None and not t.plan.question:
        lines, total = table(*exam(replace(t.plan, question=""), t.brain, t.first, make, starts, rinks, decisions, t.device))
        text.append(f"The exam in the practice rink: the brain against its own first version, counted for both sides of every line-up\n{lines}")
    text = "\n".join(text)
    t.brain.train(was)
    path = t.out / name
    if hasattr(t.brain, "config"):
        from research.brain import net
        mine = cool(t.copy(t.brain), [1 / h for h in CALM]) if t.plan.calm else t.brain       # so that the way `calm` of exam.py plays exactly him
        net.save(mine, path, made="selfplay", minutes=round(t.minutes, 1), decisions=t.decisions, hold=t.plan.hold, way="calm" if t.plan.calm else "plain")
    else:
        write(path, t.brain.state_dict())
    code = hashlib.sha256(path.read_bytes()).hexdigest()
    text = (f"SELF-PLAY {note}\n{t.minutes:.1f} minutes, {t.lessons} lessons, {t.decisions / 1e6:.1f} million decisions of skaters on {t.device}\n"
            f"{text}\n"
            f"{path.name} SHA-256 {code}\n")
    (t.out / "summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return total


def ice():
    """The fast rink with the best goalie that is there."""
    from research.brain.rink import Rink
    try:
        from research.brain.keeper import FILE, Keeper
        FILE.stat()
    except (ImportError, OSError):
        print("The goalie is the simple one of rink.py, keeper.json is not there", flush=True)
        return Rink
    print("The goalie is the trained one of keeper.py", flush=True)
    return lambda n, device, seed: Rink(n, device, seed, keeper=Keeper(n, device))


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("out", nargs="?", help="the folder of this training. Only the smoke run can do without")
    a.add_argument("--start", help="brain.npz of the network that learned from people")
    a.add_argument("--minutes", type=float, default=240, help="of training, all runs of this folder together")
    a.add_argument("--memory", type=float, default=8, help="gigabytes of the graphics card that this may use")
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a.add_argument("--smoke", action="store_true", help="everything once, small")
    a.add_argument("--toy", action="store_true", help="the toy rink and the small network of toy.py")
    a.add_argument("--shape", default="small", help="size of the network when there is no --start")
    a.add_argument("--starts", help="folder of moments.npz, see starts.py")
    a.add_argument("--exam", type=int, default=0, help="rinks of the exam at the end, two minutes of play in each. -1: no exam")
    a.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="any number of Plan")
    a = a.parse_args(argv)
    if not a.out:                                                       # for the checks on GitHub, where no starts are
        if not a.smoke:
            raise SystemExit("Which folder? python -m research.brain.selfplay FOLDER, or only --smoke")
        import tempfile
        a.out, a.toy = tempfile.mkdtemp(prefix="selfplay-smoke-"), True
    out, kinds = Path(a.out), {f.name: type(f.default) for f in fields(Plan)}
    given = {k: v if kinds[k] is str else kinds[k](float(v)) for k, v in (x.split("=") for x in a.set)}
    if a.smoke:
        given = dict(rinks=32, older=.25, slots=2, first=.1, people=0., snapshot=2, swap=1, seconds=4., piece=16) | given
        a.minutes = min(a.minutes, .4)
    plan = Plan(**given)
    torch.manual_seed(plan.seed)
    if a.device.startswith("cuda"):
        whole = torch.cuda.get_device_properties(a.device).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1., a.memory / whole), torch.device(a.device).index or 0)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        print(f"{torch.cuda.get_device_name(a.device)}, {whole:.1f} GB, this training takes at most {a.memory:g}")
    drills = tests = None
    if a.toy:
        from research.brain import toy
        brain, make, starts = toy.Small(seed=plan.seed), toy.Rink, toy.starts
        plan = replace(plan, price=0.)
    else:
        from research.brain import net
        make = ice()
        brain = net.load(a.start, a.device) if a.start else net.Brain(**net.SHAPES[a.shape])
        brain, each = cool(brain, CALM) if plan.calm else brain, 64 if a.smoke else 256 if a.device == "cpu" else 2048
        out.mkdir(parents=True, exist_ok=True)
        from research.brain import starts as book
        if not (Path(a.starts or book.DEFAULT) / "moments.npz").exists():
            print("The library of starts is not there yet. I build it once, that takes about four minutes", flush=True)
            book.build(Path(a.starts or book.DEFAULT))
        starts = pool(out / "pool-play.npz", a.device, each, plan.seed, a.starts, None, False, make) if not plan.question or plan.drill < 1 else None
        if plan.question:
            drills = pool(out / "pool-learn.npz", a.device, 2 * each, plan.seed, a.starts, plan.question, False, make, None, plan.reach)
            tests = pool(out / "pool-quiz.npz", a.device, each, plan.seed + 1, a.starts, plan.question, True, make)
        plan = plan if a.start else replace(plan, price=0.)             # nobody to stay close to
    t = Training(out, plan, brain, make, starts, device=a.device, drills=drills)
    if (out / "state.npz").exists():
        t.load()
        print(f"Goes on after {t.minutes:.1f} minutes and {t.lessons} lessons")
    else:
        t.save()
    print(f"{sum(p.numel() for p in brain.parameters()):,} weights, {plan.rinks} rinks, {len(t.arena.me.sides)} sides learn", flush=True)
    line, kept, falls, note = time.monotonic(), time.monotonic(), 0, ""
    try:
        while t.minutes < a.minutes:
            try:
                t.turn()
                now = time.monotonic()
                if now - line > (5 if a.smoke else 60):
                    print(t.report(), flush=True)
                    line = now
                if now - kept > (10 if a.smoke else 300):
                    t.save()
                    kept = now
            except Explosion as bang:
                falls += 1
                print(f"EXPLODED: {bang}", flush=True)
                if falls > 3:
                    raise
                t.load()
                t.teacher.adam.param_groups[0]["lr"] /= 2 ** falls
                print(f"Back to minute {t.minutes:.1f} with a smaller step, try {falls} of 3", flush=True)
        t.save()
    except Explosion as bang:
        note = f"STOPPED ITSELF: {bang}. The numbers are of the last good state"
        t.load()
    except KeyboardInterrupt:
        t.save()
        note = "stopped by hand, the same command goes on"
    small = a.smoke or a.device == "cpu"
    finish(t, make, starts, a.exam or (16 if a.smoke else 256 if small else 2048), 90 if a.smoke else 3600, note=note, drills=tests, ask=a.exam >= 0)
    return 3 if note.startswith("STOPPED") else 0


if __name__ == "__main__":
    sys.exit(main())
