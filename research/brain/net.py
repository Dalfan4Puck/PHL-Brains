"""The brain: one network for every skater, every role and every line-up. PyTorch, processor or graphics card.

It reads the 152 sensors of a skater as ten words (himself with the puck and the rink, then nine others), lets the
skaters of a team look at each other, keeps a memory for each skater, and picks four tokens one after another:
feet (all keys as one choice), yaw, pitch and roll of the stick. An empty place is left out everywhere.

    brain = Brain()                                    # or load("brain.npz")
    memory = brain.start(B)                            # B, 4, M. A row of zeros means: the shift begins
    controls, tokens, logp, value, memory = brain.act(obs, roles, memory)          # obs B,4,152   roles B,4
    logp, entropy, value = brain.evaluate(obs, roles, memory, tokens, fresh=None)  # obs T,B,4,152 roles T,B,4 or B,4

tokens and logp have one number for each of the four choices (..., 4, 4), value and entropy one for each skater (..., 4).

Everything outside of this file speaks in the eight controls of the contract. research/brain/README.md has the shapes.
"""

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .corpus import WHO
from .see import EACH, OTHERS, SELF

STEP = 1.25                                            # degrees between two choices of an angle
SIZES = (72, 149, 85, 9)                               # feet, yaw, pitch, roll
HEADS = ("feet", "yaw", "pitch", "roll")
LUCK = 64                                              # style = who + 64 * luck. who: an index into WHO of corpus.py. Luck: 0 unknown, 1 bad, 2 even, 3 good
SHAPES = dict(                                         # the settings of Brain: small for a processor, middle for a card, big if the card is quick
    small=dict(d=64, layers=1, heads=4, wide=2, cells=64),                  # 0.2 million weights
    middle=dict(d=128, layers=2, heads=4, wide=2, cells=160),               # 0.8 million
    big=dict(d=192, layers=3, heads=6, wide=3, cells=256))                  # 2.5 million
FLAGS = slice(6, 9)                                    # sprinting, sliding, stopping: they give away the last keys
MINE = slice(24, 30)                                   # my own blade: to the right, ahead, up, its speed to the right and ahead, how far from the puck
REST = 0., 1.85, .03                                   # a blade on the ice, so far to the right, ahead and up: the middle of people's games
OFF, AHEAD, TOP, LENGTH = .50, .30, 1.50, 2.50         # the stick as in rink.py: the top hand beside, before and above the feet, and how long the shaft is
TOUCH = .88                                            # a puck nearer to a blade than this is on it, as in sensor 40
SWING = 12                                             # a shot or a pass takes so many decisions, and the puck leaves the blade on the way

# one number for each sensor about me, the puck and the rink: what counts as far or fast
_ME = (30, 30, 8, 8, 8, 1, 1, 1, 1, 1, 1, 15, 45, 1, 1, 10, 10, 10, 1, 12, 12, 5, 15, 12, 2, 2, 1, 10, 10, 5,
       30, 30, 30, 30, 30, 30, 10, 1, 1, 8, 1, 10, 10, 10)
_ONE = (20, 20, 20, 8, 8, 8, 20, 20, 10, 10, 1, 1)     # the same for one of the nine others
_KIND = (0, 0, 0, 1, 1, 1, 1, 2, 3)                    # mate, rival, goalie, our goalie

_FLIP = np.ones(SELF + OTHERS * EACH, "f4")            # what changes its sign when left and right are swapped
_FLIP[[3, 10, 11, 13, 15, 19, 24, 27, 30, 33, 37]] = -1
for _k in range(OTHERS):
    _FLIP[[SELF + EACH * _k + _j for _j in (0, 4, 6)]] = -1
_TURN = np.array([-1, 1, 1, 1, 1, -1, 1, -1], "f4")


def mirror(obs, controls):
    """The same moment with left and right swapped. The stick changes the hand."""
    return obs * obs.new_tensor(_FLIP), controls * controls.new_tensor(_TURN)


def encode(controls):
    """Eight controls as four tokens."""
    c = controls.float()
    keys = c[..., 2:5].round().long()
    feet = ((c[..., 0].round().long() + 1) * 3 + c[..., 1].round().long() + 1) * 8 + keys[..., 0] * 4 + keys[..., 1] * 2 + keys[..., 2]
    yaw = ((c[..., 7].clamp(-92.5, 92.5) + 92.5) / STEP).round().long()
    pitch = ((c[..., 6].clamp(-25, 80) + 25) / STEP).round().long()
    return torch.stack((feet, yaw, pitch, c[..., 5].round().long().clamp(-4, 4) + 4), -1)


def decode(tokens):
    """Four tokens as eight controls."""
    feet, yaw, pitch, roll = tokens.unbind(-1)
    return torch.stack((feet // 24 - 1, feet // 8 % 3 - 1, feet // 4 % 2, feet // 2 % 2, feet % 2, roll - 4,
                        pitch * STEP - 25, yaw * STEP - 92.5), -1).float()


def spell(tokens, known=None):
    """The controls of a token as smooth numbers for the network: keys as switches, angles as waves."""
    c = decode(tokens)
    yaw, pitch = c[..., 7:] * (math.pi / 180), c[..., 6:7] * (math.pi / 180)
    waves = [f(k * a) for a in (yaw, pitch) for k in (1, 2, 4, 8) for f in (torch.sin, torch.cos)]
    keys = [(c[..., j:j + 1] == v).float() for j in (0, 1) for v in (-1, 0, 1)]
    out = torch.cat((*keys, c[..., 2:5], c[..., 5:6] / 4, (c[..., 5:6].abs() > 2).float(), *waves), -1)
    return out if known is None else torch.cat((out * known[..., None], known[..., None].to(out)), -1)


SPELL = 6 + 3 + 2 + 16
PART = (slice(0, 9), slice(11, 19), slice(19, 27), slice(9, 11))      # which of them tell about feet, yaw, pitch, roll
STICK = slice(9, 27)                                   # yaw, pitch and roll together


def feeling(own, left=None, fresh=None):
    """Who feels his stick although it is hidden on the way to the puck: he has the puck, or he had it in the last 12 decisions. Else he would
    lose his stick in the middle of a swing: in 20 whole shots and passes of the house player the puck was on the blade in 55% of the fourth
    steps and in 10% of the eighth. own: T, B, 4, sensor 40. left: B, 4, for how many decisions he still feels it, from the memory.
    fresh: T, B, a new shift begins. Returns T, B, 4 and the new left."""
    t = torch.arange(len(own), device=own.device)[:, None, None]
    had = torch.where(own, t, -99)
    if left is not None:
        had[0] = torch.maximum(had[0], left.round().long() - SWING - 1)
    had = had.cummax(0).values
    if fresh is not None:
        had = torch.where(had < torch.where(fresh[..., None], t, -99).cummax(0).values, -99, had)
    return t - had <= SWING, (SWING - (len(own) - 1 - had[-1])).clamp(min=0)


def numbed(obs, own=None, rest=None):
    """What N skaters see who do not feel their own sticks. A brain that feels his stick learns to order the pose that it has already.

    Whatever his blade does, it seems to be where it ought to be: where the puck will be in 0.1 s, or as near as the stick reaches, and at rest
    in front of him while the puck is far. So a brain that still copies what it sees orders the right pose from the first day, and from there it
    learns when another one is better. This place comes only from where the puck is beside his body, which stays true. So does the one word whether
    he has the puck (sensor 40). His mates see his blade, and what they know he hears. So nobody in the line sees more of a mate's blade than
    whether the puck is on it. own: N, false for somebody in this line who feels his own stick just now, see feeling.
    rest: N, true where the hidden blade seems to be at rest in front of him wherever the puck is. Only lessons do that, see learn.loss."""
    o = obs.clone()
    side, front = o[:, 15] + .1 * (o[:, 19] - o[:, 3]) + OFF * o[:, 10], o[:, 16] + .1 * (o[:, 20] - o[:, 4]) - AHEAD         # from the top hand
    flat, yaw = torch.hypot(side, front), torch.atan2(side, front).clamp(-1.614, 1.614)                                    # 92.5 degrees
    reach = flat.clamp(.43, 2.)                                        # with the blade on the ice, pitch 80 to 37 degrees
    there = torch.stack((reach * yaw.sin() - OFF * o[:, 10], reach * yaw.cos() + AHEAD, torch.full_like(flat, REST[2])), -1)
    near = flat < 3.2 if rest is None else (flat < 3.2) & ~rest
    o[:, 24:27], o[:, 27:29] = torch.where(near[:, None], there, o.new_tensor(REST)), o[:, 3:5]
    o[:, 29] = torch.stack((o[:, 15] - o[:, 24], o[:, 16] - o[:, 25], o[:, 18] - o[:, 26])).norm(dim=0)
    if own is not None:
        o[:, MINE] = torch.where(own[:, None], o[:, MINE], obs[:, MINE])
    mates = o[:, SELF:SELF + 3 * EACH].view(-1, 3, EACH)               # a window into o
    here, has = mates[..., 2] < 100, mates[..., 8] < TOUCH
    mates[..., 6:8] = mates[..., :2] * here[..., None]
    mates[..., 8] = torch.where(here, torch.where(has, .5, (mates[..., 9] - 1.).clamp(min=1.)), mates[..., 8])
    o[:, 43] = mates[..., 8].amin(-1)
    return o


def blade_gap(obs):
    """Sixteen extra inputs about the actual blade, even during the approach.

    The regular approach word can still show an ideal reach. This second
    path measures the error, how quickly it closes and whether the two paths
    miss each other. All projections use only this decision's measurements.
    There is no absolute wrist target or command to copy.
    """
    p = obs[:, 15:17] - obs[:, 24:26]
    v = obs[:, 19:21] - obs[:, 27:29]
    dot = (p * v).sum(-1, keepdim=True)
    time = (-dot / (.25 + v.square().sum(-1, keepdim=True))).clamp(0., .20)
    closest = p + time * v
    vertical = obs[:, 18:19] - obs[:, 26:27]
    gap = obs[:, 29:30]
    near = ((6. - gap) / 3.).clamp(0., 1.)
    speed = dot / p.norm(dim=-1, keepdim=True).clamp(min=.08)
    return near * torch.cat((
        torch.tanh(p / .22), torch.tanh(p / .80), torch.tanh(v / 5.),
        torch.tanh((p + .06 * v) / .31), torch.tanh((p + .14 * v) / .50),
        torch.tanh(closest / .19), torch.tanh(vertical / .16), time * 5.,
        torch.tanh(speed / 6.), torch.exp(-gap / .4),
    ), -1)


def words(obs, clock):
    """The sensors of N skaters as numbers near one: about me (N, A), the others (N, 9, B), and who is there (N, 9)."""
    me, them = obs[:, :SELF], obs[:, SELF:].reshape(-1, OTHERS, EACH)
    here = them[..., 2] < 100
    soft = lambda a, size: torch.tanh(a / size)
    spot, front = me[:, 11:13], me[:, 13:15]                             # my place, and which way I look
    place = lambda r, f: torch.stack((r * front[:, 1:] - f * front[:, :1], r * front[:, :1] + f * front[:, 1:]), -1) + spot[:, None]
    size = obs.new_tensor((15., 45.))
    v, puck, flight, tip, swing = me[:, 3:5], me[:, 15:17], me[:, 19:21], me[:, 24:26], me[:, 27:29]
    base = (me / me.new_tensor(_ME)).clamp(-4, 4)
    if not clock:
        base = torch.cat((torch.zeros_like(base[:, :2]), base[:, 2:]), -1)
    gap, meet = puck - tip, puck + .3 * (flight - v)
    goal, own = me[:, 30:32] / me[:, 32:33].clamp(min=.1), me[:, 33:35] / me[:, 35:36].clamp(min=.1)
    count = torch.stack((here[:, :3].sum(1) / 3, here[:, 3:7].sum(1) / 4, here[:, 7].float(), here[:, 8].float()), -1)
    a = torch.cat((base, soft(gap, .3), (gap / 2).clamp(-4, 4), soft(puck, 1.5), soft(meet, 2), (meet / 8).clamp(-4, 4),
                   soft(flight - swing, 4), soft(flight - v, 4), soft(me[:, 18:19], .2), soft(me[:, 26:27], .2), goal, own,
                   torch.exp(-me[:, 36:37].clamp(min=0)), torch.exp(-me[:, 32:33] / 6), torch.exp(-me[:, 35:36] / 6),
                   torch.exp(-me[:, 41:44] / 2), place(puck[:, :1], puck[:, 1:])[:, 0] / size, count), -1)
    at, go, blade = them[..., 0:2], them[..., 4:6], them[..., 6:8]
    b = torch.cat(((them / them.new_tensor(_ONE)).clamp(-4, 4), soft(at, 3), soft(blade - puck[:, None], 1),
                   ((blade - puck[:, None]) / 5).clamp(-4, 4), ((at - puck[:, None]) / 10).clamp(-4, 4), soft(go - v[:, None], 4),
                   place(at[..., 0], at[..., 1]) / size, torch.exp(-them[..., 2:3] / 3), torch.exp(-them[..., 8:9] / 1.5)), -1)
    return a, b * here[..., None], here


ABOUT, ONE = SELF + 32, EACH + 14


class Block(nn.Module):
    """Everybody looks at everybody who is there, then thinks for himself."""

    def __init__(self, d, heads, wide):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ask, self.tell = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.think = nn.Sequential(nn.Linear(d, wide * d), nn.GELU(), nn.Linear(wide * d, d))
        for w in (self.tell.weight, self.think[2].weight):
            nn.init.normal_(w, std=.02 / d ** .5)
        nn.init.zeros_(self.think[2].bias)

    def forward(self, x, here, first=False):
        """first: only the first one gets a thought. The same number as in the whole table, for a fraction of the work."""
        n, k, d = x.shape
        q, key, v = self.ask(self.norm1(x)).view(n, k, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if first:
            x, q, mask = x[:, :1], q[:, :, :1], here[:, None, None]
        else:
            mask = here[:, None, None] | torch.eye(k, dtype=torch.bool, device=x.device)
        # by hand: the quick kernels of some cards give up above 65,535 skaters at once
        a = (q @ key.transpose(-2, -1)).float() * (d // self.heads) ** -.5
        a = a.masked_fill(~mask, float("-inf")).softmax(-1).to(v) @ v
        x = x + self.tell(a.transpose(1, 2).reshape(*x.shape))
        return x + self.think(self.norm2(x))


class Brain(nn.Module):
    def __init__(self, d=128, layers=3, heads=4, wide=2, cells=160, clock=False, style=2 * LUCK + 1, feedback=False):
        super().__init__()
        self.config = dict(d=d, layers=layers, heads=heads, wide=wide, cells=cells, clock=clock, style=style)
        self.feedback = feedback
        if feedback:
            self.config["feedback"] = True
        self.cells, self.M, self.clock = cells, cells + 5, clock         # what he remembers: his thoughts, his last order, and how long he still feels his stick
        self.style = style                                               # what act and evaluate use when nobody asks for another one
        self.me, self.one = nn.Linear(ABOUT + 2 + 16 * int(feedback), d), nn.Linear(ONE, d)          # and two words: my last order is hidden, my stick is hidden
        self.role, self.kind = nn.Embedding(4, d), nn.Embedding(4, d)
        self.whose, self.luck = nn.Embedding(LUCK, d), nn.Embedding(4, d)
        self.eyes = nn.ModuleList(Block(d, heads, wide) for _ in range(layers))
        self.team, self.plan = Block(d, heads, wide), Block(d, heads, wide)
        self.last = nn.Linear(SPELL + 1, d)                              # my last order
        self.norm = nn.LayerNorm(d)
        self.gru, self.recall = nn.GRU(d, cells), nn.Linear(cells, d)
        self.after = nn.ModuleList(nn.Linear(p.stop - p.start, d) for p in PART[:3])        # what I just chose
        self.pick = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, n)) for n in SIZES)
        self.good = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        for e in (self.role, self.kind, self.whose, self.luck):
            nn.init.normal_(e.weight, std=.02)
        for p in (*self.pick, self.good):
            nn.init.normal_(p[-1].weight, std=.01)
            nn.init.zeros_(p[-1].bias)
        self.shooter = None                                              # a part that decides when to shoot, see shooter.py. Only player.py uses it

    def start(self, n, device=None):
        """An empty memory for n teams."""
        p = self.norm.weight
        return torch.zeros(n, 4, self.M, device=device or p.device)

    def _style(self, style, lead, device):
        """Any way to ask for a style as whole numbers T, B, 4."""
        s = torch.as_tensor(self.style if style is None else style, device=device).long()
        if s.dim() == 1:
            s = s[:, None]
        return s.expand(*lead, 4)

    def forward(self, obs, roles, memory, last, fresh=None, style=None, hide=None, numb=None, rest=None):
        """T decisions of B teams. last: T, B, 4, 4, the order before each decision plus one, 0 if nobody knows it.
        hide: T, B, 4, true where the skater may not know his own last keys. numb: T, B, 4, true where he does not feel his own stick.
        rest: B, true for the teams that then see their blades at rest and not where they ought to be, see numbed.
        Returns the thoughts T, B, 4, D and the new memory."""
        T, B = obs.shape[:2]
        roles = roles.expand(T, B, 4)
        there = roles > 0
        s = self._style(style, (T, B), obs.device)[there]
        seen, secret = obs[there], last[there]
        shut = torch.zeros(len(seen), 1, device=obs.device) if hide is None else hide.expand(T, B, 4)[there][:, None].float()
        dull = torch.zeros_like(shut) if numb is None else numb.expand(T, B, 4)[there][:, None].float()
        if self.feedback:
            measured = blade_gap(seen)
        if numb is not None:
            line = (numb.expand(T, B, 4) & there).any(-1, keepdim=True).expand(T, B, 4)[there]          # his mates may not tell him either
            still = None if rest is None else rest[:, None].expand(T, B, 4)[there]
            seen = torch.where(line[:, None], numbed(seen, dull[:, 0] > 0, still), seen)
        a, b, here = words(seen, self.clock)
        a = torch.cat((a[:, :FLAGS.start], a[:, FLAGS] * (1 - shut), a[:, FLAGS.stop:], shut, dull), -1)
        if self.feedback:
            a = torch.cat((a, measured), -1)
        known = (secret[:, 0] > 0) & (shut[:, 0] == 0)
        told = spell((secret - 1).clamp(min=0), known.float())
        order = self.last(torch.cat((told[:, :STICK.start], told[:, STICK] * (1 - dull), told[:, STICK.stop:]), -1))
        me = self.me(a) + self.role(roles[there].long()) + self.whose(s % LUCK) + self.luck(s // LUCK) + order
        x = torch.cat((me[:, None], self.one(b) + self.kind.weight[list(_KIND)]), 1)
        here = torch.cat((torch.ones_like(here[:, :1]), here), 1)
        for block in self.eyes[:-1]:
            x = block(x, here)
        x = self.eyes[-1](x, here, first=True)
        full = x.new_zeros(T * B * 4, x.shape[-1])
        full[there.reshape(-1)] = x[:, 0]
        crew = there.reshape(T * B, 4)
        full = self.team(full.view(T * B, 4, -1), crew) * crew[..., None]
        kept, memory = self._remember(self.norm(full).view(T, B * 4, -1), memory.reshape(B * 4, -1)[:, :self.cells], fresh)
        full = self.plan(full + self.recall(kept).view(T * B, 4, -1).to(full), crew) * crew[..., None]
        return full.view(T, B, 4, -1), memory.view(B, 4, -1)

    def _remember(self, x, h, fresh):
        """The memory runs over T decisions in full precision. It starts from zero where fresh says so."""
        with torch.autocast(x.device.type, enabled=False):
            x, h = x.float(), h.float()
            if fresh is None:
                out, h = self.gru(x, h[None].contiguous())
                return out, h[0]
            out = []
            new = fresh[:, :, None].expand(-1, -1, 4).reshape(len(x), -1, 1)
            for t in range(len(x)):
                h = torch.where(new[t], torch.zeros_like(h), h)
                y, h = self.gru(x[t:t + 1], h[None].contiguous())
                out.append(y)
                h = h[0]
            return torch.cat(out), h

    def scores(self, z, tokens):
        """What the network thinks of every choice, given the choices before it. Four tables of log-probabilities."""
        told, out = spell(tokens), []
        for j in range(4):
            out.append(F.log_softmax(self.pick[j](z).float(), -1))
            if j < 3:
                z = z + self.after[j](told[..., PART[j]])
        return out

    def value(self, z):
        return self.good(z).float()[..., 0]

    @torch.no_grad()
    def act(self, obs, roles, memory, style=None, heat=1.0, generator=None, keep=None, hide=False, fine=False, numb=False):
        """One decision of B teams. heat: the temperature, one number or four (feet, yaw, pitch, roll). 0 takes the best.
        hide: do not look at the last order. numb: do not feel the own stick on the way to the puck, see feeling and numbed. Then the order for the
        stick does not come from the pose that it has already. "always" hides it with the puck too.
        logp always belongs to heat 1. keep: (which, tokens), both B, 4, 4. Those tokens are given and not drawn.
        fine: angles between the steps, the mean of the choices next to the picked one."""
        there = roles > 0
        shut = there[None] if hide else None
        feels, left = feeling(obs[None, ..., 40] > 0, memory[..., self.cells + 4])
        dull = there[None] & ~(feels & (numb != "always")) if numb else None
        z, h = self(obs[None], roles[None], memory, self.before(memory), None, style, shut, dull)
        z = z[0]
        value, warm = self.value(z), heat if isinstance(heat, (tuple, list)) else (heat,) * 4
        tokens = torch.zeros(*roles.shape, 4, dtype=torch.long, device=obs.device)
        logp, soft = [], {}
        for j in range(4):
            p = F.log_softmax(self.pick[j](z).float(), -1)
            if warm[j] > 0:
                u = torch.rand(p.shape, generator=generator, device=p.device if generator is None else generator.device).to(p.device)
                choice = (p / warm[j] - torch.log(-torch.log(u.clamp(1e-9, 1 - 1e-7)))).argmax(-1)
            else:
                choice = p.argmax(-1)
            if keep is not None:
                choice = torch.where(keep[0][..., j], keep[1][..., j], choice)
            tokens[..., j] = choice
            logp.append(p.gather(-1, choice[..., None])[..., 0])
            if fine and j in (1, 2):
                near = torch.arange(SIZES[j], device=p.device) - choice[..., None]
                q = p.exp() * (near.abs() <= 3)
                soft[j] = (q * near).sum(-1) / q.sum(-1) * STEP
            if j < 3:
                z = z + self.after[j](spell(tokens)[..., PART[j]])
        controls = decode(tokens)
        if fine:
            controls[..., 7] = (controls[..., 7] + soft[1]).clamp(-92.5, 92.5)
            controls[..., 6] = (controls[..., 6] + soft[2]).clamp(-25, 80)
        given = encode(controls) if fine else tokens           # he remembers the angle that he gave, as the lessons do
        memory = torch.cat((h, (given + 1).to(h), left[..., None].to(h)), -1) * there[..., None]
        return controls * there[..., None], tokens * there[..., None], torch.stack(logp, -1) * there[..., None], value * there, memory

    def before(self, memory, tokens=None, fresh=None):
        """The order before each decision of evaluate, plus one. Zero where the shift begins."""
        last = memory[None, ..., self.cells:self.cells + 4].round().long()
        last = last if tokens is None else torch.cat((last, tokens[:-1] + 1))
        return last if fresh is None else last * ~fresh[..., None, None]

    def evaluate(self, obs, roles, memory, tokens, fresh=None, style=None, full=False, hide=False, numb=False):
        """What this network thinks of T decisions that were taken. full: the four tables of log-probabilities too."""
        there = roles.expand(*obs.shape[:3]) > 0
        dull = there & ~(feeling(obs[..., 40] > 0, memory[..., self.cells + 4], fresh)[0] & (numb != "always")) if numb else None
        z, _ = self(obs, roles, memory, self.before(memory, tokens, fresh), fresh, style, there if hide else None, dull)
        tables = self.scores(z, tokens)
        logp = torch.cat([p.gather(-1, tokens[..., j:j + 1]) for j, p in enumerate(tables)], -1) * there[..., None]
        entropy = -sum((p.exp() * p).sum(-1) for p in tables) * there
        out = logp, entropy, self.value(z) * there
        return (*out, tables) if full else out


def grown(old, now):
    """The numbers of an older file in the shapes of today. An input that the old network did not know starts with weight zero:
    it changes nothing until it has been learned. now: the state_dict of the network of today."""
    wide = lambda v, w: F.pad(v, (0, w.shape[1] - v.shape[1])) if v.dim() == 2 and v.shape[0] == w.shape[0] and v.shape[1] < w.shape[1] else v
    return {k: wide(v, now[k]) if k == "me.weight" else v for k, v in old.items()}


def swap(part, path):
    """The finished file takes the place of the old one. Windows may hold that one for a moment, so try again for ten seconds."""
    for k in range(40):
        try:
            return os.replace(part, path)
        except PermissionError:
            time.sleep(.25)
    os.replace(part, path)


def save(brain, path, **notes):
    """Plain numbers, no pickle. The settings are a line of text stored as bytes. Returns the SHA-256 of the file."""
    more = {} if brain.shooter is None else dict(shooter=brain.shooter.config)
    text = json.dumps(dict(format="phl.brain.net.v1", config={**brain.config, "style": brain.style}, who=WHO, notes=notes, **more), sort_keys=True)
    arrays = {k: v.detach().float().cpu().numpy() for k, v in brain.state_dict().items()}
    part = Path(path).with_name(Path(path).name + ".part")
    with part.open("wb") as f:
        np.savez(f, settings=np.frombuffer(text.encode(), "u1"), **arrays)
    sha = hashlib.sha256(part.read_bytes()).hexdigest()
    swap(part, path)
    return sha


def load(path, device="cpu"):
    with np.load(path, allow_pickle=False) as z:
        told = json.loads(z["settings"].tobytes())
        if told["format"] != "phl.brain.net.v1" or tuple(told["who"]) != WHO[:len(told["who"])]:
            raise ValueError("Not a brain, or one that learned other names of players")
        brain = Brain(**told["config"])
        if "shooter" in told:
            from .shooter import Shooter
            brain.shooter = Shooter(**told["shooter"])
        brain.load_state_dict(grown({k: torch.from_numpy(z[k]) for k in z.files if k != "settings"}, brain.state_dict()))
    brain.notes = told["notes"]
    return brain.to(device).eval()
