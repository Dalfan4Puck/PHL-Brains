"""Words of the house player that are no lesson any more. They stand in every shift that a night has stored, so the shelf of apprentice.py looks for them when it opens a file.

    loose   a puck is loose, and this is our nearest man. Link gets 23 of 100 more of these pucks than the house player (LEVEL-1, the real game), so
            level.better() gives this man Link's word now. An older file still has the house player's. The same Eyes and Dice of level.py find the moments
    roads   our man has the puck and a free road to the net. The house player does not go there: 51 ways in the real game began 26 m from the net and
            ended 27 m from it, no goal (CLAUDE-REFEREE, DUET-1). The rule is that of helper.Road. The words of the whole way are out, from its first moment

A name of its own for these words would not do: a name counts for a whole window of a lesson, and these are single words of single men.
Both take the arrays of a file, puck T,6, body and flag T,10,... with the three states before them, and give T,2,4: true where the word is out.
"""
import numpy as np

from phl_brains.ctu.geometry import NET

from . import level
from .helper import HALF
from .house import SEATS


class Film(level.Eyes):
    """The eyes of level.py for a whole shift at once. look() shows the next moment, and what it needs is ignored."""

    def __init__(self, side, roles, puck, body, flag):
        super().__init__(side, roles)
        now, past, own, on = body[3:], body[:-3], self.own[:, None], self.here
        self.film, self.t, self.free = puck, -1, level.LOOSE        # nobody knows how long a puck was loose before the shift
        at, v = np.where(own, now[..., :2], past[..., :2] + .1 * past[..., 2:4]), np.where(own, now[..., 2:4], past[..., 2:4])
        tip = np.where(own, now[..., 7:10], past[..., 7:10] + .1 * past[..., 10:13])
        self.downs = np.where(self.own, flag[3:, :, 3], flag[:-3, :, 3]) > .5
        self.gaps = np.where(on, np.linalg.norm(tip - puck[:, None, :3], axis=-1), np.inf)
        self.speeds = np.hypot(puck[:, 3], puck[:, 5])
        soon = puck[:, None, [0, 2]] + .3 * puck[:, None, [3, 5]]
        self.reaches = np.where(on, np.linalg.norm(at + .3 * v - soon, axis=-1), np.inf)
        t, self.man, two = np.arange(len(puck)), self.gaps.argmin(1), np.partition(self.gaps, 1, axis=1)
        self.has = (self.skater[self.man] & (two[:, 0] < .88) & (two[:, 1] - two[:, 0] > .12) & ~self.downs[t, self.man] & (puck[:, 1] < .5)
                    & (np.linalg.norm(v[t, self.man] - puck[:, [3, 5]], axis=-1) < 8))
        keepers = on & ~self.skater
        self.keeps = (np.linalg.norm(at[:, keepers] - puck[:, None, [0, 2]], axis=-1) < 1.5).any(1)
        ours = np.where(self.own & self.skater & ~self.downs, self.reaches, np.inf)
        self.close = np.where(np.isfinite(ours.min(1)), ours.argmin(1), -1)

    def look(self, *_):
        self.t += 1
        t = self.t
        self.puck, self.speed, self.reach, self.gap, self.down, self.kept = self.film[t], self.speeds[t], self.reaches[t], self.gaps[t], self.downs[t], self.keeps[t]
        if self.has[t]:
            self.had, self.last, self.free = self.had + 1 if self.man[t] == self.last else 1, int(self.man[t]), 0
        else:
            self.free += 1
            if self.free > 2:
                self.last, self.had = -1, 0
        return self

    def nearest(self):
        return int(self.close[self.t])


def loose(puck, body, flag, roles, busy=None, has=level.HAS):
    """busy T,2,4: what the house player was busy with. The oldest files do not say it. has: so many decisions with the puck, and it is his."""
    roles, T = np.asarray(roles), len(puck)
    out, his = np.zeros((T, 10), bool), None if busy is None else np.zeros((T, 10), int)
    if busy is not None:
        his[:, SEATS] = busy
    for side in (0, 1):
        if np.isin(roles[5 * side:5 * side + 4], (1, 2)).sum() < 2:             # a man alone has had Link all the time
            continue
        switch = level.Dice(level.only("link"))
        switch.has, switch.side, switch.eyes = has, side, Film(side, roles, np.asarray(puck, float), np.asarray(body, float), np.asarray(flag, float))
        for t in range(T):
            now = switch.decide(t, None, None, None, None, None, None if his is None else his[t])
            if now:
                out[t, now[0]] = True
    return out[:, SEATS]


def roads(puck, body, flag, roles):
    puck, body, down, roles, T = np.asarray(puck, float), np.asarray(body[3:], float), np.asarray(flag[3:, :, 3]) != 0, np.asarray(roles), len(puck)
    skater, out, t = (roles == 1) | (roles == 2), np.zeros((T, 10), bool), np.arange(T)
    gap = np.where(roles != 0, np.linalg.norm(body[..., 7:10] - puck[:, None, :3], axis=-1), np.inf)
    near, two = gap.argmin(1), np.partition(gap, 1, axis=1)
    holds = (skater[near] & (two[:, 0] < .88) & (two[:, 1] - two[:, 0] > .12) & ~down[t, near] & (puck[:, 1] < .5)
             & (np.linalg.norm(body[t, near, 2:4] - puck[:, [3, 5]], axis=-1) < 8))
    man, who, last = np.full(T, -1), -1, -99
    for k in range(T):
        if holds[k] and near[k] != who or not holds[k] and k - last > 10:
            who = near[k] if holds[k] else -1
        last, man[k] = k if holds[k] else last, who
    way = np.where(man < 5, 1, -1)
    here, theirs = np.stack([puck[:, 0], way * puck[:, 2]], 1), np.where(man[:, None] < 5, np.arange(5, 9), np.arange(4))
    line = np.array([0., NET]) - here
    men = body[t[:, None], theirs, :2] * np.stack([np.ones(T), way], 1)[:, None] - here[:, None]
    u = np.clip((men * line[:, None]).sum(-1) / np.maximum((line * line).sum(-1), 1.)[:, None], 0, 1)
    off = np.where(skater[theirs], np.linalg.norm(u[..., None] * line[:, None] - men, axis=-1), np.inf).min(1)
    free = (man >= 0) & (here[:, 1] > 0) & (here[:, 1] < NET) & (np.linalg.norm(line, axis=-1) >= 12) & (off > 2)
    cut = np.flatnonzero(np.diff(np.concatenate([[-1], np.where(free, man, -1), [-1]])))
    for a, b in zip(cut, cut[1:]):
        if free[a] and b - a >= HALF:
            out[a:b, man[a]] = True
    return out[:, SEATS]
