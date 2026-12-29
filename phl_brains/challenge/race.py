"""A replay race ends before the recorded skater first touches the puck."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from ..sensors import MEMORY
from .data import HZ, START, LAST, Clip, Skater
from .motion import Skates, boards, rotate
from .observe import LAG, NET, observe, roles

GAP = .65


@dataclass(frozen=True)
class Race:
    id: str
    group: str
    hand: int
    slot: int
    frames: dict
    forwards: set
    tags: tuple[str, ...]

    @classmethod
    def load(cls, clip: Clip):
        if clip.kind != "race":
            raise ValueError("Use a three-second race for scoring.")
        # Deliberately do not even decode the contact frame or its aftermath.
        frames = {i: clip.frame(i) for i in range(START-LAG, LAST+1)}
        k = clip.focus
        p = frames[START].puck
        prior = frames[START-LAG].players
        now = frames[START].players[k]
        forwards = roles(prior, k)
        hand = clip.hands[k]
        s = observe(now, prior, p, k, hand, forwards, 0, HZ*30)
        tags = []
        if min(boards(p.x, p.z)[0], s["wall.distance"]) < 3.:
            tags.append("boards")
        if s["pressure"] < 4.:
            tags.append("pressure")
        if s["puck.speed"] >= 10.:
            tags.append("fast")
        if s["puck.right"] * hand < -.5:
            tags.append("off_side")
        return cls(clip.id, clip.id.split("-")[0], hand, k, frames, forwards, tuple(tags))

    def view(self, me, tick):
        return observe(me, self.frames[tick-LAG].players, self.frames[tick].puck,
                       self.slot, self.hand, self.forwards, tick-START, HZ*30)


@dataclass(frozen=True)
class Outcome:
    clean: bool
    gap: float
    body_error: float
    speed: float
    wall: bool
    traffic: bool
    net: bool

    @property
    def blocked(self):
        return self.wall or self.traffic or self.net


@dataclass
class Trial:
    score: Outcome
    path: list[Skater]
    controls: list[dict]


def gap(me, puck):
    return hypot(me.bx-puck.x, me.by-puck.y, me.bz-puck.z)


def score(race, path, wall=False):
    """Contact range and body overlap proxies. Never infer possession or goals."""
    traffic = net = False
    for t, me in enumerate(path[1:], START+1):
        others = race.frames[t].players
        if any((me.x-b.x)**2 + (me.z-b.z)**2 < .70**2
               for i, b in enumerate(others) if i != race.slot):
            traffic = True
        if abs(me.x) < 1.96 and NET-.25 < abs(me.z) < NET+1.50:
            net = True
    end = path[-1]
    frame = race.frames[LAST]
    target = frame.players[race.slot]
    dist = gap(end, frame.puck)
    clean = dist <= GAP and not (wall or traffic or net)
    return Outcome(clean, dist, hypot(end.x-target.x, end.z-target.z),
                   hypot(end.vx, end.vz), wall, traffic, net)


def run(race: Race, brain) -> Trial:
    k = race.slot
    skater = Skates.start(race.frames[START-1].players[k],
                          race.frames[START].players[k], race.hand)
    memory = (0.,) * MEMORY
    wall = False
    path, controls = [skater.body], []
    for t in range(START, LAST):
        decision = brain.step(race.view(skater.body, t), memory)
        memory = decision.memory
        controls.append(decision.controls)
        wall |= skater.step(decision.controls)
        path.append(skater.body)
    return Trial(score(race, path, wall), path, controls)
