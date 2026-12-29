from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.value_lawly_legal as standard
import phl_brains.ctu.roster.team.value_lawly_ready as active

CODE = {"none": 2, "both": 0, "red": 1, "blue": -1}

SLOTS = (4, 9)


def selection(side):
    if side is None:
        return "first"
    if callable(side):
        return "callable"
    if isinstance(side, str):
        if side == "first" or side in CODE:
            return side
    elif not isinstance(side, (bool, np.bool_)) and side in (-1, 0, 1):
        return {1: "red", -1: "blue", 0: "both"}[int(side)]
    raise ValueError("Expected first, both, none, ±1, or a function of crew")


def first(crew):
    skating = crew.skating
    sign = getattr(skating, "side", None)
    group = getattr(skating, "benches", ())
    if len(group):
        left = group[0].side
        if sign is None:
            sign = left
        if sign != left or len(group) != 2 or sign != -group[1].side:
            raise ValueError("The assigned benches disagree")
    if sign not in (-1, 1):
        return 0
    return int(sign)


def resolve(crew, side):
    requested = side(crew) if callable(side) else side
    name = selection(requested)
    k = first(crew)
    if name == "first":
        if not k:
            raise ValueError("Assign the first bench before begin() or give an explicit side")
        return (k, k)
    if name not in CODE:
        raise ValueError("Side must resolve to a concrete bench")
    return (k, CODE[name])


class Trial:
    def begin(self, crew, play):
        self.first, self.selected = resolve(crew, self.side)
        self.keep = {}
        for k in SLOTS:
            actor = play.b[-1, k]
            mark = actor[0]
            if not mark:
                continue
            if actor[2] != 1 or mark != (1 if k == 4 else -1):
                raise ValueError("Keeper end does not match the team packet")
            self.keep[k] = int(mark)
        for player in self.low.values():
            player.reset()
        for player in self.high.values():
            player.begin(play)
        self.n = 0
        self.data = []
        self.enabled = True

    def step(self, crew, frame, base):
        if not self.enabled or int(frame.f[0]) != self.n or base.shape != (10, 12):
            raise ValueError("Out of order 30 Hz keeper control")
        elapsed = (self.n * 10 + 1) // 3
        result = base
        for k, side in self.keep.items():
            if frame.b[k, 0] != side or frame.b[k, 2] != 1:
                raise ValueError("Keeper changed teams or left a fixed shift")
            ok = self.selected in (0, side)
            observe = ok or self.shadow
            before = base[k]
            proposal = before
            original = bool(crew.plan[k, 10] == 4)
            recovery = k in getattr(getattr(crew, "recovery", None), "run", {})
            consult = low = early = scheduled = sent = planning = steer = 0
            mode = -1
            merit = gain = 0.0
            if observe and self.profile != "ordinary":
                agent = self.low[k]
                proposal = agent.command(frame, k, before, original, elapsed)
                early = agent.early
                if isinstance(agent, active.Single):
                    consult = agent.consulted
                    low = agent.active is not None
                    mode = agent.mode
                    merit = agent.score
                    fallback = agent.fallback
                else:
                    fallback = agent
                if fallback is not None:
                    scheduled = fallback.pending.pending is not None
                    sent = bool(getattr(fallback, "sent", False) and (fallback is agent or agent.read))
                if k in self.high:
                    prep = self.high[k]
                    proposal = prep.step(
                        frame,
                        k,
                        proposal,
                        original or agent.exposed or agent.early or agent.expired,
                        elapsed,
                    )
                    planning = prep.rollout
                    steer = prep.changed
                    gain = prep.gain
            change = not np.array_equal(proposal, before)
            if ok and change:
                if result is base:
                    result = base.copy()
                result[k] = proposal
            if self.log:
                actual = result[k]
                mask = actual != before
                wire = standard.legal(actual) != standard.legal(before)
                row = (
                    self.n,
                    elapsed,
                    k,
                    side,
                    self.first,
                    self.selected,
                    ok,
                    observe,
                    change,
                    bool(mask.any()),
                    original,
                    recovery,
                    consult,
                    mode,
                    merit,
                    low,
                    early,
                    scheduled,
                    sent,
                    planning,
                    steer,
                    gain,
                )
                self.data.append((row, before.copy(), proposal.copy(), mask, wire))
        self.n += 1
        return result


class Wrapper:
    def begin(self, play):
        result = super().begin(play)
        self.keeper_trial.begin(self, play)
        return result

    def step(self, frame):
        controls = super().step(frame)
        return self.keeper_trial.step(self, frame, controls)
