from __future__ import annotations

from dataclasses import dataclass

OUTCOMES = ("touch", "support", "retain", "hard", "jam", "release", "shoot", "early", "middle", "late")


@dataclass
class Request:
    label: str
    after: int = 0
    shift: int = 0
    keys: bool = True


@dataclass(frozen=True)
class Decision:
    release: int = 18
    threshold: float = 0.025
    risk: float = 0.12
    carry: str = "natural"
    exit: str = "exit"
    shift: int = 3
    keys: bool = True


class Choice:
    def __init__(self, config):
        self.cfg = config
        self.due = -1
        self.retry = 0
        self.caution = -1

    def choose(self, t, prob):
        get = lambda name: float(prob[OUTCOMES.index(name)])
        p = self.cfg
        risk = max(get("hard"), get("jam"))
        if risk >= p.risk:
            self.caution = t + 9
        if t < self.caution:
            self.due = -1
            return Request(p.exit, shift=p.shift, keys=p.keys)
        if t >= self.retry and get("shoot") >= p.threshold:
            self.due = t + p.release
            self.retry = self.due + 14
        if self.due > t:
            return Request("shoot", after=self.due - t, keys=p.keys)
        return Request(p.carry, shift=p.shift, keys=p.keys)
