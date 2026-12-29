from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import phl_brains.ctu.roster.alternatives as alternatives
import phl_brains.ctu.roster.later_control as later_control


@dataclass
class Entry:
    history: np.ndarray
    phi: np.ndarray
    suggestions: np.ndarray
    intent: np.ndarray
    state: np.ndarray
    forecast: np.ndarray


def layer(player):
    p = player
    while p is not None:
        if isinstance(p, later_control.Player):
            return p
        p = vars(p).get("player", vars(p).get("agent"))
    return None


class Probe:
    """One decision only. A forecast may already have a local CPU adapter."""

    def __init__(self, carry):
        self.carry = carry
        self.main = carry.body
        self.saved = carry.inference
        self.before = None
        self.seen = None
        self.reader = carry.exposure

    def contact(self, forecast):
        if self.seen is not None:
            raise ValueError("Unexpected second forecast")
        self.seen = forecast
        if self.reader is not None:
            return self.reader(forecast)

    def __call__(self, h, phi, u, info, clock):
        a = self.main
        if self.before is not None or len(a.queue) != 3 or a.decisions[-1]["request"] == "shoot":
            raise ValueError("Unexpected shot or second proposal")
        self.before = (h, phi, u, info, a.angles, a.last, tuple(a.queue))
        if self.saved is not None:
            return self.saved(h, phi, u, info, clock)

    def observe(self, actor):
        if self.main.queue:
            raise ValueError("Expected a fresh decision")
        self.carry.inference = self
        self.carry.exposure = self.contact
        try:
            result = actor.decide()
        finally:
            self.carry.inference = self.saved
            self.carry.exposure = self.reader
        return (result, self.inspect())

    def inspect(self):
        a = self.main
        d = a.decisions[-1]
        if self.before is None:
            if "continuation" in d:
                raise ValueError("Missed a comparison")
            return None
        j = alternatives.NAMES.index(d["continuation"])
        if j == 0:
            return None
        if d["request"] == "shoot":
            raise ValueError("Shot already requested")
        h, phi, u, info, *_ = self.before
        arm = u[0, [0, j]].numpy()
        when = a.timing
        state = np.array(
            [
                *d["odds"],
                d["chance"],
                d["expected"] / 18.0,
                d["sweep"],
                d["benefit"],
                d.get("receive", 0.0),
                (when.retry - d["tick"]) / 24.0,
                (when.caution - d["tick"]) / 8.0,
                d["tick"] % 3,
                j,
            ],
            "f",
        )
        if state.shape != (19,) or not np.isfinite(state).all():
            raise ValueError("Unexpected motor state")
        if np.max(np.abs(arm[0, :4] - arm[1, :4])) < 0.05:
            raise ValueError("Duplicate correction")
        if self.seen is None or self.seen.shape != (2, len(alternatives.NAMES), 6, 21):
            raise ValueError("Missing candidate forecast")
        return Entry(
            h[0].numpy(), phi[0].numpy(), arm, info[0].numpy(), state, self.seen[:, [0, j]].numpy()
        )
