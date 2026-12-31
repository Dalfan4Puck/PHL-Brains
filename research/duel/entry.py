"""One bounded skating choice during a challenge, with a fresh possession read on every decision."""

import numpy as np
from . import contest, mind

# Row zero means leave the original (changing) skating controls alone.
# Left and right in stick coordinates. Slide and sprint are mutually exclusive.
STEPS = np.asarray(
    [
        [0, 0, 0, 0, 0],
        [-1, 1, 1, 0, 0],
        [0, 1, 1, 0, 0],
        [1, 1, 1, 0, 0],
        [-1, 0, 0, 1, 0],
        [0, 0, 0, 1, 0],
        [1, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
    ],
    dtype="f",
)
LENGTH = 8


def features(o, belief, x, request):
    side = o[:, 10]
    base = request[0:1, :5].copy()
    base[:, 0] *= side
    return np.column_stack([contest.geometry(o), base, belief[:, :11], x]).astype("f")[0]


def opening(o, belief):
    if not (
        belief[0, 2] >= 0.60
        and 1.25 < o[0, 17] < 4.8
        and o[0, 82] < 7.35
        and o[0, 29] > 0.50
        and o[0, 9] < 0.5
        and o[0, 18] < 0.38
    ):
        return False
    # Limit practice to an impending contest. Farther away the learned
    # skating and normal pursuit wrist stay in charge.
    pos, rel = o[0, 15:17], o[0, 19:21] - o[0, 3:5]
    dt = float(np.clip(-(pos @ rel) / max(0.01, rel @ rel), 0, 0.55))
    return bool(np.linalg.norm(pos + dt * rel) < 3.25)


def pressure(o, belief):
    """Call the learned carrier when the *visible* challenger can close the gap.
    Keep the ordinary wrist and skating for a free rush or an uncertain pickup.
    """
    if not (
        belief[0, 1] >= 0.60
        and o[0, 29] < 0.96
        and o[0, 18] < 0.38
        and o[0, 9] < 0.5
        and o[0, 82] < 7.35
    ):
        return False
    body, tip, speed = mind.relative(o)
    v = speed[0] - o[0, 3:5]
    pos = body[0]
    dt = float(np.clip(-(pos @ v) / max(0.01, v @ v), 0, 0.48))
    impact = np.linalg.norm(pos + dt * v)
    gap = tip[0] - o[0, 15:17]
    drift = speed[0] - 0.5 * (o[0, 3:5] + o[0, 19:21])
    dt = float(np.clip(-(gap @ drift) / max(0.01, drift @ drift), 0, 0.36))
    return bool(impact < 3.75 or np.linalg.norm(gap + dt * drift) < 2.00)


class Attempt:
    """Shared limits for the practice alternatives and the eventual skater."""

    def __init__(self, pick, *, carrying=False):
        self.select = pick
        self.carrying = carrying
        self.available = pressure if carrying else opening
        self.reset()

    def reset(self):
        self.active = self.turn = self.off = 0
        self.first = None
        self.output = [0.0] * 4
        self.margin = 0.0
        self.changes = 0

    def act(self, o, belief, x, request):
        self.output = [0.0] * 4
        if self.off:
            self.off -= 1
        incompatible, expected = (2, 1) if self.carrying else (1, 2)
        if self.active and (
            belief[0, incompatible] >= 0.38 or belief[0, expected] < 0.22 or o[0, 9] > 0.5
        ):
            self.active = 0
        if not self.active and not self.off and self.available(o, belief):
            key = features(o, belief, x, request)
            if self.first is None:
                self.first = key.copy()
            self.turn, self.margin = self.select(key)
            if not 0 <= self.turn < len(STEPS):
                raise ValueError("Unknown option")
            self.active = LENGTH
            self.off = 36
        if self.active:
            self.active -= 1
            changed = False
            if self.turn:
                feet = STEPS[self.turn].copy()
                feet[0] *= o[0, 10]
                changed = not np.array_equal(request[0, :5], feet)
                request[0, :5] = feet
                self.changes += int(changed)
            self.output = [float(self.turn), self.margin, float(LENGTH - self.active), float(changed)]
