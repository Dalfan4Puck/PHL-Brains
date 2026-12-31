"""React to a closing checker before the sticks meet. Either role can change at any frame."""

import numpy as np
from . import separation as sep, mind, entry

# Ask for a direction with acceleration or with a tight turn. No scripted sequence.
# Keep the current wrist (it also observes the feet). Option zero is the ongoing player.
ACTIONS = entry.STEPS[:7].copy()
LENGTH = 9
HORIZON = 45
EYES = 3


def pressure(o, belief):
    if not (
        o[0, 9] < 0.5
        and o[0, 18] < 0.46
        and o[0, 17] < 3.4
        and o[0, 29] < 1.0
        and 2.35 < o[0, 82] < 10.5
        and belief[0, 1] > 0.57
    ):
        return False
    b, tip, v = mind.relative(o)
    dv = v[0] - o[0, 3:5]
    dt = float(np.clip(-(b[0] @ dv) / max(0.1, float(dv @ dv)), 0.0, 0.88))
    future = np.linalg.norm(b[0] + dv * dt)
    now = np.linalg.norm(b[0])
    blade = np.linalg.norm(tip[0] - o[0, 15:17])
    return bool(future < 4.55 and now - future > 0.18 and blade > 1.15)


def readout(o, one, three, belief, request):
    key = request[:1, :5].copy()
    key[:, 0] *= o[:, 10]
    return np.column_stack([sep.inputs(o, one, three), key, belief[:, :11]])[0].astype("f")


class Options:
    """Use a short command only while the visible state supports it."""

    def __init__(self, carry=None, check=None, once=False):
        self.carry = carry
        self.check = check
        self.once = once
        self.reset()

    def reset(self):
        self.t = 0
        self.cycle = self.off = self.turn = self.changes = 0
        self.first = None
        self.value = 0.0
        self.output = [0.0] * 4
        if self.check is not None:
            self.check.reset()

    def act(self, o, one, three, belief, order):
        tick = self.t
        self.t += 1
        self.output = [0.0] * 4
        if self.off:
            self.off -= 1
        if tick < EYES:
            return
        if self.cycle and (o[0, 9] > 0.5 or belief[0, 2] > 0.34 or belief[0, 1] < 0.24):
            self.cycle = 0
        if (
            self.carry
            and not self.off
            and not self.cycle
            and (not self.once or self.first is None)
            and pressure(o, belief)
        ):
            x = readout(o, one, three, belief, order)
            if self.first is None:
                self.first = (tick, x.copy())
            self.turn, self.value = self.carry(x)
            if not 0 <= self.turn < len(ACTIONS):
                raise ValueError("Unknown turn")
            self.cycle = LENGTH if self.turn else 0
            self.off = HORIZON if self.once else (18 if self.turn else 4)
        if self.cycle:
            self.cycle -= 1
            feet = ACTIONS[self.turn].copy()
            feet[0] *= o[0, 10]
            change = not np.array_equal(order[0, :5], feet)
            order[0, :5] = feet
            self.changes += int(change)
            self.output = [float(self.turn), self.value, float(LENGTH - self.cycle), float(change)]
        if self.check is not None:
            y = self.check.act(o, one, three, belief, order)
            if y is not None:
                self.output = y
