"""Choose a lateral step and an adaptive pull together, before the wrist motor runs."""

import numpy as np
from research.mentor import student
from . import encounter, escape, observer, returnstroke, tipcast

# In the player's handed coordinates. A zero does not change a command.
PAIRS = [(foot, hand) for foot in (0, -1, 1) for hand in (0, 1, 2)]
N = len(PAIRS)
LENGTH = encounter.LENGTH
TAIL = encounter.TAIL
REST = LENGTH + TAIL + 2
INPUTS = 141 + 3 + 6 + 3 + 3 + 3


def read(o, one, three, belief, prior, order, reading, tips, risk, previous):
    flip = np.array([o[0, 10], 1, o[0, 10]], "f")
    threat = tips - (o[0, 15:17] + encounter.LOOK * o[0, 19:21])
    wrist = prior[0, 5:8]
    x = np.r_[
        escape.readout(o, one, three, belief, order),
        reading[0],
        (threat * flip[:2]).ravel(),
        risk,
        wrist * flip,
        (wrist - previous) * flip / student.LIMIT,
    ].astype("f")
    if x.shape != (INPUTS,) or not np.isfinite(x).all():
        raise ValueError("Invalid protection state")
    return x


def eligible(t, o, reading):
    return (
        t >= 3
        and o[0, 9] < 0.5
        and o[0, 17] < 3.6
        and o[0, 18] < 0.44
        and o[0, 29] < 1.20
        and o[0, 82] < 5.6
        and reading[0, 1] >= 0.44
        and reading[0, 1] > reading[0, 2]
    )


def lost(o, reading):
    return bool(
        o[0, 9] > 0.5
        or o[0, 18] > 0.54
        or o[0, 17] > 3.9
        or o[0, 29] > 1.72
        or reading[0, 2] > 0.50
        or reading[0, 1] < 0.19
    )


class Protect:
    """The feet lead. Recompute the reach in the new stance at every decision."""

    def __init__(self, models, choose=None, once=False):
        self.motion, self.other, eye = models
        self.eyes = observer.Tracker(eye)
        self.choose = choose
        self.once = once
        self.reset()

    def reset(self):
        self.eyes.reset()
        self.time = self.rest = self.left = self.tail = self.key = 0
        self.value = 0.0
        self.first = self.drive = self.last = self.context = None
        self.edits = np.zeros(2, "i4")
        self.output = [0.0] * 4

    def skate(self, o, one, three, belief, prior, base):
        self.context = None
        t = self.time
        self.time += 1
        self.output = [0.0] * 4
        old = prior[0, 5:8]
        previous = self.last if self.last is not None else old
        self.last = old.copy()
        if self.once and self.first is not None and not (self.left or self.tail):
            return
        reading = self.eyes.step(o)
        self.rest = max(0, self.rest - 1)
        if self.left and lost(o, reading):
            self.left = 0
        if not self.left and self.tail:
            self.tail -= 1
            self.context = (previous, None)
            self.output = [-60.0 - self.key, self.value, LENGTH + TAIL - self.tail, 0.0]
            return
        tips = risk = None
        if not self.left:
            if self.rest or not eligible(t, o, reading):
                return
            tips, risk = tipcast.predict(self.other, o, one, three)
            if encounter.sight(o, reading, tips[0], risk[0]) != 1:
                return
            x = read(o, one, three, belief, prior, base, reading, tips[0], risk[0], previous)
            if self.first is None:
                self.first = t, x.copy()
            self.key, self.value = (0, 0.0) if self.choose is None else self.choose(x)
            if self.key not in range(N) or not np.isfinite(self.value):
                raise ValueError("Invalid protection decision")
            self.rest = 3
            if not self.key:
                return
            self.rest = REST
            self.left = LENGTH
            self.drive = None
            self.tail = TAIL if PAIRS[self.key][1] else 0
        lateral, wrist = PAIRS[self.key]
        progress = LENGTH - self.left
        self.left -= 1
        foot = lateral * o[0, 10]
        change = bool(lateral and foot != base[0, 0])
        if change:
            base[0, 0] = foot
            self.edits[0] += 1
        self.output = [-60.0 - self.key, self.value, progress + 1, float(change)]
        if wrist:
            if tips is None:
                tips, risk = tipcast.predict(self.other, o, one, three)
            self.context = (previous, (one, three, belief, t, reading, tips[0], risk[0], progress))

    def reach(self, o, prior, action):
        if self.context is None:
            return action, False
        previous, context = self.context
        self.context = None
        if context is None:
            proposed = action.copy()
            proposed[0, 5:8] = returnstroke.ease(previous, prior[0, 5:8], action[0, 5:8])
        else:
            one, three, belief, t, reading, tips, risk, progress = context
            q = encounter.options(
                o,
                one,
                three,
                belief,
                prior,
                action,
                t,
                self.motion,
                previous,
                reading,
                tips,
                risk,
                1,
                progress,
                self.drive,
            )
            if not progress:
                self.drive = (o[:, :15].copy(), q.direction.copy())
            wrist = PAIRS[self.key][1]
            proposed = q.aims[wrist : wrist + 1].copy()
        if not np.array_equal(proposed[:, :5], action[:, :5]):
            raise ValueError("Pull cannot change the stance")
        if np.array_equal(proposed, action):
            return action, False
        self.edits[1] += 1
        self.output[3] = 1.0
        return proposed, True
