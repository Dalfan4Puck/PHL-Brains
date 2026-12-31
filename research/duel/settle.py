"""Short, fully interruptible choices after a disputed recovery."""

import numpy as np
from phl_brains.ctu import score, geometry as g
from research.mentor import student
from . import entry, review

# Foot choice from entry, then one wrist delta in normalized hand coordinates.
STEPS = np.asarray(
    [
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [3, 0, 0, 0],
        [4, 0, 0, 0],
        [6, 0, 0, 0],
        [0, 0, 0, -9],
        [0, 0, 0, 9],
        [0, -1, 0, 0],
        [0, 1, 0, 0],
        [1, 0, 0, -8],
        [3, 0, 0, 8],
        [0, 0, -3, 0],
        [0, 0, 3, 0],
    ],
    "f",
)
HORIZON = 24
DURATION = 5
FIELDS = (
    "held clean kept earlyLost stolen jam first own them lastOwn lastThem moving within "
    "loose escape timeFree longest distance slip shove pace safe goal acquired shotRisk "
    "contact shared stall wasOurs"
).split()


def requests(o, old, order):
    """Every action obeys the same angular limits as the wrist it adjusts."""
    h = student.flip(o[:, 10])
    sub = np.repeat(order[:, None, :], len(STEPS), axis=1)
    for idx, row in enumerate(STEPS):
        if idx == 0:
            continue
        if row[0]:
            sub[:, idx, :5] = entry.STEPS[int(row[0])]
            sub[:, idx, 0] *= h[:, 0]
        if np.any(row[1:]):
            proposed = order[:, 5:8] + h * row[1:]
            sub[:, idx, 5:8] = np.clip(
                old + np.clip(proposed - old, -student.LIMIT, student.LIMIT), student.LO, student.HI
            )
    return sub


def context(o, old, order, belief, tracker, history):
    if tracker is None or tracker.blade is None:
        raise ValueError("Missing rival tracker")
    # No absolute location, event flag, time remaining or raw opponent control.
    view = o[0, :92].copy()
    view[:2] = 0
    view[11:13] = 0
    return np.r_[
        view,
        old[0],
        order[0],
        belief[0],
        tracker.blade[0],
        (tracker.n - 1) % 3,
        np.asarray(history).reshape(-1),
    ].astype("f")


class Settle:
    def __init__(self, select):
        self.select = select
        self.reset()

    def reset(self):
        self.first = None
        self.recent = 0
        self.ours = 0
        self.lock = 0
        self.choice = 0
        self.margin = 0.0
        self.active = 0
        self.changes = 0
        self.trace = [(0.0, 0.0, 0.0, 0.0)] * 4
        self.output = [0.0] * 4

    def act(self, o, prior, order, belief, tracker):
        self.output = [0.0] * 4
        own, rival = map(float, belief[0, 1:3])
        self.lock = max(0, self.lock - 1)
        self.recent = 21 if rival >= 0.56 else max(0, self.recent - 1)
        self.ours = self.ours + 1 if own >= 0.49 else 0
        if self.active and (own < 0.27 or rival > 0.4 or o[0, 9] > 0.5):
            self.active = 0
        if (
            not self.active
            and not self.lock
            and self.recent
            and 1 <= self.ours <= 3
            and own >= 0.55
            and o[0, 9] < 0.5
            and o[0, 29] < 1.0
            and o[0, 82] < 5.5
            and o[0, 18] < 0.46
        ):
            z = context(o, prior[:, 5:8], order, belief, tracker, self.trace)
            if self.first is None:
                self.first = z.copy()
            self.choice, self.margin = self.select(z)
            if not 0 <= self.choice < len(STEPS):
                raise ValueError("Bad choice")
            self.active = DURATION
            self.lock = HORIZON + 1
            self.recent = 0
        self.trace = self.trace[1:] + [(own, rival, float(o[0, 29]), float(o[0, 89]))]
        if self.active:
            n = DURATION - self.active
            self.active -= 1
            change = False
            if self.choice:
                if n == 0:
                    new = requests(o, prior[:, 5:8], order)[:, self.choice].copy()
                elif STEPS[self.choice, 0]:
                    new = order.copy()
                    new[:, :5] = entry.STEPS[int(STEPS[self.choice, 0])]
                    new[:, 0] *= o[:, 10]
                else:
                    new = order
                change = bool(np.any(order != new))
                self.changes += int(change)
                order = new
            self.output = [float(self.choice), float(self.margin), float(n + 1), float(change)]
        return order


def outcome(frames, raw, start, side):
    """Evaluate the first grip and the whole next 0.8 s on the native clock."""
    bodies, h = score.samples(frames, raw)
    puck = raw[:, 4:10]
    owner = score.custody(puck, bodies, h)
    me, them = side, 5 - side
    own, other = (owner == me), (owner == them)
    b = bodies[:, me]
    r = bodies[:, them]
    speed = g.length(g.flat(b[:, 11:14]))
    slip = g.length(g.flat(b[:, 11:14] - puck[:, 3:6]))
    tip = g.length(g.blade(b)[0] - puck[:, :3])
    foe = g.length(g.blade(r)[0] - puck[:, :3])
    distance = g.length(g.flat(b[:, 4:7] - r[:, 4:7]))
    fast = speed >= 4
    pulse = (h[:, :, 0] > 0.5) & (h[:, :, 1] > 0.003)
    pressure = (foe <= 1.25) | (distance < 3)
    safe = own & fast & ~pressure
    sign = 1 if side == 0 else -1
    threat = (puck[:, 1] < 0.5) & (puck[:, 5] * sign < -5) & ~own
    t = slice(start, None)
    a = own[t]
    x = other[t]

    def longest(y):
        q = review.bursts(y)
        return (q[:, 1] - q[:, 0]).max(initial=0)

    first = int(np.argmax(np.r_[~a, True]))
    free = longest(safe[t])
    lost = np.flatnonzero(x)
    before = len(a) if not len(lost) else int(lost[0])
    last = slice(max(start, len(owner) - 25), None)
    early = slice(start, min(len(owner), start + 24))
    was = start > 0 and own[start - 1]
    grip = longest(a[:before])
    clock = len(a)
    values = [
        longest(a) >= 50,
        grip >= 50,
        first >= 45,
        not a[:10].all(),
        x.any(),
        (a & pressure[t]).mean(),
        first / 80,
        a.mean(),
        x.mean(),
        own[last].mean(),
        other[last].mean(),
        (own & fast)[t].mean(),
        (a & (tip[t] < 0.52)).mean(),
        (~(a | x)).mean(),
        free >= 20,
        safe[t].mean(),
        longest(a) / 80,
        np.minimum(tip[early], 2).mean(),
        np.minimum(slip[early], 15).mean(),
        longest((pulse[:, me] & own)[t]) / 80,
        (speed[t] * a).mean(),
        (a & (foe[t] > 1.45)).mean(),
        sign * raw[-1, 11],
        a.any(),
        threat[t].mean(),
        pulse[t, me].any(),
        (pulse[t, me] & pulse[t, them]).any(),
        (speed[t] < 1).mean(),
        was,
    ]
    if not 0 < clock <= 80 or len(values) != len(FIELDS):
        raise ValueError("Bad training continuation")
    return np.asarray(values, "f")
