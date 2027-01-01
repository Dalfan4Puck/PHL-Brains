"""Learn a line onto a free puck. The original player makes every hand movement."""

import numpy as np
from . import entry, mind, spar

ACTIONS = entry.STEPS.copy()
N = len(ACTIONS)
DURATION = 8
REST = 36
EARLIEST = 2


def open_read(o, belief):
    return (
        o[0, 9] < 0.5
        and belief[0, 0] > 0.62
        and 2.35 < o[0, 17] < 7.0
        and o[0, 18] < 0.40
        and o[0, 29] > 0.80
        and np.linalg.norm(o[0, 15:17] - o[0, 30:32]) > 5
        and np.linalg.norm(o[0, 15:17] - o[0, 33:35]) > 5
    )


def crossing(distance, velocity):
    closest = float(np.clip(-(distance @ velocity) / max(0.04, velocity @ velocity), 0.0, 0.75))
    d = np.stack([distance + t * velocity for t in (0.0, 0.20, 0.40, closest)])
    return np.r_[closest, d.ravel(), np.linalg.norm(d, axis=1)]


def cues(o, one, three, belief, previous, base):
    # Mirror the lateral direction for the left hand. Clock and identity are absent.
    axis = np.array([o[0, 10], 1], "f")
    p, v, puck = o[0, 15:17], o[0, 3:5], o[0, 19:21]
    body, blade, speed = (z[0] for z in mind.relative(o))
    mine = crossing(p * axis, (puck - v) * axis)
    their = crossing((p - body) * axis, (puck - speed) * axis)
    ours = crossing((p - o[0, 24:26]) * axis, (puck - v) * axis)
    reach = crossing((p - blade) * axis, (puck - speed) * axis)
    state = spar.handed(o, one, three, belief, previous, base)
    return np.r_[state, mine, their, ours, reach, mine[-4:] - their[-4:], ours[-4:] - reach[-4:]].astype(
        "f"
    )


class Approach:
    def __init__(self, choose=None, once=False):
        self.choose = choose
        self.once = once
        self.reset()

    def reset(self):
        self.first = self.raw = None
        self.time = self.move = self.edits = 0
        self.last = -REST
        self.output = [0.0] * 4

    def skate(self, o, one, three, belief, prior, base):
        tick = self.time
        self.time += 1
        self.output = [0.0] * 4
        available = (
            tick >= EARLIEST and tick - self.last >= REST and not (self.once and self.first is not None)
        )
        if available and open_read(o, belief):
            x = cues(o, one, three, belief, prior, base)
            option = 0 if self.choose is None else int(self.choose(x))
            if not 0 <= option < N:
                raise ValueError("Unknown approach")
            if self.first is None:
                self.first = tick, x.copy()
                self.raw = o[0].copy()
            self.move = option
            self.last = tick

        if tick - self.last >= DURATION or o[0, 9] > 0.5 or belief[0, 0] < 0.5 or o[0, 29] < 0.63:
            self.move = 0
        if not self.move:
            return
        action = ACTIONS[self.move].copy()
        action[0] *= o[0, 10]
        changed = not np.array_equal(action, base[0, :5])
        base[0, :5] = action
        self.edits += int(changed)
        # Use the same direction and skating mode indices as sparring.
        self.output = [
            self.move if self.move < 4 else self.move - 3 if self.move < 7 else 0,
            1 if self.move < 4 else 2 if self.move < 7 else 4,
            0,
            float(changed),
        ]

    def reach(self, o, prior, action):
        return action, False
