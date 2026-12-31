"""A single legal last reach, chosen from the ordinary skater's view.

This head cannot place the puck or observe contact. It can change one
wrist request and immediately hands follow-through back to the player.
"""

import numpy as np
from research.mentor import student
from . import physical, mind

HORIZON = 27
ACTIONS = physical.STEPS


def available(o, belief):
    if (
        belief[0, 2] < 0.50
        or o[0, 29] > 1.70
        or o[0, 17] >= 3.4
        or o[0, 18] >= 0.38
        or o[0, 82] >= 5
        or o[0, 9] > 0.5
    ):
        return False
    body, _, _ = mind.relative(o)
    goal = o[0, 33:35] - body[0]
    return bool(body[0] @ goal > 0.45 * max(0.1, np.linalg.norm(goal)))


def alternatives(o, prior, order):
    adjust = ACTIONS * student.flip(o[:, 10])
    start = prior[0, 5:8]
    arms = order[0, 5:8] + adjust
    bounded = np.clip(
        start + np.clip(arms - start, -student.LIMIT, student.LIMIT), student.LO, student.HI
    )
    # The unchanged action must be bit-identical even after rounding.
    bounded[0] = order[0, 5:8]
    return bounded


class Reach:
    def __init__(self, choose):
        self.select = choose
        self.reset()

    def reset(self):
        self.wait = 0
        self.age = 0
        self.changes = 0
        self.first = None

    def act(self, o, prior, order, belief):
        self.age += 1
        if self.wait:
            self.wait -= 1
            return order, None
        if self.age <= 3 or not available(o, belief):
            return order, None
        choices = alternatives(o, prior, order)
        x = physical.features(o, prior[:, 5:8], order, belief)[0]
        if self.first is None:
            self.first = x.copy()
        k, margin = self.select(x)
        if not 0 <= k < len(choices):
            raise ValueError("Unknown wrist choice")
        self.wait = HORIZON - 1
        changed = bool(k and np.max(abs(choices[k] - choices[0])) > 1.0e-4)
        if changed:
            order = order.copy()
            order[0, 5:8] = choices[k]
            self.changes += 1
        return order, [2.0, float(k), float(margin), float(changed)]
