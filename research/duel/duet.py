"""Two reactive skaters in reach of the same puck.

Every call uses the seat's own view, including its own estimate of which
skater controls the puck. No role or opening labels enter the policy.
"""

import numpy as np

from research.mentor import student
from . import mind

# A small vocabulary in handed coordinates. Short strokes alone, a carve
# alone and a longer stroke with the carve. A quiet decision leaves the
# entire ordinary player in control. Values are offsets from the last
# request, never positions of an object in the scene.
# Signed target yaw, signed strafe key.
ACTIONS = np.array([[0, 0], [-13, 0], [13, 0], [0, -1], [0, 1], [-25, -1], [25, 1]], "f")
CURVE = np.array([0.28, 0.72, 1.0], "f")
DURATION = 6
HORIZON = 30


def readiness(o, belief, blade):
    """Local opportunity. Model confidence alone cannot make a distant poke legal."""
    if o[0, 9] > 0.5 or o[0, 18] > 0.38 or o[0, 17] > 3.9 or o[0, 82] > 5.6:
        return 0
    role = 1 if belief[0, 1] > belief[0, 2] else 2
    if belief[0, role] < 0.43:
        return 0
    theirs = np.linalg.norm(blade.reshape(2, 2), axis=1)
    gap = o[0, 29]
    if role == 1:
        return int(gap < 1 and theirs.min() < 1.95)
    return 2 if gap < 2.05 and theirs[0] < 1.25 else 0


def features(o, belief, scene, prior, order, blade):
    """Inputs shared between practice and play, in the same handed frame."""
    h = o[:, 10]
    flip = student.flip(h)
    sign = flip[:, :2]
    ours = (o[:, 24:26] - o[:, 15:17]) * sign
    r, _, v = mind.relative(o)
    their = blade[:, :2] * sign
    approaching = blade[:, 2:4] * sign
    dv = (v - o[:, 3:5]) * sign
    away = (r - o[:, 15:17]) * sign
    puck = (o[:, 19:21] - o[:, 3:5]) * sign
    quick = np.column_stack([ours, their, approaching, away, r * sign, dv, puck])
    norm = np.linalg.norm(quick.reshape(1, -1, 2), axis=-1)

    def buttons(u):
        return np.column_stack([u[:, :1] * h[:, None], u[:, 1:5], u[:, 5:8] * flip])

    return np.column_stack(
        [
            quick,
            norm,
            belief[:, :3],
            buttons(prior),
            buttons(order),
            (order[:, 5:8] - prior[:, 5:8]) * flip,
            scene,
        ]
    )[0].astype("f")


class Contest:
    def __init__(self, select=None):
        self.select = select
        self.reset()

    def reset(self):
        self.first = None
        self.obs = None
        self.output = [0.0] * 4
        self.off = self.left = self.count = self.age = 0
        self.key = self.role = 0

    def act(self, o, belief, scene, prior, order, tracker):
        self.age += 1
        self.obs = None
        self.output = [0.0] * 4
        if self.off:
            self.off -= 1
        if self.left and (
            o[0, 9] > 0.5
            or belief[0, 3 - self.role] > 0.38
            or belief[0, self.role] < 0.16
            or o[0, 18] > 0.65
        ):
            self.left = 0
        if not self.left and not self.off and self.age >= 3:
            role = readiness(o, belief, tracker.blade)
            if not role:
                return order
            x = features(o, belief, scene, prior, order, tracker.blade)
            self.obs = (role, x)
            if self.select is None:
                return order
            self.key, self.merit = self.select(role, x)
            if not 0 <= self.key < len(ACTIONS):
                raise ValueError("Illegal contest")
            if self.first is None:
                self.first = (role, x)
            self.role = role
            self.origin = prior[0, 5:8].copy()
            self.off = HORIZON
            self.left = DURATION if self.key else 0
            if not self.key:
                self.off = 3
                self.output = [0.0, self.merit, 0.0, 0.0]
                return order
        if not self.left:
            return order
        i = DURATION - self.left
        self.left -= 1
        yaw, strafe = ACTIONS[self.key] * o[0, 10]
        candidate = order.copy()
        if strafe:
            candidate[0, :5] = [strafe, 1, 1, 0, 0]
        if yaw and i < len(CURVE):
            old = prior[0, 5:8]
            aim = candidate[0, 5:8]
            aim[2] = self.origin[2] + yaw * CURVE[i]
            candidate[0, 5:8] = np.clip(
                np.clip(aim, old - student.LIMIT, old + student.LIMIT), student.LO, student.HI
            )
        changed = int(np.max(abs(candidate - order)) > 1e-5)
        self.count += changed
        self.output = [self.key * (1 if self.role == 1 else -1), self.merit, i + 1, changed]
        return candidate if changed else order
