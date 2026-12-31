"""A learned choice at a threatened net, using the legal skater view.

Only the opportunity window and smooth control limits are fixed. The
player must learn which response helps, including leaving an ordinary
recovery alone. Either colour can lose a rush or find itself carrying
the puck into its own net.
"""

import numpy as np
from research.mentor import student

# Up to eight decisions on skates, up to four of stroke. Signed in stick coordinates.
# key mode 0 leaves the skates to the player, 1 brakes, 2 pivots, 3 reverses, 4 carves.
ACTIONS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [2, -1, 0],
        [2, 1, 0],
        [3, -1, 0],
        [3, 1, 0],
        [4, -1, 0],
        [4, 1, 0],
        [0, 0, -29],
        [0, 0, 29],
        [1, 0, -34],
        [1, 0, 34],
        [3, -1, -27],
        [3, 1, 27],
    ],
    "f",
)
CURVE = np.array([0.16, 0.50, 0.84, 1], "f")
HORIZON = 34


def support(o):
    if o[0, 9] > 0.5 or o[0, 17] > 4.95 or o[0, 18] > 0.54 or o[0, 35] > 13.3:
        return False
    forward = o[0, 13:15]
    vector = o[0, 15:17] - o[0, 33:35]
    depth = vector @ forward
    across = abs(vector @ np.array([forward[1], -forward[0]], "f"))
    return bool(-0.05 <= depth < 8.2 and across < min(6.9, 3.45 + 0.5 * depth))


def geometry(o, belief, prior, order):
    """Sight lines from the puck to the goal and the skater's likely path."""
    forward = o[:, 13:15]
    h = o[:, 10:11]
    right = forward[:, [1, 0]] * np.array([1, -1], "f") * h

    def project(d):
        return np.column_stack([(d * right).sum(1), (d * forward).sum(1)])

    goal = o[:, 33:35]
    disk = project(o[:, 15:17] - goal)
    speed = project(o[:, 19:21])
    x, z = disk.T
    vx, vz = speed.T
    arrive = (z / np.maximum(0.18, -vz)).clip(0, 1.2)
    cross = (x + arrive * vx).clip(-10, 10)
    frame = project(o[:, 24:26] - goal)
    player = project(-goal)
    move = project(o[:, 3:5])
    gap = project(o[:, 24:26] - o[:, 15:17])
    rate = project(o[:, 27:29] - o[:, 19:21])
    flip = student.flip(o[:, 10])

    def control(u):
        return np.column_stack([u[:, 0:1] * h, u[:, 1:5], u[:, 5:8] * flip])

    return np.column_stack(
        [
            disk,
            speed,
            x.clip(-3, 3),
            abs(x),
            arrive,
            cross,
            abs(cross),
            frame,
            player,
            move,
            gap,
            rate,
            project(o[:, 80:82] - goal),
            project(o[:, 86:88] - goal),
            project(o[:, 84:86]),
            forward[:, 0:1] * h,
            forward[:, 1:2],
            belief[:, :3],
            control(prior),
            control(order),
            *[
                np.column_stack([disk + speed * t, player + move * t, gap + rate * t])
                for t in (0.1, 0.25, 0.5)
            ],
        ]
    ).astype("f")


def keys(index, phase, o, old, origin, request):
    mode, direction, swing = ACTIONS[index]
    side = o[0, 10]
    changed = request.copy()
    if mode:
        move = ((0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 1, 0), (-1, 1, 0, 0), (1, 1, 0, 0))[int(mode)]
        changed[0, :5] = [direction * side, *move]
    if swing and phase < len(CURVE):
        a = changed[0, 5:8]
        a[2] = origin[2] + swing * CURVE[phase] * side
        changed[0, 5:8] = np.clip(
            np.clip(a, old - student.LIMIT, old + student.LIMIT), student.LO, student.HI
        )
    return changed


class Exit:
    def __init__(self, select, once=False):
        self.select = select
        self.once = once
        self.reset()

    def reset(self):
        self.first = None
        self.age = self.cool = self.left = self.changes = self.pick = 0
        self.output = [0.0] * 4

    def act(self, o, belief, x, previous, order):
        self.age += 1
        self.output = [0.0] * 4
        if self.cool:
            self.cool -= 1
        if self.left and (
            o[0, 9] > 0.5
            or o[0, 17] > 6.5
            or (self.status == 2 and belief[0, 1] > 0.64 and self.left <= 5)
        ):
            self.left = 0
        if not self.left:
            if self.age <= 2 or self.cool or (self.once and self.first is not None) or not support(o):
                return order
            cue = np.column_stack([geometry(o, belief, previous, order), x])[0]
            if self.first is None:
                self.first = (self.age - 1, cue.copy())
            self.pick, self.merit = self.select(cue)
            if not 0 <= self.pick < len(ACTIONS):
                raise ValueError("Invalid clearance decision")
            if not self.pick:
                self.cool = 3
                self.output = [0.0, self.merit, 0.0, 0.0]
                return order
            self.status = int(np.argmax(belief[0, :3]))
            self.left = 8
            self.cool = HORIZON
            self.origin = previous[0, 5:8].copy()
        phase = 8 - self.left
        self.left -= 1
        output = keys(self.pick, phase, o, previous[0, 5:8], self.origin, order)
        changed = not np.allclose(output, order, atol=1e-5, rtol=0)
        self.output = [self.pick, self.merit, phase + 1, float(changed)]
        self.changes += int(changed)
        return output if changed else order
