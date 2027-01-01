"""Learn to choose among three neural approaches to an oncoming carry."""

import numpy as np
from . import contain, escape, goalstep, mind

OPTIONS = ("regular", "turn", "pursue")
SPAN = 15
HORIZON = 66


def readout(o, one, three, belief, request, human, chase, line, run):
    # Teacher commands are the skater's legal *own* alternatives at this decision.
    # Include distances to the moving puck, player's line and recovery direction.
    x = escape.readout(o, one, three, belief, request)
    body, tip, velocity = mind.relative(o)
    me = o[0, 3:5]
    own = o[0, 33:35]
    puck = o[0, 15:17]
    pv = o[0, 19:21]
    axis = own - body[0]
    axis /= max(0.05, float(np.linalg.norm(axis)))
    scalars = [goalstep.depth(o[0]), me @ axis, velocity[0] @ axis, pv @ axis]
    for t in (0.0, 0.22, 0.45, 0.72):
        blade = tip[0] + t * velocity[0]
        rival = body[0] + t * velocity[0]
        ours = me * t
        disc = puck + t * pv
        for other in (blade, rival, disc):
            v = other - ours
            scalars.extend((v @ axis, (v[0] * axis[1] - v[1] * axis[0]) * o[0, 10], np.linalg.norm(v)))
    for proposal, log in ((human, line), (chase, run)):
        delta = proposal[0, :5] - request[0, :5]
        delta[0] *= o[0, 10]
        scalars.extend(delta)
        scalars.extend(log[1:] if log is not None else (0.0, 0.0, 0.0))
    return np.concatenate((x, np.asarray(scalars, "f"))).astype("f")


class Decide:
    """Each option still reacts every frame. Never freeze a sequence of keys."""

    def __init__(self, turn, pursuit, select, once=False):
        self.turn = turn
        self.pursuit = contain.Pursuit(pursuit)
        self.select = select
        self.once = once
        self.reset()

    def reset(self):
        self.t = 0
        self.first = None
        self.remaining = self.changes = self.option = 0
        self.value = 0.0
        self.output = [0.0] * 4
        self.turn.reset()
        self.pursuit.reset()

    def act(self, o, one, three, belief, request):
        tick = self.t
        self.t += 1
        human = request.copy()
        chase = request.copy()
        self.pursuit.act(o, belief, chase)
        line = None if tick < escape.EYES else self.turn.act(o, one, three, belief, human)
        run = self.pursuit.output
        self.output = [0.0] * 4
        # Keep independent histories. A change of ownership ends a choice immediately.
        if o[0, 9] > 0.5 or belief[0, 1] > 0.35 or belief[0, 2] < 0.32:
            self.remaining = 0
            return
        if not self.remaining and (self.first is None or not self.once):
            if tick < escape.EYES or not ((line and line[-1]) or run[-1]):
                return
            x = readout(o, one, three, belief, request, human, chase, line, run)
            if self.first is None:
                self.first = tick, x.copy()
            self.option, self.value = self.select(x)
            if not 0 <= self.option < len(OPTIONS):
                raise ValueError("Invalid angle")
            self.remaining = SPAN
        if not self.remaining:
            return
        keys = (request, human, chase)[self.option][0, :5]
        changed = not np.array_equal(keys, request[0, :5])
        self.changes += int(changed)
        request[0, :5] = keys
        self.remaining -= 1
        self.output = [
            float(self.option),
            float(self.value),
            float(SPAN - self.remaining),
            float(changed),
        ]
