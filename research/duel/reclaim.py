"""A shared neural choice after a likely check. Never expose referee data to the player."""

import numpy as np
from . import escape, intent, spar

THRESHOLD = 0.30
SILENCE = 18
HORIZON = 45
STRIDES = len(escape.ACTIONS)
N = STRIDES + len(spar.WRIST) - 1
ACTIONS = np.zeros((N, 7), "f")
ACTIONS[:STRIDES, :5] = escape.ACTIONS
ACTIONS[STRIDES:, 5:] = spar.WRIST[1:]


def seen(recent, forecast):
    """Sign is the likely checker, based on the view at this instant only."""
    if not recent:
        return 0
    confidence = np.max(recent, axis=0)
    # A poke against us requires some evidence we had it in the first place.
    ours = forecast[7] if confidence[2] >= 0.55 else 0
    theirs = forecast[8] if confidence[1] >= 0.55 else 0
    if max(ours, theirs) <= THRESHOLD:
        return 0
    return 1 if ours > theirs else -1


def state(o, one, three, belief, prior, request, values, who):
    # Match sparring's hand convention and add the twelve possession forecasts.
    z = spar.handed(o, one, three, belief, prior, request)
    return np.concatenate([z, values, np.array([who], "f")]).astype("f")


class Response:
    """Same interface as the sparring skater. One opportunity per exchange of control."""

    def __init__(self, detector, choose=None, once=False):
        self.reader = intent.Read(detector)
        self.choose = choose
        self.once = once
        self.reset()

    def reset(self):
        self.reader.reset()
        self.first = None
        self.recent = []
        self.last = -SILENCE
        self.time = 0
        self.choice = [0, 0, 0]
        self.owner = self.move = self.changes = 0
        self.output = [0.0] * 4

    def skate(self, o, one, three, reading, prior, base):
        t = self.time
        self.time += 1
        self.output = [0.0] * 4
        item = self.reader.estimate(o, one, three, reading)
        ready = t - self.last >= SILENCE and (not self.once or self.first is None)
        allowed = o[0, 9] < 0.5 and o[0, 18] < 0.45 and o[0, 17] < 5.5
        owner = spar.label(reading)
        if ready and allowed and item is not None:
            who = seen(self.recent, item[0])
            if who:
                z = state(o, one, three, reading, prior, base, item[0], who)
                if self.first is None:
                    self.first = t, z.copy()
                move = 0 if self.choose is None else int(self.choose(z))
                if not 0 <= move < N:
                    raise ValueError("Bad recovery")
                self.move = move
                self.last = t
                self.owner = owner
        self.recent = (self.recent + [reading[0, :3].copy()])[-7:]
        # On resolving an uncertain state with a clear change of control, give
        # the next action straight back to the usual two-way controller.
        if t - self.last >= spar.SPAN or not allowed or (owner and owner != self.owner):
            self.move = 0
        k = self.move
        leg = k if k < STRIDES else 0
        wrist = k + 1 - STRIDES if k >= STRIDES else 0
        # The viewer indexes direction and speed separately. Keep the actual
        # six stride alternatives intact, including straight acceleration.
        direction = 1 + (leg - 1) % 3 if leg else 0
        mode = 1 + (leg - 1) // 3 if leg else 0
        self.choice = [direction, mode, wrist]
        changed = False
        if leg:
            feet = ACTIONS[leg, :5].copy()
            feet[0] *= o[0, 10]
            changed = not np.array_equal(feet, base[0, :5])
            base[0, :5] = feet
        self.output = [float(direction), float(mode), float(wrist), float(changed)]

    def reach(self, o, prior, action):
        result, adjusted = spar.Player.reach(self, o, prior, action)
        self.changes += int(self.output[-1])
        return result, adjusted
