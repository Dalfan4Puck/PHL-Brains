"""Paired 1v0 lessons for apprentice.player only. Red skates. Both goalies stay put in their seats."""

import numpy as np

from phl_brains.ctu import skater
from research.teamplay import Shift

DEMONSTRATION = 3


def example(opening):
    from .openings import stored

    d = stored("learn")
    return opening.solo and any(
        line == "1v0" and opening.id == f"1v0-G{game:03d}-{tick}"
        for line, game, tick in zip(d["line"], d["game"], d["tick"], strict=True)
    )


class Show(Shift):
    """A complete demonstration. No network action can receive credit for this shift."""

    def __init__(self, opening, ticks, red=None, blue=None, **kwargs):
        from research.teamplay.link.skater import Link

        super().__init__(opening, ticks, red, blue, **kwargs)
        if not example(opening) or tuple(np.flatnonzero(self.mask)) != (0,):
            raise ValueError("A demonstration needs one Red student on a learning start")
        self.pair = skater.Pair(opening, [Link("finish")], ticks)
        self.gave, self.fired, self.sent = [], [], []

    def step(self, frame, commands, wrists, record=None):
        from examples.flow.player import SHOT

        def see(side, seen, decision):
            if side or len(self.fired) != self.n:
                raise ValueError("Unexpected demonstration seat")
            self.fired.append(6 if SHOT in decision.fired else 1)

        # The same actuator as the student. Never use a finer house wrist for Red.
        original = {i: w for i, w in wrists.items() if i != 0}
        out, path = self.pair.apply(frame, commands, original, self.n, see)
        out[0, 8:] = 0
        mark = np.zeros(10, "i1")
        mark[0] = DEMONSTRATION
        self.gave.append(mark)
        self.sent.append(out[0, :8].copy())
        self.n += 1
        return out, path

    def labels(self, tape, orders, busy):
        # Do not substitute what Link might have done with a different wrist history.
        actual = tape["commands"][:, 0, :8]
        if (
            len(self.fired) != len(orders)
            or np.any(tape["commands"][:, 0, 8:])
            or not np.allclose(actual, self.sent, atol=1e-5, rtol=0)
        ):
            raise ValueError("The teacher did not play the recorded controls")
        orders, busy = orders.copy(), busy.copy()
        orders[:, 0, :8] = actual
        busy[:, 0] = self.fired
        return orders, busy, [0]
