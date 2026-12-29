from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Shot:
    """One possible wrist motion, described before playing it.

    quality is the forecast probability of a separated release. Velocity,
    origin and (optional) velocity standard deviation use world XYZ metres
    or metres/second. Delay is seconds until this free-flight state.
    """

    quality: float
    velocity: np.ndarray
    origin: np.ndarray | None = None
    delay: float = 0.25
    spread: np.ndarray | None = None

    def record(self, puck):
        if not 0 <= self.quality <= 1 or not np.isfinite(self.delay) or self.delay < 0:
            raise ValueError("Invalid release probability or delay")
        fields = [
            self.velocity,
            puck if self.origin is None else self.origin,
            np.zeros(3) if self.spread is None else self.spread,
        ]
        xyz = np.asarray(fields, dtype="f")
        if xyz.shape != (3, 3) or not np.isfinite(xyz).all() or np.any(xyz[-1] < 0):
            raise ValueError("Specify finite XYZ vectors and nonnegative deviations")
        return np.r_[self.quality, self.delay, xyz.reshape(-1)].astype("f")


@dataclass(frozen=True)
class Decision:
    action: str
    index: int
    values: dict
    probs: dict
    details: dict


class Reader:
    """Load once and score only proposals that the controller can execute."""

    def choose(self, frame, y, i, menu, shots=(), style=None, age=None):
        """Returns a Decision. Pass and shot indices refer to the supplied lists.

        style maps actions to nonnegative multipliers on odds. Zero disables
        an action. age is optional extra time in 30 Hz ticks since y was made.
        """
        if age is None:
            age = frame.f[0] % 3
        return self.policy.choose(frame, y, i, menu, shots, style, age)
