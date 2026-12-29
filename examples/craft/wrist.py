"""Small functional interface for a skating coach. See examples/craft/README.md."""

from math import atan2
from typing import NamedTuple
import numpy as np
from examples.pulse import transfer
from .contact import Assisted
from .hands import Hands


class Memory(NamedTuple):
    # All history belongs to a single skater. Start with a fresh state on each reset.
    arm: tuple
    base: tuple = (0.0,) * 8
    intent: int = 0
    left: int = 0
    age: int = 0


def start(previous, arm):
    """previous is the prior attack direction in body axes. arm is roll, pitch, yaw."""
    r, f = previous
    roll, pitch, yaw = arm
    return Memory((float(r), float(f), 8.0, float(pitch), float(yaw), 0.0, 0.0, float(roll)))


def turn(previous, now, hand, seconds):
    """Last completed angle per second, positive into the stick side."""
    if seconds <= 0:
        raise ValueError("Positive time required")
    r0, f0 = previous
    r, f = now
    return atan2(r0 * f - f0 * r, r0 * r + f0 * f) * hand / seconds


class Wrist:
    """Skate with any coach. Return (roll, pitch, yaw) and the updated private memory."""

    def __init__(self, kind="touch"):
        if kind not in ("pulse", "reach", "delay", "touch"):
            raise ValueError("Choose pulse, reach, delay or touch")
        self.kind = kind
        self.active = transfer.Transfer("active") if kind in ("pulse", "delay") else None
        self.writer = Assisted() if kind == "touch" else Hands() if kind in ("reach", "delay") else None

    def step(self, x, keys, memory):
        h, b, idx, life, k = memory
        if self.kind == "pulse" or (self.kind == "delay" and k < 6):
            if k % 26 == 0:
                idx = self.active.select(x, h)
                h = (*h[:5], 0.0, 0.0, h[7])
            w, b, h = transfer.motor(x, b, h, self.active.actors, self.active.options[idx], k % 26)
        else:
            if self.kind == "delay" and k == 6:
                idx = life = 0
            w, (idx, life) = self.writer.step(x, h, keys, (idx, life))
            h = (x["attack_right"], x["attack_ahead"], 8.0, float(w[1]), float(w[2]), 0.0, 0.0, float(w[0]))
        return np.asarray(w), Memory(h, b, int(idx), int(life), k + 1)
