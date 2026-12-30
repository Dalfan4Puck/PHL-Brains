"""Run one local skater with a 160-field observation, with no extra team network."""

from pathlib import Path

import numpy as np

from phl_brains import FIELDS
from research.teamplay import checked
from .control import Feedback
from .player import Player
from .stride import Stride


HERE = Path(__file__).resolve().parent


class Pickup:
    """One state per controlled skater. Reset on entry, including every new shift."""

    def __init__(self, *, skating=True):
        self.player = Player(
            None, Feedback(HERE / "tracking.npz"), Stride(HERE / "skating.npz") if skating else None
        )
        self.reset()

    def reset(self):
        self.player.reset()

    def __call__(self, row):
        row = np.asarray(row, dtype="f")
        if row.shape != (len(FIELDS),) or not np.isfinite(row).all() or abs(row[10]) != 1:
            raise ValueError("Expected a live skater with 160 finite fields and a stick hand")
        action = np.zeros((4, 8), "f")
        action[0] = self.player.single(row[:152], row[152:])
        return checked(action, np.array([1, 0, 0, 0]))[0].copy()
