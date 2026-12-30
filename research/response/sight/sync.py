"""Feed the online sight predictor into Edge before the coupled hand controller."""

import numpy as np

from ..course import keys
from ..edge import Edge
from .turn import Turn


class Sync(Edge):
    def __init__(self, who, folder, refit=False):
        super().__init__(who, folder)
        self.turn = Turn(folder / "turn-sync.npz", refit)
        self.used = 0

    def reset(self):
        super().reset()
        self.used = 0

    def refine(self, o, heading, old, carrier, merit):
        # The value model learned receptions. Leave the shot setup to the joint shooter.
        setup = carrier and np.hypot(o[30] - o[15], o[31] - o[16]) < 26.0
        if not setup and o[17] < 3.45 and o[18] < 0.26 and o[16] > 0.12 and o[29] < 2.9:
            cand, adv, unc, _ = self.turn.rank(o, heading, old)
            i0 = int(merit.argmax())
            speed = np.hypot(*(o[19:21] - o[3:5]))
            conf = np.clip((3.45 - o[17]) / 0.8, 0, 1) * np.clip((16.0 - speed) / 3.0, 0, 1)
            idx = (
                (cand[:, 0] + 1) * 24 + (cand[:, 1] + 1) * 8 + cand[:, 2] * 4 + cand[:, 3] * 2 + cand[:, 4]
            )
            idx = idx.astype(int)
            assert np.array_equal(keys[idx], cand)
            priorIdx = np.flatnonzero(idx == i0)
            if len(priorIdx):
                # The two actions must have a comparable estimate under the same
                # evidence. Preserve the baseline on an untrained key combination.
                ref = priorIdx[0]
                advantage = adv - adv[ref]
                reliable = np.maximum(0.0, advantage - 0.65 * np.hypot(unc, unc[ref]))
                merit[idx] += conf * 1.85 * reliable
            if np.any(idx == i0) and i0 != int(merit.argmax()):
                self.used += 1
