"""Touch (examples/craft) for many skaters at once. The answers are those of examples/craft/wrist.py. NumPy only.

    python -m research.pocket_wrist.touch          compare with 11,520 recorded decisions
"""
import numpy as np

from examples.craft import contact, weights
from examples.craft.hands import decide, inputs, predict

MODE = ["reach", "lively", "calm", "edge", "quiet"]     # what Wrist("touch") uses
HOLD = 6                                                # decisions that an intent lasts at most
LIMIT = np.array([1, 11.5, 17.])                        # roll, pitch and yaw per decision
LOW, HIGH = np.array([-4, -12, -92.5]), np.array([4, 70, 92.5])


def limited(last, want):
    """The arm on its way from the last one to the wanted one, as far as one decision allows."""
    return np.clip(last + np.clip(want - last, -LIMIT, LIMIT), LOW, HIGH)


class Touch:
    """Its memory is one row per skater: the intent, how long it lasts, and the decisions until it looks for the next contact."""

    def __init__(self):
        self.reach, self.contact = weights("reach"), weights("contact")

    @staticmethod
    def fresh(n):
        return np.zeros((n, 3), int)

    def step(self, seen, before, arm, keys, memory):
        """seen: the first 41 readings. before: the last attack direction. arm: the last roll, pitch and yaw. keys: this decision."""
        seen, before, arm, keys = (np.asarray(v, "f") for v in (seen, before, arm, keys))
        intent, age, busy = memory.T
        x, geometry = inputs(seen, before, arm[:, 0], keys)
        p = predict(self.reach, x).mean(0)
        out, now = decide(p, seen, geometry, arm.astype(float), np.where(age <= 0, -1, intent), MODE)
        left, wait = np.where((age <= 0) | (now != intent), HOLD - 1, age - 1), np.maximum(busy - 1, 0)
        look, m = np.flatnonzero(busy <= 0), len(contact.BANK)
        if len(look):
            want = np.repeat(out[look, None], m, 1)
            want[:, :, 1:] += contact.BANK
            tries = limited(arm[look, None], want)
            many = lambda v: np.repeat(v[look], m, 0)
            x = contact.inputs(many(seen), many(before), many(arm), np.concatenate([many(keys), tries.reshape(-1, 3)], 1).astype("f"))
            hits = contact.model(self.contact, x).reshape(len(self.contact), len(look), m, -1)
            for j, i in enumerate(look):
                side = np.sign((out[i, 2] - arm[i, 2]) * seen[i, 10])
                out[i], wait[i], _, _ = contact.choose(hits[:, j], out[i].copy(), arm[i], tries[j], 0, side, MODE)
        return out, np.stack([now, left, wait], 1)


def main():
    from examples.craft import pairs
    d, touch, n = pairs.data(), Touch(), 60
    j = np.flatnonzero(d["test"][:, 2] == pairs.NAMES.index("touch"))
    seen, move = d["obs"][:n][:, j].reshape(-1, 24, 41), d["move"][:n][:, j].reshape(-1, 24, 8)
    before, arm, memory, worst = np.repeat(d["pre"][:n], len(j), 0), d["arm"][:n][:, j].reshape(-1, 3), touch.fresh(n * len(j)), 0
    for k in range(24):
        arm, memory = touch.step(seen[:, k], before, arm, move[:, k, :5], memory)
        worst, before = max(worst, np.abs(arm - move[:, k, 5:]).max()), seen[:, k, 13:15]
    print(move[..., 0].size, "decisions, largest difference", round(float(worst), 6))


if __name__ == "__main__":
    main()
