"""Direct, feed-forward visual wrist using the real position at each decision."""

from pathlib import Path

import numpy as np

from examples.craft.forward import bound
from research.brain import net, player

from .steer import steer
from .value import Value
from .wrist import Nerve, row


class Catch(player.Player):
    def __init__(self, source, folder, policy="soft", *, refit=False, **kw):
        if policy not in ("soft", "mix"):
            raise ValueError("Use soft or mix")
        self.feedback = Nerve(Path(folder) / "nerve1.npz", refit)
        self.predict = Value(Path(folder) / "value1.npz", refit)
        self.policy = policy
        super().__init__(source, **kw)

    def reset(self):
        super().reset()
        self.before = None
        self.last = None
        self.possession = np.zeros(4, int)
        self.did = 0
        self.log = []

    def step(self, obs, roles):
        import torch

        inside = getattr(self.hands, "beat", np.zeros(4)).copy()
        out = super().step(obs, roles)
        changed = []
        for i in np.flatnonzero(roles):
            o = obs[i]
            self.possession[i] = self.possession[i] + 1 if o[40] else max(0, self.possession[i] - 2)
            # Protect a committed shot and hand off settled carries to the original policy.
            if inside[i] or (self.hands and self.hands.beat[i]):
                continue
            if o[9] or o[18] > 0.33 or o[17] > 3.68 or o[16] < 0.02 or o[29] > 2.85:
                continue
            spin = (
                0.0
                if self.before is None
                else (self.before[i, 13] * o[14] - self.before[i, 14] * o[13]) * 30
            )
            q = row(o, np.clip(spin, -5.8, 5.8), out[i])
            # The short-rollout critic never practised high-speed shots or
            # opponent/keeper response at a post. Leave these to the full policy.
            if self.policy == "mix" and (
                np.hypot(*q[6:8]) >= 16.0 or np.hypot(*(o[33:35] - o[15:17])) < 2.8
            ):
                continue
            flip = np.array([o[10], 1.0, o[10]])
            m = self.feedback.all(q)[:, 0].mean(0)
            target = out[i, 5:].copy()
            if self.last is None:
                from phl_brains.ctu.geometry import estimate

                guess = estimate(o[24:26] * [0.5 * o[10], 0.5])
                guess[1] *= o[10]
                old = np.r_[0.0, guess]
            else:
                old = self.last[i, 5:]
            ref = target * flip if self.policy == "mix" else None
            pick, s, u = steer(self.predict, q, old * flip, m, ref=ref, kind=self.policy)
            want = pick * flip
            dev = np.r_[s[0], s.max(), u.mean()]
            if self.policy == "mix":
                act = want
            else:
                # Ease into the original carrier over a quarter second.
                weight = 1.0 - np.clip((self.possession[i] - 6) / 8.0, 0.0, 1.0)
                if weight <= 0.0:
                    continue
                act = bound(old, weight * want + (1.0 - weight) * target)

            self.log.append((self.n, i, *old, *target, *want, *act, *dev, o[17], o[29]))
            out[i, 5:] = act
            self.did += 1
            changed.append(int(i))
        self.before = obs.copy()
        self.last = out.copy()
        if changed:
            with torch.inference_mode():
                a = self.brain.cells
                self.memory[0, changed, a : a + 4] = (net.encode(torch.from_numpy(out[changed])) + 1).to(
                    self.memory
                )
            if self.hands:
                self.hands.last = out.copy()
        return out
