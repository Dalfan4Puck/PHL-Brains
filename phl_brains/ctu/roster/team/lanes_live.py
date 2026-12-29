from __future__ import annotations

import numpy as np
import torch

import phl_brains.ctu.roster.team.lanes as lanes
import phl_brains.ctu.roster.team.lanes_net as net
import phl_brains.ctu.roster.team.pressure as pressure


class Rank(pressure.Retrieve):
    def begin(self):
        super().begin()
        self.read = []

    def decide(self, frame, y, u, ids, requests=None):
        self.protected = set((requests or {}).keys())
        return super().decide(frame, y, u, ids, requests)

    @torch.inference_mode()
    def predict(self, ids, frame, y, u):
        combos, path, face, speed, cost, risk, delta = super().predict(ids, frame, y, u)
        applicable = np.flatnonzero(
            [int(i) not in self.protected and int(i) not in self.last.values() for i in ids]
        )
        if not len(applicable):
            return (combos, path, face, speed, cost, risk, delta)
        subset = ids[applicable]
        estimate = np.concatenate((y["future"], y["trend"], np.repeat(y["zone"][:, None], 3, axis=1)), -1)
        own = frame.b[subset, :38]
        repeat = lambda z: np.broadcast_to(z, (len(subset), *z.shape))
        route = np.concatenate((path[applicable][:, :, [2, 5, 8]], face[applicable][:, :, [2, 5, 8]]), -1)
        x, c = lanes.features(repeat(y["s"]), subset, own, repeat(estimate), route, frame.f[0] % 3 / 30.0)
        pred = self.model(torch.from_numpy(x), torch.from_numpy(c))
        quality = net.utility(pred, self.weights)
        action = net.centre(pred[-1]).clamp(-4.0, 3.0)
        gain = (self.scale * quality + self.agree * action).numpy()
        sub = (cost * 0.88 + risk).mean(-1) + 0.3 * risk.max(-1) + delta
        ranking = sub[applicable]
        best = ranking.argmin(1)
        advantage = gain - gain[np.arange(len(best)), best, None]
        change = np.clip(advantage, -self.cap, self.cap)
        planned = (ranking - change).argmin(1)
        inc = quality.numpy()
        h = np.arange(len(best))
        for j in h:
            self.read.append(
                [
                    frame.f[0],
                    subset[j],
                    best[j],
                    planned[j],
                    inc[j, planned[j]] - inc[j, best[j]],
                    change[j, planned[j]],
                ]
            )
        if not np.isfinite(change).all():
            raise ValueError("Nonfinite off-puck score")
        delta[applicable] -= change
        return (combos, path, face, speed, cost, risk, delta)
