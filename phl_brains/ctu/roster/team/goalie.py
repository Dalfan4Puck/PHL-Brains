from __future__ import annotations

import numpy as np
import torch

import phl_brains.ctu.roster.team.game as game
import phl_brains.ctu.roster.team.guard as guard
import phl_brains.ctu.roster.team.train_guard as train_guard

NET = 40.25924


class Goaltending:
    def begin(self, play):
        self.skating.begin(play)
        self.active = {}
        self.plays = []
        self.ready = np.flatnonzero(play.roles == game.G)
        self.t = 0

    def response(self, frame, k):
        f, b, aim = (frame.f, frame.b[k], frame.aim[k])
        sign = b[0]
        ahead = (f[6] - b[6]) * sign
        closing = -sign * f[9]
        if k in self.active:
            a, t0, until = self.active[k]
            if self.t >= until or (self.t - t0 > 3 and (closing < 1.0 or ahead < -0.85)):
                del self.active[k]
            else:
                command = guard.action(a, b, aim)
                command[11] = 0
                return (command, a)
        depth = NET + sign * f[6]
        eta = depth / max(0.1, closing)
        if closing < 4.5 or ahead < 0.34 or depth > 27.0 or (eta > 1.56):
            return None
        if abs(f[4] + eta * f[7]) > 5.5:
            return None
        x = torch.from_numpy(guard.observe(f, b, aim))[None]
        y = train_guard.forecast(self.models, x)[0].numpy()
        if y[-1] < self.threshold:
            return None
        a = int(np.argmin(y[: len(guard.NAMES)]))
        until = self.t + int(np.clip(np.ceil(30 * eta * 1.45) + 4, 7, 78))
        self.active[k] = (a, self.t, until)
        self.plays.append((self.t, int(k), a, float(y[-1])))
        return (guard.action(a, b, aim), a)

    @torch.inference_mode()
    def step(self, frame):
        u = self.skating.step(frame)
        self.plan = self.skating.plan.copy()
        for k in self.ready:
            selected = self.response(frame, k)
            if selected is not None:
                command, i = selected
                u[k] = command
                self.plan[k, 10] = 4
                self.plan[k, 11] = i
        self.t += 1
        return u
