from __future__ import annotations

import numpy as np
import torch

import phl_brains.ctu.roster.team.bench as bench
import phl_brains.ctu.roster.team.game as game
import phl_brains.ctu.roster.team.stride as stride
from phl_brains.ctu.roster.data import blade, flat, length


def sample(model, s, frame, goals, trend):
    own = stride.current(frame.b)
    wish = stride.desired(s, goals, trend, own)
    with torch.inference_mode():
        z = model(torch.from_numpy(own).float(), torch.from_numpy(wish).float())
        z["drive"] = z["drive"].softmax(-1)
        z["roll"] = z["roll"].softmax(-1)
        return {k: v.numpy() for k, v in z.items()}


class Route(bench.Bench):
    def evaluate(self, frame):
        super().evaluate(frame)
        self.drive(frame, self.y["future"] * 8.0, self.y["trend"])

    def drive(self, frame, goals, trend):
        y = self.y
        b = frame.b
        g = b[:, 2] == 1
        z = sample(self.walker, y["s"], frame, goals, trend)
        odds = 0.75 * z["drive"][:, 0] + 0.25 * y["drive"][:, 0]
        move = odds.reshape(10, 3, 3)
        u = self.commands
        u[:, 0] = move.sum(-1).argmax(-1) - 1
        u[:, 1] = move.sum(1).argmax(-1) - 1
        confidence = 0.65 * z["buttons"][:, 0] + 0.35 * y["buttons"][:, 0]
        u[:, 2:5] = confidence[:, :3] > [-0.3, -0.05, 0.05]
        u[g, 8:10] = confidence[g, 3:] > 0.4
        roll = 0.62 * z["roll"][:, 0] + 0.38 * y["face"][:, 0]
        roll[np.arange(10), np.rint(b[:, 35]).astype(int) + 4] += 0.085
        u[:, 5] = roll.argmax(-1) - 4
        goal = z["aim"][:, 0] * np.array([35.0, 55.0], "f") + np.array([38.0, 0.0], "f")
        goal = np.clip(goal, [-25, -92.5], [80, 92.5])
        u[:, 6:8] = frame.aim + np.clip(0.35 * (goal - frame.aim), -6, 6)
        u[b[:, 0] == 0] = 0
        self.z = z
        self.plan[:, 5:7] = goals[:, 1] * b[:, 0:1]


class Handle:
    """The same frozen skater can be assigned to the current puck contest."""

    def reset(self):
        self.actor.reset()
        self.last = -1

    def command(self, i, f, b):
        a = self.actor
        if i != self.last:
            a.reset()
            now = np.stack(b)
            other = np.delete(now[: -game.DELAY], i, axis=1)
            a.observe_many(np.stack(f)[game.DELAY :], now[game.DELAY :, i], other)
        else:
            a.observe(f[-1], b[-1][i], np.delete(b[-1 - game.DELAY], i, axis=0))
        self.last = i
        u = a.decide()
        if len(a.decisions) > 60:
            del a.decisions[:-60]
        return u


class Combine(Route):
    def begin(self, play):
        super().begin(play)
        self.skill.reset()

    def choose(self):
        f = self.f[-1]
        seen = self.b[-1 - game.DELAY]
        predicted = f[4:7] + 0.14 * f[7:10]
        gap = length(flat(predicted) - flat(seen[:, 4:7] + 0.24 * seen[:, 11:14]))
        tips = blade(seen)[0] + 0.1 * seen[:, 11:14]
        reach = length(flat(tips) - flat(f[4:7]))
        eta = 0.58 * gap + 0.42 * reach
        eta[(self.roles == 0) | (self.roles == game.G)] = 10000.0
        if self.skill.last >= 0:
            eta[self.skill.last] -= 0.84
        i = int(eta.argmin())
        return i if eta[i] < 4.7 else -1

    @torch.inference_mode()
    def modify(self, frame, u):
        if self.tick % 4 == 0:
            self.contest = self.choose()
        i = self.contest
        self.plan[:, 10] = 0
        if i >= 0:
            self.plan[i, 10] = 1
            u[i, :8] = self.skill.command(i, self.f, self.b)
        elif self.skill.last != -1:
            self.skill.reset()
        return u
