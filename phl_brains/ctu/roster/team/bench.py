from __future__ import annotations

from collections import deque

import numpy as np
import torch

import phl_brains.ctu.roster.team.draw as draw
import phl_brains.ctu.roster.team.game as game
import phl_brains.ctu.roster.team.state as state
from phl_brains.ctu.roster.data import length


def aim_for(tip, front, hand):
    right = front[..., ::-1] * np.array([1.0, -1.0], "f") * hand[..., None]
    x = (tip * right).sum(-1) + 0.5
    z = (tip * front).sum(-1) - 0.3
    pitch = np.degrees(np.arccos((np.hypot(x, z) / 2.5).clip(0.0, 1.0)))
    yaw = np.degrees(np.arctan2(x, z)) * hand
    return np.stack((pitch.clip(-25, 80), yaw.clip(-92.5, 92.5)), axis=-1)


def decode(y, b, aim):
    """Direct imitation baseline. Classes are trained on joint key combinations."""
    u = np.zeros((10, 12), "f")
    valid = b[:, 0] != 0
    g = b[:, 2] == 1
    motion = y["drive"][:, 0].argmax(-1)
    u[:, 0] = motion // 3 - 1
    u[:, 1] = motion % 3 - 1
    u[:, 2:5] = y["buttons"][:, 0, :3] > 0.1
    u[g, 8:10] = y["buttons"][g, 0, 3:] > 1.0
    u[:, 5] = y["face"][:, 0].argmax(-1) - 4
    direction = y["trend"][:, 0, :2]
    direction = direction / length(direction).clip(0.2)[:, None]
    hand_pos = 2.3 * y["trend"][:, 0, 2:]
    angles = aim_for(hand_pos, direction, b[:, 1])
    u[:, 6:8] = aim + np.clip((angles - aim) * 0.24, -6, 6)
    u[~valid] = 0
    return u


class Bench:
    """A whole team shares an observation time, never its future or hidden inputs."""

    def begin(self, play):
        self.roles = play.roles.copy()
        self.b = deque(play.b[:-1].copy(), maxlen=draw.PAST + 1)
        self.f = deque(play.f[:-1].copy(), maxlen=draw.PAST + 1)
        self.tick = 0
        self.y = None
        self.commands = None
        self.plan = None

    @torch.inference_mode()
    def predict(self):
        f = np.stack(list(self.f)[-game.HISTORY - 1 :])
        b = np.stack(list(self.b)[-game.HISTORY - 1 :])
        x, s = state.observed(f, b, self.roles)
        y = self.model(torch.from_numpy(x), torch.from_numpy(s))
        for k in ("soon", "drive", "face", "threat", "recipient"):
            y[k] = y[k].softmax(-1)
        for k in ("retain", "zone"):
            y[k] = y[k].sigmoid()
        y["recipient"] *= y["mates"]
        y["threat"] *= y["rivals"]
        y["s"] = torch.from_numpy(s)
        y["x"] = torch.from_numpy(x)
        return {k: v[0].numpy() for k, v in y.items()}

    def evaluate(self, frame):
        self.y = self.predict()
        self.commands = decode(self.y, frame.b, frame.aim)
        self.plan = np.zeros((10, 14), "f")
        y = self.y
        self.plan[:, 0] = np.where(y["mates"].any(-1), y["recipient"].argmax(-1), -1)
        self.plan[:, 1] = y["recipient"].max(-1)
        self.plan[:, 2] = y["soon"][:, 1]
        self.plan[:, 3] = y["zone"][:, 2]
        self.plan[:, 4] = np.where(y["rivals"].any(-1), y["threat"].argmax(-1), -1)
        self.plan[:, 5:7] = y["future"][:, 1] * 8.0 * y["s"][:, 0:1]
        self.plan[:, 7:9] = y["room"][:, :2]
        self.plan[:, 9] = -1

    def modify(self, frame, u):
        return u

    def step(self, frame):
        if frame.f[0] != self.tick:
            raise ValueError("Expected each 30 Hz physics observation, in sequence")
        b = frame.b.copy()
        b[:, 46:] = 0
        f = frame.f.copy()
        f[10:] = 0
        self.b.append(b)
        self.f.append(f)
        if self.tick % self.stride == 0:
            self.evaluate(frame)
        u = self.modify(frame, self.commands.copy())
        self.tick += 1
        return u


def timing(j):
    return (3, 4, 3)[j % 3]
