from __future__ import annotations

import numpy as np
import torch

import phl_brains.ctu.roster.team.guard as guard
import phl_brains.ctu.roster.team.train_guard as train_guard

MAXLAG = 11

NET = 40.25924


@torch.inference_mode()
def forecast(models, frame, k):
    feat = guard.observe(frame.f, frame.b[k], frame.aim[k])
    return train_guard.forecast(models, torch.from_numpy(feat)[None])[0].numpy()


def lower_line(f, b):
    """Observable free-puck geometry underrepresented in the original flight set."""
    s = b[0]
    depth = NET + s * f[6]
    closing = -s * f[9]
    if (
        f[5] > 0.43
        or not 0.15 < depth <= 6.5
        or (f[6] - b[6]) * s < 0.27
        or (not 1.1 < closing < 14.99)
        or (np.hypot(f[7], f[9]) > 15.0)
    ):
        return False
    eta = depth / closing
    return bool(eta < 2.05 and abs(f[4] + eta * f[7]) <= 2.25)


class Delay:
    def __init__(self, recheck=False):
        self.recheck = recheck
        self.pending = None
        self.accepted = self.dropped = self.requests = 0

    def offer(self, command, body, tick, scoring=None):
        if body[2] != 1:
            raise ValueError("A dash requires a keeper")
        edge = int(command[11])
        if edge not in (-1, 0, 1):
            raise ValueError("Unexpected dash direction")
        down = body[20] > 0.5
        if self.pending is not None and (
            edge or command[3] < 0.5 or body[3] > 0.5 or (tick > self.pending[0] + MAXLAG)
        ):
            self.dropped += 1
            self.pending = None
        if edge and (not down) and (command[3] > 0.5):
            self.requests += 1
            self.pending = (tick, edge)
            answer = command.copy()
            answer[11] = 0.0
            return answer
        if self.pending is not None and down:
            at, side = self.pending
            self.pending = None
            if self.recheck:
                risk = scoring()[: len(guard.NAMES)]
                chosen = guard.DASH[int(side > 0)]
                if int(np.argmin(risk)) != chosen or risk[chosen] >= risk[guard.HOLD]:
                    self.dropped += 1
                    return command
            answer = command.copy()
            answer[11] = side
            self.accepted += 1
            return answer
        return command


class Early:
    """Allow the incumbent neural model to read a low slow direct line."""

    def __init__(self):
        self.action = None

    def issue(self, t, frame, k, base, state, models, threshold=0.31):
        if state[1] > 0.5 or not lower_line(frame.f, frame.b[k]):
            self.action = None
            return base
        if self.action is None:
            y = forecast(models, frame, k)
            if y[-1] < threshold:
                return base
            self.action = (int(t), int(np.argmin(y[: len(guard.NAMES)])))
        started, mode = self.action
        answer = guard.action(mode, frame.b[k], frame.aim[k])
        if t > started:
            answer[11] = 0.0
        return answer


class Commit:
    """Fixed option used only in matched synthetic response drills.

    These are the existing legal actions available to the neural keeper.
    A distinct action can be sampled at each reset. The command itself
    does not use the puck's actual destination or any outcome signal.
    """

    def __init__(self, mode):
        if int(mode) not in range(len(guard.NAMES)):
            raise ValueError("Unknown goalie command")
        self.i = int(mode)
        self.latch = Delay()

    def issue(self, t, frame, k):
        b = frame.b[k]
        raw = guard.action(self.i, b, frame.aim[k])
        if t:
            raw[11] = 0.0
        return self.latch.offer(raw, b, t)
