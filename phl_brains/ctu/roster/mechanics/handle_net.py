from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import phl_brains.ctu.roster.mechanics.placement as pl

BINS = 10

INPUT = 31

PATH = 13

PULSE = 4

STEPS = 40

STRIDE = 4


def encode(z, u):
    """One state per decision and all actions in physical coordinates.

    Strip everything except visible kinematics and the current ray origin
    before computing any features. In particular there is no angular
    velocity of the puck, contact summary or trigger bit.
    """
    if z.ndim != 2 or z.shape[-1] != 76 or u.shape != (len(z), STEPS, 8):
        raise ValueError("Expected one current state per 40-step proposal")
    clean = np.zeros(z.shape, "f")
    clean[:, 4:10] = z[:, 4:10]
    clean[:, 12:50] = z[:, 12:50]
    clean[:, 60:62] = z[:, 60:62]
    if not (np.isfinite(clean).all() and np.isfinite(u).all()):
        raise ValueError("Nonfinite observation or control")
    s = torch.from_numpy(pl.state(clean)[0])
    act = torch.from_numpy(pl.canonical(np.asarray(u, "f"), clean[:, 13]))
    motion, _ = pl.features(s, act)
    return (s, motion.reshape(len(s), BINS, STRIDE * INPUT))


class HandsNet(nn.Module):
    def forward(self, state, inputs):
        origin = self.encoder(state)
        action = self.issue(inputs)
        hidden = origin.unsqueeze(0).expand(self.cfg["layers"], -1, -1).contiguous()
        memory, _ = self.predict(action + origin[:, None], hidden)
        tr = self.trace(torch.cat((memory, action), -1))
        path, timing = tr.split((PATH, STRIDE * PULSE), dim=-1)
        pulse = timing.reshape(len(state), STEPS, PULSE)
        projected = torch.cat((path, timing.sigmoid()), dim=-1).flatten(1)
        summary = torch.cat((origin, memory[:, -1], projected), dim=-1)
        return (self.readout(summary), pulse, path)
