from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import phl_brains.ctu.roster.team.value_continuation as continuation
import phl_brains.ctu.roster.team.value_inputs as vi
import phl_brains.ctu.roster.team.value_space as space
from phl_brains.ctu.roster.data import flat

FIELDS = (
    "immediate",
    "shoot",
    "threat",
    "score",
    "mate",
    "control",
    "progress",
    "turn",
    "pursuit",
    "loss",
    "threatAgainst",
)


def local(f, body, scene, actors, age):
    """The same spatial hypothesis used in a projected pickup scenario."""
    side = body[:, 0, None]
    position = flat(f[:, 4:7]) * side
    speed = flat(body[:, 11:14]) * side
    loc, tip, drift, _ = vi.delayed(scene, age)
    visible = scene[..., 0] != 0.0
    other = np.arange(10)[None] != actors[:, None]
    skater = visible & (scene[..., 2] == 0.0) & other
    ours = scene[..., 0] == side
    opponent = skater & ~ours
    keeper = visible & ~ours & (scene[..., 2] == 1.0)
    return continuation.describe(
        position,
        speed,
        speed,
        loc * side[:, :, None],
        tip * side[:, :, None],
        drift * side[:, :, None],
        skater & ours,
        opponent,
        keeper,
    )


class Drive(nn.Module):
    def forward(self, x):
        return self.read(x)


@torch.inference_mode()
def predict(models, x):
    return torch.stack([m(x).sigmoid() for m in models]).mean(0)


@torch.inference_mode()
def prospects(models, frame, scene, i, menu, age):
    """Return neutral human forecasts for the holder, receiver and interceptor."""
    u = local(frame.f[None], frame.b[None, i], scene[None], np.array([i]), age)
    n = len(menu.options) if menu else 0
    if not n:
        return (predict(models, torch.from_numpy(u)).numpy()[0], np.zeros((0, 3, len(FIELDS)), "f"))
    p = np.repeat(frame.f[None, 4:10], n, 0)
    body = np.repeat(frame.b[None, i], n, 0)
    observed = np.broadcast_to(scene, (n, *scene.shape))
    target = np.array([o.receiver for o in menu.options], int)
    future = space.scenarios(p, body, observed, np.full(n, i), target, menu.moves, age)[:3]
    raw = torch.from_numpy(np.concatenate([u, *future]))
    scores = predict(models, raw).numpy()
    return (scores[0], np.stack(np.split(scores[1:], 3), 1))
