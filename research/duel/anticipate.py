"""Use the second skater's view to teach a first skater to locate the delayed blade.

Only labels() sees a partner. Never call it on the ice.
"""

from . import mind
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def extra(o, one, two, dt):
    def arm(a):
        return a[..., 86:88] - a[..., 80:82]

    def norm(u):
        return np.linalg.norm(u, axis=-1, keepdims=True)

    def unit(u):
        return u / norm(u).clip(0.02)

    recent = arm(o)
    prior = mind.rot(one, o, arm(one))
    earlier = mind.rot(two, o, arm(two))
    arc = recent - prior
    diff = (arc - (prior - earlier)).clip(-1, 1)
    r, tip, v = mind.relative(o)
    accel = v - mind.rot(one, o, one[..., 84:86])
    hand = o[..., 24:26]
    p = o[..., 15:17]
    rows = [
        recent,
        prior,
        earlier,
        arc,
        diff,
        accel,
        unit(recent),
        norm(recent),
        norm(prior),
        o[..., 91:92],
        one[..., 91:92],
        o[..., 89:90].clip(0, 7),
    ]
    for d in (tip - p, tip + (0.075 / dt) * arc - p, r - p, tip - hand):
        rows.extend(
            [
                d.clip(-6, 6),
                norm(d).clip(0, 6),
                np.exp(-2 * norm(d)),
                unit(d),
                (unit(d) * arc).sum(-1, keepdims=True),
            ]
        )
    return np.concatenate(rows, -1).astype("f")


def estimate(o):
    _, tip, v = mind.relative(o)
    gap = tip - o[..., 15:17]
    return np.concatenate([gap, gap + 0.1 * (v - o[..., 19:21])], -1)


def labels(o, valid):
    if len(o) % 2:
        raise ValueError("Expected paired views")
    other = o[np.arange(len(o)) ^ 1]
    # The two players see opposite attack axes. Three decisions later the
    # delayed blade vector must equal the partner's earlier observation.
    visible = o[:, 3:, 86:88] - o[:, 3:, 80:82]
    prior = -mind.rot(other[:, :-3], o[:, 3:], other[:, :-3, 24:26])
    err = np.linalg.norm(visible - prior, axis=-1)
    if (err[valid[:, 3:]] > 0.015).any():
        raise ValueError("Wrong opponent or observation clock")
    target = []
    for k in (0, 3):
        t = other[:, np.minimum(np.arange(o.shape[1]) + k, o.shape[1] - 1)]
        target.append(-mind.rot(t, o, t[..., 24:26] - t[..., 15:17]))
    offset = np.concatenate(target, -1) - estimate(o)
    extra = np.stack([other[:, :, 40], other[:, :, 26].clip(-1, 2)], -1)
    use = np.arange(o.shape[1])[None] + 3 < valid.sum(1, keepdims=True)
    return dict(offset=offset, partner=extra, later=use)


class Read(nn.Module):
    def __init__(self, inputs, width=144, hidden=96):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width, hidden=hidden)
        self.first = nn.Sequential(
            nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.memory = nn.GRU(width, hidden, batch_first=True)
        self.blade = nn.Sequential(nn.Linear(width + hidden, width), nn.SiLU(), nn.Linear(width, 6))
        self.head = nn.Sequential(nn.Linear(width + hidden + 6, width), nn.SiLU(), nn.Linear(width, 12))

    def forward(self, x, state=None):
        local = self.first(x)
        past, state = self.memory(local, state)
        both = torch.cat((local, past), -1)
        position = self.blade(both)
        contacts = self.head(torch.cat((both, position), -1))
        return torch.cat((contacts, position), -1), state


def objective(logits, d, i):
    def average(v, w):
        return (v * w).sum() / w.sum().clamp_min(1)

    def huber(a, b):
        return F.smooth_l1_loss(a, b, reduction="none", beta=0.15)

    state = F.cross_entropy(logits[..., :3].transpose(1, 2), d["owner"][i], reduction="none")
    timing = F.binary_cross_entropy_with_logits(logits[..., 3:12], d["aux"][i], reduction="none").mean(
        -1
    )
    valid = d["valid"][i]
    close = d["near"][i]
    changes = d["change"][i]
    loose = changes & (d["owner"][i] == 0)
    appearance = (1.0 + 0.7 * changes + 0.95 * loose + 0.40 * close) * valid
    motion = huber(logits[..., 12:16], d["offset"][i])
    match = F.binary_cross_entropy_with_logits(logits[..., 16], d["partner"][i, :, 0], reduction="none")
    height = huber(logits[..., 17], d["partner"][i, :, 1])
    nearby = valid * (0.18 + 0.82 * close)
    return (
        average(state + 0.24 * timing, appearance)
        + average(0.46 * motion[..., :2].mean(-1) + 0.21 * match + 0.14 * height, nearby)
        + 0.16 * average(motion[..., 2:].mean(-1), nearby * d["later"][i])
    )
