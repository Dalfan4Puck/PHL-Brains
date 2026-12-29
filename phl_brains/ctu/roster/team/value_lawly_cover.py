from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import phl_brains.ctu.roster.team.guard as guard
import phl_brains.ctu.roster.team.train_guard as train_guard
import phl_brains.ctu.roster.team.value_lawly_reflex as reflex

LABELS = (
    "up",
    "down",
    "down-left",
    "down-right",
    "wide",
    "step-left",
    "step-right",
    "dash-left",
    "dash-right",
    "up-left",
    "up-right",
    "low-left",
    "low-right",
    "incumbent",
)

N = 14

REF = 13

REVERSE = (0, 1, 3, 2, 4, 6, 5, 8, 7, 10, 9, 12, 11, 13)

UNCERTAINTY = 0.7


def initial(frame, k):
    return guard.observe(frame.f, frame.b[k], frame.aim[k])


def support(f, b):
    """Only the low free-flight range measured in the synthetic trials."""
    s = b[0]
    depth = reflex.NET + s * f[6]
    speed = np.hypot(f[7], f[9])
    if not (
        3.24 <= depth <= 6.4
        and 3.49 <= speed <= 14.92
        and ((f[6] - b[6]) * s >= 1.37)
        and (abs(f[4]) <= 4.7)
        and (0.025 <= f[5] <= 0.24)
        and (abs(f[8]) <= 1.5)
        and (-s * f[9] > 0.01)
    ):
        return False
    duration = depth / (-s * f[9])
    return bool(duration <= 1.51 and abs(f[4] + f[7] * duration) <= 1.5)


@torch.no_grad()
def prior(incumbent, features):
    y = train_guard.forecast(incumbent, features)
    low = y[:, :REF].argmin(1, keepdim=True)
    static = y[:, : 2 * REF].reshape(-1, 2, REF)
    base = static.gather(2, low[:, None, :].expand(-1, 2, 1))
    return torch.cat((static, base), -1)


def reverse(p):
    return p[:, :, REVERSE]


def logits(prob):
    return torch.logit(prob.clamp(0.003, 0.997))


class Solution(nn.Module):
    def forward(self, x, p):
        anchor = logits(p)
        feat = torch.cat([x, anchor.flatten(1) * 0.25], 1)
        return self.score(feat).reshape(-1, 2, N) + 0.47 * anchor


@torch.inference_mode()
def estimate(models, x, p):
    both = torch.cat((x, train_guard.mirror(x)))
    base = torch.cat((p, reverse(p)))
    readings = []
    for m in models:
        direct, flip = m(both, base).sigmoid().chunk(2)
        readings.append(0.5 * (direct + reverse(flip)))
    return torch.stack(readings)


def advantage(predictions):
    """Conservative reduction in risk for each candidate vs staying put."""
    if predictions.ndim != 4 or tuple(predictions.shape[-2:]) != (2, N):
        raise ValueError("Expected an ensemble of goal/contact predictions")
    p = predictions[:, :, 0]
    gain = p[:, :, REF:] - p
    return gain.mean(0) - gain.std(0, unbiased=False) * UNCERTAINTY


def select(values, margin):
    potential, choice = values[:, :REF].max(1)
    return torch.where(potential > margin, choice, REF)


class Reader:
    @torch.inference_mode()
    def propose(self, frame, k, incumbent):
        if not support(frame.f, frame.b[k]):
            return None
        x = torch.from_numpy(initial(frame, k))[None]
        p = prior(incumbent, x)
        predictions = estimate(self.models, x, p)
        scores = advantage(predictions)
        picked = int(select(scores, self.threshold)[0])
        return dict(
            action=picked,
            name=LABELS[picked],
            merit=float(scores[0, picked]),
            risk=predictions[:, 0, 0].mean(0).numpy(),
            uncertainty=predictions[:, 0, 0].std(0, unbiased=False).numpy(),
            original=bool(picked == REF),
        )
