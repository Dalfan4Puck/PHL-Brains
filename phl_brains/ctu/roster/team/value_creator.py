from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import phl_brains.ctu.roster.team.value_after as after
import phl_brains.ctu.roster.team.value_repeat as repeat

ADVANCE = {
    "early": 0.008,
    "lost": -0.018,
    "progress": 0.02,
    "move": 0.016,
    "turn": 0.052,
    "exit": 0.017,
    "held": 0.008,
    "chance": 0.022,
    "threat": 0.027,
    "score": 0.042,
    "danger": -0.038,
}

FIELDS = (
    "secure",
    "kept",
    "early",
    "lost",
    "progress",
    "move",
    "turn",
    "exit",
    "held",
    "chance",
    "threat",
    "score",
    "mateChance",
    "mateThreat",
    "mateScore",
    "mateGain",
    "danger",
    "newShot",
    "newThreat",
    "newPass",
    "handoff",
    "shotOffer",
    "qualityOffer",
    "different",
)

INPUT = ("view", "current", "moves", "paths", "operation")

PROFILES = {"support": (1.0, 1.0), "outlet": (0.5, 1.35), "drive": (1.3, 0.45)}

SCALE = 0.046

SUPPORT = {
    "mateChance": 0.155,
    "mateThreat": 0.086,
    "mateScore": 0.105,
    "mateGain": 0.025,
    "newShot": 0.044,
    "newThreat": 0.042,
    "shotOffer": 0.032,
    "qualityOffer": 0.06,
}


def weights():
    return torch.tensor(
        [[mapping.get(k, 0.0) for k in FIELDS] for mapping in (ADVANCE, SUPPORT)], dtype=torch.float32
    ).T


def relative(value):
    return value - value[:, :1]


class Creator(nn.Module):
    def forward(self, view, current, moves, paths, operation):
        context = self.state(torch.cat([view, current], 1))
        branch = self.key(operation)
        active = operation == 3
        shoot = operation == 4
        features = torch.cat([moves[active], paths[active].flatten(1)], 1)
        delta = torch.zeros_like(branch)
        delta[active] = self.transfer(features)
        delta[shoot] = self.shot(moves[shoot][:, : repeat.SHOT])
        branch = branch + delta
        common = context[:, None].expand_as(branch)
        h = self.merger(torch.cat([common, branch, common * branch], 2))
        logits = self.head(h) + self.prior[operation]
        result = logits.sigmoid() * self.available[operation]
        keep = result[:, :, 0] * result[:, :, after.DELAY]
        result = torch.cat([result[:, :, :1], keep[:, :, None], result[:, :, 2:]], 2)
        change = result[:, :, -1:]
        effort = ((operation == 1) | (operation == 2))[:, :, None]
        gate = torch.where(effort, change, 1.0)
        response = result * gate + result[:, :1] * (1.0 - gate)
        response = torch.cat([response[:, :, :-1], change], 2)
        pair = gate * torch.tanh(relative(self.residual(h)))
        return (logits, response, pair)


@torch.inference_mode()
def estimate(models, v):
    outputs = [m(*(v[k] for k in INPUT)) for m in models]
    probability = torch.stack([p[1] for p in outputs])
    robust = torch.stack([p[2] for p in outputs]) * SCALE
    raw = probability @ weights()
    benefit = raw - raw[:, :, :1]
    mean = probability.mean(0)
    return dict(
        probability=mean, value=benefit.mean(0), pair=robust.mean(0), spread=benefit.std(0, unbiased=False)
    )


def disposition(z, v):
    """Expected quality when the proposed recipient really does get control."""
    p = z["probability"]
    catch = p[:, :, 0]
    kept = p[:, :, after.DELAY]
    forecast = v["paths"]
    received, stolen = (forecast[:, :, 1], forecast[:, :, 2])
    risk = p[:, :, FIELDS.index("lost")]
    benefit = (
        0.116 * received[:, :, 0]
        + 0.062 * received[:, :, 2]
        + 0.092 * received[:, :, 3]
        + 0.023 * received[:, :, 6]
    ) * (0.44 * catch + 0.56 * kept)
    counter = (0.105 * stolen[:, :, 0] + 0.052 * stolen[:, :, 2] + 0.09 * stolen[:, :, 3]) * risk
    return (benefit - counter) * (v["operation"] == 3)


def bonus(z, v, profile):
    if isinstance(profile, str):
        profile = PROFILES[profile]
    if len(profile) != 2 or not np.isfinite(profile).all() or min(profile) < 0:
        raise ValueError("Expected nonnegative movement and teammate preferences")
    base = 0.71 * z["value"] + 0.29 * z["pair"] - 0.16 * z["spread"]
    move = base[:, :, 0]
    support = 0.74 * base[:, :, 1] + 0.26 * disposition(z, v)
    correction = profile[0] * move + profile[1] * support
    return torch.where(v["operation"] == 4, 0.0, correction)


def tensors(view, moves, op, root, paths):
    return dict(
        view=torch.from_numpy(view[None]),
        current=torch.from_numpy(root[None]),
        moves=torch.from_numpy(moves[None]),
        paths=torch.from_numpy(paths[None]),
        operation=torch.from_numpy(op[None]),
    )
