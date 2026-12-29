from __future__ import annotations

import torch
import torch.nn as nn

import phl_brains.ctu.roster.team.value_mixed as mixed
import phl_brains.ctu.roster.team.value_outcomes as outcomes

C = 20

D = 19

LABELS = (
    "scored",
    "gaveGoal",
    "xGoal",
    "xAgainst",
    "shot",
    "gaveShot",
    "threat",
    "exposure",
    "futureGoal",
    "futureRisk",
    "futureShot",
    "futureAgainst",
    "late",
    "lost",
    "advance",
    "entry",
    "breakaway",
    "jam",
    "mistake",
    "delivered",
    "secure",
    "continued",
    "stolen",
    "retaken",
    "touch",
    "retained",
    "nextPlay",
    "chain",
    "counter",
    "gained",
)

POINTS = torch.tensor(
    [
        0.41999998688697815,
        -0.41999998688697815,
        0.5799999833106995,
        -0.5799999833106995,
        0.01600000075995922,
        -0.01600000075995922,
        0.014000000432133675,
        -0.014000000432133675,
        0.7799999713897705,
        -0.7799999713897705,
        0.03099999949336052,
        -0.03099999949336052,
        0.020999999716877937,
        -0.02500000037252903,
        0.041999999433755875,
        0.014000000432133675,
        -0.04500000178813934,
        -0.017999999225139618,
        -0.012000000104308128,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    dtype=torch.float32,
)

R = 25


def utility(y):
    return y[..., : len(POINTS)] @ POINTS - 0.5 * outcomes.WEIGHT["advance"]


def diff(x):
    return x[:, 1:] - x[:, :1]


def activation(high):
    return torch.cat([torch.zeros_like(high[:, :1], dtype=torch.long), high.long() + 1], 1)


class Receiver(nn.Module):
    def forward(self, carrier, candidates, high):
        codes = activation(high)
        state = self.station(carrier)
        wrist = self.motion(candidates[:, :, : self.words])
        options = self.kind(codes) + torch.cat([torch.zeros_like(state[:, None]), wrist], 1)
        repeated = state[:, None].expand_as(options)
        read = self.common(torch.cat([options, repeated, options * repeated], 2))
        logits = self.events(read) + self.base[codes]
        raw = logits.sigmoid() * self.support[codes]
        delivered = raw[:, :, D]
        caught = delivered * raw[:, :, C]
        retained = caught * raw[:, :, R]
        extra = torch.stack(
            [
                retained,
                delivered * raw[:, :, R + 1],
                retained + (delivered - retained) * raw[:, :, R + 2],
                delivered * raw[:, :, R + 3],
                delivered * raw[:, :, R + 4],
            ],
            2,
        )
        prob = torch.cat([raw[:, :, :C], caught[:, :, None], raw[:, :, C + 1 : R], extra], 2)
        margin = torch.tanh(diff(self.robust(read).squeeze(-1)))
        return (logits, prob, margin)


@torch.inference_mode()
def predict(models, carrier, moves, high):
    outputs = [m(carrier, moves, high) for m in models]
    p = torch.stack([r[1] for r in outputs])
    robust = torch.stack([r[2] for r in outputs]) * 0.065
    branch = utility(p)
    delta = branch[:, :, 1:] - branch[:, :, :1]
    mean = p.mean(0)[:, 1:]
    expected = mean[:, :, R + 2]
    projected = moves[:, :, mixed.BASE :]
    danger = projected[:, :, 6] / 8.0 + 0.035 * projected[:, :, 7] / 3.0
    gain = projected[:, :, 0] / 9.0 + 0.035 * projected[:, :, 1] / 3.0
    loss = mean[:, :, LABELS.index("mistake")] + mean[:, :, R + 3]
    after = (expected * gain - loss * danger).clamp(-0.13, 0.13)
    belief = 0.52 * delta.mean(0) + 0.3 * robust.mean(0) + 0.18 * after
    risk = delta.std(0, unbiased=False)
    retain = mean[:, :, R] + 0.6 * (expected - mean[:, :, R])
    quality = 0.023 * (retain - 0.26) + 0.01 * (mean[:, :, C] - 0.45) - 0.013 * (loss - 0.16)
    return dict(
        probability=mean,
        paired=delta.mean(0),
        robust=robust.mean(0),
        raw=belief,
        uncertainty=risk,
        continuation=quality,
        route=after,
        value=belief - 0.13 * risk + quality,
    )
