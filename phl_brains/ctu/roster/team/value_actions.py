from __future__ import annotations

import torch
import torch.nn as nn

import phl_brains.ctu.roster.team.value_outcomes as outcome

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
    "separated",
    "strong",
    "towards",
    "direct",
    "onNet",
    "xg",
    "launchThreat",
    "raised",
    "edge",
    "bar",
    "post",
    "changed",
)

PAIR_SCALE = 0.065

PRICES = torch.tensor(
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

WIDTH = 25


def ids(a, b):
    return torch.tensor([0, 1, 2] + [3] * a + [4] * b, dtype=torch.long)


def rating(p):
    return p[..., :WIDTH] @ PRICES - 0.5 * outcome.WEIGHT["advance"]


def relative(value):
    return value - value[:, :1]


class Possession(nn.Module):
    """Each action sees the same carrier and a variable number of offers."""

    def forward(self, view, passes, shots):
        code = ids(passes.shape[1], shots.shape[1])
        state = self.state(view)
        controls = self.identity(code)[None].expand(len(view), -1, -1)
        placement = torch.cat(
            [torch.zeros_like(controls[:, :3]), self.outlet(passes), self.flight(shots)], 1
        )
        move = controls + placement
        common = state[:, None].expand_as(move)
        h = self.responses(torch.cat([common, move, common * move], -1))
        logits = self.events(h) + self.prior[code]
        conditional = logits.sigmoid() * self.valid[code]
        change = conditional[:, 1:3, -1:]
        active = change * conditional[:, 1:3] + (1.0 - change) * conditional[:, :1]
        mixed = torch.cat([conditional[:, :1], active, conditional[:, 3:]], 1)
        effective = torch.cat([mixed[:, :, :-1], conditional[:, :, -1:]], -1)
        gate = torch.cat(
            [torch.ones_like(change[:, :1]), change, torch.ones_like(conditional[:, 3:, -1:])], 1
        ).squeeze(-1)
        pair = gate * torch.tanh(relative(self.margin(h).squeeze(-1)))
        return (logits, effective, pair)


@torch.inference_mode()
def predict(models, view, passes, shots):
    """No action counts or alternative outcomes enter a candidate's value."""
    results = [m(view, passes, shots) for m in models]
    events = torch.stack([r[1] for r in results])
    robust = torch.stack([r[2] for r in results]) * PAIR_SCALE
    scores = rating(events)
    delta = scores - scores[:, :, :1]
    return dict(
        expected=events.mean(0),
        native=delta.mean(0),
        pair=robust.mean(0),
        noise=delta.std(0, unbiased=False),
        stable=robust.std(0, unbiased=False),
    )
