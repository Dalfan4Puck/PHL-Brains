from __future__ import annotations

import torch
import torch.nn as nn

import phl_brains.ctu.roster.team.value_outcomes as labels

WEIGHTS = torch.tensor(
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


def score(y):
    return y @ WEIGHTS - 0.5 * labels.WEIGHT["advance"]


class Outlets(nn.Module):
    def forward(self, state, moves):
        x = self.scene(state)
        y = self.release(moves)
        z = torch.cat([x[:, None].expand(-1, moves.shape[1], -1), y], 2)
        return torch.cat([self.carry(x)[:, None], self.pass_(z)], 1)

    def probabilities(self, logits):
        support = torch.cat(
            [self.predict[:, :1], self.predict[:, 1:].expand(-1, logits.shape[1] - 1, -1)], 1
        )
        return logits.sigmoid() * support


def decide(y, risk=0.17, threshold=0.0):
    """Use paired advantage, with an optional charge for ensemble disagreement."""
    predicted = score(y)
    diff = predicted[:, :, 1:] - predicted[:, :, :1]
    merit = diff.mean(0) - risk * diff.std(0, unbiased=False)
    peak, idx = merit.max(1)
    return (torch.where(peak > threshold, idx + 1, 0).numpy(), merit)


@torch.no_grad()
def predict(models, state, moves):
    return torch.stack([model.probabilities(model(state, moves)) for model in models])
