from __future__ import annotations

import torch
import torch.nn as nn

FIELDS = ("goals", "xGoal", "direct", "threat", "excess", "profit", "opportunity", "better", "against")

OBS = ("view", "current", "release")


class Chance(nn.Module):
    def forward(self, view, current, release):
        ice = self.field(torch.cat([view, current], 1))
        launch = self.flight(release)
        return self.mix(torch.cat([ice, launch, ice * launch], 1))


@torch.inference_mode()
def forecast(models, v):
    return torch.stack([m(*(v[k] for k in OBS)).sigmoid() for m in models]).mean(0)
