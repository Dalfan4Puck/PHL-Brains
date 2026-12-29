from __future__ import annotations

import torch.nn as nn

N = 12

WEIGHTS = (0.5, 1.25, 1.65, 1.35, 0.85, 1.75, 1.32, 1.0, 0.68, 1.2, 0.17, 0.16)


class Options(nn.Module):
    def forward(self, x, c):
        context = self.frame(x)[:, None, None]
        local = self.moment(context + self.candidate(c))
        intent = self.sequence(local.flatten(-2))
        a = self.values(local + intent[:, :, None])
        likelihood = self.actor(intent).squeeze(-1)
        return (a[..., :N], a[..., N:], likelihood)


def centre(x):
    return x - x.mean(1, keepdim=True)


def utility(pred, weights=WEIGHTS, method="joint"):
    raw, edge, action = pred
    if method == "delta":
        estimate = centre(edge) * 0.12
    elif method == "soft":
        estimate = centre(raw.sigmoid())
    elif method == "joint":
        estimate = 0.4 * centre(raw.sigmoid()) + 0.6 * centre(edge) * 0.12
    else:
        raise ValueError("Unknown estimation head")
    return estimate @ estimate.new_tensor(weights) @ estimate.new_tensor([0.17, 0.34, 0.49])
