from __future__ import annotations

import torch


def select(plan, scale, prev=None, strength=0.0):
    z = (plan / scale).flatten(2)
    cost = torch.cdist(z, z, p=2).mean(-1)
    if prev is not None:
        length = prev.shape[1]
        near = (plan[:, :, :length] - prev[:, None]) / scale
        cost = cost + strength * torch.linalg.vector_norm(near.flatten(2), dim=2)
    return cost.argmin(1)


def choose(plan, mode):
    return plan.gather(1, mode[:, None, None, None].expand(-1, 1, plan.shape[2], plan.shape[3])).squeeze(1)
