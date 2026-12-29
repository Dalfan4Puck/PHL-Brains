from __future__ import annotations

import torch

import phl_brains.ctu.roster.blade_motion as blade_motion
import phl_brains.ctu.roster.fluency as fluency


def forecast(motion, h, phi, clock, u):
    n, k = u.shape[:2]
    if h.shape[:2] != (n, 13) or h.shape[2] < 57 or phi.shape != (n, 2) or (clock.shape != (n,)):
        raise ValueError("Missing command history")

    def same(x):
        return x[:, None].expand(-1, k, *x.shape[1:]).flatten(0, 1)

    features = blade_motion.inputs(same(h[:, -1, :43]), same(phi), u[:, :, :4].flatten(0, 1), same(clock))
    return motion(*features).reshape(n, k, 4, 6)[:, :, :, :3]


@torch.inference_mode()
def rate(models, h, phi, clock, u):
    if u.ndim != 4 or u.shape[2] < 4 or u.shape[3] != 8:
        raise ValueError("Missing action proposals")
    predictor, response = models[:2]
    h = h[:, :, :57]
    track = forecast(response, h, phi, clock, u)
    levels = u[:, :, :4, 5]
    if (
        levels.abs().max() > 4.0
        or not torch.equal(levels, levels.round())
        or (h[:, -1, 15].abs() > 1.0).any()
    ):
        raise ValueError("Unknown physical stick settings")
    step = fluency.increments(h, track)
    direct = predictor.energy(h, step, levels)
    neutral = predictor.energy(h, step, levels, True)
    if len(models) == 3:
        wheel = models[2].energy(h, step, levels)
        direct[:, :, 1] = wheel[:, :, 0]
        neutral[:, :, 1] = wheel[:, :, 1]
    cost = torch.cat([direct, neutral], -1)
    if not torch.isfinite(cost).all():
        raise ValueError("Invalid continuation likelihood")
    return cost


def preference(estimate, travel, wheel, unconditional):
    if estimate is None or estimate.ndim != 2 or estimate.shape[1] != 4:
        raise ValueError("Missing stroke prediction")
    raw = estimate[:, :2] - unconditional * estimate[:, 2:]
    rel = raw - raw[:1]
    return travel * rel[:, 0].clamp(-2.25, 2.25) + wheel * rel[:, 1].clamp(-5.0, 5.0)
