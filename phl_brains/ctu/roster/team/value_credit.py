from __future__ import annotations

import torch

import phl_brains.ctu.roster.team.value_actions as arms
import phl_brains.ctu.roster.team.value_outcomes as outcomes
import phl_brains.ctu.roster.team.value_pass as passes


@torch.inference_mode()
def compare(models, outlets, v):
    proposals = v["passes"]
    p = proposals.shape[1]
    a = arms.predict(models, v["view"], proposals, v["shots"])
    if p:
        metrics = passes.predict(outlets, v["state"], v["moves"])
        mean = metrics.mean(0)
        reserve = passes.score(metrics)
        diff = reserve[:, :, 1:] - reserve[:, :, :1]
        a["pass"] = mean[:, 1:]
        a["transfer"] = diff.mean(0) - 0.17 * diff.std(0, unbiased=False)
    return a


@torch.inference_mode()
def layer(z, v):
    n, p = v["passes"].shape[:2]
    s = v["shots"].shape[1]
    codes = arms.ids(p, s)
    forecast = z["expected"]
    reference = arms.rating(forecast)[:, :1]
    native, robust, variance = (z["native"], z["pair"], z["noise"])
    gate = torch.ones_like(native)
    gate[:, 0] = 0.0
    gate[:, 1:3] = forecast[:, 1:3, -1]
    intent = v["intent"]
    prior = torch.zeros_like(native)
    confidence = torch.zeros_like(native)
    success = torch.zeros_like(native)
    danger = torch.zeros_like(native)
    future = torch.zeros_like(native)
    transfer = torch.zeros_like(native)
    prior[:, 1:3] = torch.log((intent[:, 1:3] + 0.025) / (intent[:, :1] + 0.025)).clamp(-2.3, 2.3)
    confidence[:, 1:3] = gate[:, 1:3] - 0.6
    success[:, 1:3] = v["future"][:, 10:11] - 0.65
    danger[:, 1:3] = v["future"][:, 5:6]
    future[:, 1:3] = v["future"][:, 6:7] - 0.45
    if p:
        slots = slice(3, 3 + p)
        q = z["pass"]
        relative = torch.log((0.2 + v["passes"][:, :, -1] * 3.0) / 1.2).clamp(-1.5, 1.5)
        timing = torch.log((intent[:, 3:4] + 0.012) / 0.038).clamp(-1.4, 1.7)
        prior[:, slots] = 0.55 * relative + 0.45 * timing
        confidence[:, slots] = q[:, :, outcomes.METRICS.index("delivered")] - 0.49
        success[:, slots] = q[:, :, outcomes.METRICS.index("secure")] - 0.5
        danger[:, slots] = q[:, :, outcomes.METRICS.index("mistake")] - 0.16
        future[:, slots] = q[:, :, outcomes.METRICS.index("continued")] - 0.38
        transfer[:, slots] = z["transfer"]
    if s:
        slots = slice(3 + p, None)
        timing = torch.log((intent[:, 4:5] + 0.008) / 0.024).clamp(-1.4, 2.2)
        prior[:, slots] = timing
        q = v["shots"]
        confidence[:, slots] = q[:, :, 0] - 0.5
        success[:, slots] = forecast[:, slots, arms.LABELS.index("onNet")] - 0.14
        danger[:, slots] = q[:, :, 16] - 0.24
        future[:, slots] = forecast[:, slots, arms.LABELS.index("strong")] - 0.48
        transfer[:, slots] = (q[:, :, 19] - reference).clamp(-0.18, 0.18)
    other = torch.where(codes == 3, 0.35, torch.where(codes == 4, 0.14, 0.0))
    core = (1.0 - other) * (0.64 * native + 0.36 * robust) + other * transfer - 0.13 * variance
    core += gate * (0.0019 * prior + 0.01 * success - 0.009 * danger + 0.004 * future)
    features = torch.stack(
        [
            0.34 * native,
            0.34 * robust,
            0.24 * variance,
            0.19 * transfer,
            gate * 0.0025 * prior,
            gate * 0.005 * confidence,
            gate * 0.012 * success,
            gate * 0.013 * danger,
            gate * 0.006 * future,
            gate * 0.0035,
        ],
        -1,
    )
    return (core, features, codes)


def integrate(core, features, codes, coeff):
    return core + (features * coeff[codes][None]).sum(-1)
