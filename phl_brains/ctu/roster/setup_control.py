from __future__ import annotations

from dataclasses import dataclass

import torch

import phl_brains.ctu.roster.setup_net as model
import phl_brains.ctu.roster.setup_probe as setup_probe


@dataclass(frozen=True)
class Preference:
    advantage: float = 1.0
    early: float = 0.12
    ready: float = 0.08
    safety: float = 0.22
    cost: float = 0.14
    margin: float = 0.055
    risk: float = 0.42
    caution: float = 0.28
    continuation: float = 0.63


PROFILES = {
    "value": Preference(
        advantage=1.0,
        early=0.0,
        ready=0.0,
        safety=0.18,
        cost=0.05,
        margin=0.003,
        risk=0.36,
        caution=0.18,
        continuation=0.63,
    ),
    "alert": Preference(
        advantage=1.0,
        early=0.09,
        ready=0.1,
        safety=0.25,
        cost=0.11,
        margin=0.043,
        risk=0.55,
        caution=0.23,
        continuation=0.63,
    ),
    "ready": Preference(
        advantage=1.0,
        early=0.12,
        ready=0.08,
        safety=0.22,
        cost=0.14,
        margin=0.055,
        risk=0.42,
        caution=0.28,
        continuation=0.63,
    ),
    "early": Preference(
        advantage=0.66,
        early=0.18,
        ready=0.08,
        safety=0.22,
        cost=0.18,
        margin=0.065,
        risk=0.46,
        caution=0.24,
        continuation=0.63,
    ),
    "sensor": Preference(
        advantage=0.0,
        early=0.19,
        ready=0.11,
        safety=0.0,
        cost=0.0,
        margin=0.089,
        risk=0.0,
        caution=0.0,
        continuation=0.63,
    ),
    "preserve": Preference(
        advantage=0.76,
        early=0.15,
        ready=0.18,
        safety=0.17,
        cost=0.06,
        margin=0.04,
        risk=0.27,
        caution=0.1,
        continuation=0.63,
    ),
    "select": Preference(
        advantage=0.9,
        early=0.07,
        ready=0.09,
        safety=0.25,
        cost=0.15,
        margin=0.066,
        risk=0.33,
        caution=0.42,
        continuation=0.63,
    ),
    "setup": Preference(
        advantage=0.7,
        early=0.2,
        ready=0.18,
        safety=0.22,
        cost=0.08,
        margin=0.06,
        risk=0.42,
        caution=0.14,
        continuation=0.63,
    ),
    "calm": Preference(
        advantage=1.0,
        early=0.21,
        ready=0.09,
        safety=0.21,
        cost=0.05,
        margin=0.05,
        risk=0.56,
        caution=0.36,
        continuation=0.63,
    ),
    "certain": Preference(
        advantage=1.0,
        early=0.075,
        ready=0.06,
        safety=0.3,
        cost=0.1,
        margin=0.036,
        risk=0.45,
        caution=0.33,
        continuation=0.63,
    ),
}


def value(y):
    q = lambda k: y[..., model.ix(k)]
    return (
        0.41 * q("hard")
        + 0.08 * q("fromEight")
        + 0.18 * q("away")
        - 0.14 * q("lowCentre")
        + 0.17 * q("aimed")
        + 0.09 * q("earlyAim")
        + 0.035 * q("release")
        + 0.025 * q("swing")
        + 0.05 * q("held")
        + 0.08 * q("support")
        + 0.055 * q("firstControl")
        + 0.04 * q("pace")
        - 0.1 * q("wall")
        - 0.17 * q("post")
        - 0.1 * q("stopped")
    )


def decide(y, benefit, risk, c):
    """Evaluate the two proposed gestures under both future controllers."""
    if y.ndim != 4 or y.shape[1:] != (2, 2, model.N) or len(y) == 0 or (not torch.isfinite(y).all()):
        raise ValueError("Invalid setup estimates")
    p = 1.0 - c.continuation
    s = p * y[:, :, 0] + c.continuation * y[:, :, 1]
    v = value(s)
    gain = v[:, 0] - v[:, 1]
    shortly = s[:, 0, model.ix("early")]
    ready = s[:, 0, model.ix("aimed")]
    difference = c.advantage * gain + c.early * shortly + c.ready * ready
    delta = (
        difference.mean()
        - c.caution * difference.std(unbiased=False)
        - c.cost * max(0.0, benefit)
        - c.safety * max(0.0, -risk)
        - c.risk * gain.std(unbiased=False)
    )
    return (
        float(delta) > c.margin,
        dict(
            preparation=round(float(delta), 6),
            windupChance=round(float(shortly.mean()), 6),
            setupAim=round(float(ready.mean()), 6),
            setupDifference=round(float(gain.mean()), 6),
        ),
    )


def choose(actor, nets, profile):
    base = setup_probe.layer(actor)
    if base is None or not nets:
        raise ValueError("Missing setup or carry sensor")
    probe = setup_probe.Probe(base)
    cmd, entry = probe.observe(actor)
    if entry is None:
        return cmd
    d = base.body.decisions[-1]
    y = model.predict(nets, entry)
    protect, record = decide(y, d["benefit"], d.get("riskChange", 0.0), PROFILES[profile])
    d.update(record)
    d["protectedSetup"] = protect
    if protect:
        d["avoidedCorrection"] = d["continuation"]
        d["continuation"] = "actor"
        return probe.restore()
    return cmd
