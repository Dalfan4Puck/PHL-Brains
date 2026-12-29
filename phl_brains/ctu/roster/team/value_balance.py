from __future__ import annotations

import numpy as np
import torch

import phl_brains.ctu.roster.team.tactics as tactics
import phl_brains.ctu.roster.team.value_playmaker as maker

PREFERENCES = {"support": (0.68, 1.0), "outlet": (0.5, 1.35), "drive": (1.05, 0.48)}


def prices(models, batch, launch, frame, scene, i, shots, age):
    """A shot opportunity exists only for an actually offered trajectory."""
    from . import value_chance as chance
    from . import value_repeat as repeat

    if not shots:
        return []
    moves = repeat.flights(frame, scene, i, shots, launch, age)
    v = {k: batch[k].expand(len(moves), -1) for k in ("view", "current")}
    v["release"] = torch.from_numpy(moves)
    forecasts = chance.forecast(models, v)
    return [dict(zip(chance.FIELDS, row)) for row in forecasts.tolist()]


def opportunity(d, quality, budget, style):
    """Reduce the deferred objective when losing a valuable immediate chance.

    All credits remain continuous. There is no range test, mandatory
    release, fixed lane or decision quota. A disabled shot carries no cost.
    """
    if len(d.details["shots"]) != len(quality):
        raise ValueError("Mismatched release menu")
    if not quality or (style is not None and style.get("shoot", 1.0) == 0.0):
        return (0.0, 1.0)
    k = d.details["indices"]["shoot"]
    shot = d.details["shots"][k]
    p = quality[k]
    predicted = 0.51 * p["opportunity"] + 0.25 * p["excess"] + 0.24 * p["profit"]
    immediate = shot.get("calibratedXG", shot["xg"])
    cost = 0.62 * predicted + 0.22 * immediate + 0.16 * shot["nativeGoal"]
    return (cost, (budget / (budget + cost)) ** 1.15)


def revise(d, batch, z, quality, budget, profile, style):
    cost, discount = opportunity(d, quality, budget, style)
    movement, support = PREFERENCES[profile] if isinstance(profile, str) else profile
    terms = (movement * discount, support * discount)
    result = maker.revise(d, batch, z, terms, style)
    launches = [
        dict(r, opportunity=p["opportunity"], positiveMargin=p["profit"], scoringForecast=p["goals"])
        for r, p in zip(result.details["shots"], quality)
    ]
    details = dict(
        result.details,
        shots=launches,
        shotCost=cost,
        continuationWeight=discount,
        profile=profile if isinstance(profile, str) else list(profile),
    )
    return tactics.Decision(result.action, result.index, result.values, result.probs, details)


class Reader:
    """Accept ordinary, playmaking and opportunity-aware tactical packets."""

    @torch.inference_mode()
    def forecast(self, frame, y, i, menu, shots=(), age=None):
        from . import value_creator as creator

        if age is None:
            age = frame.f[0] % 3
        decision = self.base.choose(frame, y, i, menu, shots, None, age)
        scene = np.asarray(y["s"], "f")
        batch = maker.augment(self.policy, frame, scene, int(i), menu, decision, age, self.teachers)
        z = creator.estimate(self.models, batch)
        quality = prices(self.pricing, batch, self.policy.launch, frame, scene, int(i), shots, age)
        return (decision, batch, z, quality)

    @torch.inference_mode()
    def choose(self, frame, y, i, menu, shots=(), style=None, age=None):
        if not self.active:
            return self.base.choose(frame, y, i, menu, shots, style, age)
        packet = self.forecast(frame, y, i, menu, shots, age)
        return revise(*packet, self.budget, self.profile, style)
