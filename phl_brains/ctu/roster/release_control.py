from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import phl_brains.ctu.roster.flight as flight
import phl_brains.ctu.roster.strike as strike
from phl_brains.ctu.roster.contact import physical
from phl_brains.ctu.roster.starts import estimate


@dataclass(frozen=True)
class Aim:
    pure: float = 0.5
    cost: float = 0.009
    wheel: float = 0.013
    uncertainty: float = 0.3
    max_yaw: float = 11.0
    roll: bool = True
    minimum: float = 0.008
    high: float = 0.0
    first_timer: bool = False


def predict(probs, c):
    value = lambda name: probs[..., flight.index(name)]
    extra = (
        0.27 * value("longGoal")
        + 0.19 * value("aimed")
        + 0.16 * value("score")
        + 0.13 * value("strike")
        + 0.17 * value("online").clamp(0.0, 1.0)
        + 0.08 * value("released")
    )
    return (
        c.pure * value("goal")
        + (1.0 - c.pure) * extra
        + c.high * (value("speed").clamp(10.0, 35.0) - 20.0) * 0.1 * value("strike")
    )


def select(probs, choices, c):
    """Member disagreement is measured on each change vs no change."""
    if probs.ndim != 3 or len(choices) != probs.shape[1] or choices.shape[1] != 3 or np.any(choices[0]):
        raise ValueError("Need a nominal swing and predicted alternatives")
    predicted = predict(probs, c)
    gain = predicted - predicted[:, :1]
    pitch, yaw, roll = choices.T
    dist = np.hypot(pitch / 3.0, yaw / 6.0)
    cost = c.cost * (0.66 * dist + 0.34 * dist * dist) + c.wheel * np.abs(roll)
    cost[1:] += c.minimum
    quality = gain.mean(0) - c.uncertainty * gain.std(0, unbiased=False) - torch.from_numpy(cost)
    if not torch.isfinite(quality).all():
        raise ValueError("Nonfinite launch predictions")
    best = int(quality.argmax())
    return (best, float(quality[best]))


class Shooter:
    def __getattr__(self, key):
        return getattr(self.skater, key)

    @torch.inference_mode()
    def decide(self):
        a = self.skater
        if a.queue:
            return a.decide()
        phi = a.angles
        initial = a.decide()
        d = a.decisions[-1]
        if d["request"] != "shoot" or d["eta"] > 4:
            return initial
        if d["eta"] < 1:
            raise ValueError("Invalid shot phase")
        x = a.hist[-1]
        if x[29] > 1.6 or np.linalg.norm(x[24:26]) * 2.0 > 4.95:
            return initial
        if phi is None:
            phi = estimate(x[12:14])
        inputs = strike.propose(a.last, self.options)
        hist = torch.from_numpy(np.stack(list(a.hist)[-7:]))
        features = flight.features(
            hist[None],
            torch.tensor(phi, dtype=torch.float32)[None],
            torch.from_numpy(inputs)[None],
            torch.tensor([d["eta"]]),
            a.forecasts,
        )
        probabilities = torch.stack([model(*features)[0] for model in self.nets])
        best, change = select(probabilities, self.options, self.aim)
        d.update(correction=self.options[best].tolist(), margin=round(change, 6), swing=best)
        if not best:
            return initial
        chosen = inputs[best, :4]
        a.angles = chosen[-1, 6:].copy()
        a.last = a.last.copy()
        a.last[:4, 8] = chosen[:, 5] / 4.0
        a.last[:4, 12] = (chosen[:, 6] - 40.0) / 35.0
        a.last[:4, 13] = chosen[:, 7] / 55.0
        result = physical(chosen, a.hand)
        a.queue.clear()
        a.queue.extend(result[1:])
        return result[0]
