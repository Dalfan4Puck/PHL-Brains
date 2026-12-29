from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import phl_brains.ctu.roster.alternatives as offers
import phl_brains.ctu.roster.continuation as net
import phl_brains.ctu.roster.fluid_control as fluid_control


@dataclass(frozen=True)
class Preference:
    finish: float = 0.25
    motion: float = 0.2
    risk: float = 0.38
    effort: float = 0.012
    minimum: float = 0.018
    notch: float = 0.022
    range: str = "all"
    travel: float = 0.0
    shake: float = 0.012
    roll: float = 0.003
    stroke: float = 0.0
    twist: float = 0.0
    general: float = 0.0

    @property
    def prediction(self):
        return bool(self.stroke or self.twist)


PROFILES = {
    "follow": Preference(
        finish=0.25,
        motion=0.2,
        risk=0.38,
        effort=0.012,
        minimum=0.018,
        notch=0.022,
        range="all",
        travel=0.0,
        shake=0.012,
        roll=0.003,
        stroke=0.0,
        twist=0.0,
        general=0.0,
    ),
    "protect": Preference(
        finish=0.42,
        motion=0.08,
        risk=0.65,
        effort=0.012,
        minimum=0.027,
        notch=0.024,
        range="all",
        travel=0.0,
        shake=0.012,
        roll=0.003,
        stroke=0.0,
        twist=0.0,
        general=0.0,
    ),
    "stroke": Preference(
        finish=0.18,
        motion=0.37,
        risk=0.36,
        effort=0.014,
        minimum=0.014,
        notch=0.028,
        range="all",
        travel=0.0,
        shake=0.012,
        roll=0.003,
        stroke=0.0,
        twist=0.0,
        general=0.0,
    ),
    "contact": Preference(
        finish=0.28,
        motion=0.2,
        risk=0.32,
        effort=0.008,
        minimum=0.012,
        notch=0.02,
        range="adjust",
        travel=0.0,
        shake=0.012,
        roll=0.003,
        stroke=0.0,
        twist=0.0,
        general=0.0,
    ),
    "human": Preference(
        finish=0.3,
        motion=0.22,
        risk=0.3,
        effort=0.009,
        minimum=0.011,
        notch=0.021,
        range="human",
        travel=0.0,
        shake=0.012,
        roll=0.003,
        stroke=0.0,
        twist=0.0,
        general=0.0,
    ),
    "patient": Preference(
        finish=0.28,
        motion=0.18,
        risk=0.76,
        effort=0.018,
        minimum=0.043,
        notch=0.035,
        range="all",
        travel=0.0,
        shake=0.012,
        roll=0.003,
        stroke=0.0,
        twist=0.0,
        general=0.0,
    ),
    "confident": Preference(
        finish=0.33,
        motion=0.23,
        risk=0.19,
        effort=0.006,
        minimum=0.006,
        notch=0.012,
        range="all",
        travel=0.0,
        shake=0.012,
        roll=0.003,
        stroke=0.0,
        twist=0.0,
        general=0.0,
    ),
    "natural": Preference(
        finish=0.25,
        motion=0.29,
        risk=0.4,
        effort=0.012,
        minimum=0.014,
        notch=0.018,
        range="sameWheel",
        travel=0.0,
        shake=0.012,
        roll=0.003,
        stroke=0.0,
        twist=0.0,
        general=0.0,
    ),
    "read": Preference(
        finish=0.3,
        motion=0.24,
        risk=0.5,
        effort=0.018,
        minimum=0.02,
        notch=0.01,
        range="path",
        travel=0.0,
        shake=0.012,
        roll=0.003,
        stroke=0.0,
        twist=0.0,
        general=0.0,
    ),
    "connected": Preference(
        finish=0.23,
        motion=0.17,
        risk=0.35,
        effort=0.009,
        minimum=0.013,
        notch=0.013,
        range="all",
        travel=0.18,
        shake=0.012,
        roll=0.003,
        stroke=0.0,
        twist=0.0,
        general=0.0,
    ),
    "broad": Preference(
        finish=0.2,
        motion=0.25,
        risk=0.28,
        effort=0.009,
        minimum=0.009,
        notch=0.013,
        range="all",
        travel=0.33,
        shake=0.012,
        roll=0.003,
        stroke=0.0,
        twist=0.0,
        general=0.0,
    ),
    "guided": Preference(
        finish=0.26,
        motion=0.21,
        risk=0.28,
        effort=0.009,
        minimum=0.01,
        notch=0.014,
        range="human",
        travel=0.24,
        shake=0.012,
        roll=0.003,
        stroke=0.0,
        twist=0.0,
        general=0.0,
    ),
    "soft": Preference(
        finish=0.23,
        motion=0.17,
        risk=0.35,
        effort=0.009,
        minimum=0.013,
        notch=0.013,
        range="all",
        travel=0.18,
        shake=0.033,
        roll=0.007,
        stroke=0.0,
        twist=0.0,
        general=0.0,
    ),
    "steady": Preference(
        finish=0.23,
        motion=0.17,
        risk=0.35,
        effort=0.009,
        minimum=0.013,
        notch=0.021,
        range="all",
        travel=0.18,
        shake=0.041,
        roll=0.009,
        stroke=0.0,
        twist=0.0,
        general=0.0,
    ),
    "fluid": Preference(
        finish=0.23,
        motion=0.17,
        risk=0.35,
        effort=0.009,
        minimum=0.013,
        notch=0.013,
        range="all",
        travel=0.18,
        shake=0.012,
        roll=0.003,
        stroke=0.024,
        twist=0.007,
        general=0.0,
    ),
    "timed": Preference(
        finish=0.23,
        motion=0.17,
        risk=0.35,
        effort=0.009,
        minimum=0.013,
        notch=0.013,
        range="all",
        travel=0.18,
        shake=0.012,
        roll=0.003,
        stroke=0.037,
        twist=0.009,
        general=0.85,
    ),
    "grace": Preference(
        finish=0.23,
        motion=0.17,
        risk=0.35,
        effort=0.009,
        minimum=0.013,
        notch=0.013,
        range="all",
        travel=0.18,
        shake=0.012,
        roll=0.003,
        stroke=0.042,
        twist=0.009,
        general=0.0,
    ),
    "flux": Preference(
        finish=0.23,
        motion=0.17,
        risk=0.35,
        effort=0.009,
        minimum=0.013,
        notch=0.013,
        range="all",
        travel=0.18,
        shake=0.012,
        roll=0.003,
        stroke=0.025,
        twist=0.005,
        general=0.5,
    ),
    "wrist": Preference(
        finish=0.23,
        motion=0.17,
        risk=0.35,
        effort=0.009,
        minimum=0.013,
        notch=0.013,
        range="all",
        travel=0.18,
        shake=0.012,
        roll=0.003,
        stroke=0.0,
        twist=0.009,
        general=0.0,
    ),
    "pathway": Preference(
        finish=0.23,
        motion=0.17,
        risk=0.35,
        effort=0.009,
        minimum=0.013,
        notch=0.013,
        range="all",
        travel=0.18,
        shake=0.012,
        roll=0.003,
        stroke=0.026,
        twist=0.0,
        general=0.0,
    ),
    "finesse": Preference(
        finish=0.2,
        motion=0.25,
        risk=0.28,
        effort=0.009,
        minimum=0.009,
        notch=0.013,
        range="all",
        travel=0.33,
        shake=0.012,
        roll=0.003,
        stroke=0.028,
        twist=0.008,
        general=0.33,
    ),
    "unbroken": Preference(
        finish=0.23,
        motion=0.17,
        risk=0.35,
        effort=0.009,
        minimum=0.013,
        notch=0.013,
        range="all",
        travel=0.18,
        shake=0.019,
        roll=0.003,
        stroke=0.014,
        twist=0.004,
        general=0.0,
    ),
    "naturalRoll": Preference(
        finish=0.23,
        motion=0.17,
        risk=0.35,
        effort=0.009,
        minimum=0.013,
        notch=0.006,
        range="all",
        travel=0.18,
        shake=0.012,
        roll=0.003,
        stroke=0.028,
        twist=0.018,
        general=0.3,
    ),
    "unchanged": Preference(
        finish=0.25,
        motion=0.2,
        risk=0.38,
        effort=0.012,
        minimum=10.0,
        notch=0.022,
        range="all",
        travel=0.0,
        shake=0.012,
        roll=0.003,
        stroke=0.0,
        twist=0.0,
        general=0.0,
    ),
}


def value(y, c=PROFILES["follow"]):
    """A hard shot can be useful even when control ends on the shot."""
    v = lambda name: y[..., net.at(name)]
    hold = (
        0.34 * v("possession")
        + 0.27 * v("control")
        + 0.16 * v("supported")
        + 0.12 * v("pace")
        + 0.11 * (v("advance") / 5.0).clamp(-0.2, 1.0)
    )
    hand = (
        0.26 * v("crossing")
        + 0.15 * v("turn")
        + 0.12 * v("back")
        + 0.09 * v("fore")
        + 0.19 * (v("outside") + v("inside"))
        + 0.11 * v("wide")
        + 0.08 * v("both")
    )
    estimated = (1 - c.finish - c.motion) * hold + c.finish * v("finish") + c.motion * hand
    if c.travel:
        coupled = 0.57 * v("guided") + 0.43 * v("carriedWidth")
        estimated = (1.0 - c.travel) * estimated + c.travel * coupled
    return (
        estimated
        + 0.3 * v("shot")
        + 0.04 * v("release")
        - 0.075 * v("board")
        - 0.12 * v("goalFrame")
        - 0.05 * v("stopped")
        - c.shake * v("shaking").clamp(0.0, 4.0)
        - c.roll * v("wheel").clamp(0.0, 9.0)
    )


def select(y, u, c, estimated=None, exposure=None):
    """Charge for disagreement on *changes*, not disagreement on a start."""
    if (
        u.shape != (len(offers.NAMES), 12, 8)
        or y.ndim != 3
        or y.shape[1] != len(u)
        or (y.shape[2] != len(net.FIELDS))
        or (len(y) < 1)
    ):
        raise ValueError("Mismatch between proposed actions and forecasts")
    score = value(y, c)
    relative = score - score[:, :1]
    delta = u[:, :4, 5:] - u[:1, :4, 5:]
    wheel = np.abs(delta[:, :, 0]).mean(1)
    load = np.linalg.norm(delta[:, :, 1:] / np.array([4.0, 7.0], "f"), axis=2)
    movement = 0.66 * load.mean(1) + 0.34 * (load * load).mean(1)
    change = c.effort * movement + c.notch * wheel
    change[1:] += c.minimum
    ids = np.arange(len(u))
    if c.range == "human":
        change[9:] += 100.0
    elif c.range == "adjust":
        change[1:9] += 100.0
    elif c.range == "sameWheel":
        change[wheel > 0] += 100.0
    elif c.range == "path":
        change[(ids > 0) & ((ids < 4) | (ids >= 9))] += 100.0
    elif c.range != "all":
        raise ValueError("Unknown set of available alternatives")
    duplicate = np.max(np.abs(delta), axis=(1, 2)) < 0.05
    change[duplicate & (ids > 0)] += 100.0
    result = relative.mean(0) - c.risk * relative.std(0, unbiased=False) - torch.from_numpy(change)
    if c.prediction:
        extra = fluid_control.preference(estimated, c.stroke, c.twist, c.general)
        if extra.shape != result.shape:
            raise ValueError("Wrong number of hand alternatives")
        result = result - extra
    if exposure is not None:
        if exposure.shape != result.shape:
            raise ValueError("Expected one risk per alternative")
        result = result - (exposure - exposure[:1])
    if not torch.isfinite(result).all():
        raise ValueError("Invalid forecast")
    j = int(result.argmax())
    return (j, float(result[j]))


class Player:
    def __getattr__(self, k):
        return getattr(self.player, k)

    @torch.inference_mode()
    def decide(self):
        a = self.body
        if a.queue:
            return self.player.decide()
        issued, bundle = offers.observe_plan(self.player, self.gestures)
        if bundle is None:
            return issued
        h, phi, u, info = (
            torch.from_numpy(v[None]) for v in (bundle.history, bundle.phi, bundle.movement, bundle.intent)
        )
        estimates = None
        if self.inference is not None or self.stroke:
            clock = torch.as_tensor([int(a.decisions[-1]["tick"]) % 3])
            if self.inference is not None:
                estimates = self.inference(h, phi, u, info, clock)
        if estimates is None:
            features, forecast = net.features(h, phi, u, info, a.forecasts, return_predictions=True)
            y = torch.stack([model(*features)[0] for model in self.models])
            scored = fluid_control.rate(self.stroke, h, phi, clock, u)[0] if self.stroke else None
        else:
            y, scored, forecast = estimates
        risk = self.exposure(forecast[:, 0]) if self.exposure is not None else None
        best, gain = select(y, bundle.movement, self.preference, scored, risk)
        if risk is not None:
            a.decisions[-1]["riskChange"] = round(float(risk[best] - risk[0]), 6)
        if self.stroke:
            gap = (scored[best] - scored[0]).tolist()
            a.decisions[-1]["strokeDiff"] = [round(d, 5) for d in gap]
        a.decisions[-1].update(continuation=offers.NAMES[best], benefit=round(gain, 6))
        if not best:
            return issued
        return offers.replace(a, bundle.movement[best])
