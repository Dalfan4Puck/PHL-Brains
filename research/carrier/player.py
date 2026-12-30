"""A single-skater motor for the neural team player.

The network still receives every observation. Cradle Turn and Flow own the approach
and the carry. Learned outcomes of complete strokes control the release. Neither
component receives any of the house commands, physics contacts or tape values.
"""

from pathlib import Path

import numpy as np

from examples import handoff
from examples.release.skater import SHOT
from examples.drive import choose
from examples.finish import chance
from examples.pulse import player, release
from examples.release import moving
from phl_brains import CONTROLS, FIELDS
from research.teamplay import checked
from research.teamplay.exit import Exit


class Carrier(Exit):
    """Preserve contact through the catch, commit one complete swing when a lane opens."""

    def __init__(self):
        super().__init__(release="finish", lanes=True)
        self.offers = []

    def wants(self, x, old):
        # Only evaluate the shot networks in their physical range. No prescribed
        # blade angle, side of the body, loading angle, or direction of the shot.
        if not (
            x["time"] > 0
            and x["close_control"]
            and not x["fallen"]
            and x["goal.ahead"] > 0.5
            and x["puck.height"] < 0.27
            and x["stick.gap"] < 0.72
            and 1.5 < x["goal.distance"] < 23.5
            and player.aperture(x) > 4
        ):
            return -1.0, None
        o = np.array([x[k] for k in FIELDS], float)
        o[157:] = old[7], old[3], old[4]
        spin = np.array([30 * (old[0] * x["attack_ahead"] - old[1] * x["attack_right"])], "f")
        paths = choose.offer(o)[None]
        obs = o[None]
        p = moving.predict(release.inputs(obs.astype("f"), paths, spin), self.base.nets)
        order, quality = choose.top(p, obs, paths)
        motions = paths[:, order[0]]
        keeper = chance.sees(obs) if 0 < x["goalie.distance"] < 100 else None
        known = chance.layers(self.finish, obs, motions, spin)
        empty, full = chance.chance(self.finish.w, obs, known, keeper)
        # The estimates are correlated. Rank the same stroke on aim, power and
        # getting past this keeper, then ask whether the selected stroke is viable.
        target = 0.5 * (empty[0] + quality[0, :, 2])
        hard = quality[0, :, 4]
        value = full[0] + 0.22 * target + 0.11 * hard
        j = int(np.argmax(value))
        fire = bool((value[j] >= 0.16 and target[j] >= 0.22) or target[j] >= 0.42)
        self.offers.append(
            dict(
                t=round(x["time"] * 30),
                fired=fire,
                target=float(target[j]),
                finish=float(full[0, j]),
                distance=x["goal.distance"],
            )
        )
        return (1.0, motions[0, j]) if fire else (-2.0, None)


class Player:
    """Drop in for a one-skater side using the 152-field teamplay interface."""

    def __init__(self, network, feedback=None, stride=None):
        self.stride = stride
        self.feedback = feedback
        self.network = network
        self.motor = Carrier()
        self.mem = handoff.ZERO

    def reset(self):
        self.mem = handoff.ZERO
        self.motor.offers.clear()
        if self.network is not None:
            self.network.reset()
        if self.stride is not None:
            self.stride.reset()
        if self.feedback is not None:
            self.feedback.reset()

    def step(self, obs, roles):
        slots = np.flatnonzero(roles)
        if len(slots) != 1:
            raise ValueError("Carrier needs one skater on its side")
        slot = slots[0]
        cmd = checked(self.network.step(obs, roles), roles)
        cmd[slot] = self.single(obs[slot], cmd[slot])
        return checked(cmd, roles)

    def single(self, o, suggestion):
        x = dict(zip(FIELDS, map(float, np.r_[o, suggestion]), strict=True))
        result = self.motor.step(x, self.mem)
        self.mem = result.memory
        action = np.array([result.controls[k] for k in CONTROLS], dtype="f")
        if self.stride is not None:
            self.stride.step(o, action, SHOT in result.fired)
        if self.feedback is not None:
            self.mem = self.feedback.step(o, action, self.mem, result.fired)
        return action


def factory(weights, feedback=None, *, anticipate=True, stride=None):
    from .stride import Stride
    from .control import Feedback
    from research.brain import player as core

    make = core.factory(Path(weights), hide=True, heat=(0.3, 0.5, 0.5, 0.5))
    return lambda: Player(
        make(),
        Feedback(feedback, anticipate=anticipate) if feedback else None,
        Stride(stride) if stride else None,
    )
