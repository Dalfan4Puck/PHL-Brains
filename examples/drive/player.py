"""Practice against Gather with one editable skating coach and a learned release."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import math
import numpy as np

from examples import handoff
from examples.pulse import player
from examples.craft import REACH, CONTACT, ROOT as CRAFT
from examples.craft.contact import Assisted
from examples.craft.forward import bound, carrying
from examples.release.skater import AXES, CARRY, SHOT, EMPTY
from phl_brains import CONTROLS
from phl_brains.ctu import cli, series
from phl_brains.runtime import Result
from . import weights, ROOT, MODELS
from .choose import selection
from .load import Draw


def preparing(x, drill=False):
    angle = player.aperture(x)
    room = x["goal.distance"] < 28 and angle > 4 and x["goal.ahead"] > 0
    return room and (drill or (x["goal.distance"] < 24 and angle >= 5 and x["threat"] > 1.65))


class Drive:
    name = "Drive"

    def __init__(self, coach, *, drill=False):
        self.body = coach
        self.drill = drill
        self.base = player.Pulse(coach, "quick")
        self.style = self.base.style
        self.draw = Draw()
        self.motor = Assisted()
        self.strike = weights("strike")
        digest = sha256()
        for path, files in [
            (ROOT, ["__init__", "choose", "features", "load", "player"]),
            (CRAFT, ["__init__", "contact", "forward", "hands"]),
        ]:
            for stem in files:
                digest.update((path / (stem + ".py")).read_bytes().replace(b"\r\n", b"\n"))
        self.manifest = dict(
            format="phl.drive.practice.1",
            feet=coach.digest,
            drill=drill,
            pulse=self.base.manifest,
            reach=REACH,
            contact=CONTACT,
            draw=MODELS["draw"][0],
            strike=MODELS["strike"][0],
            source=digest.hexdigest(),
        )
        self.digest = sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()

    def reset(self, arm):
        # Same positions for arm and swing as Pulse. Reset the skating controller
        # to the previous heading and the intent and cooldown to zero.
        return (math.atan2(arm[0], arm[1]),) + (0.0,) * 25 + arm + EMPTY

    def step(self, x, memory=handoff.ZERO):
        if memory == handoff.ZERO:
            h = (
                x["attack_right"],
                x["attack_ahead"],
                9.0,
                x["base.pitch"],
                x["base.yaw"],
                0.0,
                0.0,
                x["base.roll"],
            )
            memory = self.reset(h)
        if len(memory) != 34 + len(EMPTY):
            raise ValueError("Missing skater, wrist or shot state")
        body = memory[:8]
        live = memory[8:10]
        old = memory[26:34]
        shooting = memory[26:]
        prior = np.array([old[7], old[3], old[4]])
        armed = x if player.aperture(x) >= 5 or old[5] > 0 else dict(x, close_control=0.0)
        if old[5] == 0 and not x["fallen"] and x["time"] > 0 and player.window(armed, self.style):
            swing = selection(armed, old, self.base, self.strike)
            status, plan = (-2.0, EMPTY) if swing is None else (1.0, tuple(map(float, swing.ravel())))
            shooting = old[:5] + (status,) + old[6:] + plan
        # Continue a chosen swing with Pulse's actuator. No other code issues shots.
        request, age, plan = player.wrist(armed, shooting, self.base.nets, self.style)
        a = self.body.step(x, body[:7] + (float(request is not None),))
        out = a.controls.copy()
        fired = a.fired
        nextlive = (0.0, 0.0)
        shot = request is not None
        if shot:
            fired = (*fired, SHOT)
        elif carrying(x):
            keys = np.array([out[j] for j in CONTROLS[:5]], "f")
            # A replay drill supplies the current movement. In a game the coach
            # makes the decision and has no access to the replay.
            if self.drill:
                keys = np.array([x["base." + j] for j in CONTROLS[:5]], "f")
            motor = self.draw if preparing(x, self.drill) else self.motor
            request, nextlive = motor.step(x, old, keys, live)
            fired = (*fired, CARRY)
        else:
            request = np.asarray([out[k] for k in AXES], float)
        roll, pitch, yaw = map(float, bound(prior, request, shot))
        out.update(zip(AXES, (roll, pitch, yaw)))
        arm = (x["attack_right"], x["attack_ahead"], 9.0, pitch, yaw, age, 0.0, roll)
        result = a.memory + tuple(map(float, nextlive)) + (0.0,) * 16 + arm + plan
        return Result(out, result, a.assigned | handoff.WRIST, fired)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("feet", help="A local approach .brain.json with the Cradle Lines handoff")
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-starts", action="store_true", help="Use D05–06 only")
    args = parser.parse_args()
    candidate = Drive(cli.entry(args.feet))
    cli.numerics()
    pair = (candidate, cli.entry(ROOT.parent / "gather.brain.json"))
    ids = ["D05", "D06"] if args.check_starts else ["D01", "D02", "D03", "D04"]
    series.play(pair, ids, 30, args.output, "B1692", traces=True, tapes=True, mode="1v1-g")
    series.audit(args.output, pair)


if __name__ == "__main__":
    main()
