"""Practice moving, loading and shooting against Gather with two active goalies."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np
from examples import handoff
from examples.pulse import player
from examples.craft.forward import bound, carrying
from examples.release.skater import AXES, CARRY, SHOT, EMPTY
from phl_brains import CONTROLS
from phl_brains.ctu import cli, series
from phl_brains.runtime import Result
from examples.drive import ROOT as DRIVE
from examples.drive.player import Drive, preparing
from . import weights, ROOT, MODELS
from .load import Load
from .release import selection

LOAD = 491


class Snap(Drive):
    name = "Snap"

    def __init__(self, coach=None, *, drill=False):
        if coach is None:
            coach = cli.entry(DRIVE / "inside.brain.json")
        super().__init__(coach, drill=drill)
        self.stroke = Load()
        self.clock = weights("release")
        digest = sha256()
        for file in ("__init__.py", "load.py", "release.py", "player.py"):
            digest.update((ROOT / file).read_bytes().replace(b"\r\n", b"\n"))
        self.manifest = dict(
            format="phl.snap.practice.1",
            base=self.manifest,
            load=MODELS["load"][0],
            release=MODELS["release"][0],
            source=digest.hexdigest(),
        )
        self.digest = sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()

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
            swing = selection(armed, old, self.base, self.strike, self.clock)
            status, plan = (-2.0, EMPTY) if swing is None else (1.0, tuple(map(float, swing.ravel())))
            shooting = old[:5] + (status,) + old[6:] + plan
        # Continue a chosen swing with Pulse's actuator. No other code issues shots.
        request, age, plan = player.wrist(armed, shooting, self.base.nets, self.style)
        a = self.body.step(x, body[:7] + (float(request is not None),))
        out = a.controls.copy()
        fired = a.fired
        nextlive = (0.0, 0.0)
        shot = request is not None
        signed, left, pause = map(int, memory[10:13])
        pause = max(0, pause - 1)
        side = x["puck.right"] * x["hand"]
        phi = math.atan2(x["goal.right"] * x["hand"], x["goal.ahead"])
        bearing = math.atan2(
            (x["goal.right"] - x["puck.right"]) * x["hand"], x["goal.ahead"] - x["puck.ahead"]
        )
        good = carrying(x) and x["threat"] > 1.55 and x["wall.distance"] > 1.65 and x["goalie.distance"] > 3.4
        if left and (not good or x["stick.gap"] > 1.10 or abs(phi) > 1.45 or x["goal.distance"] < 4.75):
            left = 0
            pause = 9
            live = (0.0, 0.0)
        useful = (
            abs(phi) < 1.2
            and x["puck.height"] < 0.31
            and 5.2 < x["goal.distance"] < 26.0
            and player.aperture(x) >= 4.7
        )
        if 22.5 <= x["goal.distance"] <= 28.5:
            useful = abs(phi) < 1.24 and x["puck.height"] < 0.32 and player.aperture(x) > 4.35
        if (
            not shot
            and left == 0
            and not pause
            and good
            and useful
            and x["stick.gap"] < 0.84
            and not old[5]
            and math.hypot(x["vr"] - x["puck.vr"], x["vf"] - x["puck.vf"]) < 6.9
        ):
            signed = -1 if bearing > 0 else 1
            if abs(bearing) < 0.18 and abs(side + 0.50) > 0.25:
                signed = 1 if side + 0.50 > 0 else -1
            left = 14
            live = (0.0, 0.0)
        if shot:
            left = 0
            signed = 0
            pause = 8
            fired = (*fired, SHOT)
        elif carrying(x):
            keys = np.asarray([out[j] for j in CONTROLS[:5]], "f")
            if self.drill:
                keys = np.asarray([x["base." + j] for j in CONTROLS[:5]], "f")
            if left:
                request = self.stroke.step(x, old, keys, signed, left)
                left -= 1
                # Reuse the two intent slots while the stroke is active.
                nextlive = (float(1 if signed == 1 else 2), float(left))
                if not left:
                    pause = 6
                    nextlive = (0.0, 0.0)
                fired = (*fired, LOAD)
            else:
                motor = self.draw if preparing(x, self.drill) else self.motor
                request, nextlive = motor.step(x, old, keys, live)
            fired = (*fired, CARRY)
        else:
            request = np.asarray([out[k] for k in AXES], float)
        roll, pitch, yaw = map(float, bound(prior, request, shot))
        out.update(zip(AXES, (roll, pitch, yaw)))
        arm = (x["attack_right"], x["attack_ahead"], 9.0, pitch, yaw, age, 0.0, roll)
        result = (
            a.memory
            + tuple(map(float, nextlive))
            + (float(signed), float(left), float(pause))
            + (0.0,) * 13
            + arm
            + plan
        )
        return Result(out, result, a.assigned | handoff.WRIST, fired)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--drive", action="store_true", help="Play the baseline on the same six starts")
    args = p.parse_args()
    cli.numerics()
    actor = Drive(cli.entry(DRIVE / "inside.brain.json")) if args.drive else Snap()
    pair = (actor, cli.entry(DRIVE.parent / "gather.brain.json"))
    ids = [f"D{i:02}" for i in range(1, 7)]
    series.play(pair, ids, 30, args.output, "B1692", traces=True, tapes=True, mode="1v1-g")
    series.audit(args.output, pair)


if __name__ == "__main__":
    main()
