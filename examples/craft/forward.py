"""Combine an editable approach brain with continuous hands and Pulse's quick shot.

A research player for practice only. Each skater has independent state. The
coach uses memory slot 7 as a one-decision flag for the shot handoff.
"""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import math
import numpy as np

from examples import handoff
from examples.pulse import player
from examples.release.skater import AXES, CARRY, SHOT, STEP, EMPTY
from phl_brains import CONTROLS
from phl_brains.ctu import cli, series
from phl_brains.runtime import Result
from . import CONTACT, REACH, ROOT
from .contact import Assisted
from .hands import Hands

LIMIT = np.array([1.0, 11.5, 17.0])


def carrying(x):
    return not x["fallen"] and x["stick.gap"] < 1.45 and x["puck.height"] < 0.42


def bound(prior, target, shot=False):
    limit = STEP if shot else LIMIT
    result = np.clip(prior + np.clip(target - prior, -limit, limit), [-4.0, -12.0, -92.5], [4.0, 70.0, 92.5])
    result[0] = np.rint(result[0])
    return result


class Forward:
    name = "Craft"

    def __init__(self, coach, hands="touch"):
        self.body = coach
        self.base = player.Pulse(coach, "quick")
        self.style = self.base.style
        if hands not in ("base", "reach", "touch"):
            raise ValueError("Choose base, reach or touch")
        self.motor = Assisted() if hands == "touch" else Hands() if hands == "reach" else None
        digest = sha256()
        for f in ("__init__.py", "contact.py", "hands.py", "forward.py"):
            digest.update((ROOT / f).read_bytes().replace(b"\r\n", b"\n"))
        self.manifest = dict(
            format="phl.craft.practice.1",
            feet=coach.digest,
            pulse=self.base.manifest,
            wrist=hands,
            reach=REACH,
            contact=CONTACT,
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
        request, age, plan = player.wrist(armed, shooting, self.base.nets, self.style)
        a = self.body.step(x, body[:7] + (float(request is not None),))
        out = a.controls.copy()
        fired = a.fired
        nextlive = (0.0, 0.0)
        shot = request is not None
        if shot:
            fired = (*fired, SHOT)
        elif self.motor is not None and carrying(x):
            keys = np.array([out[j] for j in CONTROLS[:5]], "f")
            request, nextlive = self.motor.step(x, old, keys, live)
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
    parser.add_argument("--wrist", choices=("base", "reach", "touch"), default="touch")
    parser.add_argument("--check-starts", action="store_true", help="Use D05–06 only")
    args = parser.parse_args()
    candidate = Forward(cli.entry(args.feet), args.wrist)
    cli.numerics()
    pair = (candidate, cli.entry(ROOT.parent / "gather.brain.json"))
    ids = ["D05", "D06"] if args.check_starts else ["D01", "D02", "D03", "D04"]
    series.play(pair, ids, 30, args.output, "B1692", traces=True, tapes=True, mode="1v1-g")
    series.audit(args.output, pair)


if __name__ == "__main__":
    main()
