"""Drive's feet and hands with a trigger that sees the goalie. Practice against Gather in your own copy of the game.

    python -m examples.finish.player FEET.brain.json NEW_FOLDER                 waits for a 25% chance
    python -m examples.finish.player FEET.brain.json NEW_FOLDER --least 0.4     is pickier
    python -m examples.finish.player FEET.brain.json NEW_FOLDER --same-moment   shoots exactly when Drive would, picks another swing
"""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

from examples import handoff
from examples.drive.choose import selection
from examples.drive.player import Drive
from examples.pulse import player
from phl_brains.ctu import cli, series

from . import ROOT, WEIGHTS, weights
from .chance import best

AGE = 31                                    # place of the swing's age in Drive's memory
START, AGAIN, REST = 1., -1., -2.           # start a swing, look again at the next decision, or skip one as Drive does
LEAST, HURRY = .25, .4                      # the chance that is good enough, and the share of it that will do when time is short
REACH = 1.5, 16                             # metres from the goal between which he looks for a shot


def may(x):
    """The puck is on his stick in front of the net, so his swings can be judged."""
    return bool(x["close_control"] and not x["fallen"] and x["time"] > 0 and x["stick.gap"] < .72 and x["puck.height"] < .27
                and x["goal.ahead"] > .5 and REACH[0] < x["goal.distance"] < REACH[1] and player.aperture(x) >= 4)


def hurry(x):
    """It will not get better: a stick is near the puck, the goal is close or the shift ends."""
    return x["threat"] < 1.5 or x["goal.distance"] < 4.5 or x["remaining"] < 1


class Finish(Drive):
    name = "Finish"

    def __init__(self, coach, *, least=LEAST, drill=False):
        """least is the chance of a goal that he waits for. None keeps Drive's moment and only picks the swing."""
        super().__init__(coach, drill=drill)
        self.least, self.w = least, weights()
        source = sha256()
        for stem in ("__init__", "goalie", "chance", "player"):
            source.update((ROOT / (stem + ".py")).read_bytes().replace(b"\r\n", b"\n"))
        self.manifest = dict(format="phl.finish.practice.1", drive=self.manifest, least=least, weights=WEIGHTS, source=source.hexdigest())
        self.digest = sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()

    def wants(self, x, old):
        """What to do now, and the swing if he shoots."""
        if self.least is None:
            armed = x if player.aperture(x) >= 5 else dict(x, close_control=0.0)
            if x["fallen"] or x["time"] <= 0 or not player.window(armed, self.style):
                return AGAIN, None
            if selection(armed, old, self.base, self.strike) is None:
                return REST, None
            return START, best(self.w, self, x, old)[0]
        if not may(x):
            return AGAIN, None
        swing, hope = best(self.w, self, x, old)
        return (START, swing) if hope >= self.least * (HURRY if hurry(x) else 1) else (AGAIN, None)

    def step(self, x, memory=handoff.ZERO):
        if memory == handoff.ZERO:
            memory = self.reset((x["attack_right"], x["attack_ahead"], 9.0, x["base.pitch"], x["base.yaw"], 0.0, 0.0, x["base.roll"]))
        if memory[AGE] == 0:
            age, swing = self.wants(x, memory[26:34])
            plan = memory[34:] if swing is None else tuple(map(float, swing.ravel()))
            memory = memory[:AGE] + (age,) + memory[AGE + 1:34] + plan
        return super().step(x, memory)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("feet", help="A local approach .brain.json with the Cradle Lines handoff")
    parser.add_argument("output", type=Path)
    parser.add_argument("--least", type=float, default=LEAST)
    parser.add_argument("--same-moment", action="store_true")
    a = parser.parse_args()
    candidate = Finish(cli.entry(a.feet), least=None if a.same_moment else a.least)
    cli.numerics()
    pair = candidate, cli.entry(ROOT.parent / "gather.brain.json")
    series.play(pair, ["D01", "D02", "D03", "D04"], 30, a.output, "B1692", traces=True, tapes=True, mode="1v1-g")
    series.audit(a.output, pair)


if __name__ == "__main__":
    main()
