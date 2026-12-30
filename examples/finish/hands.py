"""Finish with other hands: the small wrist of Pocket 2 plays the puck all the way to the net. Practice only. NumPy.

    python -m examples.finish.hands NEW_FOLDER                  the 468 attacks in your own copy of the game. He waits for a 25% chance
    python -m examples.finish.hands NEW_FOLDER --same-moment    he shoots when Drive's gate opens
    python -m examples.finish.hands --check                     no game needed: the weights, both sides, the time of one step

The feet and the swing are Drive's, the trigger is Finish's. Only the wrist with the puck at the stick is new, in place of both of
Drive's wrists. It is the network inside research/pocket_two/alone-inside.brain.json. In that file it stops 22 m from the net.
"""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import math
import time

import numpy as np

from examples.drive import ROOT as DRIVE
from phl_brains import FIELDS, compile_brain
from phl_brains.ctu import cli
from phl_brains.runtime import _read
from research.pocket_two import make_pocket_two

from .player import LEAST, Finish

POCKET = "b649306248d7df816105951fbad3d5dd60206749f45da06f65a38a7540883c89"      # the brain file that played in the game
FULL, FADE = 72., 9.                        # its clock: 72 with the puck, 9 less for every decision without control
MOST = 1., 11.5, 17.                        # roll, pitch and yaw change by no more than this in one decision


class PocketHands:
    """Has the interface of Drive's two wrists: step(x, old, keys, live) gives the wanted roll, pitch and yaw, and the next live.

    x are the 160 readings, old the arm of the last decision as Drive keeps it, keys the movement keys (not used here).
    live is (0, 0) when he gets the puck. Then it holds the number that the network hands to itself, and the clock."""

    def __init__(self, brain=None):
        """brain: another file with the same 32 readings and 11 outputs, for a trial of new weights."""
        file = compile_brain(brain or json.dumps(make_pocket_two.build("alone", "inside")))
        if brain is None and file.digest != POCKET:
            raise ValueError("research/pocket_two does not hold the hands that played in the game")
        self.digest, (self.reads, layers) = file.digest, file.network
        self.layers = [(np.array(w), np.array(b)) for w, b, _ in layers]
        self.uses = sorted(set(FIELDS) & set(json.dumps(json.loads(file.canonical)["network"]["inputs"]).split('"')))

    def step(self, x, old, keys, live):
        last, clock = np.array([old[7], old[3], old[4]], float), live[1] or FULL
        if not all(math.isfinite(x[k]) for k in self.uses):
            return last, (0., 0.)                               # a broken reading: hold the stick still
        env = {**x, "mem.0": math.atan2(old[0], old[1]), "mem.1": live[0], "mem.2": clock, "mem.3": old[7], "mem.4": old[3],
               "mem.5": 0., "mem.6": old[4], "mem.7": 0.}
        v = np.array([_read(e, env) for e in self.reads])
        for k, (w, b) in enumerate(self.layers):
            v = w @ v + b if k == 2 else np.tanh(w @ v + b)
        u, side = np.clip(v[5:8], -1, 1), x["hand"]
        # Unlike the file, he plays on for as long as Drive calls it a carry. So the clock never runs out.
        return last + np.array(MOST) * (side * u[0], u[1], side * u[2]), (
            float(v[10]), FULL if x["close_control"] > 0 else max(clock - FADE, FADE))


class Carrier(Finish):
    """Drive's feet and swing, Finish's trigger, and one wrist from the first touch to the shot."""

    name = "Finish, Pocket hands"

    def __init__(self, coach=None, *, least=LEAST, hands=None, drill=False):
        """least: the chance of a goal that he waits for. None shoots when Drive's gate opens."""
        super().__init__(coach or cli.entry(DRIVE / "inside.brain.json"), least=least, drill=drill)
        self.motor = self.draw = hands or PocketHands()
        here = sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self.manifest = dict(format="phl.finish.hands.1", finish=self.manifest, hands=self.motor.digest, source=here)
        self.digest = sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()


def mirrored(x, old):
    """The same moment for a player who shoots from the other side."""
    turned = {k: -v if k == "hand" or k.split(".")[-1] in ("right", "vr", "stick_right", "strafe", "yaw", "roll", "attack_right", "x")
              else v for k, v in x.items()}
    return turned, (-old[0], old[1], old[2], old[3], -old[4], old[5], old[6], -old[7])


def check():
    """Runs without the game, on the recorded approaches of examples/drive/cases.npz."""
    from examples.drive import check as films

    player, d = Carrier(), films.data()
    print("Player", player.digest, "\nHands ", player.motor.digest, "\nSource", player.manifest["source"])
    spent, worst, steps = [], 0., 0
    for i in range(0, len(d["offset"]) - 1, 25):
        a, b = d["offset"][i:i + 2]
        memory = None
        for row in d["obs"][a:b]:
            x = dict(zip(FIELDS, row.tolist(), strict=True))
            began = time.perf_counter()
            r = player.step(x) if memory is None else player.step(x, memory)
            spent.append(time.perf_counter() - began)
            if memory is not None:
                one, two = (player.motor.step(*q, None, memory[8:10])[0] for q in ((x, memory[26:34]), mirrored(x, memory[26:34])))
                worst, steps = max(worst, float(np.abs(one * (1, 1, 1) - two * (-1, 1, -1)).max())), steps + 1
            memory = r.memory
    print(f"{steps} decisions, both sides give the same answer within {worst:.1e} degrees")
    print(f"One decision takes {1000 * np.median(spent):.1f} ms, the slowest {1000 * max(spent):.0f} ms")


def main():
    parser = ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("output", type=Path, nargs="?", help="A new folder for the run")
    parser.add_argument("--same-moment", action="store_true", help="Shoot when Drive's gate opens")
    parser.add_argument("--least", type=float, default=LEAST, help="Or wait for this chance of a goal")
    parser.add_argument("--count", type=int, default=468, help="Play only the first ones")
    parser.add_argument("--mode", choices=("swing", "native", "linear", "hold"), default="swing")
    parser.add_argument("--fetch", action="store_true", help="Download the 468 starts")
    parser.add_argument("--check", action="store_true", help="Only test the hands, without the game")
    a = parser.parse_args()
    if a.check:
        return check()
    if a.output is None:
        parser.error("Name a new folder, or use --check")
    from research.flight import attack

    player = Carrier(least=None if a.same_moment else a.least)
    print("Player", player.digest, "hands", player.motor.digest, flush=True)
    d = attack.play(player, attack.inputs(fetch=a.fetch), range(a.count), a.output, a.mode,
                    lambda rows: len(rows) % 26 or print("Played", len(rows), flush=True))
    for name, seen in attack.outcomes(d).items():
        print(f"{name:10} {int(seen.sum())}")


if __name__ == "__main__":
    main()
