"""Fit a small legal skating policy from the public training races.

Run python -m examples.train_pickup and edit this file in your fork. The
frozen reference lives separately, so the benchmark cannot move with you.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

from phl_brains import FORMAT, compile_brain
from phl_brains.__main__ import fresh, write
from phl_brains.challenge import clips
from phl_brains.challenge.archive import DEFAULT, catalog, races
from phl_brains.challenge.data import START, LAST
from phl_brains.challenge.race import Race
from .regression import fit

# Sensor, unit scale. Add or remove features here. Up to 32 network inputs.
INPUTS = (
    ("puck.right", 5), ("puck.ahead", 5), ("puck.distance", 6),
    ("puck.vr", 8), ("puck.vf", 8), ("puck.closing", 8), ("puck.speed", 10),
    ("vr", 5), ("vf", 7), ("speed", 8), ("stamina", 1),
    ("wall.distance", 8), ("wall.closing", 5), ("wall.right", 1), ("wall.ahead", 1),
    ("pressure", 8), ("rival1.right", 6), ("rival1.ahead", 6),
    ("stick.right", 2), ("stick.ahead", 2), ("hand", 1),
    ("base.strafe", 1), ("base.drive", 1),
)
ACTIONS = ("strafe", "drive", "sprint", "pivot", "brake")


def training_set(packs=(), directory=DEFAULT):
    yield from clips("train")
    for number in dict.fromkeys(packs):
        if number not in {p["pack"] for p in catalog()["packs"] if p["split"] == "train"}:
            raise ValueError("Use only training packs 1-12 for fitting.")
        yield from races(number, directory)


def samples(packs=(), directory=DEFAULT):
    for clip in training_set(packs, directory):
        race = Race.load(clip)
        for t in range(START, LAST):
            actor = race.frames[t].players[race.slot]
            view = race.view(actor, t)
            # Supervision only. No labels, future frames or clip number in x.
            x = [view[key]/scale for key, scale in INPUTS] + [1.]
            y = [getattr(actor, key) for key in ACTIONS]
            yield x, y


def build(packs=(), directory=DEFAULT):
    params = fit(samples(packs, directory), penalty=18.)
    layer = {"activation": "linear", "weights": [row[:-1] for row in params],
             "bias": [row[-1] for row in params]}
    # The same upload works in a longer shift. Outside the race window,
    # delegate to the host. Tune the switches or learn a new policy entirely.
    approaching = ["and", ["<", "puck.distance", 16],
                   ["and", [">", "stick.gap", .9], ["<", "fallen", .5]]]
    commands = {"strafe": ["*", 1.35, "net.0"], "drive": "net.1",
                "sprint": [">", "net.2", .28], "pivot": [">", "net.3", .36],
                "brake": [">", "net.4", .36]}
    brain = {
        "format": FORMAT, "name": "Race Line",
        "network": {"inputs": [["/", field, scale] for field, scale in INPUTS],
                    "layers": [layer]},
        "rules": [{"when": approaching, "set": commands}],
    }
    return compile_brain(json.dumps(brain))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("pickup.brain.json"))
    parser.add_argument("--pack", type=int, nargs="+", choices=range(1, 13), default=[])
    parser.add_argument("--dir", type=Path, default=DEFAULT)
    args = parser.parse_args()
    try:
        fresh(args.out)
        brain = build(args.pack, args.dir)
        write(args.out, brain.canonical)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Brain SHA-256", brain.digest)
