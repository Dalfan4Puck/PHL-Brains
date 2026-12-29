"""Fit a tiny sprint classifier on illustrative, hand-labelled situations.

Replace EXAMPLES with your own observations and decisions. This is a
teaching example and makes no claim about performance in a match.
"""
from argparse import ArgumentParser
import json
from math import tanh
from pathlib import Path

from phl_brains import FORMAT, compile_brain
from phl_brains.__main__ import write

# Remaining stamina, metres ahead to puck, metres to wall, sprint label.
EXAMPLES = [
    (.95, 5., 7., 1), (.80, 4., 9., 1), (.59, 6., 5., 1),
    (.80, 10., 6., 1), (.89, 4., 1., -1), (.90, -.5, 7., -1),
    (.10, 5., 8., -1), (.19, 4., 7., -1), (.31, 5., 6., -1),
    (.20, 7., 10., -1), (.13, 6., 11., -1), (.32, 6., 8., -1),
    (.70, .2, 2., -1), (.90, 2., 1., -1), (.70, 5., 4., 1),
]


def build():
    weights = [0., 0., 0.]
    bias = 0.
    for _ in range(300):
        for energy, ahead, wall, label in EXAMPLES:
            x = (energy, ahead / 8., wall / 8.)
            pred = tanh(bias + sum(v * w for v, w in zip(x, weights)))
            step = .08 * (label - pred) * (1. - pred**2)
            bias += step
            weights = [w + step * v for v, w in zip(x, weights)]
    model = {
        "format": FORMAT, "name": "Sprint Gate",
        "network": {
            "inputs": ["stamina", ["/", "puck.ahead", 8], ["/", "wall.distance", 8]],
            "layers": [{"weights": [weights], "bias": [bias], "activation": "tanh"}],
        },
        "rules": [
            {"when": [">", "net.0", .5], "set": {"sprint": 1}},
            {"when": ["<", "net.0", -.5], "set": {"sprint": 0}},
        ],
    }
    return compile_brain(json.dumps(model))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("gate.brain.json"))
    args = parser.parse_args()
    try:
        write(args.out, build().canonical)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
