"""Run a quick offline comparison. NumPy only."""

import json

import numpy as np

from . import choose, load, score, weights


def main():
    data = load()
    check = data["split"][:, 1] == 1
    choices = choose(data["obs"][check], data["arms"][check], weights())
    targets = data["outcomes"][check]
    print("105 synthetic CTU setups. All placements are free-flight projections.")
    print("Default", json.dumps(score(targets, np.zeros_like(choices))))
    print("Learned", json.dumps(score(targets, choices)))
    # This deliberately peeks, only to show how much headroom the proposals have.
    best = targets[:, :, 2] + 0.5 * targets[:, :, 3]
    best += 2 * (targets[:, :, 5] >= 32) * targets[:, :, 2]
    print("Hindsight only", json.dumps(score(targets, best.argmax(axis=1))))


if __name__ == "__main__":
    main()
