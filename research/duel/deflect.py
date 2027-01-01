"""Measure how much changing only the wrist displaces the puck, on practice ice."""

import argparse
from pathlib import Path

import numpy as np
import torch

from phl_brains.ctu import geometry as g
from research.mentor import student
from . import native

# Index zero always leaves the entire trained sequence in place.
# The second row keeps the wrist still. For all others these are endpoints
# in the common hand, reached gradually over three consecutive requests.
ACTIONS = np.asarray(
    [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, -11],
        [0, 0, 11],
        [0, 0, -24],
        [0, 0, 24],
        [-1, 0, -19],
        [1, 0, 19],
        [1, 0, -19],
        [-1, 0, 19],
        [0, -6, -15],
        [0, -6, 15],
        [0, 6, -15],
        [0, 6, 15],
        [0, -9, 0],
        [0, 9, 0],
    ],
    "f",
)
N = len(ACTIONS)
TIMES = (3, 7, 10, 20, 30, 40)
# Store positions in world coordinates until the learning step. The policy
# will receive only the player's initial sensors and current command.
OBS = "x y z vx vy vz bx by bz otherx othery otherz".split()
FIELDS = native.MEASURES + [f"{k}.{name}" for k in TIMES for name in OBS]


def menu(previous, hand, proposed):
    """Build options without access to the other player or future requests."""
    if (
        previous.shape != proposed.shape
        or previous.shape != (len(hand), 3)
        or not np.isin(hand, (-1, 1)).all()
    ):
        raise ValueError("Invalid hand or wrist")
    if not (np.isfinite(previous).all() and np.isfinite(proposed).all()):
        raise ValueError("Invalid angles")
    if np.any(np.abs(proposed - previous) > student.LIMIT + 0.0001):
        raise ValueError("Ordinary request exceeds wrist limit")
    side = student.flip(hand)
    shape = np.array([[1, 0.27, 0.27], [1, 0.73, 0.73], [1, 1, 1]], "f")
    delta = ACTIONS[:, None] * shape
    goals = previous[:, None, None] + side[:, None, None] * delta
    result = np.clip(goals, student.LO, student.HI)
    result[:, 0] = proposed[:, None]
    return result


def commands(q, j):
    seat = int(q["seat"][j])
    original = q["keys"][j, :, seat, 5:8]
    old = q["prior"][j]
    if len(original) != native.HORIZON or np.any(
        abs(np.diff(original, axis=0)) > student.LIMIT + 0.0001
    ):
        raise ValueError("Invalid reference hand")
    actions = np.repeat(original[None], N, axis=0)
    choices = menu(old[None], q["raw"][j : j + 1, 10], original[:1])
    actions[1:, :3] = choices[0, 1:]
    # Only the first three commands are part of the intervention.
    for k in range(3, native.HORIZON):
        before = actions[1:, k - 1]
        actions[1:, k] = np.clip(actions[1:, k], before - student.LIMIT, before + student.LIMIT)
    return actions


def outcomes(frames, t, slot, who):
    z = native.outcomes(frames, t, slot, who)
    idx = np.minimum(len(t), TIMES) - 1
    disk = t[idx, 4:10]
    # At 100 Hz the last physics sample of each selected interval
    # coincides with an exported 30 Hz body pose.
    ends = np.minimum(len(frames) - 1, [1, 2, 3, 6, 9, 12])
    poses = np.stack([frames[i].b for i in ends])
    me = g.blade(poses[:, slot])[0]
    rival = g.blade(poses[:, 5 - slot])[0]
    positions = np.concatenate((disk, me, rival), axis=1)
    if not np.isfinite(positions).all() or abs(positions).max() > 250:
        raise FloatingPointError("Unstable stroke")
    return np.concatenate((z, positions.ravel())).astype("f")


def points(scores):
    if scores.shape[-1] != len(FIELDS):
        raise ValueError("Missing trajectory")
    return scores[..., len(native.MEASURES) :].reshape(*scores.shape[:-1], len(TIMES), len(OBS))


def stable(scores, drift, *, count=N):
    if scores.shape != (len(drift), count + 1, len(FIELDS)) or not np.isfinite(scores).all():
        raise ValueError("Incomplete stroke comparison")
    z = points(scores)
    noise = g.length(z[:, 0, :, :3] - z[:, -1, :, :3])
    end = FIELDS.index("ended")
    return (
        (drift <= 0.01)
        & (noise[:, 2] <= 0.03)
        & (noise[:, 3] <= 0.12)
        & (scores[:, 0, end] == scores[:, -1, end])
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    for key, default in (("seed", 451322), ("start", 0), ("count", 100000), ("shard", 0), ("parts", 1)):
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.start < 0 or a.count < 1:
        p.error("Invalid range")
    torch.set_num_threads(1)
    native.trials(a, ACTIONS, commands, FIELDS, outcomes)
