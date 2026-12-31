"""Two decisions at a tight contest. Only the first two commands define the gesture.

On practice ice the other skater and subsequent requests come from a
recording. Those future requests only label the known interventions. A
live skater would have to win the same battle against a reacting opponent.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from research.mentor import student
from . import native


# Row 0 leaves the running player in charge. Row 1 quiets the hand.
# Other rows describe the change over two decisions in stick coordinates.
# Stay near the actual 5th to 95th percentile of the practice requests.
ACTIONS = np.array(
    [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, -8],
        [0, 0, 8],
        [0, 0, -17],
        [0, 0, 17],
        [0, -6, 0],
        [0, 6, 0],
        [-1, 0, 0],
        [1, 0, 0],
        [-1, 0, -13],
        [1, 0, 13],
        [0, -5, -12],
        [0, -5, 12],
        [0, 5, -12],
        [0, 5, 12],
    ],
    "f",
)
MEASURES = (
    "ourTime movingTime continuous opponentTime first safeLoose ourCarry gainOur gainRival "
    "threat enemyBlade selfBlade speedLoss signedSpeed"
).split()
WINDOWS = (4, 7, 10, 15, 20, 30, 40)
OBSERVED = (
    "our their solo joint rival barrier won held blade rivalBlade danger out velocity puckSpeed"
).split()
FIELDS = native.MEASURES + MEASURES + [f"{k}.{x}" for k in WINDOWS for x in OBSERVED]


def choices(previous, hand, initial):
    if initial.shape != previous.shape or initial.ndim != 2 or initial.shape[1] != 3:
        raise ValueError("Need one previous and proposed wrist per view")
    flip = student.flip(hand)
    delta = flip[:, None] * ACTIONS[None]
    span = np.array([[1, 0.54, 0.54], [1, 1, 1]], "f")
    target = previous[:, None, None] + delta[:, :, None] * span
    target = np.clip(target, student.LO, student.HI)
    # Represent the neutral alternative with its first request alone. The
    # future commands of that player aren't visible at decision time.
    target[:, 0] = initial[:, None]
    return target


def commands(q, j):
    """Limit the handoff as well as the movement and preserve both neutral runs."""
    seat = int(q["seat"][j])
    previous = q["prior"][j]
    original = q["keys"][j, :, seat, 5:8]
    if (
        np.max(abs(np.diff(original, axis=0)) - student.LIMIT) > 1e-4
        or np.max(abs(original[0] - previous) - student.LIMIT) > 1e-4
    ):
        raise ValueError("Invalid practice commands")
    actions = np.repeat(original[None], len(ACTIONS), axis=0)
    actions[1:, :2] = choices(previous[None], q["raw"][j : j + 1, 10], original[:1])[0, 1:]
    # Speed limits can carry over for a few decisions after the intervention.
    for k in range(2, native.HORIZON):
        prev = actions[1:, k - 1]
        actions[1:, k] = np.clip(actions[1:, k], prev - student.LIMIT, prev + student.LIMIT)
    return actions


def targets(me, them, hit, touch, fail, barrier, speed, velocity, depth, gap, closer, disk):
    """Physical targets. A loose clear and a recovered puck are mutually exclusive per check."""
    n = len(me)
    broke = clean = loose = False
    for t in np.flatnonzero(fail):
        if t + 15 > n or them[t : t + 15].any():
            continue
        broke = True
        if t + 30 > n or them[t : t + 30].any():
            continue
        k = t + 29
        if me[t : t + 30].sum() >= 20 and me[k]:
            clean = True
        elif not me[k] and gap[k] > 1.4 and velocity[k] <= 0 and depth[k] >= depth[max(0, t - 1)]:
            loose = True
    longest = 0
    last = 0
    for x in hit & me:
        last = last + 1 if x else 0
        longest = max(last, longest)
    fast = speed >= 4
    risky = (velocity > 4) & (depth < depth[0] - 0.20) & ~me
    puck_speed = np.linalg.norm(disk[:, 3:], axis=-1)
    result = [
        me.sum() / 40,
        (me & fast).sum() / 40,
        longest / 40,
        them.sum() / 40,
        broke,
        loose,
        clean,
        me[-10:].mean(),
        them[-10:].mean(),
        risky.mean(),
        gap.min(),
        closer.min(),
        speed[0] - speed[-1],
        velocity[-10:].mean(),
    ]
    left = 0
    for k in WINDOWS:
        s = slice(min(left, n - 1), min(k, n))
        result.extend(
            [
                me[s].mean(),
                them[s].mean(),
                (hit[s] & ~touch[s]).mean(),
                (hit[s] & touch[s]).mean(),
                touch[s].mean(),
                barrier[s].any(),
                fail[s].any(),
                (me[s] & fast[s]).mean(),
                closer[s].min(),
                gap[s].min(),
                risky[s].mean(),
                depth[s.stop - 1] - depth[0],
                velocity[s].mean(),
                puck_speed[s].mean(),
            ]
        )
        left = k
    if not np.isfinite(result).all():
        raise FloatingPointError("Unstable window")
    return result


def outcome(frames, t, slot, who):
    return native.outcomes(frames, t, slot, who, detail=targets)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "dest"):
        p.add_argument(name, type=Path)
    for key, default in (("seed", 207133), ("start", 0), ("count", 100000), ("shard", 0), ("parts", 1)):
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--resume", action="store_true")
    torch.set_num_threads(1)
    native.trials(p.parse_args(), ACTIONS, commands, FIELDS, outcome)
