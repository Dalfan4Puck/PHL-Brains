"""Choose in a small support around observed trajectories. A prospective score
belongs to the current action for this body, not a schedule or a replay.
"""

import numpy as np

# Size of the learned pilot range in the solve set. Include the last wrist,
# not a list of whole movements. Catch direction is decided again every frame.
radius = np.array([1.0, 11.5, 17.0])
tilt = np.array([1.0, 3.3, 5.6])
moves = np.r_[np.zeros((1, 3)), np.eye(3), -np.eye(3), np.eye(3) * 0.45, -np.eye(3) * 0.45] * tilt


def confine(old, targets):
    acts = np.clip(old + (targets - old).clip(-radius, radius), [-4.0, -12.0, -92.5], [4.0, 70.0, 92.5])
    acts[..., 0] = np.rint(acts[..., 0])
    return acts


def steer(critic, x, old, m, ref=None, kind="soft"):
    family = np.vstack(
        [m[0] + moves, m[0] + np.array([0.47, -0.47, 0.94, -0.94])[:, None] * (m[1] - m[0]), old]
    )
    choices = confine(old, family)
    if ref is not None:
        choices = np.vstack([choices, confine(old, ref)])
    score, sigma, pred = critic.score(x, old, m, choices)
    # Prefer small steps where the advantage is uncertain.
    size = (((choices - choices[0]) / tilt) ** 2).sum(1)
    travel = (((choices - old) / radius) ** 2).sum(1)
    agree = score - 0.42 * sigma - 0.020 * size.clip(max=3) - 0.004 * travel
    if kind == "hard":
        pick = choices[np.argmax(agree)]
    else:
        weights = np.exp(((agree - agree.max()) / 0.037).clip(-16, 0))
        pick = weights @ choices / weights.sum()
        # Roll is discrete. Preserve a majority direction at contact.
        pick[0] = choices[np.argmax(agree), 0]
    if ref is not None:
        fallback = choices[-1]
        confidence = ((np.max(agree[:-1]) - score[-1] + 0.02) / 0.22).clip(0.0, 1.0)
        pick = confidence * pick + (1 - confidence) * fallback
    return confine(old, pick), score, sigma
