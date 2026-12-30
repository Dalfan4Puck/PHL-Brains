"""Re-evaluate the moving puck, the actual blade and candidate next inputs every decision."""

from pathlib import Path

import numpy as np

from examples.craft.contact import BANK
from examples.release.skater import SHOT
from .forward import load, predict, state

# All options are perturbations of the existing continuous stroke. Keep roll and feet.
SMALL = np.vstack([BANK, BANK[1:] * 0.4]).astype("f")
LOW = np.array([-12, -92.5], "f")
HIGH = np.array([70, 92.5], "f")


def proposals(old, choice, strike):
    step = np.array([14, 27] if strike else [11.5, 17], "f")
    bank = SMALL * (0.58 if strike else 1.0)
    current = np.broadcast_to(choice, (len(bank) + 1, 8)).copy()
    current[:-1, 6:] += bank
    current[-1, 6:] = 0.58 * old[1:] + 0.42 * choice[6:]
    current[:, 6:] = np.clip(old[1:] + np.clip(current[:, 6:] - old[1:], -step, step), LOW, HIGH)
    return current


def merit(o, previous, bank, pred, strike):
    """Compare each next action to continuing the current motion, in the same observed state."""
    h = o[10]
    hit, keep, held, loose, fast, dr, df, pr, pf, dv, high = np.moveaxis(pred, -1, 0)
    a = h * (o[24] - o[15]) + dr - pr
    b = o[25] - o[16] + df - pf
    gap = np.sqrt(a * a + b * b + (high - o[18]) ** 2)
    if strike:
        # Preserve the intended stroke. During the load only correct a likely miss.
        skill = 0.6 * hit + 1.25 * fast - 0.26 * np.maximum(0, gap - 0.41)
    else:
        # Reward a controllable reception, not simply any impact.
        impact = np.maximum(0, np.abs(o[22] + dv - o[2]) - 3.0) / 7.0
        skill = (
            1.5 * held
            + 0.74 * keep
            + 0.19 * hit
            - 0.68 * loose
            - 0.5 * fast
            - 0.37 * np.maximum(0, gap - 0.42)
            - 0.26 * impact
            - 0.32 * np.maximum(0, high - 0.13)
        )
    shift = (bank[:, 6:] - bank[0, 6:]) / [6.0, 9.0]
    change = (bank[:, 6:] - previous[1:]) / [11.5, 17.0]
    improvement = skill - skill[:, :1]
    # A change must improve on the unmodified stroke, accounting for model disagreement.
    return (
        improvement.mean(0)
        - 0.7 * improvement.std(0)
        - (0.10 if strike else 0.055) * np.square(shift).sum(1)
        - (0.01 if strike else 0.028) * np.square(change).sum(1)
    )


def receiving_pose(o, heading):
    """Inverse kinematics for the puck's path through the low reach of a moving stick."""
    spin = 30.0 * (heading[0] * o[14] - heading[1] * o[13])
    t = np.array([0.045, 0.075, 0.105, 0.135, 0.165], "f")
    x = o[15] + t * (o[19] - o[3])
    z = o[16] + t * (o[20] - o[4])
    c, s = np.cos(t * spin), np.sin(t * spin)
    r = (x * c - z * s) * o[10] + 0.50
    f = x * s + z * c - 0.30
    d = np.hypot(r, f)
    yaw = np.rad2deg(np.arctan2(r, f)) * o[10]
    pitch = np.rad2deg(np.arccos(np.clip(d / 2.5, 0.0, 1.0)))
    return np.column_stack([pitch.clip(30.0, 70.0), yaw.clip(-92.5, 92.5)])


def incoming_bank(o, heading, old, bank):
    aim = receiving_pose(o, heading)
    more = np.broadcast_to(bank[0], (len(aim) * 3, 8)).copy()
    # Include the motor's preferred depth, as well as proposed depth on the
    # near and far side of the centre line. The learned dynamics rank these.
    more[:, 7] = np.tile(aim[:, 1], 3)
    more[len(aim) :, 6] = np.tile(aim[:, 0], 2)
    more[2 * len(aim) :, 7] += aim[:, 1] - bank[0, 7]
    step = np.array([11.5, 17.0])
    more[:, 6:] = np.clip(old[1:] + np.clip(more[:, 6:] - old[1:], -step, step), LOW, HIGH)
    return np.concatenate((bank, more))


def receive(o, heading, bank, y):
    """Where will the puck cross the reachable arc in the next 150 ms?

    Predict its path before impact, in the rotating skater frame. Compare the
    actual response of the stick to each command, including its lag. No future
    observations, known contact event, puck waypoint or side preference.
    """
    h = o[10]
    omega = 30.0 * (heading[0] * o[14] - heading[1] * o[13])
    time = np.array([0.055, 0.095, 0.15], "f")
    a = o[15] + time * (o[19] - o[3])
    b = o[16] + time * (o[20] - o[4])
    c, s = np.cos(time * omega), np.sin(time * omega)
    x = h * (a * c - b * s) + 0.50
    z = a * s + b * c - 0.30
    # The blade centre cannot track all the way through the feet.
    reach = np.hypot(x, z)
    available = np.clip((reach - 0.48) / 0.52, 0, 1) * np.clip((2.93 - reach) / 0.63, 0, 1)
    available *= np.clip((z + 0.1) / 0.42, 0, 1)
    if available.sum() < 0.02:
        return np.zeros(len(bank))
    # Estimate continued motion toward each bounded command using the ensemble's
    # first displacement. Interpolate toward the stick's free-space arc over time.
    dp, dy = np.deg2rad(bank[:, 6]), np.deg2rad(bank[:, 7] * h)
    radius = 2.5 * np.cos(dp)
    target = np.column_stack([radius * np.sin(dy), radius * np.cos(dy)])
    pos = np.stack([h * o[24] + 0.5 + y[:, :, 5], o[25] - 0.30 + y[:, :, 6]], axis=-1)
    mix = (1.0 - np.exp(-np.maximum(0, time - 0.033) / 0.049))[:, None]
    tip = pos[:, :, None, :] + mix * (target[None, :, None, :] - pos[:, :, None, :])
    gap = np.linalg.norm(tip - np.stack([x, z], axis=-1), axis=-1)
    quality = np.exp(-0.5 * (gap / 0.235) ** 2) * available
    best = quality.max(-1) + 0.20 * quality.sum(-1)
    return best.mean(0) - 0.6 * best.std(0)


def arriving(o):
    # Weight the intercept when a moving puck is coming at the skater. Once
    # both are travelling together the carry model takes full responsibility.
    # Distinguish an incoming puck from overtaking one already moving away.
    # Both have a positive relative closing speed.
    incoming = -(o[15] * o[19] + o[16] * o[20]) / max(0.05, o[17])
    return (
        np.clip((o[23] - 2.0) / 3.0, 0.0, 1.0)
        * np.clip((incoming - 1.0) / 3.0, 0.0, 1.0)
        * np.clip((o[17] - 1.05) / 0.60, 0.0, 1.0)
        * np.clip((0.45 - o[18]) / 0.22, 0.0, 1.0)
    )


class Feedback:
    def __init__(self, path, anticipate=True):
        self.anticipate = anticipate
        self.model = load(Path(path))
        self.reset()

    def reset(self):
        self.last = self.heading = None
        self.intercepts = 0
        self.cancelled = self.adjusted = self.checks = self.shot_checks = 0

    def step(self, o, action, memory, fired):
        hitting = SHOT in fired
        stop = False
        before = self.last
        if before is not None and not o[9] and (hitting or (o[17] < 3.65 and o[18] < 0.60)):
            bank = proposals(before, action, hitting)
            intercept = arriving(o) if self.anticipate and not hitting else 0.0
            if intercept:
                bank = incoming_bank(o, self.heading, before, bank)

            def batch(v):
                return np.broadcast_to(v, (len(bank), len(v)))

            y = predict(self.model, state(batch(o), batch(self.heading), batch(before), bank))
            self.checks += 1
            self.shot_checks += int(hitting)
            # Use observed and predicted separation. Release the motor even mid-swing
            # if every proposal loses the puck. No stale swing on a new possession.
            if hitting:
                h = o[10]
                a = h * (o[24] - o[15]) + y[:, :, 5] - y[:, :, 7]
                b = o[25] - o[16] + y[:, :, 6] - y[:, :, 8]
                gap = np.sqrt(a * a + b * b + (y[:, :, 10] - o[18]) ** 2)
                stop = bool(o[29] > 0.93 and gap.min() > 0.84 and y[:, :, 0].max() < 0.12)
            score = merit(o, before, bank, y, hitting)
            if intercept:
                prior = int(score.argmax())
                # When the puck is closing, direction matters more than agreement
                # with the carry actor, which assumes the puck is already being held.
                score += 2.35 * intercept * receive(o, self.heading, bank, y)
                common = y.mean(0)
                lateral = (o[24] - o[15]) * o[10] + common[:, 5] - common[:, 7]
                depth = o[25] - o[16] + common[:, 6] - common[:, 8]
                aim = np.exp(-0.5 * (np.hypot(lateral, depth) / 0.16) ** 2)
                score += 1.35 * intercept * aim
                self.intercepts += int(score.argmax() != prior and score.max() > score[0] + 0.035)
            pick = int(score.argmax()) if not stop and score.max() > score[0] + 0.035 else 0
            if pick:
                self.adjusted += 1
                action[6:] = bank[pick, 6:]
            if stop:
                # Decelerate from the actual previous target, invalidate the remaining plan.
                action[6:] = before[1:] + np.clip(0.35 * (action[6:] - before[1:]), [-6.0, -9.0], [6.0, 9.0])
                self.cancelled += 1
            if pick or stop:
                carry = list(memory)
                carry[29], carry[30] = map(float, action[6:])
                if stop:
                    carry[31] = -3.0
                memory = tuple(carry)
        self.last = action[5:].copy()
        self.heading = o[13:15].copy()
        return memory
