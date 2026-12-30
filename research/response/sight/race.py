"""Optional longer race forecast and a learned wall approach. Local 1v1 only."""

import numpy as np

from phl_brains.ctu import geometry

from ..edge import disk
from .sync import Sync
from .wall import Lane, Wall
from .wall import project as pocket


def lane_hint(model, o, x, z, vx, vz):
    """Where did humans leave skating room for a controlled exit?"""
    a, b = o[13:15]
    world = np.column_stack(((o[11] + b * x - a * z).ravel(), (o[12] + a * x + b * z).ravel()))
    dist, n = geometry.board(world)
    right = (n[:, 0] * b + n[:, 1] * a).reshape(x.shape)
    front = (-n[:, 0] * a + n[:, 1] * b).reshape(x.shape)
    dist = dist.reshape(x.shape)
    tangential = o[10] * (vx * front - vz * right)
    predicted = model(dist, vx * right + vz * front, tangential)
    blend = np.clip((3.1 - dist) / 1.4, 0.0, 1.0)
    need = np.clip(predicted[..., 0] - dist, -1.0, 2.3)
    return right, front, dist, blend, need, predicted


def intercept(model, o, t, px, pz, vx, vz):
    nr, nf, d, strength, offset, _ = lane_hint(model, o, px, pz, vx, vz)
    nudge = offset * strength * np.clip(t / 0.84, 0.0, 1.0)
    return px - nudge * nr, pz - nudge * nf


def on_wall(exits, lane, o, t, x, z, s, c, r, f, px, pz, pr, pf, carrier):
    nr, nf, d, amount, want, pred = lane_hint(lane, o, px, pz, pr, pf)
    cue = amount[:, 0].max()
    if cue == 0.0:
        return None
    v = pocket(o, x, z, s, c, r, f, px, pz, pr, pf)
    u = exits(v)
    probability, short, hold, active, run, collision, stop, speed, clear, drive, out = np.moveaxis(u, -1, 0)
    exit_score = (
        1.25 * drive
        + 0.62 * run
        + 0.45 * active
        + 0.53 * out
        + 0.36 * hold
        + 0.36 * short
        + 0.34 * probability
        + 0.59 * speed
    )
    exit_score -= 0.59 * collision + 0.77 * stop
    q = exit_score.mean(0) - 0.41 * exit_score.std(0)
    q -= np.median(q, axis=1)[:, None]
    # Distribution shifts rapidly once the hand is in contact. Give most
    # weight to the first states, still informed by the measured puck path.
    close = np.clip((4.2 - np.median(np.hypot(v[:, :, 0], v[:, :, 1]), axis=1)) / 0.9, 0.0, 1.0)
    weights = np.array([0.49, 0.34, 0.13, 0.04]) if carrier else np.array([0.09, 0.20, 0.33, 0.38])
    skill = ((weights * close)[:, None] * q * amount).sum(0)
    # Before the pickup, account for the runway still needed. Compare
    # body clearance at the end of the projected skate and a short coast.
    toward = v[:, :, 2] * v[:, :, 6] + v[:, :, 3] * v[:, :, 7]
    near = v[:, :, 8]
    remaining = near - 0.21 * toward
    target = pred[:, :, 0]
    cost = np.abs(near - target) * 0.34 + np.abs(remaining - pred[:, :, 3]) * 0.31
    cost += 0.45 * np.maximum(0.0, 0.83 - remaining)
    error = (cost * amount * np.array([0.04, 0.12, 0.28, 0.56])[:, None]).sum(0)
    return (0.90 if carrier else 1.11) * skill - (0.38 if carrier else 0.77) * (error - np.median(error))


def race(o, t, x, z, s, c, r, f, w, lane):
    """Estimate the time a moving puck can enter each candidate's reachable area.

    Forecast the skater under a key choice for half a second with the CTU network.
    Then project the puck up to four seconds counting from now. In that extension
    a skater keeps part of their velocity while accelerating toward a meeting point.
    The initial rotation and velocity limit the area they can still reach in time.
    Every decision is re-planned from a new view.
    """
    dt = np.arange(0.0, 3.55, 0.11)[:, None]
    px, pz, pr, pf, y, _ = disk(o, dt + t[-1, :1])
    if lane is not None:
        px, pz = intercept(lane, o, dt + t[-1, :1], px, pz, pr, pf)
    # Changing skates takes time. Continue the current velocity with an
    # exponentially declining weight and spend the rest moving to the puck.
    v = 0.40 * (1.0 - np.exp(-dt / 0.40))
    dx = px - x[-1] - v * (c[-1] * r[-1] + s[-1] * f[-1])
    dz = pz - z[-1] - v * (c[-1] * f[-1] - s[-1] * r[-1])
    turn = np.clip(w[-1], -4.0, 4.0) * 0.14
    forward = s[-1] * dx + c[-1] * dz
    right = c[-1] * dx - s[-1] * dz
    gap = np.hypot(dx, dz)
    cosine = (forward * np.cos(turn) + right * np.sin(turn)) / gap.clip(0.12)
    # A forward reach at first. As the skater turns the reach can move
    # to either side, at a cost when they have to turn all the way around.
    lag = np.exp(-dt / 0.48)
    reach = (1.70 + 8.05 * (dt - v)) - (0.75 + 0.95 * lag) * (1.0 - cosine)
    slack = reach - gap - np.maximum(0.0, y - 0.25) * 1.7
    # Integrate until first plausible arrival. Do not count later crossings again.
    chance = 1.0 / (1.0 + np.exp((-slack / 0.285).clip(-30.0, 30.0)))
    remaining = 1.0 - np.maximum.accumulate(chance, axis=0)
    eta = 0.11 * remaining.sum(axis=0) + remaining[-1] * np.maximum(0.0, -slack[-1]) / 8.0
    return np.median(eta) - eta


def free(o):
    return min(o[88], o[136], o[148]) > 1.15 and o[18] < 1.05


class Race(Sync):
    require_free = False
    lane = None
    exits = None

    def horizon(self, o):
        return 28.0 if free(o) else 7.3

    def approach(self, o, carrier, merit, risk, path, flight):
        t, x, z, s, c, r, f, w = path
        px, pz, pvr, pvf = flight
        if free(o) and not carrier and o[17] > 2.8:
            feasible = np.hypot(px - x, pz - z).min()
            lead = np.clip((min(o[17], feasible) - 2.7) / 1.95, 0.0, 1.0)
            if lead > 0:
                eta = race(o, t, x, z, s, c, r, f, w, self.lane)
                merit = merit * (1 - 0.86 * lead) + lead * 5.10 * eta
        score = merit - risk
        if (
            self.exits is not None
            and (not self.require_free or free(o))
            and o[36] < 8.0
            and o[17] < 9.5
            and o[18] < 0.32
        ):
            correction = on_wall(self.exits, self.lane, o, t, x, z, s, c, r, f, px, pz, pvr, pvf, carrier)
            if correction is not None:
                score += correction
        return score


class Rail(Race):
    def __init__(self, who, folder, refit=False):
        super().__init__(who, folder, refit)
        self.exits = Wall(folder / "wall-1.npz", refit)
        self.lane = Lane(folder / "lane1.npz", refit)


class Guard(Rail):
    """Use the learned wall prior only when its free-flight assumption still holds."""

    require_free = True
