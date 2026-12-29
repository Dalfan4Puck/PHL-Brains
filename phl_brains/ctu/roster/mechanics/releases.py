from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import phl_brains.ctu.roster.mechanics.launch as launch
import phl_brains.ctu.roster.mechanics.launch_motion as move
import phl_brains.ctu.roster.mechanics.measures as measures
import phl_brains.ctu.roster.team.tactics as tactics
import phl_brains.ctu.roster.team.value_flight as value_flight
from phl_brains.ctu.roster.data import flat, length


@dataclass
class Motion:
    index: int
    score: float
    action: tactics.Shot
    commands: np.ndarray
    source: str
    aim: np.ndarray

    def wrist(self, tick, offset):
        n = measures.steps(offset + 1, tick)
        end = int(n.sum())
        if offset < 0 or end > len(self.commands):
            raise ValueError("Outside wind-up")
        return self.commands[end - n[-1] : end, 5:8].copy()


def shots_from_pose(z, lib, search, base, exclude=-1, n=16):
    u, ids = move.propose(z, base, lib, search, count=n, exclude=exclude)
    return (u, ids)


def obstacle(p, v, side, keep):
    """Apparent occlusion by the goalie, observed before the shot is taken."""
    if keep is None:
        return np.ones(len(p), "f")
    goal = keep[4:7]
    goalie_v = keep[11:14]
    depth = side * (goal[2] - p[:, 2])
    dt = (depth / np.maximum(side * v[:, 2], 1.0)).clip(0.0, 1.25)
    keeper_x = goal[0] + goalie_v[0] * np.minimum(dt + 0.1, 0.36)
    cross = p[:, 0] + v[:, 0] * dt
    height = (p[:, 1] + v[:, 1] * dt - 4.905 * dt * dt).clip(0.06, 2.5)
    down = float(keep[20] > 0.5)
    far = np.abs(cross - keeper_x) / (0.56 + 0.29 * down)
    over = (height - 0.56 + 0.23 * down) / (0.69 - 0.2 * down)
    return 1.0 - 0.8 * np.exp(-0.5 * (far**2 + over**2))


def region(z, goalie, probs, weight, mu, std, side_request=None, style="corners"):
    """Compare the full predicted spread, not just the mean impact at the net."""
    n, k = weight.shape
    start, speed, sigma = launch.restore(z, mu, std)
    side = z[12]
    p = start.reshape(-1, 3)
    v = speed.reshape(-1, 3)
    dev = sigma.reshape(-1, 3)
    x, y, eta, valid = value_flight.plane(p, v, np.full(n * k, side, "f"))
    fwd = side * v[:, 2]
    pace = length(flat(v))
    dt = ((measures.PLANE - side * p[:, 2]) / np.maximum(fwd, 1.0)).clip(0.0, 4.0)
    xx = dev[:, 0] ** 2 + (dev[:, 2] * v[:, 0] / np.maximum(fwd, 5.0)) ** 2
    vy = dev[:, 1] ** 2 + (dev[:, 2] * (v[:, 1] - 9.81 * eta.clip(0, 2)) / np.maximum(fwd, 5.0)) ** 2
    sx = np.sqrt(0.13**2 + dt**2 * xx)
    sy = np.sqrt(0.085**2 + dt**2 * vy)
    high = np.where(y < 0.06, 0.065, y)
    lens = obstacle(p, v, side, goalie)

    def density(point, target, radius, scale):
        spread = np.maximum(0.01, radius**2 + scale**2)
        return np.exp(-0.5 * (point - target) ** 2 / spread) * (radius / np.sqrt(spread))

    left = density(x, -1.14, 0.39, sx)
    right = density(x, 1.14, 0.39, sx)
    if side_request is None:
        edge = np.maximum(left, right)
    else:
        edge = left if side_request < 0 else right
    nearbar = density(high, 1.39, 0.24, sy)
    raised = density(high, 1.1, 0.5, sy)
    width = density(x, 0.0, 1.28, sx)
    height = density(high, 0.745, 0.84, np.minimum(sy, 0.28 + np.maximum(y, 0.01)))
    frame = valid * width * height
    hot = valid * edge * (0.7 * raised + 0.3 * nearbar)
    target = np.zeros_like(p[:, [0, 2]]) - flat(p)
    target[:, 1] += side * measures.PLANE
    lateral = (flat(v) * target).sum(1) / (length(target).clip(0.01) * pace.clip(0.01))
    direct = np.maximum(0.0, lateral)
    across = np.abs(target[:, 0] * v[:, 2] - target[:, 1] * v[:, 0]) / length(target).clip(0.15)
    aim = np.exp(-0.5 * (across / 3.0) ** 2) * direct
    angular = aim * (0.48 + 0.52 / (1.0 + length(flat(dev)) * 0.125))
    power = 1.0 / (1.0 + np.exp(-0.32 * (pace - 15.0)))
    if style == "power":
        val = 0.32 * frame * lens + 0.27 * power * direct + 0.63 * angular
    elif style == "centre":
        val = frame * lens + 0.27 * angular
    elif style == "corners":
        val = (0.86 * frame + 2.3 * hot + 0.42 * valid * edge * raised) * lens + 0.18 * angular
    elif style == "direct":
        val = angular + 0.15 * direct
    else:
        raise ValueError("Unknown shot selection rule")
    val = val * (0.68 + 0.32 * power) + 0.048 * direct * power + 0.005
    val = val.reshape(n, k)
    raw = (val * weight).sum(-1)
    quality = 0.12 * probs[:, 0] + 0.88 * probs[:, 1]
    score = quality * raw
    w = weight * (0.78 + 0.22 * val)
    w = w / np.maximum(1e-06, w.sum(-1, keepdims=True))

    def avg(v):
        return (w[..., None] * v).sum(-2)

    m = avg(speed)
    total = np.sqrt(avg((speed - m[:, None]) ** 2 + sigma**2))
    output = avg(start)
    output[:, 1] = np.maximum(0.06, output[:, 1])
    estimate = np.column_stack(
        [x.reshape(n, k)[np.arange(n), w.argmax(1)], y.reshape(n, k)[np.arange(n), w.argmax(1)]]
    )
    delay = (w * mu[..., 6]).sum(1).clip(0.02, 0.44)
    return (score, quality, output, m, delay, total, estimate)


class Launcher:
    @torch.inference_mode()
    def offer(self, z, keys, goalie=None, exclude=-1, count=5, style=None, side=None):
        """No branch, outcome or future input is available at this call."""
        if z.shape != (76,) or abs(z[13]) != 1 or abs(z[12]) != 1:
            raise ValueError("Bad shooter state")
        u, ids = shots_from_pose(z, self.book, self.search, keys[:5], exclude, self.n)
        current = np.broadcast_to(z, (len(u), len(z)))
        pack = launch.prepare(current, u)
        pred = [x.numpy() for x in launch.predict(self.models, *pack)]
        scores, q, origin, vel, delay, sigma, where = region(z, goalie, *pred, side, style or self.style)
        if not np.isfinite(np.c_[scores, q, origin, vel, delay, sigma, where]).all():
            raise ValueError("Nonfinite release forecast")
        options = []
        for j in np.argsort(-scores, kind="stable"):
            if j == 0:
                continue
            if any(
                (
                    length(vel[j] - p.action.velocity) < 1.5
                    and np.mean(np.abs(u[j, :, 6:8] - p.commands[:, 6:8])) < 7.0
                    for p in options
                )
            ):
                continue
            release = tactics.Shot(
                float(q[j].clip(0.0, 1.0)),
                vel[j].copy(),
                origin[j].copy(),
                float(delay[j]),
                sigma[j].copy(),
            )
            human = j <= 4 * self.n
            if human:
                source = "shot" if self.book["kind"][ids[(j - 1) // 4]] else "other"
            else:
                source = "new"
            options.append(Motion(int(j), float(scores[j]), release, u[j], source, where[j].copy()))
            if len(options) >= count:
                break
        info = dict(considered=len(scores) - 1, screened=0, bestQuality=float(q[1:].max()))
        return (options, info)
