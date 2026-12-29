from __future__ import annotations

import numpy as np
import torch

import phl_brains.ctu.roster.mechanics.measures as measures
from phl_brains.ctu.roster.data import blade, body_axes, flat, length, rot


def project(v, r, f):
    return np.stack(((flat(v) * r).sum(-1), (flat(v) * f).sum(-1), v[..., 1]), -1)


def state(d):
    b = d[..., 12:60]
    p = d[..., 4:7]
    hand = b[..., 1]
    side = b[..., 0]
    right, front = body_axes(b)
    pos = b[..., 4:7]
    vel = b[..., 11:14]
    tip, drift = blade(b)

    def vec(a):
        return project(a, right, front)

    def col(a):
        return a[..., None]

    eta = vec(tip - pos)
    eta[..., 2] = tip[..., 1]
    dp = vec(p - tip)
    roll = b[..., 35] * hand
    rad = np.deg2rad(12.5 * roll)
    shaft = vec(rot(b[..., 25:29], [0.0, 0.0, 1.0]))
    a = vec(rot(b[..., 25:29], [1.0, 0.0, 0.0])) * col(hand)
    up = vec(rot(b[..., 25:29], [0.0, 1.0, 0.0]))
    face = a * col(np.cos(rad)) + up * col(np.sin(rad))
    tangent = vec(drift - d[..., 7:10])
    side_dot = (dp * face).sum(-1)
    across = (tangent * face).sum(-1)
    goal = np.zeros_like(p)
    goal[..., 2] = side * measures.PLANE
    goal[..., 1] = 0.89
    depth = measures.PLANE - p[..., 2] * side
    ux = hand * side
    local = vec(goal - p)
    seen = np.concatenate(
        (
            eta / [2.0, 2.0, 0.26],
            dp / [0.7, 0.7, 0.25],
            vec(vel) / 8.0,
            vec(d[..., 7:10]) / 10.0,
            vec(drift - vel) / 12.0,
            vec(d[..., 7:10] - vel) / 8.0,
            col(b[..., 15] * hand) / 3.0,
            col(b[..., 17]),
            b[..., 19:22],
            col(d[..., 60] / 45.0),
            col(d[..., 61] * hand / 55.0),
            col(roll / 4.0),
            shaft,
            face,
            vec(b[..., 32:35]) * col(hand) / 10.0,
            col(side_dot) * 3.0,
            col(across) / 10.0,
            col(length(dp)),
            col((dp * tangent).sum(-1)) / 4.0,
            col(b[..., 36] * hand),
            col(b[..., 37]),
            col(p[..., 1] / 0.3),
        ),
        axis=-1,
    )
    geom = np.concatenate(
        (
            local[..., :2] / 15.0,
            local[..., :2] / col(length(local).clip(0.1)),
            col(depth) / 16.0,
            col(p[..., 0] * ux) / 9.0,
            front * col(side) * np.stack((hand, np.ones_like(hand)), -1),
            col(right[..., 1] * side),
            col(front[..., 1] * side),
        ),
        axis=-1,
    )
    return (seen.clip(-5, 5).astype("f"), geom.clip(-5, 5).astype("f"))


def canonical(u, hand):
    m = u.copy()
    m[..., 0] *= hand[..., None]
    m[..., 5] *= hand[..., None]
    m[..., 7] *= hand[..., None]
    return m


def extend(s, n):
    return s.unsqueeze(1).expand(-1, n, -1)


def features(s, u):
    """Time-varying reach, closing speed, face opening and free-flight priors."""
    d = u.shape[1]
    t = torch.arange(1, d + 1, dtype=s.dtype, device=s.device)[None, :, None] * 0.01
    pitch = u[..., 6:7].deg2rad()
    yaw = u[..., 7:8].deg2rad()
    roll = u[..., 5:6].mul(12.5).deg2rad()
    span = pitch.cos() * 2.5
    ray = torch.cat([span * yaw.sin() - 0.5, span * yaw.cos() + 0.3], -1)
    speed = s[:, None, 6:8] * 8.0
    stick = s[:, None, :2] * 2.0
    offset = s[:, None, 3:5] * 0.7
    travel = s[:, None, 9:11] * 10.0
    relative = travel - speed
    response = t * s[:, None, 12:14] * 12.0 * (-t / 0.075).exp()
    target = torch.lerp(stick + response, ray, 1.0 - (-t / 0.093).exp())
    puck = stick + offset + t * relative
    delta = target - puck
    impact = (delta.norm(dim=-1, keepdim=True) - 0.11).clamp_min(0.0)
    start = torch.cat((s[:, 25:26] * 4.0, s[:, 23:24] * 45.0, s[:, 24:25] * 55.0), -1)
    scale = u.new_tensor([3.0, 14.0, 22.0])
    change = u[..., 5:] - start[:, None]
    rate = torch.diff(change, dim=1, prepend=torch.zeros_like(change[:, :1]))
    closing = torch.diff(target, dim=1, prepend=stick) * 100.0 - relative
    normal = torch.cat((yaw.cos() * roll.cos(), -yaw.sin() * roll.cos(), roll.sin()), -1)
    along = (delta * normal[..., :2]).sum(-1, keepdim=True)
    cross = (closing * normal[..., :2]).sum(-1, keepdim=True)
    full = torch.cat(
        (
            u[..., :5],
            (u[..., 5:] - u.new_tensor([0.0, 40.0, 0.0])) / u.new_tensor([3.0, 23.0, 40.0]),
            change / scale,
            rate / u.new_tensor([1.0, 2.2, 3.0]),
            ray / 2.0,
            target / 2.0,
            delta * 2.0,
            impact,
            (-3.0 * impact).exp(),
            closing / 12.0,
            normal,
            along * 2.0,
            cross / 12.0,
            (closing * delta).sum(-1, keepdim=True) / 6.0,
            t.expand(len(s), -1, -1) * 4.0,
        ),
        dim=-1,
    )
    prior = torch.zeros((len(s), d, 10), device=s.device, dtype=s.dtype)
    prior[:, :, :2] = target - stick - offset + t * speed
    prior[:, :, 2] = 0.113
    prior[:, :, 3:5] = t * travel
    prior[:, :, 5] = 0.08
    prior[:, :, 6:8] = travel
    prior[:, :, 9:] = impact
    return (full.clamp(-6.0, 6.0), prior[:, 2::3])
