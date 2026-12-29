"""Local ice geometry, body coordinates and initial stick angles."""

import numpy as np

NET = 40.25924


def rot(q, v):
    v = np.asarray(v, "f")
    t = 2 * np.cross(q[..., :3], v)
    return v + q[..., 3:4] * t + np.cross(q[..., :3], t)


def flat(v):
    return v[..., (0, 2)]


def length(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v / np.maximum(length(v)[..., None], 0.0001)


def vector(v, right, forward):
    return np.stack([(v * right).sum(-1), (v * forward).sum(-1)], -1)


def body_axes(b):
    front = unit(flat(rot(b[..., 7:11], [0.0, 0.0, 1.0])))
    right = front[..., [1, 0]] * np.array([1.0, -1.0], "f") * b[..., 1, None]
    return right, front


def blade(b):
    # A point near the centre of the working blade rather than the wrist.
    # The rigid body velocity includes the rotation around its origin.
    v = rot(b[..., 25:29], [0.0, 0.118, 1.328])
    return b[..., 22:25] + v, b[..., 29:32] + np.cross(b[..., 32:35], v)


def board(x):
    # Distance to the actual rounded rail and its outward normal.
    center = x - np.clip(x, np.array([-9.0, -33.0], "f"), np.array([9.0, 33.0], "f"))
    inside = (center == 0.0).all(-1)
    h = np.abs(x) - np.array([9.0, 33.0], "f")
    d = 13.5 - np.minimum(h.max(-1), 0.0) - length(center)
    near = np.where((h[:, 0] > h[:, 1])[:, None], np.array([[1.0, 0.0]], "f"), np.array([[0.0, 1.0]], "f"))
    n = np.where(inside[:, None], near * np.where(x < 0, -1.0, 1.0), unit(center))
    return d, n.astype("f")


def estimate(p):
    x, z = p[:2] * 2.0 + np.array([0.5, -0.30])
    p = np.rad2deg(np.arccos(np.clip(np.hypot(x, z) / 2.50, 0.0, 1.0)))
    y = np.rad2deg(np.arctan2(x, z))
    return np.array([np.clip(p, -25, 80), np.clip(y, -92.5, 92.5)], "f")
