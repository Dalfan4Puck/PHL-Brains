from __future__ import annotations

import numpy as np

from phl_brains.ctu.roster.data import blade, board, body_axes, flat, length

DELAY = 3

HISTORY = 24

LAGS = np.array([21, 12, 6, 0], dtype="<i8")

N = 10


def bodies(b):
    """Pack per-frame world quantities for storage and batched transforms."""
    tip, velocity = blade(b)
    xy = flat(b[..., 4:7])
    limit, normal = board(xy.reshape(-1, 2))
    front = body_axes(b)[1]
    stack = np.concatenate(
        (
            b[..., [0, 1, 2]],
            xy,
            flat(b[..., 11:14]),
            front,
            flat(tip),
            flat(velocity),
            b[..., [15, 3, 20]],
            tip[..., 1:2],
            limit.reshape(xy.shape[:-1] + (1,)),
            normal.reshape(xy.shape),
            b[..., [42, 43]],
        ),
        axis=-1,
    )
    if stack.shape[-1] != 22:
        raise ValueError("Player packing mismatch")
    return np.where((b[..., 0] != 0)[..., None], stack, 0.0).astype("f")


def features(poses, pucks, roles, idx):
    """Everything is measured at or before idx. Rotation aligns attack with +Z."""
    if idx.ndim != 1 or np.min(idx) < HISTORY or np.max(idx) >= len(poses):
        raise ValueError("Incomplete team history")
    when = idx[:, None] - LAGS
    rows = poses[when - DELAY]
    xz = rows[..., 3:5]
    v = rows[..., 5:7]
    front = rows[..., 7:9]
    stick = rows[..., 9:11]
    hands = rows[..., 11:13]
    p = pucks[when][:, :, None, :]
    pt = p[..., [0, 2]]
    pv = p[..., [3, 5]]
    role = roles[idx - DELAY]
    team = rows[..., 0:1]
    close = pt - stick
    delta = pt - xz

    def col(a):
        return a[..., None]

    def rel(d):
        return d * team

    def near(d):
        return col(1 / (1 + length(d)))

    normal = rows[..., 18:20]
    heading = (normal * v).sum(-1)
    nodes = np.concatenate(
        (
            rel(xz) / [22.0, 46.0],
            rel(v) / 9,
            rel(front),
            rel(stick - xz) / 2.3,
            rel(hands - v) / 12,
            rows[..., [13]] / 4.0,
            rows[..., 14:17],
            rows[..., [17]] / 7,
            rel(normal),
            col(heading) / 9,
            rel(pt) / [22.0, 46.0],
            rel(pv) / 16,
            p[..., 1:2] + 0 * team,
            p[..., 4:5] / 8 + 0 * team,
            rel(delta) / 8,
            rel(close) / 3,
            near(delta),
            near(close),
            rel(pv - v) / 9,
            rows[..., 1:2],
            rows[..., 20:22],
            (close * front).sum(-1, keepdims=True) / 7,
        ),
        axis=-1,
    )
    present = (rows[:, -1, :, 0] != 0) & (role > 0)
    if not present.any(1).all():
        raise ValueError("Need at least one player")
    nodes = np.where(present[:, None, :, None], nodes, 0.0)
    last = rows[:, -1]
    scene = np.concatenate(
        (last[..., :13], role[..., None], np.broadcast_to(pucks[idx, None, :], (len(idx), N, 6))), -1
    ).astype("f")
    return (np.clip(nodes, -6, 6).astype("f"), scene)


def observed(f, b, roles):
    """Public entry point. Missing slots require zero side and role."""
    if (
        f.shape != (HISTORY + 1, 12)
        or b.shape != (HISTORY + 1, N, 48)
        or roles.shape != (N,)
        or (not np.isfinite(f).all())
        or (not np.isfinite(b).all())
        or (not np.all(np.diff(f[:, 0]) == 1))
        or np.any(np.diff(f[:, [1, 3]], axis=0))
        or np.any(b[:, :, :3] != b[-1:, :, :3])
        or (not np.isin(b[:, :, 0], [-1, 0, 1]).all())
        or (not np.isin(roles, [0, 1, 2, 3]).all())
        or np.any((roles > 0) != (b[-1, :, 0] != 0))
        or np.any((roles == 3) != (b[-1, :, 2] == 1))
    ):
        raise ValueError("Incomplete or incompatible observation")
    return features(bodies(b), f[:, 4:10], np.broadcast_to(roles, b.shape[:2]), np.array([HISTORY]))
