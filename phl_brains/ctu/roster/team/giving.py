from __future__ import annotations

import numpy as np

from phl_brains.ctu.roster.data import blade, body_axes, flat, vector

LIMITS = np.array([[-4.0, -25.0, -92.5], [4.0, 80.0, 92.5]], dtype="<f4")


def local(b, x):
    return vector(flat(x), *body_axes(b))


def context(f, b, grip):
    tip, v = blade(b)
    body = b[..., 4:7]
    speed = b[..., 11:14]
    p = f[..., 4:7]
    vel = f[..., 7:10]
    r = b[..., 1:2]
    return (
        np.concatenate(
            (
                local(b, speed) / 7.0,
                b[..., 15:16] * r / 2.0,
                b[..., 17:18],
                b[..., 19:22],
                local(b, tip - body) * 0.55,
                tip[..., 1:2] * 2.0,
                local(b, v - speed) / 8.0,
                v[..., 1:2] / 7.0,
                local(b, p - tip) * 2.0,
                p[..., 1:2] * 3.0,
                local(b, vel - speed) / 6.0,
                vel[..., 1:2] / 6.0,
                grip / np.array([4.0, 48.0, 58.0], "f"),
            ),
            axis=-1,
        )
        .clip(-4.0, 4.0)
        .astype("f")
    )
