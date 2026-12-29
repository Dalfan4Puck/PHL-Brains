from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.value_flight as mod_team_value_flight
from phl_brains.ctu.roster.data import blade, body_axes

D = {
    "tick": 0,
    "px": 1,
    "py": 2,
    "pz": 3,
    "vx": 4,
    "vy": 5,
    "vz": 6,
    "x": 7,
    "y": 8,
    "z": 9,
    "speedX": 10,
    "speedZ": 11,
    "yaw": 12,
    "faceX": 13,
    "faceZ": 14,
    "disabled": 15,
    "stamina": 16,
    "slide": 17,
    "side": 18,
    "stickX": 19,
    "stickY": 20,
    "stickZ": 21,
    "bladeX": 22,
    "bladeY": 23,
    "bladeZ": 24,
    "eta": 25,
    "slope": 26,
    "gate": 27,
    "height": 28,
    "error": 29,
    "orthogonal": 30,
    "orientation": 31,
    "transition": 32,
    "line": 33,
    "urgent": 34,
    "ordinary": 35,
    "away": 36,
    "close": 37,
    "climb": 38,
    "across": 39,
}

NET = 40.25924

PATH = {"max_eta": 1.28, "min_speed": 6.0, "min_forward": 3.0, "max_distance": 38.0, "max_width": 3.5}


def relevant(p, b):
    """A permissive gate. Preserve steeply angled actual shots and near misses."""
    s = b[..., 0]
    front = -s * p[..., 9]
    distance = s * (p[..., 6] - b[..., 6])
    onside = NET + s * p[..., 6]
    speed = np.hypot(p[..., 7], p[..., 9])
    x = p[..., 4] + p[..., 7] * onside / np.maximum(0.1, front)
    return (
        (distance > 0.0)
        & (onside > 0.0)
        & (onside < PATH["max_distance"])
        & (speed >= PATH["min_speed"])
        & (front > PATH["min_forward"])
        & (np.abs(x) <= PATH["max_width"])
        & (distance < PATH["max_eta"] * front)
        & (np.abs(b[..., 4]) < 5)
        & (b[..., 2] == 1)
    )


def senses(p, b, command, tick):
    """Vectorized and causal. This function also serves a single keeper on ice."""
    n = len(p)
    if (
        p.shape != (n, 12)
        or b.shape[0] != n
        or b.shape[-1] < 38
        or (command.shape != (n, 12))
        or (not relevant(p, b).all())
    ):
        raise ValueError("Outside goalie window")
    s = b[:, 0]
    cx = s * b[:, 4]
    px = s * p[:, 4]
    forward = -s * p[:, 9]
    vx = s * p[:, 7]
    slope = vx / forward
    reach = NET + s * b[:, 6]
    dist = NET + s * p[:, 6]
    gap = dist - reach
    entry = px + slope * gap - cx
    gate = px + slope * dist
    mag = np.hypot(p[:, 7], p[:, 9])
    h, eta, ok = mod_team_value_flight._travel(gap * (mag / forward), mag, p[:, 8])
    eta = np.where(ok, eta, gap / forward)
    h = np.where(
        ok, (p[:, 5] + h).clip(0.077, 4.0), (p[:, 5] + eta * (p[:, 8] - 4.905 * eta)).clip(0.077, 4.0)
    )
    norm = np.hypot(1.0, slope)
    _, facing = body_axes(b)
    axis = facing * s[:, None]
    stick, v = blade(b)
    offset = stick - b[:, 4:7]
    rate = s * b[:, 11] + s * b[:, 13] * slope
    ok_ = (mag >= 15.15) & (forward >= 4.4) & (eta >= 0.06) & (np.abs(gate) <= 2.17)
    a = np.column_stack(
        (
            tick,
            px,
            p[:, 5],
            dist,
            vx,
            p[:, 8],
            forward,
            cx,
            b[:, 5],
            reach,
            s * b[:, 11],
            s * b[:, 13],
            b[:, 15],
            axis[:, 0],
            axis[:, 1],
            b[:, 3],
            b[:, 17],
            b[:, 20],
            b[:, 1],
            s * offset[:, 0],
            stick[:, 1],
            s * offset[:, 2],
            s * v[:, 0],
            v[:, 1],
            s * v[:, 2],
            eta,
            slope,
            gate,
            h,
            entry,
            entry / norm,
            (-axis[:, 0] * slope + axis[:, 1]) / norm,
            command[:, 3] - b[:, 20],
            ok_,
            np.abs(command[:, 11]) > 0,
            command[:, 3],
            rate * entry < 0.0,
            gap,
            p[:, 8] - 9.81 * eta,
            rate / norm,
        )
    )
    if a.shape != (n, len(D)) or not np.isfinite(a).all():
        raise ValueError("Broken crease sensor")
    return a.astype("f")
