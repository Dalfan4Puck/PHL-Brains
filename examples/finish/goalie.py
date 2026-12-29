"""The puck in the air and the house goalie, each in a few lines. Measured in the game, see research/goalie.

Rink axes: x is sideways and out is the distance from the goal line, both as the attacker sees them. Metres and seconds.
"""

import numpy as np

SLOWS, BRAKES, FAST = .379, 8.25, 28.63     # the puck loses this share of its speed per second, far more above FAST
G, ICE = 9.81, .05
STANDS, TURNS = 1.5, 1.4                    # how far out he likes to be, and how far sideways per sine of the puck's angle
HEIGHTS = (.05, .25, .5, .75, 1., 1.25, 1.5)


def fly(way, speed, rise, height, steps=16):
    """Seconds until the puck has gone this far along the ice, and its height there."""
    way, speed, rise, height = np.broadcast_arrays(*(np.asarray(a, float) for a in (way, speed, rise, height)))
    v, u, h, s, t = speed.copy(), rise.copy(), height.copy(), np.zeros(way.shape), np.zeros(way.shape)
    dt = np.maximum(way / np.maximum(speed, 5) * 1.35 / steps, 1e-4)
    seconds, there, on = np.zeros(way.shape), height.copy(), np.ones(way.shape, bool)
    for _ in range(3 * steps):
        total = np.hypot(v, u)
        keep = 1 - dt * (SLOWS + BRAKES * np.maximum(total - FAST, 0) / np.maximum(total, 1e-6))
        v1, u1 = v * keep, u * keep - G * dt
        step, h1 = (v + v1) / 2 * dt, h + (u + u1) / 2 * dt
        low = h1 < ICE
        u1, h1 = np.where(low, -.3 * u1, u1), np.where(low, ICE, h1)
        part = np.clip((way - s) / np.maximum(step, 1e-9), 0, 1)
        seconds, there = np.where(on, t + part * dt, seconds), np.where(on, h + part * (h1 - h), there)
        s, t, v, u, h = s + step, t + dt, v1, u1, h1
        on &= s < way
        if not on.any():
            break
    return seconds, there


def later(goalie, puck, t, w):
    """Where he is and how fast he moves t seconds after this picture of him, if the puck leaves the stick there and then."""
    (x, out, vx, vout), (px, pout) = goalie, puck
    t = np.minimum(t, .5)
    side, back = TURNS * px / np.maximum(np.hypot(px, pout), .5) - x, STANDS - out
    a, b, c, d = w["side"]
    e, f, g, h = w["out"]
    p, q, r = w["pace"]
    m, n = w["back"]
    return (x + (a * vx + c * side) * t + (b * vx + d * side) * t * t, out + (e * vout + g * back) * t + (f * vout + h * back) * t * t,
            p * vx + (q + r * t) * side, m * vout + n * back * t)


def beside(goalie, puck, aim, speed, rise, height):
    """The straight shot from puck to aim on the goal line: how far it passes him, after how long, how fast he drifts toward it, how high."""
    (x, out, vx, vout), (px, pout) = goalie, puck
    dx, dz = aim - px, -np.asarray(pout, float)
    way = np.maximum(np.hypot(dx, dz), 1e-3)
    part = np.clip(((x - px) * dx + (out - pout) * dz) / way ** 2, 0, 1)
    gap = np.hypot(px + part * dx - x, pout + part * dz - out)
    t, high = fly(part * way, speed, rise, height)
    nx, nz = dz / way, -dx / way
    return gap, t, -(vx * nx + vout * nz) * np.sign((x - px) * nx + (out - pout) * nz), high


def beaten(gap, t, drift, high, rule):
    """The chance that a shot on target gets past him."""
    reacts, gains, top, keeps, soft, *covers = rule
    late = np.maximum(t - reacts, 0)
    left = np.abs(gap - keeps * np.clip(drift, -5, 6) * np.minimum(t, .3)) - np.minimum(.5 * gains * late ** 2, top * late)
    return .01 + .97 / (1 + np.exp(-np.clip((left - np.interp(high, HEIGHTS, covers)) / np.exp(soft), -30, 30)))
