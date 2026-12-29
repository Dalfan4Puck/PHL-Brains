"""Value seven wrist timings from the current state. No access to outcomes at play time."""

import json
import numpy as np
from phl_brains import compile_brain
from phl_brains.runtime import Result
from phl_brains.sensors import FIELDS
from examples.handoff import WRIST, ZERO
from . import ROOT, timing


def features(x):
    hand = x[:, 10]
    px, pz = x[:, 15] * hand + 0.5, x[:, 16] - 0.30
    bx, bz = x[:, 24] * hand + 0.5, x[:, 25] - 0.30
    dx, dz = (x[:, 19] - x[:, 3]) * hand, x[:, 20] - x[:, 4]
    vx, vz = (x[:, 27] - x[:, 3]) * hand, x[:, 28] - x[:, 4]
    r = np.arctan2(px, pz)
    b = np.arctan2(bx, bz)
    goal = np.arctan2((x[:, 30] - x[:, 15]) * hand, x[:, 31] - x[:, 16])
    s, c = np.sin(r), np.cos(r)
    features = [
        px,
        pz,
        bx,
        bz,
        bx - px,
        bz - pz,
        x[:, 29],
        x[:, 18],
        x[:, 26],
        x[:, 21],
        dx,
        dz,
        vx,
        vz,
        dx - vx,
        dz - vz,
        x[:, 3] * hand,
        x[:, 4],
        x[:, 152] * hand,
        x[:, 153],
        x[:, 154],
        x[:, 155],
        x[:, 156] * hand,
        x[:, 157] * hand,
        x[:, 158],
        x[:, 159] * hand,
        r,
        b,
        r - b,
        np.sin(r - b),
        np.hypot(px, pz),
        np.hypot(bx, bz),
        np.hypot(dx, dz),
        dx * c - dz * s,
        dx * s + dz * c,
        vx * c - vz * s,
        vx * s + vz * c,
        np.sin(goal - r),
        np.cos(goal - r),
        np.clip(x[:, 32], 0, 24),
    ]
    for t in (0.10, 0.23):
        px1, pz1 = px + dx * t, pz + dz * t
        features.extend([np.hypot(px1, pz1), np.arctan2(px1, pz1) - b])
    return np.stack(features, 1).astype("f")


def inputs(x):
    h = x[:, 10]
    dx = x[:, 30] - x[:, 15]
    dz = x[:, 31] - x[:, 16]
    # Mirror to the skater's hand. Include change in shooting angle, arc to
    # the goal and the present attack direction, never a future frame.
    aim = np.arctan2(dx * h, dz)
    prev = np.arctan2((dx - 0.15 * x[:, 19]) * h, dz - 0.15 * x[:, 20])
    depth = x[:, 13] * dx + x[:, 14] * dz
    wide = (x[:, 13] * dz - x[:, 14] * dx) * h
    speed = x[:, 13] * x[:, 19] + x[:, 14] * x[:, 20]
    lift = x[:, 26] - x[:, 18]
    side = (x[:, 24] - x[:, 15]) * h
    fore = x[:, 25] - x[:, 16]
    diff = (x[:, 27] - x[:, 19]) * h
    forward = x[:, 28] - x[:, 20]
    xtra = np.column_stack(
        [
            x[:, 13] * h,
            x[:, 14],
            depth,
            wide,
            speed,
            aim,
            prev - aim,
            lift,
            np.arctan2(3.4382 * depth, depth**2 + wide**2 - 1.7191**2),
            np.hypot(side + 0.05 * diff, fore + 0.05 * forward),
            (side * diff + fore * forward) / np.maximum(x[:, 29], 0.08),
            (x[:, 15] * h + 0.5) * fore - (x[:, 16] - 0.30) * side,
            np.hypot(x[:, 24] * h + 0.5, x[:, 25] - 0.3) - np.hypot(x[:, 15] * h + 0.5, x[:, 16] - 0.3),
        ]
    )
    out = np.column_stack([features(x), xtra])
    return np.nan_to_num(out).astype("f")


def grade(p, mode=0):
    (
        own,
        close,
        end,
        last,
        cross,
        swap,
        both,
        span,
        shape,
        hit,
        window,
        early,
        late,
        first,
        settle,
        flip,
        slip,
        snap,
        safe,
        contact,
        pace,
        stay,
    ) = np.moveaxis(p, -1, 0)
    v = (
        1.35 * own
        + 0.42 * close
        + 0.75 * end
        + 0.22 * last
        + 0.56 * cross
        + 0.13 * swap
        + 0.20 * both
        + 0.19 * span
    )
    v += (
        0.26 * shape
        + 0.12 * pace
        + 0.2 * first
        + 0.20 * settle
        - 0.52 * flip
        - 0.13 * slip
        - 0.13 * snap
        + 0.26 * safe
        + 0.15 * stay
    )
    ready = 0.78 * hit + 0.43 * window + 0.5 * early + 0.29 * late
    if mode == 1:
        v += 0.39 * cross + 0.22 * shape + 0.16 * span
    if mode == 2:
        v += 0.9 * ready + 0.16 * first
    if mode == 3:
        v += 1.50 * ready - 0.23 * cross - 0.1 * shape
    if mode == 4:
        v += 0.38 * end + 0.35 * close + 0.25 * first - 0.22 * slip - 0.21 * snap
    return v + 0.42 * ready


def predict(nets, x):
    out = []
    for d in nets:
        y = np.clip((x - d["mu"]) / d["sd"], -4, 4)
        for i in (0, 2, 4, 6):
            y = y @ d[f"{i}.weight"].T + d[f"{i}.bias"]
            if i < 6:
                y *= 1 / (1 + np.exp(-np.clip(y, -37, 37)))
        out.append(1 / (1 + np.exp(-np.clip(y.reshape(len(x), 7, 22), -37, 37))))
    return np.stack(out)


def pick(p, k=0):
    r = grade(p, k)
    return (r.mean(0) - 0.23 * r.std(0)).argmax(1)


def loadset():
    # Same wrist motors as the licensed example players. Use sport drills
    # across all distances so the coach can learn when each motor is useful.
    def entry(name):
        m = json.loads((ROOT.parent / f"{name}.brain.json").read_bytes())
        if name == "cradle":
            for rule in m["rules"][-2:]:
                rule["when"] = 1
        else:
            m["rules"][-1]["when"] = [">", "mem.6", 0]
            m["memory"]["6"] = ["max", 0, ["-", "mem.6", 1]]
        return compile_brain(json.dumps(m))

    return entry("cradle"), entry("tempo")


def motor(x, c, h, actor, kind, age):
    # Keep kinematic limits at every transition. The network decides on a
    # closed-loop response, repeating the read of the current puck each frame.
    a, b = actor
    base = a.step(x, c)
    delay, span, side = kind
    phase = age - delay
    if phase in (0, span) and span:
        sx = x["stick.right"] * x["hand"] + 0.5
        sy = x["stick.ahead"] - 0.3
        px = x["puck.right"] * x["hand"] + 0.5
        py = x["puck.ahead"] - 0.3
        sign = (1 if px * sy > py * sx else -1) * side
        h = (*h[:5], float(sign), float(span), h[7])
    shot = b.step(x, h)
    out = shot.controls if h[6] > 0 else base.controls
    old = np.array([h[7], h[3], h[4]])
    demand = [out[k] for k in ("roll", "pitch", "yaw")]
    speed = np.array([1.0, 11.5, 17.0])
    inp = old + np.clip(demand - old, -speed, speed)
    inp = np.clip([round(inp[0]), inp[1], inp[2]], [-4, -12, -92.5], [4, 70, 92.5])
    u = list(shot.memory)
    u[2] = 8.0
    u[3], u[4], u[7] = float(inp[1]), float(inp[2]), float(inp[0])
    return inp, base.memory, tuple(u)


def choices():
    return [(0, 0, 1), (0, 18, 1), (4, 18, 1), (8, 18, 1), (0, 15, 1), (0, 20, 1), (1, 18, -1)]


class Transfer:
    rules = (1,)

    def __init__(self, mode="active"):
        self.mode = mode
        self.actors = loadset()
        self.nets = timing()
        self.options = choices()

    def select(self, x, m):
        if self.mode == "always":
            return 1
        if self.mode == "fast":
            return 4
        if self.mode == "wide":
            return 5
        o = np.array([x[k] for k in FIELDS], "f")
        o[-3:] = m[7], m[3], m[4]
        p = predict(self.nets, inputs(o[None]))
        style = {"active": 1, "speed": 2, "shot": 3, "keep": 4}.get(self.mode, 0)
        return int(pick(p, style)[0])

    def step(self, x, m=ZERO):
        h = m[:8]
        body = m[8:16] if len(m) > 8 else ZERO
        pick, left = map(int, m[16:18]) if len(m) > 8 else (0, 0)
        if x["fallen"] or x["stick.gap"] > 1.38 or x["puck.height"] > 0.46 or x["puck.distance"] > 3.15:
            left = 0
        if left <= 0 and x["close_control"] and not x["fallen"] and x["puck.height"] < 0.32:
            pick = self.select(x, h)
            left = 26
            h = (*h[:5], 0.0, 0.0, h[7])

        own = left > 0
        if own:
            inp, body, h = motor(x, body, h, self.actors, self.options[pick], 26 - left)
            left -= 1
        else:
            old = [h[7], h[3], h[4]]
            want = [x["base." + k] for k in ("roll", "pitch", "yaw")]
            inp = old + np.clip(np.subtract(want, old), [-1, -10, -15], [1, 10, 15])
            h = (
                x["attack_right"],
                x["attack_ahead"],
                9.0,
                float(inp[1]),
                float(inp[2]),
                0.0,
                0.0,
                float(inp[0]),
            )
        out = {k[5:]: x[k] for k in FIELDS[-8:]}
        out.update(zip(("roll", "pitch", "yaw"), map(float, inp)))
        return Result(out, tuple(h) + tuple(body) + (float(pick), float(left)), WRIST, (1,) if own else ())
