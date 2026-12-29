"""Convert the learned wrist to one bounded player. No external state is read at play time."""

import json
from pathlib import Path

import numpy as np

from phl_brains import compile_brain

GATHER = Path(__file__).resolve().parents[1] / "gather.brain.json"

# Twelve small adjustments fitted in CTU. See the training notes for the drill.
TUNING = (
    -1.835973,
    0.970912,
    0.791112,
    0.544901,
    -1.020521,
    0.177693,
    0.609388,
    -0.454915,
    -0.351951,
    0.050057,
    0.087949,
    -0.757495,
)


def teacher():
    return json.loads(GATHER.read_bytes())


def build(weights, name="Tempo", settings=TUNING):
    """Keep Gather's first 19 inputs, two hidden layers and original outputs."""
    from examples.retrieval.entry import allof, div, mirror, mul, plus, sub

    def gt(a, b):
        return [">", a, b]

    def lt(a, b):
        return ["<", a, b]

    def when(c, a, b):
        return ["if", c, a, b]

    def ease(old, target, step):
        return ["clip", target, sub(old, step), plus(old, step)]

    v = tuple(float(val) for val in settings)
    if len(v) != 12 or not all(-2.5 <= k <= 2.5 for k in v):
        raise ValueError("Use 12 tuning values in [-2.5, 2.5]")
    b = teacher()
    b["name"] = name
    layers = b["network"]["layers"]
    for row, new in zip(layers[0]["weights"], weights["M"], strict=True):
        row.extend(np.round(new.astype(float), 7).tolist())
    # The three outputs are yaw relative to the puck, pitch in degrees and roll in steps.
    scale = np.array([34.725 * (0.78 + 0.085 * v[0]), 27.949 * (1.14 + 0.09 * v[1]), 4 * (1 + 0.12 * v[9])])
    offset = np.array([0.8 * v[3], 34.95 + 1.0 + 1.3 * v[2], 0.0])
    w = weights["hands.weight"].astype(float) * scale[:, None]
    bias = weights["hands.bias"].astype(float) * scale + offset
    layers[2]["weights"].extend(np.round(w, 7).tolist())
    layers[2]["bias"].extend(np.round(bias, 7).tolist())
    span = 17 + round(1.2 * v[6])
    crossing = 9 + 0.72 * v[5]
    rate = 6.75 + 0.8 * v[7]
    phase = div(sub(span - crossing, "mem.6"), rate)
    x, z = mirror("puck.right"), "puck.ahead"
    tx, tz = mirror("stick.right"), "stick.ahead"
    dx, dz = plus(tx, 0.5), sub(tz, 0.3)
    # Project the current puck-blade separation onto the horizontal face normal.
    separation = sub(mul(sub(x, tx), dz), mul(sub(z, tz), dx))
    side = when(gt(separation, 0), 1, -1)
    extra = [
        1,
        div(tx, 2),
        div(tz, 2),
        div(mirror("stick.vr"), 8),
        div("stick.vf", 8),
        sub(tx, x),
        sub(tz, z),
        ["atan2", dx, dz],
        sub(["hypot", dx, dz], 2),
        ["abs", phase],
        "mem.5",
        phase,
        mul("mem.5", phase),
    ]
    # All of these channels are zero while Gather is deciding how to skate to a loose puck.
    b["network"]["inputs"].extend(mul(gt("mem.2", 3), field) for field in extra)
    go = allof(
        "close_control",
        lt("mem.6", 1.5),
        gt("vf", 2.4),
        gt("goal.distance", 15.5),
        gt("pressure", 2.75),
        gt("threat", 2.2),
        gt("wall.distance", 1.8),
        gt("puck.ahead", 0.6),
        lt("puck.height", 0.25),
    )
    b["memory"]["6"] = when(go, span, ["max", 0, sub("mem.6", 1)])
    b["memory"]["5"] = when(lt("mem.6", 1.5), side, "mem.5")
    b["memory"]["7"] = "out.roll"
    active = allof(
        gt("mem.6", 0),
        gt("mem.2", 3),
        gt("goal.distance", 13.8),
        gt("threat", 1.45),
        gt("wall.distance", 1.2),
        lt("stick.gap", 1.5),
        lt("puck.height", 0.39),
        ["not", "fallen"],
    )
    angle = ["atan2", plus(x, 0.5 + 0.021 * v[10]), sub(z, 0.3 + 0.031 * v[11])]
    yaw = mirror(plus(mul(57.29578, angle), plus("net.5", mul(2.12 + 0.65 * v[4], "mem.5"))))
    controls = dict(
        yaw=ease("mem.4", yaw, 17.0),
        pitch=ease("mem.3", ["clip", "net.6", 20.8 + 2.65 * v[8], 50.0], 11.5),
        roll=ease("mem.7", mirror("net.7"), 1),
    )
    b["rules"].append({"when": active, "set": controls})
    return compile_brain(json.dumps(b, separators=(",", ":"), allow_nan=False))
