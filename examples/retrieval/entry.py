"""Convert learned skating and a handoff to the bounded public forward format."""

import json
from pathlib import Path

import numpy as np
from torch import nn

from phl_brains import compile_brain


def mirror(n):
    return ["*", "hand", n]


def div(n, d):
    return ["/", n, d]


def sub(m, n):
    return ["-", m, n]


def plus(m, n):
    return ["+", m, n]


def mul(m, n):
    return ["*", m, n]


def angle():
    return mirror(mul(30, sub(mul("mem.0", "attack_ahead"), mul("mem.1", "attack_right"))))


def features():
    px = mirror("puck.right")
    py = "puck.ahead"
    d = "puck.distance"
    along = ["max", d, 0.1]
    return [
        div(px, 7),
        div(py, 7),
        div(px, along),
        div(py, along),
        div(d, 9),
        div(["clip", sub(d, 1.78), -2, 3], 2),
        div(["atan2", plus(px, 0.43), sub(py, 0.25)], 1.6),
        div(mirror("vr"), 3),
        div("vf", 6),
        div(angle(), 2),
        div(mirror("puck.vr"), 6),
        div("puck.vf", 6),
        div("puck.closing", 6),
        div(mirror(sub("vr", "puck.vr")), 6),
        div(sub("vf", "puck.vf"), 6),
        "stamina",
        "sprinting",
        "sliding",
        "stopping",
    ]


def weights(model):
    def simple(v):
        return np.round(v.detach().numpy().astype(float), 7).tolist()

    return [
        {"activation": "tanh" if j < 4 else "linear", "weights": simple(m.weight), "bias": simple(m.bias)}
        for j, m in enumerate(model)
        if type(m) == nn.Linear
    ]


def allof(*exprs):
    if len(exprs) == 1:
        return exprs[0]
    i = len(exprs) // 2
    return ["and", allof(*exprs[:i]), allof(*exprs[i:])]


def make(model, *, delay=13, name="Glide"):
    brain = json.loads((Path(__file__).resolve().parent.parent / "stride.brain.json").read_text())
    brain["name"] = name
    brain["network"] = {"inputs": features(), "layers": weights(model)}
    brain["memory"] = {
        "0": "attack_right",
        "1": "attack_ahead",
        "2": ["if", "close_control", delay, ["max", 0, sub("mem.2", 1)]],
    }
    loose = allof(
        [">", "mate1.distance", 105],
        ["<", "puck.speed", 8.5],
        ["not", "fallen"],
        ["not", "close_control"],
        ["<", "mem.2", 0.5],
    )
    controls = dict(
        strafe=mirror("net.0"),
        drive="net.1",
        sprint=plus("net.2", 0.5),
        pivot=plus("net.3", 0.5),
        brake=plus("net.4", 0.5),
    )
    brain["rules"].append({"when": loose, "set": controls})
    return brain


def ready(model):
    b = make(model, delay=9, name="Gather")
    # Prepare a low, quiet blade before an uncontested reception.
    # The existing fine wrist controller retains the battle and carry.
    on = b["rules"][-1]["when"]
    b["memory"].update({"3": "out.pitch", "4": "out.yaw"})

    def ease(axis, begin, goal, rate):
        prev = ["if", "time", "mem." + str(axis), begin]
        return plus(prev, ["clip", sub(goal, prev), -rate, rate])

    b["rules"].append(
        dict(
            when=allof(on, [">", "threat", 1.4], ["<", "puck.height", 0.42]),
            set={
                "pitch": ease(3, "base.pitch", 51, 5),
                "yaw": ease(4, "base.yaw", mirror(12), 7),
                "roll": 0,
            },
        )
    )
    return b


def write(brain, folder):
    path = Path(folder) / (brain["name"].lower() + ".brain.json")
    blob = json.dumps(brain, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    player = compile_brain(blob)
    with path.open("xb") as stream:
        stream.write(blob)
    print(path.name, player.digest, flush=True)
