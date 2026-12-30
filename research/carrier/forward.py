"""Learn the next puck and blade positions conditioned on the proposed command."""

from pathlib import Path

import numpy as np

from examples.craft import contact

# Instant contact, immediate control, later control, impulse without recovery, possible shot.
BINARY = 5
# Displacements of blade and puck in the next body frame, change of speed, blade height.
SCALE = np.array([0.25, 0.18, 0.3, 0.26, 10, 0.15], "f")


def state(o, prev, previous, command):
    """One call works for a batch of training examples or alternate current commands."""
    hand = o[:, 10]
    p = o[:, 15:17]
    blade = o[:, 24:26]
    f = contact.inputs(o[:, :41], prev, previous, command)
    elapsed = np.where(np.rint(o[:, 0] * 30).astype("i8") % 3 == 1, 0.04, 0.03)
    pvel = o[:, 19:21] - o[:, 3:5]
    bvel = o[:, 27:29] - o[:, 3:5]
    spin = prev[:, 0] * o[:, 14] - prev[:, 1] * o[:, 13]
    difference = (p - blade) * np.c_[hand, np.ones(len(o))]
    v = (pvel - bvel) * np.c_[hand, np.ones(len(o))]
    near = np.sum(difference * v, axis=1) / np.maximum(0.01, np.linalg.norm(difference, axis=1))
    miss = difference + v * elapsed[:, None]
    stride = command[:, 0] * hand
    return np.column_stack(
        [
            f,
            difference,
            v,
            near,
            miss,
            elapsed,
            spin * hand,
            stride * spin * hand,
            spin * o[:, 3],
            o[:, 7:10],
            o[:, 40],
            o[:, 32].clip(0, 25),
            o[:, 39],
            o[:, 37] * hand,
            o[:, 38],
        ]
    ).astype("f")


def load(path):
    with np.load(Path(path), allow_pickle=False) as z:
        layers = []
        width = len(z["mean"])
        for i in range(4):
            w, b = z[f"w{i}"], z[f"b{i}"]
            if w.ndim != 3 or w.shape[1] != width or b.shape != (w.shape[0], 1, w.shape[2]):
                raise ValueError("Incorrect model shape")
            layers.append((w, b))
            width = w.shape[-1]
        if width != BINARY + len(SCALE) or any(not np.isfinite(z[k]).all() for k in z):
            raise ValueError("Invalid model")
        return z["mean"], z["sd"], layers


def predict(model, x):
    mean, sd, layers = model
    v = np.clip((x - mean) / sd, -5, 5)
    for i, (w, b) in enumerate(layers):
        v = v @ w + b
        if i < 3:
            v = v / (1 + np.exp(-v.clip(-30, 30)))
    v[:, :, :BINARY] = 1 / (1 + np.exp(-v[:, :, :BINARY].clip(-30, 30)))
    v[:, :, BINARY:] *= SCALE
    return v
