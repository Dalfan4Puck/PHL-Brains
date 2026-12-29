"""Evaluate a moving shot under the same constraints as the unranked 1v1 film.

Use offer() for the geometric question and choose() for a full decision.
All functions are causal. A positive estimate is a hypothesis to test in CTU.
"""
from dataclasses import dataclass
import math

import numpy as np

from phl_brains.sensors import FIELDS

from . import ROOT, _read, _sigmoid, features
from .motion import _family

WEIGHTS = "2f415c5e8af6def22a47568966c352d4487a8b14683052719dcbe4e68193fb69"


MIXED = "3e36585672369bdb3d45870af64c99694eaec2552c44ccf94a9fe89d967186ea"
STEERING = "9e9733bc0286ca53e56fa7e2e087b276f63f3c90075dcced2b5afd403dac9f28"


def data():
    """Measured shot choices from reconstructed shooting and carrying poses."""
    return _read(ROOT / "steering.npz", STEERING, {
        "obs": ("<f4", (2524, 160)), "arms": ("<f4", (2524, 22, 13, 3)),
        "outcomes": ("<f4", (2524, 22, 13)), "spin": ("<f4", (2524,)),
        "game": ("<i4", (2524,)), "source": ("<i4", (2524,)),
    })


def weights(version="film"):
    dims = (108, 192, 192, 192, 29)
    schema = {name: ("<f4", (6, dims[0])) for name in ("mu", "sd")}
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        schema[f"{2*i}.weight"] = ("<f4", (6, b, a))
        schema[f"{2*i}.bias"] = ("<f4", (6, b))
    if version == "mixed":
        return _read(ROOT / "mixed.npz", MIXED, schema)
    if version == "film":
        return _read(ROOT / "moving.npz", WEIGHTS, schema)
    raise ValueError("Choose film or mixed")


def offer(x):
    """Can we start a swing now? x is a dictionary from ctu.skater.view.

    Use a fresh offer only while the specialist is idle. The sensor for
    stick.gap includes vertical distance. The angle differences are signed.
    """
    if not (x["close_control"] and not x["fallen"] and x["stick.gap"] < 0.66
            and x["puck.height"] < 0.29 and 4.25 < x["goal.distance"] <= 21.5
            and x["goal.ahead"] > 0.75):
        return False
    hand = x["hand"]
    side = 1 if x["goal.right"] < x["puck.right"] else -1
    px, pz = (x["puck.right"] + 0.5 * hand) * side, x["puck.ahead"] - 0.3
    bx, bz = (x["stick.right"] + 0.5 * hand) * side, x["stick.ahead"] - 0.3
    phi = math.atan2((x["goal.right"] - x["puck.right"]) * side, x["goal.ahead"] - x["puck.ahead"])
    a = math.atan2(px, pz)
    return 0.98 < a - phi < 2.0 and math.atan2(bx, bz) - a > 0.055 and 1.2 < math.hypot(px, pz) < 2.42


def proposals(obs):
    """Two families of 384 loaded strokes, including two shorter windups."""
    rng = np.random.default_rng(52310)
    offsets = rng.normal(size=(384, 9))
    offsets[:, 0] -= rng.uniform(0.30, 1.50, len(offsets))
    offsets[:, 1] *= 1.23
    offsets[:, 3] *= 1.12
    offsets[:3] = 0
    offsets[:3, 0] = (0, -1.45, -2.3)
    return np.concatenate([_family(obs, offsets, wide) for wide in (True, False)])


def inputs(o, paths, spin):
    """Add current steering, relative blade velocity and a short projection.

    spin is the estimated body rotation in radians per second. The projection
    blends it with the steering request. Nothing here reads future skating.
    """
    sign = np.where(o[:, 30] < o[:, 15], 1.0, -1.0).astype("f")
    side = sign * o[:, 10]
    w = spin * sign
    gx, gz = (o[:, 30] - o[:, 15]) * sign, o[:, 31] - o[:, 16]
    phi = np.arctan2(gx, gz)
    px, pz = o[:, 15] * sign, o[:, 16]
    dx, dz = (o[:, 19] - o[:, 3]) * sign, o[:, 20] - o[:, 4]
    da, db = (o[:, 27] - o[:, 3]) * sign, o[:, 28] - o[:, 4]
    current = np.stack([
        o[:, 3] * sign, o[:, 6], o[:, 7], o[:, 8], o[:, 18], o[:, 21],
        o[:, 152] * sign, o[:, 153], o[:, 155], o[:, 156],
        da, db, o[:, 20], o[:, 19] * sign, dx - da, dz - db, w,
        dx * np.cos(phi) - dz * np.sin(phi), dx * np.sin(phi) + dz * np.cos(phi),
        np.arctan2(gx * o[:, 14] - gz * o[:, 13] * sign, gz * o[:, 14] + gx * o[:, 13] * sign),
    ], axis=1)
    t = (np.arange(9, dtype="f") + 0.55) / 30
    turn = (0.58 * w + 0.42 * o[:, 152] * sign * 1.25)[:, None] * t
    x = px[:, None] + dx[:, None] * t
    z = pz[:, None] + dz[:, None] * t
    right = x * np.cos(turn) - z * np.sin(turn) + 0.5 * side[:, None]
    ahead = x * np.sin(turn) + z * np.cos(turn) - 0.3
    yaw = np.degrees(np.arctan2(right, ahead))
    pitch = np.degrees(np.arccos(np.clip(np.hypot(right, ahead) / 2.5, 0.12, 1)))
    err = paths[..., :9, 2] * sign[:, None, None] - yaw[:, None, :]
    height = paths[..., :9, 1] - pitch[:, None, :]
    scale = np.array([10, 10, 14, 16, 18, 20, 22], "f")
    cross = np.exp(-0.5 * (err[..., 1:8] / scale) ** 2)
    repeated = np.broadcast_to(current[:, None], paths.shape[:2] + (current.shape[1],))
    return np.concatenate((features(o, paths), repeated, height[..., 1:8], cross, err[..., 2:7]), -1).astype("f")


def predict(x, nets):
    """Returns six sets of 22 classification scores and seven estimates."""
    outputs = []
    for j in range(len(nets["mu"])):
        y = np.clip((x - nets["mu"][j]) / nets["sd"][j], -5, 5)
        for i in (0, 2, 4, 6):
            y = y @ nets[f"{i}.weight"][j].T + nets[f"{i}.bias"][j]
            if i < 6:
                y *= _sigmoid(y)
        y[..., :22] = _sigmoid(y[..., :22])
        outputs.append(y)
    return np.stack(outputs)


def value(z):
    """Try changing the placement and timing preferences here."""
    c = np.moveaxis(z, -1, 0)
    on, placed, fast = c[2:5]
    near, fast_placed, quick, lift = c[9], c[10], c[11], c[14]
    center, box, high_miss, edge, elevated_edge, early = c[15:21]
    tick, speed, blade = c[22], c[23], c[26]
    base = (1.3 * on + 0.60 * placed + 1.15 * fast + 0.35 * fast_placed + 0.35 * quick
            + 0.08 * near + 0.09 * box + 0.055 * speed - 0.11 * high_miss)
    shape = (0.50 * placed + 0.6 * fast_placed + 0.52 * edge + 0.45 * lift + 0.28 * elevated_edge
             - 0.25 * center + 0.59 * quick + 0.15 * early - 0.071 * abs(tick + 0.55))
    return base + shape - 0.17 * np.maximum(0, blade - 1.6)


@dataclass(frozen=True)
class Choice:
    index: int
    swing: np.ndarray
    on: float
    placed: float
    fast_on: float
    tick: float
    speed: float

    @property
    def accepted(self):
        return self.on >= 0.48 or self.fast_on >= 0.25


def choose(x, previous_axes, previous_wrist, nets):
    """Score one pose. Call offer() first to restrict this to shooting chances.

    previous_axes is (attack_right, attack_ahead) one decision ago.
    previous_wrist is (roll, pitch, yaw) actually requested one decision ago.
    """
    obs = np.array([x[k] for k in FIELDS], dtype=float)
    obs[157:] = previous_wrist
    spin = 30 * (previous_axes[0] * x["attack_ahead"] - previous_axes[1] * x["attack_right"])
    if not np.isfinite(obs).all() or not math.isfinite(spin):
        raise ValueError("Expected finite observations and previous commands")
    paths = proposals(obs)
    batch = inputs(obs[None].astype("f"), paths[None], np.array([spin], "f"))
    index, mean = select(batch, obs[None], paths[None], nets)
    j = int(index[0])
    p = mean[0, j]
    return Choice(j, paths[j], *map(float, (p[2], p[3], p[4], p[22] * 4 + 18, p[23] * 11 + 25)))

def select(batch, obs, paths, nets):
    """Rank one bank per pose. Read the outcomes only after choosing."""
    pred = predict(batch, nets)
    scores = value(pred)
    mean = pred.mean(axis=0)
    score = scores.mean(axis=0) - 0.32 * scores.std(axis=0)
    yaw = paths[:, :, :9, 2].astype(float)
    before = np.broadcast_to(obs[:, None, 159:160], yaw.shape[:2] + (1,))
    dy = np.diff(np.concatenate((before, yaw), axis=-1), axis=-1)
    flips = (dy[..., :-1] * dy[..., 1:] < 0) * np.minimum(abs(dy[..., :-1]), abs(dy[..., 1:]))
    score -= 0.028 * np.maximum(0, flips - 1.25).sum(axis=-1)
    score -= 0.12 * np.maximum(mean[..., 26] - 1.6, 0)
    return np.argmax(score, axis=1), mean


def replay(version):
    """Compare model choices on exactly the same bank of 22 measured outcomes."""
    d = data()
    keep = d["game"] >= 85
    obs, paths = d["obs"][keep], d["arms"][keep]
    x = inputs(obs, paths, d["spin"][keep])
    idx, _ = select(x, obs, paths, weights(version))
    outcomes = d["outcomes"][keep]
    return d["source"][keep], idx, outcomes[np.arange(len(idx)), idx]


def main():
    from . import measure

    print("G85–89 development poses · 22 measured swings per pose · no offer filter")
    for version in ("film", "mixed"):
        src, idx, rows = replay(version)
        for k, name in [(1, "shot"), (2, "carry")]:
            print(version, name, measure(rows[src == k]))


if __name__ == "__main__":
    main()
