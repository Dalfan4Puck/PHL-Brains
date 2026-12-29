"""A synthetic 1v0 shooting lab. NumPy suffices to compare complete motions offline.

The player sees the current sensors and its own proposed commands. Future
outcomes and the simulator's reset state belong only to the evaluator.
"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).parent
SHOTS = "ddc41c2283eb07da11f077c487c1b68339170fee9785d96840d9fde9ca568ce0"
WEIGHTS = "cc543ad5fe04540ed7ce30d53b25c631276d1379829a44b7435e77f1f3011eaa"
TABLE = {
    "split": ("i1", (1152, 2)),
    "obs": ("<f4", (1152, 160)),
    "arms": ("<f4", (1152, 24, 13, 3)),
    "outcomes": ("<f4", (1152, 24, 13)),
    "pose": ("<f4", (1152, 69)),
}
ARCH = {"mu": (6, 69), "sd": (6, 69)}
for i, (n, m) in enumerate(((69, 160), (160, 160), (160, 160), (160, 15))):
    ARCH[f"{2 * i}.weight"] = (6, m, n)
    ARCH[f"{2 * i}.bias"] = (6, m)


def _read(file, digest, signature):
    import numpy as np

    raw = file.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Restore {file.name} from the current commit")
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        if z.files != list(signature):
            raise ValueError("Unexpected release tables")
        data = dict(z)
    for key, (dtype, shape) in signature.items():
        a = data[key]
        if a.shape != shape or a.dtype != np.dtype(dtype) or not np.isfinite(a).all():
            raise ValueError(f"Bad release array {key}")
        a.flags.writeable = False
    return data


def load():
    return _read(ROOT / "shots.npz", SHOTS, TABLE)


def weights():
    signature = {k: ("<f4", shape) for k, shape in ARCH.items()}
    return _read(ROOT / "weights.npz", WEIGHTS, signature)


def features(obs, arms):
    """Mirror both hands into the direction of a shot. No labels or start IDs."""
    import numpy as np

    if obs.ndim != 2 or obs.shape[1] != 160:
        raise ValueError("Supply one row of 160 fields per start")
    if arms.ndim != 4 or arms.shape[0] != len(obs) or arms.shape[2:] != (13, 3):
        raise ValueError("Expected (starts, options, 13, 3) proposed wrist commands")
    # The shoulder sits half a metre to the side. Use the direction to the
    # target from the puck to choose a common sign across both shooting faces.
    side = np.where(obs[:, 30] < obs[:, 15], 1.0, -1.0).astype("f")
    hand = obs[:, 10]
    px = (obs[:, 15] + 0.5 * hand) * side
    pz = obs[:, 16] - 0.30
    bx = (obs[:, 24] + 0.5 * hand) * side
    bz = obs[:, 25] - 0.30
    a, b = np.arctan2(px, pz), np.arctan2(bx, bz)
    phi = np.arctan2((obs[:, 30] - obs[:, 15]) * side, obs[:, 31] - obs[:, 16])
    tx, tz = (obs[:, 19] - obs[:, 3]) * side, obs[:, 20] - obs[:, 4]
    current = np.stack([
        hand * side, obs[:, 4], obs[:, 154], obs[:, 157] * side, obs[:, 158], obs[:, 159] * side,
        a, b, a - b, phi, a - phi, np.hypot(px, pz), np.hypot(bx, bz), obs[:, 26], obs[:, 29],
        obs[:, 32], obs[:, 23], bx - px, bz - pz, tx, tz, tx * np.cos(a) - tz * np.sin(a),
        tx * np.sin(a) + tz * np.cos(a),
    ], axis=-1)
    roll, pitch, yaw = np.moveaxis(arms, -1, 0)
    roll, yaw = roll * side[:, None, None], yaw * side[:, None, None]
    # Where would the puck be at constant relative velocity? Use the current
    # reading only. The first nine commands cover the intended contact.
    t = (np.arange(9, dtype="f") + 0.5) / 30
    theta = np.arctan2(px[:, None] + t * tx[:, None], pz[:, None] + t * tz[:, None])
    offset = yaw[..., :9] - np.degrees(theta[:, None, :])
    aim = np.take(yaw, [2, 4, 5, 6], axis=-1) - np.degrees(phi[:, None, None] + np.pi / 2)
    motions = np.concatenate((
        roll[..., 1:9], pitch[..., :9], offset, aim,
        np.diff(offset, axis=2), np.diff(pitch[..., :9], axis=2),
    ), axis=-1)
    repeated = np.broadcast_to(current[:, None], motions.shape[:2] + (current.shape[-1],))
    return np.concatenate((repeated, motions), axis=-1).astype("f")


def _sigmoid(x):
    import numpy as np

    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def predict(obs, arms, nets):
    """Each member returns ten probabilities and five scaled estimates."""
    import numpy as np

    x = features(obs, arms)
    outputs = []
    for j in range(len(nets["mu"])):
        y = np.clip((x.reshape(-1, 69) - nets["mu"][j]) / nets["sd"][j], -6, 6)
        for i in (0, 2, 4, 6):
            y = y @ nets[f"{i}.weight"][j].T + nets[f"{i}.bias"][j]
            if i < 6:
                y *= _sigmoid(y)
        y[:, :10] = _sigmoid(y[:, :10])
        outputs.append(y.reshape(*x.shape[:2], 15))
    return np.stack(outputs)


def value(z):
    """One training objective. Try a different weighting and report each outcome."""
    import numpy as np

    _, shot, on, placed, fast_on, fast, _, _, _, near, tick, speed, _, _, blade = np.moveaxis(z, -1, 0)
    return (1.1 * on + 0.48 * placed + 2.5 * fast_on + 0.065 * fast + 0.12 * near
            + 0.07 * shot + 0.042 * speed - 0.09 * np.maximum(0, blade - 1.65)
            - 0.036 * np.maximum(tick, 0))


def choose(obs, arms, nets):
    """Pick one arm per start. Neither outcomes nor the reset state are arguments."""
    import numpy as np

    return np.argmax(value(predict(obs, arms, nets).mean(axis=0)), axis=1)


def measure(rows):
    """Count misses in the denominator. Medians cover the shots on target."""
    import numpy as np

    on = rows[:, 2] > 0
    fast = on & (rows[:, 5] >= 32)
    n = int(on.sum())

    def median(k):
        return round(float(np.median(rows[on, k])), 2) if n else None

    return dict(starts=len(rows), shots=int(rows[:, 1].sum()), on=n,
                placed=int(rows[:, 3].sum()), fast_on=int(fast.sum()),
                fast_placed=int((fast & (rows[:, 3] > 0)).sum()),
                mps_on=median(5), contact_ms_on=10 * median(7) if n else None)


def score(outcomes, choices):
    """Score exactly one integer choice per start, preserving all attempts."""
    import numpy as np

    choices = np.asarray(choices)
    if (choices.shape != (len(outcomes),) or choices.dtype.kind not in "ui"
            or np.any(choices < 0) or np.any(choices >= outcomes.shape[1])):
        raise ValueError("Pick one available swing per start")
    return measure(outcomes[np.arange(len(choices)), choices])
