"""Frozen CTU commands for studying shot physics. Future requests are labels only."""

from hashlib import sha256
from pathlib import Path

from examples import strikes

FILE = Path(__file__).with_suffix(".npz")
SHA256 = "b46c19c4f18e4eae3b93007639a9e0db6197791112e757e0e3f71e4a896cdc3f"
SIGNATURE = {
    "commands": ("<f4", (1584, 5, 8)),
    "wrists": ("<f4", (1584, 5, 4, 4)),
    "ticks": ("i1", (1584, 5)),
}


def load():
    """Load decision zero and up to four later requests, in examples.strikes row order."""
    import numpy as np

    with FILE.open("rb") as f:
        if sha256(f.read()).hexdigest() != SHA256:
            raise ValueError("Restore examples/follow.npz from this commit.")
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            if z.files != list(SIGNATURE):
                raise ValueError("Unexpected continuation tables")
            data = dict(z)
    for key, (dtype, shape) in SIGNATURE.items():
        a = data[key]
        if a.shape != shape or a.dtype != np.dtype(dtype) or not np.isfinite(a).all():
            raise ValueError("Invalid continuation table " + key)
    return data


def path(row, arm, trials, follow):
    """Return (ticks, skater controls, optional substeps) for each available decision.

    The paths reproduce the original requests. Only the first one varies across arms.
    None means that CTU used the command without a per-tick wrist override.
    """
    import numpy as np

    if not (0 <= row < len(trials["obs"]) and 0 <= arm < len(trials["actions"])):
        raise IndexError("Pick a trial row and an arm from the shot table")
    for i, n in enumerate(follow["ticks"][row]):
        if n == 0:
            break
        u = follow["commands"][row, i].copy()
        raw = follow["wrists"][row, i, :n]
        w = raw[:, 1:].copy() if raw[0, 0] else None
        if i == 0 and arm:
            previous = trials["obs"][row, -4:-2]
            swing, pitch = trials["actions"][arm]
            direction = np.sign(u[7] - previous[1])
            aim = u[6:8] + (pitch, swing * direction)
            cap = np.array([14.0, 28.0])
            u[6:8] = np.clip(previous + np.clip(aim - previous, -cap, cap), [-25, -92.5], [80, 92.5])
            if w is not None:
                w[:, 1:] = u[6:8]
        yield int(n), u, w


if __name__ == "__main__":
    trials, follow = strikes.load(), load()
    print("Recorded decisions at offsets 0 to 4", (follow["ticks"] != 0).sum(0))
    for n, u, w in path(0, 0, trials, follow):
        print(n, "ticks, roll/pitch/yaw", u[5:], "per-tick overrides" if w is not None else "held")
