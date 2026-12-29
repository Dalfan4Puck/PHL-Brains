"""Compare one wrist decision against 15 measured alternatives in isolated CTU shots.

Run python -m examples.strikes. Only NumPy is required. See STRIKES.md for protocol.
"""

from hashlib import sha256
from pathlib import Path

from phl_brains.sensors import FIELDS

FILE = Path(__file__).with_suffix(".npz")
SHA256 = "3a435d010577c7cbe154f57c2071b071d3dab630e9692f81eccb6c79c0aaa241"
GROUP = ("game", "shot", "lead", "decision", "elapsed", "check")
INPUT = FIELDS + ("prev_pitch", "prev_yaw", "prev_attack_right", "prev_attack_ahead")
EVENT = (
    "contact",
    "shot",
    "on",
    "placed",
    "corner",
    "speed",
    "delta_v",
    "tick",
    "x",
    "y",
    "peak_blade",
    "peak_chord",
    "impulse",
    "horizontal",
)
SIGNATURE = {
    "groups": ("<i4", (1584, len(GROUP))),
    "obs": ("<f4", (1584, len(INPUT))),
    "actions": ("i1", (16, 2)),
    "events": ("<f4", (1584, 16, len(EVENT))),
}


def load():
    """Verify the bundled file before reading. Do not accept pickled objects."""
    import numpy as np

    with FILE.open("rb") as f:
        if sha256(f.read()).hexdigest() != SHA256:
            raise ValueError("Unexpected shot data. Restore examples/strikes.npz from this commit.")
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            if z.files != list(SIGNATURE):
                raise ValueError("Expected four tables")
            data = dict(z)
    for key, (dtype, shape) in SIGNATURE.items():
        a = data[key]
        if a.shape != shape or a.dtype != np.dtype(dtype) or not np.isfinite(a).all():
            raise ValueError("Invalid shot table " + key)
    return data


def features(obs):
    """Use only current and prior observations. Mirror left-handed players into one frame."""
    import numpy as np

    def field(name):
        return obs[:, INPUT.index(name)].astype(np.float64)

    hand = field("hand")
    x = field("puck.right")
    z = field("puck.ahead")
    phi = np.arctan2((field("goal.right") - x) * hand, field("goal.ahead") - z)
    return np.column_stack(
        [
            hand * x,
            z,
            field("puck.height"),
            hand * field("puck.vr"),
            field("puck.vf"),
            field("puck.rise"),
            hand * (field("stick.right") - x),
            field("stick.ahead") - z,
            field("stick.height"),
            hand * (field("stick.vr") - field("puck.vr")),
            field("stick.vf") - field("puck.vf"),
            hand * field("base.yaw"),
            field("base.pitch"),
            hand * field("base.roll"),
            hand * (field("base.yaw") - field("prev_yaw")),
            field("base.pitch") - field("prev_pitch"),
            phi,
            field("goal.distance"),
            field("vf"),
            hand * field("vr"),
        ]
    )


def fit(obs, events):
    """Learn paired score differences on fit games. This simple model is a starting point."""
    import numpy as np

    x = features(obs)
    mean, scale = x.mean(0), x.std(0).clip(1e-4)

    def design(f):
        u = ((features(f) - mean) / scale).clip(-3.0, 3.0)
        return np.column_stack([np.ones(len(u)), u, u**2])

    # A fast miss earns nothing. Additional speed matters only inside the projected mouth.
    score = (
        events[:, :, 2] * (1.0 + 0.6 * ((events[:, :, 5] - 18) / 20).clip(0, 1)) + 0.25 * events[:, :, 3]
    )
    delta = score - score[:, :1]
    v = design(obs)
    penalty = np.eye(v.shape[1]) * 400
    w = np.linalg.solve(v.T @ v + penalty, v.T @ delta)

    def choose(inputs):
        prediction = design(inputs) @ w
        prediction[:, 0] = 0.10  # Keep the original when the estimated advantage is small.
        return prediction.argmax(1)

    return choose


def select(events, choices):
    """Score one integer choice per row after the predictions are frozen."""
    import numpy as np

    a = np.asarray(choices)
    if (
        a.shape != (len(events),)
        or a.dtype.kind not in "iu"
        or (a < 0).any()
        or (a >= events.shape[1]).any()
    ):
        raise ValueError("Expected one arm number in 0..15 per start")
    return events[np.arange(len(events)), a]


def report(name, outcomes, original):
    """Print counts against the same denominator. Releases include misses."""
    import numpy as np

    def count(z):
        return int(np.count_nonzero(z))

    hard = outcomes[:, 1] > 0
    on = outcomes[:, 2] > 0
    was_on = original[:, 2] > 0
    speed = float(np.median(outcomes[hard, 5])) if hard.any() else float("nan")
    print(
        f"{name:14} {len(on):5} {count(hard):5} {count(on):4} {count(outcomes[:, 3]):6} "
        f"{count(on & (outcomes[:, 5] >= 32)):5} {speed:7.2f} {count(on & ~was_on):4} {count(was_on & ~on):4}"
    )


def main():
    data = load()
    check = data["groups"][:, GROUP.index("check")].astype(bool)
    obs, z = data["obs"], data["events"]
    choose = fit(obs[~check], z[~check])
    choices = choose(obs[check])
    rows = z[check]
    print(f"Fit on {(~check).sum()} starts. Check on {len(rows)} starts from nine other games.")
    print("policy             n  shot   on placed  fast med m/s gain lost")
    for name, arm in [("original", 0), ("hold", 8), ("swing +5", 14), ("swing -5", 2)]:
        report(name, rows[:, arm], rows[:, 0])
    report("paired ridge", select(rows, choices), rows[:, 0])
    print("On target is a projection. Fast requires on target and at least 32 m/s.")
    print("Gain and lost count changes in projection against the original on the same start.")


if __name__ == "__main__":
    main()
