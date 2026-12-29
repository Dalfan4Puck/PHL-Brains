"""Read the turns without Puck or PyTorch. A test includes 24 decisions and 80 ticks."""

import numpy as np
from . import ROOT
from examples.release import _read

NAMES = ("pulse", "reach", "delay", "touch")
DIGEST = "43d0280708a1eb3a127c58537bc2e5e0da1e0b6b46dbc14e641e49531f5d9f1c"
TICKS = np.tile([3, 4, 3], 8)
START = np.cumsum(TICKS) - TICKS
BITS = ("custody", "near", "tap", "back", "fore", "rival", "poke")
SCHEMA = {
    "players": ("<f4", (243, 4, 2, 48)),
    "puck": ("<f4", (243, 6)),
    "pre": ("<f4", (243, 2)),
    "defense": ("<f4", (243, 24, 8)),
    "game": ("i1", (243,)),
    "test": ("i1", (32, 3)),
    "obs": ("<f4", (243, 32, 24, 41)),
    "arm": ("<f4", (243, 32, 3)),
    "move": ("<f4", (243, 32, 24, 8)),
    "angle": ("<f4", (243, 32, 24)),
    **{k: ("i1", (243, 32, 80)) for k in BITS},
}


def data():
    return _read(ROOT / "pairs.npz", DIGEST, SCHEMA)


def stable(d):
    """Same opening within 0.0001 for every pair of tests, independent of order."""
    return np.ptp(d["obs"][:, :, 0], axis=1).max(axis=1) < 0.0001


def streak(mask, ticks):
    """Consecutive qualifying time in hundredths. Each element counts through its end."""
    count = np.cumsum(np.broadcast_to(ticks, mask.shape), axis=-1)
    return count - np.maximum.accumulate(np.where(mask, 0, count), axis=-1)


def clocks(d):
    """The two 'before' values are available to a skater at the start of a decision.
    All other values are after the event, for analysis only. Durations in ms.
    """
    z = d["obs"]
    close = z[..., 40] > 0.5
    both = close[..., 1:] & close[..., :-1]
    settled = 10 * streak(
        np.concatenate([np.zeros_like(close[..., :1]), both], axis=-1), np.r_[0, TICKS[:-1]]
    )
    # Compute past heading from past observations. No turn from this decision is used.
    r, f = z[..., 13].astype(float), z[..., 14].astype(float)
    theta = np.arctan2(
        r[..., :-1] * f[..., 1:] - f[..., :-1] * r[..., 1:],
        r[..., :-1] * r[..., 1:] + f[..., :-1] * f[..., 1:],
    )
    rate = 100 * theta * z[..., 1:, 10] / TICKS[:-1]
    before = np.concatenate((np.zeros_like(r[..., :1]), rate), axis=-1)
    return dict(
        close_before=settled,
        rate_before=before,
        rate_after=d["angle"] * 100 / TICKS,
        custody_ms=10 * streak(d["custody"] > 0, 1),
        tap_ms=10 * streak(d["tap"] > 0, 1),
        near_ms=10 * streak(d["near"] > 0, 1),
    )


def measures(d):
    z = d["obs"]
    roll = np.diff(d["move"][..., 5], axis=-1)
    swing = np.diff(z[..., 24], axis=-1)
    sharp = (swing[..., 1:] * swing[..., :-1] < 0) & (
        np.minimum(abs(swing[..., 1:]), abs(swing[..., :-1])) > 0.06
    )
    return dict(
        turn=abs(d["angle"].sum(-1)) / 0.80,
        early=d["custody"][..., :20].mean(-1),
        end=d["custody"][..., -15:].mean(-1),
        control=d["custody"].mean(-1),
        lost=(streak(d["near"] == 0, 1).max(-1) >= 20),
        rival=d["rival"].any(-1),
        roll=(roll != 0).mean(-1) * 30,
        reverse=sharp.mean(-1) * 30,
        back=d["back"].any(-1),
        both=d["back"].any(-1) & d["fore"].any(-1),
    )


def table(d, rival=True, toward=True, strict=True):
    """One test per wrist and start for each turn speed, grouped by net side."""
    z = d["obs"][:, 0, 0]
    side = z[:, 10] * z[:, 30] > 0
    ok = stable(d) if strict else np.ones(len(z), bool)
    v = measures(d)
    for speed in (0, 1):
        for on in (True, False):
            route = 2 * speed + int(on != toward)
            rows = ok & (side == on)
            ix = np.flatnonzero((d["test"][:, 0] == route) & (d["test"][:, 1] == rival))
            assert np.array_equal(d["test"][ix, 2], np.arange(4))
            if rows.any():
                yield (
                    "sharp" if speed else "gentle",
                    "stick" if on else "other",
                    int(rows.sum()),
                    {k: a[rows][:, ix] for k, a in v.items()},
                )


def report(d, **kwargs):
    print("Starts", len(d["game"]), "within reset tolerance", int(stable(d).sum()))
    print("Turn   Net   Starts Wrist   " + " ".join(measures(d)))
    for speed, side, count, vals in table(d, **kwargs):
        for i, label in enumerate(NAMES):
            print(
                f"{speed:6} {side:5} {count:4}   {label:6}", *[f"{q[:, i].mean():.3f}" for q in vals.values()]
            )
