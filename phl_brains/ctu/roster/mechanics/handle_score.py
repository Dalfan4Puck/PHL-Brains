from __future__ import annotations

AT = {
    "close": 0,
    "last": 1,
    "secured": 2,
    "retained": 3,
    "touch": 4,
    "back": 5,
    "fore": 6,
    "opposite": 7,
    "movement": 8,
    "sweep": 9,
    "transfer": 10,
    "quick": 11,
    "touchLate": 12,
    "safe": 13,
    "moving": 14,
    "first": 15,
    "middle": 16,
    "earlyBack": 17,
    "earlyFore": 18,
}

MARKS = (
    "close",
    "last",
    "secured",
    "retained",
    "touch",
    "back",
    "fore",
    "opposite",
    "movement",
    "sweep",
    "transfer",
    "quick",
    "touchLate",
    "safe",
    "moving",
    "first",
    "middle",
    "earlyBack",
    "earlyFore",
)


def values(prob, mode="carry"):
    """Expected utility. Favor possession first. Pay for travel with the puck."""
    if mode not in ("carry", "protect", "sweep"):
        raise ValueError("Expected carry, protect or sweep")

    def v(key):
        return prob[..., AT[key]]

    secure = (
        1.05 * v("retained")
        + 0.56 * v("last")
        + 0.65 * v("secured")
        + 0.23 * v("close")
        + 0.38 * v("safe")
        + 0.24 * v("touchLate")
        + 0.22 * v("touch")
        + 0.21 * v("first")
        + 0.29 * v("middle")
    )
    motion = (
        1.02 * v("movement")
        + 0.8 * v("sweep")
        + 1.07 * v("transfer")
        + 0.29 * v("quick")
        + 0.21 * v("opposite")
    )
    gain = {"carry": 1.0, "protect": 0.42, "sweep": 1.56}[mode]
    return secure + gain * motion
