"""Aggregate common 30 Hz measurements. No inference or game dependencies."""

from collections import Counter

VERSION = "phl.hockey.v1"
FIELDS = (
    "possession",
    "carries",
    "eligible",
    "sustained",
    "moves",
    "kept",
    "passes",
    "attempts",
    "targets",
    "placed",
    "corners",
    "rangeTargets",
)
NAMES = {
    "free": "No clear control",
    "unresolved": "Loose outside completed plays",
    "control": "Time in control",
    "keptControl": "Carries lasting 1 s",
    "passesPerMinute": "Completed passes / min",
    "keptPerMinute": "Retained handles / min",
    "keptPerControl": "Retained handles / 10 s in control",
    "consistency": "Kept after a handle",
    "attemptsPerMinute": "Shot attempts / min",
    "targetsPerMinute": "On-frame paths / min",
    "onFrame": "On frame / attempt",
    "placedPerMinute": "Edge or high / min",
    "placement": "Edge or high / on frame",
    "cornersPerMinute": "High corners / min",
    "rangePerMinute": "On frame from 8+ m / min",
}
PERCENT = {"unresolved", "free", "control", "keptControl", "consistency", "onFrame", "placement"}


def fraction(a, b):
    return round(a / b, 6) if b else None


def show(name, x):
    if x is None:
        return "—"
    return f"{x:.1%}" if name in PERCENT else f"{x:.2f}"


def totals(track, side):
    """One team's exposure. 'free' is shared by both teams in a contested game."""
    counts = Counter(frames=track["frames"], loose=track["loose"], unresolved=track["unresolved"])
    for row in track["skaters"][5 * side : 5 * side + 4]:
        counts.update(row)
    return counts


def rates(c):
    def minute(key):
        return fraction(c[key] * 1800, c["frames"])

    return dict(
        free=fraction(c["loose"], c["frames"]),
        unresolved=fraction(c["unresolved"], c["frames"]),
        control=fraction(c["possession"], c["frames"]),
        keptControl=fraction(c["sustained"], c["eligible"]),
        passesPerMinute=minute("passes"),
        keptPerMinute=minute("kept"),
        keptPerControl=fraction(c["kept"] * 300, c["possession"]),
        consistency=fraction(c["kept"], c["moves"]),
        attemptsPerMinute=minute("attempts"),
        targetsPerMinute=minute("targets"),
        onFrame=fraction(c["targets"], c["attempts"]),
        placedPerMinute=minute("placed"),
        placement=fraction(c["placed"], c["targets"]),
        cornersPerMinute=minute("corners"),
        rangePerMinute=minute("rangeTargets"),
    )


def check(track, n, roles):
    if track["version"] != VERSION or track["frames"] != n or len(track["skaters"]) != 10:
        raise ValueError("Wrong tracking version, duration or lineup.")
    for i, r in enumerate(track["skaters"]):
        if (
            set(r) != set(FIELDS)
            or any(type(x) is not int or not 0 <= x <= n for x in r.values())
            or (roles[i] not in (1, 2) and any(r.values()))
            or not (
                r["sustained"] <= r["eligible"] <= r["carries"] <= r["possession"]
                and r["kept"] <= r["moves"]
                and r["corners"] <= r["placed"] <= r["targets"] <= r["attempts"]
                and r["rangeTargets"] <= r["targets"]
            )
        ):
            raise ValueError("Impossible skater measurements.")
    if (
        type(track["loose"]) is not int
        or type(track["unresolved"]) is not int
        or not 0 <= track["unresolved"] <= track["loose"] <= n
        or track["loose"] + sum(r["possession"] for r in track["skaters"]) != n
    ):
        raise ValueError("Puck time must add up to exactly one game clock.")
