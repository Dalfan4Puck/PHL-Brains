"""Frozen 5v5 snapshots. Nothing recorded after the opening is available."""

import hashlib
from dataclasses import dataclass

import numpy as np

from . import assets
from .drills import MODES
from .geometry import blade, length
from .protocol import validate

KINDS = ("recover", "support", "rush", "outlet", "wall", "attack")
DEV = tuple(f"D{i:02d}" for i in range(1, 7))
TEST = tuple(f"T{i:02d}" for i in range(1, 19))
ALL = DEV + TEST

# Translation only. The skater's body, stick, and puck move together for
# all 34 history frames. Opposing goalies stay at their net.
SOLO = {
    "S01": ("D03", "carry", 0.0, -16.0),
    "S02": ("D04", "slot", 0.0, 24.0),
    "S03": ("D03", "left wing", -9.0, 21.0),
    "S04": ("D03", "right wing", 9.0, 21.0),
    "S05": ("D01", "recovery", 0.0, 5.0),
    "S06": ("D05", "wall exit", None, None),
}


@dataclass(frozen=True)
class Opening:
    id: str
    kind: str
    focus: int
    f: np.ndarray
    b: np.ndarray
    roles: np.ndarray
    spin: np.ndarray
    name: str = "5v5"

    @property
    def solo(self):
        return self.roles[5] == 0

    def digest(self):
        h = hashlib.sha256()
        for value in (self.b, self.f, self.roles, self.spin):
            h.update(np.ascontiguousarray(value).tobytes())
        return h.hexdigest()

    def reset(self, ice):
        return ice.begin(self.f[-1], self.b[-1], self.spin, focus=self.focus)


def schedule(ids, mode="5v5"):
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(ALL) | set(SOLO):
        raise ValueError("Choose distinct D01–D06, T01–T18 or solo S01–S06 starts.")
    if set(ids) & set(SOLO) and mode not in ("1v0", "1v0-g"):
        raise ValueError("S01–S06 require --format 1v0 or 1v0-g.")
    assets.require(assets.OPENINGS, assets.POSES)
    with np.load(assets.OPENINGS, allow_pickle=False) as file:
        data = dict(file)
    deck = []
    for code in ids:
        j = ALL.index(SOLO[code][0] if code in SOLO else code)
        p = Opening(
            code,
            KINDS[j % 6],
            int(data["focus"][j]),
            data["f"][j],
            data["b"][j],
            data["roles"][j],
            data["spin"][j],
        )
        if (
            p.b.shape != (34, 10, 48)
            or p.f.shape != (34, 12)
            or p.spin.shape != (7,)
            or not 0 <= p.focus < 10
            or not np.array_equal(p.roles, [1, 1, 2, 2, 3] * 2)
            or not np.array_equal(p.f[:, 0], np.arange(-33, 1))
            or not all(np.isfinite(x).all() for x in (p.f, p.b, p.spin))
        ):
            raise ValueError("Invalid full-line opening")
        validate(p.b[-1])
        variant = adapt(p, mode)
        deck.append(practice(variant) if code in SOLO else variant)
    if len({p.digest() for p in deck}) != len(deck):
        raise ValueError("Duplicate starting pose")
    return deck


# Numbers count skaters. A "-g" adds a keeper at each defended net.
# The default 5v5 is four skaters and a goalie on each side.


def practice(p):
    _, kind, x, z = SOLO[p.id]
    f, b = p.f.copy(), p.b.copy()
    if x is not None:
        delta = np.asarray([x, 0.0, z], "f") - b[-1, 0, 4:7] * np.asarray([1.0, 0.0, 1.0], "f")
        f[:, 4:7] += delta
        for j in (4, 22):
            b[:, 0, j : j + 3] += delta
    validate(b[-1])
    return Opening(p.id, kind, p.focus, f, b, p.roles, p.spin, p.name)


def reverse(p):
    """Rotate the opening by half a turn so a solo attacker always shoots up ice."""
    f, b, spin = p.f.copy(), p.b.copy(), p.spin.copy()
    f[:, [4, 6, 7, 9]] *= -1.0
    b[:, :, 0] *= -1.0
    for i in (4, 11, 14, 22, 29, 32):
        b[:, :, [i, i + 2]] *= -1.0
    for i in (7, 25):
        x, y, z, w = np.moveaxis(b[:, :, i : i + 4].copy(), -1, 0)
        b[:, :, i : i + 4] = np.stack([z, w, -x, -y], -1)
    x, y, z, w = spin[:4]
    spin[:4] = z, w, -x, -y
    spin[[4, 6]] *= -1.0
    return f, b, spin


def adapt(p, mode):
    if mode not in MODES:
        raise ValueError("Unknown roster size")
    if mode == "5v5":
        return p
    goalies = mode.endswith("-g")
    red, blue = map(int, mode.removesuffix("-g").split("v"))
    # Only remove players. Keep the recorded puck, each selected player's
    # full history, inertia and stick pose. When comparing unequal sides
    # each entrant gets a turn in exactly the same numerical advantage.
    f, b, spin = reverse(p) if not blue and p.b[-1, p.focus, 0] < 0 else (p.f, p.b, p.spin)
    now = b[-1]
    puck = f[-1, 4:7]
    gap = length(blade(now)[0] - puck)
    distance = length(now[:, 4:7] - puck)
    order = np.minimum(gap, distance + 0.2) + 0.16 * distance
    order[p.focus] = -1.0
    people = np.zeros_like(b)
    roles = np.zeros_like(p.roles)
    focus = None
    for first, n, sign in ((0, red, 1), (5, blue, -1)):
        same = now[:, 0] == sign
        if n:
            field = np.flatnonzero(same & (p.roles != 3))
            chosen = field[np.argsort(order[field], kind="stable")[:n]]
            for j, k in enumerate(chosen):
                if k == p.focus:
                    focus = first + j
                people[:, first + j] = b[:, k]
                roles[first + j] = 1 if j == 0 else p.roles[k]
        if goalies and (blue or first == 5):
            (keeper,) = np.flatnonzero(same & (p.roles == 3))
            people[:, first + 4] = b[:, keeper]
            roles[first + 4] = 3
    if focus is None:
        raise ValueError("Lost the puck-side skater")
    validate(people[-1])
    return Opening(p.id, p.kind, focus, f, people, roles, spin, mode)
