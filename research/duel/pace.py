"""Measure the closest pursuing skater at the same 30 Hz in PHL and CTU.
Compare blade speed in the rotating body frame and changes of roll.
Replays give physical poses. No mouse deltas or hidden contacts are assumed.
"""

from pathlib import Path
import argparse
import json
import numpy as np
from phl_brains.ctu import geometry
from research import replays

HUMAN = [1, 1, 2, 2, 3] * 2
DUEL = [1, 0, 0, 0, 3] * 2


def frame(body, q):
    x, z = body[..., 4], body[..., 5]
    u, v = q[..., 0], q[..., 1]
    return np.stack([z * u - x * v, x * u + z * v], -1)


def situations(p, b, fall, roles):
    roles = np.asarray(roles)
    skater = np.isin(roles, [1, 2])
    dist = geometry.length(b[..., :2] - p[:, None, [0, 2]])
    tip = geometry.length(b[..., 7:10] - p[:, None, :3])
    tip[:, roles == 0] = np.inf
    order = np.partition(tip, 1, axis=1)
    i = tip.argmin(1)
    t = np.arange(len(i))
    rival = ((np.arange(10)[None, :] // 5) != (i // 5)[:, None]) & skater
    j = np.where(rival, dist, np.inf).argmin(1)
    speed = geometry.length(b[t, j, 2:4])
    slip = geometry.length(b[t, i, 2:4] - p[:, [3, 5]])
    clear = (
        skater[i]
        & (order[:, 0] < 0.88)
        & (order[:, 1] - order[:, 0] > 0.12)
        & (slip < 8)
        & (fall[t, i] < 0.5)
        & (p[:, 1] < 0.50)
    )
    chase = clear & (fall[t, j] < 0.5) & (speed > 3) & (speed <= 13.5)
    return t, j, dist[t, j], speed, chase


def pickup(p, b, fall, roles):
    """Closest skater on either team to a low, visibly separated puck.

    The replay has no touch labels. A pass or a shot can also pass this screen.
    """
    slots = np.asarray(roles)
    distance = geometry.length(b[..., :2] - p[:, None, [0, 2]])
    eligible = np.isin(slots, [1, 2])
    j = np.where(eligible, distance, np.inf).argmin(1)
    t = np.arange(len(j))
    d = distance[t, j]
    v = b[t, j, 2:4]
    speed = geometry.length(v)
    closing = ((p[:, [0, 2]] - b[t, j, :2]) * v).sum(1) / d.clip(0.1)
    nearest = geometry.length(b[..., 7:10] - p[:, None, :3])[:, slots != 0].min(1)
    ok = (
        (nearest > 1.6)
        & (p[:, 1] < 0.5)
        & (fall[t, j] < 0.5)
        & (speed > 3)
        & (speed <= 13.5)
        & (closing > 2)
    )
    return t, j, d, speed, ok


def measure(p, b, fall, roll, roles, slot=None, *, loose=False):
    select = pickup if loose else situations
    t, j, d, speed, ok = select(p, b, fall, roles)
    k = ok & (d >= 4) & (d < 12) & (t >= 2)
    if slot is not None:
        k &= j == slot
    t, j = t[k], j[k]
    loc = frame(b, b[..., [7, 9]] - b[..., :2])
    v = 30 * (loc[t, j] - loc[t - 1, j])
    w = 30 * (loc[t - 1, j] - loc[t - 2, j])
    mag = geometry.length(v)
    prior = geometry.length(w)
    reverse = ((v * w).sum(1) < -0.3 * mag * prior) & (mag > 3) & (prior > 3)
    change = roll[t, j] != roll[t - 1, j]
    flip = change & (roll[t, j] == roll[t - 2, j])
    return np.column_stack([d[k], speed[k], mag, mag > 7.5, reverse, change, flip, b[t, j, 8]])


def human(game, *, loose=False):
    vals = [
        measure(game.puck[q], game.body[q], game.flag[q, :, 3], game.flag[q, :, 6], HUMAN, loose=loose)
        for q in game.stretches()
        if q.stop - q.start >= 3
    ]
    return np.concatenate(vals)


def bot(tape, seat="both", *, loose=False):
    slot = None
    if seat != "both":
        if seat not in ("carrier", "defender"):
            raise ValueError("Unknown player")
        m = json.loads(tape.with_name("duel.json").read_bytes())
        slot = m["carrier"] ^ (5 if seat == "defender" else 0)
    with np.load(tape, allow_pickle=False) as f:
        b = f["b"][1:]
        p = f["f"][1:, 4:10]
    people = np.zeros((*b.shape[:2], 10), "f")
    people[:, :, :2] = b[:, :, [4, 6]]
    people[:, :, 2:4] = b[:, :, [11, 13]]
    people[:, :, 4:6] = geometry.body_axes(b)[1]
    people[:, :, 7:10] = geometry.blade(b)[0]
    return measure(
        np.rint(p * 1000) / 1000,
        np.rint(people * 1000) / 1000,
        b[:, :, 3],
        b[:, :, 35],
        DUEL,
        slot,
        loose=loose,
    )


def score(rows, weights=None):
    if not len(rows):
        return dict(n=0)
    keys = ["distance", "pace", "bodyRelativeBladeSpeed", "fast", "reverse", "roll", "flip", "height"]
    averages = np.average(rows, axis=0, weights=weights)
    return dict(n=len(rows), **{k: float(x) for k, x in zip(keys, averages)})


def compare(people, machine):
    # Reweight the human reference by bot counts in 2 m and 2 m/s bins.
    def index(rows):
        return 10 * ((rows[:, 0] - 4) // 2) + (rows[:, 1] - 3) // 2

    hi, bi = index(people), index(machine)
    common = np.intersect1d(hi, bi)
    if not len(common):
        return {"matched": 0}
    h = np.isin(hi, common)
    b = np.isin(bi, common)
    wt = {k: (bi == k).sum() / (hi == k).sum() for k in common}
    return dict(
        matched=int(b.sum()),
        available=len(b),
        human=score(people[h], [wt[k] for k in hi[h]]),
        bot=score(machine[b]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arrays", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--current", action="store_true")
    p.add_argument("--loose", action="store_true", help="Closest chaser of a visually separated puck")
    p.add_argument("--seat", choices=["carrier", "defender", "both"], default="both")
    a = p.parse_args()
    replays.ARRAYS = a.arrays
    numbers = (
        list(range(59, 85)) + list(range(90, 105)) if a.current else [n for n in range(1, 41) if n % 8]
    )
    pile = []
    for n in numbers:
        name = f"G{n:03d}"
        if not (a.arrays / (name + ".npz")).is_file():
            raise FileNotFoundError(name)
        game = replays.load(name)
        if str(game.build) != ("1692" if a.current else "1572"):
            raise ValueError("Unexpected build")
        pile.append(human(game, loose=a.loose))
    people = np.concatenate(pile)
    report = dict(source=score(people), games=numbers)
    if a.loose:
        report["mode"] = "separated"
    if a.seat != "both":
        report["seat"] = a.seat
    for folder in a.folders:
        collection = np.concatenate(
            [bot(f, a.seat, loose=a.loose) for f in sorted(folder.glob("*/tape.npz"))]
        )
        r = compare(people, collection)
        if not r["matched"]:
            raise ValueError("No matching chases")
        print(
            folder.name,
            r["matched"],
            *[
                np.round(
                    [
                        r[k][f]
                        for f in ("bodyRelativeBladeSpeed", "fast", "reverse", "roll", "flip", "height")
                    ],
                    4,
                )
                for k in ("human", "bot")
            ],
            flush=True,
        )
        report[folder.name] = r
    with a.output.open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False, indent=2)
