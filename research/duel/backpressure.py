"""Put a trailing defender within reach for practice, preserving the original skate and stick history."""

import argparse
from pathlib import Path
import numpy as np
from research.brain import openings
from . import pool, overlap, breakin
from .pool import lib


def shift(people, seat, offset):
    """A single horizontal offset in millimetres on the whole track."""
    if seat not in (0, 5) or np.shape(offset) != (2,):
        raise ValueError("Expected one defending skater and a two-axis translation")
    result = people.copy()
    for ij in ([0, 1], [7, 9]):
        result[:, seat, ij] += offset
    return result


def offsets(q, r, rng, n=48):
    """Project a moving stick towards a point just to either side of the puck."""
    a = int(q["focus"][r])
    b = 5 - a
    p = q["puck"][r, -1].astype(float) / 1000
    now = q["people"][r, -1].astype(float) / 1000
    x, y = now[a], now[b]
    if y[8] > 0.76:
        return
    net = np.array([-x[0], (1 if a == 0 else -1) * lib.NET - x[1]])
    line = net / max(0.1, np.linalg.norm(net))
    if x[2:4] @ line < 2.35:
        return
    side = line[[1, 0]] * [1, -1]
    travel = 0.68 * p[[3, 5]] + 0.32 * x[2:4] - y[2:4]
    swing = y[[10, 12]] - y[2:4]
    guess = (
        p[[0, 2]]
        - y[[7, 9]]
        + rng.uniform(0.08, 0.22, (n, 1)) * travel
        - rng.uniform(0, 0.055, (n, 1)) * swing
        + rng.uniform(-0.85, 0.50, (n, 1)) * line
        + rng.uniform(-1.00, 1.00, (n, 1)) * side
    )
    offsets = np.rint(guess * 1000).astype("i4")
    body = np.repeat(now[None, :, :13], n, axis=0)
    for ij in ([0, 1], [7, 9]):
        body[:, b, ij] += offsets / 1000
    # Empty roster slots must not enter the nearest-stick lookup.
    body[:, q["roles"][r] == 0, 7:10] = 1e4
    ok, who, foe, _ = overlap.approach(np.repeat(p[None], n, axis=0), body)
    legal = ok & (who == a) & (foe == b)
    blade = body[:, b, [7, 9]]
    legal &= (lib.boards(*blade.T) > 0.09) & (lib.frame(*blade.T) > 0.14)
    legal &= lib.frame(*body[:, b, :2].T) > 0.60
    for k in np.flatnonzero(legal):
        yield offsets[k]


def build(genuine, sources, count, seed):
    if any(not np.isin(q["game"], pool.GROUPS["learn"]).all() for q in [genuine] + sources):
        raise ValueError("Practice games only")
    if count < 1:
        raise ValueError("Need a requested number of translations")
    rng = np.random.default_rng(seed)
    used, rows = {}, []

    def take(q, i, data, offset, origin):
        game = int(q["game"][i])
        used.setdefault(game, []).append(int(q["tick"][i]))
        rows.append({**{k: q[k][i] for k in genuine}, "people": data, "shift": offset, "source": origin})

    for i in np.flatnonzero(breakin.available(genuine)):
        take(genuine, i, genuine["people"][i], np.zeros(2, "i4"), 0)
    base = len(rows)
    jobs = [(n, i) for n, q in enumerate(sources) for i in np.flatnonzero(breakin.available(q))]
    for j in rng.permutation(len(jobs)):
        n, i = jobs[j]
        q = sources[n]
        game, tick = int(q["game"][i]), int(q["tick"][i])
        if any(abs(t - tick) < 35 for t in used.get(game, [])):
            continue
        for offset in offsets(q, i, rng):
            track = shift(q["people"][i], 5 - int(q["focus"][i]), offset)
            v = track / np.r_[np.full(16, 1e3), np.ones(13)]
            if not openings.legal(v, q["puck"][i] / 1e3, q["roles"][i] > 0):
                continue
            # Refuse overlapping skaters in the final four preceding pictures.
            if np.linalg.norm(v[-5:, 0, :2] - v[-5:, 5, :2], axis=1).min() < 0.90:
                continue
            state = {k: q[k][i : i + 1] for k in genuine}
            state["people"] = track[None]
            try:
                op = openings.built(state, 0)
            except (ValueError, FloatingPointError):
                continue
            if np.isfinite(op.b).all():
                take(q, i, track, offset, n + 1)
                rows[-1]["kind"] = "practice backcheck"
                break
        if len(rows) - base >= count:
            break
    if len(rows) == base:
        raise ValueError("No reachable additions")
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("genuine", type=Path)
    p.add_argument("source", type=Path, nargs="+")
    p.add_argument("--count", type=int, default=2400)
    p.add_argument("--seed", type=int, default=602811)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    q = build(
        pool.load(args.genuine, "learn"),
        [pool.load(path, "learn") for path in args.source],
        args.count,
        args.seed,
    )
    print("Selected", len(q["game"]), "by source", np.bincount(q["source"]))
    print("Practice check", np.bincount(q["source"][q["game"] % 7 == 0]))
    with args.out.open("xb") as f:
        np.savez_compressed(f, **q)
