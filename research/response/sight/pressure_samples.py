"""Find two types of skater duels in the first 40 practice games."""

import argparse
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from phl_brains.ctu import protocol, geometry
from research.brain import starts, openings
from research.more_starts import rebuild


def games(arrays):
    for game in range(1, 41):
        with np.load(Path(arrays) / f"G{game:03d}.npz", allow_pickle=False) as z:
            d = np.cumsum(z["skaters"], axis=-1, dtype=np.int32).transpose(2, 0, 1)
            cut = z["start"]
            hand = z["hand"]
            g = SimpleNamespace(id=f"G{game:03d}", shift=z["shift"], offset=z["offset"])
            keep = ~starts.reserved(g)
            p = z["ice"].astype("f") * 0.001
        yield game, d, cut, hand, g, keep, p


def bodies(poses, hands, rule):
    v = np.concatenate(poses).astype("f8")
    v[:, :, :16] /= 1000.0
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = rebuild.rebuild(v, np.concatenate(hands).astype("f8"), rule)
    return v, raw


def valid(b, apart):
    if not np.isfinite(b).all() or np.max(abs(b[:, 15])) > 6.2 or np.max(abs(b[:, 29:32])) > 22:
        return False
    if np.any(starts.frame(b[[0, 5], 4], b[[0, 5], 6]) < 0.5):
        return False
    if np.linalg.norm(b[0, [4, 6]] - b[5, [4, 6]]) < apart:
        return False
    try:
        protocol.validate(b)
    except ValueError:
        return False
    return True


def nearby(arrays, count):
    rule = openings.rules()
    for game, d, cut, hand, g, keep, p in games(arrays):
        gap = np.linalg.norm(d[:, :, 7:10] * 0.001 - p[:, None, :3], axis=-1)
        r = gap[:, :4].argmin(1)
        bl = gap[:, 5:9].argmin(1) + 5
        idx = np.arange(len(p))
        a = gap[idx, r]
        u = gap[idx, bl]
        ix = idx[8:]
        ok = (
            keep[ix]
            & keep[ix - 8]
            & (g.shift[ix] == g.shift[ix - 8])
            & (g.offset[ix] - g.offset[ix - 8] == 8)
            & (np.maximum(a[ix], u[ix]) < 2.2)
            & (np.minimum(a[ix], u[ix]) < 0.82)
            & (p[ix, 1] < 0.27)
            & (np.abs(p[ix, 4]) < 3.0)
            & (np.linalg.norm(p[ix, 3:6], axis=-1) < 15.0)
            & (starts.frame(p[ix, 0], p[ix, 2]) > 0.68)
            & (np.abs(p[ix, 2]) < 45.0)
            & (d[ix, r[ix], 19] == 0)
            & (d[ix, bl[ix], 19] == 0)
        )
        rng = np.random.default_rng(948 * game + 21)
        sequence = rng.permutation(ix[ok])
        poses = []
        hands = []
        info = []
        for t in sequence:
            e = np.searchsorted(cut, t, side="right") - 1
            if e < 0 or t - cut[e] < 8 or (hand[e] == 0).any() or any(abs(t - k) < 12 for k in info):
                continue
            poses.append(d[t - 7 : t + 1])
            hands.append(np.tile(hand[e], (8, 1)))
            info.append(t)
            if len(poses) >= int(count):
                break
        if not poses:
            continue
        v, raw = bodies(poses, hands, rule)
        for j, t in enumerate(info):
            b = np.zeros((10, 48), "f")
            b[[0, 5]] = raw[8 * j + 7, [r[t], bl[t]]]
            if not valid(b, 0.86):
                continue
            assert np.linalg.norm(geometry.blade(b[[0, 5]])[0] - v[8 * j + 7, [r[t], bl[t]], 7:10]) < 0.004
            yield b, p[t], np.array([game, t, r[t], bl[t]], int)


def receptions(arrays, offers):
    rule = openings.rules()
    with np.load(offers, allow_pickle=False) as f:
        body, puck, coord = (f[k] for k in ["body", "puck", "coords"])
    for game, d, cut, hand, _, keep, _ in games(arrays):
        poses = []
        info = []
        hands = []
        for ix in np.flatnonzero(coord[:, 0] == game):
            _, t, _ = coord[ix]
            assert keep[t]
            e = np.searchsorted(cut, t, side="right") - 1
            if e < 0 or t - cut[e] < 8 or (hand[e] == 0).any():
                continue
            rivals = d[t, 5:9]
            xy = puck[ix, [0, 2]]
            gap = np.linalg.norm(0.001 * rivals[:, [7, 9]] - xy, axis=1)
            dist = np.linalg.norm(0.001 * rivals[:, :2] - xy, axis=1)
            winner = int((gap + 0.45 * dist).argmin())
            if gap[winner] > 3.8 and dist[winner] > 5.0:
                continue
            info.append((ix, winner + 5))
            poses.append(d[t - 7 : t + 1])
            hands.append(np.tile(hand[e], (8, 1)))
        if not poses:
            continue
        v, raw = bodies(poses, hands, rule)
        for a, (ix, j) in enumerate(info):
            b = np.zeros((10, 48), "f")
            b[0] = body[ix, -1]
            b[5] = raw[8 * a + 7, j]
            if not valid(b, 0.85):
                continue
            assert np.linalg.norm(geometry.blade(b[5])[0] - v[8 * a + 7, j, 7:10]) < 0.002
            yield b, puck[ix], coord[ix]


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("arrays", type=Path)
    a.add_argument("dest", type=Path)
    a.add_argument("--count", type=int, default=35, help="Cap per game for nearby battles")
    a.add_argument("--offers", type=Path, help="Use reception offers instead of mining nearby battles")
    args = a.parse_args()
    if args.count < 1:
        a.error("Use a positive cap")
    samples = (
        nearby(args.arrays, args.count) if args.offers is None else receptions(args.arrays, args.offers)
    )
    rows = list(samples)
    if not rows:
        a.error("No valid starts")
    b, p, c = map(np.stack, zip(*rows, strict=True))
    print("contested", len(b), "game count", len(np.unique(c[:, 0])))
    with args.dest.open("xb") as out:
        np.savez_compressed(out, b=b, p=p, c=c)


if __name__ == "__main__":
    main()
