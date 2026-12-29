"""How starts.npz was drawn. It is frozen, so run this only to check it or to make a next version.

    python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12 13
    python benchmarks/v2/make_starts.py local/starts.npz

Training starts come from packs 1-12 and the published ones from pack 13, half of each kind:

race   A recorded race of a full game. One skater reaches a low puck that no stick had touched for 19 ticks. The drill
       starts 19 ticks before that touch and the puck follows the recording for the 18 ticks in which it was free.
slow   A recorded skater with his own last second, alone with a puck that is put down 3 to 9 m from him: a quarter of them
       at rest, the others at up to 4 m/s. Three in four lie roughly where he is heading. That is how the real 1v1 shifts look.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from phl_brains.challenge.archive import catalog
from phl_brains.challenge.motion import boards
from research.replays import load


class Game:
    def __init__(self, name):
        g = load(name)
        self.name, self.start, self.hand = name, g.start, g.hand
        self.puck = np.rint(g.puck.astype("f8")*1000).astype("i4")
        self.body = np.rint(g.body.astype("f8")*1000).astype("i4")
        self.flag, self.fallen, self.touch = g.flag[..., [0, 1, 2, 4, 5, 6]].astype("i4"), g.flag[..., 3] > 0, g.touch > 0

    def stretch(self, t):
        return np.searchsorted(self.start, t, "right") - 1

    def start_of(self, t, k, puck, pool, number, free):
        """Skater k over the 34 ticks up to t, turned so that he attacks +z."""
        own = np.concatenate([self.body[t - 33:t + 1, k], self.flag[t - 33:t + 1, k]], 1)
        if k >= 5:
            own[:, [0, 1, 2, 3, 4, 5, 7, 9, 10, 12]] *= -1
            puck = puck*[-1, 1, -1, -1, 1, -1]
        return f"{self.name}-{pool[0]}{number}", pool, self.hand[self.stretch(t), k], own, puck, free


def race(g, want, rng):
    enter, out = g.touch[..., 0], []
    busy = np.r_[0, np.cumsum(g.touch.any((1, 2)))]
    t = np.arange(60, len(g.puck) - 45)
    t = t[(enter[t].sum(1) == 1) & (busy[t] == busy[t - 19]) & (g.puck[t, 1] <= 720)]
    t = t[~enter[t][:, [4, 9]].any(1)]
    k = g.stretch(t)
    t = t[(t - 52 >= g.start[k]) & (t + 42 <= g.start[k + 1])]
    for t in rng.permutation(t):
        k = int(enter[t].argmax())
        p, b = g.puck[t - 18], g.body[t - 18, k]
        if g.fallen[t - 52:t + 1, k].any() or not 2000 < np.hypot(p[0] - b[0], p[2] - b[1]) < 19000 or np.hypot(p[3], p[5]) > 29000:
            continue
        out.append(g.start_of(t - 19, k, g.puck[t - 52:t], "race", len(out) + 1, 18))
        if len(out) == want:
            break
    return out


def slow(g, want, rng):
    out = []
    while len(out) < want:
        t, k = int(rng.integers(40, len(g.puck) - 2)), int(rng.choice([0, 1, 2, 3, 5, 6, 7, 8]))
        if t - 33 < g.start[g.stretch(t)] or g.fallen[t - 33:t + 1, k].any() or g.touch[t - 33:t + 1, k].any():
            continue
        x, z, vx, vz, fx, fz = g.body[t, k, :6]/1000
        speed = np.hypot(*g.body[t, k, 2:4])/1000
        if rng.random() > (1. if speed < 5 else .35 if speed < 7 else .15):         # as many slow skaters as fast ones
            continue
        far = rng.uniform(3, 9)
        bend = np.radians(rng.normal(0, 45) if rng.random() < .75 else rng.uniform(-180, 180))
        way = (np.arctan2(vx, vz) if speed > 1 else np.arctan2(fx, fz)) + bend
        pace = 0. if rng.random() < .25 else rng.uniform(0, 4)
        roll = rng.uniform(-np.pi, np.pi)
        px, pz, pvx, pvz = x + far*np.sin(way), z + far*np.cos(way), pace*np.sin(roll), pace*np.cos(roll)
        path = [(px + pvx*s, pz + pvz*s) for s in (0, 1.2, 2.5)]
        if min(boards(*q)[0] for q in path) < .6 or boards(x, z)[0] < .6 or any(abs(a) < 3.2 and abs(b) > 38 for a, b in [*path, (x, z)]):
            continue
        grow = np.exp(.302*np.arange(33, -1, -1)/30)                                # where the puck came from
        puck = np.zeros((34, 6))
        puck[:, 0], puck[:, 1], puck[:, 2] = px - pvx*(grow - 1)/.302, .077, pz - pvz*(grow - 1)/.302
        puck[:, 3], puck[:, 5] = pvx*grow, pvz*grow
        out.append(g.start_of(t, k, np.rint(puck*1000).astype("i4"), "slow", len(out) + 1, 0))
    return out


def main(path):
    packs, data = {p["pack"]: [g["id"] for g in p["games"]] for p in catalog()["packs"]}, {}
    for split, chosen, each, seed in (("train", range(1, 13), 1, 2026), ("dev", [13], 10, 13)):
        rng, pools = np.random.default_rng(seed), ([], [])
        for name in (n for p in chosen for n in packs[p]):
            g = Game(name)
            for pool, draw in zip(pools, (race, slow)):
                pool += draw(g, each, rng)
        pools = [[p[i] for i in np.linspace(0, len(p) - 1, 100).astype(int)] for p in pools]
        rows = [r for pair in zip(*pools) for r in pair]
        ids, kinds, hands, own, puck, free = zip(*rows)
        puck = [np.concatenate([p, np.repeat(p[-1:], 52 - len(p), 0)]) for p in puck]
        small = lambda a: np.diff(np.stack(a).astype("i4"), axis=1, prepend=0)
        for key, v in dict(skater=small(own), puck=small(puck), id=np.array(ids), pool=np.array(kinds), hand=np.array(hands, "i1"),
                           free=np.array(free, "i1")).items():
            data[f"{split}_{key}"] = v
        print(split, len(rows), "starts")
    np.savez_compressed(path, **data)


if __name__ == "__main__":
    main(sys.argv[1])
