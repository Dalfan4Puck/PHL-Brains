"""More attack starts, cut from the public games by the rule behind the 468 of research/flight/ATTACK.md. NumPy and the game packs.

    python -m examples.finish.starts G001 G029 local/fresh.npz      about 60 starts a game, some seconds each
    python -m examples.finish.starts G105 G112 local/again.npz      466 of the 468 come out to the tick, 4 more are new or shifted

With the game installed, play them like the 468 (NEW_FOLDER must not exist):
    from examples.finish import starts
    from research.flight import attack
    attack.play(attack.player("drive"), starts.read("local/fresh.npz"), range(100), "NEW_FOLDER")
"""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from phl_brains.ctu.tracking import HALF
from research import replays
from research.more_starts import rebuild

NET, PAUSE, BEFORE, AFTER = 40.25924, 18, 33, 27           # m, then ticks: between two tries, of history, left to play


def moments(g, me):
    """Ticks at which skater me has the puck and a way to the net. He tries every 0.6 s, and the good tries are the starts."""
    side = 1 if me < 5 else -1                              # both teams attack +z in the end
    turn = np.array([side, 1, side])
    body, puck, speed = g.body[:, me].astype(float), g.puck[:, :3].astype(float) * turn, g.puck[:, 3:].astype(float) * turn
    way = np.stack([-puck[:, 0], NET - puck[:, 2]], 1)
    far, gap = np.hypot(*way.T), np.linalg.norm(body[:, 7:10] * turn - puck, axis=1)
    slide = np.hypot(*(speed[:, [0, 2]] - side * body[:, 2:4]).T)
    face = side * body[:, 4:6]
    ahead = (way * face).sum(1) / far / np.hypot(*face.T)
    x, z = (way - .15 * speed[:, [0, 2]]).T                  # the opening of the net as the puck will see it in 0.15 s
    opening = np.degrees(np.arctan2(2 * HALF * z, z * z + x * x - HALF * HALF))
    tries = (gap < .78) & (slide < 7) & (puck[:, 1] < .3) & (far > 4.5) & (far < 31) & (ahead >= -.2)
    good = (gap < .72) & (far < 23) & (opening >= 5) & (g.flag[:, me, 3] == 0)
    out = []
    for first, end in zip(g.start, g.start[1:]):
        last = first - PAUSE
        for t in np.flatnonzero(tries[first:end]) + first:
            if t - last >= PAUSE:
                last = t
                if good[t] and first + BEFORE <= t <= end - AFTER:
                    out.append((int(t), me))
    return out


def half_turn(b):
    """The same player seen from the other end of the rink."""
    b = b.copy()
    b[..., [0, 4, 6, 11, 13, 14, 16, 22, 24, 29, 31, 32, 34]] *= -1
    for c in (7, 25):
        b[..., c:c + 4] = b[..., [c + 2, c + 3, c, c + 1]] * [1, 1, -1, -1]
    return b


def cut(names):
    """The skater, the other side's goalie and the puck for the 34 ticks up to each start."""
    rules = rebuild.learn(sum(rebuild.six(), []))
    out = []
    for name in names:
        g = replays.load(name)
        with np.load(replays.ARRAYS / f"{name}.npz", allow_pickle=False) as z:
            rows = np.cumsum(z["skaters"], -1).transpose(2, 0, 1)
        for t, me in sorted(m for s in range(10) if s % 5 < 4 for m in moments(g, s)):
            span, side = slice(t - BEFORE, t + 1), 1 if me < 5 else -1
            v = rows[span].astype(float)
            v[..., :16] /= 1000
            hand = g.hand[np.searchsorted(g.start, t, "right") - 1].astype(float)
            b = rebuild.rebuild(v, np.tile(hand, (len(v), 1)), rules)[:, [me, 9 if me < 5 else 4]]
            f = np.zeros((len(v), 12))
            f[:, 0], f[:, 4:10] = np.arange(-BEFORE, 1), g.puck[span] * ([1] * 6 if side > 0 else [-1, 1, -1, -1, 1, -1])
            x, z = v[-2, me, 4:6] / np.hypot(*v[-2, me, 4:6]) * side
            out.append((int(name[1:]), t, me, f, b if side > 0 else half_turn(b), (-x, z)))
    kinds = dict(game="<i4", tick="<i4", skater="<i4", f="<f4", b="<f4", previous="<f4")
    return {k: np.array(v, kind) for (k, kind), v in zip(kinds.items(), zip(*out))}


def key(d):
    """A fingerprint of which moments they are. The poses can differ in the last digit from machine to machine."""
    return sha256(np.stack([d["game"], d["tick"], d["skater"]]).astype("<i4").tobytes()).hexdigest()


def read(path):
    """The pair of tables that research.flight.attack.play wants."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    return dict(f=d["f"], b=d["b"]), dict(d, puck=d["f"][:, -1, 4:10], body=d["b"][:, -1, 0])


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("first")
    p.add_argument("last")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    d = cut([f"G{n:03d}" for n in range(int(a.first[1:]), int(a.last[1:]) + 1)])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **d)
    print(f"{len(d['game'])} starts from {len(np.unique(d['game']))} games in {a.out}. Fingerprint {key(d)}")


if __name__ == "__main__":
    main()
