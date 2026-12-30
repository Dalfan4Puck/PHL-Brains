"""Does the goalie without the game stand where the game's goalie stands? 468 recorded attacks, the puck and the skater as recorded.

    python -m phl_brains match verify                   once, downloads the public house weights (62 MB)
    python -m research.late_goalie.check --fetch       needs PyTorch and SciPy, 40 MB of downloads, about three minutes

He starts where the game's goalie stood, watches the same puck, and nobody corrects him. We compare until the first touch of the
goalie in the game, because after that the puck in the game depends on him. Writes results.json next to this file.
"""

import json
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from phl_brains import FIELDS
from research.flight import attack_check, bank, goalie
from research.more_starts.rebuild import quaternion

from .house_goalie import NET, TICK, Live, opening, quiet_torch

ROOT = Path(__file__).resolve().parent
AT = {f: i for i, f in enumerate(FIELDS)}
AFTER = 5, 10, 15, 24, 30, 45, 60                       # decisions
HOME = 3.5                                              # metres from the middle of the net at the start


def skaters(o):
    """The skater's 48 numbers from the 160 he sees. The goalie follows the puck alone, so this need not be exact."""
    g = lambda k: o[:, AT[k]].astype(float)
    yaw = np.arctan2(-g("attack_right"), g("attack_ahead"))
    fx, fz = np.sin(yaw), np.cos(yaw)

    def rink(right, ahead):
        return right * fz + ahead * fx, -right * fx + ahead * fz

    b = np.zeros((len(o), 48))
    b[:, 0], b[:, 1], b[:, 3], b[:, 4], b[:, 5], b[:, 6] = 1, g("hand"), g("fallen"), g("x"), .035, g("z")
    b[:, 8], b[:, 10] = np.sin(yaw / 2), np.cos(yaw / 2)
    b[:, 11], b[:, 13] = rink(g("vr"), g("vf"))
    b[:, 15] = np.gradient(np.unwrap(yaw)) * 30 if len(o) > 1 else 0
    b[:, 17:22] = np.stack([g(k) for k in ("stamina", "speed", "sprinting", "sliding", "stopping")], 1)
    sideways, toward = rink(g("stick.right"), g("stick.ahead"))
    tip = np.stack([b[:, 4] + sideways, g("stick.height"), b[:, 6] + toward], 1)
    sideways, toward = rink(-.5 * b[:, 1], np.full(len(o), .3))
    top = np.stack([b[:, 4] + sideways, np.full(len(o), 1.53), b[:, 6] + toward], 1)
    shaft = tip - top
    shaft /= np.linalg.norm(shaft, axis=1)[:, None]
    side = np.stack([shaft[:, 2], 0 * shaft[:, 0], -shaft[:, 0]], 1)
    side /= np.linalg.norm(side, axis=1)[:, None]
    up = np.cross(shaft, side)
    b[:, 25:29] = quaternion(np.stack([side, up, shaft], -1))
    b[:, 22:25] = tip - .118 * up - 1.328 * shaft
    b[:, 29], b[:, 31] = rink(g("stick.vr"), g("stick.vf"))
    return b


def alone(h, d, rows):
    """For every attack: his place without the game, his place in the game, both n x (sideways, out), and whether the game's goalie
    had touched the puck by then."""
    parts = [(d["obs"][d["pos"][i]:d["pos"][i + 1]], d["data"][d["ticks"][i]:d["ticks"][i + 1]]) for i in rows]
    body = [skaters(o) for o, _ in parts]
    last = [min(len(o), int(np.searchsorted(TICK, len(t), "right")) - 1) for o, t in parts]
    first = [h["b"][i, -1, 1] for i in rows]
    ours = [[[b[4], NET - b[6]]] for b in first]
    game = [[[b[4], NET - b[6]]] for b in first]
    touched = [[False] for _ in rows]
    with quiet_torch():
        g = Live([opening(h["f"][i], h["b"][i]) for i in rows])
        for k in range(max(last)):
            on = [j for j, n in enumerate(last) if k < n]
            puck = np.zeros((len(rows), 6))
            skater, aim = np.zeros((len(rows), 48)), np.zeros((len(rows), 2))
            for j in on:
                i, (_, t) = rows[j], parts[j]
                puck[j] = h["f"][i, -1, 4:10] if k == 0 else t[TICK[k] - 1, :6]
                skater[j] = h["b"][i, -1, 0] if k == 0 else body[j][k]
                command = d["ctrl"][d["pos"][i] + k - 1] if k else None
                aim[j] = 0 if command is None else command[6:8]
                if k:
                    skater[j, 36], skater[j, 37], skater[j, 35] = command[0], command[1], command[5]
            if k == 0:
                g.step(puck, skater)
            else:
                g.step(puck, skater, aim, only=on)
            place = g.place
            for j in on:
                t = parts[j][1]
                q = t[TICK[k + 1] - 1]
                ours[j].append(place[j, :2])
                game[j].append([q[26], NET - q[28]])
                touched[j].append(touched[j][-1] or bool(t[TICK[k]:TICK[k + 1], 35:39].any()))
    return [(np.array(a), np.array(b), np.array(c)) for a, b, c in zip(ours, game, touched)]


def table(runs, home):
    """Centimetres sideways and out: the middle attack and the worst tenth, and how far he moved."""
    lines = []
    for t in AFTER:
        use = [(a[t] - b[t], b[0] - b[t]) for (a, b, c), at_home in zip(runs, home) if at_home and len(a) > t and not c[t]]
        if not use:
            continue
        off, still = (100 * np.abs(np.array(v)) for v in zip(*use))
        cm = lambda v, q: round(float(np.quantile(v, q)), 1)
        lines.append(dict(seconds=round(t / 30, 2), attacks=len(use), sideways=[cm(off[:, 0], .5), cm(off[:, 0], .9)],
                          out=[cm(off[:, 1], .5), cm(off[:, 1], .9)], moved=[cm(still[:, 0], .5), cm(still[:, 0], .9)]))
    return lines


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=bank.DEFAULT)
    p.add_argument("--attacks", type=Path, help="attack-wait25.npz, if it is not in the folder")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--first", type=int, default=468, help="only so many attacks")
    a = p.parse_args()
    begin = time.time()
    h = goalie.history(a.folder, fetch=a.fetch)
    if a.attacks:
        with np.load(a.attacks, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
    else:
        d = attack_check.read("wait25", a.folder, a.fetch)
    rows = list(range(a.first))
    runs = alone(h, d, rows)
    far = np.array([np.hypot(b[0, 0], b[0, 1]) for _, b, _ in runs])
    found = dict(attacks=len(rows), home=int((far < HOME).sum()), all=table(runs, far < 99), at_home=table(runs, far < HOME),
                 away=table(runs, far >= HOME))
    for name in ("all", "at_home", "away"):
        print(f"\n{name}: seconds, attacks, sideways cm (middle, worst tenth), out cm, he moved cm")
        for q in found[name]:
            print(f"  {q['seconds']:.2f} {q['attacks']:4d} {q['sideways']} {q['out']} {q['moved']}")
    print(f"\n{time.time() - begin:.0f} s")
    if a.first == 468:
        (ROOT / "results.json").write_text(json.dumps(dict(goalie=found), indent=1) + "\n")


if __name__ == "__main__":
    main()
