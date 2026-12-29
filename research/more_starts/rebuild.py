"""Build match starts from the public packs, without the original recordings.

A pack holds the puck, every body's place, speed and facing, every blade's place, speed and
face, stamina, keys and pads. It lacks the lean and height of the body, the shaft of the stick
and the spin of the puck. This script fills all gaps but the last with rules fitted on D01-D06
and on the play that the game simulated after them.

    python -m research.more_starts.rebuild                          errors, each start left out of its own fit
    python -m research.more_starts.rebuild --out local/starts.npz   also write all 240 starts
    python -m research.more_starts.rebuild --house                  also ask the house players (needs match setup)
"""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import csv

import numpy as np

from phl_brains.ctu.geometry import blade, rot
from phl_brains.ctu.openings import DEV
from phl_brains.ctu.protocol import validate
from research.replays import read

HERE = Path(__file__).resolve().parent
OPENINGS = Path(__file__).parents[2] / "phl_brains/ctu/openings.npz"
KEEPER = np.arange(10) % 5 == 4
UP = np.array([0., 1, 0])


def dot(a, b):
    return (a * b).sum(-1, keepdims=True)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def axes(q):
    """The three axes of a quaternion as matrix columns."""
    return np.stack([rot(q, e) for e in np.eye(3)], -1)


def quaternion(m):
    t, turned = np.trace(m, axis1=-2, axis2=-1), np.swapaxes(m, -1, -2)
    q, d = np.zeros((*m.shape[:-2], 4, 4)), m - turned
    q[..., :3, :3] = m + turned
    q[..., range(3), range(3)] += (1 - t)[..., None]
    q[..., 3, :3] = q[..., :3, 3] = np.stack([d[..., 2, 1], d[..., 0, 2], d[..., 1, 0]], -1)
    q[..., 3, 3] = 1 + t
    best = np.einsum("...ii->...i", q).argmax(-1)
    return unit(np.take_along_axis(q, best[..., None, None], -2)[..., 0, :])


def spin(m, dt):
    """Turning speed from one tick to the next, carried forward half a tick. No faster than seen in D01-D06."""
    d = m[1:] @ np.swapaxes(m[:-1], -1, -2)
    w = np.stack([d[..., 2, 1] - d[..., 1, 2], d[..., 0, 2] - d[..., 2, 0], d[..., 1, 0] - d[..., 0, 1]], -1)
    w = w / 2 / dt[:, None, None]
    return np.clip(np.concatenate([w[:1], (w[1:] + w[:-1]) / 2, 1.5 * w[-1:] - .5 * w[-2:-1]]), -22, 22)


def as_pack(b):
    """What a pack would hold of a full start, rounded the same way."""
    stick, body, bend = axes(b[..., 25:29]), axes(b[..., 7:11]), np.radians(12.5 * b[..., 35:36])
    face = (stick[..., 0] * np.cos(bend) + stick[..., 1] * np.sin(bend)) * b[..., 1:2]
    metres = np.concatenate([b[..., [4, 6, 11, 13]], unit(body[..., [0, 2], 2]), b[..., 17:18], *blade(b), face], -1)
    return np.concatenate([np.rint(metres * 1000) / 1000, b[..., [19, 20, 21, 3, 36, 37, 35]], 0 * b[..., :2], b[..., 42:46]], -1)


def look(v, hand):
    """Clues for the lean and height of the body, and for where the hands hold the stick."""
    o, one = 0 * v[..., :1], np.ones((*v.shape[:-1], 1))
    front = unit(np.concatenate([v[..., 4:5], o, v[..., 5:6]], -1))
    right = np.stack([front[..., 2], o[..., 0], -front[..., 0]], -1)
    place, move = (np.concatenate([v[..., i:i + 1], o, v[..., i + 1:i + 2]], -1) for i in (0, 2))
    # The game runs at 100 Hz, so a tick is 0.03 or 0.04 s.
    step, pace = np.diff(place, axis=0), (move[1:] + move[:-1]) / 2
    dt = np.clip(np.rint(100 * (step * pace).sum((1, 2)) / (pace ** 2).sum((1, 2))) / 100, .03, .04)
    yaw = spin(np.stack([right, np.broadcast_to(UP, right.shape), front], -1), dt)[..., 1:2]
    ahead, across = dot(move, front), dot(move, right)
    body = np.concatenate([one, ahead, across, yaw, yaw * ahead, v[..., 16:19]], -1)
    side = right * hand[..., None]
    reach, face = (np.concatenate([dot(q, side), q[..., 1:2], dot(q, front)], -1) for q in (v[..., 7:10] - place, v[..., 13:16]))
    a, b, c = np.split(reach, 3, -1)
    hold = np.concatenate([one, reach, face, reach ** 2, a * b, a * c, b * c, face * reach], -1)
    return body, hold, (front, right, side, place, dt, yaw)


def learn(starts):
    """Least squares with a light pull to zero. Skaters and goalies apart. Remember the range that was seen."""
    pairs = [[], []]
    for b in starts:
        body, hold, (front, right, side, place, *_) = look(as_pack(b), b[..., 1])
        up, grip = axes(b[..., 7:11])[..., 1], b[..., 22:25] - place
        pairs[0].append((body, np.concatenate([dot(up, front), dot(up, right), b[..., 5:6]], -1)))
        pairs[1].append((hold, np.concatenate([dot(grip, side), grip[..., 1:2], dot(grip, front)], -1)))
    out = []
    for group in (~KEEPER, KEEPER):
        for pair in pairs:
            x, y = (np.concatenate([q[k][:, group].reshape(-1, q[k].shape[-1]) for q in pair]) for k in (0, 1))
            out.append((x.min(0), x.max(0), np.linalg.solve(x.T @ x + np.diag(1e-3 * len(x) * x.var(0) + 1e-9), x.T @ y)))
    return out


def rebuild(v, hand, rules):
    """T,10,25 pack rows to T,10,48 rows of the match runner."""
    body, hold, (front, right, side, place, dt, yaw) = look(v, hand)
    # Never read a rule outside the range it was fitted on.
    skater, keeper = ([np.clip(x, low, high) @ w for x, (low, high, w) in zip((body, hold), pair)] for pair in (rules[:2], rules[2:]))
    lean, grip = (np.where(KEEPER[:, None], b, a) for a, b in zip(skater, keeper))
    up = front * lean[..., :1] + right * lean[..., 1:2]
    up = up + UP * np.sqrt(1 - dot(up, up))
    ahead = unit(front - UP * dot(front, up) / up[..., 1:2])  # square to the lean, and seen from above still along front
    trunk = np.stack([np.cross(up, ahead), up, ahead], -1)
    # The blade fixes the stick except for a turn about its face. Take the turn that meets the hands.
    tip, face, bend = v[..., 7:10], unit(v[..., 13:16]) * hand[..., None], np.radians(12.5 * v[..., 22:23])
    hands, y = place + side * grip[..., :1] + UP * grip[..., 1:2] + front * grip[..., 2:], 0
    for _ in range(6):
        shaft = tip - .118 * y - hands
        shaft = unit(shaft - face * dot(shaft, face))
        flat = np.cross(shaft, face)
        x, y = np.cos(bend) * face - np.sin(bend) * flat, np.sin(bend) * face + np.cos(bend) * flat
    stick, base = np.stack([x, y, shaft], -1), tip - .118 * y - 1.328 * shaft
    turn = spin(stick, dt)
    b = np.zeros((len(v), 10, 48))
    b[..., 0], b[..., 1], b[..., 2] = np.where(np.arange(10) < 5, 1, -1), hand, KEEPER
    b[..., [3, 17, 19, 20, 21, 35, 36, 37]] = v[..., [19, 6, 16, 17, 18, 22, 20, 21]]
    b[..., [4, 6, 11, 13]], b[..., 5] = v[..., :4], lean[..., 2]
    b[..., 7:11], b[..., 14:17] = quaternion(trunk), spin(trunk, dt)
    b[..., 15:16], b[..., 18], b[..., 42:46] = yaw, np.hypot(v[..., 2], v[..., 3]), v[..., 25:29]
    b[..., 22:25], b[..., 25:29], b[..., 32:35] = base, quaternion(stick), turn
    b[..., 29:32] = v[..., 10:13] - np.cross(turn, tip - base)
    return b


def six():
    """D01-D06 as recorded, and the ticks the game simulated after each."""
    with np.load(OPENINGS, allow_pickle=False) as z:
        starts = list(z["b"][:len(DEV)].astype("f8"))
    with np.load(OPENINGS.with_name("reference.npz"), allow_pickle=False) as z:
        return starts, np.split(z["b"].astype("f8"), z["ends"][:-1])


def others(starts, played, j):
    """Rules that never saw start j."""
    return learn([q[k] for q in (starts, played) for k in range(len(DEV)) if k != j])


def errors():
    """Rebuild 34 ticks, compare the skaters on the last one. The launches first, then twice a second of simulated play."""
    starts, played = six()
    miss = defaultdict(list)
    for j in range(len(DEV)):
        rules = others(starts, played, j)
        for when, films in dict(launch=[starts[j]], play=[played[j][n - 34:n] for n in range(34, len(played[j]) + 1, 15)]).items():
            for b in films:
                r, b = rebuild(as_pack(b), b[..., 1], rules)[-1, ~KEEPER], b[-1, ~KEEPER]
                turned = [np.degrees(2 * np.arccos(np.clip(abs(dot(r[:, c], b[:, c])), 0, 1)))[:, 0] for c in (slice(7, 11), slice(25, 29))]
                apart = [np.linalg.norm(x - y, axis=1) for x, y in (
                    (r[:, 5:6], b[:, 5:6]), (blade(r)[0], blade(b)[0]), (r[:, 22:25], b[:, 22:25]), (r[:, 29:32], b[:, 29:32]))]
                for what, e in (("Body lean, degrees", turned[0]), ("Body height, cm", 100 * apart[0]), ("Blade, cm", 100 * apart[1]),
                                ("Top of the stick, cm", 100 * apart[2]), ("Stick angle, degrees", turned[1]),
                                ("Speed of the stick's top, m/s", apart[3])):
                    miss[what, when].extend(e)
    return [dict(what=what, **{f"{when}_{k}": float(np.quantile(miss[what, when], q))
                               for when in ("launch", "play") for k, q in (("middle", .5), ("nine_in_ten", .9), ("worst", 1))},
                 launch_poses=len(miss[what, "launch"]), play_poses=len(miss[what, "play"]))
            for what in dict.fromkeys(what for what, _ in miss)]


def build():
    """All 240 starts in the layout of openings.npz. Puck spin is unknown, so the puck lies flat and still."""
    with (HERE / "starts.csv").open(newline="", encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    rules, out = learn(sum(six(), [])), {}
    for name in sorted({r["game"] for r in table}):
        raw = read(name)
        clock = {(int(s), int(o)): n for n, (s, o) in enumerate(zip(raw["shift"], raw["offset"]))}
        for r in (r for r in table if r["game"] == name):
            n = clock[int(r["shift"]), int(r["offset"])]
            order = [*map(int, r["red_slots"].split()), 4, *map(int, r["blue_slots"].split()), 9]
            v = raw["skaters"][n - 33:n + 1][:, order].astype("f8")
            v[..., :16] /= 1000
            hand = raw["hand"][np.searchsorted(raw["start"], n, "right") - 1][order].astype("f8")
            f = np.zeros((34, 12))
            f[:, 0], f[:, 4:10] = np.arange(-33, 1), raw["ice"][n - 33:n + 1] / 1000
            b = rebuild(v, np.tile(hand, (34, 1)), rules).astype("f4")
            validate(b[-1])
            out[r["id"]] = b, f.astype("f4"), np.array([1, 1, 2, 2, 3] * 2, "i1"), np.array([0, 0, 0, 1, 0, 0, 0], "f4"), int(r["focus"])
    return dict(zip(("b", "f", "roles", "spin", "focus"), map(np.array, zip(*(out[r["id"]] for r in table)))), id=np.array([r["id"] for r in table]))


def house(ticks=30):
    """Do the house players press the same keys after a rebuilt start? First second of D01-D06."""
    from phl_brains.ctu import house as team
    from phl_brains.ctu.openings import schedule
    from phl_brains.ctu.protocol import Frame

    players, (starts, played) = team.load(), six()
    with np.load(OPENINGS.with_name("reference.npz"), allow_pickle=False) as z:
        film = dict(z)

    def play(p, first):
        players.skating.assign(1)
        players.begin(p)
        return np.array([players.step(Frame(*(film[k][first + t].copy() for k in ("f", "spin", "b", "extra")))) for t in range(ticks)])

    same = []
    for j, (p, first) in enumerate(zip(schedule(DEV), [0, *film["ends"]])):
        true = play(p, first)
        tries = (rebuild(as_pack(starts[j]), starts[j][..., 1], others(starts, played, j)).astype("f4"), np.repeat(p.b[-1:], 34, 0))
        same.append([(play(replace(p, b=b), first)[..., :5] == true[..., :5]).mean() for b in tries])
    print("Same keys as after the recorded start: {:.1%} rebuilt, {:.1%} with the launch pose repeated as history".format(*np.mean(same, 0)))


def main():
    ask = ArgumentParser(description=__doc__)
    ask.add_argument("--out", type=Path, help="Write all 240 starts to this .npz file")
    ask.add_argument("--house", action="store_true", help="Compare the house players' commands. Needs the match setup")
    args = ask.parse_args()
    table = [list(r.values()) for r in errors()]
    print(f"{'':<30}{f'D01-D06 at launch, {table[0][7]}':>27}{f'Simulated play, {table[0][8]}':>27}")
    print(f"{'Skater poses':<30}" + f"{'Middle':>9}{'9 in 10':>9}{'Worst':>9}" * 2)
    for what, *e in table:
        print(f"{what:<30}" + "".join(f"{x:>9.2f}" for x in e[:6]))
    if args.house:
        house()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        data = build()
        np.savez_compressed(args.out, **data)
        print(f"Wrote {len(data['id'])} starts to {args.out}.")


if __name__ == "__main__":
    main()
