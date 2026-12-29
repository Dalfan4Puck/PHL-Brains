"""Export how people get out of a bad setup, as rows to train on. Needs numpy and the training packs 1 to 12.

    python -m research.approach.export                      # writes local/approach/wrong-side.npz, about a minute

One row is a visit from ready.py that begins with net and puck on the same side of a skater. x holds the 67 inputs of
examples/craft/hands.py at that moment. The next 15 decisions follow, the first one being that same moment. Everything
comes from the public replays. Left and right are mirrored by hand, so + is always toward the side of his stick.

    from research.approach.export import FIT, CHECK, read
    d = read("local/approach/wrong-side.npz")
    x, mask = d["x"][d["group"] == FIT], d["mask"][d["group"] == FIT]

    game, sample, slot, hand    where it is from. load(f"G{game:03d}").puck[sample] is the puck. hand is 1 or -1
    shift, tick, period         the same moment in the packs, tick counts from the start of the shift
    group                       FIT: G059 to G084 and G090 to G104. CHECK: G085 to G089. OTHER: do not mix them in
    x                           n,67   what he knows. Keys are the ones he pressed next, as in human.npz
    mask                        n,15   the visit still goes on. All below is zero where it does not
    puck, net, far              n,15   metres to his side, degrees off his nose, metres to the net
    control, near               n,15   the sensor close_control. near: nobody else is closer to the puck, within .88 m
    change                      n,15   0 not set up, 1 by moving the puck, 2 by turning, 3 both
    length, end                 decisions of the whole visit, and how it ended, a number in ENDS
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from examples.craft.hands import inputs
from phl_brains.ctu.geometry import board
from research.approach.ready import BRIDGE, LINE, WAYS, WRONG, carried, fixed_by, pose
from research.approach.run import NET
from research.replays import games, load

STEPS = 15
FIT, CHECK, OTHER = 0, 1, 2
ENDS = "hard shot", "went out", "lost the puck", "play stopped"
KEYS = 4, 5, 0, 1, 2                    # strafe, drive, sprint, pivot and brake among the flags of a game


def sensors(puck, body, flag, me, hand):
    """The first 41 sensors of one skater for a whole stretch, without the clock, his place and his own net."""
    z, side, q = np.zeros((len(puck), 41), "f4"), 1 if me < 5 else -1, body[:, me]
    front = q[:, 4:6] / np.linalg.norm(q[:, 4:6], axis=1, keepdims=True)
    right = np.stack([front[:, 1], -front[:, 0]], 1)

    def local(v):
        return np.stack([(v * right).sum(1), (v * front).sum(1)], 1)

    me_at, speed, goal = q[:, :2], q[:, 2:4], np.array([0, side * NET]) - q[:, :2]
    rail, out = board(me_at.astype("f4"))
    z[:, 2], z[:, 3:5], z[:, 5], z[:, 6:10] = np.linalg.norm(speed, axis=1), local(speed), q[:, 6], flag[:, me, :4]
    z[:, 10], z[:, 13], z[:, 14] = hand, right[:, 1] * side, front[:, 1] * side
    z[:, 15:17], z[:, 18] = local(puck[:, [0, 2]] - me_at), puck[:, 1]
    z[:, 17] = np.linalg.norm(z[:, 15:17], axis=1)
    z[:, 23] = ((puck[:, [0, 2]] - me_at) * (speed - puck[:, [3, 5]])).sum(1) / np.maximum(z[:, 17], .05)
    z[:, 19:21], z[:, 21], z[:, 22] = local(puck[:, [3, 5]]), puck[:, 4], np.linalg.norm(puck[:, [3, 5]], axis=1)
    z[:, 24:26], z[:, 26], z[:, 27:29] = local(q[:, [7, 9]] - me_at), q[:, 8], local(q[:, [10, 12]])
    z[:, 29] = np.linalg.norm(q[:, 7:10] - puck[:, :3], axis=1)
    z[:, 30:32], z[:, 32] = local(goal), np.linalg.norm(goal, axis=1)
    z[:, 36], z[:, 37:39], z[:, 39] = rail, local(out), (speed * out).sum(1)
    z[:, 40] = (z[:, 29] < .88) & (np.linalg.norm(speed - puck[:, [3, 5]], axis=1) < 8) & (puck[:, 1] < .5)
    return z


def features(z, flag, me):
    """The 67 inputs of the hands. The keys of the next frame are the ones he presses now."""
    before = np.concatenate([z[:1, 13:15], z[:-1, 13:15]])
    pressed = np.concatenate([flag[1:, me], flag[-1:, me]])[:, KEYS]
    return inputs(z, before, flag[:, me, 6].astype("f4"), pressed.astype("f4"))[0]


def group(game):
    return CHECK if 85 <= game <= 89 else FIT if 59 <= game <= 104 else OTHER


def rows(name):
    game, last = load(name), None
    for part, me, hand, (far, net, side, has), hard, visit in carried(game):
        if pose(net[visit][0], side[visit][0]) != WRONG:
            continue
        if last != (part, me):
            last, flag = (part, me), game.flag[part]
            z = sensors(game.puck[part].astype(float), game.body[part].astype(float), flag, me, hand)
            x = features(z, flag, me)
        start, stop, n = visit.start, visit.stop, len(far)
        end = 0 if hard else 3 if stop + BRIDGE >= n else 1 if far[stop:stop + BRIDGE + 1].max() >= LINE + 1 else 2
        seen, at = slice(start, min(stop, start + STEPS)), part.start + start

        def ahead(v):
            return np.pad(v[seen], (0, STEPS - (seen.stop - start)))

        yield dict(game=int(name[1:]), sample=at, slot=me, hand=hand, shift=game.shift[at], tick=game.offset[at],
                   period=game.period[at], group=group(int(name[1:])), x=x[start].copy(), mask=ahead(np.ones(n, bool)),
                   puck=ahead(side), net=ahead(net), far=ahead(far), control=ahead(z[:, 40] > 0), near=ahead(has),
                   change=np.pad(fixed_by(net[seen], side[seen]), (0, STEPS - (seen.stop - start))),
                   length=stop - start, end=end)


KINDS = dict(game="i2", sample="i4", slot="i1", hand="i1", shift="i2", tick="i4", period="i1", group="i1", x="f4",
             mask="?", puck="f4", net="f4", far="f4", control="?", near="?", change="i1", length="i4", end="i1")


def table(names):
    found = [r for name in names for r in rows(name)]
    return {k: np.array([r[k] for r in found], kind) for k, kind in KINDS.items()}


def digest(d):
    """The same on every machine that gets the same arrays, whatever the zip file looks like."""
    whole = sha256()
    for k in KINDS:
        whole.update(k.encode() + str(d[k].shape).encode() + d[k].tobytes())
    return whole.hexdigest()


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in KINDS}


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("--out", type=Path, default=Path("local/approach/wrong-side.npz"))
    args = ask.parse_args()
    d = table(games("train"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **d)
    print(f"{len(d['x']):,} visits from {len(np.unique(d['game']))} games in {args.out}\narrays {digest(d)}")
    for name, k in (("fit", FIT), ("check", CHECK), ("other", OTHER)):
        m = d["group"] == k
        last = d["change"][m & (d["length"] >= STEPS), STEPS - 1]
        print(f"{name:6}{m.sum():6} visits, {(d['length'][m] >= STEPS).sum()} of 15 decisions or more. In the last of them:",
              ", ".join(f"{w} {(last == i).sum()}" for i, w in enumerate(WAYS)),
              "| ends:", ", ".join(f"{w} {(d['end'][m] == i).sum()}" for i, w in enumerate(ENDS)))


if __name__ == "__main__":
    main()
