"""Is he set up to shoot when he comes into range, and if not, how do people fix it? Needs numpy and packs 1 to 12.

    python -m examples.craft.shifts all --fetch
    python -m research.approach.ready

Half a minute. A visit begins when a skater has the puck within 22 metres of the net and ends when he shoots hard, goes
out, or has been without the puck for half a second. We keep visits of 0.2 seconds or more. Left and right are seen from
him, so that his stick is on the right. The numbers go to ready.json.

Set up: the puck is out to one side by 0.3 metres or more, and the net is on the other side or within 10 degrees of his
nose. Wrong side: net and puck are on the same side. Else the puck is in front of him.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from research.approach.practice import holder
from research.approach.run import HZ, LINE, NET, SKATERS, from_tape, shots
from research.replays import games, load

SHIFTS = "none-touch", "short-touch", "inside-touch"
OUT, AHEAD = .3, 10                     # metres to the side of him, degrees off his nose
WRONG, FRONT, READY = -1, 0, 1
BRIDGE, SHORTEST = 15, 6                # decisions without the puck, decisions of a visit
WAYS = "not set up", "puck", "nose", "both"
LATER, STILL = 15, 20                   # the second look, and how long a visit must last to count for it


def pose(net, puck):
    """Set up, in front or on the wrong side. Degrees and metres, + is toward the stick."""
    return np.where(abs(puck) < OUT, FRONT, np.where((abs(net) <= AHEAD) | (net * puck < 0), READY, WRONG))


def seen(puck, body, me, hand):
    """Metres to the net, degrees from his nose to the net, metres from him to the puck, sideways."""
    to = np.stack([-body[:, me, 0], (1 if me < 5 else -1) * NET - body[:, me, 1]], 1)
    nose = body[:, me, 4:6]
    right = np.stack([nose[:, 1], -nose[:, 0]], 1) * hand
    net = np.degrees(np.arctan2((to * right).sum(1), (to * nose).sum(1)))
    return np.linalg.norm(to, axis=1), net, ((puck[:, [0, 2]] - body[:, me, :2]) * right).sum(1)


def visits(far, has, hard=()):
    """Every visit of one skater: did it end with a hard shot, and its moments up to the last one with the puck."""
    t, n = 0, len(far)
    while t < n:
        if not has[t] or far[t] >= LINE:
            t += 1
            continue
        start = last = t
        while t < n and far[t] < LINE + 1 and t - last <= BRIDGE and not any(start <= s <= t for s in hard):
            last = t if has[t] else last
            t += 1
        while t < n and has[t] and any(start <= s <= t for s in hard):      # the puck is still leaving him
            t += 1
        t = max(t, start + 1)
        if last - start + 1 >= SHORTEST:
            yield any(start <= s <= last + 3 for s in hard), slice(start, last + 1)


def carried(game):
    """All visits of a game: its stretch, the skater, his hand, far, net, side and has there, and the visit."""
    for k, part in enumerate(game.stretches()):
        puck, body = game.puck[part].astype(float), game.body[part].astype(float)
        if len(puck) < 20:
            continue
        gap = np.linalg.norm(body[:, :, 7:10] - puck[:, None, :3], axis=2)
        own, hard = holder(puck, body), list(shots(puck, gap, np.linalg.norm(body[:, :, 2:4], axis=2), SKATERS))
        for me in np.flatnonzero(SKATERS):
            all_of_it = *seen(puck, body, me, game.hand[k][me]), own == me
            for v in visits(all_of_it[0], own == me, [s["frame"] for s in hard if s["actor"] == me]):
                yield part, int(me), int(game.hand[k][me]), all_of_it, *v


def people(names):
    for name in names:
        for *_, all_of_it, hard, visit in carried(load(name)):
            yield name, hard, *(v[visit] for v in all_of_it)


def bots(name, folder):
    from examples.craft.shifts import readings
    for j, leg, tape in readings(name, folder):
        roles, me = np.array(leg["roles"]), 0 if j % 2 else 5
        shift = from_tape(tape, roles)
        puck, body = shift.puck.astype(float), shift.body.astype(float)
        all_of_it = *seen(puck, body, me, shift.hand[0][me]), holder(puck, body, roles > 0) == me
        for hard, visit in visits(all_of_it[0], all_of_it[-1]):
            yield j // 2, hard, *(v[visit] for v in all_of_it)


def fixed_by(net, side):
    """For a visit that starts on the wrong side: how he got set up, as a number in WAYS for every moment."""
    puck, nose = side * side[0] < 0, (net * net[0] < 0) | (abs(net) <= AHEAD)
    return np.where(pose(net, side) != READY, 0, puck + 2 * nose)


def crossings(side, has):
    """How often the puck goes from one side of him to the other."""
    s = np.where(side > OUT, 1, np.where(side < -OUT, -1, 0))[has]
    return int((np.diff(s[s != 0]) != 0).sum())


def summary(found):
    first = np.array([int(pose(net[0], side[0])) for *_, net, side, _ in found])
    seconds = sum(has.sum() for *_, has in found) / HZ
    turn = np.concatenate([abs(np.diff(np.unwrap(np.radians(net)))) * HZ for *_, net, _, _ in found])
    fixed, ways, waits = 0, dict(puck=0, nose=0, both=0), []
    for *_, net, side, _ in (v for v, k in zip(found, first) if k == WRONG):
        how = fixed_by(net, side)
        at = np.flatnonzero((how[1:] > 0) & (how[:-1] > 0)) + 1     # two decisions in a row
        if len(at):
            t, fixed = at[0], fixed + 1
            ways[WAYS[how[t]]] += 1
            waits.append(t / HZ)
    changes = sum(crossings(side, has) for *_, side, has in found)
    return {"visits": len(found), "at first": {k: int((first == v).sum()) for k, v in
                                              (("set up", READY), ("in front", FRONT), ("wrong side", WRONG))},
            "wrong side, set up later": fixed, "by moving": ways,
            "seconds until then": round(float(np.median(waits)), 2) if waits else None,
            "seconds with the puck": round(seconds, 1), "the puck changes sides, per second": round(changes / seconds, 2),
            "turning, rad/s": round(float(turn.mean()), 2)}


def fixes(found):
    """Wrong side at first. Half a second later: which way did he fix it, and how often does a hard shot follow?

    On equal terms: a linear fit that also knows how far off the net was, how far the puck was from him and on which side.
    """
    rows = []
    for game, hard, far, net, side, _ in found:
        if len(net) >= STILL and pose(net[0], side[0]) == WRONG:
            way = 0 if pose(net[LATER], side[LATER]) != READY else 1 if side[LATER] * side[0] < 0 else 2
            rows.append((game, way, hard, far[0], abs(net[0]), abs(side[0]), net[0] > 0))
    game, way, hard, *start = (np.array(v) for v in zip(*rows))
    x = np.column_stack([np.ones(len(way)), way == 1, way == 2, *start]).astype(float)
    parts, rng = [np.flatnonzero(game == g) for g in np.unique(game)], np.random.default_rng(1)
    draws = [np.concatenate([parts[j] for j in rng.integers(len(parts), size=len(parts))]) for _ in range(1000)]

    def cell(f):
        return [round(float(v), 3) for v in (f(slice(None)), *np.quantile([f(d) for d in draws], (.025, .975)))]

    def share(k):
        return lambda d: hard[d][way[d] == k].mean()

    out = {name: dict(visits=int((way == k).sum()), hard_shot=cell(share(k)))
           for k, name in enumerate(("not set up", "moved the puck", "turned"))}
    def fit(d):
        return np.linalg.lstsq(x[d], hard[d].astype(float), rcond=None)[0]

    out["puck minus turn"] = cell(lambda d: share(1)(d) - share(2)(d))
    out["puck minus not set up"] = cell(lambda d: share(1)(d) - share(0)(d))
    out["on equal terms"] = {"puck minus turn": cell(lambda d: fit(d) @ [0, 1, -1, 0, 0, 0, 0]),
                             "puck minus not set up": cell(lambda d: fit(d)[1]),
                             "turn minus not set up": cell(lambda d: fit(d)[2])}
    return out


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("--folder", type=Path, default=Path("local/entries"))
    args = ask.parse_args()
    names, out = games("train"), {}
    first, second = list(people(names[:80])), list(people(names[80:120]))
    for key, found in (("people, packs 1-8", first), ("people, packs 9-12", second), ("people", first + second)):
        out[key] = summary(found) | {"half a second after the wrong side": fixes(found)}
    for name in SHIFTS:
        out[name] = summary(list(bots(name, args.folder)))
    Path(__file__).with_name("ready.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for key, r in out.items():
        print(key, json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
