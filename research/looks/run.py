"""He sees the net. What keeps him from shooting? Needs numpy, the training packs and four recorded series.

    python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12
    python -m examples.drive.duels --fetch
    python -m examples.craft.shifts all --fetch
    python -m research.looks.run

Half a minute with two processes. A look: the puck is under control 4.5 to 23.5 metres from the net, the net is in front of
him, and it shows five degrees or more from where the puck will be 0.15 seconds later. Gaps of up to five decisions belong
to the same look, and looks of fewer than three decisions do not count. A look ends with the decision in which he starts a
swing. For a person we only know when he shot, so his looks end ten decisions, 0.33 seconds, before a hard shot. "To the
shot" keeps those too. Each condition of the shooter (examples/pulse/player.py, window) is then counted for every decision
of a look. A player with that shooter swings at his first good moment and people wait, so "to the first good moment" cuts the looks
of both there. G113 to G120 are closed for new work, so nothing here reads them. The numbers go to results.json.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np

from phl_brains.ctu.tracking import HALF, shots
from research.approach.export import sensors
from research.approach.run import HZ, SKATERS, from_tape
from research.replays import games, load

NEAR, FAR, NET_SEEN, AHEAD = 4.5, 23.5, 5, 1        # metres, metres, degrees, metres
BRIDGE, SHORTEST, CONTROL, WINDUP = 5, 3, .88, 10
SMALL, BIG, CLOSE, LONG, OUTSIDE = .81, 2.16, 1.16, 2.52, .018      # the shooter's angle, the distance to the puck, the blade
STRAIGHT, WHILE = 20, 12                            # degrees off his nose, decisions: a look straight at the net that lasts
SPOTS = np.array([(a, b) for a in np.arange(-31, 22) / 10 for b in np.arange(-10, 30) / 10])  # to his stick side, ahead
OPEN = 112                                          # games. The eight after them are kept for the final test of finishing
SERIES = "none-touch", "short-touch", "inside-touch"
FAULTS = ("puck too far from him", "puck too near to him", "angle too small", "angle too big",
          "blade not behind the puck", "blade too far from the puck")


def in_view(z):
    """Degrees between the posts, from where the puck will be 0.15 seconds later. The columns are the sensors of a brain."""
    dx, dz = z[:, 30] - z[:, 15] - .15 * z[:, 19], z[:, 31] - z[:, 16] - .15 * z[:, 20]
    deep, wide = z[:, 13] * dx + z[:, 14] * dz, z[:, 13] * dz - z[:, 14] * dx
    return np.degrees(np.arctan2(2 * HALF * deep, deep ** 2 + wide ** 2 - HALF ** 2))


def pose(z):
    """The shooter's angle, how far the blade is behind the puck, and metres from the shoulder to the puck."""
    side, ahead, hand = z[:, 15], z[:, 16], z[:, 10]
    s = np.where(z[:, 30] < side, 1, -1)
    puck = np.arctan2((side + .5 * hand) * s, ahead - .3)
    blade = np.arctan2((z[:, 24] + .5 * hand) * s, z[:, 25] - .3)
    return puck - np.arctan2((z[:, 30] - side) * s, z[:, 31] - ahead), blade - puck, np.hypot(side + .5 * hand, ahead - .3)


def window(z):
    """May the shooter start? The two sets of conditions of examples/pulse/player.py."""
    angle, behind, far = pose(z)
    up = (z[:, 40] > 0) & (z[:, 9] == 0)
    wide = up & (z[:, 29] < .72) & (z[:, 18] < .27) & (z[:, 32] > NEAR) & (z[:, 32] <= FAR) & (z[:, 31] > AHEAD)
    wide &= (angle > SMALL) & (angle < BIG) & (behind > OUTSIDE) & (far > CLOSE) & (far < LONG)
    tight = up & (z[:, 29] < .66) & (z[:, 18] < .29) & (z[:, 32] > 4.25) & (z[:, 32] <= 21.5) & (z[:, 31] > .75)
    return wide | tight & (angle > .98) & (angle < 2) & (behind > .055) & (far > 1.2) & (far < 2.42)


def place(z):
    """Where could he shoot from now, if only the puck were there? The nearest such spot: metres to his stick side, metres
    ahead of him, and how far the puck is from it. Zero metres if it lies right already."""
    out = np.zeros((len(z), 3))
    for i, row in enumerate(z):
        spots = np.vstack([[row[15] * row[10], row[16]], SPOTS])
        moved = np.repeat(row[None], len(spots), 0)
        moved[:, 15], moved[:, 16] = spots[:, 0] * row[10], spots[:, 1]
        angle, _, far = pose(moved)
        away = np.hypot(*(spots - spots[0]).T)
        k = np.where((angle > SMALL) & (angle < BIG) & (far > CLOSE) & (far < LONG), away, 9).argmin()
        out[i] = *spots[k], away[k]
    return out


def looks(z, shot=(), early=0):
    """The looks of one skater. shot: the decisions in which he starts a swing, or shoots hard. early: leave out this many."""
    view, ready, (angle, behind, far) = in_view(z), window(z), pose(z)
    has = (z[:, 40] > 0) & (z[:, 9] == 0)
    at = np.flatnonzero(has & (z[:, 32] > NEAR) & (z[:, 32] <= FAR) & (z[:, 31] > AHEAD) & (view >= NET_SEEN))
    if not len(at):
        return
    for part in np.split(at, np.flatnonzero(np.diff(at) > BRIDGE) + 1):
        if len(part) < SHORTEST:
            continue
        start, stop = int(part[0]), int(part[-1]) + 1
        mine = [int(s) for s in shot if start <= s <= stop + 3]
        r = slice(start, min([stop, *(s + 1 - early for s in mine)]))
        if r.stop <= r.start:                       # he had begun before he saw the net
            continue
        first = np.flatnonzero(ready[r] & (view[r] >= NET_SEEN))[:1]
        puck, net = z[r, 15:17] * [z[start, 10], 1], np.degrees(np.arctan2(z[r, 30] * z[start, 10], z[r, 31]))
        faults = far[r] > LONG, far[r] < CLOSE, angle[r] < SMALL, angle[r] > BIG, behind[r] < OUTSIDE, z[r, 29] > .72
        yield dict(start=start, n=r.stop - r.start, shot=bool(mine), ready=int((ready[r] & (view[r] >= NET_SEEN)).sum()),
                   puck=puck[0], got=[(int(k), *puck[k], net[k]) for k in first], spot=place(z[start:start + 1])[0],
                   far=far[r], faults=np.stack(faults, 1), metres=(z[start, 32], z[r.stop - 1, 32]),
                   net=float(net[0]), view=float(view[r].max()))


def if_right(found):
    """In how many looks would he have been ready if one thing had always been right?"""
    without = lambda *out: sum(bool((~np.delete(e["faults"], out, 1)).all(1).any()) for e in found)
    return dict(nothing=without(), blade=without(4, 5), angle=without(2, 3), distance=without(0, 1), distance_and_angle=without(0, 1, 2, 3))


def reach(z):
    """Metres from the shoulder to the puck whenever he has it, near the net or not."""
    return pose(z)[2][z[:, 40] > 0]


def person(name):
    game, found, whole, held = load(name), [], [], []
    for k, part in enumerate(game.stretches()):
        puck, body, flag = game.puck[part].astype(float), game.body[part].astype(float), game.flag[part]
        if len(puck) < 20:
            continue
        gap = np.linalg.norm(body[:, :, 7:10] - puck[:, None, :3], axis=2)
        hard = list(shots(puck, gap, np.linalg.norm(body[:, :, 2:4], axis=2), SKATERS))
        for me in np.flatnonzero(SKATERS):
            if gap[:, me].min() < CONTROL:
                z = sensors(puck, body, flag, me, game.hand[k][me])
                mine = [s["frame"] for s in hard if s["actor"] == me]
                found += [dict(e, game=name) for e in looks(z, mine, WINDUP)]
                whole += [dict(e, game=name) for e in looks(z, mine)]
                held.append(reach(z))
    return found, np.concatenate(held), whole


def bot(d):
    """d: obs (decisions, sensors), offset (where each shift starts, and the end), begins (1 where he starts a swing)."""
    found = []
    for j, (a, b) in enumerate(zip(d["offset"], d["offset"][1:]), 1):
        found += [dict(e, game=j) for e in looks(d["obs"][a:b], np.flatnonzero(d["begins"][a:b]))]
    return found, reach(d["obs"])


def touch(name, folder):
    """Distance to the puck in a recorded series: our skater with Touch, and Gather with the old hands."""
    from examples.craft.shifts import readings
    ours, gather = [], []
    for j, leg, tape in readings(name, folder):
        roles = np.array(leg["roles"])
        shift = from_tape(tape, roles)
        for me, out in (0 if j % 2 else 5, ours), (5 if j % 2 else 0, gather):
            out.append(reach(sensors(shift.puck.astype(float), shift.body.astype(float), shift.flag, me, shift.hand[0][me])))
    return np.concatenate(ours), np.concatenate(gather)


def spread(v):
    return dict(seconds=round(len(v) / HZ, 1), quarters=[round(float(x), 2) for x in np.percentile(v, (25, 50, 75))],
                too_far=round(float((v > LONG).mean()), 3), too_near=round(float((v < CLOSE).mean()), 3))


def summary(found, held):
    game, n = np.array([e["game"] for e in found]), np.array([e["n"] for e in found])
    parts, rng = [np.flatnonzero(game == g) for g in np.unique(game)], np.random.default_rng(1)
    draws = [np.concatenate([parts[j] for j in rng.integers(len(parts), size=len(parts))]) for _ in range(1000)]

    def share(v, by):
        """A share and its 95% interval from drawing whole games or shifts."""
        v = np.asarray(v, float)
        ends = np.quantile([v[d].sum() / by[d].sum() for d in draws], (.025, .975))
        return [round(float(x), 3) for x in (v.sum() / by.sum(), *ends)]

    def how(e):
        """In the looks that became ready later: how long it took, how far he turned and how far the puck moved."""
        late = [(k["got"][0], k) for k in e if k["got"][0][0]]
        if not late:
            return {}
        rows = [(g[0] / HZ, abs(g[3] - k["net"]), np.hypot(g[1] - k["puck"][0], g[2] - k["puck"][1]), abs(g[3])) for g, k in late]
        stick = np.mean([g[1] > np.tan(np.radians(g[3])) * g[2] for g, k in late])
        names = "seconds", "degrees turned", "metres moved", "net off the nose"
        middle = {n: round(float(v), 2) for n, v in zip(names, np.median(rows, 0))}
        return dict(later=len(late), stick_side=round(float(stick), 2), **middle)

    one, straight = np.ones(len(found)), [e for e in found if abs(e["net"]) < STRAIGHT and e["n"] >= WHILE]
    got = [e for e in straight if e["got"]]
    first = [e["faults"][:e["got"][0][0] + 1 if e["got"] else None] for e in found]     # as if everybody shot at the first good moment
    m = np.array([len(f) for f in first])
    soon = [(bool(e["got"]), abs(e["net"]) < STRAIGHT and len(f) >= WHILE) for e, f in zip(found, first)]
    lies = np.array([not e["faults"][:, :4].any(1).all() for e in found])               # the puck was once in a place to shoot from
    good = np.array([e["ready"] > 0 for e in found])
    return {"looks": len(found), "per 10 seconds with the puck": round(10 * len(found) / (len(held) / HZ), 2),
            "seconds, quarters": [round(float(x), 2) for x in np.percentile(n / HZ, (25, 50, 75))],
            "ready at some time": share([e["ready"] > 0 for e in found], one),
            "shot or swing": share([e["shot"] for e in found], one),
            "moments": int(n.sum()), "all in order": share([e["ready"] for e in found], n),
            **{k: share([e["faults"][:, i].sum() for e in found], n) for i, k in enumerate(FAULTS)},
            "puck too far or too near": share([e["faults"][:, :2].sum() for e in found], n),
            "straight at the net for 0.4 s": dict(looks=len(straight), ready=len(got), **how(got)),
            "puck in its place at some time": share(lies, one), "ready, if the puck was in its place": share(lies & good, lies),
            "to the first good moment": {
                "all in order": share(good, m), **{k: share([f[:, i].sum() for f in first], m) for i, k in enumerate(FAULTS)},
                "puck too far or too near": share([f[:, :2].any(1).sum() for f in first], m),
                "straight at the net for 0.4 s": dict(looks=sum(s for _, s in soon), ready=sum(g and s for g, s in soon))},
            "metres from the nearest spot, quarters":
                [round(float(x), 2) for x in np.percentile([e["spot"][2] for e in found], (25, 50, 75))],
            "metres to the puck": spread(held)}


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("--drive", type=Path, default=Path("local/drive-games"))
    ask.add_argument("--shifts", type=Path, default=Path("local/entries"))
    ask.add_argument("--reads", type=Path, help="Only count this recording, with obs, offset and begins as in drive-reads.npz")
    args = ask.parse_args()
    if args.reads:
        with np.load(args.reads, allow_pickle=False) as f:
            found, held = bot(dict(f))
        print(json.dumps(summary(found, held), indent=1))
        return
    from examples.drive.duels import sensors as recorded
    found, held = bot(recorded(args.drive))
    out = {"Drive": {**summary(found, held), "ready if this were always right": if_right(found)}}
    out["Drive"]["each look"] = [dict(shift=e["game"], time=round(e["start"] / HZ, 2), seconds=round(e["n"] / HZ, 2),
                                      metres=[round(float(v), 1) for v in e["metres"]], net=round(e["net"]),
                                      view=round(e["view"]), swing=e["shot"], ready=e["ready"],
                                      puck=[round(float(v), 1) for v in e["puck"]],
                                      spot=[round(float(v), 1) for v in e["spot"]],
                                      faults={k: round(float(v), 2) for k, v in zip(FAULTS, e["faults"].mean(0))}) for e in found]
    with ProcessPoolExecutor(2) as pool:
        done = list(pool.map(person, games("train")[:OPEN], chunksize=4))
    for label, part, k in (("people", slice(None), 0), ("people, packs 1-8", slice(80), 0),
                           ("people, packs 9-12", slice(80, None), 0), ("people, to the shot", slice(None), 2)):
        out[label] = summary(sum((d[k] for d in done[part]), []), np.concatenate([d[1] for d in done[part]]))
    pairs = [touch(name, args.shifts) for name in SERIES]
    out["metres to the puck in the 1v1 shifts"] = {**{name: spread(p[0]) for name, p in zip(SERIES, pairs)},
                                                   "Gather, old hands": spread(np.concatenate([p[1] for p in pairs]))}
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for k, r in out.items():
        print(k, json.dumps({a: b for a, b in r.items() if a != "each look"}, indent=1))


if __name__ == "__main__":
    main()
