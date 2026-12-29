"""One gives, one shoots at once: what does a house teammate make of a perfect pass across?

    python -m research.pass_across.mate --play local/mate-ten --count 10        needs Windows, Puck B1692, CTU S5 and the house weights
    python -m research.pass_across.mate --read local/mate-ten/result.npz        needs NumPy

The same 72 pairs of places as in drill.py. Our forward (slot 0) stands at A, a house forward (slot 1) stands at B with his stick on the
ice, and the house bench plays both of them and the goalie. The goalie first gets two seconds to find his place for the puck where it
starts. Then the scene runs for three seconds in one of five ways:

    has it     the puck already lies on the stick of the skater at B. He carries it there alone, and this is what we compare with
    pass       the puck leaves A for his stick with 8, 12 or 18 m/s. Nobody has to give it well
    keep       the puck lies on our forward's stick at A. The house decides for itself, and may pass

One rival skater stands 35 metres behind the play, because the house bench cannot think about a pass without a rival on the ice.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from phl_brains.ctu import openings
from phl_brains.ctu.geometry import NET, blade, body_axes, flat
from phl_brains.ctu.openings import Opening
from phl_brains.ctu.protocol import timing

from .drill import CASES, FLOOR, POSES, SETTLE, SPIN, begin, cases, follow, read

ARMS = "has it", "pass 8", "pass 12", "pass 18", "keep"
SKATERS = ("T14", 0), ("T14", 8), ("T06", 8), ("T06", 3)       # upright, stick on the ice in front. Left, right, left, right handed
LIMIT, AFTER = 90, 30                                          # three seconds, and one more for a shot that is on its way
CREW = np.array([1, 1, 0, 0, 3, 1, 0, 0, 0, 3])
ROW = "x", "out", "vx", "vout", "faces x", "faces out", "blade x", "blade height", "blade out", "touches"
TRACK = ("puck x", "puck height", "puck out", "puck vx", "puck vy", "puck vout", "goal", "iron", *(f"{who} {c}" for who in ("giver", "mate", "goalie") for c in ROW))

LOG = "decision", "actor", "carry 0, hold 1, handle 2, pass 3, shoot 4", "receiver", "carry", "hold", "handle", "pass", "shoot"      # then the bench's own chances
SHOTS = "actor", "tick", "metres out", "speed", "on target", "went in"


def turned(row, angle):
    """A standing skater turned around his own feet, seen from above, with his stick."""
    r, c, s = row.copy(), np.cos(angle), np.sin(angle)
    x, z = (r[[22, 24]] - r[[4, 6]])
    r[[22, 24]] = r[[4, 6]] + (c * x + s * z, c * z - s * x)
    h, w = np.sin(angle / 2), np.cos(angle / 2)
    for k in (7, 25):
        qx, qy, qz, qw = r[k:k + 4]
        r[k:k + 4] = w * qx + h * qz, w * qy + h * qw, w * qz - h * qx, w * qw - h * qy
    return r


def stand(code, slot, tip, toward):
    """The skater of a public opening stands still, faces this way (x, z) and has the tip of his stick at x, z."""
    (o,) = openings.schedule((code,))
    man = o.b[-1, slot].copy()
    man[[*range(11, 17), 19, 20, 21, *range(29, 35), *range(36, 48)]] = 0
    man[0], man[17] = 1, 1
    now = body_axes(man[None])[1][0]
    man = turned(man, np.arctan2(toward[0], toward[1]) - np.arctan2(now[0], now[1]))
    move = np.asarray(tip) - flat(blade(man[None])[0])[0]
    man[[4, 6]] += move
    man[[22, 24]] += move
    return man


def scene(case, k, he):
    """34 frames of history: our forward's stick at A, the mate's at B, both half turned to each other and to the net."""
    a, b = (np.array([case[0], NET - case[1]]), np.array([case[2], NET - case[3]]))
    unit = lambda v: v / np.linalg.norm(v)
    net, men = np.array([0., NET]), np.zeros((34, 10, 48), "f")
    for slot, tip, other in ((0, a, b), (1, b, a)):
        men[:, slot] = stand(*SKATERS[(k + slot) % len(SKATERS)], tip, unit(unit(net - tip) + .8 * unit(other - tip)))
    (o,) = openings.schedule((POSES[int(case[4])],))
    for slot, x, z in ((5, 3., 0.), (4, 0., -38.5)):
        man = o.b[-1, slot].copy()
        man[[*range(11, 17), 19, 20, 21, *range(29, 35), *range(36, 48)]] = 0
        move = np.array([x, z]) - man[[4, 6]]
        man[[4, 6]] += move
        man[[22, 24]] += move
        men[:, slot] = man
    men[:, 9] = he
    return men


def shift(ice, team, men, puck, speed, aim):
    """Play the scene. Returns one row of TRACK per physics step, the decisions of the house bench, and the shots of both skaters."""
    from phl_brains.ctu import finish, score
    f = np.zeros((34, 12), "f")
    f[:, 0], f[:, 4:7] = np.arange(-33, 1), (puck[0], FLOOR, NET - puck[1])
    f[-1, 7], f[-1, 9] = speed[0], -speed[1]
    team.skating.assign(1)
    team.begin(Opening("mate", "shot", 0, f, men, CREW, SPIN, "2v1-g"))
    seen, tape, done = [ice.begin(f[-1], men[-1], SPIN, aim)], [], False
    for k in range(LIMIT + AFTER):
        now = seen[-1]
        if now.f[11] or now.f[6] > NET + 1.2 or k >= LIMIT and now.f[9] < 4:
            break
        u = team.step(now)
        frame, raw = ice.interval(timing(k), u, team.skating.wrists(now, k, u))
        seen.append(frame)
        tape.append(raw)
    raw = np.vstack(tape)
    men, hits = score.samples(seen, raw)
    rows = [raw[:, 4], raw[:, 5], NET - raw[:, 6], raw[:, 7], raw[:, 8], -raw[:, 9], raw[:, 11], (raw[:, 619:621] > 0).any(1)]
    for slot in (0, 1, 9):
        m, tip = men[:, slot], blade(men[:, slot])[0]
        rows += [m[:, 4], NET - m[:, 6], m[:, 11], -m[:, 13], *(body_axes(m)[1] * (1, -1)).T, tip[:, 0], tip[:, 1], NET - tip[:, 2], (hits[:, slot][:, [0, 1, 6, 7]] > .002).any(1)]
    log = [[r[0], r[1], r[2], r[4], *r[21:26]] for r in team.skating.benches[0].logs]
    shots = [[e["actor"], e["tick"], e["depth"], e["speed"], e["onTarget"], e["result"] in ("goal", "plane")] for e in finish.attempts(raw, men, hits) if e["actor"] < 2]
    return np.column_stack(rows).astype("f4"), np.array(log, "f4").reshape(-1, len(LOG)), np.array(shots, "f4").reshape(-1, len(SHOTS))


def play(folder, rows, ice=None, team=None, said=print):
    """Play these cases and keep everything in folder/result.npz. A test can bring its own rink."""
    if ice is None:
        import torch
        from phl_brains.ctu import cli, house
        from research.flight.local import open_ice
        cli.numerics()
        with torch.inference_mode(), open_ice(folder) as real:
            return play(folder, rows, real, house.load(), said)
    places, notes, tracks, logs, shots, ticks = cases(), [], [], [], [], 0
    for c in rows:
        case, he = places[c], {}
        for spot, at in (("a", case[:2]), ("b", case[2:4])):
            first = begin(POSES[int(case[4])], at)
            seen, track = follow(ice, team, first, (at[0], FLOOR, at[1], 0., 0., 0.), SETTLE)
            he[spot] = first.after(seen)
            ticks += len(track) + 55
        way = (case[2:4] - case[:2]) / np.hypot(*(case[2:4] - case[:2]))
        for arm, name in enumerate(ARMS):
            spot, puck, speed = ("b", case[2:4], 0.) if name == "has it" else ("a", case[:2], 0. if name == "keep" else float(name.split()[1]))
            men = scene(case, c, he[spot].b[:, 9])
            track, log, shot = shift(ice, team, men, puck, way * speed, _aim(men[-1], he[spot]))
            notes.append((c, arm))
            tracks.append(track)
            logs.append(log)
            shots.append(shot)
            ticks += len(track) + 55
        said("case", c)
    if ice.total != ticks:
        raise ValueError("Missing physics steps")
    data = dict(cases=places.astype("<f4"), rows=np.array(notes, "<i4"), ends=np.cumsum([0, *map(len, tracks)]).astype("<i4"), track=np.vstack(tracks).astype("<f4"),
                logends=np.cumsum([0, *map(len, logs)]).astype("<i4"), log=np.vstack(logs).astype("<f4"),
                shotends=np.cumsum([0, *map(len, shots)]).astype("<i4"), shots=np.vstack(shots).astype("<f4"))
    Path(folder).mkdir(parents=True, exist_ok=True)
    with (Path(folder) / "result.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    return data


def outcomes(d):
    """One row per scene: did the mate get the puck, how long until he shot, and did our team score."""
    out = []
    for r, (case, arm) in enumerate(d["rows"]):
        t = d["track"][d["ends"][r]:d["ends"][r + 1]]
        shots = d["shots"][d["shotends"][r]:d["shotends"][r + 1]]
        log = d["log"][d["logends"][r]:d["logends"][r + 1]]
        touch = np.flatnonzero(t[:, TRACK.index("mate touches")] > 0)
        got = touch[0] if len(touch) else -1
        first = shots[(shots[:, 0] == 1) & (shots[:, 1] >= got)] if got >= 0 else shots[:0]
        side = np.sign(d["cases"][case, 0] - d["cases"][case, 2])
        he = t[max(got, 0), [TRACK.index("goalie x"), TRACK.index("goalie out")]]
        out.append(dict(case=int(case), arm=int(arm), goal=bool((t[:, TRACK.index("goal")] > 0).any()), got=got / 100 if got >= 0 else np.nan,
                        wait=(first[0, 1] - got) / 100 if len(first) else np.nan, on=bool(len(first) and first[0, 4]), straight=bool(len(first) and first[0, 5]),
                        anybody=len(shots) > 0, goalie=float(he[0] * side), passes=int((log[:, 2] == 3).sum()), gave=bool(((log[:, 2] == 3) & (log[:, 1] == 0)).any())))
    return out


def table(rows, draws=4000):
    """Per arm: how often our team scored within three seconds, with a 95% interval from drawing whole cases."""
    names = sorted({r["case"] for r in rows})
    pick = np.random.default_rng(1).multinomial(len(names), np.full(len(names), 1 / len(names)), draws)
    out = {}
    for arm, name in enumerate(ARMS):
        mine = {r["case"]: r for r in rows if r["arm"] == arm}
        goal = np.array([mine[c]["goal"] for c in names], float)
        waits = [mine[c]["wait"] for c in names if mine[c]["wait"] == mine[c]["wait"]]
        base = np.array([r["goal"] for c in names for r in rows if r["case"] == c and r["arm"] == 0], float)
        out[name] = dict(scenes=len(names), goals=int(goal.sum()), share=[float(goal.mean()), *np.quantile(pick @ goal / len(names), (.025, .975)).tolist()],
                         more_than_has_it=[float((goal - base).mean()), *np.quantile(pick @ (goal - base) / len(names), (.025, .975)).tolist()],
                         mate_touched=int(sum(mine[c]["got"] == mine[c]["got"] for c in names)), mate_shot=len(waits), within_half_a_second=int(sum(w <= .5 for w in waits)),
                         middle_wait=float(np.median(waits)) if waits else None, on_target=int(sum(mine[c]["on"] for c in names)), straight_in=int(sum(mine[c]["straight"] for c in names)),
                         we_gave=int(sum(mine[c]["gave"] for c in names)))
    return out


def show(t):
    print("Arm      scenes  mate touched  mate shot  within .5 s  middle wait  on target  straight in  goals in 3 s")
    for name, r in t.items():
        wait = "   -  " if r["middle_wait"] is None else f"{r['middle_wait']:4.2f} s"
        print(f"{name:8s} {r['scenes']:5d} {r['mate_touched']:12d} {r['mate_shot']:11d} {r['within_half_a_second']:11d}      {wait} {r['on_target']:10d} {r['straight_in']:11d}     {r['goals']:4d}  "
              "{:.0%} [{:.0%}, {:.0%}], against has it {:+.0%} [{:+.0%}, {:+.0%}]".format(*r["share"], *r["more_than_has_it"]))


def _aim(men, moment):
    """Where the wrists point: read from the poses, and for the goalie what he had."""
    from phl_brains.ctu.protocol import angles
    aim = angles(men)
    aim[9] = moment.aim[9]
    return aim


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--play", type=Path, help="a new folder. Plays in the game")
    p.add_argument("--read", type=Path, help="a result.npz")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--count", type=int, default=CASES)
    args = p.parse_args()
    if not args.play and not args.read:
        p.error("Say --play or --read")
    show(table(outcomes(play(args.play, range(args.offset, min(args.offset + args.count, CASES))) if args.play else read(args.read))))


if __name__ == "__main__":
    main()
