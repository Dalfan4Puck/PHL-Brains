"""Does a pass beat the house goalie? The same ten shots from the same place, after a pass and without one.

    python -m research.pass_across.drill --play local/pass-ten --count 10       needs Windows, Puck B1692, CTU S5 and the house weights
    python -m research.pass_across.drill --read local/pass-ten/result.npz       needs NumPy

Nobody has to pass or shoot well here. The puck slides from place A to place B on its own, a perfect pass, and flies at the net on its
own, a perfect shot. Only the goalie plays. The rink can change the speed of the puck only at a reset, so every step below is a new
reset that gets the last 34 frames as its history:

    settle    the puck lies at A for two seconds, and the goalie finds his place
    slide     it slides to B: 8 m/s is a fast carry, 12 and 18 m/s are passes
    hold      it lies at B, as if a skater had stopped it
    shot      from B at 30 m/s: five places on the goal line, along the ice and high. At once, and 0.2 and 0.5 s after it arrived
    rest      the same shots after the puck lay at B for two seconds. This is what we compare with

Rink axes: x is sideways and out is the distance from the goal line, both as the attacker sees them. One skater has to be on the ice.
He stands 55 metres away.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from examples.finish.goalie import STANDS, TURNS, fly
from phl_brains.ctu import openings
from phl_brains.ctu.geometry import NET, body_axes, flat
from phl_brains.ctu.openings import Opening
from phl_brains.ctu.protocol import timing

CASES, GROUPS = 72, ((3.5, 5.5), (5.5, 7.5), (7.5, 10.))       # metres from B to the middle of the net, 24 cases each
FROM, WIDE_A, WIDE_B = (4., 10.), (15, 60), (10, 50)           # A: metres from the net, and degrees off the middle on the other side
POSES = "D01", "D02", "D04", "D06"                             # the goalies of these public openings stand upright
SPEEDS = 8., 12., 18.
WAITS = 0, 6, 15                                               # decisions between the arrival and the shot
SETTLE, HOLD, FLIGHT = 60, 24, 40
AIMS = tuple((x, y) for y in (0., .9) for x in (-1.35, -.7, 0., .7, 1.35))       # on the goal line. Height 0 slides along the ice
SHOT, FLOOR = 30., .076                                      # metres per second. The middle shot of our Finish leaves with 32 to 36
ROLES, SPIN = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 3]), np.array([0, 0, 0, 1, 0, 0, 0], "f")
KINDS = "settle", "slide", "hold", "shot", "same"
TRACK = "puck x", "puck height", "puck out", "goalie x", "goalie out", "goalie vx", "goalie vout", "faces x", "faces out", "slides", "touches", "iron", "goal"


def cases(n=CASES, seed=16):
    """A and B as (x, out), the goalie's pose, and nothing else. Any first few rows hold all three distances and both sides."""
    rng, rows = np.random.default_rng(seed), []
    while len(rows) < n:
        near, far = GROUPS[len(rows) % 3]
        side = 1 if len(rows) // 3 % 2 else -1
        a, b = np.radians(-side * rng.uniform(*WIDE_A)), np.radians(side * rng.uniform(*WIDE_B))
        ra, rb = rng.uniform(*FROM), rng.uniform(near, far)
        start, end = np.array([np.sin(a), np.cos(a)]) * ra, np.array([np.sin(b), np.cos(b)]) * rb
        way = end - start
        part = np.clip(((0, STANDS) - start) @ way / (way @ way), 0, 1)
        if min(start[1], end[1]) < 2.5 or np.hypot(*(start + part * way - (0, STANDS))) < 2.2:
            continue                                           # the goalie could reach the pass
        rows.append((*start, *end, len(rows) // 6 % len(POSES)))
    return np.array(rows)


def lift(way, height):
    """The upward speed with which a shot from the ice has this height after this many metres."""
    if height <= 0:
        return 0.
    low, high = 0., 25.
    for _ in range(40):
        rise = (low + high) / 2
        low, high = (rise, high) if fly(way, SHOT, rise, FLOOR)[1] < height else (low, rise)
    return rise


class Moment:
    """What the next reset gets to know: 34 frames of puck and players, and where the wrists point now."""
    def __init__(self, f, b, aim=None):
        self.f, self.b, self.aim = f, b, aim

    def after(self, frames):
        """The moment at the end of these frames. The first of them is this moment."""
        f = np.concatenate([self.f[:-1], np.stack([x.f for x in frames])])[-34:]
        b = np.concatenate([self.b[:-1], np.stack([x.b for x in frames])])[-34:]
        b[:, :, 46:] = 0
        return Moment(f, b, frames[-1].aim.copy())


def usual(x, out):
    """Where the house goalie stands sideways for a puck that rests at this place, from examples/finish."""
    return TURNS * x / np.hypot(x, out)


def begin(pose, at):
    """The goalie of a public opening stands still at his usual place for a puck at x, out. The skater stands far away."""
    (o,) = openings.schedule((pose,))
    b = np.zeros((34, 10, 48), "f")
    x, out = at
    for slot, place in ((9, (usual(x, out), NET - STANDS)), (0, (0., -15.))):
        man = o.b[-1, slot].copy()
        move = np.array([place[0] - man[4], 0, place[1] - man[6]], "f")
        man[4:7] += move
        man[22:25] += move
        man[[*range(11, 17), 19, 20, 21, *range(29, 35), *range(36, 48)]] = 0
        b[:, slot] = man
    f = np.zeros((34, 12), "f")
    f[:, 4:7] = x, FLOOR, NET - out
    return Moment(f, b)


def follow(ice, team, moment, puck, frames, until=None):
    """Put the puck there with this speed (x, height, out and their changes per second) and let the goalie answer.
    Ends after some decisions, or as soon as until(frame) holds. Returns the frames and one row of TRACK per physics step."""
    from phl_brains.ctu import score
    f, b = moment.f.copy(), moment.b.copy()
    f[:, 0] = np.arange(-33, 1)
    x, y, out, vx, vy, vout = puck
    f[-1, 4:10] = x, y, NET - out, vx, vy, -vout
    team.skating.assign(1)
    team.begin(Opening("pass", "shot", 0, f, b, ROLES, SPIN, "1v0-g"))
    seen, tape = [ice.begin(f[-1], b[-1], SPIN, moment.aim)], []
    for k in range(frames):
        if until is not None and until(seen[-1]):
            break
        u = team.step(seen[-1])
        wrists = team.skating.wrists(seen[-1], k, u)
        wrists.pop(0, None)
        u[0] = 0
        u[0, 4:8] = 1, *seen[-1].hold()[0, 5:8]
        frame, raw = ice.interval(timing(k), u, wrists)
        seen.append(frame)
        tape.append(raw)
    if set(team.guards) != {9}:
        raise ValueError("Expected one goalie")
    if not tape:
        return seen, np.zeros((0, len(TRACK)), "f")
    raw = np.vstack(tape)
    men, hits = score.samples(seen, raw)
    g, h = men[:, 9], hits[:, 9]
    return seen, np.column_stack([raw[:, 4], raw[:, 5], NET - raw[:, 6], g[:, 4], NET - g[:, 6], g[:, 11], -g[:, 13], body_axes(g)[1] * (1, -1),
                                  g[:, 20], (h[:, [0, 1, 6, 7]] > .002).any(1), (raw[:, 619:621] > 0).any(1), raw[:, 11]]).astype("f")


def over(frame):
    """The shot is decided: a goal, behind the line, or no longer on its way."""
    return bool(frame.f[11]) or frame.f[6] > NET + 1.2 or frame.f[9] < 1.


def one(ice, team, case, note, flight=FLIGHT):
    """All resets of one case. note(kind, speed, wait, aim, track) keeps a row. With flight=1 nobody follows a shot, and the ten of a
    menu share one reset: the goalie stands at the same place when they leave."""
    a, b = case[:2], case[2:4]
    way = np.hypot(*(b - a))
    toward = (b - a) / way
    shots = [(aim, np.hypot(aim[0] - b[0], b[1])) for aim in AIMS]
    shots = [(aim, (aim[0] - b[0]) / d * SHOT, lift(d, aim[1]), -b[1] / d * SHOT) for aim, d in shots]
    lies = (b[0], FLOOR, b[1], 0., 0., 0.)

    def menu(moment, speed, wait):
        for i, (_, vx, vy, vout) in enumerate(shots):
            new = i == 0 or flight > 1
            if new:
                track = follow(ice, team, moment, (b[0], FLOOR, b[1], vx, vy, vout), flight, over)[1]
            note("shot", speed, wait, i, track, new)

    pose = POSES[int(case[4])]
    for speed, start in ((0., b), *((v, a) for v in SPEEDS)):
        if speed == 0 or speed == SPEEDS[0]:
            first = begin(pose, start)
            seen, track = follow(ice, team, first, (start[0], FLOOR, start[1], 0., 0., 0.), SETTLE)
            note("settle", speed, 0, -1, track)
            ready = first.after(seen)
        if speed == 0:
            menu(ready, 0., 0)
            continue
        gone = []

        def there(frame):
            """The next decision would find the puck farther from B than this one."""
            gone.append(np.hypot(frame.f[4] - a[0], NET - frame.f[6] - a[1]))
            return len(gone) > 1 and way - gone[-1] < (gone[-1] - gone[-2]) / 2

        seen, track = follow(ice, team, ready, (a[0], FLOOR, a[1], *(toward[0] * speed, 0., toward[1] * speed)), 90, there)
        note("slide", speed, 0, -1, track)
        # The second half once more after a reset that changes nothing. It shows how much the resets themselves move him
        half = len(seen) // 2
        x, y, z, vx, vy, vz = seen[half].f[4:10]
        note("same", speed, 0, -1, follow(ice, team, ready.after(seen[:half + 1]), (x, y, NET - z, vx, vy, -vz), len(seen) - 1 - half)[1])
        arrived = ready.after(seen)
        menu(arrived, speed, 0)
        seen, track = follow(ice, team, arrived, lies, HOLD)
        note("hold", speed, 0, -1, track)
        for wait in WAITS[1:]:
            menu(arrived.after(seen[:wait + 1]), speed, wait)


def play(folder, rows, ice=None, team=None, said=print, flight=FLIGHT):
    """Play these cases and keep everything in folder/result.npz. On paper nobody follows the shots: flight=1."""
    if ice is None:
        import torch
        from phl_brains.ctu import cli, house
        from research.flight.local import open_ice
        cli.numerics()
        with torch.inference_mode(), open_ice(folder) as real:
            return play(folder, rows, real, house.load(), said)
    places, notes, tracks, steps = cases(), [], [], []
    for c in rows:
        def note(kind, speed, wait, aim, track, new=True):
            notes.append((c, KINDS.index(kind), speed, wait, aim))
            tracks.append(track)
            if new:
                steps.append(55 + len(track))
        one(ice, team, places[c], note, flight)
        said("case", c, "resets", len(steps))
    if ice.total != sum(steps):
        raise ValueError("Missing physics steps")
    data = dict(cases=places.astype("<f4"), rows=np.array(notes, "<f4"), ends=np.cumsum([0, *map(len, tracks)]).astype("<i4"), track=np.vstack(tracks).astype("<f4"))
    Path(folder).mkdir(parents=True, exist_ok=True)
    with (Path(folder) / "result.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    return data


def shots(d):
    """One row per shot as a dict of arrays: what it was, whether it went in, where he stood when it left and what the save rule of
    examples/finish says about it. late: metres sideways from where he stands when the puck has been lying at B, plus is the side of the pass."""
    from examples.finish import weights
    from examples.finish.goalie import beaten, beside
    r, a, z = d["rows"], d["ends"][:-1], d["ends"][1:]
    k = np.flatnonzero(r[:, 1] == KINDS.index("shot"))
    case, speed, wait, aim = r[k][:, [0, 2, 3, 4]].astype(int).T
    he, place = d["track"][a[k]][:, 3:7].astype(float), d["cases"][case].astype(float)
    goal = np.array([(d["track"][a[i]:z[i], TRACK.index("goal")] > 0).any() for i in k])
    to = np.array(AIMS)[aim]
    way = np.hypot(to[:, 0] - place[:, 2], place[:, 3])
    rise = np.array([lift(w, y) for w, y in zip(way, to[:, 1])])
    says = beaten(*beside(he.T, place[:, 2:4].T, to[:, 0], SHOT, rise, FLOOR), weights()["rule"])
    home = {c: he[(case == c) & (speed == 0)][0, 0] for c in np.unique(case)}
    late = (he[:, 0] - [home[c] for c in case]) * np.sign(place[:, 0] - place[:, 2])
    return dict(case=case, speed=speed, wait=wait, aim=aim, goal=goal, says=says, late=late, metres=np.hypot(*place[:, 2:4].T))


def table(s, what, draws=4000):
    """For each pass and wait: cases, how late he is, the share of goals among all ten shots, and among the one per case that the save rule
    likes best before anybody shoots. The 95% interval comes from drawing whole cases."""
    out, rng, names = [], np.random.default_rng(1), np.unique(s["case"])
    pick = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), draws)
    for speed, wait in ((0, 0), *((int(v), w) for v in SPEEDS for w in WAITS)):
        rows = (s["speed"] == speed) & (s["wait"] == wait)
        grid, says, late = (np.array([s[k][rows & (s["case"] == c)] for c in names], float) for k in (what, "says", "late"))
        best = grid[np.arange(len(names)), says.argmax(1)]
        out.append(dict(pass_speed=speed, wait=round(wait / 30, 2), late=float(late[:, 0].mean()),
                        all_ten=[float(grid.mean()), *np.quantile(pick @ grid.mean(1) / len(names), (.025, .975)).tolist()],
                        best_one=[float(best.mean()), *np.quantile(pick @ best / len(names), (.025, .975)).tolist()],
                        by_metres=[float(grid[(s["metres"][rows][::len(AIMS)] >= a) & (s["metres"][rows][::len(AIMS)] < b)].mean()) for a, b in GROUPS]))
    return out


def show(rows):
    print("Pass      shot after   he is late   goals, all ten shots     the best one of ten      " + "  ".join("{}-{} m".format(*g) for g in GROUPS))
    for r in rows:
        name = "none     " if not r["pass_speed"] else f"{r['pass_speed']:2d} m/s   "
        print(name, f"{r['wait']:.1f} s        {r['late']:5.2f} m     ", *("{:4.0%} [{:4.0%}, {:4.0%}]      ".format(*r[k]) for k in ("all_ten", "best_one")),
              "     ".join(f"{v:4.0%}" for v in r["by_metres"]))


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--play", type=Path, help="a new folder. Plays in the game")
    p.add_argument("--paper", type=Path, help="a new folder. Plays the same resets without the game, see paper.py")
    p.add_argument("--read", type=Path, help="a result.npz. Counts the goals")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--count", type=int, default=CASES)
    args = p.parse_args()
    rows = range(args.offset, min(args.offset + args.count, CASES))
    if args.play:
        d = play(args.play, rows)
    elif args.paper:
        import torch
        from phl_brains.ctu import house
        from .paper import Paper
        with torch.inference_mode():
            team = house.load()
            d = play(args.paper, rows, Paper(team.recovery.glide), team, flight=1)
    elif args.read:
        d = read(args.read)
    else:
        p.error("Say --play, --paper or --read")
    s = shots(d)
    if not args.paper:
        show(table(s, "goal"))
        print("\nWhat the save rule says about the same shots, from where the goalie stood when they left:")
    show(table(s, "says"))


if __name__ == "__main__":
    main()
