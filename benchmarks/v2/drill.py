"""Pickup v2. One skater, one loose puck, 2.5 seconds. Your brain on top of the house player, with the game's stick and sprint.

    python benchmarks/v2/drill.py my.brain.json                                      about 20 seconds, needs only NumPy
    python benchmarks/v2/drill.py my.brain.json --against examples/gather.brain.json
    python benchmarks/v2/drill.py my.brain.json --house                              the real house player, needs torch and its weights
    python benchmarks/v2/drill.py my.brain.json --split dev                          the published bar, once, for a finished brain

The rules are in README.md next to this file.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from math import atan2, cos, exp, hypot, radians, sin, sqrt
from multiprocessing import get_context
from pathlib import Path
import json
import sys

import numpy as np

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parents[1]))
from phl_brains import compile_brain                                    # noqa: E402
from phl_brains.challenge.motion import boards, clamp                   # noqa: E402

VERSION = "pickup-v2"
TICKS = 75                                  # 2.5 seconds
HALF, REACH, HIGH = .25, .30, .12           # the blade as a line half a metre long, how near the puck, how far above it
QUIET, CLASH = 9., 8.                       # a soft pickup, m/s: blade against body, blade against puck
SLOW, NEAR, AWAY = 1., 5., .88              # waiting: a puck this slow, a skater this near, a blade this far
OFF, AHEAD, TOP, LENGTH, FLOOR = .50, .30, 1.50, 2.50, .03      # the stick, see research/practice_skater
LEAN, SHARE = (.016, .0075), (.3, .5, .2)
CENTRE = .128                               # the game measures speed this far in front of the place it reports
FEET = [(np.array(w), np.array(b)) for w, b in json.loads((DATA / "feet.json").read_text(encoding="utf-8"))]
REST = .077                                 # height of a puck that lies flat


# ---------------------------------------------------------------- feet, stick and puck

def push(vr, vf, turn, last, strafe, drive, sprint, slide, stop):
    """Change per second of the speed to the right, the speed ahead and the turning speed. A small learned network."""
    x = np.array([vr/3, vf/6, turn/2, .6, *last, strafe, drive, sprint, slide, stop])
    for w, b in FEET[:-1]:
        x = np.tanh(w @ x + b)
    a, d, r = (FEET[-1][0] @ x + FEET[-1][1]).tolist()
    return 10*a, 5*d, 5*r


def cross(a, b):
    return a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]


def unit(a):
    n = sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]) or 1.
    return a[0]/n, a[1]/n, a[2]/n


def quaternion(x, y, z):
    """From the three axes of a body, the largest part first for accuracy."""
    a, b, c = x[0], y[1], z[2]
    parts = [1 + a - b - c, 1 - a + b - c, 1 - a - b + c, 1 + a + b + c]
    k = parts.index(max(parts))
    s = 2*sqrt(parts[k])
    xy, xz, yz = x[1] + y[0], x[2] + z[0], y[2] + z[1]
    wx, wy, wz = y[2] - z[1], z[0] - x[2], x[1] - y[0]
    return [(s/4, xy/s, xz/s, wx/s), (xy/s, s/4, yz/s, wy/s), (xz/s, yz/s, s/4, wz/s), (wx/s, wy/s, wz/s, s/4)][k]


class Skater:
    """Feet, stick and the 48 numbers that the house player reads. Metres, seconds and radians."""

    def __init__(self, hand, old, now):
        """Two recorded ticks in the order x z vx vz fx fz stamina, blade x y z and speed, sprint slide stop strafe drive roll."""
        self.hand, self.wood = hand, None
        self.put(old, None)
        before = self.yaw
        self.put(now, (atan2(sin(atan2(now[4], now[5]) - before), cos(atan2(now[4], now[5]) - before)))*30)
        self.past = [self.seen(self.tip)]*2             # nobody recorded where people aimed

    def put(self, v, turn):
        self.x, self.z, self.vx, self.vz = v[:4]
        self.yaw, self.bar, self.turn = atan2(v[4], v[5]), v[6], clamp(turn or 0., -4., 4.)
        self.keys = [int(k) for k in v[13:18]]          # sprint slide stop strafe drive
        self.roll, self.rest = int(v[18]), None
        self.pose(tuple(v[7:10]), tuple(v[10:13]), 1/30)

    def local(self):
        s, c = sin(self.yaw), cos(self.yaw)
        return c*self.vx - s*self.vz, s*self.vx + c*self.vz

    def tilt(self):
        ahead = self.local()[1]
        return LEAN[0]*ahead, LEAN[1]*ahead*self.turn

    def lean(self, side, ahead, up):
        f, r = self.tilt()
        ahead, up = ahead*cos(f) + up*sin(f), up*cos(f) - ahead*sin(f)
        side, up = side*cos(r) + up*sin(r), up*cos(r) - side*sin(r)
        return side, ahead, up

    def world(self, side, ahead, up):
        s, c = sin(self.yaw), cos(self.yaw)
        return self.x + c*side + s*ahead, up, self.z - s*side + c*ahead

    def seen(self, spot):
        s, c, x, z = sin(self.yaw), cos(self.yaw), spot[0] - self.x, spot[2] - self.z
        return c*x - s*z, s*x + c*z, spot[1]

    def aim(self, pitch, yaw):
        reach = LENGTH*cos(radians(pitch))
        side, ahead, up = self.lean(reach*sin(radians(yaw)) - self.hand*OFF, reach*cos(radians(yaw)) + AHEAD,
                                    TOP - LENGTH*sin(radians(pitch)))
        return side, ahead, max(FLOOR, up)

    def pose(self, tip, speed, h):
        """Hold the stick with its blade at tip. The face turns 12.5 degrees for each step of roll."""
        top = self.world(*self.lean(-self.hand*OFF, AHEAD, TOP))
        z = unit([a - b for a, b in zip(tip, top)])
        x = unit((z[2], 0., -z[0]))
        y = cross(z, x)
        a = radians(12.5*self.roll)
        nx, nz = x[0]*cos(a) + y[0]*sin(a), x[2]*cos(a) + y[2]*sin(a)
        n = hypot(nx, nz) or 1.
        self.face, self.tip, self.speed = (nx/n, nz/n), tip, speed
        rate = (0., 0., 0.)
        if self.wood:                                   # turning speed of the stick from its last two poses
            a, b, c = self.wood
            m = [[x[i]*a[j] + y[i]*b[j] + z[i]*c[j] for j in range(3)] for i in range(3)]
            rate = [clamp(v/2/h, -22., 22.) for v in (m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1])]
        self.wood, self.rate = (x, y, z), rate

    def row(self):
        """This skater as the match shows him. Slot 0 attacks +z."""
        f, r = self.tilt()
        s, c = sin(self.yaw), cos(self.yaw)
        up = s*sin(f) + c*sin(r), 0., c*sin(f) - s*sin(r)
        up = up[0], sqrt(max(0., 1 - up[0]**2 - up[2]**2)), up[2]
        d = s*up[0] + c*up[2]
        nose = unit((s - up[0]*d, -up[1]*d, c - up[2]*d))
        x, y, z = self.wood
        grip = [.118*b + 1.328*c for b, c in zip(y, z)]
        b = np.zeros(48, "f4")
        b[:4], b[4:7] = (1, self.hand, 0, 0), (self.x, -.13 if self.keys[1] else .035, self.z)
        b[7:11] = quaternion(cross(up, nose), up, nose)
        b[11], b[13], b[15] = self.vx, self.vz, self.turn
        b[17], b[18], b[19:22] = self.bar, hypot(self.vx, self.vz), self.keys[:3]
        b[22:25], b[25:29] = [a - g for a, g in zip(self.tip, grip)], quaternion(x, y, z)
        b[29:32], b[32:35] = [a - w for a, w in zip(self.speed, cross(self.rate, grip))], self.rate
        b[35:38] = self.roll, *self.keys[3:]
        return b

    def quiet(self):
        return hypot(self.speed[0] - self.vx, self.speed[2] - self.vz) <= QUIET and not self.keys[1]

    def step(self, keys, roll, pitch, yaw, h):
        """Skate for h seconds under strafe, drive, sprint, slide and stop, and bring the blade toward its aim."""
        strafe, drive, sprint, slide, stop = (int(k) for k in keys)
        # Only a slide or an empty bar ends a sprint. The brake does not.
        on = int(sprint and not slide and self.bar > (0 if self.keys[0] else .25))
        vr, vf = self.local()
        a, d, w = push(vr, vf, self.turn, self.keys[:3], strafe, drive, on, slide, stop)
        r, f, t = vr + a*h, vf + d*h, self.turn + w*h
        s, c = sin(self.yaw), cos(self.yaw)
        self.yaw += (self.turn + t)/2*h
        s2, c2 = sin(self.yaw), cos(self.yaw)
        u, v = vr - CENTRE*self.turn, r - CENTRE*t
        x, z = self.x + (u*c + vf*s + v*c2 + f*s2)/2*h, self.z + (vf*c - u*s + f*c2 - v*s2)/2*h
        vx, vz = r*c2 + f*s2, f*c2 - r*s2
        room, nx, nz = boards(x, z)
        if room < .38:
            x, z, out = x + nx*(room - .38), z + nz*(room - .38), max(0., nx*vx + nz*vz)
            vx, vz = vx - out*nx, vz - out*nz
        if abs(x) < 2 and 39.75 < abs(z) < 41.65:       # the cage is solid
            end = 1 if z > 0 else -1
            gaps = 2 - abs(x), abs(z) - 39.75, 41.65 - abs(z)
            if gaps.index(min(gaps)) == 0:
                x, vx = (2., max(0., vx)) if x > 0 else (-2., min(0., vx))
            elif gaps[1] < gaps[2]:
                z, vz = end*39.75, end*min(0., end*vz)
            else:
                z, vz = end*41.65, end*max(0., end*vz)
        self.x, self.z, self.vx, self.vz, self.turn = x, z, vx, vz, t
        self.bar = clamp(self.bar + (-.714 if on else .10)*h, 0., 1.)
        self.keys = [on, slide, stop, strafe, drive]
        n = round(100*h)
        self.roll += int(clamp(round(roll) - self.roll, -n, n))
        self.past = [self.aim(pitch, yaw), *self.past][:3]
        side, ahead, up = (sum(w*v for w, v in zip(SHARE, axis)) for axis in zip(*self.past))
        tip, old = self.world(side, ahead, max(FLOOR, up)), self.tip
        self.pose(tip, tuple((p - q)/h for p, q in zip(tip, old)), h)


def slide(p, h):
    """A free puck. It loses 30% of its speed per second and dies at the boards."""
    x, y, z, vx, vy, vz = p
    keep = exp(-.302*h)
    x, z, vx, vz = x + vx*(1 + keep)/2*h, z + vz*(1 + keep)/2*h, vx*keep, vz*keep
    vy = vy - 9.81*h if y > REST + .003 or vy > .3 else 0.
    y += vy*h
    if y < REST:
        y, vy = REST, max(0., -.2*vy)
    room, nx, nz = boards(x, z)
    out = nx*vx + nz*vz
    if room < .16 and out > 0:
        tx, tz = .98*(vx - out*nx), .98*(vz - out*nz)
        x, z, vx, vz = x + nx*(room - .16), z + nz*(room - .16), tx - .19*out*nx, tz - .19*out*nz
    return x, y, z, vx, vy, vz


def meets(tip0, face0, puck0, tip, face, puck, n):
    """Does the puck come within reach of the blade between two ticks? The blade is a line half a metre long."""
    for i in range(1, n + 1):
        w = i/n
        x, y, z = (a + (b - a)*w - c - (d - c)*w for a, b, c, d in zip(puck0, puck, tip0, tip))
        nx, nz = (a + (b - a)*w for a, b in zip(face0, face))
        if hypot(max(abs(x*nz - z*nx) - HALF, 0.), x*nx + z*nz) <= REACH and -HIGH*2 <= -y <= HIGH:
            return True
    return False


# ---------------------------------------------------------------- the two base players

class House:
    """The trained house player of the match, alone on the ice. The same dice at every start."""
    def __init__(self):
        import gc
        import torch
        from phl_brains.ctu import house
        torch.set_num_threads(1)
        self.team = house.load()
        self.dice = [(g, g.get_state()) for g in gc.get_objects() if type(g) is torch.Generator]

    def begin(self, play):
        for g, state in self.dice:
            g.set_state(state)
        self.team.skating.assign(1)
        self.team.begin(play)

    def step(self, frame, t, view):
        command = self.team.step(frame)
        return command, self.team.skating.wrists(frame, t, command)


class Copy:
    """A small copy of the house player for a skater alone with a loose puck. Learned from what the real one did in other starts."""

    def __init__(self, path=DATA / "copy.json"):
        c = json.loads(Path(path).read_text(encoding="utf-8"))
        self.names, self.mean, self.scale = c["inputs"], np.array(c["mean"]), np.array(c["scale"])
        self.turns = [k in c["flip"] for k in c["inputs"]]
        self.net = [(np.array(w), np.array(b)) for w, b in c["layers"]]

    def begin(self, play):
        self.hand = float(play.b[-1, 0, 1])

    def step(self, frame, t, view):
        s, b, hand = view(np.zeros(8)), frame.b[0], self.hand
        s.update(turn=float(b[15]), roll=float(b[35]), strafe=float(b[36]), drive=float(b[37]), pitch=float(frame.extra[0, 0]),
                 yaw=float(frame.extra[0, 1]), hand=1., t=min(t, 10))
        x = np.array([s[k]*(hand if turn else 1.) for k, turn in zip(self.names, self.turns)])      # one net serves both hands
        x = np.clip((x - self.mean)/self.scale, -6, 6)
        for w, c in self.net[:-1]:
            x = np.tanh(w @ x + c)
        o, command = self.net[-1][0] @ x + self.net[-1][1], np.zeros((10, 12), "f4")
        command[0, :8] = ((o[:3].argmax() - 1)*hand, o[3:6].argmax() - 1, *(o[6:9] > 0), clamp(round(2*o[9]), -4, 4)*hand, 20*o[10], 50*o[11]*hand)
        return command, {}


@lru_cache(1)
def base(name="copy"):
    return dict(house=House, copy=Copy)[name]()


# ---------------------------------------------------------------- one start

@dataclass(frozen=True)
class Start:
    id: str
    pool: str               # "race" recorded in a full game, "slow" for a slow or resting puck
    hand: int
    past: np.ndarray        # 34 x 19, one skater
    puck: np.ndarray        # 34 x 6, then the ticks in which the recorded puck was still free


@dataclass(frozen=True)
class Result:
    id: str
    pool: str
    met: float | None       # seconds until the blade reached the puck
    soft: bool              # on skates, with a quiet stick, not too fast into the puck
    points: float           # 100 at once, 0 at the end of the window or never
    waited: float           # seconds beside a slow puck without a blade on it
    speed: float            # skating speed at the end
    clash: float | None     # speed of the blade against the puck when they met


@lru_cache(4)
def starts(split="train", folder=DATA):
    if split not in ("train", "dev"):
        raise ValueError("Choose train or dev.")
    with np.load(Path(folder) / "starts.npz", allow_pickle=False) as z:
        own, ice, ids, pools, hands, free = (z[f"{split}_{k}"] for k in ("skater", "puck", "id", "pool", "hand", "free"))
    own, ice = np.cumsum(own, 1)/1000., np.cumsum(ice, 1)/1000.
    own[..., 13:] = np.rint(own[..., 13:]*1000)
    return [Start(str(i), str(p), int(h), a, b[:34 + n]) for i, p, h, a, b, n in zip(ids, pools, hands, own, ice, free)]


def run(start, brain, player="copy", film=False):
    """Play one start. Ends when the blade reaches the puck, softly or not."""
    from phl_brains.ctu.openings import Opening
    from phl_brains.ctu.protocol import Frame, angles, timing
    from phl_brains.ctu.skater import Pair, view

    past = start.past.tolist()
    b, f = np.zeros((34, 10, 48), "f4"), np.zeros((34, 12), "f4")
    me = Skater(start.hand, past[0], past[0])
    b[0, 0], calm = me.row(), [me.quiet()]
    for i in range(1, 34):
        wood, me = me.wood, Skater(start.hand, past[i - 1], past[i])
        me.wood = wood
        me.pose(me.tip, me.speed, 1/30)
        b[i, 0] = me.row()
        calm.append(me.quiet())
    f[:, 0], f[:, 4:10] = np.arange(-33, 1), start.puck[:34]
    roles = np.array([1] + [0]*9, "i1")
    play = Opening(start.id, start.pool, 0, f, b, roles, np.array([0, 0, 0, 1, 0, 0, 0], "f4"), "1v0")
    pair, house = Pair(play, (brain,), 900), base(player)
    house.begin(play)
    puck, now, aim = tuple(start.puck[33].tolist()), b[-1, 0], angles(b[-1])[0]
    waited, met, soft, clash, path = 0., None, False, None, []
    clock = 0.
    for t in range(TICKS):
        g, everyone, extra = np.zeros(12, "f4"), np.zeros((10, 48), "f4"), np.zeros((10, 12), "f4")
        g[0] = g[2] = t
        g[4:10], everyone[0], extra[0, :2] = puck, now, aim
        frame = Frame(g, play.spin.copy(), everyone, extra)
        command, wrists = house.step(frame, t, lambda u: view(everyone, pair.lag[0], g[4:10], roles, 0, u, t, 900))
        out, wrists = pair.apply(frame, command, wrists, t)
        n = timing(t)
        h = n/100
        hands = wrists[0][-1] if 0 in wrists else out[0, 5:8]
        roll, pitch, yaw = float(hands[0]), clamp(float(hands[1]), -25., 80.), clamp(float(hands[2]), -92.5, 92.5)
        if film:
            path.append(dict(t=clock, x=me.x, z=me.z, yaw=me.yaw, tip=me.tip, puck=puck[:3], bar=me.bar, keys=[int(k) for k in out[0, :5]],
                             aim=[roll, pitch, yaw]))
        tip, face, old = me.tip, me.face, puck
        me.step(out[0, :5], roll, pitch, yaw, h)
        k = 34 + t
        puck = tuple(start.puck[k].tolist()) if k < len(start.puck) else slide(puck, h)
        clock += h
        calm.append(me.quiet())
        if meets(tip, face, old, me.tip, me.face, puck, n):
            met, clash = clock, hypot(*(((a - b) - (c - d))/h for a, b, c, d in zip(me.tip[::2], tip[::2], puck[:3:2], old[:3:2])))
            soft = all(calm[-4:]) and clash <= CLASH
            break
        apart = sqrt(sum((a - c)**2 for a, c in zip(me.tip, puck)))
        if hypot(puck[3], puck[5]) < SLOW and hypot(puck[0] - me.x, puck[2] - me.z) < NEAR and apart > AWAY:
            waited += h
        now, aim = me.row(), (pitch, yaw)
    points = 100*max(0., 1 - met/(TICKS/30)) if soft else 0.
    result = Result(start.id, start.pool, met, soft, points, waited, hypot(me.vx, me.vz), clash)
    return (result, path) if film else result


# ---------------------------------------------------------------- many starts

def table(rows):
    n = len(rows)
    soft = sorted(r.met for r in rows if r.soft)
    return dict(starts=n, points=round(sum(r.points for r in rows)/n, 2), soft=len(soft), rough=sum(r.met is not None and not r.soft for r in rows),
                missed=sum(r.met is None for r in rows), median_time_s=round(soft[len(soft)//2], 2) if soft else None,
                waited_s=round(sum(r.waited for r in rows)/n, 2))


def _work(job):
    blob, split, chosen, player = job
    brain = compile_brain(blob)
    if player == "house":
        import torch
        with torch.inference_mode():
            return [run(s, brain, player) for s in starts(split)[chosen]]
    return [run(s, brain, player) for s in starts(split)[chosen]]


def evaluate(blob, split="train", player="copy", processes=2, pool=None):
    """blob is the brain file as bytes. Returns one Result per start, in order."""
    n = len(starts(split))
    size = 10
    jobs = [(blob, split, slice(i, i + size), player) for i in range(0, n, size)]
    if pool is None and processes < 2:
        return sum(map(_work, jobs), [])
    if pool is None:
        with ProcessPoolExecutor(processes, mp_context=get_context("spawn")) as pool:
            return sum(pool.map(_work, jobs), [])
    return sum(pool.map(_work, jobs), [])


def interval(rows, other=None, draws=4000):
    """95% interval of the mean points, or of the difference to other on the same starts. Whole games are redrawn."""
    x = np.array([r.points for r in rows]) - (np.array([r.points for r in other]) if other else 0)
    groups = {}
    for r, v in zip(rows, x):
        groups.setdefault(r.id.split("-")[0], []).append(v)
    total, count = (np.array([f(g) for g in groups.values()], float) for f in (sum, len))
    pick = np.random.default_rng(1).integers(len(total), size=(draws, len(total)))
    return [round(float(v), 2) for v in np.percentile(total[pick].sum(1)/count[pick].sum(1), (2.5, 97.5))]


def report(blob, split="train", player="copy", processes=2, against=None):
    brain = compile_brain(blob)
    rows = evaluate(blob, split, player, processes)
    out = dict(benchmark=VERSION, split=split, base=player, name=brain.name, brain_sha256=brain.digest, all=table(rows), interval=interval(rows),
               pools={p: table([r for r in rows if r.pool == p]) for p in ("slow", "race")})
    if against:
        other = evaluate(against, split, player, processes)
        out["against"] = dict(name=compile_brain(against).name, all=table(other), better_by=round(out["all"]["points"] - table(other)["points"], 2),
                              interval=interval(rows, other))
    out["cases"] = [asdict(r) for r in rows]
    return out


def main(argv=None):
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("brain", type=Path)
    ask.add_argument("--against", type=Path)
    ask.add_argument("--split", choices=("train", "dev"), default="train")
    ask.add_argument("--house", action="store_true", help="The real house player. Needs torch and `match verify`")
    ask.add_argument("--processes", type=int, default=2)
    ask.add_argument("-o", "--out", type=Path)
    a = ask.parse_args(argv)
    player = "house" if a.house else "copy"
    r = report(a.brain.read_bytes(), a.split, player, a.processes, a.against and a.against.read_bytes())
    print(f"{VERSION} / {a.split} / {r['all']['starts']} starts / {'real house player' if a.house else 'copy of the house player'} / {r['name']}")
    print(f"{'':<12}{'Points':>7}{'Soft':>6}{'Rough':>7}{'Missed':>8}{'Time':>7}{'Waited':>9}")
    lines = [("All", r["all"]), ("Slow pucks", r["pools"]["slow"]), ("Races", r["pools"]["race"])]
    for name, t in lines + ([(r["against"]["name"], r["against"]["all"])] if a.against else []):
        time = "-" if t["median_time_s"] is None else f"{t['median_time_s']:.2f} s"
        print(f"{name:<12}{t['points']:>7.1f}{t['soft']:>6}{t['rough']:>7}{t['missed']:>8}{time:>7}{t['waited_s']:>7.2f} s")
    if a.against:
        print("Better by {:.1f} points, 95% interval {:.1f} to {:.1f}".format(r["against"]["better_by"], *r["against"]["interval"]))
    if a.out:
        a.out.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
