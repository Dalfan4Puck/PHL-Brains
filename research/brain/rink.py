"""Thousands of rinks side by side, one to four skaters and a goalie on each side. PyTorch, on a processor or a graphics card.

    rink = Rink(4096, device="cuda", seed=0)
    rink.reset(rows, starts)        rows: which rinks, a mask of R or their numbers. starts: the arrays of README.md for them
    obs = see.look(rink)            R, 2, 4, 152
    rink.step(controls)             R, 2, 4, 8. One decision, which is 3, 4 or 3 steps of 10 ms
    rink.goal                       R. 1 red has scored, -1 blue has scored, 0 play goes on

The laws are those of slow.py and benchmarks/pond (bodies.py, ice.py), read off 100 Hz recordings of the game, for all rinks and all ten
places at once. Every law is a fixed list of tensor operations: no loop over rinks or players, and nothing that waits for the card.
Slots 0 to 3 are the red skaters, 4 the red goalie, 5 to 8 the blue skaters, 9 the blue goalie. Red attacks +z.
Metres, seconds, radians. Aims of the stick in degrees.
"""
import itertools
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from . import fast, see

POND = Path(__file__).resolve().parents[2] / "benchmarks/pond"
DT, SLOTS, SEATS, GOALIES, TIMING = .01, 10, (0, 1, 2, 3, 5, 6, 7, 8), (4, 9), (3, 4, 3)
BOARDS = 22.51, 45.75, 12.79                                            # half width, half length and corner radius of the rink
TURN, BACK = .146, .19                                                  # the middle of the puck turns round so far from the boards, and keeps this share of its speed into them
FAST = 20., 4.215e-4                                                    # above this speed the drag of the puck grows with the third power
NET, DEEP, POST, BAR, PIPE = 40.259, 39.84, 1.71, 1.675, .045           # goal line, then the posts and the bar: depth, half width, height, and how thick they are
MESH = (1.71, -.42), (1.885, .22), (1.89, .45), (1.80, .80), (1.73, .95), (1.55, 1.15), (1.29, 1.34), (.95, 1.43), (0, 1.46)
#                                                                         half of the mesh seen from above, on the ice: x, and how far behind the goal line
NARROW, ROOF = (.09, .16), (1.45, 1.88)                                 # how much of its width and depth the mesh loses for every metre of height. Half width and depth of the roof
ROUND, FLAT = .1494, .09                                                # radius of the puck, and half of its height when it tumbles a little
CHEST, NEARER, SHARE = 1.5, .40, .44                                    # players touch boards, net and each other this high, with this radius. The part of a blow that each of two takes
CAGE = 2.08, 39.55, 41.93                                               # the net for chests: half width, front and back
OFF, AHEAD, TOP, LENGTH = .50, .30, 1.50, 2.50                          # the top hand in the body frame, and the length of the stick
LOW, HIGH = (-25., -92.5), (80., 92.5)                                  # the reach of the wrists, pitch and yaw
FLOOR = .0286                                                           # an aim into the ice is lifted to this height
LEAN, HEART = (.040, .01603, .0284, .01049), 1.23                       # how players lean, and the height of the point that moves at their speed
BEND = ((-90, 3, 10, 20.5, 24, 28, 30, 32, 34, 36, 38, 50, 90), (-90, 3, 10, 19.4, 22.3, 25.4, 26.9, 28.3, 29.5, 30.6, 31, 31.4, 31.4))
#                                                                         how far the shaft points down, in degrees: aimed, and what the stick does
ROUNDS, NEAREST, SMALL = 8, 3, 1e-9                                     # rounds of blows, and how many blades can play the puck at the same time
MASS, FEEL = .374, .001                                                 # weight of the puck, and the smallest impulse that the game counts as a touch
FOLLOW = .75, 10.                                                       # the wrists follow an aim by this share in a step, and by so many degrees at the most
BOXES = ((((0, .53, .10), (.51, .45, .25)), ((0, 1.16, .14), (.33, .45, .23)), ((0, .53, .10), (.51, .45, .25)), ((0, 1.16, .14), (.33, .45, .23))),
         (((0, .24, .26), (.65, .19, .30)), ((.80, .14, .22), (.27, .20, .14)), ((-.80, .14, .22), (.27, .20, .14)), ((0, 1.0, .13), (.38, .60, .24))))
#                                                                         a goalie on his feet and in a slide, as in keeper.py: middle and half size, right, up and front


def dot(a, b, keep=False):
    return (a * b).sum(-1, keepdim=keep)


def unit(a):
    return a / dot(a, a, True).sqrt().clamp(min=SMALL)


def cross(a, b):
    return torch.linalg.cross(*torch.broadcast_tensors(a, b))


def apply(M, v):
    return (M @ v[..., None])[..., 0]


def twist(a):
    """The matrix that does a x b."""
    x, y, z = a.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).unflatten(-1, (3, 3))


def rot(q, v):
    """Turn v by the quaternion q."""
    t = 2 * cross(q[..., :3], v)
    return v + q[..., 3:] * t + cross(q[..., :3], t)


def axes(yaw, a, b):
    """Right, up and front of leaning bodies, as rows. a and b are the lean ahead and to the right."""
    fx, fz = yaw.sin(), yaw.cos()
    ux, uz = fx * a + fz * b, fz * a - fx * b
    uy, m = (1 - ux * ux - uz * uz).clamp(min=0).sqrt(), (1 - a * a).clamp(min=SMALL).rsqrt()
    k = m * uy
    return torch.stack((k * fz, -m * b, -k * fx, ux, uy, uz, m * (fx - ux * a), -k * a, m * (fz - uz * a)), -1).unflatten(-1, (3, 3))


def lie(shaft, c, s):
    """Out of the face and up, for a blade on a shaft with this direction. c and s: cosine and sine of the roll. One axis of the stick stays level."""
    x, y, z = shaft.unbind(-1)
    h = torch.hypot(x, z).clamp(min=SMALL)
    side, up = torch.stack((z / h, 0 * h, -x / h), -1), torch.stack((-x * y / h, h, -y * z / h), -1)
    c, s = c[..., None], s[..., None]
    return c * side + s * up, c * up - s * side


def boards(x, z):
    """Distance to the boards and the direction towards them."""
    w, h, r = BOARDS
    a, b = x.abs() - (w - r), z.abs() - (h - r)
    corner, side, d = (a > 0) & (b > 0), a > b, torch.hypot(a, b).clamp(min=SMALL)
    nx = torch.where(corner, a / d, side.to(x)) * torch.where(x < 0, -1., 1.)
    nz = torch.where(corner, b / d, (~side).to(x)) * torch.where(z < 0, -1., 1.)
    return r - torch.where(corner, d, torch.maximum(a, b)), nx, nz


STATE = dict(                                                           # what a rink remembers
    place=(8, SLOTS), bar=(SLOTS,), height=(SLOTS,), swing=(SLOTS,), since=(SLOTS,), lateral=(SLOTS,), dashed=(SLOTS,),     # place: x z vx vz yaw turn, lean ahead and to the right
    keys=(6, SLOTS), aim=(SLOTS, 2), slow=(SLOTS, 2), goals=(2, SLOTS, 3, 2),      # keys: strafe drive sprint slide stop roll. slow: the aim that the stick has reached. goals: where the last two pull it
    past=(SLOTS, 12, 2), tip=(SLOTS, 3), wood=(SLOTS, 3, 3),            # past: the last three places of blade and shaft in the body frame, and what the last blow took
    rate=(SLOTS, 3), speed=(SLOTS, 3), hand=(SLOTS,), who=(SLOTS,), here=(SLOTS,), x=(3,), v=(3,), w=(), face=(SLOTS,),      # wood: the three axes of the stick, the last one is the shaft
    score=(), time=(), remaining=(), touch=(SLOTS,), now=(SLOTS, 14), film=(3, SLOTS, 14))                                 # now: body of README.md and fallen. film: the same one to three decisions ago


class Rink:
    def __init__(self, n, device="cpu", seed=0, noise=True, keeper=None, seconds=30., dtype=torch.float32, engine=None, nearest=NEAREST, bump=True):
        """noise: real blows miss the model by a little. keeper: gives the commands of the goalies, see Stand below. seconds: length of a shift.
        engine: "torch" takes the laws below, "fast" their compiled twin (fast.py). Without it the compiled one plays wherever it can be built."""
        self.n, self.device, self.dtype, self.seed, self.noise, self.nearest, self.seconds, self.bump = n, torch.device(device), dtype, seed, noise, nearest, seconds, bump
        self.random, self.t = torch.Generator(self.device).manual_seed(seed), 0
        self._constants(*(json.loads((POND / f).read_text(encoding="utf-8")) for f in ("contact.json", "skate.json")))
        # everything that a rink remembers stands in one row of numbers. self.s are windows on it
        ends = [0, *itertools.accumulate(math.prod(shape) for shape in STATE.values())]
        self.row = torch.zeros(n, ends[-1], device=self.device, dtype=dtype)
        self.s = {k: self.row[:, i:j].view(n, *shape) for (k, shape), i, j in zip(STATE.items(), ends, ends[1:])}
        self.keeper = keeper or Stand(n, device)
        self._show()
        self.engine = None
        if engine != "torch":
            try:
                self.engine = fast.engine(self)
            except fast.Unavailable as why:
                if engine == "fast":
                    raise
                print(f"The rink runs on plain PyTorch, which is slower: {why}", file=sys.stderr)

    def __getattr__(self, k):
        """What a rink remembers by its plain name: rink.hand, rink.time, rink.remaining, rink.touch ..."""
        s = self.__dict__.get("s", {})
        if k in s:
            return s[k]
        raise AttributeError(k)

    def state(self):
        """Everything that decides how play goes on, as a dict of tensors. load() puts it back into a rink of the same size."""
        keeper = {f"keeper {k}": v.clone() for k, v in vars(self.keeper).items() if torch.is_tensor(v)}
        return dict(row=self.row.clone(), t=torch.tensor(self.t), random=self.random.get_state(), **keeper)

    def load(self, state):
        self.row.copy_(state["row"])
        self.t = int(state["t"])
        self.random.set_state(state["random"].cpu())
        for k, v in state.items():
            if k.startswith("keeper "):
                setattr(self.keeper, k[7:], v.to(self.device).clone())

    def _constants(self, c, skate):
        t = lambda v: torch.tensor(v, device=self.device, dtype=self.dtype)
        self.k = SimpleNamespace(**{k: v for k, v in c.items() if isinstance(v, (int, float))})
        men = [skate["goalie" if i in GOALIES else "skater"] for i in range(SLOTS)]
        row = lambda f: t([float(f(m)) for m in men])
        turn = lambda name, i=0: row(lambda m: m["turn"][name][i] if isinstance(m["turn"][name], list) else m["turn"][name])
        self.K = SimpleNamespace(
            top0=turn("top"), top1=turn("top", 1), settle=turn("settle"), brake0=turn("brake"), brake1=turn("brake", 1), gain0=turn("gain"), gain1=turn("gain", 1),
            gain2=turn("gain", 2), fade=turn("fade"), rest=turn("rest"), over=turn("over"), recoil=turn("recoil"), drag=row(lambda m: m["fade"]),
            **{k: row(lambda m: m[k]) for k in ("ahead", "sprint", "brake_turning", "slide", "brake", "top", "sprint_over", "stop", "slide_stop", "grip")},
            start0=row(lambda m: m["start"][0]), start1=row(lambda m: m["start"][1]), back0=row(lambda m: m["back"][0]), back1=row(lambda m: m["back"][1]),
            lean=row(lambda m: m.get("lean", 0)), dash=row(lambda m: m.get("dash", 0)), fade0=row(lambda m: m.get("dash_fade", (0, 0))[0]),
            fade1=row(lambda m: m.get("dash_fade", (0, 0))[1]))
        self.keep, self.team = t([i in GOALIES for i in range(SLOTS)]).bool(), t([1.] * 5 + [-1.] * 5)
        x, y = BEND
        slope = [(y[i + 1] - y[i]) / (x[i + 1] - x[i]) for i in range(len(x) - 1)]
        self.knots, self.bends = t(x[1:-1]), t([b - a for a, b in zip(slope, slope[1:])])              # the table BEND as a sum of hinges. It starts with slope 1
        self.low, self.high, self.eye, self.spring = t(LOW), t(HIGH), torch.eye(3, device=self.device, dtype=self.dtype), c["SPRING"]
        # the blade is a polygon. For a spot (l, u) in its plane: on which side of every edge it lies, and how far along it
        self.edge = p = t(c["EDGE"])
        self.way = e = p.roll(-1, 0) - p
        self.long = (e * e).sum(-1)
        self.lines = torch.cat((torch.stack((-e[:, 1], e[:, 0]), 1), e / self.long[:, None])), torch.cat((e[:, 1] * p[:, 0] - e[:, 0] * p[:, 1], -(e * p).sum(-1) / self.long))
        self.tilt = math.cos(math.radians(c["TH"])), math.sin(math.radians(c["TH"]))
        self.mesh = t(MESH) + t([0., NET - DEEP])                                                      # behind the posts
        self.third, self.quarter = t([1 / 3, 2 / 3, 1.]), t([.25, .5, .75, 1.])
        self.flat, self.up = t([1., 0., 1.]), t([0., 1., 0.])
        self.fall, self.shake = t([0., -c["G"] * DT, 0.]), c["NOISE"]
        self.seat, self.net = torch.tensor(SEATS, device=self.device), torch.tensor(GOALIES, device=self.device)
        self.boxes = t(BOXES)                                                                          # on his feet or down, box, middle or half size, 3
        self.first = torch.arange(self.n, device=self.device)[:, None] * SLOTS

    # ------------------------------------------------------------ what others see

    @property
    def puck(self):
        return torch.cat((self.s["x"], self.s["v"]), -1)

    @property
    def goal(self):
        return self.s["score"].int()

    @property
    def roles(self):
        return self.s["who"].int()

    @property
    def body(self):
        return self.s["now"][..., :13]

    @property
    def flag(self):
        strafe, drive, sprint, slide, stop, roll = self.s["keys"].unbind(1)
        return torch.stack((sprint, slide, stop, self.s["now"][..., 13], strafe, drive, roll), -1)

    @property
    def body3(self):
        return self.s["film"][:, 0, :, :13]

    @property
    def flag3(self):
        """Only fallen, the fourth number, is ever read from the past."""
        return torch.nn.functional.pad(self.s["film"][:, 0, :, 13:], (3, 3))

    def _show(self):
        """The 13 numbers of README.md for every place, and whether he has fallen (nobody ever does)."""
        s = self.s
        x, z, vx, vz, yaw, _, a, b = s["place"].unbind(1)
        front = axes(yaw, a, b)[..., 2, :]
        h = torch.hypot(front[..., 0], front[..., 2]).clamp(min=SMALL)
        s["now"][:] = torch.cat((torch.stack((x, z, vx, vz, front[..., 0] / h, front[..., 2] / h, s["bar"]), -1), s["tip"], s["speed"], 0 * x[..., None]), -1) * s["here"][..., None]

    def look(self):
        """What the brain sees, as see.look(rink): R, 2, 4, 152."""
        return self.engine.look(self.row) if self.engine else see.look(self.puck, *(getattr(self, k) for k in "body flag hand roles body3 flag3 time remaining".split()))

    # ------------------------------------------------------------ starts

    def _in(self, a):
        return None if a is None else torch.as_tensor(a, device=self.device).to(self.dtype)

    @torch.no_grad()
    def reset(self, rows, starts):
        """Put new situations on some rinks. With a mask, starts has one row for every rink and only the masked ones count. Then nothing waits for the card.
        With numbers it has one row for each of them. starts is a dict or an object with puck, body, flag, hand, roles and body3 as in README.md.

        What these arrays lack is worked out: the lean from the speed, the direction of the stick from the place of the blade, the turning from body3.
        turn (R, 10) and remaining (R) may be given too. tape holds the exact last three steps of 10 ms of a recording, as judge.py has them."""
        get = starts.get if isinstance(starts, dict) else lambda k, d=None: getattr(starts, k, d)
        puck, body, flag, hand, roles, body3, turn, remaining = (self._in(get(k)) for k in "puck body flag hand roles body3 turn remaining".split())
        body3 = body if body3 is None else body3
        film = torch.cat((body3, 0 * body3[..., :1]), -1)
        if get("tape") is not None:
            tape = {k: self._in(v) for k, v in get("tape").items()}
            f = torch.cat((0 * puck[:, :4], puck, 0 * puck[:, :2]), -1)
            return self.put(rows, self.tape(tape.pop("rows"), f, tape.pop("aims"), roles, film, remaining, **tape))
        yaw = torch.atan2(body[..., 4], body[..., 5])
        if turn is None:
            d = yaw - torch.atan2(body3[..., 4], body3[..., 5])
            turn = (torch.atan2(d.sin(), d.cos()) * 10).clamp(-3.1, 3.1)
        ahead = body[..., 2] * yaw.sin() + body[..., 3] * yaw.cos()
        a, b, tip, speed = LEAN[1] * ahead, LEAN[3] * ahead * turn, body[..., 7:10], body[..., 10:13]
        M = axes(yaw, a, b)
        aim = self._aims(body[..., 0], body[..., 1], M[..., 2, :], tip, hand)
        height = self._rest(flag[..., 1] > 0)
        shaft = apply(M.mT, self._target(aim, M, height, hand, flag[..., 1] > 0)[1])
        # how fast the shaft turns: its foot goes with the blade, its top with the shoulders
        top = apply(M.mT, torch.stack((-hand * OFF, 0 * hand + TOP, 0 * hand + AHEAD), -1))
        spun = (speed - torch.stack((body[..., 2] + turn * top[..., 2], 0 * turn, body[..., 3] - turn * top[..., 0]), -1)) / LENGTH
        spun = spun - dot(spun, shaft, True) * shaft
        wide = (shaft[..., 0] ** 2 + shaft[..., 2] ** 2).clamp(min=1e-3)
        swing = ((shaft[..., 2] * spun[..., 0] - shaft[..., 0] * spun[..., 2]) / wide).clamp(-22, 22) - turn
        place = torch.stack((body[..., 0], body[..., 1], body[..., 2], body[..., 3], yaw, turn, a, b), 1)
        one, o = torch.ones_like(yaw), torch.zeros_like(yaw)
        wood = torch.stack((*lie(shaft, one, o), shaft), -2)
        self.put(rows, self._begin(puck, place, height, tip, speed, wood, spun, swing, 0 * speed, aim, body[..., 6], flag, hand, roles, film, remaining))

    @torch.no_grad()
    def tape(self, b, f, aim=None, roles=None, film=None, remaining=None, since=None, lateral=None, dashed=None, spin=None):
        """A state for put() from a match tape: 48 numbers for each player (R, 10, 48), 12 for the puck (R, 12) and where the wrists point (R, 10, 2).
        With b (R, 3, 10, 48) and aim (R, 3, 10, 2), the last three steps with the newest first, the sticks know exactly how they came."""
        b, f, aim = self._in(b), self._in(f), self._in(aim)
        b, aim = (a if a is None or a.dim() == k else a[:, None] for a, k in ((b, 4), (aim, 4)))
        here = b[:, :1, :, 0:1] != 0
        q, stick = (torch.where(here, b[..., i:i + 4], self._in([0., 0, 0, 1])) for i in (7, 25))
        look = lambda q, v: rot(q, self._in(v).expand(*q.shape[:-1], 3))
        ahead, up = look(q, [0., 0, 1]), look(q, [0., 1, 0])
        yaw, off = torch.atan2(ahead[..., 0], ahead[..., 2]), look(stick, [0., .118, 1.328])
        fx, fz = yaw.sin(), yaw.cos()
        M, wood = axes(yaw, up[..., 0] * fx + up[..., 2] * fz, up[..., 0] * fz - up[..., 2] * fx), torch.stack([look(stick, e) for e in ([1., 0, 0], [0., 1, 0], [0., 0, 1])], -2)
        tips, hand = b[..., 22:25] + off, b[:, 0, :, 1]
        aim = self._aims(b[..., 4], b[..., 6], ahead, tips, b[..., 1]) if aim is None else aim
        past, goals = None, None
        if b.shape[1] == 3:
            y, z = apply(M, tips - b[..., 4:7]), apply(M, wood[..., 2, :])                                   # R, 3, 10, 3
            y, z = (torch.cat((a, 0 * a[:, :1]), 1).transpose(1, 2).flatten(2) for a in (y, z))
            past = torch.stack((y, z), -1)
            goals = [torch.stack(self._target(aim[:, k], M[:, k], b[:, k, :, 5], hand, b[:, k, :, 20] > 0), -1) for k in (0, 1)]
            goals = torch.stack(goals[::-1], 1)
        b, M, tip, wood, off, up, yaw, aim = b[:, 0], M[:, 0], tips[:, 0], wood[:, 0], off[:, 0], up[:, 0], yaw[:, 0], aim[:, 0]
        fx, fz, turn, rate = yaw.sin(), yaw.cos(), b[..., 15], b[..., 32:35]
        roles = torch.where(here[:, 0, :, 0], torch.where(b[..., 2] > 0, 3., 1.), 0.) if roles is None else self._in(roles)
        place = torch.stack((b[..., 4], b[..., 6], b[..., 11], b[..., 13], yaw, turn, up[..., 0] * fx + up[..., 2] * fz, up[..., 0] * fz - up[..., 2] * fx), 1)
        new = self._begin(f[..., 4:10], place, b[..., 5], tip, b[..., 29:32] + cross(rate, off), wood, cross(rate, wood[..., 2, :]), dot(up, rate) - turn, rate, aim,
                          b[..., 17], b[..., [19, 20, 21, 3, 36, 37, 35]], hand, roles, film, remaining, past, goals)
        new.update({k: v * new["here"] for k, v in (("since", since), ("lateral", lateral), ("dashed", dashed)) if v is not None})
        return new if spin is None else dict(new, w=spin)

    @torch.no_grad()
    def put(self, rows, new):
        """Write a state into these rinks."""
        rows = torch.as_tensor(rows, device=self.device)
        mask = rows if rows.dtype == torch.bool else torch.zeros(self.n, dtype=torch.bool, device=self.device).index_fill(0, rows.long(), True)
        for k, a in new.items():
            v = self.s[k]
            if rows.dtype == torch.bool:
                v.copy_(torch.where(mask.view(-1, *[1] * (v.dim() - 1)), a, v))
            else:
                v.index_copy_(0, rows.long(), a.to(v))
        self._show()
        self.keeper.reset(mask, self.puck, self.body, self.flag, self.s["hand"], self.roles)

    def _rest(self, down):
        return torch.where(down, torch.where(self.keep, -.27, -.02), .035)

    def _aims(self, x, z, ahead, tip, hand):
        """The pitch and yaw of the wrists that would put the blade there, as in phl_brains/ctu/protocol.py."""
        h = torch.hypot(ahead[..., 0], ahead[..., 2]).clamp(min=1e-4)
        fx, fz, dx, dz = ahead[..., 0] / h, ahead[..., 2] / h, tip[..., 0] - x, tip[..., 2] - z
        r, f = hand * (dx * fz - dz * fx) + OFF, dx * fx + dz * fz - AHEAD
        return torch.stack((torch.rad2deg(torch.acos((torch.hypot(r, f) / LENGTH).clamp(0, 1))), hand * torch.rad2deg(torch.atan2(r, f)).clamp(-92.5, 92.5)), -1)

    def _begin(self, puck, place, height, tip, speed, wood, spun, swing, rate, aim, bar, flag, hand, roles, film, remaining, past=None, goals=None):
        """A stick comes the way it came: without past, its last two places are worked out from its speed. spun: how fast the end of the shaft moves."""
        x, z, vx, vz, yaw, turn, a, b = place.unbind(1)
        shaft = wood[..., 2, :]
        h, M, back = (roles > 0).to(self.dtype), axes(yaw, a, b), axes(yaw - turn * DT, a, b)
        at, go = torch.stack((x, height, z), -1), torch.stack((vx, 0 * vx, vz), -1) * DT
        y, last = apply(M, tip - at), apply(back, tip - speed * DT - at + go)
        s, before = apply(M, shaft), apply(back, shaft - spun * DT)
        if past is None:
            past = torch.stack((torch.cat((y, last, 2 * last - y, 0 * y), -1), torch.cat((s, before, 2 * before - s, 0 * y), -1)), -1)
            goals = torch.stack([torch.stack(self._target(aim, M, height, hand, flag[..., 1] > 0), -1)] * 2, 1)
        now = torch.cat((torch.stack((x, z, vx, vz, yaw.sin(), yaw.cos(), bar), -1), tip, speed, 0 * x[..., None]), -1)
        o, film = 0 * puck[:, 0], now if film is None else film
        return dict(place=place * h[:, None], bar=bar * h, height=height * h, swing=swing * h, since=0 * h + 99, lateral=0 * h, dashed=0 * h + 9,
                    keys=torch.stack([flag[..., i] for i in (4, 5, 0, 1, 2, 6)], 1) * h[:, None], aim=aim * h[..., None], slow=aim * h[..., None], goals=goals * h[:, None, :, None, None],
                    past=past * h[..., None, None], tip=tip * h[..., None], wood=wood * h[..., None, None], rate=rate * h[..., None], speed=speed * h[..., None], hand=hand * h, who=roles,
                    here=h, x=puck[:, :3], v=puck[:, 3:], w=o, face=0 * h, score=o, time=o, remaining=o + self.seconds if remaining is None else remaining,
                    film=torch.stack([torch.lerp(film, now, k / 3) for k in range(3)], 1) * h[:, None, :, None], touch=0 * h)

    # ------------------------------------------------------------ one decision

    @torch.no_grad()
    def step(self, controls, goalies=None, jump=None):
        """controls: R, 2, 4, 8. goalies: R, 2, 12, otherwise the keeper decides. jump: R, 10, true where the wrist jumps to its aim instead of sliding there."""
        s, n = self.s, TIMING[self.t % 3]
        u = torch.zeros(self.n, SLOTS, 13, device=self.device, dtype=self.dtype)
        u[:, self.seat, :8] = self._in(controls).reshape(self.n, 8, 8)
        if goalies is None:
            goalies = self.keeper.act(self.puck, self.body, self.flag, s["hand"], self.roles, turn=s["place"][:, 5], lateral=s["lateral"], dashed=s["dashed"], aim=s["aim"])
        u[:, self.net, :12] = self._in(goalies)
        if jump is not None:
            u[..., 12] = self._in(jump)
        u = u * s["here"][..., None]
        if self.engine:
            self.engine.step(self.row, u, n, self.t, self.seed, self.noise, self.bump)
        else:
            before, live = self.row.clone(), s["score"] == 0
            s["film"][:] = torch.cat((s["film"][:, 1:], s["now"][:, None]), 1)
            s["time"] += 1 / 30
            s["remaining"] -= 1 / 30
            self._play(self._plan(*self._move(u, n), u, n, None if jump is None else u[..., 12] > 0), n)
            self._show()
            self.row.copy_(torch.where(live[:, None], self.row, before))                              # after a goal a rink waits
        self.t += 1

    def _keep(self, **new):
        for k, v in new.items():
            self.s[k].copy_(v)

    def _move(self, u, n):
        """Skate n steps under the keys, then boards, net and other players. Returns the way: steps, R, 8 numbers as in place, 10. The old place comes first."""
        s, K, keep = self.s, self.K, self.keep
        strafe, drive, sprint, slide, stop = u[..., :5].round().unbind(-1)
        lean, dash = u[..., 10], u[..., 11].round()
        x, z, vx, vz, yaw, turn, a, b = s["place"].unbind(1)
        bar, swing, since, lateral, dashed, down, halt = s["bar"], s["swing"], s["since"], s["lateral"], s["dashed"], slide > 0, stop > 0
        fx, fz = yaw.sin(), yaw.cos()
        ux0, uz0 = fx * a + fz * b, fz * a - fx * b
        sprint = torch.where(keep, sprint, sprint * ~down * (bar > torch.where(s["keys"][:, 2] > 0, 0., .25)))
        push = keep & down & (dash != 0) & (dashed > .3) & (bar > .1)                               # a goalie on his knees pushes himself to the side
        shove = K.dash * dash * push
        vx, vz, dashed = vx + shove * fz, vz - shove * fx, dashed * ~push
        # what the keys ask for does not change within a decision
        idle, fast, curl = strafe == 0, (sprint > 0) & (drive > 0), (drive > 0) & (strafe != 0)
        braking, gain, early = torch.where(down, K.brake1, K.brake0) * strafe, torch.where(down, K.gain1, K.gain0) * strafe, K.gain2 * strafe
        steady = torch.where(drive > 0, K.ahead, torch.where(sprint > 0, K.back1, K.back0))
        most, grip, drag = K.sprint_over * fast, K.grip * DT, K.drag + K.stop * stop
        same, way = down == (s["keys"][:, 3] > 0), [s["place"]]
        for i in range(n):
            since = (since + 1).clamp(max=99) * (same if i == 0 else 1)
            top = torch.where(down, K.top1, K.top1 + (K.top0 - K.top1) * (since / K.settle).clamp(max=1))
            against, over = strafe * turn < 0, turn.abs() > top
            pull = torch.where(against, braking, torch.where(over, 0., torch.where(down & (since < 15), early, gain)))
            fade = torch.where(idle, K.rest, torch.where(over & ~against, K.over, K.fade))
            turn = turn + (pull - fade * turn - K.recoil * swing) * DT                                  # a stick that swings one way turns its player the other way
            yaw, dashed, lateral = yaw + turn * DT, dashed + DT, lateral + K.lean * (lean * ~down - lateral)
            line = yaw + lateral * (math.pi / 2)
            dx, dz, fx, fz = line.sin(), line.cos(), yaw.sin(), yaw.cos()
            ahead, side = vx * dx + vz * dz, vx * dz - vz * dx
            glide = 1 - DT * torch.where(halt, K.slide_stop, torch.maximum(K.slide, K.fade0 - K.fade1 * dashed))
            power = torch.where(drive * ahead < 0, torch.where(curl & (ahead < -.5), K.brake_turning, K.brake),
                                torch.where(ahead.abs() >= K.top, most, torch.where(fast, torch.maximum(K.sprint, K.start0 - K.start1 * ahead), steady)))
            on = ahead + (power * drive - drag * ahead - .22 * (ahead > 8.36)) * DT
            off = torch.where(halt, side * (1 - K.stop * DT), side - torch.minimum(torch.maximum(side, -grip), grip))
            ahead, side = torch.where(down, ahead * glide, on), torch.where(down, side * glide, off)
            vx, vz = ahead * dx + side * dz, ahead * dz - side * dx
            go = vx * fx + vz * fz
            a, b = a + LEAN[0] * (LEAN[1] * go - a), b + LEAN[2] * (LEAN[3] * go * turn - b)
            ux, uz = fx * a + fz * b, fz * a - fx * b
            x, z, ux0, uz0 = x + vx * DT - HEART * (ux - ux0), z + vz * DT - HEART * (uz - uz0), ux, uz
            way.append(torch.stack((x, z, vx, vz, yaw, turn, a, b), 1))
        way = torch.stack(way)
        solid = self._solid(x, z, vx, vz, CHEST * ux, CHEST * uz)
        off = torch.stack(self._apart(*solid, CHEST * ux, CHEST * uz) if self.bump else solid, 1) - way[-1, :, :4]
        share = torch.arange(n + 1, device=self.device, dtype=self.dtype) / n
        way = torch.cat((way[:, :, :4] + share.view(-1, 1, 1, 1) * off, way[:, :, 4:]), 2)              # the push of boards and others, spread evenly
        height = torch.lerp(s["height"], s["height"] + .5 * (self._rest(down) - s["height"]), share[1:].view(-1, 1, 1))
        self._keep(place=way[-1], bar=(bar + torch.where(sprint > 0, -.714, .10) * (n * DT)).clamp(0, 1), since=since, lateral=lateral, dashed=dashed, height=height[-1],
                   keys=torch.stack((strafe, drive, sprint, slide, stop, s["keys"][:, 5]), 1))
        return way, height

    def _solid(self, x, z, vx, vz, ux, uz):
        """Boards and nets stop the chests of players. ux, uz: how far the chest hangs over the skates."""
        clear, nx, nz = boards(x + ux, z + uz)
        deep = (clear - NEARER).clamp(max=0)
        out = (nx * vx + nz * vz).clamp(min=0) * (deep < 0)
        x, z, vx, vz = x + nx * deep, z + nz * deep, vx - out * nx, vz - out * nz
        w, front, back = CAGE
        cx, cz = x + ux, z + uz
        end, s = torch.where(cz > 0, 1., -1.), torch.where(cx < 0, -1., 1.)
        g0, g1, g2 = w - cx.abs(), cz * end - front, back - cz * end
        inside = (g0 > 0) & (g1 > 0) & (g2 > 0)
        a = inside & (g0 <= g1) & (g0 <= g2)
        b, c = inside & ~a & (g1 <= g2), inside & ~a & (g1 > g2)
        x, vx = x + s * g0 * a, torch.where(a, (s * vx).clamp(min=0) * s, vx)
        z = z + end * (g2 * c - g1 * b)
        return x, z, vx, torch.where(b, (vz * end).clamp(max=0) * end, torch.where(c, (vz * end).clamp(min=0) * end, vz))

    def _apart(self, x, z, vx, vz, ux, uz):
        """Two players bump with their chests. They share the blow along the line between them."""
        here, cx, cz = self.s["here"] > 0, x + ux, z + uz
        dx, dz = cx[:, None] - cx[:, :, None], cz[:, None] - cz[:, :, None]                              # from the row to the column
        gap = torch.hypot(dx, dz)
        hit = here[:, None] & here[:, :, None] & (gap < 2 * NEARER) & (gap > 1e-6)
        g = gap.clamp(min=1e-6)
        nx, nz = dx / g, dz / g
        push = (NEARER - gap / 2) * hit
        close = ((vx[:, :, None] - vx[:, None]) * nx + (vz[:, :, None] - vz[:, None]) * nz).clamp(min=0) * SHARE * hit
        return x - (push * nx).sum(-1), z - (push * nz).sum(-1), vx - (close * nx).sum(-1), vz - (close * nz).sum(-1)

    # ------------------------------------------------------------ sticks

    def _target(self, aim, M, height, hand, down):
        """What an aim asks of the blade and of the shaft, in the body frame M. Neither goes into the ice: the blade only lies down."""
        p, y = torch.deg2rad(aim).unbind(-1)
        cp, sp, sy, cy, up = p.cos(), p.sin(), y.sin(), y.cos(), M[..., 1]
        spot = torch.stack((LENGTH * cp * sy - hand * OFF, TOP - .08 * (self.keep & down) - LENGTH * sp, LENGTH * cp * cy + AHEAD), -1)
        spot = spot + (FLOOR - dot(spot, up) - height).clamp(min=0)[..., None] * up
        x, y, z = apply(M.mT, torch.stack((cp * sy, -sp, cp * cy), -1)).unbind(-1)
        flat = torch.hypot(x, z)
        low = torch.rad2deg(torch.atan2(-y, flat))
        low = torch.deg2rad(low + ((low[..., None] - self.knots).clamp(min=0) * self.bends).sum(-1))
        level = low.cos() / flat.clamp(min=1e-6)
        return spot, apply(M, torch.stack((x * level, -low.sin(), z * level), -1))

    def _plan(self, way, height, u, n, jump):
        """Where every stick is pulled in every step. A stick hangs on a spring in the tilted and turning frame of its player. Its next place is
        C @ (its last three places and what the last blow took) + D, in the rink frame."""
        s, W = self.s, self.spring
        step = torch.arange(1, n + 1, device=self.device, dtype=self.dtype).view(-1, 1, 1)
        slope = step[..., None] / n if jump is None else torch.where(jump[..., None], 1., step[..., None] / n)
        aims = s["aim"] + ((u[..., 6:8] - s["aim"]) * slope * 10).round() * .1                        # the mouse moves in tenths of a degree
        aims = torch.minimum(torch.maximum(aims, self.low), self.high)
        roll = s["keys"][:, 5]
        roll = roll + torch.minimum(torch.maximum(u[..., 5].round() - roll, -step), step)              # a roll goes one step at a time
        slow, seen = s["slow"], []
        for aim in aims:                                                                              # a jump of the wrist is not a jump of the stick
            go = (FOLLOW[0] * (aim - slow)).clamp(-FOLLOW[1], FOLLOW[1])
            seen.append(slow + go / FOLLOW[0])
            slow = slow + go
        x, z, vx, vz, yaw, turn, a, b = way.unbind(2)
        M = axes(yaw, a, b)
        old, now, e, t0, t1 = M[:-1], M[1:], M[:-1, ..., 1], turn[:-1], turn[1:]
        goals = torch.cat((s["goals"].transpose(0, 1), torch.stack(self._target(torch.stack(seen), now, height, s["hand"], s["keys"][:, 3] > 0), -1)))
        pull = W[3] * goals[2:] + W[4] * goals[1:-1] + W[5] * goals[:-2]
        gain = W[6] * DT
        speed = old[..., 0] * (vx[1:] - vx[:-1])[..., None] + old[..., 2] * (vz[1:] - vz[:-1])[..., None]
        pull[..., 0] -= gain * speed
        t0, spin, I = t0[..., None, None], twist(e), self.eye
        A = (W[0] * I + gain * DT * t0 * t0 * (I - e[..., None] * e[..., None, :]) - (gain * (t1[..., None, None] - t0) + 2 * gain * t0) * spin, W[1] * I + 2 * gain * t0 * spin)
        back = now.mT
        C = torch.cat((back @ torch.cat(A, -1), W[2] * back, DT * back), -1)
        place = torch.stack((x[1:], height, z[1:]), -1)
        D = back @ pull
        D[..., 0] += place
        angle = torch.deg2rad(12.5 * roll)
        self._keep(aim=aims[-1], slow=slow, goals=goals[-2:].transpose(0, 1))
        s["keys"][:, 5] = roll[-1]
        return SimpleNamespace(C=C, D=D, M=now, place=place, turn=torch.stack((angle.cos(), angle.sin()), -1), way=way)

    def _play(self, plan, n):
        """The steps of 10 ms: the spring moves all sticks, blades and ice play the puck, then goalies, boards and nets."""
        s, k, here = self.s, self.k, self.s["here"] > 0
        x, v, w, tip, shaft, past, side, goal = s["x"], s["v"], s["w"], s["tip"], s["wood"][..., 2, :], s["past"], s["face"], s["score"]
        live = goal == 0
        touch, alone = 0 * side, live[:, None].to(self.dtype)
        for i in range(n):
            old, M = x, plan.M[i]
            v = v + self.fall
            v, w = v * (1 - DT * (k.DRAG + FAST[1] * (dot(v, v, True).sqrt() - FAST[0]).clamp(min=0) ** 3)), w * (1 - k.DRAG * DT)
            new = plan.D[i] + plan.C[i] @ past
            tip1, shaft1 = new[..., 0], unit(new[..., 1])
            far = tip - x[:, None]
            far = dot(far, far)
            reach = .9 + DT * dot(v, v, True).sqrt() + (dot(tip1 - tip, tip1 - tip)).sqrt()
            near = here & live[:, None] & (far <= reach * reach)
            side = side * near
            # the blades nearest to the puck, in the order of their slots
            pick = torch.where(near, far, torch.inf).topk(self.nearest, 1, largest=False).indices.sort(1).values
            row = (pick + self.first).flatten()
            rows = torch.cat((tip, shaft, tip1, shaft1, plan.turn[i], side[..., None], near[..., None]), -1).flatten(0, 1)[row].view(self.n, self.nearest, -1)
            v, w, out, back = self._blows(x, v, w, rows)
            back = torch.zeros(self.n * SLOTS, 8, device=self.device, dtype=self.dtype).index_copy(0, row, back.flatten(0, 1)).view(self.n, SLOTS, 8)
            lost, bent, side, load = back[..., :3], back[..., 3:6], back[..., 6], back[..., 7]
            touch = torch.maximum(touch, load * MASS)
            x = x + (v * DT + out) * alone
            low = x[:, 1] < k.REST
            x = torch.where(low[:, None] & (self.up > 0), k.REST, x)
            v = torch.where(low[:, None] & (self.up > 0), v.clamp(min=0), v)
            speed = (tip1 - tip) / DT - lost
            tip, shaft = tip1 - lost * DT, unit(shaft1 - bent * DT)
            y = M @ torch.stack((tip - plan.place[i], shaft, lost, bent), -1)
            past = torch.cat((y[..., :2], past[..., :6, :], y[..., 2:]), -2)
            x, v, w, old = self._saves(old, x, v, w, plan.way, (i, n))
            x, v, goal = self._fixed(old, x, v, goal)
            live = goal == 0
            alone = live[:, None].to(self.dtype)
        # how the stick turned, which turns its player the other way
        wood = torch.stack((*lie(shaft, torch.ones_like(side), torch.zeros_like(side)), shaft), -2)
        rate = cross(s["wood"], wood).sum(-2) * (50 / n)
        spin = (1.5 * rate - .5 * s["rate"]).clamp(-22, 22)
        self._keep(x=x, v=v, w=w, tip=tip, wood=wood, past=past, face=side, score=goal, speed=speed, touch=touch, rate=rate,
                   swing=dot(plan.M[-1][..., 1, :], spin) - s["place"][:, 5])

    def _blows(self, x, v, w, rows):
        """The nearest blades and the ice share a few rounds of blows. rows: tip and shaft now, tip and shaft as the spring wants them, cosine and sine of the roll,
        the face on which the puck lies, and whether it is near. Returns the puck, what is squeezed out, and what every blade takes."""
        k, (tc, ts) = self.k, self.tilt
        tip, shaft, tip1, shaft1, c, s, side, near = rows[..., :3], rows[..., 3:6], rows[..., 6:9], rows[..., 9:12], rows[..., 12], rows[..., 13], rows[..., 14], rows[..., 15]
        face, lift = lie(shaft, c, s)
        middle, along, up = k.CF * face + k.CU * lift + k.CZ * shaft, tc * shaft + ts * lift, tc * lift - ts * shaft      # the blade as a flat board
        B = torch.stack((along, up), -2)
        q = x[:, None] + k.PY * self.up - tip - middle
        rc, pc, lies = k.R - k.ROUND, k.P - k.ROUND, dot(q, face)
        side = torch.where(side == 0, torch.where(lies > 0, 1., -1.), side)
        near_, (W, bias) = q, self.lines
        for _ in range(8):                                                              # nearest points of the two shapes, in turns
            lu = apply(B, near_)
            a = lu @ W.T + bias
            t = a[..., 8:].clamp(0, 1)
            d2 = a[..., :8] ** 2 / self.long + (a[..., 8:] - t) ** 2 * self.long
            best = d2.min(-1, keepdim=True).indices
            spot = self.edge[best[..., 0]] + t.gather(-1, best) * self.way[best[..., 0]]
            lu = torch.where((a[..., :8] < 0).any(-1, keepdim=True), spot, lu)
            on = (lu[..., None, :] @ B)[..., 0, :]
            e = on - q
            t = (rc / torch.hypot(e[..., 0], e[..., 2]).clamp(min=SMALL)).clamp(max=1)
            near_ = q + torch.where(self.up > 0, e.clamp(-pc, pc), e * t[..., None])
        d = near_ - on
        gap = dot(d, d).sqrt()
        inside = gap < 2e-4                                                             # the board cuts the puck, so push out through the face
        deep = side * lies - rc * torch.hypot(face[..., 0], face[..., 2]) - pc * face[..., 1].abs()
        N = torch.where(inside[..., None], side[..., None] * face, d / gap.clamp(min=SMALL)[..., None])
        side = torch.where(inside, side, torch.where(lies > 0, 1., -1.))
        gap = torch.where(inside, deep, gap) - k.T - k.ROUND

        # how a blow at the spot moves the blade (Y), turns the stick (L), and how all of it slows the spot itself (S)
        arm, off = e * self.flat, middle + on
        l, u = lu[..., 0], lu[..., 1]
        zz = shaft[..., None] * shaft[..., None, :]
        E = self.eye - zz
        L = k.TWIST * E @ twist(off + k.HANDLE * shaft)
        Y = k.GIVEZ * zz + (k.GIVE * (1 + k.GIVEL * l))[..., None, None] * E
        S = Y - twist(off) @ L
        I = .5 * k.R ** 2 * k.INERT
        J = torch.stack((arm[..., 2], 0 * l, -arm[..., 0]), -1)
        A = self.eye + J[:, :, None, :, None] * J[:, None, :, None, :] / I              # what a blow at blade c does to the speed at blade b: R, b, c, 3, 3
        A = A + torch.diag_embed(S.permute(0, 2, 3, 1)).permute(0, 3, 4, 1, 2)
        own = A.diagonal(dim1=1, dim2=2).permute(0, 3, 1, 2)                            # R, b, 3, 3
        AN = apply(own, N)
        stiff = 1 / dot(N, AN)
        face1, lift1 = lie(shaft1, c, s)
        spot1 = tip1 + k.CF * face1 + k.CU * lift1 + k.CZ * shaft1 + l[..., None] * (tc * shaft1 + ts * lift1) + u[..., None] * (tc * lift1 - ts * shaft1)
        slip = v[:, None] + w[:, None, None] * J - (spot1 - tip - off) / DT             # speed of the puck's side against the spot of the blade
        room = gap.clamp(min=0) / DT
        load, rub, press, rise, floor = [0 * room[:, 0]] * near.shape[1], [0 * v] * near.shape[1], 0 * w, v[:, 1], (x[:, 1] - k.REST) / DT
        for _ in range(ROUNDS):
            for j in range(near.shape[1]):                                              # one blade after the other
                m, r = N[:, j], slip[:, j]
                now = (load[j] - (dot(r, m) + room[:, j]) * stiff[:, j]).clamp(min=0) * near[:, j]
                add = (now - load[j])[:, None]
                r = r + AN[:, j] * add
                r = r - dot(r, m, True) * m                                             # then the part along the face, up to MU times the push
                t = r / dot(r, r, True).sqrt().clamp(min=SMALL)
                want = rub[j] - r / dot(t, apply(own[:, j], t), True).clamp(min=1)
                want = want * (k.MU * now[:, None] / dot(want, want, True).sqrt().clamp(min=SMALL)).clamp(max=1)
                blow = add * m + want - rub[j]
                slip = slip + (A[:, :, j] @ blow[:, None, :, None])[..., 0]
                rise = rise + blow[:, 1]
                load[j], rub[j] = now, want
            new = (press - rise - floor).clamp(min=0)
            slip, rise, press = slip + (new - press)[:, None, None] * self.up, rise + new - press, new
        load, rub = torch.stack(load, 1), torch.stack(rub, 1)
        blow = load[..., None] * N + rub
        v = v + blow.sum(1) + press[:, None] * self.up
        w = w + dot(J, blow).sum(1) / I
        squeeze = ((-k.SQUEEZE * gap / DT).clamp(max=k.MAXB) * ((gap < 0) & (load > 0)))[..., None] * N      # an overlap is squeezed out bit by bit: both move,
        out = squeeze.sum(1) * self.flat * DT                                                                 # but the puck gets no speed
        blow = blow + squeeze
        back = torch.cat((apply(Y, blow), cross(apply(L, blow), shaft1), (side * near)[..., None], load[..., None]), -1)
        if self.noise:
            z = torch.randn(*load.shape, 4, device=self.device, dtype=self.dtype, generator=self.random)
            z = (z[..., :2] * self.shake[0] * load[..., None] + z[..., 2:] * self.shake[1] * (5 * load).clamp(max=1)[..., None]).sum(1)
            v = v + torch.stack((z[:, 0], 0 * w, z[:, 1]), -1)
        return v, w, out, back

    def _push(self, v, w, N, u, e, mu, hit):
        """A blow against something heavy that moves at u. N points at the puck. Returns the puck's new speed and turn."""
        rim, turn = self.k.RIM, .5 * self.k.RIM ** 2 * self.k.INERT
        rx, rz = -N[:, 0] * rim, -N[:, 2] * rim
        rel = v + torch.stack((w * rz, 0 * w, -w * rx), -1) - u
        un = dot(rel, N)
        j, slip = -(1 + e) * un, rel - un[:, None] * N
        pace = dot(slip, slip).sqrt()
        t = slip / pace.clamp(min=SMALL)[:, None]
        arm = rz * t[:, 0] - rx * t[:, 2]
        blow = (j[:, None] * N - torch.minimum(mu * j, pace / (1 + arm * arm / turn))[:, None] * t) * (hit & (un < 0))[:, None]
        return v + blow, w + (rz * blow[:, 0] - rx * blow[:, 2]) / turn

    def _saves(self, old, x, v, w, way, when):
        """Goalies are boxes that move with their bodies. The first of four points of the way at which the puck touches one counts."""
        s, k, (i, n) = self.s, self.k, when
        blue = (x[:, 2] > 0).long()
        g = lambda a: a.gather(1, self.net[blue][:, None])[:, 0]
        px, pz, vx, vz, yaw, _, _, _ = s["place"].gather(2, self.net[blue][:, None, None].expand(-1, 8, 1))[..., 0].unbind(1)
        fx, fz, down, here = yaw.sin(), yaw.cos(), g(s["keys"][:, 3]) > 0, g(s["here"]) > 0
        back = (1 - (i + self.quarter) / n) / 30
        spot = old[:, None] + self.quarter[:, None] * (x - old)[:, None]                                    # R, 4, 3
        dx, dz = spot[..., 0] - px[:, None] + back * vx[:, None], spot[..., 2] - pz[:, None] + back * vz[:, None]
        at = torch.stack((dx * fz[:, None] - dz * fx[:, None], spot[..., 1], dx * fx[:, None] + dz * fz[:, None]), -1)       # in his frame
        box = self.boxes[down.long()]                                                                        # R, box, 2, 3
        d = at[:, :, None] - box[:, None, :, 0]
        deep = box[:, None, :, 1, 2] - d[..., 2] + k.RIM
        d = d - torch.minimum(torch.maximum(d, -box[:, None, :, 1]), box[:, None, :, 1])
        gap = dot(d, d).sqrt()
        near, which = gap.min(-1)                                                                            # R, 4: the nearest box
        hit = (near < k.RIM) & (here & (s["score"] == 0) & (x[:, 2].abs() > 33))[:, None]
        one = hit.to(self.dtype).argmax(1, keepdim=True)
        touch = hit.any(1)
        j = (one * box.shape[1] + which.gather(1, one))[:, 0]
        row = torch.arange(self.n, device=self.device)
        d, gap, deep, spot, part = d.flatten(1, 2)[row, j], gap.flatten(1)[row, j], deep.flatten(1)[row, j], spot[row, one[:, 0]], self.quarter[one[:, 0]]
        inside = gap <= 1e-6
        d = torch.where(inside[:, None], self._in([0., 0, 1]), d / gap.clamp(min=1e-6)[:, None])
        N = torch.stack((d[:, 0] * fz + d[:, 2] * fx, d[:, 1], d[:, 2] * fz - d[:, 0] * fx), -1)
        v, w = self._push(v, w, N, torch.stack((vx, 0 * vx, vz), -1), k.E_GOALIE, k.MU_GOALIE, touch)
        spot = spot + torch.where(inside, deep, k.RIM - gap).clamp(max=.05)[:, None] * N
        new = spot + (1 - part)[:, None] * v * DT
        new = torch.maximum(new, k.REST * self.up - 1e3 * self.flat)
        touch = touch[:, None]
        return torch.where(touch, new, x), v, w, torch.where(touch, spot, old)

    def _fixed(self, old, x, v, goal):
        """Boards, posts, bar, roof and mesh, at three points of the way. The first point that touches something counts. Also the goals."""
        go, a = x - old, self.third[:, None]
        spot = old[:, None] + a * go[:, None]                                                                # R, 3, 3
        clear, nx, nz = boards(spot[..., 0], spot[..., 2])
        wall = clear < TURN
        # both halves of both nets are one. d: behind the posts, up: over the bar
        way = torch.where(spot < 0, -1., 1.)
        px, py, pz = spot[..., 0].abs(), spot[..., 1], spot[..., 2].abs()
        d, up, off = pz - DEEP, py - BAR, px - POST
        net = (d > -.4) & (pz < NET + 1.8) & (px < 2.2) & (up < .3)
        # the posts, the bar, the roof, the mesh: the way out of each and how deep the puck is inside
        far = torch.hypot(off, d).clamp(min=SMALL)
        post, deep_post = net & (up < PIPE) & (far < ROUND + PIPE), ROUND + PIPE - far
        b, c = (d.abs() - .8 * ROUND).clamp(min=0), (up.abs() - FLAT).clamp(min=0)
        round_, high, ahead = torch.hypot(b, c), torch.where(up < 0, -1., 1.), torch.where(d < 0, -1., 1.)
        inside, thin = round_ <= 1e-6, round_.clamp(min=1e-6)
        bar = net & ~post & (px < POST) & (round_ < PIPE)
        less = 1 - NARROW[1] * py
        top = net & ~post & ~bar & (up > -.1)
        roof = top & (px < ROOF[0]) & (d > 0) & (d < ROOF[1] * less) & (up.abs() < FLAT)
        line = torch.stack((self.mesh[:, 0] * (1 - NARROW[0] * py)[..., None], self.mesh[:, 1] * less[..., None]), -1)      # R, 3, 9, 2
        e = line[..., 1:, :] - line[..., :-1, :]
        g = torch.stack((px, d), -1)[..., None, :] - line[..., :-1, :]
        g = g - ((g * e).sum(-1) / (e * e).sum(-1)).clamp(0, 1)[..., None] * e
        near, best = dot(g, g).min(-1)
        near, g = near.sqrt().clamp(min=SMALL), g.gather(2, best[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
        mesh = net & ~post & ~bar & ~top & (near < ROUND)
        o = torch.zeros_like(px)
        N = torch.stack((torch.where(post, off / far, torch.where(mesh, g[..., 0] / near, o)),
                         torch.where(bar, torch.where(inside, o, c * high / thin), torch.where(roof, high, o)),
                         torch.where(post, d / far, torch.where(bar, torch.where(inside, ahead, b * ahead / thin), torch.where(mesh, g[..., 1] / near, o)))), -1) * torch.stack((way[..., 0], o + 1, way[..., 2]), -1)
        deep = torch.where(post, deep_post, torch.where(bar, PIPE - round_, torch.where(roof, FLAT - up.abs(), ROUND - near)))
        N, deep = torch.where(wall[..., None], torch.stack((-nx, o, -nz), -1), N), torch.where(wall, TURN - clear, deep)
        hit = wall | post | bar | roof | mesh
        spot = spot + (deep * hit)[..., None] * N
        before = (old[:, 2:] + (self.third - 1 / 3) * go[:, 2:]).abs()
        score = net & (before < NET) & (spot[..., 2].abs() >= NET) & (spot[..., 0].abs() < POST) & (spot[..., 1] < BAR)
        one = (hit | score).to(self.dtype).argmax(1, keepdim=True)
        pick = lambda a: a.gather(1, one)[:, 0]
        live = goal == 0
        hit, score = pick(hit) & live, pick(score) & live
        N, spot = (a.gather(1, one[..., None].expand(-1, 1, 3))[:, 0] for a in (N, spot))
        v = v - ((1 + BACK * pick(wall)) * dot(v, N).clamp(max=0) * hit)[:, None] * N
        new = spot + (1 - self.third[one]) * v * DT
        new = torch.maximum(new, self.k.REST * self.up - 1e3 * self.flat)
        return torch.where((hit & ~score)[:, None], new, x), v, torch.where(score, pick(way[..., 2]), goal)


class Stand:
    """A simple goalie until keeper.py is there. He stays on the line from the puck to the net, faces it and drops when a shot comes."""

    def __init__(self, n, device="cpu"):
        pass

    def reset(self, rows, puck, body, flag, hand, roles):
        pass

    def act(self, puck, body, flag, hand, roles, turn=None, lateral=None, dashed=None, aim=None):
        """R, 2, 12: the eight controls, pads left and right, lean, dash."""
        me, end = body[:, list(GOALIES)], puck.new_tensor((-1., 1.))
        x, z, vx, vz, fx, fz = me[..., :6].unbind(-1)
        px, pz = puck[:, None, 0], puck[:, None, 2]
        dx, dz = px, pz - end * NET
        far = torch.hypot(dx, dz).clamp(min=.5)
        out = (far - .4).clamp(.3, 1.6)
        ex, ez = (out * dx / far).clamp(-1.3, 1.3) - x, torch.where(end * dz > 0, end * NET - end * .6, end * NET + out * dz / far) - z
        r, f, miss = ex * fz - ez * fx, ex * fx + ez * fz, torch.hypot(ex, ez)
        back = f < 0
        lean = torch.atan2(torch.where(back, -r, r), f.abs()) / (math.pi / 2)
        line = torch.atan2(fx, fz) + (lean if lateral is None else lateral[:, list(GOALIES)]) * (math.pi / 2)
        speed, want = vx * line.sin() + vz * line.cos(), torch.where(back, -1., 1.) * (3 * miss).clamp(max=3) * (miss > .06)
        drive = torch.where((want - speed).abs() < .15, 0., (want - speed).sign())
        look = torch.atan2((px - x) * fz - (pz - z) * fx, (px - x) * fx + (pz - z) * fz)
        spin = 0 if turn is None else turn[:, list(GOALIES)]
        strafe = torch.where((look - .25 * spin).abs() < .06, 0., (look - .25 * spin).sign())
        rush = -(puck[:, None, 3] * dx + puck[:, None, 5] * dz) / far
        slide = ((rush > 9) & (far < 14) | (far < 2.2) & (rush > 1)).to(puck)
        o = torch.zeros_like(x)
        side = hand[:, list(GOALIES)]
        return torch.stack((strafe, drive, (miss > .8).to(puck), slide, o, o, o + 40, 18 * side, slide, slide, lean, o), -1)
