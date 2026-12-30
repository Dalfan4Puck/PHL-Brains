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

from . import fast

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
LEAN, HEART = (.040, .01603, .0284, .01049), 1.23                       # how goalies lean, and the height of the point that moves at a player's speed
STAND = 50., 8., .75, .5833, .15, .30                                   # law F: what keeps a skater upright, leans him, and what his stick does to him
CALM, GAIN, FIRST, AGAINST, OVER, TOPS, AFTER = 3., (2., 4.2), 1.25, (8., 16.8), 2.25, (1.5, 3.15), 2.      # how his keys turn him, on his feet and in a slide
GLIDE, CURL, SINK = (.165, 2.515), (2.5, 2.1), (91.2, 7.2, -.240, .031)  # how fast a slide ends, without and with the stop key. Speed gained in a turn backwards. The spring that lowers him in a slide
STEEP = (48, 52, 55, 57, 59, 61, 65, 69, 73, 75, 79, 90), (0, .5, 1.9, 5, 7.2, 11, 20, 28, 33, 42, 53, 60)  # law I: an aim so steep turns the shaft so far out to the side of the hand
BEND = ((-90, 3, 10, 20.5, 24, 28, 30, 32, 34, 36, 38, 50, 90), (-90, 3, 10, 19.4, 22.3, 25.4, 26.9, 28.3, 29.5, 30.6, 31, 31.4, 31.4))
#                                                                         how far the shaft points down, in degrees: aimed, and what the stick does
ROUNDS, SMALL = 8, 1e-9                                                 # rounds of blows
MASS, FEEL = .374, .001                                                 # weight of the puck, and the smallest impulse that the game counts as a touch
FOLLOW = .75, 10.                                                       # the wrists follow an aim by this share in a step, and by so many degrees at the most
BOXES = ((((0, .53, .10), (.51, .45, .25)), ((0, 1.16, .14), (.33, .45, .23)), ((0, .53, .10), (.51, .45, .25)), ((0, 1.16, .14), (.33, .45, .23))),
         (((0, .24, .26), (.65, .19, .30)), ((.80, .14, .22), (.27, .20, .14)), ((-.80, .14, .22), (.27, .20, .14)), ((0, 1.0, .13), (.38, .60, .24))))
#                                                                         a goalie on his feet (two boxes, twice) and in a slide, as in keeper.py: middle and half size, right, up and front
NEAR = .152                                                             # a puck nearer than this to one of his boxes is stopped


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
    place=(8, SLOTS), bar=(SLOTS,), height=(SLOTS,), since=(SLOTS,), lateral=(SLOTS,), dashed=(SLOTS,),                    # place: x z vx vz yaw turn, lean ahead and to the right
    frame=(SLOTS, 3, 3), spin=(SLOTS, 3), fall=(SLOTS,), boost=(SLOTS,), fresh=(SLOTS,), cap=(SLOTS,),                    # his right, up and front, how they turn, how fast he sinks, and what is left of a fast slide
    keys=(6, SLOTS), aim=(SLOTS, 2), slow=(SLOTS, 2), goals=(2, SLOTS, 3, 2),      # keys: strafe drive sprint slide stop roll. slow: the aim that the stick has reached. goals: where the last two pull it
    past=(SLOTS, 12, 2), tip=(SLOTS, 3), wood=(SLOTS, 3, 3),            # past: the last three places of blade and shaft in the body frame, and what the last blow took
    rate=(SLOTS, 3), speed=(SLOTS, 3), hand=(SLOTS,), who=(SLOTS,), here=(SLOTS,), x=(3,), v=(3,), w=(), face=(SLOTS,),      # wood: the three axes of the stick, the last one is the shaft
    score=(), time=(), remaining=(), touch=(SLOTS,), now=(SLOTS, 14), film=(3, SLOTS, 14))                                 # now: body of README.md and fallen. film: the same one to three decisions ago


class Rink:
    def __init__(self, n, device="cpu", seed=0, noise=True, keeper=None, seconds=30., dtype=torch.float32, bump=True):
        """noise: real blows miss the model by a little. keeper: gives the commands of the goalies, see Stand below. seconds: length of a shift.
        bump: players stop each other. The laws stand in rink.cpp, which fast.py builds here for this processor or card."""
        self.n, self.device, self.dtype, self.seed, self.noise, self.seconds, self.bump = n, torch.device(device), dtype, seed, noise, seconds, bump
        self.random, self.t = torch.Generator(self.device).manual_seed(seed), 0
        self._constants(*(json.loads((POND / f).read_text(encoding="utf-8")) for f in ("contact.json", "skate.json")))
        # everything that a rink remembers stands in one row of numbers. self.s are windows on it
        ends = [0, *itertools.accumulate(math.prod(shape) for shape in STATE.values())]
        self.row = torch.zeros(n, ends[-1], device=self.device, dtype=dtype)
        self.s = {k: self.row[:, i:j].view(n, *shape) for (k, shape), i, j in zip(STATE.items(), ends, ends[1:])}
        self.keeper = keeper or Stand(n, device)
        self._show()
        self.engine = fast.engine(self)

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
        self.keep = t([i in GOALIES for i in range(SLOTS)]).bool()
        x, y = BEND
        slope = [(y[i + 1] - y[i]) / (x[i + 1] - x[i]) for i in range(len(x) - 1)]
        self.knots, self.bends = t(x[1:-1]), t([b - a for a, b in zip(slope, slope[1:])])              # the table BEND as a sum of hinges. It starts with slope 1
        x, y = STEEP
        slope = [0, *((y[i + 1] - y[i]) / (x[i + 1] - x[i]) for i in range(len(x) - 1))]
        self.steps, self.outs = t(x[:-1]), t([b - a for a, b in zip(slope, slope[1:])])
        self.low, self.high, self.spring = t(LOW), t(HIGH), c["SPRING"]
        # the blade is a polygon. For a spot (l, u) in its plane: on which side of every edge it lies, and how far along it
        self.edge = p = t(c["EDGE"])
        self.way = e = p.roll(-1, 0) - p
        self.long = (e * e).sum(-1)
        self.tilt = math.cos(math.radians(c["TH"])), math.sin(math.radians(c["TH"]))
        self.mesh = t(MESH) + t([0., .42])                                                             # behind the posts
        self.shake = c["NOISE"]
        self.seat, self.net = torch.tensor(SEATS, device=self.device), torch.tensor(GOALIES, device=self.device)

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
        (x, z, vx, vz), front = s["place"][:, :4].unbind(1), s["frame"][..., 2, :]
        h = torch.hypot(front[..., 0], front[..., 2]).clamp(min=SMALL)
        s["now"][:] = torch.cat((torch.stack((x, z, vx, vz, front[..., 0] / h, front[..., 2] / h, s["bar"]), -1), s["tip"], s["speed"], 0 * x[..., None]), -1) * s["here"][..., None]

    def look(self):
        """What the brain sees, as see.look(rink): R, 2, 4, 152."""
        return self.engine.look(self.row)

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
            turn = (torch.atan2(d.sin(), d.cos()) * 10).clamp(-3.5, 3.5)
        ahead = body[..., 2] * yaw.sin() + body[..., 3] * yaw.cos()
        a, b, tip, speed = LEAN[1] * ahead, LEAN[3] * ahead * turn, body[..., 7:10], body[..., 10:13]
        M = axes(yaw, a, b)
        height = self._rest(flag[..., 1] > 0)
        aim = self._aims(M, torch.stack((body[..., 0], height, body[..., 1]), -1), tip, hand)
        shaft = apply(M.mT, self._target(aim, M, height, hand, flag[..., 1] > 0)[1])
        lever, own = 1.328 * shaft, speed - torch.stack((body[..., 2], 0 * turn, body[..., 3]), -1)
        rate = (cross(lever, own) / 1.328 ** 2 * .5 + torch.stack((0 * turn, turn, 0 * turn), -1) * .5).clamp(-22, 22)      # the stick turns with the body, and its blade moves as the arrays say
        place = torch.stack((body[..., 0], body[..., 1], body[..., 2], body[..., 3], yaw, turn, a, b), 1)
        one, o = torch.ones_like(yaw), torch.zeros_like(yaw)
        wood = torch.stack((*lie(shaft, one, o), shaft), -2)
        self.put(rows, self._begin(puck, place, height, tip, speed, wood, rate, aim, body[..., 6], flag, hand, roles, film, remaining))

    @torch.no_grad()
    def tape(self, b, f, aim=None, roles=None, film=None, remaining=None, since=None, lateral=None, dashed=None, spin=None):
        """A state for put() from a match tape: 48 numbers for each player (R, 10, 48), 12 for the puck (R, 12) and where the wrists point (R, 10, 2).
        With b (R, 3, 10, 48) and aim (R, 3, 10, 2), the last three steps with the newest first, the sticks know exactly how they came."""
        b, f, aim = self._in(b), self._in(f), self._in(aim)
        b, aim = (a if a is None or a.dim() == k else a[:, None] for a, k in ((b, 4), (aim, 4)))
        here = b[:, :1, :, 0:1] != 0
        q, stick = (torch.where(here, b[..., i:i + 4], self._in([0., 0, 0, 1])) for i in (7, 25))
        q, stick = (a / dot(a, a, True).sqrt() for a in (q, stick))                                       # a tape has rounded them
        look = lambda q, v: rot(q, self._in(v).expand(*q.shape[:-1], 3))
        ahead, up = look(q, [0., 0, 1]), look(q, [0., 1, 0])
        right, off = look(q, [1., 0, 0]), look(stick, [0., .118, 1.328])
        yaw = torch.atan2(ahead[..., 0], ahead[..., 2])
        M, wood = torch.stack((right, up, ahead), -2), torch.stack([look(stick, e) for e in ([1., 0, 0], [0., 1, 0], [0., 0, 1])], -2)
        tips, hand = b[..., 22:25] + off, b[:, 0, :, 1]
        aim = self._aims(M, b[..., 4:7], tips, b[..., 1]) if aim is None else aim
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
        new = self._begin(f[..., 4:10], place, b[..., 5], tip, b[..., 29:32] + cross(rate, off), wood, rate, aim,
                          b[..., 17], b[..., [19, 20, 21, 3, 36, 37, 35]], hand, roles, film, remaining, past, goals, M, b[..., 14:17], since)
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
        return torch.where(down, torch.where(self.keep, -.27, SINK[2]), torch.where(self.keep, .035, SINK[3]))

    def _aims(self, M, place, tip, hand):
        """The pitch and yaw of the wrists that would hold the blade where it is. The blade never lies below the ice, so low aims stay unknown."""
        x, y, z = apply(M, tip - place).unbind(-1)
        a = torch.rad2deg(torch.stack((torch.asin(((TOP - y) / LENGTH).clamp(-1, 1)), torch.atan2(x + hand * OFF, z - AHEAD)), -1))
        return torch.minimum(torch.maximum(a, self.low), self.high)

    def _begin(self, puck, place, height, tip, speed, wood, rate, aim, bar, flag, hand, roles, film, remaining, past=None, goals=None, frame=None, spin=None, since=None):
        """A stick comes the way it came: without past, its last two places are worked out from its speed."""
        x, z, vx, vz, yaw, turn, a, b = place.unbind(1)
        shaft, o = wood[..., 2, :], torch.zeros_like(x)
        h, M, back = (roles > 0).to(self.dtype), axes(yaw, a, b), axes(yaw - turn * DT, a, b)
        frame, spin = M if frame is None else frame, torch.stack((o, turn, o), -1) if spin is None else spin
        at, go = torch.stack((x, height, z), -1), torch.stack((vx, o, vz), -1) * DT
        y, last = apply(M, tip - at), apply(back, tip - speed * DT - at + go)
        s, before = apply(M, shaft), apply(back, shaft - cross(rate, shaft) * DT)
        if past is None:
            past = torch.stack((torch.cat((y, last, 2 * last - y, 0 * y), -1), torch.cat((s, before, 2 * before - s, 0 * y), -1)), -1)
            goals = torch.stack([torch.stack(self._target(aim, M, height, hand, flag[..., 1] > 0), -1)] * 2, 1)
        early, down = (o > 0) if since is None else (since < 50) & ~self.keep, flag[..., 1] > 0         # what came before the first moment is a guess
        since = o + 99 if since is None else since
        now = torch.cat((torch.stack((x, z, vx, vz, yaw.sin(), yaw.cos(), bar), -1), tip, speed, o[..., None]), -1)
        none, film = 0 * puck[:, 0], now if film is None else film
        return dict(place=place * h[:, None], bar=bar * h, height=height * h, since=since * h, lateral=o, dashed=o + 9, frame=frame * h[..., None, None], spin=spin * h[..., None],
                    fall=o, boost=torch.where(early, since, 99.), fresh=(early & down).to(self.dtype), cap=torch.where(early, AFTER - .01 * since * ~down, TOPS[0]),
                    keys=torch.stack([flag[..., i] for i in (4, 5, 0, 1, 2, 6)], 1) * h[:, None], aim=aim * h[..., None], slow=aim * h[..., None], goals=goals * h[:, None, :, None, None],
                    past=past * h[..., None, None], tip=tip * h[..., None], wood=wood * h[..., None, None], rate=rate * h[..., None], speed=speed * h[..., None], hand=hand * h, who=roles,
                    here=h, x=puck[:, :3], v=puck[:, 3:], w=none, face=o, score=none, time=none, remaining=none + self.seconds if remaining is None else remaining,
                    film=torch.stack([torch.lerp(film, now, k / 3) for k in range(3)], 1) * h[:, None, :, None], touch=o)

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
        self.engine.step(self.row, u, n, self.t, self.seed, self.noise, self.bump)
        self.t += 1

    # ------------------------------------------------------------ sticks

    def _target(self, aim, M, height, hand, down):
        """What an aim asks of the blade and of the shaft, in the body frame M. Neither goes into the ice: the blade only lies down."""
        p, y = torch.deg2rad(aim).unbind(-1)
        cp, sp, sy, cy, up = p.cos(), p.sin(), y.sin(), y.cos(), M[..., 1]
        out = y + torch.deg2rad(hand * ((aim[..., :1] - self.steps).clamp(min=0) * self.outs).sum(-1))
        spot = torch.stack((LENGTH * cp * sy - hand * OFF, TOP - .08 * (self.keep & down) - LENGTH * sp, LENGTH * cp * cy + AHEAD), -1)
        spot = spot + (FLOOR - dot(spot, up) - height).clamp(min=0)[..., None] * up
        x, y, z = apply(M.mT, torch.stack((cp * out.sin(), -sp, cp * out.cos()), -1)).unbind(-1)
        flat = torch.hypot(x, z)
        low = torch.rad2deg(torch.atan2(-y, flat))
        low = torch.deg2rad(low + ((low[..., None] - self.knots).clamp(min=0) * self.bends).sum(-1))
        level = low.cos() / flat.clamp(min=1e-6)
        return spot, apply(M, torch.stack((x * level, -low.sin(), z * level), -1))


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
