"""At a loose puck one man imagines many ways to play the next second and does the best one. Nothing is learned here, the laws of the rink do the work.

    man = Planner(tries=128)                    one for all seats and shifts of a program
    u = man.step(n, b, late, puck, aim, felt, roles, seat, orders, new)         his eight controls for decision n

b, late   the ten players now and three decisions ago, 10 x 48 as in a recording        puck    its place and speed, 6 numbers
aim       where the wrists point, 10 x 2                                                felt    how hard each blade has hit the puck just now, 10
orders    what the house player says for everybody now, 10 x 8                          new     he has just sat down, so his last plan is worth nothing

WHAT HE KNOWS. His own team as it is now, the rivals 0.1 s late and moved on by their speed, like every brain here. Of aim, felt and orders he reads only
the rows of his own team. The rivals' wrists are worked out from where their blades are.

WHAT HE TRIES. Every third decision the moment goes into the fast rink (rink.py) `tries` times. In each of them he does something else for 0.9 s: three
times other keys, and a stick that stays on the puck, a little beside it or ahead of it. Everybody else goes on as he is: the mates with the keys and the
aim that the house player has just given them, the rivals with the keys and the aim that were seen last. A third of the tries are his last plan with small
changes. Best is the try in which he has the puck soonest: a real hit and then 0.35 s of control (Loose). Worst is the one in which a rival has it.
Whoever is more than 12 m from the puck is left out, which halves the work. A try is played and judged in imagine.cpp, without Python in between.

    python -m research.brain.imagine            does it work on this machine, and how long does a plan take?

It needs a C++ compiler (g++ or clang++) or a graphics card with PyTorch for CUDA. Nothing else has to be installed.
"""
from functools import cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import link
from .fast import Unavailable, engine
from .rink import AHEAD, LENGTH, NET, OFF, TOP, Rink

HZ, SKATERS = 30, [0, 1, 2, 3, 5, 6, 7, 8]
FEET = [(s, d, f, 0, b) for s in (-1, 0, 1) for d, f, b in ((1, 0, 0), (1, 1, 0), (0, 0, 0), (0, 0, 1), (-1, 0, 0))]         # strafe, drive, sprint, slide, stop


class Loose:
    """The loose puck: which side gets it? A side has got it when the blade of one of its skaters has really hit the puck and he has then kept control for
    11 decisions (0.35 s). Control is the rule of research/loose_puck: the puck is within 0.88 m of his blade, 0.12 m nearer than to any other, not 8 m/s
    faster or slower than he is, low, and he stands on his feet. He may lose it for four decisions while it stays within 1.45 m and nobody else has it. A
    puck in the net or on its roof is never his."""

    HELD, BLOW = 11, .001

    def __init__(self, n, device="cpu"):
        self.run, self.miss, self.hit = (torch.zeros(n, 8, dtype=torch.long, device=device) for _ in range(3))
        self.hit += 99
        self.men = torch.tensor(SKATERS, device=device)

    def __call__(self, r):
        """1 where red has got it in this moment, -1 where blue has, else 0."""
        s = r.s
        now, at = s["now"], s["x"]
        gap = torch.where(s["here"] > 0, (now[..., 7:10] - at[:, None]).norm(dim=-1), 99.)            # who is left out of the tries lies at 0, 0 in the rink
        two, who = gap.topk(2, 1, largest=False)
        his, (x, high, z) = now.gather(1, who[:, :1, None].expand(-1, 1, 14))[:, 0], at.unbind(1)
        caged = (x.abs() < 1.5) & ((z.abs() - NET - .65).abs() < .75)
        fine = (two[:, 0] < .88) & (two[:, 1] - two[:, 0] > .12) & (torch.hypot(his[:, 2] - s["v"][:, 0], his[:, 3] - s["v"][:, 2]) < 8) & (his[:, 13] < .5) & (high < .5) & ~caged
        own = torch.zeros_like(gap, dtype=torch.bool).scatter(1, who[:, :1], fine[:, None])[:, self.men]
        gap, blows = gap[:, self.men], s["touch"][:, self.men] > self.BLOW
        other = blows.sum(1, keepdim=True) > blows.long()               # somebody else has hit it, so an old blow of mine is worth nothing
        self.hit = torch.where(blows, 0, torch.where(other, 99, self.hit + 1))
        going = self.run > 0
        wait = going & ~own & (gap < 1.45) & (self.miss < 4) & ~own.any(1, keepdim=True) & ~caged[:, None]
        self.run = torch.where(own & (going | (self.hit <= 5)), self.run + 1, torch.where(wait, self.run, 0))
        self.miss = torch.where(wait, self.miss + 1, 0)
        got = (self.run >= self.HELD).view(-1, 2, 4).any(-1).long()
        return got[:, 0] - got[:, 1]


def stick(rink, seat, off, lead):
    """The pitch and yaw that put his blade on the ice beside the place where the puck will be after `lead` seconds. One row for every row of the rink."""
    s = rink.s
    at, to = s["place"][:, :2, seat], s["x"] + lead[:, None] * s["v"]
    to = torch.stack((to[:, 0] + off[:, 0] - at[:, 0], s["x"][:, 1] - s["height"][:, seat], to[:, 2] + off[:, 1] - at[:, 1]), -1)
    right, up, front = (s["frame"][:, seat] @ to[..., None])[..., 0].unbind(-1)
    aim = torch.stack((torch.asin(((TOP - up) / LENGTH).clamp(-1, 1)), torch.atan2(right + s["hand"][:, seat] * OFF, front - AHEAD)), -1)
    return torch.rad2deg(aim).clamp(rink.low, rink.high)


@cache
def place():
    """Where the tries are played: on the processor if there is a compiler, else on the graphics card."""
    why = []
    for device in ("cpu", "cuda"):
        try:
            Rink(1, device)
            return device
        except (RuntimeError, AssertionError) as e:         # without a card PyTorch says one or the other
            why.append(f"{device}: {str(e).splitlines()[0]}")
    raise Unavailable("The man who imagines needs a C++ compiler (g++ or clang++) or a graphics card with PyTorch for CUDA. " + ". ".join(why))


def texts():
    """What stands behind rink.cpp: Link as a player inside the rink (link.py), and the tries."""
    return [link.text(), Path(__file__).with_name("imagine.cpp")]


@cache
def rinks(tries, device):
    """One rink for the moment and `tries` rinks for the tries. To build them takes some seconds, so all planners of a program share them."""
    main, many = Rink(1, device), Rink(tries, device)
    many.engine = engine(many, texts(), ("imagine", "follows"))
    return main, many


class Planner:
    FAR = 12.                                   # metres from the puck. Who is farther away is left out of the tries
    PARTS = 3                                   # his feet may do three different things in the time ahead

    def __init__(self, tries=128, ahead=27, every=3, seed=0, device=None):
        self.tries, self.ahead, self.every, self.seed, self.device = tries, ahead, every, seed, device or place()
        self.main, self.rink = rinks(tries, self.device)
        self.rng, self.feet, self.last = torch.Generator(self.device).manual_seed(seed), torch.tensor(FEET, dtype=torch.float32, device=self.device), None
        files = "imagine.py", "imagine.cpp", "rink.py", "rink.cpp", "link.py", "link.cpp"
        self.digest = sha256(b"".join(Path(__file__).with_name(f).read_bytes() for f in files) + str((tries, ahead, every)).encode()).hexdigest()

    def shooting(self):
        """He is never in the middle of a shot (level.py asks every guest)."""
        return False

    @torch.no_grad()
    def step(self, n, b, late, puck, aim, felt, roles, seat, orders, new=False):
        side = seat // 5
        own = np.arange(10) // 5 == side
        self.see(n, b, late, puck, aim, roles, own)
        self.main.s["touch"][0] = torch.as_tensor(np.where(own, felt, 0), device=self.device)
        if new:
            self.last, self.ask, self.wait = None, Loose(1, self.device), 0
        self.ask(self.main)
        if self.wait == 0:
            others = self.main.flag[0, :, [4, 5, 0, 1, 2, 6]], self.main.s["aim"][0]
            others = torch.where(torch.as_tensor(own, device=self.device)[:, None], torch.as_tensor(np.array(orders[:, :8], "f4"), device=self.device), torch.cat(others, -1))
            self.plan(seat, others[SKATERS])
        self.wait = (self.wait + 1) % self.every
        feet, off, lead, roll = self.last
        return np.concatenate([self.feet[feet[0]].cpu().numpy(), roll[None].cpu().numpy(), stick(self.main, seat, off[None], lead[None])[0].cpu().numpy()])

    def see(self, n, b, late, puck, aim, roles, own):
        """Puts the moment as this team knows it into self.main."""
        b = np.where(own[:, None], b, late).astype("f4")
        for at, v in (((4, 6), (11, 13)), ((22, 23, 24), (29, 30, 31))):
            b[np.ix_(~own, at)] += .1 * b[np.ix_(~own, v)]
        t = lambda a: torch.as_tensor(np.asarray(a, "f4"), device=self.device)[None]
        b, f, roles = t(b), t(np.r_[np.zeros(4), puck[:6], 0, 0]), t(roles)
        guess = self.main.tape(b, f, roles=roles)["aim"]
        self.main.put([0], self.main.tape(b, f, torch.where(torch.as_tensor(own, device=self.device)[None, :, None], t(aim), guess), roles))
        link.remember(self.main, late[None], [0])               # Link sees everybody else three decisions late, in the tries too
        self.main.t = int(n)                    # a decision is three or four steps long, by its number

    def plans(self, seat):
        """The tries: his keys in the three parts of the time ahead, as numbers of FEET, where his stick is beside the puck, how far ahead of it, and the roll."""
        K, g, dev, main = self.tries, self.rng, self.device, self.main
        rand, normal = lambda *s: torch.rand(*s, generator=g, device=dev), lambda *s: torch.randn(*s, generator=g, device=dev)
        # half of the tries turn towards the puck, with the key that does it, the others do anything
        b, puck = main.body[0, seat], main.puck[0]
        x, z = (puck[[0, 2]] + .3 * puck[[3, 5]] - b[:2]).tolist()
        fx, fz = b[4:6].tolist()
        turn = float(np.arctan2(x * fz - z * fx, x * fx + z * fz))
        key = 1 + (0 if abs(turn) < .12 else int(np.sign(turn)))
        feet = torch.randint(len(FEET), (K, self.PARTS), generator=g, device=dev)
        feet[::2, 0] = key * 5 + feet[::2, 0] % 5
        off, lead, roll = .3 * normal(K, 2), .2 * rand(K), torch.randint(-1, 2, (K,), generator=g, device=dev).float()
        if self.last is not None:               # a third are the last plan with small changes, the first one is the last plan itself
            k, old = K // 3, self.last
            near = torch.where(rand(k, self.PARTS) < .3, feet[:k], old[0]), old[1] + .1 * normal(k, 2), (old[2] + .04 * normal(k)).clamp(0, .3), old[3].expand(k)
            for new, x, same in zip((feet, off, lead, roll), near, old):
                new[:k], new[0] = x, same
        return feet, off, lead, roll

    def plan(self, seat, others):
        feet, off, lead, roll = tried = self.plans(seat)
        worth = self.worth(seat, others, torch.cat((self.feet[feet].flatten(1), off, lead[:, None], roll[:, None]), 1))
        pick = int(worth.argmax())
        self.last, self.sure = [x[pick].clone() for x in tried], float(worth[pick])

    def worth(self, seat, others, plans):
        """Plays the plans to their end from the moment in self.main and says how good each one was. others: 8 x 8, what the skaters keep doing. plans: a row
        for each try, his five keys in each part of the time ahead, then where his stick is beside the puck in x and z, how far ahead of it, and the roll."""
        main, r, dev = self.main, self.rink, self.device
        r.row.copy_(main.row.expand(self.tries, -1))
        near = (main.body[0, :, :2] - main.puck[0, [0, 2]]).norm(dim=-1) <= self.FAR
        near[seat] = True
        r.s["here"][:] *= near
        # the orders of the others as rink.cpp reads them: 13 numbers for each of the ten. The goalies go on as they begin
        all_ = torch.zeros(10, 13, device=dev)
        all_[SKATERS, :8] = others
        all_[r.net, :12] = main.keeper.act(main.puck, main.body, main.flag, main.s["hand"], main.roles)[0]
        ask, worth = torch.cat((self.ask.run, self.ask.miss, self.ask.hit), 1).float(), torch.empty(self.tries, device=dev)
        r.engine.run("imagine", r.row, all_, plans, ask, worth, seat, self.PARTS, self.ahead, main.t, self.seed + 1, r.noise, r.bump)
        return worth


class Better(Planner):
    """Link, and something better where the tries know it. Every third decision he plays the moment on to its end, `ahead` decisions long, in many ways:

    0           Link's word for this moment, and then the copy of Link goes on (minds.py)
    1           the copy of Link from the first decision on
    the others  up to 0.6 s of keys or stick of his own, and then the copy of Link goes on. A third of them are his last plan with small changes

    Nobody stands still in a try. The rival who is nearest to the puck is a copy of Link too, the others near it are copies of the house player, and all of
    them decide anew all the time. A try is worth the seconds with the puck, ours minus theirs, to its end, the danger on both sides, and who has the puck
    then (worth()). The best tries and Link's are played again some times, with other luck. Only what is better than Link by `margin` is done instead of
    Link's word. So in his head he is never worse than Link, and everything that he changes is something he has seen to be better."""

    NEAR, LENGTHS = 9., (3, 6, 9, 12, 18)       # metres from the puck: who decides anew in the tries. How long his own part of a try may be
    PRICE = (("goal", 3.), ("danger", 20.), ("has", .6), ("nearer", .5))      # seconds with the puck: for a goal, for one expected goal, and at the end of a try for having the puck and for being nearer

    def __init__(self, tries=128, ahead=60, every=3, seed=0, device=None, again=12, times=8, margin=.1, heat=.7, minds=None, foe=1):
        super().__init__(tries, ahead, every, seed, device)
        from .minds import FILE
        with np.load(minds or FILE, allow_pickle=False) as z:
            self.minds = torch.as_tensor(np.concatenate((z["link"], z["house"])), device=self.device)
        self.again, self.times, self.margin, self.heat, self.foe, self.price = again, times, margin, heat, foe, dict(self.PRICE)
        self.shoots, self.now, self.notes = False, None, []
        self.digest = sha256(self.digest.encode() + self.minds.cpu().numpy().tobytes() + str((again, times, margin, heat, foe, sorted(self.price.items()))).encode()).hexdigest()

    def shooting(self):
        return self.shoots

    @torch.no_grad()
    def step(self, n, b, late, puck, aim, felt, roles, seat, orders, base, shoots=False, new=False):
        """base: Link's word for this decision, eight controls. shoots: Link is in the middle of a shot, so nobody disturbs him."""
        own = np.arange(10) // 5 == seat // 5
        self.see(n, b, late, puck, aim, roles, own)
        self.main.s["touch"][0] = torch.as_tensor(np.where(own, felt, 0), device=self.device)
        if new:
            self.now, self.ask, self.wait, self.age = None, Loose(1, self.device), 0, 0
        self.ask(self.main)
        self.shoots, base = shoots, np.array(base[:8], "f4")
        if shoots:
            self.now, self.wait = None, 0
            return base
        if self.wait == 0:
            others = self.main.flag[0, :, [4, 5, 0, 1, 2, 6]], self.main.s["aim"][0]
            others = torch.where(torch.as_tensor(own, device=self.device)[:, None], torch.as_tensor(np.array(orders[:, :8], "f4"), device=self.device), torch.cat(others, -1))
            self.choose(seat, others[SKATERS], base)
        self.wait = (self.wait + 1) % self.every
        out, p, h = base.copy(), self.now, self.age
        if p is not None:
            row = p.tolist()
            if h < row[17]:
                part = 0 if h < row[15] else 1 if h < row[16] else 2
                out[:5] = row[5 * part:5 * part + 5]
            if row[18] == 1 and h < row[19]:
                out[5], out[6:8] = row[23], stick(self.main, seat, p[None, 20:22], p[None, 22])[0].cpu().numpy()
        self.age += 1
        return out

    def cast(self, seat):
        """Who plays whom in the tries, as follow() in imagine.cpp reads it: ten numbers, and for each man how many decisions he keeps his word."""
        far = (self.main.body[0, :, :2] - self.main.puck[0, [0, 2]]).norm(dim=-1)
        here = self.main.s["here"][0] > 0
        play, often = torch.zeros(10, dtype=torch.int32), torch.full((10,), 3, dtype=torch.int32)
        for p in SKATERS:
            if p != seat and here[p] and far[p] < self.NEAR:
                play[p] = 2
        rivals = [p for p in SKATERS if p // 5 != seat // 5 and here[p]]
        if rivals:
            p = min(rivals, key=lambda i: float(far[i]))
            if far[p] < self.FAR:
                play[p], often[p] = self.foe, 1
        return torch.cat((play, often)).to(self.device)

    def rows(self, seat, base):
        """The tries, a row of 24 numbers for each (PLAN in imagine.cpp)."""
        K, g, dev, main = self.tries, self.rng, self.device, self.main
        rand, normal = lambda *s: torch.rand(*s, generator=g, device=dev), lambda *s: torch.randn(*s, generator=g, device=dev)
        b, puck = main.body[0, seat], main.puck[0]
        x, z = (puck[[0, 2]] + .3 * puck[[3, 5]] - b[:2]).tolist()
        fx, fz = b[4:6].tolist()
        turn = float(np.arctan2(x * fz - z * fx, x * fx + z * fz))
        key = 1 + (0 if abs(turn) < .12 else int(np.sign(turn)))
        feet = torch.randint(len(FEET), (K, 3), generator=g, device=dev)
        feet[::2, 0] = key * 5 + feet[::2, 0] % 5
        long = torch.tensor(self.LENGTHS, device=dev, dtype=torch.float32)[torch.randint(len(self.LENGTHS), (K,), generator=g, device=dev)]
        one = (3 + (long - 3) * rand(K)).round()
        two = one + ((long - one) * rand(K)).round()
        how = rand(K)                           # a half does both, a quarter only the feet, a quarter only the stick
        row = torch.zeros(K, 24, device=dev)
        row[:, :15] = self.feet[feet].flatten(1)
        row[:, 15:18] = torch.stack((one, two, long), 1) * (how < .75)[:, None]
        row[:, 18], row[:, 19] = ((how < .5) | (how >= .75)).float(), long
        row[:, 20:22], row[:, 22], row[:, 23] = .3 * normal(K, 2), .2 * rand(K), torch.randint(-1, 2, (K,), generator=g, device=dev).float()
        old = self.now
        if old is not None:
            old = old.clone()
            old[15:18] -= self.every
            old[19] -= self.every
            if old[17] <= 0 and (old[18] != 1 or old[19] <= 0):
                old = None
        if old is not None:                     # a third are the last plan with small changes, the first of them is the last plan itself
            k = K // 3
            some = old.expand(k, -1).clone()
            other = rand(k, 3) < .3
            some[:, :15] = torch.where(other.repeat_interleave(5, 1), row[2:2 + k, :15], some[:, :15])
            some[:, 15:18] = (some[:, 15:18] + 3 * torch.randint(-1, 2, (k, 1), generator=g, device=dev)).clamp(min=0) * (some[:, 17:18] > 0)
            some[:, 19] = some[:, 19] + 3 * torch.randint(-1, 2, (k,), generator=g, device=dev)
            some[:, 20:22] += .1 * normal(k, 2)
            some[:, 22] = (some[:, 22] + .04 * normal(k)).clamp(0, .3)
            some[0] = old
            row[2:2 + k] = some
        word = torch.as_tensor(base, device=dev)
        row[:2] = 0
        row[0, :15], row[0, 15:18], row[0, 18], row[0, 19], row[0, 20:22], row[0, 23] = word[:5].repeat(3), 3., 2., 1., word[6:8], word[5]
        return row

    def play(self, seat, others, rows, cast, luck):
        """Plays these tries to their end and gives what came of them: a row of FATE in imagine.cpp for each."""
        main, r, dev, n = self.main, self.rink, self.device, len(rows)
        if n > self.tries:
            return torch.cat([self.play(seat, others, rows[k:k + self.tries], cast, luck + k) for k in range(0, n, self.tries)])
        r.row[:n].copy_(main.row.expand(n, -1))
        near = (main.body[0, :, :2] - main.puck[0, [0, 2]]).norm(dim=-1) <= self.FAR
        near[seat] = True
        r.s["here"][:n] *= near
        all_ = torch.zeros(10, 13, device=dev)
        all_[SKATERS, :8] = others
        all_[r.net, :12] = main.keeper.act(main.puck, main.body, main.flag, main.s["hand"], main.roles)[0]
        ask, fate = torch.cat((self.ask.run, self.ask.miss, self.ask.hit), 1).float(), torch.empty(n, 8, device=dev)
        r.engine.run("follows", r.row[:n], all_, rows, ask, self.minds, cast, fate, seat, self.ahead, main.t, self.seed + 1 + luck, round(100 * self.heat), r.noise, r.bump)
        return fate

    def value(self, fate):
        """Seconds with the puck, ours minus theirs, and what the end of the try is worth in the same coin."""
        k = self.price
        return fate[:, 0] + k["danger"] * fate[:, 1] + k["has"] * fate[:, 2] + k["nearer"] * torch.tanh(fate[:, 3] / 2.5) + k["goal"] * fate[:, 4]

    def choose(self, seat, others, base):
        rows, cast = self.rows(seat, base), self.cast(seat)
        first = self.value(self.play(seat, others, rows, cast, 0))
        # the best ones and Link's word again, with other luck
        top = first.clone()
        top[:2] = -99
        some = torch.cat((torch.tensor([0, 1], device=self.device), top.topk(self.again).indices))
        more = self.value(self.play(seat, others, rows[some].repeat(self.times, 1), cast, 1000 + self.tries)).view(self.times, -1)
        mean, spread = more.mean(0), more.std(0)
        link = (mean[0] + mean[1]) / 2          # Link twice: his word now, and his copy
        k = 2 + int(mean[2:].argmax())
        gain, doubt = float(mean[k] - link), float((spread[k] ** 2 + spread[:2].mean() ** 2 / 2).sqrt() / self.times ** .5)
        better = gain > self.margin + doubt
        self.now, self.age = rows[some[k]].clone() if better else None, 0
        self.notes.append((self.main.t, float(link), float(mean[k]), doubt, better))


def small():
    """Two against two around a loose puck, as a picture of the game: the ten players, the puck, the wrists and the roles."""
    b, puck = np.zeros((10, 48), "f4"), np.array([.5, .05, .8, 1., 0., -2.], "f4")
    for i, (x, z, way) in {0: (0, -4, 0), 1: (3, -8, 0), 5: (1, 5, np.pi), 6: (-3, 9, np.pi), 4: (0, -39.7, 0), 9: (0, 39.7, np.pi)}.items():
        b[i, [0, 1, 2, 4, 5, 6, 8, 10, 17]] = 1 if i < 5 else -1, 1, i in (4, 9), x, 0, z, np.sin(way / 2), np.cos(way / 2), 1
        s, c = np.sin(way), np.cos(way)
        hand, tip = np.array([.5, 1.5, .3]), np.array([.2, .05, 1.4])                   # in the body frame: right, up, ahead
        shaft = (tip - hand) / np.linalg.norm(tip - hand)
        out = lambda v: np.array([v[0] * c + v[2] * s, v[1], v[2] * c - v[0] * s])
        front, up = out(shaft), np.array([0., 1., 0.])                                    # the shaft of a stick is its front
        right = np.cross(up, front) / np.linalg.norm(np.cross(up, front))
        M = np.stack([right, np.cross(front, right), front], 1)
        w = np.sqrt(max(1 + np.trace(M), 1e-9)) / 2
        b[i, 25:29] = (M[2, 1] - M[1, 2]) / 4 / w, (M[0, 2] - M[2, 0]) / 4 / w, (M[1, 0] - M[0, 1]) / 4 / w, w
        b[i, 22:25] = np.array([x, 0, z]) + out(tip) - M @ np.array([0, .118, 1.328])
    return b, puck, np.tile([30., 0.], (10, 1)), np.array([1, 1, 0, 0, 3, 1, 1, 0, 0, 3])


KNOWN = -.33, -.67, -.16, -.16, -.1, 1.07, 1.33, .15, .15, -.22, 1.22, 1.38, .78, .77, -.15


def check(device=None):
    """Does this machine play the same tries as the one where this was written? Fifteen fixed ones: he holds one of his keys for 1.5 s, his stick on the puck.
    Gives where they were played and how many of them are worth what they should be. Raises Unavailable if it is another rink."""
    b, puck, aim, roles = small()
    man = Planner(len(FEET), 45, seed=7, device=device)
    man.see(0, b, b, puck, aim, roles, np.arange(10) < 5)
    man.ask, others = Loose(1, man.device), torch.zeros(8, 8, device=man.device)
    others[:, 6:] = man.main.s["aim"][0, SKATERS]
    plans = torch.cat((man.feet.repeat(1, man.PARTS), torch.zeros(len(FEET), 4, device=man.device)), 1)
    said = man.worth(0, others, plans).tolist()
    same = sum(abs(a - b) < .05 for a, b in zip(said, KNOWN))
    if same < 13:
        raise Unavailable(f"On this machine ({man.device}) only {same} of {len(KNOWN)} fixed tries end as they should: {[round(v, 2) for v in said]}")
    return man.device, same


def main():
    import time
    torch.set_num_threads(1)
    b, puck, aim, roles = small()
    print("The tries are played on: {}. {} of 15 fixed ones end as they should".format(*check()), flush=True)
    for tries in (32, 64, 128, 512):
        for ahead in (18, 27):
            man, took = Planner(tries, ahead, every=1), []
            for n in range(40):
                begin = time.perf_counter()
                man.step(n, b, b, puck, aim, np.zeros(10), roles, 0, np.zeros((10, 12)), n == 0)
                took.append(1000 * (time.perf_counter() - begin))
            print(f"{tries} tries, {ahead} decisions ahead: {np.median(took[5:]):.1f} ms in the middle, {np.quantile(took[5:], .95):.1f} ms for the slowest of twenty", flush=True)


if __name__ == "__main__":
    main()
