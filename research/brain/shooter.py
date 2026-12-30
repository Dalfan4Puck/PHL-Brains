"""A small part beside the brain that decides when to shoot and how the stick goes. Everything else stays the brain's.

    python -m research.brain.shooter local/night-3-brain.npz local/night-3-shoots.npz              # one file with both. player.py plays it like every other brain
    python -m research.brain.shooter local/night-3-brain.npz local/night-3-shoots.npz --imagine    # he imagines a swing before he makes it

Why: our brain brings the puck to the net and never shoots. In 56 shifts of the real game it shot 0 times. When the house player finished from the same places it was 21
(duet.py). It plays its likeliest angle, and beginning a shot is never the likeliest thing in one single moment. So the begin is decided here, and what follows is one whole swing.

It reads what the brain reads, the 152 numbers of a skater, and it knows its own last order.
    strokes  what each of 128 swings would do to the puck from here: does it go, from where, how fast, in which direction, how sure is that. All in the frame of the body, so
             one stroke is one stroke everywhere on the ice. It follows blade and puck through the twelve decisions of a swing in the simplest way that there is, and one
             small network reads how they meet. The swings are real ones out of the house player's search, the teacher is his launch model
             (phl_brains/ctu/roster/mechanics/launch.py), asked in the moments near the puck of people's games
    points   what that is worth at the net. A formula, his own (releases.py), with one way to leave the blade for each swing
    begin    the chance that he begins a shot now, learned from his comments on the same games. It sees the points of the best swings. Divided by four, because
             he thinks about a shot only in every fourth decision
Then the stick follows the best swing for twelve decisions, 0.4 s, mirrored for a left hand. The feet keep the keys that they had at the begin, as the house player's do in
every swing. Nothing new begins in the 19 decisions after a begin.

With --imagine the network only proposes, and there is no die. THIS SHOOTER ASKS THE HOUSE PLAYER'S LAUNCH MODEL WHILE IT PLAYS: what would its twelve best swings do to the puck?
That is a picture of the world, the same that the strokes learned from, and no command of the house player.
    picture  the launch model in our hands. How fast a man turns is no sense of the brain, but the choice needs it, so it comes from where he looked one decision earlier
    goals    when he begins: as soon as the best swing has .4 points and is worth a hundredth of a goal. In 247 begins in our rink .4 points and more gave 44 shots in 55 begins,
             22 of them on target, less gave 37 in 192, 7 on target. Of the house player's own swings in 50 real shifts 18 had .4 points and more: 15 shots, 10 on target.
             To wait for a better moment brings nothing: in 199 shifts of our own brain a learned rule for what still comes got 68% of what the best moments have, and to
             begin at once 67%
Without the switch it asks the house player nothing.

shooter_learn.py makes shooter.npz and says how good its choice is.
"""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import json
import zlib

import numpy as np
import torch
from torch import nn

FILE = Path(__file__).with_name("shooter.npz")
SWING, WAIT, REACH = 12, 19, 1.5          # decisions of a swing, decisions from one begin to the next, metres from the puck to the blade
PLANE, DRAG = 39.846, .3009               # the goal line and how the air brakes a puck, a second
LAG = 2.71828 ** (-1 / 30 / .093)         # so much of the way to where an order wants it has the blade still before it one decision later
CLOSE = (3, 8), (4, 8), (5, 4), (6, 1), (7, 1), (8, 1), (15, 1.5), (16, 1.5), (18, .3), (19, 8), (20, 8), (21, 3), (24, 1.5), (25, 1.5), (26, .5), (27, 6), (28, 6), (29, 1)
MORE = (9, 1), (22, 10), (32, 30)         # on the ice, speed of the puck, metres to the net
APART = (15, 24, .4), (16, 25, .4), (18, 26, .2), (19, 27, 6), (20, 28, 6)      # the puck minus the blade, in place and in speed
GOES, POOR, FAST, LEAST = .6, .4, 10., .01     # who imagines does not begin when the puck goes with a smaller chance, with fewer points, while it flies past him (m/s), or for
                                          # less than so much of a goal: a usual shot from 45 m and more
OFTEN = 2.051, -1.742                     # how often a counted shot goes in, by the metres to the net (exam.chance)
NUMBERS = 11                              # of every swing: quality, start 3, velocity 3, spread of the velocity 3, delay. Right (of a right-handed skater), ahead, height


def right_handed(obs, orders):
    """Every skater as a right-handed one: senses N, 152 and orders N, 8."""
    from . import net
    other = net.mirror(obs, orders)
    left = obs[:, 10:11] < 0
    return torch.where(left, other[0], obs), torch.where(left, other[1], orders)


def close(obs, orders):
    """What matters for a stroke: N, 33. orders: the keys of the feet now, and roll, pitch and yaw of the last order."""
    at = torch.stack([obs[:, k] / w for k, w in CLOSE] + [(obs[:, a] - obs[:, b]) / w for a, b, w in APART], 1)
    yaw = orders[:, 7:8] / 57.3
    return torch.cat((at, orders[:, :5], orders[:, 5:6] / 4, (orders[:, 6:7] - 30) / 20, yaw, yaw.sin(), yaw.cos()), 1).clamp(-5, 5)


def aimed(obs):
    """Pitch and yaw that fit where the blade of a right-handed skater is now: N, 2, in degrees (phl_brains/ctu/geometry.py)."""
    x, z = obs[:, 24] + .5, obs[:, 25] - .3
    return torch.stack((torch.rad2deg((torch.hypot(x, z) / 2.5).clamp(0, 1).acos()).clamp(-25, 80), torch.rad2deg(torch.atan2(x, z)).clamp(-92.5, 92.5)), 1)


def ways(book, obs, orders):
    """How blade and puck go through each swing, in the frame of the body: N, K, 12, 10. The blade, from puck to blade, how far, how near, how fast they close in, and the
    last two along the face of the blade. And the same with the face itself around the moment when they are nearest: N, K, 14. book: K, 12, 3 or N, K, 12, 3."""
    book = book.expand(len(obs), -1, -1, -1)
    roll, pitch, yaw = book[..., 0] * .21815, book[..., 1] / 57.3, book[..., 2] / 57.3
    goal = torch.stack((pitch.cos() * 2.5 * yaw.sin() - .5, pitch.cos() * 2.5 * yaw.cos() + .3), -1)                  # there the blade would come to rest
    face = torch.stack((yaw.cos() * roll.cos(), -yaw.sin() * roll.cos(), roll.sin()), -1)
    me, tip, t = obs[:, 3:5], obs[:, 24:26], torch.arange(1, SWING + 1, device=obs.device) / 30
    slide, swing, at, line = obs[:, 19:21] - me, (obs[:, 27:29] - me).clamp(-25, 25), tip[:, None].expand(-1, book.shape[1], -1), []
    for k in range(SWING):
        at = goal[:, :, k] + (at - goal[:, :, k]) * LAG
        line.append(at)
    blade = torch.stack(line, 2) + (t * (-t / .075).exp())[None, None, :, None] * swing[:, None, None]
    gap = blade - (obs[:, None, 15:17] + t[None, :, None] * slide[:, None])[:, None]
    far = gap.norm(dim=-1, keepdim=True)
    near = torch.diff(blade, dim=2, prepend=tip[:, None, None].expand(-1, book.shape[1], 1, -1)) * 30 - slide[:, None, None]
    along = lambda a: (a * face[..., :2]).sum(-1, keepdim=True)
    way = torch.cat((blade / 2, gap * 2, (far * 3).clamp(max=6), (-3 * far).exp(), near / 15, along(gap) * 2, along(near) / 15), -1).clamp(-6, 6)
    meet = torch.cat((way, face, ((near * gap).sum(-1, keepdim=True) / 6).clamp(-6, 6)), -1)
    return way, (meet * (-far / .12).softmax(2)).sum(2)


class Strokes(nn.Module):
    """What each swing of the book does to the puck. For right-handed skaters."""

    def __init__(self, swings, wide, drop=0.):
        super().__init__()
        self.here, self.swing, self.way = nn.Linear(33 + len(MORE), wide), nn.Linear(6 * SWING, wide), nn.Linear(10 * SWING + 14, wide)
        self.mid, self.more, self.out, self.drop = nn.Linear(wide, wide), nn.Linear(wide, wide), nn.Linear(wide, NUMBERS), nn.Dropout(drop)
        self.own = nn.Parameter(torch.zeros(swings, NUMBERS))
        self.register_buffer("unit", torch.ones(NUMBERS))
        self.register_buffer("base", torch.zeros(NUMBERS))

    def forward(self, book, obs, orders, some=None):
        """N, K, NUMBERS in units: the quality as a logit, the spread as a logarithm. some: N, M, only these swings of the book."""
        here = torch.cat((close(obs, orders), torch.stack([obs[:, k] / w for k, w in MORE], 1)), 1)
        turns = torch.cat((book / book.new_tensor((4, 40, 60)), torch.diff(book, dim=1, prepend=book[:, :1]) / book.new_tensor((2, 6, 12))), -1)
        pick = (lambda a: a[None]) if some is None else (lambda a: a[some])
        way, meet = ways(pick(book), obs, orders)
        gelu = nn.functional.gelu
        x = self.drop(gelu(self.here(here)[:, None] + pick(self.swing(turns.flatten(1))) + self.way(torch.cat((way.flatten(2), meet), -1))))
        x = gelu(self.mid(x))
        return self.out(x + gelu(self.more(self.drop(x)))) + pick(self.own)

    def numbers(self, y):
        """The same in metres and seconds."""
        y = torch.cat((y[..., :1], y[..., 1:] * self.unit[1:] + self.base[1:]), -1)
        return torch.cat((y[..., :1].sigmoid(), y[..., 1:7], y[..., 7:10].clamp(-3, 3).exp(), y[..., 10:]), -1)


class FirstStrokes(nn.Module):
    """The same in the files of loop 4 (form 2): it did not follow the blade, and so its directions were 4.5 degrees wrong in the middle instead of 3."""

    def __init__(self, swings, wide, rank):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(33, wide), nn.GELU(), nn.Identity(), nn.Linear(wide, wide), nn.GELU(), nn.Identity(), nn.Linear(wide, rank * NUMBERS))
        self.swing, self.mean = nn.Parameter(torch.zeros(swings, rank)), nn.Parameter(torch.zeros(swings, NUMBERS))
        self.register_buffer("unit", torch.ones(NUMBERS))
        self.register_buffer("base", torch.zeros(NUMBERS))

    def forward(self, book, obs, orders):
        return torch.einsum("nrc,kr->nkc", self.body(close(obs, orders)).view(len(obs), -1, NUMBERS), self.swing) + self.mean

    numbers = Strokes.numbers


def points(s, obs, goalie=128):
    """What strokes are worth at the net: N, K. The house player's own score (releases.region, style corners). s: N, K, NUMBERS. obs: the senses of a right-handed skater, who
    always attacks towards +z in them. goalie: where the one in that net begins in the senses."""
    ahead = torch.stack((-obs[:, 13], obs[:, 14]), 1)
    ahead = ahead / ahead.norm(dim=1, keepdim=True).clamp(min=1e-4)
    right = torch.stack((ahead[:, 1], -ahead[:, 0]), 1)
    me, there = obs[:, 11:13], lambda a: a[..., :1] * right[:, None] + a[..., 1:2] * ahead[:, None]
    p, v = there(s[..., 1:3]) + (me + right * obs[:, 15:16] + ahead * obs[:, 16:17])[:, None], there(s[..., 4:6])
    wide = s[..., 7:8] ** 2 * right[:, None] ** 2 + s[..., 8:9] ** 2 * ahead[:, None] ** 2
    py, vy, tall = s[..., 3], s[..., 6], s[..., 9] ** 2
    # the flight to the goal line
    fwd, pace, depth = v[..., 1], v.norm(dim=-1).clamp(min=.01), PLANE - p[..., 1]
    go = depth.clamp(min=0) / fwd.clamp(min=.01)
    valid, u = ((fwd > 0) & (depth >= 0) & (DRAG * go < .98)).float(), (DRAG * go).clamp(max=.98)
    t = -torch.log1p(-u) / DRAG
    x, y = p[..., 0] + v[..., 0] * go, py + (vy + 9.81 / DRAG) * u / DRAG - 9.81 * t / DRAG
    dt = (depth / fwd.clamp(min=1)).clamp(0, 4)
    sx = (.13 ** 2 + dt ** 2 * (wide[..., 0] + wide[..., 1] * (v[..., 0] / fwd.clamp(min=5)) ** 2)).sqrt()
    sy = (.085 ** 2 + dt ** 2 * (tall + wide[..., 1] * ((vy - 9.81 * t.clamp(0, 2)) / fwd.clamp(min=5)) ** 2)).sqrt()
    high = torch.where(y < .06, torch.full_like(y, .065), y)
    # the goalie, a tenth of a second ago
    g = obs[:, goalie:goalie + 12]
    his, move = me + right * g[:, :1] + ahead * g[:, 1:2], right * g[:, 4:5] + ahead * g[:, 5:6]
    until = ((his[:, None, 1] - p[..., 1]) / fwd.clamp(min=1)).clamp(0, 1.25)
    off = (p[..., 0] + v[..., 0] * until - his[:, None, 0] - move[:, None, 0] * ((until + .1).clamp(max=.36) + .1)) / .56
    over = ((py + vy * until - 4.905 * until ** 2).clamp(.06, 2.5) - .56) / .69
    free = 1 - .8 * torch.exp(-.5 * (off ** 2 + over ** 2)) * (g[:, 2] < 100).float()[:, None]
    # corners, frame, direction and speed
    near = lambda q, at, radius, spread: torch.exp(-.5 * (q - at) ** 2 / (radius ** 2 + spread ** 2)) * radius / (radius ** 2 + spread ** 2).sqrt()
    edge, raised = torch.maximum(near(x, -1.14, .39, sx), near(x, 1.14, .39, sx)), near(high, 1.1, .5, sy)
    frame = valid * near(x, 0., 1.28, sx) * near(high, .745, .84, torch.minimum(sy, .28 + y.clamp(min=.01)))
    hot = valid * edge * (.7 * raised + .3 * near(high, 1.39, .24, sy))
    far = (p[..., 0] ** 2 + depth ** 2).sqrt()
    direct = ((-p[..., 0] * v[..., 0] + depth * v[..., 1]) / (far.clamp(min=.01) * pace)).clamp(min=0)
    miss = (-p[..., 0] * v[..., 1] - depth * v[..., 0]).abs() / far.clamp(min=.15)
    aim, power = torch.exp(-.5 * (miss / 3) ** 2) * direct * (.48 + .52 / (1 + wide.sum(-1).sqrt() * .125)), torch.sigmoid(.32 * (pace - 15))
    value = (.86 * frame + 2.3 * hot + .42 * valid * edge * raised) * free + .18 * aim
    return s[..., 0] * (value * (.68 + .32 * power) + .048 * direct * power + .005)


class Imagined(nn.Module):
    """The swing before he makes it: the house player's own launch model, asked what a few swings of the book would do to the puck. It is a picture of the world, the same that the
    strokes learned from, and it gives no command. Only this class reads his file (phl_brains/ctu, run match setup first), and nothing of it is kept in ours.

    It wants to see 42 numbers. 30 of them follow from the senses and from what our man did last. The others (how the blade is turned, how fast the stick turns, whether it goes
    up) are guessed from these."""
    BLIND = 8, 14, *range(26, 35)

    def __init__(self):
        super().__init__()
        self.guess = nn.Parameter(torch.zeros(len(self.pairs(torch.zeros(1, 42))[0]), len(self.BLIND)))

    @staticmethod
    def pairs(seen):
        """What the guess is made from: 25 numbers and all their products."""
        yaw, pitch = seen[:, 24:25] * 55 / 57.3, seen[:, 23:24] * 45 / 57.3
        a = torch.cat((seen[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 18, 19, 20, 21, 22, 25, 39, 40]], yaw.sin(), yaw.cos(), pitch.sin(), torch.ones_like(yaw)), 1)
        i, j = torch.triu_indices(a.shape[1], a.shape[1])
        return a[:, i] * a[:, j]

    @staticmethod
    def known(obs, orders, before):
        """The 30 numbers, the others 0: N, 42. Of a right-handed skater, in the order of placement.state. before: strafe and drive of his last order, and how fast he turns."""
        s, gap, drift = obs.new_zeros(len(obs), 42), obs[:, [15, 16, 18]] - obs[:, 24:27], obs[:, 27:29] - obs[:, 19:21]
        s[:, :3], s[:, 3:6] = obs[:, 24:27] / obs.new_tensor((2, 2, .26)), gap / obs.new_tensor((.7, .7, .25))
        s[:, 6:8], s[:, 9:12] = obs[:, 3:5] / 8, obs[:, 19:22] / 10
        s[:, 12:14], s[:, 15:17], s[:, 17] = (obs[:, 27:29] - obs[:, 3:5]) / 12, (obs[:, 19:21] - obs[:, 3:5]) / 8, obs[:, 21] / 8
        s[:, 18], s[:, 19:23], s[:, 23:25], s[:, 25] = before[:, 2] / 3, obs[:, 5:9], aimed(obs) / obs.new_tensor((45, 55)), orders[:, 5] / 4
        s[:, 37], s[:, 38], s[:, 39:41], s[:, 41] = gap.norm(dim=1), (gap[:, :2] * drift).sum(1) / 4, before[:, :2], obs[:, 18] / .3
        return s.clamp(-5, 5)

    def seen(self, obs, orders, before):
        """All 42."""
        s = self.known(obs, orders, before)
        s[:, self.BLIND] = self.pairs(s) @ self.guess
        s[:, 23:25] = orders[:, 6:8] / obs.new_tensor((45, 55))            # his aim is what he ordered last
        gap, drift = obs[:, [15, 16, 18]] - obs[:, 24:27], torch.cat((obs[:, 27:29] - obs[:, 19:21], s[:, 14:15] * 12 - obs[:, 21:22]), 1)
        s[:, 35], s[:, 36], s[:, 38] = (gap * s[:, 29:32]).sum(1) * 3, (drift * s[:, 29:32]).sum(1) / 10, (gap * drift).sum(1) / 4
        return s.clamp(-5, 5)

    def forward(self, book, obs, orders, before, some):
        """N, M, NUMBERS as Strokes.numbers gives them. some: N, M, which swings of the book."""
        return self.ask(fine(book[some], orders[:, 5:8], (obs[:, 0] * 30).round().long() % 3), self.seen(obs, orders, before), orders)

    @staticmethod
    def ask(stick, seen, orders):
        """stick: N, M, 42, 3, what the stick gets in the next 0.42 s. The feet keep the keys that they have now."""
        from phl_brains.ctu.roster.mechanics import launch, placement
        n, m = stick.shape[:2]
        keys, s = torch.cat((orders[:, None, None, :5].expand(n, m, 42, 5), stick), -1).flatten(0, 1), seen.repeat_interleave(m, 0)
        p, weight, mu, sd = launch.predict([launch_model()], s, *placement.features(s, keys))
        mean = (weight[..., None] * mu).sum(1)
        spread = (weight[..., None] * ((mu - mean[:, None]) ** 2 + sd ** 2)).sum(1).sqrt()
        return torch.cat((.12 * p[:, :1] + .88 * p[:, 1:2], mean[:, :6], spread[:, 3:6], mean[:, 6:7]), 1).view(n, m, -1)


def fine(swings, last, phase):
    """What the stick gets a hundred times a second, as the game makes it out of the orders: the aim goes in a straight line from the last order to the next one, and the roll one
    step at a time. swings: N, M, 12, 3. last: N, 3, the roll, pitch and yaw before. phase: N. A decision has 3, 4 or 3 steps, and 0 to 2 says which of them comes first."""
    from phl_brains.ctu.roster.mechanics import measures
    n, m = swings.shape[:2]
    steps = [measures.steps(SWING, p).tolist() for p in range(3)]
    which = torch.tensor([[k for k, a in enumerate(q) for _ in range(a)] for q in steps])[phase]                          # N, 40: the decision of every step
    share = torch.tensor([[(j + 1) / a for a in q for j in range(a)] for q in steps])[phase][:, None, :, None]
    line, row = torch.cat((last[:, None, None].expand(n, m, 1, 3), swings), 2), torch.arange(n)[:, None]
    old, new = (line[row, :, which + k].transpose(1, 2) for k in (0, 1))   # N, M, 40, 3
    roll, turned = line[:, :, 0, 0].round(), []
    for k in range(new.shape[2]):
        roll = roll + (new[:, :, k, 0].round() - roll).sign()
        turned.append(roll)
    way = torch.cat((torch.stack(turned, 2)[..., None], old[..., 1:] + (new[..., 1:] - old[..., 1:]) * share), -1)
    return torch.cat((way, way[:, :, -1:].expand(-1, -1, 2, -1)), 2)


@lru_cache(None)
def launch_model():
    """The house player's launch model alone, out of his public file."""
    from phl_brains.ctu import assets, house
    layout = json.loads(assets.LAYOUT_FILE.read_bytes())
    layout[0] = ["list", [["ref", next(i for i, e in enumerate(layout) if e[:2] == ["nn", "mechanics.launch.Launch"])]]]
    with np.load(assets.weights(None), allow_pickle=False) as arrays:
        return house._load(layout, arrays)[0]


def goals(score, obs):
    """What it is worth in goals to begin the best swing now: N. How often such a swing becomes a counted shot (1.3 times his points, in 73 begins with .4 and more), times how often
    a counted shot from this distance goes in. The points alone like a shot over the whole rink nearly as much as one from ten metres. 0 when he should not begin at all."""
    top, often = score.max(1).values, torch.sigmoid(OFTEN[0] + OFTEN[1] * obs[:, 32].clamp(min=.5).log())
    now, fast = (1.3 * top).clamp(max=1) * often, (obs[:, 19:21] - obs[:, 3:5]).norm(dim=1) >= FAST
    return now * ((top >= POOR) & (now >= LEAST) & ~fast)


def best(score):
    """The points of the best swings, as the begin sees them: N, 4."""
    return torch.cat((3 * score.topk(3, 1).values.clamp(0, 1.2), torch.log(score.max(1, keepdim=True).values.clamp(min=.003))), 1)


class Shooter(nn.Module):
    def __init__(self, form=1, swings=128, wide=192, narrow=64, rank=48, nets=1, imagine=0):
        """form 3 is the present one. The brains of loop 4 carry form 2 and play as they did: it looked at the wrong goalie, his own (senses 140 to 151).
        imagine: so many of the best swings are asked of the launch model before one is chosen. 0: none, the network chooses and a die says when."""
        from . import net
        super().__init__()
        if form not in (2, 3):                                             # its files do not say so themselves
            raise ValueError("This shooter is of the first form. The commit 848674e plays it")
        self.config = dict(form=form, swings=swings, wide=wide, narrow=narrow) | (dict(rank=rank, nets=nets) if form == 2 else {}) | (dict(imagine=imagine) if imagine else {})
        self.strokes = nn.ModuleList([Strokes(swings, wide) if form == 3 else FirstStrokes(swings, wide, rank)])
        self.goalie = 128 if form == 3 else 140
        self.begin = nn.Sequential(nn.Linear(152 + 4, narrow), nn.GELU(), nn.Linear(narrow, 3))        # nothing, a pass, a shot
        self.asked = imagine
        if imagine:
            self.picture = Imagined()
        self.register_buffer("book", torch.zeros(swings, SWING, 3))        # roll, pitch and yaw of a right-handed skater
        self.register_buffer("far", torch.tensor((*net._ME, *net._ONE * 9), dtype=torch.float32), persistent=False)
        self.requires_grad_(False)

    def score(self, obs, orders):
        """N, 152 and N, 8 (the feet now, the last order of the stick) -> N, swings. How good every swing of the book would be from here."""
        obs, orders = right_handed(obs, orders)
        if self.config["form"] == 3:                                       # it learned with the angles where the blade is, not with those that he ordered
            orders = torch.cat((orders[:, :6], aimed(obs)), 1)
        return points(self.strokes[0].numbers(self.strokes[0](self.book, obs, orders)), obs, self.goalie)

    def eyes(self, obs, score):
        """What the begin sees: the senses without his own stick, and the points of the best swings."""
        eyes = (obs / self.far).clamp(-4, 4)
        eyes[:, 24:29] = 0
        return torch.cat((eyes, best(score)), 1)

    def imagined(self, obs, orders, before):
        """The points of the best swings by the launch model, 0 for all others and for those with which the puck hardly goes."""
        some = self.score(obs, orders).topk(self.asked, 1).indices
        before = torch.where(obs[:, 10:11] < 0, before * before.new_tensor((-1, 1, -1)), before)
        obs, orders = right_handed(obs, orders)
        s = self.picture(self.book, obs, orders, before, some)
        return torch.zeros(len(obs), len(self.book)).scatter(1, some, points(s, obs) * (s[..., 0] >= GOES))

    def forward(self, obs, orders, before=None):
        """The chance that he begins a shot in this decision: N, and the points of all swings. before: strafe and drive of his last order, and how fast he turns: N, 3."""
        if self.asked:                                                     # no die: he begins as soon as there is a good swing
            score = self.imagined(obs, orders, before)
            return (goals(score, obs) > 0).float(), score
        score = self.score(obs, orders)
        return self.begin(self.eyes(obs, score)).softmax(-1)[:, 2] / 4, score


class Hands:
    """The shooter at work for the four skaters of one side in one shift."""

    def __init__(self, shooter, seed=0):
        self.shooter, self.seed, self.coin, self.n = shooter, seed, None, 0
        self.beat, self.pick, self.wait = np.zeros((3, 4), int)            # where he is in his swing (0: in none), which swing, how long he waits
        self.feet, self.last, self.way = np.zeros((4, 5), "f4"), None, None    # the keys of his feet at the begin, the orders of the decision before, and where he looked
        self.began = []                                                    # what it did, for tables

    def step(self, obs, roles, out):
        """obs 4, 152 and the brain's orders 4, 8. Changes them where a swing goes on. True when it did."""
        if self.coin is None:                                              # every shift has its own coin, and the same start throws the same one again
            self.coin = torch.Generator().manual_seed(self.seed + zlib.crc32((np.round(obs.numpy(), 1) + 0.).tobytes()))
        way = np.arctan2(-obs[:, 13].numpy(), obs[:, 14].numpy())
        self.beat = np.where((self.beat > 0) & (self.beat < SWING), self.beat + 1, 0)
        self.wait = np.maximum(self.wait - 1, 0)
        ask = [i for i in range(4) if roles[i] > 0 and obs[i, 29] < REACH and obs[i, 9] == 0 and not self.beat[i] and not self.wait[i]]
        if ask and self.last is not None:                                  # in the first decision of a shift he does not know where his stick is
            orders = torch.from_numpy(np.concatenate((out[ask, :5], self.last[ask, 5:8]), 1))
            turn = ((way - self.way + np.pi) % (2 * np.pi) - np.pi) * 30       # how fast he turns is no sense of the brain, but the choice needs it
            before = [torch.from_numpy(np.column_stack((self.last[ask, :2], turn[ask])).astype("f4"))] if self.shooter.asked else []
            (chance, score), luck = self.shooter(obs[ask], orders, *before), torch.rand(4, generator=self.coin)
            for k, i in enumerate(ask):
                if luck[i] < chance[k]:
                    self.beat[i], self.pick[i], self.wait[i], self.feet[i] = 1, int(score[k].argmax()), WAIT, out[i, :5]
                    self.began.append(dict(t=self.n, who=i, chance=round(float(chance[k]), 4), score=round(float(score[k].max()), 3), swing=int(self.pick[i]), gap=[]))
        for b in self.began[-4:]:                                          # how far the puck is from his blade from the begin on
            if len(b["gap"]) <= WAIT:
                b["gap"].append(round(float(obs[b["who"], 29]), 2))
        for i in np.flatnonzero(self.beat):
            roll, pitch, yaw = self.shooter.book[self.pick[i], self.beat[i] - 1].tolist()
            side = -1 if obs[i, 10] < 0 else 1
            out[i] = *self.feet[i], roll * side, pitch, yaw * side
        self.n, self.last, self.way = self.n + 1, out.copy(), way
        return bool(self.beat.any())


class Offers:
    """The imagining shooter for somebody else's player, for example Read (research/response/PRACTICE.md, shooter_factory=Offers). He asks in every decision, for every man who may
    begin, and gets None or a whole swing.

        offers = Offers()                                       offers.reset() at every new shift, and after every gap
        plan = offers(obs, seat, last)                          obs 4, 152 (see.look), seat 0 to 3, last: the 8 real orders of this man in the decision before

    plan is 12 x 8 in real orders like Player.step: the five keys of the feet as in last, then roll, pitch and yaw. Its first row is for this very decision. Play all twelve and ask
    again 19 decisions after a begin. How fast a man turns is in no sense: without a call for him in the decision before the answer is None."""

    def __init__(self, path=FILE):
        self.shooter, self.began, self.clock = load(path, imagine=True), [], 0.
        self.reset()

    def reset(self):
        self.way, self.points = [None] * 4, 0.                             # when and where each of them looked, and what the best swing was worth in the last picture

    def __call__(self, obs, seat, last):
        obs, last = np.asarray(obs, "f4"), np.asarray(last, "f4")
        me, old, self.points = obs[seat], self.way[seat], 0.
        clock, way = float(me[0]), float(np.arctan2(-me[13], me[14]))
        if clock < self.clock:
            self.began = []                                                # another shift
        self.clock, self.way[seat] = clock, (clock, way)
        if old is None or not 0 < clock - old[0] < .05 or abs(me[10]) != 1 or me[29] >= REACH or me[9]:
            return None
        before = torch.tensor([[last[0], last[1], ((way - old[1] + np.pi) % (2 * np.pi) - np.pi) * 30]], dtype=torch.float32)
        with torch.inference_mode():
            chance, score = self.shooter(torch.from_numpy(me[None]), torch.from_numpy(last[None]), before)
        self.points, swing = float(score.max()), int(score.argmax())
        if not chance[0] > 0:
            return None
        side, plan = 1 if me[10] > 0 else -1, np.repeat(last[None], SWING, 0)
        plan[:, 5:] = self.shooter.book[swing].numpy() * np.array((side, 1, side), "f4")
        self.began.append(dict(t=round(clock * 30), who=seat, score=round(self.points, 3), swing=swing))
        return plan


def save(shooter, path=FILE, **notes):
    """Half as many digits as he learned with. It changes one pick in a few hundred."""
    numbers = {k: v.numpy().astype("f2") for k, v in shooter.state_dict().items()}
    np.savez_compressed(path, settings=np.array(json.dumps(dict(format="phl.brain.shooter.v2", config=shooter.config, notes=notes))), **numbers)


def load(path=FILE, imagine=False):
    """imagine: with the launch model at play. The file has all that it needs for that beside the network, and without the word it is left out."""
    with np.load(path, allow_pickle=False) as z:
        told = json.loads(str(z["settings"]))
        if told["format"] != "phl.brain.shooter.v2":
            raise ValueError("Not a shooter of this form")
        shooter = Shooter(**told["config"] | ({} if imagine else dict(imagine=0)))
        if imagine and not shooter.asked:
            raise ValueError("This shooter has not learned to imagine")
        shooter.load_state_dict({k: torch.from_numpy(z[k].astype("f4")) for k in shooter.state_dict()})
    shooter.notes = told["notes"]
    return shooter.eval()


def join(brain, out, shooter=FILE, imagine=False):
    """A brain that shoots: one file with the brain, not one of its numbers changed, and the shooter. Returns the SHA-256 of the file."""
    from . import net
    b = net.load(brain)
    b.shooter = load(shooter, imagine)
    return net.save(b, out, **{**b.notes, "shooter": Path(shooter).name + (", it imagines" if imagine else "")})


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("brain", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--imagine", action="store_true", help="ask the house player's launch model about the best swings before one begins")
    args = p.parse_args()
    print(f"{args.out} SHA-256 {join(args.brain, args.out, imagine=args.imagine)}")


if __name__ == "__main__":
    main()
