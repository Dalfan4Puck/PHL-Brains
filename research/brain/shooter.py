"""A small part beside the brain that decides when to shoot and how the stick goes. Everything else stays the brain's.

    python -m research.brain.shooter local/night-2-brain.npz local/night-2-shoots.npz    # one file with both. player.py plays it like every other brain

Why: our brain brings the puck to the net and never shoots. In 56 shifts of the real game it shot 0 times. When the house player finished from the same places it was 21
(duet.py). It plays its likeliest angle, and beginning a shot is never the likeliest thing in one single moment. So the begin has a chance and a die of its own here, and
what follows is one whole swing.

It reads only what the brain reads, the 152 numbers of a skater, and it knows its own last order. It never asks the house player anything while it plays.
    strokes  what each of 128 swings would do to the puck from here: does it go, from where, how fast, in which direction, how sure is that. All in the frame of the body, so
             one stroke is one stroke everywhere on the ice. The swings are real ones out of the house player's search, the teacher is his launch model
             (phl_brains/ctu/roster/mechanics/launch.py), asked in the moments near the puck of people's games
    points   what that is worth at the net. A formula, his own (releases.py), with one way to leave the blade for each swing
    begin    the chance that he begins a shot now, learned from his comments on the same games. It sees the points of the best swings. Divided by four, because
             he thinks about a shot only in every fourth decision
Then the stick follows the best swing for twelve decisions, 0.4 s, mirrored for a left hand. The feet keep the keys that they had at the begin, as the house player's do in
every swing. Nothing new begins in the 19 decisions after a begin.

In 72 attacking starts of our rink (brain of night 2) 18 of 40 begins became a shot, 6 went on target and 1 lost the puck. With the first form it was 17, 6 and 9 of 61 begins.
shooter_learn.py makes shooter.npz and says how good its choice is.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import zlib

import numpy as np
import torch
from torch import nn

FILE = Path(__file__).with_name("shooter.npz")
SWING, WAIT, REACH = 12, 19, 1.5          # decisions of a swing, decisions from one begin to the next, metres from the puck to the blade
PLANE, DRAG = 39.846, .3009               # the goal line and how the air brakes a puck, a second
CLOSE = (3, 8), (4, 8), (5, 4), (6, 1), (7, 1), (8, 1), (15, 1.5), (16, 1.5), (18, .3), (19, 8), (20, 8), (21, 3), (24, 1.5), (25, 1.5), (26, .5), (27, 6), (28, 6), (29, 1)
APART = (15, 24, .4), (16, 25, .4), (18, 26, .2), (19, 27, 6), (20, 28, 6)      # the puck minus the blade, in place and in speed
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


class Strokes(nn.Module):
    """What each swing of the book does to the puck."""

    def __init__(self, swings, wide, rank, drop=0.):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(len(CLOSE) + len(APART) + 10, wide), nn.GELU(), nn.Dropout(drop), nn.Linear(wide, wide), nn.GELU(), nn.Dropout(drop), nn.Linear(wide, rank * NUMBERS))
        self.swing, self.mean = nn.Parameter(torch.randn(swings, rank) / rank ** .5), nn.Parameter(torch.zeros(swings, NUMBERS))
        self.register_buffer("unit", torch.ones(NUMBERS))
        self.register_buffer("base", torch.zeros(NUMBERS))

    def forward(self, x):
        """In units: the quality as a logit, the spread as a logarithm."""
        return torch.einsum("nrc,kr->nkc", self.body(x).view(len(x), -1, NUMBERS), self.swing) + self.mean

    def numbers(self, x):
        y = self(x)
        y = torch.cat((y[..., :1], y[..., 1:] * self.unit[1:] + self.base[1:]), -1)
        return torch.cat((y[..., :1].sigmoid(), y[..., 1:7], y[..., 7:10].clamp(-3, 3).exp(), y[..., 10:]), -1)


def points(s, obs):
    """What strokes are worth at the net: N, K. The house player's own score (releases.region, style corners). s: N, K, NUMBERS. obs: the senses of a right-handed skater, who
    always attacks towards +z in them."""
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
    # the goalie of the others, the last of the nine others, a tenth of a second ago
    g = obs[:, 140:152]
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


def best(score):
    """The points of the best swings, as the begin sees them: N, 4."""
    return torch.cat((3 * score.topk(3, 1).values.clamp(0, 1.2), torch.log(score.max(1, keepdim=True).values.clamp(min=.003))), 1)


class Shooter(nn.Module):
    def __init__(self, form=1, swings=128, wide=256, rank=48, nets=1, narrow=64):
        from . import net
        super().__init__()
        if form != 2:
            raise ValueError("This shooter is of the first form. The commit 848674e plays it")      # its files do not say so themselves
        self.config = dict(form=form, swings=swings, wide=wide, rank=rank, nets=nets, narrow=narrow)
        self.strokes = nn.ModuleList(Strokes(swings, wide, rank) for _ in range(nets))                  # the mean of their points counts
        self.begin = nn.Sequential(nn.Linear(152 + 4, narrow), nn.GELU(), nn.Linear(narrow, 3))        # nothing, a pass, a shot
        self.register_buffer("book", torch.zeros(swings, SWING, 3))        # roll, pitch and yaw of a right-handed skater
        self.register_buffer("far", torch.tensor((*net._ME, *net._ONE * 9), dtype=torch.float32), persistent=False)
        self.requires_grad_(False)

    def score(self, obs, orders):
        """N, 152 and N, 8 (the feet now, the last order of the stick) -> N, swings. How good every swing of the book would be from here."""
        obs, orders = right_handed(obs, orders)
        x = close(obs, orders)
        return torch.stack([points(one.numbers(x), obs) for one in self.strokes]).mean(0)

    def forward(self, obs, orders):
        """The chance that he begins a shot in this decision: N, and the points of all swings."""
        score, eyes = self.score(obs, orders), (obs / self.far).clamp(-4, 4)
        eyes[:, 24:29] = 0                                                 # the begin does not see his own stick
        return self.begin(torch.cat((eyes, best(score)), 1)).softmax(-1)[:, 2] / 4, score


class Hands:
    """The shooter at work for the four skaters of one side in one shift."""

    def __init__(self, shooter, seed=0):
        self.shooter, self.seed, self.coin, self.n = shooter, seed, None, 0
        self.beat, self.pick, self.wait = np.zeros((3, 4), int)            # where he is in his swing (0: in none), which swing, how long he waits
        self.feet, self.last = np.zeros((4, 5), "f4"), None                # the keys of his feet at the begin, and the orders of the decision before
        self.began = []                                                    # what it did, for tables

    def step(self, obs, roles, out):
        """obs 4, 152 and the brain's orders 4, 8. Changes them where a swing goes on. True when it did."""
        if self.coin is None:                                              # every shift has its own coin, and the same start throws the same one again
            self.coin = torch.Generator().manual_seed(self.seed + zlib.crc32((np.round(obs.numpy(), 1) + 0.).tobytes()))
        self.beat = np.where((self.beat > 0) & (self.beat < SWING), self.beat + 1, 0)
        self.wait = np.maximum(self.wait - 1, 0)
        ask = [i for i in range(4) if roles[i] > 0 and obs[i, 29] < REACH and obs[i, 9] == 0 and not self.beat[i] and not self.wait[i]]
        if ask and self.last is not None:                                  # in the first decision of a shift he does not know where his stick is
            orders = torch.from_numpy(np.concatenate((out[ask, :5], self.last[ask, 5:8]), 1))
            (chance, score), luck = self.shooter(obs[ask], orders), torch.rand(4, generator=self.coin)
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
        self.n, self.last = self.n + 1, out.copy()
        return bool(self.beat.any())


def save(shooter, path=FILE, **notes):
    """Half as many digits as he learned with. It changes one pick in a few hundred."""
    numbers = {k: v.numpy().astype("f2") for k, v in shooter.state_dict().items()}
    np.savez_compressed(path, settings=np.array(json.dumps(dict(format="phl.brain.shooter.v2", config=shooter.config, notes=notes))), **numbers)


def load(path=FILE):
    with np.load(path, allow_pickle=False) as z:
        told = json.loads(str(z["settings"]))
        if told["format"] != "phl.brain.shooter.v2":
            raise ValueError("Not a shooter of this form")
        shooter = Shooter(**told["config"])
        shooter.load_state_dict({k: torch.from_numpy(z[k].astype("f4")) for k in z.files if k != "settings"})
    shooter.notes = told["notes"]
    return shooter.eval()


def join(brain, out, shooter=FILE):
    """A brain that shoots: one file with the brain, not one of its numbers changed, and the shooter. Returns the SHA-256 of the file."""
    from . import net
    b = net.load(brain)
    b.shooter = load(shooter)
    return net.save(b, out, **{**b.notes, "shooter": Path(shooter).name})


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("brain", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    print(f"{args.out} SHA-256 {join(args.brain, args.out)}")


if __name__ == "__main__":
    main()
