"""Read games and guess the next order of every skater on the ice. One command. It goes on where it stopped.

    python -m research.brain.learn --lessons local/lessons --out local/brain-1 --minutes 60 --memory-gb 6
    python -m research.brain.learn --smoke --out local/smoke        # three steps on made up lessons, a brain that knows nothing, the speed
    python -m research.brain.learn --lessons toy --out local/toy --minutes 2        # learns to chase the puck, without any game

The lessons come from python -m research.brain.corpus build. It prints one line a minute, always about the check games
(G085 to G089), which it never learns from. Every five minutes it writes OUT/brain.npz (plain numbers, ready to play),
OUT/learn.json (all lines and the tables) and OUT/state.pt (to go on after a stop). The same command goes on.

A brain that knows its last keys can look good by repeating them. So half of the skaters are not told what they just
did, and the table shows the moments in which a person changes a key.
"""

import argparse
import copy
import json
import math
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from . import net, see

SKATERS = (0, 1, 2, 3, 5, 6, 7, 8)
T = 48                                                 # decisions in a window, 1.6 seconds
EVERY = 60                                             # seconds between two lines
SAVE = 300                                             # seconds between two states on the disk


class Toy:
    """Made up lessons in the shapes of corpus.py, any line-up: everybody chases the puck and points the stick at it."""

    def __init__(self, folder=None, device="cpu", games="train", seed=None):
        self.device, self.g = device, torch.Generator().manual_seed((games == "check") + 7 if seed is None else seed)

    def batch(self, n, length):
        g, L = self.g, length + 4
        r = lambda *s: torch.rand(*s, generator=g)
        z = lambda *s: torch.randn(*s, generator=g)
        clock = torch.arange(L)[None, :, None] / 30.
        way, v = z(n, 1, 2) * 3, z(n, 1, 10, 2) * 3
        ice = z(n, 1, 2) * torch.tensor([4., 12.]) + way * clock
        at = z(n, 1, 10, 2) * torch.tensor([5., 14.]) + v * clock[..., None]
        turn = r(n, 1, 10) * 2 * math.pi + z(n, 1, 10) * clock
        f = torch.stack((turn.sin(), turn.cos()), -1)
        hand = torch.where(r(n, 1, 10) < .5, -1., 1.).expand(n, L, 10)
        tip = at + 1.8 * f + .3 * z(n, L, 10, 2)
        carried = r(n, 1, 1) < .3                      # by the first red skater
        ice, way = torch.where(carried, tip[:, :, 0] + .2, ice), torch.where(carried, v[:, :, 0], way)
        puck = torch.cat((ice[..., :1], .05 + 0 * ice[..., :1], ice[..., 1:], way[..., :1].expand(n, L, 1), 0 * ice[..., :1], way[..., 1:].expand(n, L, 1)), -1)
        body = torch.cat((at, v.expand(n, L, 10, 2), f, r(n, 1, 10, 1).expand(n, L, 10, 1), tip[..., :1], .05 + 0 * tip[..., :1], tip[..., 1:],
                          v.expand(n, L, 10, 2)[..., :1], 0 * tip[..., :1], v.expand(n, L, 10, 2)[..., 1:]), -1)
        count = torch.stack((1 + (r(n) * 4).long().clamp(max=3), (r(n) * 5).long().clamp(max=4)), 1)
        roles = torch.zeros(n, 10, dtype=torch.long)
        for s in (0, 1):
            roles[:, 5 * s:5 * s + 4] = (torch.arange(4) < count[:, s:s + 1]) * (1 + (r(n, 4) < .4).long())
            roles[:, 5 * s + 4] = 3 * (r(n) < .8)
        there = (roles > 0)[:, None]
        body = body * there[..., None]
        d = ice[:, :, None] - at
        right, ahead = d[..., 0] * f[..., 1] - d[..., 1] * f[..., 0], (d * f).sum(-1)
        far = torch.hypot(right, ahead)
        go = lambda a: (a > .4 * far).float() - (a < -.4 * far).float()
        sprint = (far > 8).float()
        flag = torch.zeros(n, L, 10, 7)
        order = torch.stack((go(right), go(ahead), sprint, 0 * far, 0 * far, 0 * far, (60 - 4 * far).clamp(20, 60),
                             torch.rad2deg(torch.atan2(right, ahead)).clamp(-92.5, 92.5)), -1) * there[..., None]
        flag[:, 1:, :, 0] = order[:, :-1, :, 2]
        s, e = slice(4, L), slice(1, L - 3)
        mine = list(SKATERS)
        b = dict(puck=puck[:, s], body=body[:, s], flag=flag[:, s], hand=hand[:, s], roles=roles[:, None].expand(n, length, 10), body3=body[:, e],
                 flag3=flag[:, e], time=clock[..., 0].expand(n, L)[:, s], remaining=30 - clock[..., 0].expand(n, L)[:, s],
                 controls=order[:, s][:, :, mine].view(n, length, 2, 4, 8), before=order[:, 3][:, mine].view(n, 2, 4, 8),
                 mask=(roles[:, None, mine] > 0).expand(n, length, 8).reshape(n, length, 2, 4), who=torch.ones(n, 2, 4, dtype=torch.long),
                 goal=ice[:, s, 1].sign().long(), goal_in=(40 - ice[:, s, 1].abs()).clamp(min=0) / 4,
                 shot=torch.where(ice[:, s, 1] > 0, 0, 5), shot_in=(20 - ice[:, s, 1].abs()).clamp(min=0) / 4, later=torch.where(ice[:, s, 1] > 0, 1, 6))
        b = SimpleNamespace(**{k: a.to(self.device) for k, a in b.items()})
        b.look = lambda: look(b)
        return b


def look(b):
    n, t = b.puck.shape[:2]
    flat = lambda a: a.reshape(n * t, *a.shape[2:])
    return see.look(*(flat(a) for a in (b.puck, b.body, b.flag, b.hand, b.roles, b.body3, b.flag3, b.time, b.remaining))).view(n, t, 2, 4, -1)


def lessons(folder, device, games, seed=0):
    if str(folder) == "toy":
        return Toy(None, device, games, seed + (games == "check") + 7)
    from .corpus import Corpus
    return Corpus(folder, device, games=games, seed=seed)


def team(a):
    """n, T, 2, 4, ... of a rink as T, 2n, 4, ... of teams."""
    return a.transpose(0, 1).reshape(a.shape[1], -1, *a.shape[3:])


def after(b):
    """What came of it, for each team at each moment, T, 2n. Goals for minus goals against, each worth half after 5 s.
    And in one word for the mark of the lesson: 1 bad, 2 even, 3 good, from the next goal, a shot within 4 s and who has the puck in 2 s."""
    side = lambda slot: (slot >= 0).float() - 2 * (slot >= 5).float()
    goal = b.goal * .5 ** (b.goal_in / 5)
    went = goal + .4 * side(b.shot) * (b.shot_in < 4) + .2 * side(b.later)
    goal, went = (torch.stack((a, -a), 2).transpose(0, 1).reshape(a.shape[1], -1) for a in (goal, went))
    return goal, torch.where(went > .3, 3, torch.where(went < -.3, 1, 2))


def unpack(b, flip=None):
    """A batch of corpus.py as what the network reads. flip: 2n switches, left and right swapped."""
    obs, c, before = team(b.look()), team(b.controls), b.before.reshape(-1, 4, 8)
    if flip is not None:
        o, k = net.mirror(torch.ones_like(obs[0, 0, 0]), torch.ones_like(c[0, 0, 0]))
        pick = flip[:, None, None]
        obs, c, before = obs * torch.where(pick, o, 1.), c * torch.where(pick, k, 1.), before * torch.where(pick, k, 1.)
    roles = b.roles[:, 0][:, list(SKATERS)].reshape(-1, 4)
    tokens = net.encode(c)
    out = SimpleNamespace(obs=obs, roles=roles, controls=c, tokens=tokens, mask=team(b.mask) & (roles > 0), who=b.who.reshape(-1, 4).long(),
                          last=torch.cat((net.encode(before)[None], tokens[:-1])) + 1, ahead=None, luck=None, sure=None)
    if getattr(b, "goal", None) is not None:
        out.ahead, out.luck = after(b)
        if getattr(b, "cut", None) is not None:        # somebody was taken off the ice there, so who scores next is no lesson
            out.ahead[:, b.cut.repeat_interleave(2)] = float("nan")
    if getattr(b, "sure", None) is not None:           # false where the stick angle is only a guess
        out.sure = team(b.sure)
    return out


def near(p, angle, low):
    """How far the choices are from the true angle: a small hill of one step around it instead of one single step."""
    k = torch.arange(p.shape[-1], device=p.device) - ((angle - low) / net.STEP)[..., None]
    return -(torch.softmax(-k * k / 1.3, -1) * p).sum(-1)


def loss(brain, x, g=None, numb=0., rest=0.):
    """One lesson. Returns the loss and its parts. Half of the skaters are not told their last order.
    numb: in this part of the windows nobody of the line feels his stick on the way to the puck, see net.feeling and net.numbed.
    They are not told any last order either, as in play.
    rest: in this part of those windows the hidden blade seems to be at rest in front of him, not where it ought to be. A pose that is nearly always
    right could be copied again, and at rest there is nothing to copy: he has to find the pose from the puck. In play it is always where it ought to be."""
    steps, B = x.obs.shape[:2]
    dev = x.obs.device
    r = lambda *s: torch.rand(*s, device=dev, generator=g)
    hide = (r(1, B, 4) < .5).expand(steps, B, 4)
    dull = still = None
    if numb:
        line = (r(1, B, 1) < numb).expand(steps, B, 4)
        dull, hide = line & ~net.feeling(x.obs[..., 40] > 0)[0], hide | line
        still = r(B) < rest if rest else None
    who = torch.where(r(B, 4) < .15, 0, x.who)
    style = who.expand(steps, B, 4)
    if getattr(x, "luck", None) is not None:
        style = style + net.LUCK * (x.luck * (r(B) < .5))[..., None]
    last = x.last.clone()
    last[0] *= (r(B, 4, 1) > .1)
    z, _ = brain(x.obs, x.roles, brain.start(B, dev), last, None, style, hide, dull, still)
    apart = getattr(x, "feet", None) is not None    # the word for the feet is another one than that for the stick, see learned() in swing.py
    m = x.mask | x.feet if apart else x.mask
    tables = brain.scores(z[m], x.tokens[m])        # the stick is chosen for the feet that were really played
    tok, true, shut = x.tokens[m], x.controls[m], hide[m]
    walk = x.walk[m][:, None] if apart else tok[:, :1]
    new = walk[:, 0] != x.last[m][:, 0] - 1
    feet = 1 + 4. * (new & shut)
    stick = .3 + 1.7 * torch.exp(-x.obs[m][:, 29] / 1.5)
    if x.sure is not None:
        stick = stick * x.sure[m]
    if getattr(x, "heavy", None) is not None:       # the words of a whole swing, see swing.py
        stick, feet = stick * x.heavy[m], feet * x.heavy[m]
    if apart:
        stick, feet = stick * x.mask[m], feet * x.feet[m]
    mean = lambda a, w: (a * w).sum() / w.sum().clamp(min=1)
    parts = dict(feet=mean(-tables[0].gather(1, walk)[:, 0], feet), yaw=mean(near(tables[1], true[:, 7], -92.5), stick),
                 pitch=mean(near(tables[2], true[:, 6], -25), stick), roll=mean(-tables[3].gather(1, tok[:, 3:])[:, 0], stick))
    total = parts["feet"] + .5 * (parts["yaw"] + parts["pitch"] + parts["roll"])
    if x.ahead is not None:
        want = x.ahead[..., None].expand(-1, -1, 4)[m]
        parts["good"] = mean((brain.value(z[m]) - want.nan_to_num()) ** 2, ~want.isnan())
        total = total + parts["good"]
    return total, {k: v.detach() for k, v in parts.items()}


@torch.no_grad()
def check(brain, batches, amp, by=False):
    """The same moments every time. Three columns: the brain knows its last order, it does not, and on the way to the puck it does not even feel its stick."""
    out = {}
    for name, hidden, numb in ("known", False, False), ("hidden", True, False), ("numb", True, True):
        sums = {}
        for b in batches:
            x = unpack(b)
            hide = torch.full(x.mask.shape, hidden, device=x.mask.device)
            with amp():
                z, _ = brain(x.obs, x.roles, brain.start(x.obs.shape[1], x.obs.device), x.last, None, x.who.expand(len(x.obs), -1, 4), hide, ~net.feeling(x.obs[..., 40] > 0)[0] if numb else None)
                m = x.mask
                tables = brain.scores(z[m], x.tokens[m])
            tok, true, new = x.tokens[m], x.controls[m], x.tokens[m][:, 0] != x.last[m][:, 0] - 1
            rows = {k: -p.gather(1, tok[:, j:j + 1])[:, 0] for j, (k, p) in enumerate(zip(net.HEADS, tables))}
            right = (tables[0].argmax(1) == tok[:, 0]).float()
            step = torch.arange(net.SIZES[1], device=tok.device)
            c = tables[1].argmax(1, keepdim=True)
            q = tables[1].exp() * ((step - c).abs() <= 3)
            off = ((q * step).sum(1) / q.sum(1) * net.STEP - 92.5 - true[:, 7]).abs()
            close = (x.obs[m][:, 29] < 1.5) & (True if x.sure is None else x.sure[m])
            put = lambda k, v, w: sums.__setitem__(k, sums.get(k, 0) + torch.stack((v[w].sum(), w.sum())).double())
            every = torch.ones_like(new)
            for k, v in rows.items():
                put(k, v, every)
            put("right", right, every), put("change", right, new), put("off", off, close)
            put("odds", tables[0].gather(1, tok[:, :1]).exp()[:, 0], new)
            if x.ahead is not None:
                v, a = brain.value(z)[m], x.ahead[..., None].expand(-1, -1, 4)[m]
                fair, a = ~a.isnan(), a.nan_to_num()
                put("blind", a * a, fair), put("miss", (v - a) ** 2, fair)
            if by:
                for w in x.who[None].expand(len(x.obs), -1, 4)[m].unique().tolist():
                    mine = x.who[None].expand(len(x.obs), -1, 4)[m] == w
                    put(f"feet of {w}", rows["feet"], mine), put(f"yaw of {w}", rows["yaw"], mine), put(f"change of {w}", right, new & mine)
        out[name] = {k: round(float(a / n.clamp(min=1)), 4) for k, (a, n) in sums.items()}
    return out


@torch.no_grad()
def repeat(batches):
    """What a skater would get who only repeats his last order."""
    right, off, n, k = 0, 0, 0, 0
    for b in batches:
        x = unpack(b)
        m = x.mask
        right += (x.tokens[m][:, 0] == x.last[m][:, 0] - 1).float().sum()
        near_puck = x.obs[m][:, 29] < 1.5
        off += ((x.tokens[m][:, 1] - x.last[m][:, 1] + 1).abs() * net.STEP)[near_puck].sum()
        n, k = n + m.sum(), k + near_puck.sum()
    return dict(right=round(float(right / n), 4), off=round(float(off / k.clamp(min=1)), 3))


def without(obs, who):
    """The same moments with other people on the ice. A test: does the brain notice? The sensors that count people change too."""
    o = obs.clone()
    them = o[..., see.SELF:].reshape(*o.shape[:-1], see.OTHERS, see.EACH)
    blank = o.new_tensor(see.BLANK)
    if who == "rivals gone":
        them[..., 3:7, :] = blank
        o[..., 41], o[..., 42] = see.FAR, see.FAR
    elif who == "one rival left":
        them[..., 4:7, :] = blank
        o[..., 42] = them[..., 3, 8]                   # threat: his blade to the puck
    elif who == "rivals on the other side":
        them[..., 3:7, 0] *= -1
        them[..., 3:7, 4] *= -1
        them[..., 3:7, 6] *= -1
    elif who == "mates gone":
        them[..., 0:3, :] = blank
        o[..., 43] = see.FAR
    elif who == "no goalie":
        them[..., 7, :] = blank
    o[..., see.SELF:] = them.reshape(*o.shape[:-1], -1)
    return o


CROWDS = ("rivals gone", "one rival left", "rivals on the other side", "mates gone", "no goalie")


@torch.no_grad()
def notice(brain, batches, amp):
    """CLAUDE-RIVAL's question: the puck is on his stick, everything is the same, only the others change. Does he do something else?
    feet: how much of the chance moves to other keys. keys: how often the likeliest keys change. stick: degrees that the likeliest yaw moves."""
    out = {k: torch.zeros(4, dtype=torch.double) for k in CROWDS}
    for b in batches:
        x = unpack(b)
        m = x.mask & (x.obs[..., 40] > 0)
        if not m.any():
            continue
        def view(obs):
            with amp():
                z, _ = brain(obs, x.roles, brain.start(obs.shape[1], obs.device), x.last, None, x.who.expand(len(obs), -1, 4))
                return brain.scores(z[m], x.tokens[m])
        base = view(x.obs)
        for k in CROWDS:
            new = view(without(x.obs, k))
            out[k] += torch.stack(((base[0].exp() - new[0].exp()).abs().sum(1).sum() / 2, (base[0].argmax(1) != new[0].argmax(1)).float().sum(),
                                   (base[1].argmax(1) - new[1].argmax(1)).abs().float().sum() * net.STEP, m.sum().float())).double().cpu()
    return {k: dict(feet=round(float(a / n), 4), keys=round(float(b / n), 4), stick=round(float(c / n), 2), moments=int(n)) for k, (a, b, c, n) in out.items() if n > 0}


def pose(obs):
    """The pitch and yaw in degrees that hold his blade where he sees it."""
    side, front, high = obs[..., 24] + obs[..., 10] * net.OFF, obs[..., 25] - net.AHEAD, obs[..., 26]
    flat = torch.hypot(side, front)
    drop = torch.where(high < .12, (net.LENGTH ** 2 - flat ** 2).clamp(min=0).sqrt(), net.TOP - high)      # on the ice the ice holds it up
    return torch.rad2deg(torch.atan2(drop, flat)), torch.rad2deg(torch.atan2(side, front))


def held(obs, pitch, yaw):
    """The same moments, but he holds his blade where these angles put it. What follows from that changes too, nothing else does."""
    def spot(pitch, yaw):
        p, y = torch.deg2rad(pitch), torch.deg2rad(yaw)
        flat = net.LENGTH * torch.cos(p)
        return torch.stack((flat * torch.sin(y) - obs[..., 10] * net.OFF, flat * torch.cos(y) + net.AHEAD, (net.TOP - net.LENGTH * torch.sin(p)).clamp(min=net.REST[2])), -1)
    o = obs.clone()
    o[..., 24:27] += spot(pitch, yaw) - spot(*pose(obs))
    o[..., 26].clamp_(min=net.REST[2])
    o[..., 29] = (o[..., [15, 16, 18]] - o[..., 24:27]).norm(dim=-1)
    slip = torch.hypot(o[..., 3] - o[..., 19], o[..., 4] - o[..., 20])
    o[..., 40] = ((o[..., 29] < net.TOUCH) & (slip < 8) & (o[..., 18] < .5)).to(o)
    return o


@torch.no_grad()
def copies(brain, batches, amp, by=30.):
    """Does he order the pose that his stick has already? He is 1 to 4 m from a puck that nobody has, and in all moments of the window he sees his own
    blade held higher by so many degrees, or turned to one side. The part of it that comes back in the order that he gives on average:
    1 he repeats the pose, 0 he decides for himself. He does not see his last order."""
    out = dict(pitch=[0., 0], yaw=[0., 0])
    for b in batches:
        x = unpack(b)
        free = (x.obs[..., 17] > 1) & (x.obs[..., 17] < 4) & (x.obs[..., 40] == 0) & (x.obs[..., 42] > net.TOUCH) & (x.obs[..., 43] > net.TOUCH)
        m = x.mask & free & (torch.arange(len(x.obs), device=x.obs.device) > 11)[:, None, None]
        if not m.any():
            continue
        hide, feet = torch.ones_like(x.mask), None

        def order(obs):
            nonlocal feet
            with amp():
                z, _ = brain(obs, x.roles, brain.start(obs.shape[1], obs.device), x.last, None, None, hide)
                z = z[m]
                feet = brain.pick[0](z).argmax(1) if feet is None else feet
                tokens, angles = torch.zeros(len(z), 4, dtype=torch.long, device=z.device), {}
                tokens[:, 0] = feet
                for j, q, low in (1, "yaw", -92.5), (2, "pitch", -25.):
                    z = z + brain.after[j - 1](net.spell(tokens)[..., net.PART[j - 1]])
                    mean = (F.softmax(brain.pick[j](z).float(), -1) * torch.arange(net.SIZES[j], device=z.device)).sum(-1)
                    tokens[:, j], angles[q] = mean.round().long(), mean * net.STEP + low
            return angles
        pitch, yaw = pose(x.obs)
        base, away = order(x.obs), torch.where(yaw > 0, -by, by)
        for q, new in ("pitch", ((pitch - by).clamp(-25, 80), yaw)), ("yaw", (pitch, yaw + away)):
            moved = (new[0] - pitch if q == "pitch" else away)[m]
            back = order(held(x.obs, *new))[q] - base[q]
            out[q][0] += float((back * moved).sum())
            out[q][1] += float((moved * moved).sum())
    return {q: round(a / b, 3) for q, (a, b) in out.items() if b}


def pieces(brain, rate):
    """Weights shrink a little, everything else does not."""
    big = [q for q in brain.parameters() if q.dim() > 1]
    small = [q for q in brain.parameters() if q.dim() <= 1]
    cuda = next(brain.parameters()).is_cuda
    return torch.optim.AdamW([dict(params=big, weight_decay=.02), dict(params=small, weight_decay=0.)], lr=rate, betas=(.9, .98), fused=cuda or None)


def carried(opt, old, brain, new):
    """What AdamW remembers of each weight, from the state of an older network to the one of today. old: the numbers of that network, by name."""
    line = lambda d: [k for k in d if d[k].dim() > 1] + [k for k in d if d[k].dim() <= 1]          # in the order of pieces
    was, now = line(old), brain.state_dict()
    if list(old) == list(now) and all(old[k].shape == now[k].shape for k in now):
        return opt
    state = {}
    for i, k in enumerate(line(now)):
        if k in old and was.index(k) in opt["state"]:
            state[i] = {q: net.grown({k: v}, now)[k] if v.dim() else v for q, v in opt["state"][was.index(k)].items()}
    return dict(state=state, param_groups=[{**a, "params": b["params"]} for a, b in zip(opt["param_groups"], new.state_dict()["param_groups"])])


def card(device, limit, say):
    """The kind of half precision, and the limit for the memory of the card: what was asked for, but never more than what is free now."""
    torch.set_float32_matmul_precision("high")
    free, whole = (v / 2 ** 30 for v in torch.cuda.mem_get_info(device))
    if free < 3:
        raise MemoryError(f"Only {free:.1f} of {whole:.1f} GB on the card are free. Another program needs it, or use --device cpu")
    limit = min(limit, .9 * free)
    torch.cuda.set_per_process_memory_fraction(min(1., limit / whole), torch.device(device).index or 0)       # a number, not a word
    try:
        real = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        real = torch.cuda.is_bf16_supported()
    kind = torch.bfloat16 if real else torch.float16
    say(f"{torch.cuda.get_device_name(device)}, {whole:.1f} GB, {free:.1f} GB free, limit {limit:.1f} GB, {str(kind)[6:]}", flush=True)
    return kind, limit


def full(e):
    """The card is full. Not every part of PyTorch has a word of its own for that."""
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


class School:
    """The training. Everything that has to survive a stop is in self.now and in OUT/state.pt."""

    def __init__(self, folder, out, minutes, memory, device=None, windows=0, length=T, rate=6e-4, seed=0, size=None, say=print, numb=0., rest=0.):
        """size: small, middle or big, or a dict of settings for Brain. Without it: small on a processor, middle on a card. numb, rest: see loss."""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.out, self.total, self.memory, self.length, self.rate, self.say, self.numb, self.rest = Path(out), minutes * 60, memory, length, rate, say, numb, rest
        self.out.mkdir(parents=True, exist_ok=True)
        self.cuda, self.state = self.device.startswith("cuda"), self.out / "state.pt"
        self.full, self.heard, self.lots = 0, {}, 0                            # full cards in a row, and what the lessons cost since the last line
        if self.cuda:
            self.kind, self.memory = card(self.device, memory, say)
        size = size or ("middle" if self.cuda else "small")
        self.shape = net.SHAPES[size] if isinstance(size, str) else size
        try:
            old = self._begin(windows, True)
        except (torch.cuda.OutOfMemoryError, PermissionError):
            raise                                                              # nothing is wrong with the file
        except Exception as e:                                                 # half a file, or the state of another network
            if not self.state.exists() or "CUDA" in str(e):
                raise                                                          # the card is to blame and not the file
            net.swap(self.state, self.out / "state.bad.pt")
            say(f"SUMMARY state.pt cannot be used ({type(e).__name__}: {str(e)[:80]!r}). It is now state.bad.pt, and the training begins anew", flush=True)
            old = self._begin(windows, False)
        if old:
            say(f"going on from step {self.now['step']}, {self.now['spent'] / 60:.1f} minutes done", flush=True)
        seed = seed * 1_000_003 + self.now["step"]                             # other windows after a stop, not the first ones again
        torch.manual_seed(seed)
        self.book, self.exam = lessons(folder, self.device, "train", seed), lessons(folder, self.device, "check")
        if not self.now["windows"]:
            self.now["windows"] = self.now["fit"] = self.fit() if self.cuda else 8
            say(f"{self.now['windows']} windows of {length} decisions in a batch", flush=True)
        self.quiz = [self.exam.batch(24 if self.cuda else 2, length) for _ in range(8 if self.cuda else 2)]
        self.lazy = repeat(self.quiz)
        say(f"check games. Repeating the last order: feet {self.lazy['right']:.1%} right, 0% at a change, stick {self.lazy['off']:.2f} degrees off", flush=True)

    def _begin(self, windows, old):
        """A new network, or the one in state.pt. Returns whether there was one."""
        scale = getattr(torch.amp, "GradScaler", None)
        half = self.cuda and self.kind == torch.float16
        self.scaler = scale("cuda", enabled=half) if scale else torch.cuda.amp.GradScaler(enabled=half)
        torch.manual_seed(0)
        self.brain = net.Brain(**self.shape).to(self.device)
        self.opt = pieces(self.brain, self.rate)
        self.slow = copy.deepcopy(self.brain).eval().requires_grad_(False)     # the average of the last thousand steps. This is what we keep
        self.slow.gru.flatten_parameters()
        self.now = dict(step=0, spent=0., read=0, windows=windows, fit=windows, skipped=0, luck=False, done=False, log=[])
        if not (old and self.state.exists()):
            return False
        s = torch.load(self.state, map_location="cpu", weights_only=True)
        s["opt"] = carried(s["opt"], s["brain"], self.brain, self.opt)
        for k in ("brain", "slow"):
            s[k] = net.grown(s[k], self.brain.state_dict())
        for k in ("brain", "slow", "opt", "scaler"):
            getattr(self, k).load_state_dict(s[k])
        self.now |= json.loads(s["now"])
        return True

    def amp(self):
        return torch.autocast("cuda", self.kind) if self.cuda else torch.autocast("cpu", enabled=False)

    def lesson(self, n):
        """n windows. One lesson in four has windows four times as long and a quarter of them, so that an old memory is nothing new."""
        long = n >= 8 and self.now["step"] % 4 == 3
        x = unpack(self.book.batch(n // 4, 4 * self.length) if long else self.book.batch(n, self.length))
        with self.amp():
            value, parts = loss(self.brain, x, numb=self.numb, rest=self.rest)
        self.scaler.scale(value).backward()
        return parts, int(x.mask.sum())

    def fit(self):
        """Try two small batches and work out how many windows fill 85% of the limit."""
        use = []
        for n in (4, 8):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
            try:
                self.lesson(n)
            except RuntimeError as e:
                if not full(e):
                    raise
                self.say("the card is nearly full, trying with 4 windows", flush=True)
                self.opt.zero_grad(set_to_none=True)
                return 4
            self.opt.zero_grad(set_to_none=True)
            use.append(torch.cuda.max_memory_allocated(self.device) / 2 ** 30)
        each = max((use[1] - use[0]) / 4, 1e-3)
        return int(max(8, min(192, (self.memory * .85 - use[0]) / each + 4)))

    def step(self):
        """One lesson. False if the card was full or the numbers were bad, then nothing was learned."""
        now = self.now
        warm, done = min(1., (now["step"] + 1) / 400), min(1., now["spent"] / self.total)
        for group in self.opt.param_groups:
            group["lr"] = self.rate * warm * (.02 + .98 * .5 * (1 + math.cos(math.pi * done)))
        try:
            parts, count = self.lesson(now["windows"])
        except RuntimeError as e:
            if not full(e):
                raise
            parts = None
        if parts is None:
            self.opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            self.full = self.full + 1 if now["windows"] == 4 else 0
            if self.full >= 20:
                raise MemoryError("The card is full even with 4 windows. Another program needs it")
            now["windows"] = max(4, int(now["windows"] * .8))
            self.say(f"the card was full, now {now['windows']} windows", flush=True)
            return False
        self.full = 0
        self.scaler.unscale_(self.opt)
        size = torch.nn.utils.clip_grad_norm_(self.brain.parameters(), 1.)
        good, scale = self.scaler.is_enabled() or bool(torch.isfinite(size)), self.scaler.get_scale()
        if good:
            self.scaler.step(self.opt)
        self.scaler.update()
        good &= self.scaler.get_scale() >= scale       # the scale fell: the numbers were too big for half precision, and the step was left out
        self.opt.zero_grad(set_to_none=True)
        if not good:
            now["skipped"] += 1
            if now["skipped"] > 200:
                raise FloatingPointError("The numbers of the training exploded 200 times")
            return False
        now["step"] += 1
        now["read"] += count
        if now["step"] % 500 == 0 and now["windows"] < now["fit"]:             # maybe the other program is gone
            now["windows"] = min(now["fit"], int(now["windows"] * 1.25) + 1)
        now["luck"] |= "good" in parts                  # the lessons say what came after, so the mark for a good end means something
        w = min(.999, (1 + now["step"]) / (10 + now["step"]))
        with torch.no_grad():
            torch._foreach_lerp_(list(self.slow.parameters()), list(self.brain.parameters()), 1 - w)
        if not self.cuda or now["step"] % 10 == 0:
            for q, v in parts.items():
                self.heard[q] = self.heard.get(q, 0) + float(v)
            self.lots += 1
        return True

    def line(self, fast):
        """One line about the check games."""
        now, r = self.now, check(self.slow, self.quiz, self.amp)
        k, h, d = r["known"], r["hidden"], r["numb"]
        gb = torch.cuda.max_memory_allocated(self.device) / 2 ** 30 if self.cuda else 0
        t = {q: v / max(1, self.lots) for q, v in self.heard.items()}
        self.say(f"min {now['spent'] / 60:5.1f} step {now['step']:6d} | learn " + " ".join(f"{q} {t[q]:.3f}" for q in t)
                 + " | check, last order known/hidden/and no feeling of the stick " + " ".join(f"{q} {k[q]:.3f}/{h[q]:.3f}/{d[q]:.3f}" for q in net.HEADS)
                 + f" | right at a change {k['change']:.0%}/{h['change']:.0%}/{d['change']:.0%} stick off {k['off']:.1f}/{h['off']:.1f}/{d['off']:.1f}"
                 + (f" | good moment {1 - h['miss'] / max(h['blind'], 1e-6):.2f}" if "miss" in h else "") + f" | {fast:,.0f} decisions/s {gb:.1f} GB", flush=True)
        now["log"].append(dict(step=now["step"], minutes=round(now["spent"] / 60, 2), fast=round(fast), known=k, hidden=h, numb=d, learn={q: round(v, 4) for q, v in t.items()}))

    def run(self, stop=None, pause=None):
        """stop: end after so many steps of this call, as if somebody pulled the plug. pause: the same after so many minutes."""
        now = self.now
        clock, base, first = time.perf_counter(), now["spent"], now["step"]
        said, saved, self.heard, self.lots, mark = base, base, {}, 0, (clock, now["read"])
        while now["spent"] < self.total and (stop is None or now["step"] - first < stop) and (pause is None or now["spent"] - base < 60 * pause):
            self.step()
            old, clock = clock, time.perf_counter()
            now["spent"] += min(60, clock - old)                # a machine that has slept has not learned
            if now["spent"] - said >= EVERY:
                self.line((now["read"] - mark[1]) / (time.perf_counter() - mark[0]))
                self.heard, self.lots, said, mark = {}, 0, now["spent"], (time.perf_counter(), now["read"])
            if now["spent"] - saved >= SAVE:
                self.keep()
                saved = now["spent"]
        now["done"] = now["spent"] >= self.total
        self.keep()

    def keep(self):
        """The state to go on from, and the newest brain, ready to play."""
        part = self.state.with_suffix(".part")
        torch.save(dict(brain=self.brain.state_dict(), slow=self.slow.state_dict(), opt=self.opt.state_dict(), scaler=self.scaler.state_dict(),
                        now=json.dumps(self.now)), part)
        net.swap(part, self.state)
        self.slow.style = 1 + net.LUCK * 3 * self.now["luck"]          # play like a person in a top game when it went well
        self.sha = net.save(self.slow, self.out / "brain.npz", step=self.now["step"], minutes=round(self.now["spent"] / 60, 1), decisions=self.now["read"])
        self.write()

    def write(self, **more):
        now = {k: v for k, v in self.now.items() if k != "log"}
        text = json.dumps(dict(format="phl.brain.learn.v1", sha256=self.sha, weights=sum(q.numel() for q in self.slow.parameters()), length=self.length,
                               repeat=self.lazy, **now, **more, log=self.now["log"]), indent=1)
        part = self.out / "learn.part"
        part.write_text(text, encoding="utf-8")
        net.swap(part, self.out / "learn.json")

    def report(self):
        """The big check at the end and the lines that can be pasted."""
        n, many = (24, 40) if self.cuda else (2, 2)
        quiz = [self.exam.batch(n, self.length) for _ in range(many)]
        r, seen, lazy, now = check(self.slow, quiz, self.amp, by=True), notice(self.slow, quiz, self.amp), repeat(quiz), self.now
        same = copies(self.slow, quiz, self.amp)
        self.write(check=r, notice=seen, lazy=lazy, copies=same)
        k, h, d = r["known"], r["hidden"], r["numb"]
        say = lambda text: self.say("SUMMARY " + text, flush=True)
        say(f"learn {now['step']:,} steps, {now['read'] / 1e6:.1f} million decisions, {now['spent'] / 60:.0f} min, skipped {now['skipped']}, brain.npz {self.sha[:16]}")
        say("check games, last order known/hidden/and no feeling of the stick: surprise " + " ".join(f"{q} {k[q]:.3f}/{h[q]:.3f}/{d[q]:.3f}" for q in net.HEADS))
        say(f"feet right {k['right']:.1%}/{h['right']:.1%}/{d['right']:.1%} (repeating {lazy['right']:.1%}), at a key change {k['change']:.1%}/{h['change']:.1%}/{d['change']:.1%} (repeating 0%)")
        say(f"stick off near the puck {k['off']:.2f}/{h['off']:.2f}/{d['off']:.2f} degrees (repeating {lazy['off']:.2f})"
            + (f", good moment explained {1 - h['miss'] / max(h['blind'], 1e-6):.1%}" if "miss" in h else ""))
        say("puck on his stick, does he notice? chance that moves to other keys: " + ", ".join(f"{q} {v['feet']:.0%}" for q, v in seen.items()))
        if same:
            say("near a loose puck his blade is shown 30 degrees off. In his order comes back: " + ", ".join(f"{q} {v:.0%}" for q, v in same.items()) + ". 100% he repeats its pose, 0% he decides himself")
        return dict(check=r, notice=seen, lazy=lazy, copies=same)


def speed(size, school, seconds=4.):
    """How many decisions of skaters this size learns from in a second on this machine, and how many it plays."""
    dev, cuda = school.device, school.cuda
    wait = torch.cuda.synchronize if cuda else lambda: None
    try:
        brain = net.Brain(**net.SHAPES[size]).to(dev)
        opt, b, rates = pieces(brain, 1e-4), Toy(None, dev).batch(48 if cuda else 4, T), []

        def learn():
            x = unpack(b)
            with school.amp():
                value, _ = loss(brain, x)
            value.backward()
            opt.step(), opt.zero_grad(set_to_none=True)
            return int(x.mask.sum())

        x, teams = unpack(b), 8192 if cuda else 64
        many = teams // len(x.roles) + 1
        obs, roles = x.obs[0].repeat(many, 1, 1)[:teams], x.roles.repeat(many, 1)[:teams]
        memory = brain.start(teams)

        def play():
            nonlocal memory
            with school.amp():
                memory = brain.act(obs, roles, memory)[4]
            return int((roles > 0).sum())

        for work in (learn, play):
            work(), work(), wait()
            begin, n = time.perf_counter(), 0
            while time.perf_counter() - begin < seconds or not n:
                n += work()
                wait()
            rates.append(n / (time.perf_counter() - begin))
        return f"{size}: {sum(q.numel() for q in brain.parameters()):,} weights, learns from {rates[0]:,.0f} and plays {rates[1]:,.0f} decisions a second"
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return f"{size}: too big for the limit of this card"


def speeds(school, limit=30.):
    """The speed of every size, the small one first. A bigger one only if the one before took less than the limit in seconds:
    the machines of GitHub are sometimes 60 times slower than usual, and a pretended card is slow anyway."""
    sizes = list(net.SHAPES) if school.cuda else ["small"]
    for k, size in enumerate(sizes):
        begin = time.perf_counter()
        school.say("SUMMARY " + speed(size, school), flush=True)
        took = time.perf_counter() - begin
        if took > limit and sizes[k + 1:]:
            return school.say(f"SUMMARY {size} took {took:.0f} s and not under {limit:.0f}. This machine is slow, so {' and '.join(sizes[k + 1:])} not measured", flush=True)


def playable(out):
    """The file on the disk gives legal orders in the hook of the game."""
    import numpy as np
    from research.teamplay import checked
    from .player import Player
    x = unpack(Toy().batch(1, 5))
    player = Player(out / "brain.npz")
    player.reset()
    roles = x.roles[0].numpy().astype("i4")
    for k in range(5):
        checked(player.step(x.obs[k, 0].numpy(), roles), roles)
    return bool(np.isfinite(player.good).all())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--lessons", default="local/lessons", help="the folder of corpus.py, or the word toy")
    p.add_argument("--out", type=Path, help="Without it local/brain, for the smoke test local/brain-smoke")
    p.add_argument("--minutes", type=float, default=60, help="in all, also over several starts")
    p.add_argument("--pause", type=float, help="end this start after so many minutes. The same command goes on later")
    p.add_argument("--memory-gb", type=float, default=6, help="limit for the memory of the graphics card")
    p.add_argument("--size", choices=sorted(net.SHAPES), help="Without it: small on a processor, middle on a card")
    p.add_argument("--windows", type=int, default=0, help="windows in a batch. 0 finds the number that fits")
    p.add_argument("--rate", type=float, default=6e-4)
    p.add_argument("--numb", type=float, default=0., help="the part of the windows in which a line does not feel its sticks on the way to the puck, 0 to 1. "
                   "Then it learns where a stick has to be, not to repeat where it is. Play it with Player(path, hide=True, numb=True)")
    p.add_argument("--rest", type=float, default=0., help="the part of those windows in which the hidden blades seem to be at rest and not where they ought to be, 0 to 1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", help="cuda or cpu. Without it: the card if there is one")
    p.add_argument("--smoke", action="store_true", help="three steps on made up lessons, then the file of a brain that knows nothing")
    a = p.parse_args(argv)
    a.out = a.out or Path("local/brain-smoke" if a.smoke else "local/brain")
    if a.smoke:
        for old in ("state.pt", "brain.npz", "learn.json"):
            (a.out / old).unlink(missing_ok=True)
        card = (a.device or "cuda" if torch.cuda.is_available() else "cpu").startswith("cuda")
        school = School("toy", a.out, 60, a.memory_gb, a.device, windows=0 if card else 4, length=T if card else 16, seed=a.seed, size=a.size or "middle", numb=.5, rest=.5)
        school.run(stop=3)
        ok = playable(a.out)
        speeds(school)
        print(f"SUMMARY smoke: {school.now['step']} steps on {school.device}, a brain that knows nothing is in brain.npz, it gives legal orders: {ok}", flush=True)
        return 0 if ok else 1
    school = None
    try:
        school = School(a.lessons, a.out, a.minutes, a.memory_gb, a.device, a.windows, rate=a.rate, seed=a.seed, size=a.size, numb=a.numb, rest=a.rest)
        school.run(pause=a.pause)
        if school.now["done"]:
            school.report()
    except KeyboardInterrupt:
        if school:
            school.keep()
        print("SUMMARY stopped by hand. The same command goes on from here", flush=True)
        return 1
    except Exception as e:                              # a night must not be lost because the last part fails: the newest brain is on the disk
        traceback.print_exc()
        print(f"SUMMARY learn ended early: {type(e).__name__}: {str(e)[:200]}", flush=True)
    if not school or not school.now["step"]:
        print("SUMMARY nothing was learned", flush=True)
        return 1
    try:
        return 0 if playable(a.out) else 1
    except (OSError, ValueError, KeyError):
        print("SUMMARY there is no brain.npz that can play", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
