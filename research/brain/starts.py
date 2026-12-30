"""Situations to start from: any line-up from 1v0 to 4v4 with both goalies, cut from people's open games.

    python -m research.brain.starts --build        once, about four minutes: local/starts/moments.npz from packs 1 to 11
    python -m research.brain.starts                the table: the share of every kind, and the real moments of every line-up

    from research.brain.starts import KINDS, starts
    s = starts("4v1", 4096, seed=0)                a dict for rink.reset: puck body flag hand roles, and puck3 body3 flag3
    s = starts("2v2", 4096, seed=0, kind="rush", device="cuda")
    s = starts("1v1", 4096, seed=0, kind={"battle": 2, "loose corner": 1})
    s["kind"], s["real"], s["game"]                its main kind, whether the others were really out of the play, its game

The numbers of a line-up count skaters: red attacks +z and has the first number. Drawing 20,000 starts takes a fraction of a
second, so draw a pool once and pick rows from it. Moments are turned round and mirrored, so one moment gives four starts.

Real or cut. In a real 4v1 four are up the ice and one is back: the others are out of the play, and leaving them out changes
little. Half of the starts are such moments. The others are cut like the openings of our matches (phl_brains/ctu/openings.py):
the men nearest to the puck stay, wherever the others were.

Games. Learning: G001 to G084 and G090 to G104. Exams while we build: G085 to G089, only with split="exam". G105 to G112 are
the attack starts of an older test. They and everything after them are never read here. The 240 openings of the banks A and B
(research/more_starts) are kept for tests: the second before each of them and the 30 seconds after it are left out too.

People hardly ever get stuck with the puck, so the kinds "stuck" and "jammed" also hold moments of our own forwards, from
stuck.npz (stuck.py). Their "game" is 1001 or more. They only come when you ask for these kinds.
"""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import csv

import numpy as np

DEFAULT = Path("local/starts")
LEARN, EXAM = (*range(1, 85), *range(90, 105)), tuple(range(85, 90))
NET, HZ, AGO = 40.25924, 30, 3                  # AGO: three decisions earlier, when a skater saw the others
KINDS = ("loose open", "loose boards", "loose corner", "loose behind", "loose front",       # nobody has the puck, by place
         "rush", "breakaway", "breakout", "pressure", "carry",                              # a skater has it
         "pass", "shot", "rebound", "battle", "stuck", "goalie", "jammed")                 # stuck: at a net, jammed: at the boards
ORDER = ("stuck", "jammed", "breakaway", "rebound", "shot", "battle", "pass", "rush", "goalie", "pressure", "breakout",      # the main kind:
         "carry")                                                                           # the first that fits
RESERVED = Path(__file__).resolve().parents[1] / "more_starts" / "starts.csv"
OURS = Path(__file__).resolve().parent / "stuck.npz"
SKATERS = np.array([0, 1, 2, 3, 5, 6, 7, 8])
SCALE = {"puck": np.full(6, 500.), "body": np.array([500., 500, 500, 500, 30000, 30000, 30000, *[500] * 6])}   # whole numbers of 16 bits: 2 mm
HAVE, BRIDGE = .88, 15                          # metres from blade to puck, ticks without it between two touches of the same man
EVERY, RARE = 30, 6                             # one moment a second, and five a second of the kinds that are rare
OFTEN = 8000                                    # a kind with fewer moments than this gets more of them


# What is going on in a stretch of play

def holder(puck, body):
    """Who has the puck at every tick, or -1. He keeps it through short gaps if nobody else gets it."""
    gap = np.linalg.norm(body[:, :, 7:10] - puck[:, None, :3], axis=2)
    slip = np.hypot(*(body[:, :, 2:4] - puck[:, None, [3, 5]]).transpose(2, 0, 1))
    has = (gap < HAVE) & (slip < 8) & (puck[:, None, 1] < .5)
    who = np.where(has.any(1), np.where(has, gap, np.inf).argmin(1), -1)
    at = np.r_[0, np.flatnonzero(np.diff(who)) + 1, len(who)]
    for a, b, c in zip(at, at[1:], at[2:-1]):
        if a and who[b - 1] == -1 and who[a - 1] == who[b] and b - a <= BRIDGE:
            who[a:b] = who[b]
    return who, gap


def boards(x, z):
    """Metres from a point to the rounded boards."""
    a, b = np.abs(x) - 9, np.abs(z) - 33
    return 13.5 - np.minimum(np.maximum(a, b), 0) - np.hypot(np.maximum(a, 0), np.maximum(b, 0))


def frame(x, z):
    """Metres from a point to the nearest net, seen from above."""
    a, b = np.abs(x) - 1.72, np.abs(np.abs(z) - 40.92) - .76
    return np.minimum(np.maximum(a, b), 0) + np.hypot(np.maximum(a, 0), np.maximum(b, 0))


def lately(event, ticks):
    """True for this many ticks after an event."""
    last = np.maximum.accumulate(np.where(event, np.arange(len(event)), -10 ** 6))
    return np.arange(len(event)) - last <= ticks


def situations(puck, body):
    """For every tick: the kinds that fit (n, 17), the side that has the puck, and who of the eight skaters is in the play."""
    n = len(puck)
    who, gap = holder(puck, body)
    x, z, v = puck[:, 0], puck[:, 2], puck[:, 3:6]
    red = np.arange(10) < 5
    # the side that had it last, for one second
    last = np.maximum.accumulate(np.where(who >= 0, np.arange(n), -1))
    fresh = (last >= 0) & (np.arange(n) - last <= HZ)
    side = np.where(fresh, np.where(who[last] < 5, 1, -1), 0)
    man = np.where(who >= 0, who, 0)
    skater = (who >= 0) & (who % 5 != 4)
    mine = body[np.arange(n), man]                                  # the man with the puck
    ahead = side * z                                                # the puck, toward the net that this side attacks
    far = np.hypot(body[..., 0] - x[:, None], body[..., 1] - z[:, None])
    up, team = side[:, None] * body[..., 1], np.where(red, 1, -1)
    ours, theirs = (team == side[:, None]) & (np.arange(10) % 5 != 4), (team == -side[:, None]) & (np.arange(10) % 5 != 4)
    back = theirs & (up > ahead[:, None] - 1)                       # nearer to his net than the puck
    beside = ours & (up > ahead[:, None] - 8) & (far < 20)
    toward = side * mine[:, 3]
    rival = np.where(theirs, np.minimum(gap, far), 99).min(1)

    kind = dict.fromkeys(KINDS, np.zeros(n, bool))
    kind["pass"], kind["shot"], flying = np.zeros(n, bool), np.zeros(n, bool), who == -1
    at = np.r_[0, np.flatnonzero(np.diff(who)) + 1, n]
    for a, b in zip(at, at[1:]):
        if a and b < n and who[a] == -1 and who[a - 1] != who[b] and (who[a - 1] < 5) == (who[b] < 5) and b - a <= 60:
            kind["pass"][a:b] = np.hypot(x[b] - x[a - 1], z[b] - z[a - 1]) > 3
    with np.errstate(all="ignore"):
        there = np.abs(x + v[:, 0] * (NET - ahead) / (side * v[:, 2]))
    kind["shot"] = flying & (side * v[:, 2] > 12) & (ahead < NET) & (ahead > 10) & (there < 3)
    keeper = np.where(side > 0, 9, 4)
    near = far[np.arange(n), keeper]
    stopped = np.r_[False, kind["shot"][:-1] & ~kind["shot"][1:]] & (near < 3)
    to_net = np.hypot(x, NET - np.abs(z))
    kind["rebound"] = lately(stopped, HZ) & flying & ~kind["shot"] & (to_net < 12)
    kind["breakaway"] = skater & (ahead > 0) & (toward > 3) & ~back.any(1) & (rival > 1.5) & (to_net > 4)
    kind["rush"] = skater & (ahead > -8) & (ahead < 26) & (toward > 4.5) & back.any(1) & (beside.sum(1) >= back.sum(1))
    kind["breakout"] = (who >= 0) & (ahead < -18)
    kind["battle"] = (np.where(red, gap, 99).min(1) < 1.2) & (np.where(~red, gap, 99).min(1) < 1.2)
    kind["pressure"] = skater & (rival < 2)
    kind["carry"] = skater & ~kind["pressure"]
    kind["goalie"] = (who >= 0) & ~skater
    slow = (np.hypot(body[..., 2], body[..., 3]) < 2) & (far < 2.5) & (np.arange(10) % 5 != 4)
    kind["stuck"] = (frame(x, z) < 1.5) & (np.linalg.norm(v, axis=1) < 4) & slow.any(1)
    kind["jammed"] = (boards(x, z) < .6) & (np.linalg.norm(v, axis=1) < 3) & slow.any(1) & ~kind["stuck"]
    free = flying & ~kind["pass"] & ~kind["shot"] & ~kind["rebound"]
    front, behind = (to_net < 8) & (np.abs(z) < NET), (np.abs(z) >= NET) & (np.abs(x) < 9)
    corner = (np.abs(x) >= 9) & (np.abs(z) >= 33) & (boards(x, z) < 6)
    wall = boards(x, z) < 2
    for name, place in (("front", front), ("behind", behind), ("corner", corner), ("boards", wall), ("open", np.ones(n, bool))):
        kind[f"loose {name}"], free = free & place, free & ~place

    # In the play: near the puck in half a second, up with it when his side has it, or between the puck and his net
    soon = np.hypot(*(body[..., :2] + body[..., 2:4] / 2 - puck[:, None, [0, 2]] - v[:, None, [0, 2]] / 2).transpose(2, 0, 1)) < 14
    play = np.where((side == 0)[:, None], soon, np.where(ours, soon | ((up > ahead[:, None]) & (up > 0)), back | (soon & (far < 8))))
    return np.stack([kind[k] for k in KINDS], 1), side, play[:, SKATERS], who


def main_kind(fits):
    """One kind for every moment, so that the shares add up to one."""
    out = np.full(len(fits), KINDS.index("loose open"))
    for name in ("loose boards", "loose corner", "loose behind", "loose front", *ORDER[::-1]):
        out[fits[:, KINDS.index(name)]] = KINDS.index(name)
    return out


def jobs(g):
    """1 for forwards, 2 for defenders and 3 for goalies in every stretch. At the puck drop two skaters of a team stand 3 or 4 m
    behind the middle line and two 13 m behind it. Where that is not clear, the two who play farther up are the forwards."""
    from research.more_starts.run import lineup as drop
    out = np.full((len(g.start) - 1, 10), 2)
    out[:, [4, 9]] = 3
    for k, part in enumerate(g.stretches()):
        front, clear = drop(g.body[part.start].astype(float))
        if not (clear and g.offset[part.start] == 0):
            up = g.body[part][:, :, 1].mean(0) * np.where(np.arange(10) < 5, 1, -1)
            front = np.isin(np.arange(10), [*np.argsort(-up[:4])[:2], *(5 + np.argsort(-up[5:9])[:2])])
        out[k, front] = 1
    return out


def reserved(g):
    """The ticks around the openings that are kept for tests."""
    out = np.zeros(len(g.shift), bool)
    with RESERVED.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["game"] == g.id:
                out |= (g.shift == int(r["shift"])) & (g.offset >= int(r["offset"]) - HZ) & (g.offset <= int(r["offset"]) + 30 * HZ)
    return out


# The library

def pack(name, a):
    return np.clip(np.rint(a * SCALE[name]), -32767, 32767).astype("i2")


def build(folder=DEFAULT, games=(*LEARN, *EXAM), quiet=False):
    """One file with the moments of all games, about 120 MB. Reads each game once."""
    from research.replays import load
    keep, shares = [], np.zeros((2, len(KINDS)))
    for i in games:
        g = load(f"G{i:03d}")
        closed, job = reserved(g), jobs(g)
        for k, part in enumerate(g.stretches()):
            n = part.stop - part.start
            if n < 3 * HZ:
                continue
            puck, body, flag = g.puck[part].astype("f4"), g.body[part].astype("f4"), g.flag[part]
            fits, side, play, who = situations(puck, body)
            kind = main_kind(fits)
            shares[0] += np.bincount(kind, minlength=len(KINDS))
            shares[1] += fits.sum(0)
            t = np.arange(HZ + 4, n - HZ // 2)                      # 34 ticks of past, and never the last half second before a goal
            in_net = (np.abs(puck[t, 2]) > NET) & (np.abs(puck[t, 0]) < 1.3) & (puck[t, 1] < 1.3)
            t = t[~in_net & ~closed[part][t]]
            even = (t + 7 * k) % EVERY == 0
            rare = (t % RARE == 0) & np.isin(kind[t], [KINDS.index(k) for k in ("stuck", "jammed", "breakaway", "rebound", "battle", "rush", "loose behind")])
            t, even = t[even | rare], even[even | rare]
            if not len(t):
                continue
            past = np.stack((t, t - AGO), 1)
            keep.append(dict(puck=pack("puck", puck[past]), body=pack("body", body[past]), flag=flag[past].astype("i1"),
                             hand=np.broadcast_to(g.hand[k].astype("i1"), (len(t), 10)), jobs=np.broadcast_to(job[k].astype("i1"), (len(t), 10)),
                             fits=fits[t], kind=kind[t].astype("i1"), side=side[t].astype("i1"), play=play[t], who=who[t].astype("i1"), even=even, game=np.full(len(t), i, "i2"),
                             tick=(g.start[k] + t).astype("i4")))
        if not quiet:
            print(f"\rG{i:03d}, {sum(len(q['kind']) for q in keep)} moments", end="", flush=True)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = {k: np.concatenate([q[k] for q in keep]) for k in keep[0]}
    np.savez(folder / "moments.part.npz", shares=shares / shares[0].sum(), **out)
    (folder / "moments.part.npz").replace(folder / "moments.npz")
    if not quiet:
        print(f"\n{folder / 'moments.npz'}: {(folder / 'moments.npz').stat().st_size / 1e6:.0f} MB")


@lru_cache(maxsize=2)
def library(folder=DEFAULT):
    path = Path(folder) / "moments.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Build it once: python -m research.brain.starts --build")
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    if OURS.exists():
        with np.load(OURS, allow_pickle=False) as f:
            d.update({k: np.concatenate((d[k], f[k])) for k in f.files})
    return d


# From a moment of full lines to a start for any line-up

def lineup(name):
    """'4v1' as (4, 1). '5v5' and '-g' are the names of our matches: a goalie counts there."""
    red, blue = map(int, name.removesuffix("-g").split("v"))
    red, blue = (4, 4) if (red, blue) == (5, 5) else (red, blue)
    if not (1 <= red <= 4 and 0 <= blue <= 4):
        raise ValueError(f"No line-up {name}. Use 1v0 to 4v4")
    return red, blue


def nearest(puck, body, focus):
    """The order in which openings.py keeps skaters: small numbers first. puck n,6, body n,10,13, focus n."""
    gap = np.linalg.norm(body[:, :, 7:10] - puck[:, None, :3], axis=2)
    away = np.linalg.norm(np.stack((body[..., 0] - puck[:, None, 0], np.broadcast_to(puck[:, None, 1], gap.shape), body[..., 1] - puck[:, None, 2]), -1), axis=2)
    order = np.minimum(gap, away + .2) + .16 * away
    order[np.arange(len(puck)), focus] = -1
    order[:, [4, 9]] = np.inf
    return order


def turned(s):
    """The same moment with the sides changed: half a turn of the rink, red becomes blue."""
    swap = np.r_[5:10, 0:5]
    out = dict(s)
    for k in ("puck", "puck3"):
        out[k] = s[k] * np.array([-1, 1, -1, -1, 1, -1], "f4")
    for k in ("body", "body3"):
        out[k] = s[k][:, swap] * np.array([-1, -1, -1, -1, -1, -1, 1, -1, 1, -1, -1, 1, -1], "f4")
    for k in ("flag", "flag3", "hand", "roles"):
        out[k] = s[k][:, swap]
    return out


def mirrored(s):
    """The same moment in a mirror: left becomes right, and a right-handed skater left-handed."""
    out = dict(s)
    for k in ("puck", "puck3"):
        out[k] = s[k] * np.array([-1, 1, 1, -1, 1, 1], "f4")
    for k in ("body", "body3"):
        out[k] = s[k] * np.array([-1, 1, -1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1], "f4")
    for k in ("flag", "flag3"):
        out[k] = s[k] * np.array([1, 1, 1, 1, -1, 1, ROLL], "f4")
    out["hand"] = -s["hand"]
    return out


ROLL = -1                                       # the roll of the stick changes its sign in the mirror


def cut(s, red, blue, order):
    """Keeps so many skaters of each side, the smallest order first, in the first places of their side. The goalies stay. A team
    that plays against nobody needs none, as in our matches. In a full line the two forwards come first, as in the game."""
    n = len(s["puck"])
    if (red, blue) == (4, 4):
        order = order + 1e4 * (s["roles"] == 2)
    pick = np.zeros((n, 10), int)
    there = np.zeros(10, bool)
    for first, count in ((0, red), (5, blue)):
        pick[:, first:first + 4] = first + np.argsort(order[:, first:first + 4], axis=1, kind="stable")
        pick[:, first + 4], there[first:first + count], there[first + 4] = first + 4, True, bool(blue or first)
    out, rows = dict(s), np.arange(n)[:, None]
    for k in ("body", "body3", "flag", "flag3"):
        out[k] = s[k][rows, pick] * there[:, None]
    out["hand"], roles = s["hand"][rows, pick] * there, s["roles"][rows, pick] * there
    if (red, blue) != (4, 4):                                       # the first of a short line plays in front, as in openings.py
        roles[:, 0], roles[:, 5] = 1, blue > 0
    out["roles"] = roles
    return out


def starts(line, n, seed=0, kind=None, split="learn", real=None, mirror=True, device=None, folder=DEFAULT):
    """n starts for a line-up. See the top of this file.

    kind    None: as often as in people's play. A name out of KINDS, or a dict of names and weights
    split   "learn", or "exam" for G085 to G089, which nobody learns from
    real    None: real moments and cut ones, half and half where there are enough real ones. True or False: only these
    device  gives tensors on this device. Without it NumPy arrays
    """
    red, blue = lineup(line)
    d, rng = library(folder), np.random.default_rng(seed)
    exam = np.isin(d["game"], EXAM)
    if split not in ("learn", "exam"):
        raise ValueError("split is learn or exam")
    ok = exam == (split == "exam")
    counts = d["play"][:, :4].sum(1), d["play"][:, 4:].sum(1)       # so many are in the play
    fits, focus = d["fits"], focus_of(d)
    # 0: as it was, 1: the sides changed
    natural = np.stack((ok & (counts[0] == red) & (counts[1] == blue), ok & (counts[1] == red) & (counts[0] == blue)), 1)
    usable = np.stack((ok, ok), 1)
    if (red, blue) == (4, 4):                                       # nobody is left out
        natural = usable
    if not blue:                                                    # the only skater is the one at the puck
        usable &= np.stack((focus < 5, focus >= 5), 1)
        natural &= usable
    weights = {None: 1.} if kind is None else {kind: 1.} if isinstance(kind, str) else dict(kind)
    share = np.array(list(weights.values()), float)
    each = rng.multinomial(n, share / share.sum())
    rows, turn, true = [], [], []
    for name, m in zip(weights, each):
        if name is not None and name not in KINDS:
            raise ValueError(f"No kind {name!r}. Choose from {', '.join(KINDS)}")
        fit = d["even"] if name is None else fits[:, KINDS.index(name)]
        a, b = (np.argwhere(q & fit[:, None]) for q in (natural, usable))
        half = 0 if real is False or not len(a) else m if real else min(m // 2, 4 * len(a))     # not one moment again and again
        if real and not len(a) or not len(b):
            raise ValueError(f"No such moment for {line} {name or ''}")
        found = np.concatenate((a[rng.integers(len(a), size=half)] if half else a[:0], b[rng.integers(len(b), size=m - half)]))
        rows.append(found[:, 0])
        turn.append(found[:, 1])
        true.append(natural[found[:, 0], found[:, 1]])
    rows, turn, true = (np.concatenate(q) for q in (rows, turn, true))
    mix = rng.permutation(n)
    rows, turn, true = rows[mix], turn[mix], true[mix]
    out = states(d, rows)
    order = nearest(out["puck"], out["body"], focus[rows])
    order[:, SKATERS] += np.where(true[:, None] & ~d["play"][rows], 1000, 0)    # in a real moment those in the play stay
    out["order"] = order
    out = some(out, turned, turn == 1)
    out = some(out, mirrored, rng.random(n) < .5) if mirror else out
    out = cut(out, red, blue, out.pop("order"))
    out.update(real=true, kind=d["kind"][rows].astype(int), game=d["game"][rows].astype(int), tick=d["tick"][rows])
    if device is None:
        return out
    import torch
    return {k: torch.as_tensor(v, device=device) for k, v in out.items()}


def focus_of(d):
    """The skater at the puck: who has it, else the nearest."""
    if "focus" not in d:
        puck, body = d["puck"][:, 0] / SCALE["puck"], d["body"][:, 0] / SCALE["body"]
        near = np.linalg.norm(body[:, SKATERS, 7:10] - puck[:, None, :3], axis=2).argmin(1)
        d["focus"] = np.where((d["who"] >= 0) & (d["who"] % 5 != 4), d["who"], SKATERS[near])
    return d["focus"]


def states(d, rows):
    """The moments as the arrays of the contract, still with everybody on the ice."""
    puck, body = (np.divide(d[k][rows], SCALE[k], dtype="f4") for k in ("puck", "body"))
    flag = d["flag"][rows].astype("f4")
    return dict(puck=puck[:, 0], body=body[:, 0], flag=flag[:, 0], hand=d["hand"][rows].astype("f4"), roles=d["jobs"][rows].astype(int),
                puck3=puck[:, 1], body3=body[:, 1], flag3=flag[:, 1])


def some(s, change, rows):
    """The change for some of the rows only."""
    new = change(s)
    if "order" in s:
        new["order"] = s["order"][:, np.r_[5:10, 0:5]] if change is turned else s["order"]
    return {k: np.where(rows.reshape(-1, *[1] * (v.ndim - 1)), new[k], v).astype(v.dtype) for k, v in s.items()}


def table(folder=DEFAULT):
    d = library(folder)
    main, any_ = d["shares"]
    learn, fits = np.isin(d["game"], LEARN), d["fits"]
    exam, ours = np.isin(d["game"], EXAM), d["game"] > 1000
    print(f"{learn.sum()} moments to learn from, {exam.sum()} for exams, {ours.sum()} with a man of ours who is stuck\n\n"
          "| Kind | Share of the time | It fits | Moments |\n|---|--:|--:|--:|")
    for i in np.argsort(-main):
        print(f"| {KINDS[i]} | {main[i]:.1%} | {any_[i]:.1%} | {(fits[:, i] & ~exam).sum()} |")
    red, blue = d["play"][:, :4].sum(1), d["play"][:, 4:].sum(1)
    print("\nIn the play, one moment a second: how many of one side (rows) and of the other (columns)\n\n| | 0 | 1 | 2 | 3 | 4 |\n|---|--:|--:|--:|--:|--:|")
    for a in range(5):
        cells = [(((red == a) & (blue == b)) | ((red == b) & (blue == a)))[learn & d["even"]].sum() for b in range(5)]
        print(f"| {a} |", " | ".join(map(str, cells)), "|")


if __name__ == "__main__":
    p = ArgumentParser(description="Situations to start from")
    p.add_argument("--build", action="store_true", help="read the games once and write the library")
    p.add_argument("--folder", type=Path, default=DEFAULT)
    args = p.parse_args()
    if args.build:
        build(args.folder)
    table(args.folder)
