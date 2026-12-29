"""Passes: found, counted and judged in one way for people's games, tapes of the game and the practice rink. NumPy.

    from research.brain import passes
    g = passes.Clip(puck, body, roles)        # one rink, thirty times a second: T, 6 and T, 10, 13 and 10, as in README.md
    rows = passes.find(g)                     # every pass that was tried, the lost ones too, and what became of it
    passes.table([rows, ...])                 # how many arrive, by length, speed and pressure. One list entry for each game or shift
    passes.mates(g)                           # at every moment: would a pass to each mate arrive, and is it better than to keep the puck?
    passes.marks(g)                           # for the lessons: T, 10 with GIVES, GETS_FREE, LOSES, OVERLOOKS or 0
    passes.exam(g)                            # for the exam, one Counter for each side: was a mate open, was he seen, did it arrive?

What counts as a pass: the puck leaves a stick with 8 m/s or more, it is not a shot at the net, and its straight way comes close to the place
where a mate will be if he keeps skating as he does now: within 1 m, and 3 m more for each second until it gets there, because he can go
and fetch it. It arrives if he is the next one to touch it. Only places and speeds are used, no touch flags, so a rink, a tape and a
recording of people are read alike.

How good is that? The house bench says when it wants to pass (examples/bench.csv). Of 125 such passes in 48 shifts this rule finds 74%. Of
94 other pucks that left a stick of the same players it calls 14% a pass. Who touched the puck next agrees with the touch flags of people's
recordings in nine of ten passes.

Only blades and goalies stop a puck in this game, it flies through legs (CLAUDE-RINK, issue 13). So a lane is as wide as the rivals' blades
leave it.
"""
from collections import Counter

import numpy as np

NET, HALF, HEIGHT, HZ = 40.25924, 1.7191, 1.6039, 30
SLOWS = .379                                        # the ice takes this share of the puck's speed in a second
NEAR, BLOW, HOLD = .8, 1.2, .7                      # a touch: the blade came this close and the puck's speed changed by so much, or the puck stays this close
PACE, MISS, REACH, LONGEST = 8., 1., 3., 105        # a pass: m/s, metres beside the mate, more metres for each second, samples until somebody has it
SHORT, LONG, USUAL = 3., 60., 14.                   # metres to a mate, and the speed of a usual pass
FAR = 99.
GIVES, GETS_FREE, LOSES, OVERLOOKS = 1, 2, 3, 4
# From people's games, in the order of asks(), hold() and stand(). A first fit on six games, the fit on all open games follows
ARRIVES = [-1.107, -0.052, 0.117, -0.018, 0.555, 1.726, -0.488, -0.212, -0.243, -0.693]      # will a pass to this mate arrive?
KEEPS = [0.056, 2.764, -0.045, 0.447]         # will no rival have the puck within a second?
SCORES = [-1.018, 0.675, 0.171, -0.346, -0.207, 0.456, 0.798, -0.355]     # a goal for us within ten seconds
CONCEDES = [-1.854, 0.734, -0.293, 0.543, 0.158, -0.939, -1.427, -0.493]  # a goal against us


class Clip:
    """One stretch of play in the shapes of the contract. fallen: T, 10 and optional."""
    def __init__(self, puck, body, roles, fallen=None):
        self.puck, self.body, self.roles = np.asarray(puck, float), np.asarray(body, float), np.asarray(roles)
        self.n, self.on, self.skater = len(self.puck), self.roles > 0, np.isin(self.roles, (1, 2))
        self.fallen = np.zeros((self.n, 10), bool) if fallen is None else np.asarray(fallen) > .5
        self.gap = np.linalg.norm(self.body[:, :, 7:10] - self.puck[:, None, :3], axis=2)
        self.gap[:, ~self.on] = FAR
        self.touch = touches(self)
        self.owner = owners(self)
        self.teams = []                             # side, our skaters, their skaters, their goalie
        for side, a in ((1, 0), (-1, 5)):
            ours, theirs = ([j for j in range(k, k + 4) if self.skater[j]] for k in (a, 5 - a))
            self.teams.append((side, ours, theirs, 9 - a if self.on[9 - a] else None))


def touches(g):
    """Who has the puck or hits it at each sample: a slot, or -1."""
    t, v, near = np.arange(g.n), g.puck[:, 3:6], g.gap.argmin(1)
    slip = np.linalg.norm(g.body[t, near, 2:4] - v[:, [0, 2]], axis=1)
    has = (g.gap[t, near] < HOLD) & (slip < 8) & (g.puck[:, 1] < .5) & ~g.fallen[t, near]
    was = np.maximum(t - 1, 0)
    change = np.linalg.norm(v[:, [0, 2]] - v[was][:, [0, 2]], axis=1) - 1.5 * SLOWS / HZ * np.linalg.norm(v[was][:, [0, 2]], axis=1)
    # a fast puck covers half a metre between two samples: how close did it and each blade come on the way?
    a, b = g.body[was][:, :, 7:10] - g.puck[was][:, None, :3], g.body[:, :, 7:10] - g.puck[:, None, :3]
    d = b - a
    part = np.clip(-(a * d).sum(2) / np.maximum((d * d).sum(2), 1e-9), 0, 1)
    came = np.linalg.norm(a + part[..., None] * d, axis=2)
    came[:, ~g.on] = FAR
    hitter = came.argmin(1)
    return np.where(has, near, np.where((change > BLOW) & (came[t, hitter] < NEAR), hitter, -1))


def owners(g):
    """Who carries the puck: he touches it again within 0.4 s and it stays within 1.5 m of his blade. A slot, or -1."""
    own = np.full(g.n, -1)
    last = -1
    for t in np.flatnonzero(g.touch >= 0):
        i = g.touch[t]
        own[t] = i
        if last >= 0 and g.touch[last] == i and t - last <= 12 and g.gap[last:t + 1, i].max() < 1.5:
            own[last:t] = i
        last = t
    return own


def view(g, side):
    """The rink as this side sees it: metres to the side, and metres out from the goal line it attacks. Puck, its speed, men, their speed, way they face, blades."""
    p, b, s = g.puck, g.body, side
    return (np.stack([p[:, 0] * s, NET - p[:, 2] * s], 1), np.stack([p[:, 3] * s, -p[:, 5] * s], 1), np.stack([b[..., 0] * s, NET - b[..., 1] * s], 2),
            np.stack([b[..., 2] * s, -b[..., 3] * s], 2), np.stack([b[..., 4] * s, -b[..., 5] * s], 2), np.stack([b[..., 7] * s, NET - b[..., 9] * s], 2))


def clear(a, b, tips, pace, speed, points=12):
    """Metres that the rivals' blades stay away from a puck on its way from a to b, if they keep their speed. The first metre and a half does not count.
    a, b: n, 2. tips, pace: n, rivals, 2. speed: n"""
    way = b - a
    far = np.maximum(np.linalg.norm(way, axis=1), 1e-6)
    part = np.linspace(np.minimum(1.5 / far, .9), 1, points)[:, :, None]
    time = part * (far / np.maximum(speed, 4))[None, :, None]
    if not tips.shape[1]:
        return np.full(len(a), FAR)
    return np.min([np.linalg.norm(tips[:, r] + pace[:, r] * time - a - part * way, axis=2).min(0) for r in range(tips.shape[1])], axis=0)


def nearest(q, tips, men):
    """Metres from the place q (n, 2) to the nearest of these players, his stick or his skates."""
    return np.minimum(np.linalg.norm(tips - q[:, None], axis=2), np.linalg.norm(men - q[:, None], axis=2)).min(1, initial=FAR)


def find(g):
    """Every pass that was tried, as a dict of arrays. x is metres to the side and out is metres from the goal line that the side attacks."""
    rows, when = [], np.flatnonzero(g.touch >= 0)
    for side, team, foes, _ in g.teams:
        if len(team) < 2:
            continue
        q, v, men, pace, _, tips = view(g, side)
        for k, t in enumerate(when):
            i, nxt = g.touch[t], int(when[k + 1]) if k + 1 < len(when) else -1
            if i not in team or nxt == t + 1 or nxt > 0 and g.touch[nxt] == i or t + 2 >= g.n or nxt < 0 and t + 20 > g.n:
                continue
            s = min(t + 2, nxt - 1) if nxt > 0 else t + 2                   # a moment later the puck is free of the stick
            u, at, speed = v[s], q[s], np.hypot(*v[s])
            if speed < PACE:
                continue
            ahead = at[1] / -u[1] if u[1] < -1 else FAR
            height = g.puck[s, 1] + g.puck[s, 4] * ahead - 4.905 * ahead ** 2
            if ahead < 2.5 and speed > 11 and at[1] < 30 and abs(at[0] + u[0] * ahead) < HALF + .8 and height < HEIGHT + .6:
                continue                                                    # a shot at the net
            time = np.arange(1, 91) / HZ
            way = at + u * ((1 - np.exp(-SLOWS * time)) / SLOWS)[:, None]
            mates = [j for j in team if j != i and not g.fallen[s, j] and SHORT < np.linalg.norm(men[t, j] - q[t]) < LONG]
            if not mates:
                continue
            miss = np.stack([np.minimum(*(np.linalg.norm(x[s, j] + pace[s, j] * time[:, None] - way, axis=1) for x in (tips, men))) for j in mates])
            when_there = miss.argmin(1)
            off = miss.min(1) / (MISS + REACH * time[when_there])
            j = off.argmin()
            if off[j] > 1:
                continue
            m, mate = when_there[j], mates[j]
            meet = way[m]
            to = int(g.touch[nxt]) if 0 < nxt <= t + LONGEST else -1
            after = g.touch[nxt:nxt + HZ][g.touch[nxt:nxt + HZ] >= 0] if to >= 0 else np.zeros(0, int)
            rows.append(dict(sample=t, side=side, giver=i, mate=mate, next=to, caught=nxt if to >= 0 else -1, arrived=to == mate, ours=to in team, kept=to in team and np.isin(after, team).mean() > .5,
                             metres=np.linalg.norm(men[t, mate] - q[t]), speed=speed, rise=g.puck[s, 4], miss=miss[j, m], lane=clear(at[None], meet[None], tips[s][None, foes], pace[s][None, foes], np.array([speed]))[0],
                             room=nearest(tips[t, mate][None], tips[t][None, foes], men[t][None, foes])[0], pressure=nearest(q[t][None], tips[t][None, foes], men[t][None, foes])[0],
                             x=q[t, 0], out=q[t, 1], mate_x=men[t, mate, 0], mate_out=men[t, mate, 1]))
    kinds = dict.fromkeys("sample side giver mate next caught".split(), int) | dict.fromkeys("arrived ours kept".split(), bool)
    kinds |= dict.fromkeys("metres speed rise miss lane room pressure x out mate_x mate_out".split(), float)
    return {k: np.array([r[k] for r in rows], kind) for k, kind in kinds.items()}


# ---------------------------------------------------------------- how many arrive

BINS = {"metres": (3, 8, 15, 35), "speed": (5, 12, 18, 60), "pressure": (0, 1.5, 3, 100), "room": (0, 1.5, 3, 100), "lane": (0, .5, 1.5, 100)}
SAYS = {"metres": "metres to the mate", "speed": "speed of the pass, m/s", "pressure": "nearest rival to the passer, m", "room": "nearest rival to the mate, m",
        "lane": "rivals' blades stay away from the way of the puck, m"}


def table(rows, draws=1000, seed=0):
    """How many passes arrive. rows: a list with what find() gave for each game or shift. The intervals draw whole games."""
    rows = [r for r in rows if len(r["sample"])]
    if not rows:
        return {}
    d = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    game = np.repeat(np.arange(len(rows)), [len(r["sample"]) for r in rows])
    pick = np.random.default_rng(seed).multinomial(len(rows), np.full(len(rows), 1 / len(rows)), draws)

    def share(k):
        if not k.any():
            return dict(passes=0)
        n, a = (np.bincount(game[k], w[k], len(rows)) for w in (np.ones(len(k)), d["arrived"] * 1.))
        many = pick @ n
        low, high = np.quantile((pick @ a)[many > 0] / many[many > 0], (.025, .975))
        return dict(passes=int(k.sum()), arrive=float(d["arrived"][k].mean()), low=float(low), high=float(high), rival_has_it=float((~d["ours"][k] & (d["next"][k] >= 0)).mean()))
    out = {"all": share(np.ones(len(game), bool))}
    for name, edges in BINS.items():
        for a, b in zip(edges, edges[1:]):
            out[f"{name} {a:g} to {b:g}"] = share((d[name] >= a) & (d[name] < b))
    return out


# ---------------------------------------------------------------- who is open, and is a pass better than to keep the puck?

def odds(x, w):
    return 1 / (1 + np.exp(-np.clip(x @ np.asarray(w), -30, 30)))


def stand(q, pace, men, tips, foes):
    """What a place is good for with the puck on a stick there. q, pace: n, 2, the place and the speed of the man. foes: who is against him"""
    far = np.hypot(q[:, 0], q[:, 1])
    sight = np.where(q[:, 1] > 0, np.arctan2(HALF - q[:, 0], q[:, 1]) + np.arctan2(HALF + q[:, 0], q[:, 1]), 0)
    back = (np.hypot(men[:, foes, 0], men[:, foes, 1]) < far[:, None]).sum(1)
    return np.stack([np.ones(len(q)), np.log(np.maximum(sight, .02)), far / 10, np.maximum(far - 20, 0) / 10, np.abs(q[:, 0]) / 10, -(q * pace).sum(1) / np.maximum(far, .3) / 10,
                     np.minimum(nearest(q, tips[:, foes], men[:, foes]), 5) / 5, back / 4], 1)


def turned(x):
    """A place as the other side sees it."""
    return np.stack([-x[..., 0], 2 * NET - x[..., 1]], -1)


def value(x):
    """Goals for us minus goals for them in the next ten seconds."""
    return odds(x, SCORES) - odds(x, CONCEDES)


def asks(q, men, pace, face, tips, foes, i, j):
    """The numbers that say whether a pass from i to j arrives, and the metres between them. Arrays n, 10, 2. i: n slots, j: one slot"""
    k = np.arange(len(q))
    way = men[:, j] - q
    far = np.maximum(np.linalg.norm(way, axis=1), .1)
    lane = clear(q, tips[:, j] + pace[:, j] * (far / USUAL)[:, None], tips[:, foes], pace[:, foes], np.full(len(q), USUAL))
    room, pressure = nearest(tips[:, j], tips[:, foes], men[:, foes]), nearest(q, tips[:, foes], men[:, foes])
    unit = way / far[:, None]
    return np.stack([np.ones(len(q)), np.log(far / 10), far / 10, np.minimum(lane, 1), np.minimum(lane, 4) / 4, np.minimum(room, 6) / 6, np.minimum(pressure, 4) / 4,
                     (face[k, i] * unit).sum(1), -(face[:, j] * unit).sum(1), np.linalg.norm(pace[:, j], axis=1) / 10], 1), far


def hold(pressure, speed):
    return np.stack([np.ones(len(pressure)), np.minimum(pressure, 5) / 5, np.exp(-pressure), speed / 10], 1)


def carries(g, step=1):
    """All moments with the puck on somebody's stick, for each side: the sample, who has it, and the rink as this side sees it."""
    for side, team, foes, _ in g.teams:
        t = np.flatnonzero(np.isin(g.owner, team))[::step]
        if len(t):
            yield (side, team, foes, t, g.owner[t], *(x[t] for x in view(g, side)))


def weigh(g, step=1):
    """Everything the choice between a pass and a carry needs, for each side: sample, who has the puck, then rows for the formulas."""
    for side, team, foes, t, i, q, v, men, pace, face, tips in carries(g, step):
        k, still = np.arange(len(t)), np.zeros((len(t), 2))
        lost = turned(men), turned(tips)
        here = stand(q, pace[k, i], men, tips, foes), stand(turned(q), still, *lost, team)
        holds = hold(nearest(q, tips[:, foes], men[:, foes]), np.linalg.norm(pace[k, i], axis=1))
        options = []
        for j in team:
            x, far = asks(q, men, pace, face, tips, foes, i, j)
            ok = (i != j) & (far > SHORT) & (far < LONG) & ~g.fallen[t, j]
            options.append((j, ok, x, stand(tips[:, j], pace[:, j], men, tips, foes), stand(turned(tips[:, j]), still, *lost, team)))
        yield side, t, i, here, holds, options


def mates(g, step=1):
    """For the man with the puck, at each moment: arrive (T, 10), the chance that a pass to this mate arrives, and gain (T, 10), what a pass to him
    is better than to keep the puck, in goals within ten seconds. 0 and -1 where nobody carries the puck or there is no such mate."""
    arrive, gain = np.zeros((g.n, 10)), np.full((g.n, 10), -1.)
    for side, t, i, here, holds, options in weigh(g, step):
        stays = odds(holds, KEEPS)
        keep = stays * value(here[0]) - (1 - stays) * value(here[1])
        for j, ok, x, there, lost in options:
            a = odds(x, ARRIVES)
            arrive[t[ok], j], gain[t[ok], j] = a[ok], (a * value(there) - (1 - a) * value(lost) - keep)[ok]
    return arrive, gain


# ---------------------------------------------------------------- marks for the lessons, counts for the exam

SURE, BETTER, HOLDS = .5, .003, 6                   # an open mate in a better place: the chance that it arrives, goals in ten seconds, and for how many samples


def chances(g, rows=None):
    """Every time a mate stood open in a better place for a fifth of a second or longer: first and last sample, who had the puck, the best mate, and
    the row of find() with the pass that he tried within a second, or -1. One carry counts again only after a second without such a mate."""
    rows = find(g) if rows is None else rows
    arrive, gain = mates(g)
    best, t = np.where(arrive > SURE, gain, -1).argmax(1), np.arange(g.n)
    good = (arrive[t, best] > SURE) & (gain[t, best] > BETTER)
    out, last = [], None
    for s in np.flatnonzero(good):
        if last and g.owner[s] == last[2] and s - last[1] <= HZ:
            last[1] = s
            last[4] += 1
        else:
            last = [s, s, g.owner[s], best[s], 1]
            out.append(last)
    found = []
    for a, b, i, j, many in out:
        if many < HOLDS:
            continue
        e = np.flatnonzero((rows["giver"] == i) & (rows["sample"] >= a) & (rows["sample"] <= b + HZ))
        found.append((int(a), int(b), int(i), int(j), int(e[0]) if len(e) else -1))
    return found


def marks(g, overlooked=True):
    """For the lessons, T, 10. GIVES: the last 0.7 s before a pass that arrived and stayed ours. GETS_FREE: his mate from a second before the pass until he
    has it. LOSES: the last 0.7 s before a pass that a rival got. OVERLOOKS: a mate is open in a better place, and he neither passes nor
    shoots nor loses the puck within a second. The first three are facts. The last one is the opinion of mates() and takes most of the time."""
    out, rows = np.zeros((g.n, 10), "i1"), find(g)
    for a, b, i, j, e in chances(g, rows) if overlooked else ():
        for s in range(a, b + 1) if e < 0 else ():
            if (g.owner[s:s + HZ] == i).all():
                out[s, i] = OVERLOOKS
    for t, i, j, caught, good, bad in zip(rows["sample"], rows["giver"], rows["mate"], rows["caught"], rows["arrived"] & rows["kept"], ~rows["ours"] & (rows["next"] >= 0)):
        if good:
            out[max(0, t - HZ):caught + 6, j] = GETS_FREE
        if good or bad:
            out[max(0, t - 20):t + 1, i] = GIVES if good else LOSES
    return out


def exam(g):
    """For each side a Counter: samples and with_puck, passes tried and arrived, and of the times a mate stood open in a better place (open): seen, he
    tried a pass within a second, and reached, it arrived. Add them up over shifts, then divide."""
    rows, out = find(g), (Counter(samples=g.n), Counter(samples=g.n))
    for c, (side, team, *_) in zip(out, g.teams):
        mine = rows["side"] == side
        c.update(with_puck=int(np.isin(g.owner, team).sum()), passes=int(mine.sum()), arrived=int(rows["arrived"][mine].sum()))
    for a, b, i, j, e in chances(g, rows):
        out[int(i > 4)].update(open=1, seen=int(e >= 0), reached=int(e >= 0 and rows["arrived"][e]))
    return out


# ---------------------------------------------------------------- the test set for a rink: every pass that was tried in the game

EARLY, AFTER = 15, 75                               # decisions before the puck leaves, and after it
PACKS = [f"stock-{k}" for k in ("1v1", "2v1", "2v2", "3v1", "3v2", "3v3", "4v1", "4v2", "4v3", "5v5")] + [f"link-{k}" for k in ("pair", "team", "lanes", "feet", "switch")]


def recorded(pack, folder, fetch=False):
    """The public shifts of one series in the shapes of the contract: leg, start, Clip, and what was ordered for all ten players."""
    from phl_brains.ctu.geometry import blade, body_axes
    from phl_brains.ctu.protocol import timing
    from research.teamplay import stock
    from research.teamplay.link import records
    kind, name = pack.split("-", 1)
    for leg, item, tape in (stock if kind == "stock" else records).shifts(name, folder / kind, fetch=fetch):
        b, n = tape["b"], len(tape["commands"])
        there, (tip, move), ends = b[..., 0:1] != 0, blade(b), np.cumsum([0] + [timing(k) for k in range(n)])
        g = Clip(tape["f"][:, 4:10], np.concatenate((b[..., [4, 6, 11, 13]], body_axes(b)[1], b[..., [17]], tip, move), -1) * there, item["roles"], b[..., 3])
        g.flag, g.hand = b[..., [19, 20, 21, 3, 36, 37, 35]] * there, b[0, :, 1]
        g.commands, g.jump = tape["commands"], ~np.stack([tape["wrists"][a:z, :, 0].any(0) for a, z in zip(ends, ends[1:])])
        yield leg, item["start"], g


def testset(folder, packs=PACKS, fetch=False):
    """Every pass that was tried in these shifts, arrived or not. P cases of T + 1 = 91 moments: puck, body, flag and roles, hand, the arrays three decisions
    before the first moment (puck3, body3, flag3), and for T decisions commands (P, T, 10, 12: the eight controls, two pads, two dashes) and jump (P, T, 10: the
    wrists go to their aim at once and do not slide). Then long, how many decisions are real, release, giver, mate, next (who touched it next, -1: nobody), arrived
    and what find() says about the pass. Every case begins at a multiple of three decisions, so the 10 ms steps fall as in the game."""
    T, out = EARLY + AFTER, []
    for pack in packs:
        for leg, start, g in recorded(pack, folder, fetch):
            rows = find(g)
            for e, t in enumerate(rows["sample"]):
                a = int(max(0, (t - EARLY) // 3 * 3))
                now, orders = np.minimum(np.arange(a, a + T + 1), g.n - 1), np.minimum(np.arange(a, a + T), len(g.commands) - 1)
                out.append(dict(pack=pack, leg=leg, start=start, first=a, long=min(T, g.n - 1 - a), release=int(t - a), roles=g.roles, hand=g.hand, puck=g.puck[now], body=g.body[now], flag=g.flag[now],
                                puck3=g.puck[max(0, a - 3)], body3=g.body[max(0, a - 3)], flag3=g.flag[max(0, a - 3)], commands=g.commands[orders], jump=g.jump[orders], **{k: v[e] for k, v in rows.items()}))
    big = "puck body flag puck3 body3 flag3 commands".split()
    return {k: np.array([r[k] for r in out], "f4" if k in big else None) for k in out[0]}


def reached(puck, body, roles, giver, release):
    """Who is the next to touch the puck after the giver let it go? A slot, or -1. For a film of a rink that began at the first moment of a case."""
    g = Clip(puck, body, roles)
    t = np.flatnonzero((g.touch >= 0) & (g.touch != giver) & (np.arange(g.n) > release - 3))
    return int(g.touch[t[0]]) if len(t) else -1


def grade(rink, cases):
    """The same passes in a rink that was made for len(cases["long"]) games: the first moment and the commands are recorded, the rest is up to the rink."""
    number = lambda x: x.detach().cpu().numpy() if hasattr(x, "detach") else np.array(x)
    seats, n = [0, 1, 2, 3, 5, 6, 7, 8], len(cases["long"])
    rink.reset(np.arange(n), {k: cases[k] if k in ("roles", "hand", "puck3", "body3", "flag3") else cases[k][:, 0] for k in ("puck", "body", "flag", "hand", "roles", "puck3", "body3", "flag3")})
    puck, body = [number(rink.puck)], [number(rink.body)]
    same = (lambda x: x) if isinstance(rink.puck, np.ndarray) else rink.puck.new_tensor            # arrays or tensors, like the rink
    for t in range(cases["commands"].shape[1]):
        u = cases["commands"][:, t]
        rink.step(u[:, seats, :8].reshape(n, 2, 4, 8), goalies=u[:, [4, 9]], jump=same(cases["jump"][:, t]) > 0)
        puck.append(number(rink.puck))
        body.append(number(rink.body))
    return compare(cases, np.stack(puck, 1), np.stack(body, 1))


def compare(cases, puck, body):
    """Game and rink side by side on the same passes. puck and body: the films of the rink, P, T + 1, ... The mate skates and holds his stick as recorded,
    he does not see that the puck comes another way in the rink. So even a good rink has fewer arrivals here. What has to be right is the
    middle of the speed (1) and of the direction (0): a rink that is wrong there teaches a wrong pass."""
    n, k = len(cases["long"]), np.arange(len(cases["long"]))
    game, rink = (np.array([reached(p[p_][:cases["long"][p_] + 1], b[p_][:cases["long"][p_] + 1], cases["roles"][p_], cases["giver"][p_], cases["release"][p_]) for p_ in range(n)]) == cases["mate"]
                  for p, b in ((cases["puck"], cases["body"]), (puck, body)))
    left = np.minimum(cases["release"] + 2, cases["long"])
    v, u = (p[k, left][:, [3, 5]].astype(float) for p in (cases["puck"], puck))
    fast, now = np.linalg.norm(v, axis=1), np.linalg.norm(u, axis=1)
    turned = np.degrees(np.arctan2(v[:, 1] * u[:, 0] - v[:, 0] * u[:, 1], (v * u).sum(1))) * cases["hand"][k, cases["giver"]]
    out = dict(passes=n, arrive_in_the_game=float(game.mean()), arrive_in_the_rink=float(rink.mean()), same_answer=float((game == rink).mean()), arrive_in_both=float((game & rink).sum() / max(game.sum(), 1)),
               speed_of_the_games=np.quantile(now / fast, (.1, .5, .9)).tolist(), degrees_to_the_side_of_his_stick=np.quantile(turned, (.1, .5, .9)).tolist(), degrees_off=float(np.median(abs(turned))))
    for wait in (0, 10, 20, 30):
        t = cases["release"] + wait
        ok = (t <= cases["long"]) & ((cases["caught"] < 0) | (cases["caught"] - cases["sample"] >= wait))
        at = np.minimum(t, cases["long"])
        if ok.any():
            out[f"after {wait / HZ:.1f} s"] = dict(passes=int(ok.sum()), puck_off=float(np.median(np.linalg.norm(cases["puck"][k, at, :3] - puck[k, at, :3], axis=1)[ok])),
                                                  blade_of_the_mate_off=float(np.median(np.linalg.norm(cases["body"][k, at, cases["mate"], 7:10] - body[k, at, cases["mate"], 7:10], axis=1)[ok])))
    for name, edges in BINS.items():
        for a, b in zip(edges, edges[1:]):
            j = (cases[name] >= a) & (cases[name] < b)
            if j.any():
                out[f"{name} {a:g} to {b:g}"] = dict(passes=int(j.sum()), game=float(game[j].mean()), rink=float(rink[j].mean()))
    return out
