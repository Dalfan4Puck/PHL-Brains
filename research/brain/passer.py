"""Pass now, to this mate? A small part beside the brain. NumPy only, it reads the four rows of senses of one side and nothing else.

    from research.brain.passer import Passer
    passer = Passer()                       # reads passer.npz next to this file
    passer.reset()                          # a new shift
    call = passer.step(obs)                 # obs 4, 152: the senses of our side, 30 times a second (research.teamplay.FEATURES)

call is None when nobody of ours has the puck or nobody is there to pass to. Otherwise a dict:

    seat      who has the puck, row 0 to 3
    chance    to begin a pass in this decision, 0 to 1. Throw a die once a decision and he passes about as often as the house player, once in
              three seconds of puck. It is 0 where the pass is worth no more than keeping the puck: Passer(least=2) asks for more, least=-99 for nothing
    mate      to whom, row 0 to 3
    point     x and z in metres where the puck should meet him. Our side always attacks +z, exactly as in obs[k, 11:13]
    speed     m/s as the puck leaves the stick
    arrive    the chance that he is the next one to touch it
    gain      what a pass to him is worth now against keeping the puck, in goals per hundred, looked at three seconds later
    all       the same five for every mate: chance, arrive, gain (4), point (4, 2), speed (4)

arrive and gain are meant for a puck that leaves as it should. The part does not know whether the stick can send it there right now. That is for
whoever makes the stroke: throw the die for chance times the share of pucks that his stroke sends the right way. "Begin" means that the puck
leaves within the next ten decisions.

Where it comes from: 6,997 passes of people (G001 to G084) and the house player's own log on tapes from the starts D03 to D05. A pass after
which things went better than usual within three seconds counted up to five times, one after which they went worse less. On games that it had
not seen (G090 to G095, D06) a pass to this mate really began within half a second 4.4 times as often as by luck, for people and for him.
many(obs, held) does the same for n moments at once: obs n, 4, 152, held n (seconds that he has had the puck).
"""
from pathlib import Path

import numpy as np

NET, HALF, FAR = 40.25924, 1.7191, 99.
SLOWS = .379                                        # the ice takes this share of the puck's speed in a second
LATE = .1                                           # a skater sees everybody else 0.1 s late, so the rivals are moved on by that
SELF, EACH = 44, 12
SHORT, LONG = 3., 45.                               # metres to a mate
PACES = np.array([9., 12., 15., 18., 22., 26.])     # speeds that it can ask for
SURE = .44                                          # it names the best of six speeds, and the best looks better than it is. So much, on 906 passes of G090 to G104
FILE = Path(__file__).with_name("passer.npz")


def scene(obs):
    """n, 4, 152 as places in the rink. Our side attacks +z. Who has the puck (-1 nobody), then puck, men, speeds, faces and blades: slots 0 to 3
    are ours, 4 to 7 the rivals. A place that nobody fills lies far away."""
    obs = np.asarray(obs, float)
    n, k = len(obs), np.arange(len(obs))
    here = np.abs(obs).sum(2) > 0
    mine = np.where(here & (obs[..., 40] > .5), obs[..., 29], FAR)
    seat = mine.argmin(1)
    has = mine[k, seat] < FAR
    front = np.stack([-obs[..., 13], obs[..., 14]], -1)
    front = front / np.maximum(np.linalg.norm(front, axis=-1, keepdims=True), 1e-4)
    right = np.stack([front[..., 1], -front[..., 0]], -1)
    out = lambda a, b, r=right, f=front: a[..., None] * r + b[..., None] * f
    at, r, f, me = obs[..., 11:13], right[k, seat], front[k, seat], obs[k, seat]
    men, pace, face, tips = (np.full((n, 8, 2), v) for v in (999., 0., 0., 999.))
    men[:, :4] = np.where(here[..., None], at, 999.)
    pace[:, :4] = np.where(here[..., None], out(obs[..., 3], obs[..., 4]), 0.)
    face[:, :4] = front
    tips[:, :4] = np.where(here[..., None], at + out(obs[..., 24], obs[..., 25]), 999.)
    them = me[:, SELF + 3 * EACH:SELF + 7 * EACH].reshape(n, 4, EACH)
    real = them[..., 2] < 100
    go = out(them[..., 4], them[..., 5], r[:, None], f[:, None])
    from_me = lambda a, b: at[k, seat][:, None] + out(them[..., a], them[..., b], r[:, None], f[:, None]) + LATE * go
    men[:, 4:] = np.where(real[..., None], from_me(0, 1), 999.)
    tips[:, 4:] = np.where(real[..., None], from_me(6, 7), 999.)
    pace[:, 4:] = np.where(real[..., None], go, 0.)
    puck = at[k, seat] + out(me[:, 15], me[:, 16], r, f)
    move = out(me[:, 19], me[:, 20], r, f)
    down = np.zeros((n, 8), bool)
    down[:, 4:] = them[..., 10] > .5
    down[:, :4] = obs[..., 9] > .5
    return np.where(has, seat, -1), puck, move, men, pace, face, tips, here, real, down


def near(q, tips, men):
    """Metres from q (.., 2) to the nearest of these players, his blade or his skates."""
    return np.minimum(np.linalg.norm(tips - q[..., None, :], axis=-1), np.linalg.norm(men - q[..., None, :], axis=-1)).min(-1)


def flight(far, speed):
    """Seconds until a puck that leaves with this speed has gone so far on the ice, and its speed then."""
    left = np.maximum(1 - far * SLOWS / speed, .05)
    return -np.log(left) / SLOWS, speed * left


def meet(puck, men, pace, tips, speed):
    """Where and when a puck that leaves now with this speed meets a mate who keeps skating. All .., 2 or .."""
    aim = .8 * tips + .2 * men
    time = 0.
    for _ in range(4):
        spot = aim + pace * np.minimum(time, 1.5)[..., None] if np.ndim(time) else aim
        time, last = flight(np.linalg.norm(spot - puck, axis=-1), speed)
    return spot, time, last


def lane(a, b, time, tips, pace, points=10):
    """Metres that the rivals' blades stay away from the puck on its way, if they keep their speed. The first metre and a half does not count.
    a, b .., 2   time ..   tips, pace .., 4, 2"""
    far = np.maximum(np.linalg.norm(b - a, axis=-1), 1e-6)
    part = np.minimum(1.5 / far, .9)[..., None] + (1 - np.minimum(1.5 / far, .9))[..., None] * np.linspace(0, 1, points)
    way = a[..., None, :] + part[..., None] * (b - a)[..., None, :]
    them = tips[..., None, :, :] + pace[..., None, :, :] * (part * time[..., None])[..., None, None]
    return np.minimum(np.linalg.norm(them - way[..., None, :], axis=-1).min(-1).min(-1), 9.)


def facts(obs, held=None):
    """What the part looks at. For n moments: seat n, about him n, A, about each mate n, 4, B, is he there n, 4, and where to and how fast for each
    of PACES. x is to the side, z toward the net that we attack."""
    seat, puck, move, men, pace, face, tips, here, real, down = scene(obs)
    n, k, i = len(seat), np.arange(len(seat)), np.maximum(seat, 0)
    me = np.asarray(obs, float)[k, i]
    held = np.zeros(n) if held is None else np.asarray(held, float)
    net = np.array([0., NET])
    dist = lambda p: np.linalg.norm(p, axis=-1)
    foes, blades, rush = men[:, 4:], tips[:, 4:], pace[:, 4:]
    v, home = pace[k, i], net - puck
    far = dist(home)
    unit = home / np.maximum(far, .1)[:, None]
    press = near(puck, blades, foes)
    gap = foes - puck[:, None]
    closing = np.where(real, -((rush - v[:, None]) * gap).sum(-1) / np.maximum(dist(gap), .3), 0.)
    first = dist(gap).argmin(1)
    ahead = near(puck + 2.5 * unit, blades, foes)
    between = (real & (dist(foes - net) < far[:, None])).sum(1)
    sight = np.where(home[:, 1] > 0, np.arctan2(HALF - puck[:, 0], home[:, 1]) + np.arctan2(HALF + puck[:, 0], home[:, 1]), 0)
    him = np.stack([far / 40, np.log(np.maximum(sight, .02)), np.abs(puck[:, 0]) / 13.5, dist(v) / 8, (v * unit).sum(1) / 8, np.minimum(press, 8) / 4, np.exp(-press),
                    closing[k, first] / 8, np.minimum(ahead, 8) / 4, between / 4, (face[k, i] * unit).sum(1), np.minimum(held, 4) / 2, np.exp(-held / .3),
                    me[:, 15] * me[:, 10], me[:, 16], me[:, 29], me[:, 23] / 5, dist(move - v) / 5, me[:, 36] / 5, here.sum(1) / 4, real.sum(1) / 4], 1)
    # every mate, for each speed of the pass
    q, him_at, go, tip = puck[:, None, None], men[:, :4, None], pace[:, :4, None], tips[:, :4, None]
    spot, time, last = meet(q, him_at, go, tip, PACES)                                     # n, 4, S
    free = lane(np.broadcast_to(q, spot.shape), spot, time, blades[:, None, None], rush[:, None, None])
    bodies = lane(np.broadcast_to(q, spot.shape), spot, time, foes[:, None, None], rush[:, None, None])
    later = time[..., None, None]
    room = np.minimum(near(spot, blades[:, None, None] + rush[:, None, None] * np.minimum(later, 1), foes[:, None, None] + rush[:, None, None] * np.minimum(later, 1)), 9.)
    way = spot - q
    long = dist(way)
    along = way / np.maximum(long, .1)[..., None]
    catch = dist(along * last[..., None] - go)
    how = np.stack([np.broadcast_to(np.log(PACES / 14), long.shape), time, last / 14, catch / 14, np.minimum(free, 1.), np.minimum(free, 4.) / 4, np.minimum(bodies, 4.) / 4, np.minimum(room, 6.) / 6], -1)
    # and what does not depend on the speed of the pass
    now = dist(men[:, :4] - puck[:, None])
    there = net - men[:, :4]
    his = np.maximum(dist(there), .1)
    to_me = (men[:, :4] - puck[:, None]) / np.maximum(now, .1)[..., None]
    f, r = face[k, i], np.stack([face[k, i, 1], -face[k, i, 0]], -1)
    goalward = (pace[:, :4] * there).sum(-1) / his
    view = np.where(there[..., 1] > 0, np.arctan2(HALF - men[:, :4, 0], there[..., 1]) + np.arctan2(HALF + men[:, :4, 0], there[..., 1]), 0)
    behind = (real[:, None] & (dist(foes - net)[:, None] < his[..., None])).sum(-1)
    crowd = np.minimum(near(tips[:, :4], blades[:, None], foes[:, None]), 9.)
    mate = np.stack([now / 20, np.log(np.maximum(now, 1.) / 12), (far[:, None] - his) / 20, his / 40, np.log(np.maximum(view, .02)), np.abs(men[:, :4, 0]) / 13.5, dist(pace[:, :4]) / 8,
                     goalward / 8, (pace[:, :4] * to_me).sum(-1) / 8, -(face[:, :4] * to_me).sum(-1), (to_me * f[:, None]).sum(-1), (to_me * r[:, None]).sum(-1) * me[:, 10:11],
                     (to_me * unit[:, None]).sum(-1), behind / 4, np.minimum(crowd, 6.) / 6, (men[:, :4, 0] * puck[:, :1] < 0) * 1.], -1)
    ok = here & (np.arange(4) != i[:, None]) & (now > SHORT) & (now < LONG) & ~down[:, :4] & (seat >= 0)[:, None]
    return seat, him, mate, how, ok, spot


# ---------------------------------------------------------------- the network, and the object for a shift

def _run(z, name, x):
    k = 0
    while f"{name}_{k}_w" in z:
        x = (np.maximum(x, 0) if k else x) @ z[f"{name}_{k}_w"].T + z[f"{name}_{k}_b"]
        k += 1
    return x


def weights(path=FILE):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].astype(float) for k in z.files}


def judge(z, him, mate, how, ok, game=1.):
    """The network on the numbers of facts(). For every mate: a pass to him begins within the next ten decisions (chance), it arrives, what it is
    worth against keeping the puck (goals per hundred), and which of PACES suits best. game: 1 our game, 0 a recording of people."""
    n, k, j = len(him), np.arange(len(him))[:, None], np.arange(4)[None]
    him, mate, how = (np.clip((x - z[f"{name}_mean"]) / z[f"{name}_size"], -4, 4) for name, x in (("him", him), ("mate", mate), ("how", how)))
    flag = np.broadcast_to(np.asarray(game, float).reshape(-1, 1), (n, 1))
    each = lambda x, *more: np.broadcast_to(x[(slice(None), *[None] * len(more))], (n, *more, x.shape[-1]))
    six = len(PACES)
    sure = _run(z, "arrive", np.concatenate([each(him, 4, six), np.broadcast_to(mate[:, :, None], (n, 4, six, mate.shape[-1])), how, each(flag, 4, six)], -1))[..., 0]
    best = sure.argmax(-1)
    top = sure[k, j, best]
    v = _run(z, "pair", np.concatenate([each(him, 4), mate, how[k, j, best], top[..., None], each(flag, 4)], -1)) * ok[..., None]
    keep = _run(z, "keep", np.concatenate([_run(z, "alone", np.concatenate([him, flag], -1)), v.max(1)], -1))
    out = _run(z, "out", v)
    score = np.concatenate([keep[:, :1], np.where(ok, out[..., 0], -30)], 1)
    score = np.exp(score - score.max(1, keepdims=True))
    soon = (score / score.sum(1, keepdims=True))[:, 1:] * ok
    return soon, np.where(ok, 1 / (1 + np.exp(SURE - top)), 0.), np.where(ok, 10 * (out[..., 1] - keep[:, 1:2]), -99.), best


def many(obs, held=None, z=None, least=0.):
    """n moments at once. seat n (-1: nobody of ours has it), and for every mate n, 4: chance to begin a pass in this decision, arrive, gain,
    speed, and point n, 4, 2. Zeros, and a gain of -99, where there is no such mate."""
    z = weights() if z is None else z
    seat, him, mate, how, ok, spot = facts(obs, held)
    soon, arrive, gain, best = judge(z, him, mate, how, ok)
    k, j = np.arange(len(seat))[:, None], np.arange(4)[None]
    return dict(seat=seat, chance=(1 - (1 - soon) ** .1) * (gain > least), arrive=arrive, gain=gain, speed=np.where(ok, PACES[best], 0.),
                point=np.where(ok[..., None], spot[k, j, best], 0.))


class Passer:
    """One side in one shift. It only remembers since when the same man has had the puck. least: chance is 0 where a pass gains no more than this."""

    def __init__(self, path=FILE, least=0.):
        self.z, self.least = weights(path), least
        self.reset()

    def reset(self):
        self.n, self.who, self.since, self.last = 0, -1, 0, -99

    def step(self, obs):
        self.n += 1
        obs = np.asarray(obs, float)
        mine = np.where(obs[:, 40] > .5, obs[:, 29], FAR)
        seat = int(mine.argmin())
        if mine[seat] >= FAR:
            return None
        if seat != self.who or self.n - self.last > 12:
            self.who, self.since = seat, self.n
        self.last = self.n
        a = many(obs[None], np.array([(self.n - self.since) / 30]), self.z, self.least)
        if not a["speed"].any():
            return None
        j = int((a["chance"][0] + 1e-6 * a["gain"][0]).argmax())
        return dict(seat=seat, mate=j, **{k: float(a[k][0, j]) for k in ("chance", "speed", "arrive", "gain")}, point=a["point"][0, j], all={k: a[k][0] for k in ("chance", "arrive", "gain", "point", "speed")})
