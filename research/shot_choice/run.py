"""Pick one of 16 wrist choices by simulating the blade and the puck, then compare with an early look at the shot.

The early look is where the puck flies 0.03 s after the strongest push. It can still be on the blade then, so goals.py
counts what really goes in. Only NumPy. Takes about ten seconds: python -m research.shot_choice.run
Add --other to repeat other versions of the simulation on the fit games.
"""
from math import erf, pi
from pathlib import Path
import json
import sys

import numpy as np

from examples import strikes
from phl_brains import compile_brain
from phl_brains.ctu.geometry import NET
from phl_brains.sensors import FIELDS

HERE = Path(__file__).resolve().parent
DT, G = .01, 9.81
R, P, ICE = .152, .056, .020            # puck radius and half height, top of the ice under the puck
TICKS = 17                              # 0.17 s after the decision starts
SURE = .10                              # change the swing only if the estimate gains more than this
SPREAD = 4.                             # degrees of doubt on the direction of a simulated shot
# The house goes on swinging, but a brain cannot see how. Average over these: degrees of yaw (along the swing)
# and of pitch per decision, for all decisions after the one we change.
FUTURES = [(yaw, pitch) for yaw in (12, 20, 28) for pitch in (-4, 4)]
COUNT = 4, 3, 3, 4, 3, 3, 4             # physics steps per decision
LATE = 1                                # a new aim is felt this many steps later
WAY = 1                                 # -1 turns the 16 choices the wrong way round, as a control
LAST = False                            # True reads the simulated puck after the last push, not the hardest. For goals.py
# How a stick follows its aim and how a puck leaves the blade. Fitted earlier on examples/stick, never on these shots.
M = dict(
    # top hand and lean, in metres and radians
    off=.50, ahead=.30, top=1.50, long=2.50, lean=.016, bank=.0075, sway=.117, floor=.02, lift=.047,
    # the blade swings, reaches and lifts around the top hand like three damped springs
    pull=(.034, .058, .311), brake=(.12, .09, .16), carry=(.56, .65, .383),
    # where the shaft points
    lead=.21, lag=.0063, down=-32., rise=20.,
    # the blade as a flat board
    tilt=27.1, heel=-.383, toe=.329, tall=.141, thick=.0118,
    # the touch: weight of the puck against the blade, grip, softness, and how the blade springs back
    mass=.666, grip=.425, soften=.32, stiff=.099, damp=.441)
KEEP = 1 - .30*DT                       # what a free puck keeps of its speed per step


# ---------------------------------------------------------------- the stick and the puck, 100 times a second

def dot(a, b):
    return (a*b).sum(-1)


def pack(*v):
    return np.stack(np.broadcast_arrays(*v), -1)


def unit(a):
    return a/np.sqrt((a*a).sum(-1) + 1e-12)[..., None]


def to_rink(v, body, place=True):
    fx, fz = body[:, 2], body[:, 3]
    x, z = fz*v[:, 0] + fx*v[:, 2], fz*v[:, 2] - fx*v[:, 0]
    return pack(x + body[:, 0], v[:, 1], z + body[:, 1]) if place else pack(x, v[:, 1], z)


def bend(side, up, ahead, lean):
    f, r = lean[:, 0], lean[:, 1]
    ahead, up = ahead*np.cos(f) + up*np.sin(f), up*np.cos(f) - ahead*np.sin(f)
    return pack(side*np.cos(r) + up*np.sin(r), up*np.cos(r) - side*np.sin(r), ahead)


def tilt(body):
    speed = body[:, 4]*body[:, 2] + body[:, 5]*body[:, 3]
    return pack(M["lean"]*speed, M["bank"]*speed*body[:, 6])


def top_hand(lean, h):
    return bend(-M["off"]*h, M["top"] + 0*h, M["ahead"] + 0*h, lean)


def around(p, hand):
    """A place in the skater's frame as swing, reach and height around the top hand."""
    a, b = p[:, 0] - hand[:, 0], p[:, 2] - hand[:, 2]
    return pack(np.arctan2(a, b), np.sqrt(a*a + b*b + 1e-12), p[:, 1])


def back(s, hand):
    return pack(hand[:, 0] + s[:, 1]*np.sin(s[:, 0]), s[:, 2], hand[:, 2] + s[:, 1]*np.cos(s[:, 0]))


def aimed(aim, lean, h):
    pitch, yaw = np.radians(aim[:, 0]), np.radians(aim[:, 1])
    far = M["long"]*np.cos(pitch)
    p = bend(far*np.sin(yaw) - M["off"]*h, M["top"] - M["long"]*np.sin(pitch), far*np.cos(yaw) + M["ahead"], lean)
    p[:, 1] = np.maximum(p[:, 1] + M["lift"], M["floor"])
    return around(p, top_hand(lean, h))


def pose(blade, speed, aim, body):
    """Face, long axis and short axis of the blade in the rink."""
    left = np.radians(aim[:, 1]) - blade[:, 0]
    turn = blade[:, 0] + M["lead"]*np.arctan2(np.sin(left), np.cos(left)) - M["lag"]*speed[:, 0]
    dip = np.radians(M["down"] + M["rise"]*blade[:, 2])
    c, d, a, b = np.cos(dip), np.sin(dip), np.sin(turn), np.cos(turn)
    shaft, side, up = pack(c*a, d, c*b), pack(b, 0*a, -a), pack(-d*a, c, -d*b)
    roll = np.radians(12.5*aim[:, 2])[:, None]
    tall, t = up*np.cos(roll) - side*np.sin(roll), np.radians(M["tilt"])
    axes = side*np.cos(roll) + up*np.sin(roll), np.cos(t)*shaft + np.sin(t)*tall, np.cos(t)*tall - np.sin(t)*shaft
    return [to_rink(v, body, False) for v in axes]


def gap(d, F, L, W):
    """Smallest distance between the puck and the blade, and its direction. d is the puck seen from the blade."""
    zero, one = 0*d[:, 0], 0*d[:, 0] + 1
    out = d - np.clip(dot(d, L), M["heel"], M["toe"])[:, None]*L
    best, way = np.full(len(d), -np.inf), np.zeros_like(d)
    for n in (F, unit(pack(L[:, 2], zero, -L[:, 0])), unit(pack(out[:, 0], zero, out[:, 2])), pack(zero, one, zero)):
        n = n*np.where(dot(n, d) < 0, -1, 1)[:, None]
        nl = dot(n, L)
        board = np.where(nl > 0, M["toe"]*nl, M["heel"]*nl) + M["tall"]*np.abs(dot(n, W)) + M["thick"]
        g = dot(n, d) - board - R*np.sqrt(n[:, 0]**2 + n[:, 2]**2 + 1e-12) - P*np.abs(n[:, 1])
        more = g > best + 1e-6
        best, way = np.where(more, g, best), np.where(more[:, None], n, way)
    return best, way


def touch(x, v, w, blade, axes, move):
    """One step of contact. v, w are the puck's speed and turn, move is the blade's speed. Also returns the push."""
    sep, n = gap(x - blade, *axes)
    room = np.where(sep > 0, sep, M["soften"]*sep)/DT
    flat = np.sqrt(n[:, 0]**2 + n[:, 2]**2 + 1e-12)
    arm = pack(-R*n[:, 0]/flat, 0*flat, -R*n[:, 2]/flat)*np.minimum(flat, 1)[:, None]
    turning = lambda w: pack(w*arm[:, 2], 0*w, -w*arm[:, 0])
    low, m = (ICE + P - x[:, 1])/DT, M["mass"]
    kick, push = 0*v, 0*sep
    for _ in range(4):
        un = dot(v + turning(w) - move - kick, n)
        j = np.maximum(push - (un + room)/(1 + m), 0) - push
        push = push + j
        v, kick = v + j[:, None]*n, kick - m*j[:, None]*n
        v[:, 1] = np.maximum(v[:, 1], low)
    u = v + turning(w) - move - kick
    slip = u - dot(u, n)[:, None]*n
    pace = np.sqrt((slip*slip).sum(-1) + 1e-12)
    t = slip/pace[:, None]
    lever = arm[:, 2]*t[:, 0] - arm[:, 0]*t[:, 2]
    tip = R*R*t[:, 1]**2/((3*R*R + 4*P*P)/12)
    f = np.minimum(M["grip"]*push, pace/(1 + m + lever**2/(.5*R*R) + tip))
    v, kick, w = v - f[:, None]*t, kick + m*f[:, None]*t, w - f*lever/(.5*R*R)
    v[:, 1] = np.maximum(v[:, 1], low)
    return v, w, kick, push


def roll(s, aims):
    """Play all steps. Returns the step of the hardest push and the puck three steps after it, or after the last push."""
    h, body, x, v = s["h"], s["body"], s["puck"], s["puck_v"]
    lean = tilt(body)
    hand = top_hand(lean, h)
    blade = around(s["blade"], hand)
    # speed of the blade against the body that carries it, as speeds of swing, reach and height
    bx, bz = s["blade_rink"][:, 0] - body[:, 0], s["blade_rink"][:, 2] - body[:, 1]
    rel = s["blade_v"] - pack(body[:, 4] + body[:, 6]*bz, 0*h, body[:, 5] - body[:, 6]*bx)
    fx, fz, a, b = body[:, 2], body[:, 3], np.sin(blade[:, 0]), np.cos(blade[:, 0])
    side, ahead = fz*rel[:, 0] - fx*rel[:, 2], fx*rel[:, 0] + fz*rel[:, 2]
    speed = pack((side*b - ahead*a)/blade[:, 1], side*a + ahead*b, rel[:, 1])
    pull, goal, w = 0*blade, aimed(s["aim"], lean, h), 0*h
    give, giving, aim = 0*x, 0*x, s["aim"]
    pushes, xs, vs = [], [], []
    for t in range(TICKS):
        axes = pose(blade, speed, aim, body)
        now = to_rink(back(blade, hand), body) + give
        body, aim = coast(body), aims[:, t]
        lean = lean + M["sway"]*(tilt(body) - lean)
        new, hand = aimed(aim, lean, h), top_hand(lean, h)
        pull = np.multiply(M["carry"], pull) + np.multiply(M["pull"], new - blade) \
            + np.multiply(M["brake"], (new - goal)/DT - speed)
        goal, speed = new, speed + pull
        blade = blade + speed*DT
        giving = giving*(1 - M["damp"]) - M["stiff"]/DT*give
        then = to_rink(back(blade, hand), body) + give + giving*DT
        v = v*KEEP - np.array([0, G*DT*KEEP, 0])
        v, w, kick, push = touch(x, v, w, now, axes, (then - now)/DT)
        giving = giving + kick
        give, x = give + giving*DT, x + v*DT
        pushes.append(push), xs.append(x), vs.append(v)
    pushes, i = np.array(pushes), np.arange(len(h))
    k = pushes.argmax(0)
    end = np.minimum((TICKS - 1 - (pushes[::-1] > .02).argmax(0) if LAST else k) + 3, TICKS - 1)
    return np.where(pushes.max(0) > .02, k + 1, -100), np.array(xs)[end, i], np.array(vs)[end, i]


def coast(b):
    """The body keeps its speed and its turn."""
    yaw = np.arctan2(b[:, 2], b[:, 3])
    new = yaw + b[:, 6]*DT
    side, ahead = b[:, 4]*np.cos(yaw) - b[:, 5]*np.sin(yaw), b[:, 4]*np.sin(yaw) + b[:, 5]*np.cos(yaw)
    vx, vz = side*np.cos(new) + ahead*np.sin(new), ahead*np.cos(new) - side*np.sin(new)
    return pack(b[:, 0] + (b[:, 4] + vx)/2*DT, b[:, 1] + (b[:, 5] + vz)/2*DT, np.sin(new), np.cos(new), vx, vz, b[:, 6])


# ---------------------------------------------------------------- the choice, from the observation alone

def situation(obs):
    f = lambda name: obs[:, strikes.INPUT.index(name)].astype(float)
    right, ahead = f("attack_right"), f("attack_ahead")
    n = np.hypot(right, ahead)
    body = pack(f("x"), f("z"), -right/n, ahead/n, 0*n, 0*n, 0*n)
    v = to_rink(pack(f("vr"), 0*n, f("vf")), body, False)
    was, now = np.arctan2(-f("prev_attack_right"), f("prev_attack_ahead")), np.arctan2(-right, ahead)
    turn = 30*np.arctan2(np.sin(now - was), np.cos(now - was))
    # no last facing on the first decision. Then guess the turn from the keys
    keys = .72*f("base.strafe") - .23*f("vr") + .39*f("base.strafe")*f("base.pivot")
    first = np.abs(f("prev_attack_right") - right) + np.abs(f("prev_attack_ahead") - ahead) < 1e-7
    body[:, 4], body[:, 5], body[:, 6] = v[:, 0], v[:, 2], np.where(first, keys, turn)
    blade = pack(f("stick.right"), f("stick.height"), f("stick.ahead"))
    return dict(h=f("hand"), body=body, blade=blade, blade_rink=to_rink(blade, body),
                puck=to_rink(pack(f("puck.right"), f("puck.height"), f("puck.ahead")), body),
                puck_v=to_rink(pack(f("puck.vr"), f("puck.rise"), f("puck.vf")), body, False),
                blade_v=to_rink(pack(f("stick.vr"), 0*n, f("stick.vf")), body, False),
                aim=pack(f("prev_pitch"), f("prev_yaw"), f("base.roll")),
                base=pack(f("base.pitch"), f("base.yaw"), f("base.roll")))


def aims(s, arm, action, future):
    """The aim in force at each step. Arm 0 slides to the house's aim, the others hold their own at once."""
    was, base = s["aim"], s["base"]
    way = np.sign(base[:, 1] - was[:, 1])
    want = base.copy()
    if arm:
        want[:, 0], want[:, 1] = base[:, 0] + action[1], base[:, 1] + WAY*way*action[0]
    want[:, 0] = np.clip(np.clip(want[:, 0], was[:, 0] - 14, was[:, 0] + 14), -25, 80)
    want[:, 1] = np.clip(np.clip(want[:, 1], was[:, 1] - 28, was[:, 1] + 28), -92.5, 92.5)
    out, now = [was]*LATE, was
    for k, n in enumerate(COUNT):
        if k:
            want = pack(np.clip(base[:, 0] + k*future[1], -25, 80),
                        np.clip(base[:, 1] + k*way*future[0], -92.5, 92.5), base[:, 2])
        out += [want if arm and not k else now + (want - now)*i/n for i in range(1, n + 1)]
        now = want
    return np.stack(out[:TICKS], 1)


normal = np.vectorize(lambda x: .5 + .5*erf(x/2**.5))


def simulate(obs, actions):
    """Step of the touch, speed, place at the net and value of every arm (starts, futures, arms)."""
    s, out = situation(obs), []
    for future in FUTURES:
        for arm, action in enumerate(actions.astype(float)):
            tick, x, v = roll(s, aims(s, arm, action, future))
            far = NET - x[:, 2]
            t = far/np.maximum(v[:, 2], .1)
            wide, high = x[:, 0] + v[:, 0]*t, np.maximum(x[:, 1] + v[:, 1]*t - G/2*t*t, 0)
            speed = np.sqrt((v*v).sum(-1))*(tick > 0)
            doubt = np.maximum(far, 2)*np.tan(SPREAD*pi/180)
            side, up = np.hypot(.3, doubt), np.hypot(.2, doubt)
            on = (speed >= 12)*(normal((1.72 - wide)/side) - normal((-1.72 - wide)/side))*normal((1.60 - high)/up)
            out.append(np.stack([tick, speed, wide, high, on*(1.1 + .6*np.clip((speed - 18)/20, 0, 1))], -1))
    return np.stack(out, 1).reshape(len(obs), len(FUTURES), len(actions), 5)


def choose(sim, sure=SURE):
    value = sim[..., 4].mean(1)
    gain = value - value[:, :1]
    gain[:, 0] = sure
    return gain.argmax(1), value


# ---------------------------------------------------------------- the score

def outcomes(events):
    on, placed, speed = events[..., 2] > 0, events[..., 3] > 0, events[..., 5]
    # the value of a shot, as in examples/strikes.py: on target, more if fast, more if placed
    return dict(on=on*1., placed=placed*1., fast=on*(speed >= 32)*1.,
                value=on*(1 + .6*np.clip((speed - 18)/20, 0, 1)) + .25*placed)


def interval(x, game):
    """Sum over all starts, and a 95% interval from 10,000 redraws of whole games."""
    each = np.array([x[game == g].sum() for g in np.unique(game)])
    draw = each[np.random.default_rng(1).integers(len(each), size=(10000, len(each)))].sum(1)
    return [round(float(v), 1) for v in (x.sum(), *np.percentile(draw, (2.5, 97.5)))]


def judge(arm, out, game):
    """Counts, and the change against the original swing on the same starts."""
    i = np.arange(len(game))
    diff = {k: v[i, arm] - v[:, 0] for k, v in out.items()}
    return dict(changed=int((arm > 0).sum()), starts=len(game),
                counts={k: int(out[k][i, arm].sum()) for k in ("on", "placed", "fast")},
                gained=int((diff["on"] > 0).sum()), lost=int((diff["on"] < 0).sum()),
                against_original={k: interval(v, game) for k, v in diff.items()})


def folds(game, n=6):
    order = np.random.default_rng(3).permutation(np.unique(game)).tolist()
    return np.array([order.index(g) % n for g in game])


def by_fold(fold, learn):
    """Learn on five sixths of the games, choose on the rest."""
    arm = np.zeros(len(fold), int)
    for k in np.unique(fold):
        arm[fold == k] = learn(fold != k, fold == k)
    return arm


def ridge(x, y, penalty):
    return np.linalg.solve(x.T @ x + penalty*len(x)*np.eye(x.shape[1]), x.T @ y)


def tuned(obs, gain, a, b):
    """The formula of the example with a weaker penalty and a lower bar, the best of the 12 settings we tried."""
    x = strikes.features(obs)
    x = ((x - x[a].mean(0))/x[a].std(0)).clip(-3, 3)
    x = np.column_stack([np.ones(len(x)), x, x**2])
    penalty = np.diag([.001] + [100.]*(x.shape[1] - 1))
    return with_doubt(x[b] @ np.linalg.solve(x[a].T @ x[a] + penalty, x[a].T @ gain[a]), .05)


def with_doubt(gain, sure=SURE):
    gain = gain.copy()
    gain[:, 0] = sure
    return gain.argmax(1)


def neighbours(value, actions, width=1.5):
    """What an arm should be worth, judged by how the arms next to it came out in the game."""
    d = ((actions[:, None].astype(float) - actions[None])**2).sum(-1)/width**2
    w = np.exp(-d/2)*(1 - np.eye(16))
    w[0], w[:, 0] = np.exp(-d[8]/2), 0      # the original is closest to arm 8 and never helps to judge the others
    return value @ (w/w.sum(1, keepdims=True)).T


def rank(guess, real):
    """Agreement within a start: correlation after taking out the mean of each start and of each arm."""
    a, b = (v - v.mean(1, keepdims=True) for v in (guess, real))
    a, b = a - a.mean(0), b - b.mean(0)
    return round(float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())), 3)


def headroom(d, out):
    """How much there is to gain, and how much of it another start of the same shot confirms."""
    on, value, shot, lead = out["on"], out["value"], d["groups"][:, 1], d["groups"][:, 2]
    row = {(s, q): i for i, (s, q) in enumerate(zip(shot, lead))}
    pairs = np.array([(row[s, p], row[s, q]) for p, q in ((3, 5), (5, 8), (3, 8)) for s in np.unique(shot)
                      if (s, p) in row and (s, q) in row])
    gain = value[:, 1:] - value[:, :1]
    grid = np.arange(1, 16).reshape(5, 3)
    close = [*zip(grid[:-1].ravel(), grid[1:].ravel()), *zip(grid[:, :-1].ravel(), grid[:, 1:].ravel())]
    best, both = value[pairs[:, 0]].argmax(1), pairs[:, 1]
    return dict(never_on_target=int((on.sum(1) == 0).sum()), always_on_target=int((on.sum(1) == 16).sum()),
                close_arms_disagree=round(float(np.mean([(on[:, p] != on[:, q]).mean() for p, q in close])), 3),
                gain_of_an_arm_at_two_leads=dict(
                    pairs=len(pairs), correlation=round(float(np.corrcoef(*gain[pairs.T].reshape(2, -1))[0, 1]), 3),
                    best_arm_used_at_the_other_lead=int((on[both, best] - on[both, 0]).sum())))


def physics(sim, events, distance):
    """How well the simulated touch matches the game, by when the touch comes. One middle future, all arms."""
    mid, out = sim[:, 2:4].mean(1), {}
    real, hit = events[..., 7], (events[..., 7] > 0) & (sim[:, 2:4, :, 0] > 0).all(1)
    for name, m in (("steps 1 to 4", real <= 4), ("steps 5 to 8", (real > 4) & (real <= 8)), ("later", real > 8)):
        m = m & hit
        shot = m & (events[..., 1] > 0) & (mid[..., 1] >= 12)
        off = np.degrees(np.arctan2(mid[..., 2] - events[..., 8], distance[:, None]))
        out[name] = dict(swings=int(m.sum()), within_one_step=round(float((np.abs(mid[..., 0] - real)[m] <= 1).mean()), 2),
                         speed_off=round(float(np.median(np.abs(mid[..., 1] - events[..., 5])[m])), 1),
                         direction_off_deg=round(float(np.median(np.abs(off[shot]))), 1))
    return out


def by_estimate(arm, value, out):
    """Does a larger promise bring a larger gain?"""
    i, rows = np.arange(len(arm)), {}
    promise, real = (value - value[:, :1]).max(1), out["on"]
    best = (value - value[:, :1]).argmax(1)
    for low, high in ((.001, .1), (.1, .2), (.2, .4), (.4, 9)):
        m = (promise > low) & (promise <= high) & (best > 0)
        rows[f"{low} to {high}" if high < 9 else f"over {low}"] = dict(
            starts=int(m.sum()), promised=round(float(promise[m].mean()), 2), before=round(float(real[m, 0].mean()), 3),
            after=round(float(real[i, best][m].mean()), 3))
    return rows


def by_touch(sim, arm, out):
    """When does it help? By the step at which the original swing should touch the puck."""
    i, step, rows = np.arange(len(arm)), np.where(sim[:, :, 0, 0] > 0, sim[:, :, 0, 0], TICKS).mean(1), {}
    for name, low, high in (("steps 1 to 4", 0, 4), ("steps 5 to 8", 4, 8), ("later", 8, 99)):
        m = (step > low) & (step <= high)
        diff = out["on"][i, arm][m] - out["on"][m, 0]
        rows[name] = dict(starts=int(m.sum()), changed=int((arm[m] > 0).sum()), before=int(out["on"][m, 0].sum()),
                          gained=int((diff > 0).sum()), lost=int((diff < 0).sum()))
    return rows


def draft(obs):
    """The arm that swing.brain.json picks. The real interpreter runs it, one decision per start."""
    brain, col, arm = compile_brain((HERE / "swing.brain.json").read_bytes()), strikes.INPUT.index, []
    for row in obs.astype(float).tolist():
        seen = dict(zip(FIELDS, row))
        memory = [0.]*8
        for cell, name in ((0, "prev_attack_right"), (1, "prev_attack_ahead"), (3, "prev_pitch"), (4, "prev_yaw")):
            memory[cell] = row[col(name)]
        fired = brain.step(seen, memory).fired
        arm.append({1: 2, 2: 14}[fired[0]] if fired else 0)
    return np.array(arm)


def choosers(obs, events, actions, value, fold=None):
    """The swing of every chooser at every start. With folds also of those that learn, each from the other folds only."""
    gain, fixed = value - value[:, :1], lambda k: np.full(len(obs), k)
    rows = {"Original": fixed(0), "Hold the main aim": fixed(8), "Always 5 degrees less": fixed(2),
            "Simulated swing": with_doubt(gain)}
    if fold is None:
        return rows
    worth = outcomes(events)["value"]
    real = worth - worth[:, :1]
    only = np.full_like(gain, -9.)
    only[:, [2, 14]] = gain[:, [2, 14]]
    extra = np.stack([gain, *(np.broadcast_to(v, gain.shape) for v in
                              (np.arange(16) > 0, actions[:, 0], actions[:, 1], actions[:, 0]**2.))], -1)
    extra = extra/np.abs(extra).max((0, 1))

    def on_top(a, b):
        w = ridge(extra[a, 1:].reshape(-1, 5), real[a, 1:].ravel(), 1e-4)
        return with_doubt(extra[b] @ w, 0)

    return rows | {"Simulated swing, 5 degrees more or less only": with_doubt(only),
                   "The same, squeezed into a brain file": draft(obs),
                   "Simulated swing, any promise": with_doubt(gain, 0),
                   "Simulation corrected on other games": by_fold(fold, on_top),
                   "Ridge of the example, other games": by_fold(fold, lambda a, b: strikes.fit(obs[a], events[a])(obs[b])),
                   "The same formula, retuned": by_fold(fold, lambda a, b: tuned(obs, real, a, b)),
                   "Best fixed arm of other games": by_fold(fold, lambda a, b: worth[a].mean(0).argmax())}


def study(d, keep, actions, learn=True):
    d = {k: d[k][keep] for k in ("groups", "obs", "events")}
    game, obs, events = d["groups"][:, 0], d["obs"], d["events"]
    out = outcomes(events)
    sim = simulate(obs, actions)
    arm, value = choose(sim)
    rows = choosers(obs, events, actions, value, folds(game) if learn else None)
    report = dict(starts=len(obs), games=len(np.unique(game)))
    if learn:
        rows |= {"Hindsight: what the arms next to it did": neighbours(out["value"], actions).argmax(1),
                 "Hindsight: best of 16": out["value"].argmax(1)}
        report |= dict(headroom=headroom(d, out),
                       physics=physics(sim, events, obs[:, strikes.INPUT.index("goal.distance")]),
                       by_promise=by_estimate(arm, value, out), by_touch=by_touch(sim, arm, out))
    report |= dict(rank_agreement=rank(value, out["value"]),
                   level_agreement=round(float(np.corrcoef(value[:, 0], out["on"][:, 0])[0, 1]), 3),
                   policies={k: judge(v, out, game) for k, v in rows.items()},
                   arms_used=np.bincount(arm, minlength=16).tolist(),
                   by_game={f"G{g:03}": dict(starts=int((game == g).sum()), changed=int((arm[game == g] > 0).sum()),
                                             before=int(out["on"][game == g, 0].sum()),
                                             after=int(out["on"][np.flatnonzero(game == g), arm[game == g]].sum()))
                            for g in np.unique(game)})
    return report


def show(name, r):
    print(f"\n{name}: {r['starts']} starts, {r['games']} games. Rank agreement {r['rank_agreement']}")
    print(f"{'':45} changed   on placed fast   gained lost   on target against the original   fast")
    for k, p in r["policies"].items():
        c, a = p["counts"], p["against_original"]
        print(f"{k:45} {p['changed']:6} {c['on']:5} {c['placed']:5} {c['fast']:5}   {p['gained']:5} {p['lost']:4}   "
              + "   ".join("{:+4.0f} [{:+.0f}, {:+.0f}]".format(*a[m]) for m in ("on", "fast", "placed")))
    for k in ("headroom", "physics", "by_promise", "by_touch"):
        if k in r:
            print(k, json.dumps(r[k]))


OTHERS = {
    "as chosen": {}, "aim felt at once": dict(LATE=0), "aim felt two steps late": dict(LATE=2),
    "first decision of three steps": dict(COUNT=(3, 4, 3, 3, 4, 3, 3)), "2 degrees of doubt": dict(SPREAD=2.),
    "8 degrees of doubt": dict(SPREAD=8.), "the swing stops": dict(FUTURES=[(0, 0)]),
    "one future, 12 degrees": dict(FUTURES=[(12, 0)]), "one future, 20 degrees": dict(FUTURES=[(20, 0)]),
    "one future, 28 degrees": dict(FUTURES=[(28, 0)]), "heavier puck": dict(M={**M, "mass": .9}),
    "less grip": dict(M={**M, "grip": .2}), "control: choices the wrong way round": dict(WAY=-1)}


def varied(change, obs, actions):
    """Choose with one part of the simulation changed."""
    old = {k: globals()[k] for k in change}
    globals().update(change)
    arm, value = choose(simulate(obs, actions))
    globals().update(old)
    return arm, value


def others(d, keep):
    """The same choice with one part of the simulation changed. Fit games only."""
    game, out, rows = d["groups"][keep, 0], outcomes(d["events"][keep]), {}
    for name, change in OTHERS.items():
        arm, value = varied(change, d["obs"][keep], d["actions"])
        r = judge(arm, out, game)
        rows[name] = dict(rank_agreement=rank(value, out["value"]), changed=r["changed"], on=r["against_original"]["on"])
        print(f"{name:38}", rows[name], flush=True)
    return rows


def main():
    d = strikes.load()
    check = d["groups"][:, strikes.GROUP.index("check")] > 0
    report = dict(fit=study(d, ~check, d["actions"]))
    show("Fit games", report["fit"])
    if "--fit" in sys.argv:
        return
    report["check"] = study(d, check, d["actions"], learn=False)
    show("Check games", report["check"])
    old = json.loads((HERE / "results.json").read_text()) if (HERE / "results.json").exists() else {}
    report["other_versions"] = others(d, ~check) if "--other" in sys.argv else old.get("other_versions")
    (HERE / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
