"""Compare the drill's practice skater with the game, then rescore the drill with a stick that fits the game.

Needs numpy and packs 1-13. Takes about seven minutes of processor time on two cores.
Run python -m research.practice_skater.run from the repository root.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from math import asin, atan2, cos, degrees, hypot, radians, sin
from pathlib import Path
import json

import numpy as np

from examples.stick import COL, load as measurements
from examples.train_pickup import build
from phl_brains import compile_brain
from phl_brains.challenge import archive, clips, motion, observe, race
from phl_brains.challenge.data import Skater
from phl_brains.challenge.motion import Skates, clamp, rotate, yaw_rate
from phl_brains.ctu.geometry import blade, rot
from phl_brains.ctu.openings import DEV, schedule
from phl_brains.ctu.protocol import Frame
from phl_brains.ctu.skater import Pair
from research.replays import games, load

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GAME = dict(np.load(ROOT / "phl_brains" / "ctu" / "reference.npz"))
ENDS = GAME["ends"].tolist()
STEPS = (3, 4, 3)                       # physics steps of 0.01 s in ticks 0, 1, 2 and so on
SKATERS = (0, 1, 2, 3, 5, 6, 7, 8)
HALVES = ((0, 2, 4), (1, 3, 5))
TICKS = 18                              # the length of a race
BLADE = ("bx", "by", "bz", "bvx", "bvy", "bvz")
STARTERS = ("Rush", "Edge", "Outlet")
ENTRIES = ("Soft Hands", "Stick Side", "Give and Go", "Quick Feet", "First Touch")
BRAINS = (*STARTERS, "Race Line", *ENTRIES)


def seen(b):
    """The blade as its owner sees it: metres right, ahead and up."""
    return *rotate(b.fx, b.fz, b.bx - b.x, b.bz - b.z), b.by


class Stick(Skates):
    """The drill's body with a stick held by the top hand, on a body that leans as it skates."""
    OFF, AHEAD, TOP, LENGTH = .50, .30, 1.50, 2.50      # top hand: metres to the off side, ahead and up
    LEAN = .016, .0075                                  # radians forward per m/s, and into a turn
    SHARE = .3, .5, .2                                  # the blade mixes the newest aim and the two before
    FLOOR = .03

    @classmethod
    def start(cls, old, now, hand):
        me = super().start(old, now, hand)
        me.past = [seen(now)]*2                         # the replays do not record aims
        return me

    def aim(self, pitch, yaw):
        b, reach = self.body, self.LENGTH*cos(radians(pitch))
        side, ahead = reach*sin(radians(yaw)) - self.hand*self.OFF, reach*cos(radians(yaw)) + self.AHEAD
        up = self.TOP - self.LENGTH*sin(radians(pitch))
        speed = rotate(b.fx, b.fz, b.vx, b.vz)[1]
        f, r = self.LEAN[0]*speed, self.LEAN[1]*speed*self.angular
        ahead, up = ahead*cos(f) + up*sin(f), up*cos(f) - ahead*sin(f)
        side, up = side*cos(r) + up*sin(r), up*cos(r) - side*sin(r)
        return side, ahead, max(self.FLOOR, up)

    def follow(self, aim, now):
        self.past = [aim, *self.past][:3]
        return [sum(w*v for w, v in zip(self.SHARE, axis)) for axis in zip(*self.past)]

    def step(self, action):
        old = self.body
        hit = super().step(action)
        b = self.body
        side, ahead, up = self.follow(self.aim(action["pitch"], action["yaw"]), seen(old))
        spot = b.x + b.fz*side + b.fx*ahead, up, b.z - b.fx*side + b.fz*ahead
        rate = [(a - p)*motion.HZ for a, p in zip(spot, (old.bx, old.by, old.bz))]
        self.body = b._replace(**dict(zip(BLADE, map(float, (*spot, *rate)))))
        return hit


class Chaser(Stick):
    """Another way to follow the aim. Each step goes a share of the way and repeats a share of the last step."""
    PULL, CARRY, FINE, LATE = .37, .35, False, 0        # fine is 100 steps a second, otherwise one a tick

    @classmethod
    def start(cls, old, now, hand):
        me = super().start(old, now, hand)
        me.clock, me.move = 0, np.subtract(seen(now), seen(old))*(motion.HZ/100 if cls.FINE else 1)
        me.past = [seen(now) + me.move*(1 - cls.CARRY)/cls.PULL]        # the aim that keeps this speed
        return me

    @classmethod
    def swing(cls, spot, move, last, aim, t):
        """One tick. The aim slides from the last one to the new one."""
        steps = STEPS[t % 3] if cls.FINE else 1
        for i in range(1, steps + 1):
            move = cls.PULL*(last + (aim - last)*(i - cls.LATE)/steps - spot) + cls.CARRY*move
            spot = spot + move
        return spot, move

    def follow(self, aim, now):
        last, self.past = np.array(self.past[0]), [aim]
        spot, self.move = self.swing(np.array(now), self.move, last, np.array(aim), self.clock)
        self.clock += 1
        return spot[0], spot[1], max(self.FLOOR, spot[2])


class Spring(Chaser):
    """The rule that fits best. The blade hangs on the aim like a damped spring."""
    PULL, CARRY, FINE = .10, .625, True


class LateSpring(Chaser):
    """The same, but the blade feels the aim one step of 0.01 s later."""
    PULL, CARRY, FINE, LATE = .175, .50, True, 1


class Lagging(Stick):
    """The blade is where it was aimed one tick ago."""
    SHARE = 0, 1, 0


class Sprinter(Stick):
    """The same with the game's sprint. It needs a quarter of the bar, burns until empty and stops in a slide."""
    def step(self, action):
        bar, was = self.body.stamina, self.body.sprint
        on = int(action["sprint"] and not action["pivot"] and bar > (0 if was else .25))
        hit = super().step({**action, "sprint": on})
        self.body = self.body._replace(sprint=on, stamina=clamp(bar + (-.714 if on else .10)/motion.HZ, 0., 1.))
        return hit


class OtherSide(Skates):
    """Today's stick, held on the correct side."""
    @classmethod
    def start(cls, old, now, hand):
        return super().start(old, now, -hand)


def rule(kind=Stick, **constants):
    return type("Rule", (kind,), constants)


FLAT = dict(LEAN=(0, 0), TOP=1.2, FLOOR=.04)            # the drill's own heights, with an upright body
FOLLOW = {"Spring": Spring, "Spring, 0.01 s later": LateSpring, "Mix of the last three aims": Stick,
          "37% of the way, 35% of the last move": Chaser, "Where it was aimed one tick ago": Lagging}


# ---------------------------------------------------------------- the recorded game

@lru_cache
def shifts():
    """Six recorded shifts as drill skaters. The controls and aim in row t were in force when row t was reached."""
    b, out = GAME["b"].astype(float), []
    tip, speed = blade(b)
    front = rot(b[..., 7:11], [0, 0, 1])[..., (0, 2)]
    front = front / np.linalg.norm(front, axis=-1, keepdims=True)
    empty = np.zeros((*b.shape[:2], 9))
    table = np.concatenate([b[..., [4, 6, 11, 13]], front, b[..., 17:18], tip, speed, empty[..., :3],
                            b[..., [19, 20, 21, 3, 36, 37, 35]], empty[..., :6]], -1)
    for a, z in zip([0, *ENDS], ENDS):
        out.append(dict(rows=[[Skater(*r) for r in tick] for tick in table[a:z].tolist()], pose=b[a:z],
                        tip=tip[a:z], aim=GAME["extra"][a:z, :, :2].astype(float), hand=b[a, :, 1].astype(int),
                        touch=GAME["extra"][a:z, :, 2] > 0, puck=GAME["f"][a:z, [4, 6]].astype(float)))
    return out


def tick(t):
    motion.HZ = 100/STEPS[t % 3]


def replay(kind, which=range(6), own=False, turn=1, yaw=1, late=0):
    """Put the practice skater into the recorded shifts, feed it the recorded controls and measure its misses.

    The stick is judged alone: the recorded body goes back in after every tick, unless own keeps the drill's.
    """
    names = "shift", "ticks", "speed", "ice", "near", "blade", "side", "along", "body", "behind", "turned", "extra"
    out = []
    for k in which:
        rows, aim, hands, touch, puck = (shifts()[k][n] for n in ("rows", "aim", "hand", "touch", "puck"))
        for t0, j in product(range(1, len(rows) - TICKS, 2), SKATERS):
            if any(rows[t][j].fallen for t in range(t0, t0 + TICKS + 1)):
                continue
            tick(t0 - 1)
            me = kind.start(rows[t0 - 1][j], rows[t0][j], hands[j])
            if isinstance(me, Stick):
                me.past = [me.aim(aim[t][j][0], yaw*aim[t][j][1]) for t in (t0 - late, max(0, t0 - 1 - late))]
                me.clock = t0
            for t in range(t0, t0 + TICKS):
                tick(t)
                now, c, (pitch, angle) = rows[t + 1][j], rows[t + 1 - late][j], aim[t + 1 - late][j]
                me.step(dict(strafe=turn*c.strafe, drive=c.drive, sprint=c.sprint, pivot=c.pivot,
                             brake=c.brake, roll=c.roll, pitch=pitch, yaw=yaw*angle))
                b, v = me.body, max(.3, hypot(now.vx, now.vz))
                if t in (t0, t0 + TICKS - 1):
                    dx, dz, ex, ez = b.bx - now.bx, b.bz - now.bz, b.x - now.x, b.z - now.z
                    turned, extra = (degrees(atan2(*rotate(p.fx, p.fz, q.fx, q.fz)))
                                     for p, q in ((rows[t0][j], now), (now, b)))
                    ice = now.by < .1
                    near = ice and hypot(puck[t + 1][0] - now.x, puck[t + 1][1] - now.z) < 3
                    near = near and not touch[max(0, t - 8):t + 2, j].any()     # untouched for ten ticks
                    out.append((k, t + 1 - t0, hypot(rows[t0][j].vx, rows[t0][j].vz), ice, near,
                                hypot(dx, dz), rotate(now.fx, now.fz, dx, dz)[0]*hands[j],
                                (dx*now.vx + dz*now.vz)/v, hypot(ex, ez), (ex*now.vx + ez*now.vz)/v,
                                turned, extra*(1 if turned > 0 else -1)))
                if not own:
                    me.angular = yaw_rate(rows[t][j], now)
                    me.body = now._replace(**{f: getattr(b, f) for f in BLADE})
    motion.HZ = 30
    return np.rec.fromrecords(out, names=names)


def measured(kind):
    """Follow the blade through 320 trials of a stick measured in the game. No constant was fitted on them."""
    table, out = measurements("free").astype(float), []
    tail, clock, steps, step = (table[:, COL[n]] for n in ("tail", "tick", "steps", "substep"))
    table = table[(tail == 0) & ((clock == 0) | (steps == step))]                           # the end of every tick
    get = lambda *names: table[:, [COL[n] for n in names]]
    front = rot(get("body_qx", "body_qy", "body_qz", "body_qw"), [0, 0, 1])[:, (0, 2)]
    front = front / np.linalg.norm(front, axis=-1, keepdims=True)
    empty = np.zeros((len(front), 6))
    state = np.concatenate([
        get("body_x", "body_z", "body_vx", "body_vz"), front, get("stamina"),
        get("blade_x", "blade_y", "blade_z", "blade_vx", "blade_vy", "blade_vz"), empty[:, :3],
        get("sprinting", "sliding", "stopping", "fallen", "strafe", "drive", "roll"), empty], 1).tolist()
    aim, hand = get("actual_pitch", "actual_yaw").tolist(), get("hand")[:, 0].astype(int)
    for k, a in enumerate(np.flatnonzero(get("tick")[:, 0] == 0)):
        rows = [Skater(*r) for r in state[a:a + 37]]
        me = kind.start(rows[0], rows[0], hand[a])
        if isinstance(me, Stick):
            me.past = [me.aim(*aim[a])]*2               # the stick was held still before the trial
        for t in range(1, 37):
            tick(t - 1)
            now, (pitch, yaw) = rows[t], aim[a + t]
            me.step(dict(strafe=now.strafe, drive=now.drive, sprint=now.sprint, pivot=now.pivot,
                         brake=now.brake, roll=now.roll, pitch=pitch, yaw=yaw))
            out.append((k, abs(yaw - aim[a + t - 1][1]) >= 5, hypot(me.body.bx - now.bx, me.body.bz - now.bz)))
            me.angular = yaw_rate(rows[t - 1], now)
            me.body = now._replace(**{f: getattr(me.body, f) for f in BLADE})
    motion.HZ = 30
    trial, fast, miss = map(np.array, zip(*out))
    return {name: dict(mean=round(float(miss[m].mean()), 3), worst_tenth=round(float(np.quantile(miss[m], .9)), 3),
                       by_trial=interval([miss[m & (trial == k)].mean() for k in np.unique(trial[m])]),
                       moments=int(m.sum()))
            for name, m in (("all", fast | True), ("fast", fast))}


def solve(pairs):
    x, y = map(np.array, zip(*pairs))
    return np.linalg.lstsq(x, y, rcond=None)[0].tolist()


def fit(which):
    """Read the stick's constants from recorded shifts by least squares."""
    hold, lean, turn, mix, rides = [], [], [], [], []
    for k in which:
        rows, pose, tip, aim, hand = (shifts()[k][n] for n in ("rows", "pose", "tip", "aim", "hand"))
        inverse = pose[..., 7:11]*[-1, -1, -1, 1]
        own, top = rot(inverse, tip - pose[..., 4:7]), rot(pose[..., 7:11], [0, 1, 0])
        moved = np.abs(np.diff(aim, axis=0)).max(-1)
        for t, j in product(range(6, len(rows)), SKATERS):
            b = rows[t][j]
            if b.fallen:
                continue
            tick(t - 1)
            p, y = np.radians(aim[t, j])
            if b.by > .1 and moved[t - 6:t, j].max() < .75:     # a raised stick held still for six ticks
                ray = cos(p)*sin(y), -sin(p), cos(p)*cos(y)
                hold += [([-hand[j], 0, 0, ray[0]], own[t, j, 0]), ([0, 1, 0, ray[1]], own[t, j, 1]),
                         ([0, 0, 1, ray[2]], own[t, j, 2])]
            right, ahead = rotate(b.fx, b.fz, top[t, j, 0], top[t, j, 2])
            speed = rotate(b.fx, b.fz, b.vx, b.vz)[1]
            lean.append(([speed], asin(ahead)))
            turn.append(([speed*yaw_rate(rows[t - 1][j], b)], asin(right)))
    off, up, front, length = solve(hold)
    grip = dict(OFF=off, TOP=up, AHEAD=front, LENGTH=length, LEAN=(*solve(lean), *solve(turn)))
    for k in which:
        rows, aim, hand = (shifts()[k][n] for n in ("rows", "aim", "hand"))
        goal, spot = np.zeros((2, len(rows), len(SKATERS), 3))
        for t, (i, j) in product(range(1, len(rows)), enumerate(SKATERS)):
            tick(t - 1)
            me = rule(**grip)(rows[t][j], yaw_rate(rows[t - 1][j], rows[t][j]), hand[j])
            goal[t, i], spot[t, i] = me.aim(*aim[t, j]), seen(rows[t][j])
        a, b, c = (goal[3 - n:len(goal) - n, :, :2].ravel() for n in range(3))
        mix += zip(np.stack([b - a, c - a], 1), spot[3:, :, :2].ravel() - a)
        rides.append((goal, spot))
    motion.HZ = 30
    one, two = solve(mix)
    return dict(grip=grip, Stick=dict(SHARE=(1 - one - two, one, two)),
                **{k.__name__: settle(k, rides) for k in (Chaser, Spring, LateSpring)})


def settle(kind, rides):
    """The pull and carry that take the blade from aim to aim through whole shifts with the least error."""
    def miss(pull, carry):
        me, out = rule(kind, PULL=pull, CARRY=carry), []
        for goal, spot in rides:
            now, move = spot[2], (spot[2] - spot[1])/(STEPS[1] if kind.FINE else 1)
            for t in range(3, len(goal)):
                now, move = me.swing(now, move, goal[t - 1], goal[t], t - 1)
                out.append((now - spot[t])[:, :2])
        return np.concatenate(out).ravel()

    c = np.array([.2, .5])
    for _ in range(12):
        m = miss(*c)
        c = c - np.linalg.lstsq(np.stack([(miss(*(c + d)) - m)/.001 for d in np.eye(2)*.001], 1), m, rcond=None)[0]
    return dict(PULL=float(c[0]), CARRY=float(c[1]))


def sprint_cost():
    """Change of the sprint bar per second while sprinting and while not."""
    rate = {0: [], 1: []}
    for s in shifts():
        for t, j in product(range(len(s["rows"]) - 1), SKATERS):
            a, b = s["rows"][t][j], s["rows"][t + 1][j]
            if .02 < b.stamina < .98 and a.sprint == b.sprint:
                rate[int(b.sprint)].append((b.stamina - a.stamina)*100/STEPS[t % 3])
    return dict(sprinting=float(np.median(rate[1])), resting=float(np.median(rate[0])),
                lowest_bar_at_a_start=min(a[j].stamina for s in shifts() for a, b in zip(s["rows"], s["rows"][1:])
                                          for j in SKATERS if b[j].sprint and not a[j].sprint))


def arrivals():
    """Run the two brains that steered the recorded forwards again. Was every aim in force a tick later?"""
    brains = [brain(n) for n in ("Edge", "Rush")]
    count = dict(aims=0, in_force=0, moved_over_1_deg=0, set_by_a_brain=0, largest_move_deg=0)
    for setup, a, z in zip(schedule(DEV), [0, *ENDS], ENDS):
        pair = Pair(setup, brains, 900)
        for t, i in enumerate(range(a, z - 1)):
            wrists = GAME["wrists"][i]
            paths = {int(j): wrists[j, :STEPS[t % 3], 1:].copy() for j in np.flatnonzero(wrists[:, 0, 0] > 0)}
            frame = Frame(*(GAME[k][i].copy() for k in ("f", "spin", "b", "extra")))
            out, paths = pair.apply(frame, GAME["commands"][i].copy(), paths, t)
            for j in range(10):
                want = paths[j][-1, 1:] if j in paths else out[j, 6:8]
                was, now = GAME["extra"][i:i + 2, j, :2]
                move = float(np.abs(now - was).max())
                count["aims"] += 1
                count["in_force"] += bool(np.abs(want - now).max() < .06)
                count["moved_over_1_deg"] += move > 1
                count["set_by_a_brain"] += bool(np.abs(out[j, 6:8] - GAME["commands"][i, j, 6:8]).max() > .06)
                count["largest_move_deg"] = max(count["largest_move_deg"], round(move, 1))
    return count


def reach(name):
    """How far a human game's raised blades are from 2.5 m, seen from the off hand and from the stick side."""
    g = load(name)
    t = np.setdiff1d(np.arange(1, len(g.puck), 5), g.start)
    b, old = g.body[t].astype(float), g.body[t - 1].astype(float)
    hand = g.hand[np.searchsorted(g.start, t, side="right") - 1]
    fx, fz, dx, dz, up = b[..., 4], b[..., 5], b[..., 7] - b[..., 0], b[..., 9] - b[..., 1], b[..., 8]
    speed, (right, front) = fx*b[..., 2] + fz*b[..., 3], rotate(old[..., 4], old[..., 5], fx, fz)
    f, r = Stick.LEAN[0]*speed, Stick.LEAN[1]*speed*np.arctan2(right, front)*30
    side, ahead = fz*dx - fx*dz, fx*dx + fz*dz
    side, up = side*np.cos(r) - up*np.sin(r), up*np.cos(r) + side*np.sin(r)                 # stand the body up
    ahead, up = ahead*np.cos(f) - up*np.sin(f), up*np.cos(f) + ahead*np.sin(f)
    ok = (b[..., 8] > .3) & (g.flag[t][..., 3] == 0) & (np.arange(10) % 5 != 4)
    return [float(np.median(np.abs(np.sqrt((side + s*.5*hand)**2 + (ahead - .3)**2 + (up - 1.5)**2)[ok] - 2.5)))
            for s in (1, -1)]


# ---------------------------------------------------------------- the drill

@lru_cache
def brain(name):
    if name == "Race Line":
        return build()
    file = name.lower().replace(" ", "-") + ".brain.json"
    return compile_brain((ROOT / "phl_brains" / "starters" / file if name in STARTERS
                          else HERE / "brains" / file).read_bytes())


@lru_cache
def races(split):
    tracks = list(clips(split))
    if split == "dev":
        tracks += [c for p in archive.catalog()["packs"] if p["split"] == "dev" for c in archive.races(p["pack"])]
    return [race.Race.load(c) for c in tracks]


WRIST, VIEW = observe.wrist, observe.observe
# Which skater, whether the drill's own aim swings from the off side, and whether the entry's hand sign is turned.
WORLDS = {"Old drill": (Skates, 1, 1), "New stick, brain as written": (Spring, -1, 1),
          **{"Opposite hand: " + k: (v, -1, -1) for k, v in FOLLOW.items()},
          "Opposite hand: mix and new sprint": (Sprinter, -1, -1), "Only the stick changed": (Spring, 1, 1)}


def score(job):
    """Per race: game, blade gap, clean, blocked, distance from the human's spot, share of wild aim changes."""
    name, world, split = job
    race.Skates, side, turn = WORLDS[world]
    turn = turn if name in ENTRIES else 1               # the others never aim the stick themselves
    observe.wrist = lambda r, f, hand: WRIST(r, f, side*hand)

    def view(*args):
        fields = VIEW(*args)
        fields["hand"] *= turn
        return fields

    race.observe, out = view, []
    for r in races(split):
        trial = race.run(r, brain(name))
        s, aims = trial.score, np.array([(c["pitch"], c["yaw"]) for c in trial.controls])
        out.append((r.group, s.gap, s.clean, s.blocked, s.body_error,
                    float((np.abs(np.diff(aims, axis=0)).max(1) > 33).mean())))
    return job, out


def interval(x):
    """Mean and 95% interval from 20,000 redraws of whole games."""
    x = np.asarray(x)
    draw = x[np.random.default_rng(1).integers(len(x), size=(20000, len(x)))].mean(1)
    return [round(float(v), 3) for v in (x.mean(), *np.percentile(draw, (2.5, 97.5)))]


def by_game(rows):
    return {g: float(np.mean([r[1] for r in rows if r[0] == g])) for g in sorted({r[0] for r in rows})}


def summary(rows, rush):
    mine, other = by_game(rows), by_game(rush)
    change = [mine[g] - other[g] for g in mine]
    gap, _, _, route, wild = (round(float(np.mean([r[i] for r in rows])), 3) for i in range(1, 6))
    return dict(gap_m=gap, clean=int(sum(r[2] for r in rows)), blocked=int(sum(r[3] for r in rows)), races=len(rows),
                route_m=route, aim_moves_over_33_deg=wild, against_rush=interval(change),
                games_better=sum(c < 0 for c in change), games=len(change))


def spread(m, column="blade", ticks=TICKS, keep="ice"):
    """Mean of one column over all moments and in each shift."""
    m = m[(m.ticks == ticks) & (m[keep] if keep else True)]
    return dict(mean=round(float(m[column].mean()), 4), moments=len(m),
                by_shift=[round(float(m[column][m["shift"] == k].mean()), 4) for k in np.unique(m["shift"])])


def speeds(m, miss, along):
    """Mean miss, and the miss along the direction of travel, by start speed."""
    out = {}
    for low, high in ((0, 4), (4, 6), (6, 7.5), (7.5, 99)):
        q = m[(m.ticks == TICKS) & (m.speed >= low) & (m.speed < high)]
        out[f"{low} to {high} m/s" if high < 99 else f"over {low} m/s"] = dict(
            n=len(q), miss=round(float(q[miss].mean()), 3), ahead=round(float(q[along].mean()), 3))
    return out


def main(splits=("train", "dev")):
    *halves, best = map(fit, (*HALVES, range(6)))

    def unseen(kind, **change):
        """Constants from three shifts, misses on the other three."""
        return np.concatenate([replay(rule(kind, **{**c["grip"], **c.get(kind.__name__, {}), **change}), test)
                               for c, test in zip(halves, HALVES[::-1])]).view(np.recarray)

    sticks = {"Today's drill": replay(Skates),
              "Today's drill, held on the correct side": replay(OtherSide),
              "New grip, upright, exactly as aimed": replay(rule(**FLAT, SHARE=(1, 0, 0))),
              "New grip, upright, last three aims": unseen(Stick, **FLAT),
              **{"New stick: " + k: unseen(v) for k, v in FOLLOW.items()},
              "New stick with rounded constants": replay(Spring),
              "Check: aim turned left for right": replay(Spring, yaw=-1),
              "Check: aim used one tick late": replay(Spring, late=1),
              "Check: top hand on the stick side": replay(rule(Spring, OFF=-.5))}
    ready = {"Today's drill": Skates, "Today's drill, held on the correct side": OtherSide,
             "New grip, upright, exactly as aimed": rule(**FLAT, SHARE=(1, 0, 0)),
             "New grip, upright, last three aims": rule(**FLAT),
             **{"New stick: " + k: v for k, v in FOLLOW.items()},
             "Check: top hand on the stick side": rule(Spring, OFF=-.5)}
    bodies = {"Today's drill": replay(Skates, own=True),
              "Check: turns left for right": replay(Skates, own=True, turn=-1),
              "Check: controls used one tick late": replay(Skates, own=True, late=1)}
    used = {k.__name__: {n: getattr(k, n) for n in names} for k, names in (
        (Stick, ("OFF", "AHEAD", "TOP", "LENGTH", "LEAN", "SHARE", "FLOOR")),
        *((k, ("PULL", "CARRY", "LATE")) for k in (Chaser, Spring, LateSpring)))}
    report = dict(
        constants=dict(used=used, all_six_shifts=best, shifts_1_3_5=halves[0], shifts_2_4_6=halves[1]),
        stick={k: dict(one_tick=spread(m, ticks=1), after_18=spread(m), near_the_puck=spread(m, keep="near"),
                       any_height=spread(m, keep=None), to_the_stick_side=spread(m, "side"),
                       along_travel=spread(m, "along")) for k, m in sticks.items()},
        measured_stick={k: measured(v) for k, v in ready.items()},
        stick_by_speed={k: speeds(sticks[k][sticks[k].ice], "blade", "along") for k in list(sticks)[:2]},
        body={}, body_by_speed=speeds(bodies["Today's drill"], "body", "behind"),
        stick_and_body={"Today's drill": spread(bodies["Today's drill"]),
                        "New stick on the drill's feet": spread(replay(Spring, own=True))},
        sprint=sprint_cost(), aim_in_a_match=arrivals(), drill={})
    for k, m in bodies.items():
        end = m[m.ticks == TICKS]
        turns = end[np.abs(end.turned) > 10]
        report["body"][k] = dict(one_tick=spread(m, "body", 1, None), after_18=spread(m, "body", keep=None),
                                 mean_turn_deg=round(float(np.abs(turns.turned).mean()), 1),
                                 turned_too_far_deg=round(float(turns.extra.mean()), 1))

    with ProcessPoolExecutor(2) as pool:
        off = np.array(list(pool.map(reach, games("train"), chunksize=10)))
        rows = dict(pool.map(score, product(BRAINS, WORLDS, splits)))
    report["human_stick_length_error"] = {
        side: dict(mean=round(float(v.mean()), 3), lowest_game=round(float(v.min()), 3),
                   highest_game=round(float(v.max()), 3))
        for side, v in zip(("top hand on the off side", "top hand on the stick side"), off.T)}
    for split in splits:
        report["drill"][split] = {w: {b: summary(rows[b, w, split], rows["Rush", w, split]) for b in BRAINS}
                                  for w in WORLDS}
    (HERE / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    show(report)


def show(report):
    print(f"{'Metres the blade is off, on the ice':52} 1 tick  18 ticks (by shift)   near the puck")
    for k, r in report["stick"].items():
        one, end, near = (r[n] for n in ("one_tick", "after_18", "near_the_puck"))
        print(f"{k:52} {one['mean']:.3f}   {end['mean']:.3f} ({min(end['by_shift']):.3f} to "
              f"{max(end['by_shift']):.3f})  {near['mean']:.3f}")
    print(f"\n{'Metres off the measured stick, by trial':52} all moments             the aim turned 5 degrees or more")
    for k, r in report["measured_stick"].items():
        print(f"{k:52} " + "   ".join("{:.3f} [{:.3f}, {:.3f}]".format(*r[n]["by_trial"]) for n in ("all", "fast")))
    for k in ("constants", "stick_by_speed", "body", "body_by_speed", "stick_and_body", "sprint",
              "aim_in_a_match", "human_stick_length_error"):
        print(f"\n{k}", json.dumps(report[k]))
    for split, worlds in report["drill"].items():
        print(f"\n{split}: blade gap in metres, clean and blocked races, change against Rush with a 95% interval")
        for w, brains in worlds.items():
            print(w)
            for b, r in brains.items():
                print(f"  {b:12} {r['gap_m']:.3f}  {r['clean']:3} clean {r['blocked']:2} blocked of {r['races']}  "
                      + "{:+.3f} [{:+.3f}, {:+.3f}]".format(*r["against_rush"])
                      + f"  better in {r['games_better']} of {r['games']} games")
        print("The five entries against Rush, by how the blade follows the aim")
        for k in FOLLOW:
            each = [worlds["Opposite hand: " + k][b]["against_rush"][0] for b in ENTRIES]
            print(f"  {k:40} {min(each):+.3f} to {max(each):+.3f}")


if __name__ == "__main__":
    main()
