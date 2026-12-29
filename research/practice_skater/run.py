"""Compare the drill's practice skater with the game, then rescore the drill with a truer stick.

Needs numpy and packs 1-13. Takes about six minutes on two cores.
Run python -m research.practice_skater.run from the repository root.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from math import asin, atan2, cos, degrees, hypot, radians, sin
from pathlib import Path
import json

import numpy as np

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
        me.move = [a - b for a, b in zip(seen(now), seen(old))]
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
        self.body = b._replace(**dict(zip(BLADE, (*spot, *rate))))
        return hit


class Chaser(Stick):
    """Another response that fits: a share of the way to the aim, plus a share of the last move."""
    PULL, CARRY = .37, .35

    def follow(self, aim, now):
        self.move = [self.PULL*(a - p) + self.CARRY*m for a, p, m in zip(aim, now, self.move)]
        return [p + m for p, m in zip(now, self.move)]


class Sprinter(Stick):
    """The same with the game's sprint: it needs a quarter of the bar, runs until empty and stops in a slide."""
    def step(self, action):
        bar, was = self.body.stamina, self.body.sprint
        on = action["sprint"] and action["drive"] > 0 and not action["brake"] and not action["pivot"]
        on = int(on and bar > (0 if was else .25))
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


# ---------------------------------------------------------------- the recorded game

@lru_cache
def shifts():
    """Six recorded shifts as drill skaters. The controls and aim in row t were in force when tick t ended."""
    b, out = GAME["b"].astype(float), []
    tip, speed = blade(b)
    front = rot(b[..., 7:11], [0, 0, 1])[..., (0, 2)]
    front = front / np.linalg.norm(front, axis=-1, keepdims=True)
    empty = np.zeros((*b.shape[:2], 9))
    table = np.concatenate([b[..., [4, 6, 11, 13]], front, b[..., 17:18], tip, speed, empty[..., :3],
                            b[..., [19, 20, 21, 3, 36, 37, 35]], empty[..., :6]], -1)
    for a, z in zip([0, *ENDS], ENDS):
        out.append(dict(rows=[[Skater(*r) for r in tick] for tick in table[a:z].tolist()], pose=b[a:z],
                        tip=tip[a:z], aim=GAME["extra"][a:z, :, :2].astype(float), hand=b[a, :, 1].astype(int)))
    return out


def tick(t):
    motion.HZ = 100/STEPS[t % 3]


def replay(kind, which=range(6), body=False, turn=1, yaw=1, late=0):
    """Put the practice skater into the recorded shifts, feed it the recorded controls and measure its misses.

    The stick is judged alone: the recorded body goes back in after every tick. body=True judges the body.
    Columns: shift, ticks, start speed, blade height, miss, miss to the stick side, miss along the
    direction of travel, degrees turned, degrees turned too far.
    """
    out = []
    for k in which:
        rows, aim, hands = (shifts()[k][n] for n in ("rows", "aim", "hand"))
        for t0, j in product(range(1, len(rows) - TICKS, 4), SKATERS):
            if any(rows[t][j].fallen for t in range(t0, t0 + TICKS + 1)):
                continue
            tick(t0 - 1)
            me = kind.start(rows[t0 - 1][j], rows[t0][j], hands[j])
            if isinstance(me, Stick):
                me.past = [me.aim(aim[t][j][0], yaw*aim[t][j][1]) for t in (t0 - late, max(0, t0 - 1 - late))]
            for t in range(t0, t0 + TICKS):
                tick(t)
                now, c, (pitch, angle) = rows[t + 1][j], rows[t + 1 - late][j], aim[t + 1 - late][j]
                me.step(dict(strafe=turn*c.strafe, drive=c.drive, sprint=c.sprint, pivot=c.pivot,
                             brake=c.brake, roll=c.roll, pitch=pitch, yaw=yaw*angle))
                if not body:
                    me.angular = yaw_rate(rows[t][j], now)
                    me.body = now._replace(**{f: getattr(me.body, f) for f in BLADE})
                if t in (t0, t0 + TICKS - 1):
                    b, v = me.body, max(.3, hypot(now.vx, now.vz))
                    dx, dz = (b.x - now.x, b.z - now.z) if body else (b.bx - now.bx, b.bz - now.bz)
                    turned, extra = (degrees(atan2(*rotate(p.fx, p.fz, q.fx, q.fz)))
                                     for p, q in ((rows[t0][j], now), (now, b)))
                    out.append((k, t + 1 - t0, hypot(rows[t0][j].vx, rows[t0][j].vz), now.by, hypot(dx, dz),
                                rotate(now.fx, now.fz, dx, dz)[0]*hands[j], (dx*now.vx + dz*now.vz)/v,
                                turned, extra*(1 if turned > 0 else -1)))
    motion.HZ = 30
    return np.array(out)


def fit(which):
    """Read the stick's constants from recorded shifts with straight-line fits."""
    hold, lean, turn, mix, chase = [], [], [], [], []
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

    def solve(pairs):
        x, y = map(np.array, zip(*pairs))
        c = np.linalg.lstsq(x, y, rcond=None)[0]
        return c.tolist(), np.abs(x @ c - y)

    (off, up, front, length), error = solve(hold)
    kind = dict(OFF=off, TOP=up, AHEAD=front, LENGTH=length, LEAN=(solve(lean)[0][0], solve(turn)[0][0]))
    for k in which:
        rows, aim, hand = (shifts()[k][n] for n in ("rows", "aim", "hand"))
        for t, j in product(range(3, len(rows)), SKATERS):
            if any(rows[i][j].fallen for i in range(t - 3, t + 1)):
                continue
            goal = []
            for i in (t, t - 1, t - 2):
                tick(i - 1)
                goal.append(rule(**kind)(rows[i][j], yaw_rate(rows[i - 1][j], rows[i][j]), hand[j]).aim(*aim[i, j]))
            new, now, old = (seen(rows[i][j]) for i in (t, t - 1, t - 2))
            for i in (0, 1):
                mix.append(([goal[1][i] - goal[0][i], goal[2][i] - goal[0][i]], new[i] - goal[0][i]))
                chase.append(([goal[0][i] - now[i], now[i] - old[i]], new[i] - now[i]))
    motion.HZ = 30
    one, two = solve(mix)[0]
    kind["SHARE"] = 1 - one - two, one, two
    return kind, dict(zip(("PULL", "CARRY"), solve(chase)[0])), float(np.median(error))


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
    """Run the two brains that steered the recorded forwards again. Was their aim in force a tick later?"""
    brains = [brain(n) for n in ("Edge", "Rush")]
    count = dict(ticks=0, in_force=0, set_by_the_brain=0)
    for setup, a, z in zip(schedule(DEV), [0, *ENDS], ENDS):
        pair = Pair(setup, brains, 900)
        for t, i in enumerate(range(a, z - 1)):
            wrists = GAME["wrists"][i]
            paths = {int(j): wrists[j, :STEPS[t % 3], 1:].copy() for j in np.flatnonzero(wrists[:, 0, 0] > 0)}
            frame = Frame(*(GAME[k][i].copy() for k in ("f", "spin", "b", "extra")))
            out, paths = pair.apply(frame, GAME["commands"][i].copy(), paths, t)
            for j in (0, 5):
                want = paths[j][-1, 1:] if j in paths else out[j, 6:8]
                count["ticks"] += 1
                count["in_force"] += bool(np.abs(want - GAME["extra"][i + 1, j, :2]).max() < .06)
                count["set_by_the_brain"] += bool(np.abs(out[j, 6:8] - GAME["commands"][i, j, 6:8]).max() > .06)
    return count


def too_far(name):
    """Share of a human game's blades that a 2.5 m stick cannot reach, from the off side and the stick side."""
    g = load(name)
    t = np.arange(0, len(g.puck), 5)
    b, hand = g.body[t].astype(float), g.hand[np.searchsorted(g.start, t, side="right") - 1]
    dx, dz, fx, fz = b[..., 7] - b[..., 0], b[..., 9] - b[..., 1], b[..., 4], b[..., 5]
    f = Stick.LEAN[0]*(fx*b[..., 2] + fz*b[..., 3])
    ahead, up = fx*dx + fz*dz - .3*np.cos(f) - 1.5*np.sin(f), b[..., 8] - 1.5*np.cos(f) + .3*np.sin(f)
    ok = (g.flag[t][..., 3] == 0) & (np.arange(10) % 5 != 4)
    return [float((np.sqrt((fz*dx - fx*dz + side*.5*hand)**2 + ahead**2 + up**2)[ok] > 2.6).mean()) for side in (1, -1)]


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
# Which stick, whether the drill's own aim swings from the off side, and whether the entry's hand sign is turned.
WORLDS = {"old drill": (Skates, 1, 1), "only the stick changed": (Stick, 1, 1), "true stick": (Stick, -1, 1),
          "true stick, hand sign fixed": (Stick, -1, -1), "and the true sprint": (Sprinter, -1, -1),
          "hand sign fixed, another response": (Chaser, -1, -1)}


def score(job):
    """Per race: game, blade gap, clean, blocked, distance from the human's spot, share of ticks sprinting."""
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
        s = trial.score
        out.append((r.group, s.gap, s.clean, s.blocked, s.body_error, np.mean([b.sprint for b in trial.path[1:]])))
    return job, out


def interval(x):
    """Mean and 95% interval from 20,000 redraws of whole games."""
    x = np.asarray(x)
    draw = x[np.random.default_rng(1).integers(len(x), size=(20000, len(x)))].mean(1)
    return [round(float(v), 3) for v in (x.mean(), *np.percentile(draw, (2.5, 97.5)))]


def by_game(rows):
    return {g: float(np.mean([r[1] for r in rows if r[0] == g])) for g in sorted({r[0] for r in rows})}


def summary(rows, rush):
    games_, other = by_game(rows), by_game(rush)
    change = [games_[g] - other[g] for g in games_]
    return dict(gap_m=round(float(np.mean([r[1] for r in rows])), 3), clean=int(sum(r[2] for r in rows)),
                blocked=int(sum(r[3] for r in rows)), route_m=round(float(np.mean([r[4] for r in rows])), 3),
                sprinting=round(float(np.mean([r[5] for r in rows])), 2), races=len(rows),
                against_rush=interval(change), games_better=sum(c < 0 for c in change), games=len(change))


def spread(m, ticks=TICKS, column=4, ice=True):
    """Mean of one column and its lowest and highest shift."""
    m = m[(m[:, 1] == ticks) & ((m[:, 3] < .1) | (not ice))]
    each = [m[m[:, 0] == k, column].mean() for k in np.unique(m[:, 0])]
    return [round(float(v), 4) for v in (m[:, column].mean(), min(each), max(each))]


def speeds(m):
    """Mean miss, and the miss along the direction of travel, by start speed."""
    m, out = m[m[:, 1] == TICKS], {}
    for low, high in ((0, 4), (4, 6), (6, 7.5), (7.5, 99)):
        q = m[(m[:, 2] >= low) & (m[:, 2] < high)]
        out[f"{low} to {high} m/s" if high < 99 else f"over {low} m/s"] = dict(
            n=len(q), miss=round(float(q[:, 4].mean()), 3), ahead=round(float(q[:, 6].mean()), 3))
    return out


def main(splits=("train", "dev")):
    halves, (best, chase, error) = [fit(h) for h in HALVES], fit(range(6))

    def unseen(kind=Stick, **change):
        """Constants from three shifts, misses on the other three."""
        return np.concatenate([replay(rule(kind, **{**c, **other, **change}), test)
                               for (c, other, _), test in zip(halves, HALVES[::-1])])

    sticks = {"The drill today": replay(Skates),
              "The same, held on the correct side": replay(OtherSide),
              "Exactly where it is aimed": replay(rule(**FLAT, SHARE=(1, 0, 0))),
              "Mix of the last three aims": unseen(**FLAT),
              "The same on a leaning body": unseen(),
              "The last one with rounded constants": replay(Stick),
              "Another response on a leaning body": unseen(Chaser),
              "Check: aim turned left for right": replay(Stick, yaw=-1),
              "Check: aim used one tick late": replay(Stick, late=1),
              "Check: top hand on the stick side": replay(rule(OFF=-.5))}
    bodies = {"The drill today": replay(Skates, body=True),
              "Check: turns left for right": replay(Skates, body=True, turn=-1),
              "Check: controls used one tick late": replay(Skates, body=True, late=1)}
    report = dict(
        constants=dict(shifts_1_3_5=halves[0][0], shifts_2_4_6=halves[1][0], all_six=best, used=dict(
            OFF=Stick.OFF, TOP=Stick.TOP, AHEAD=Stick.AHEAD, LENGTH=Stick.LENGTH, LEAN=Stick.LEAN,
            SHARE=Stick.SHARE, FLOOR=Stick.FLOOR), other_response=chase, median_error_of_a_held_stick_m=error),
        stick={k: dict(one_tick=spread(m, 1), after_18=spread(m), after_18_any_height=spread(m, ice=False),
                       to_the_stick_side=spread(m, column=5), along_travel=spread(m, column=6))
               for k, m in sticks.items()},
        stick_by_speed={k: speeds(sticks[k][sticks[k][:, 3] < .1]) for k in list(sticks)[:2]},
        body={}, sprint=sprint_cost(), aim_in_a_match=arrivals(), drill={})
    for k, m in bodies.items():
        end = m[m[:, 1] == TICKS]
        turns = end[np.abs(end[:, 7]) > 10]
        report["body"][k] = dict(n=len(end), one_tick=spread(m, 1, ice=False), after_18=spread(m, ice=False),
                                 median=round(float(np.median(end[:, 4])), 3),
                                 along_travel=spread(m, column=6, ice=False),
                                 mean_turn_deg=round(float(np.abs(turns[:, 7]).mean()), 1),
                                 turned_too_far_deg=round(float(turns[:, 8].mean()), 1))
    report["body"]["By start speed"] = speeds(bodies["The drill today"])

    with ProcessPoolExecutor(2) as pool:
        share = np.array(list(pool.map(too_far, games("train"), chunksize=10)))
        rows = dict(pool.map(score, product(BRAINS, WORLDS, splits)))
    report["human_blades_out_of_reach"] = {
        side: [round(float(v), 3) for v in (x.mean(), x.min(), x.max())]
        for side, x in zip(("top hand on the off side", "on the stick side"), share.T)}
    for split in splits:
        report["drill"][split] = {b: {w: summary(rows[b, w, split], rows["Rush", w, split]) for w in WORLDS}
                                  for b in BRAINS}
    (HERE / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

    print("Constants", json.dumps(report["constants"], indent=1))
    print(f"\n{'Blade miss in metres, blade on the ice':40} 1 tick   18 ticks (lowest and highest shift)")
    for k, r in report["stick"].items():
        print(f"{k:40} {r['one_tick'][0]:.3f}    " + "{:.3f} ({:.3f} to {:.3f})".format(*r["after_18"]))
    for k in ("stick_by_speed", "body", "sprint", "aim_in_a_match", "human_blades_out_of_reach"):
        print(f"\n{k}", json.dumps(report[k], indent=1))
    for split in splits:
        print(f"\n{split}: blade gap in metres, clean arrivals, and change against Rush with a 95% interval by game")
        for w in WORLDS:
            print(w)
            for b, r in report["drill"][split].items():
                r = r[w]
                print(f"  {b:12} {r['gap_m']:.3f}  {r['clean']:3} of {r['races']}  "
                      + "{:+.3f} [{:+.3f}, {:+.3f}]".format(*r["against_rush"])
                      + f"  better in {r['games_better']} of {r['games']} games")


if __name__ == "__main__":
    main()
