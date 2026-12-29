"""How long do loose pucks lie near our forward, and who gets them?

Needs numpy and packs 1-12. Takes about a minute once research/replays.py has cached the games.

    python -m research.line_pickup.run                               every number from the public films, writes results.json
    python -m research.line_pickup.run local/review/my-lines-2v2-g   the same count for a match of your own

The second form reads what python -m progress.collect saved and writes nothing.
"""
from collections import Counter
from pathlib import Path
import gzip
import json
import sys

import numpy as np

from research.replays import games, load

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "progress" / "runs"
HZ = 30
LOW, SLOW = 0.42, 8.5                   # a puck we may pick up: metres off the ice, metres per second
CLOSE, TOUCH = 0.88, 0.65               # blade to puck on the ice plan, metres: near the stick, touched
AHEAD = 1.0                             # our man is nearer than every teammate by this much
REACH = 8.0                             # and within this distance, for the waiting table
FAR = 7.0                               # the same for the approach table, where Gather Lines looks
PATIENCE = 3 * HZ                       # an approach is followed for three seconds
NOBODY = 99.0                           # distance to a player who is not there
NEVER = 9999
FORMATS = {"1v1-g": "team-1v1-g", "2v2-g": "team-2v2-g", "3v3-g": "team-3v3-g", "5v5": "s5-dev"}     # Edge against Rush
MATCHES = (("1v1-g", "Edge", "team-1v1-g"), ("1v1-g", "Gather", "gather-1v1"), ("2v2-g", "Edge", "team-2v2-g"),
           ("2v2-g", "Stride", "stride-2v2"), ("5v5", "Edge", "s5-dev"), ("5v5", "Stride", "stride-dev"))
# What describes a spot, and how much of each counts as one step away from it
SPOT = np.array([1.2, 2, 2, 1.5, 1.5, 2.5, 3, 4])
NEIGHBOURS = 40


# ---------------------------------------------------------------- the tables both games share

class Play:
    """Unbroken play on the ice plan. T ticks at 30 Hz, slots 0-4 against slots 5-9."""

    def __init__(self, puck, body, blade, roles, puck_speed=None, body_speed=None):
        flat = puck[:, [0, 2]]
        self.roles = np.asarray(roles)                                      # 0 nobody, 1 forward, 2 defence, 3 goalie
        self.skater = np.isin(self.roles, (1, 2))
        self.height = puck[:, 1]
        self.puck_speed = change(flat) if puck_speed is None else puck_speed
        self.body_speed = change(body) if body_speed is None else body_speed
        self.offset = body - flat[:, None]
        self.body = np.linalg.norm(self.offset, axis=-1)                    # body to puck
        self.blade = np.linalg.norm(blade - flat[:, None], axis=-1)         # blade to puck
        self.body[:, ~self.skater] = NOBODY
        self.blade[:, self.roles == 0] = NOBODY
        pace = np.hypot(*self.puck_speed.T)
        self.loose = (self.blade.min(1) > CLOSE) & (self.height < LOW) & (pace < SLOW)

    def __len__(self):
        return len(self.height)

    def sides(self, me):
        """Teammates without me, and rivals. Goalies included."""
        ours, theirs = (range(5), range(5, 10)) if me < 5 else (range(5, 10), range(5))
        return [j for j in ours if j != me], list(theirs)

    def mine(self, me, reach):
        """Ticks with a loose puck that belongs to this skater."""
        mates, _ = self.sides(me)
        return self.loose & (self.body[:, me] < reach) & (self.body[:, me] < self.body[:, mates].min(1) - AHEAD)


def change(x):
    """Speed from positions."""
    v = np.empty_like(x)
    v[1:-1] = (x[2:] - x[:-2]) * HZ / 2
    v[0], v[-1] = v[1], v[-2]
    return v


def until(happens):
    """Ticks until it next happens, counted from every tick. NEVER if it does not happen again."""
    t = np.arange(len(happens))
    following = np.minimum.accumulate(np.where(happens, t, 10 * NEVER)[::-1])[::-1]
    return np.minimum(following - t, NEVER)


def begins(m):
    return np.flatnonzero(m & ~np.r_[False, m[:-1]])


# ---------------------------------------------------------------- 1. how long does the puck lie there?

def untouched(play, me):
    """Ticks in which the puck is his and no blade comes near it for at least another second."""
    quiet = until(play.blade.min(1) <= CLOSE) >= HZ
    known = np.arange(len(play)) < len(play) - HZ                           # the next second was recorded
    return int((play.mine(me, REACH) & quiet & known).sum())


# ---------------------------------------------------------------- 2. how soon would a person be there?

def chances(play, me):
    """One row for each time a loose puck becomes his with three seconds left to see what happens. One wait counts once.

    Eight numbers describe the spot. Then the ticks until his blade is near the puck, and the closest his body came."""
    mates, rivals = play.sides(me)
    toward = -play.offset / np.maximum(play.body, 0.1)[..., None]           # from each skater to the puck
    along = (play.body_speed * toward).sum(-1)
    across = np.abs(play.body_speed[..., 0] * toward[..., 1] - play.body_speed[..., 1] * toward[..., 0])
    puck = play.puck_speed[:, None]
    away = (puck * toward).sum(-1)
    sideways = np.abs(puck[..., 0] * toward[..., 1] - puck[..., 1] * toward[..., 0])
    there = until(play.blade[:, me] <= CLOSE)
    out, over = [], 0
    for t in begins(play.mine(me, REACH)):
        if len(play) - t < PATIENCE or t < over:                             # still waiting for the same puck
            continue
        over = t + min(there[t], PATIENCE)
        rival = rivals[play.body[t, rivals].argmin()]
        gap = play.body[t, rival]
        out.append((play.body[t, me], along[t, me], across[t, me], away[t, me], sideways[t, me],
                    min(gap, 15), along[t, rival] if gap < 90 else 0, min(play.body[t, mates].min(), 15),
                    min(there[t], PATIENCE), play.body[t:t + PATIENCE, me].min()))
    return out


def expected(spots, people):
    """Mean time of the forty people who stood in the most similar spots."""
    known, times = people[:, :8] / SPOT, people[:, 8]
    squares = (known ** 2).sum(1)
    out = np.empty(len(spots))
    for i, spot in enumerate(spots[:, :8] / SPOT):
        out[i] = times[np.argpartition(squares - 2 * known @ spot, NEIGHBOURS)[:NEIGHBOURS]].mean()
    return out


# ---------------------------------------------------------------- 3. who gets there first?

def approaches(play, me):
    """One (tick, who came first, ticks) for each loose puck within 7 m that is his. This is the main measure.

    He must not have had it for 0.3 s, and the last approach must be half a second old. The clock stops after
    three seconds. An approach that starts in the last three seconds of a shift is left out."""
    mates, rivals = play.sides(me)
    had = np.convolve(play.blade[:, me] < CLOSE, np.ones(10, int))[:len(play)] > 0
    blade = np.where(play.skater, play.blade, NOBODY)
    first = {"he": until(blade[:, me] < TOUCH), "mate": until(blade[:, mates].min(1) < TOUCH),
             "rival": until(blade[:, rivals].min(1) < TOUCH)}
    out, last = [], -NEVER
    for t in np.flatnonzero(play.mine(me, FAR) & ~had):
        fresh, last = t - last > HZ // 2, t
        if fresh and t + PATIENCE <= len(play):
            who = min(first, key=lambda k: first[k][t])
            wait = first[who][t]
            out.append((int(t), "nobody", PATIENCE) if wait >= PATIENCE else (int(t), who, int(wait)))
    return out


def tally(found):
    who = Counter(w for _, w, _ in found)
    n = len(found)
    return dict(approaches=n, first=who["he"], mate=who["mate"], rival=who["rival"], nobody=who["nobody"],
                share=who["he"] / n if n else None, wait=sum(w for *_, w in found) / HZ / n if n else None)


# ---------------------------------------------------------------- films

def films(path):
    """Every shift of a published or collected run: its record, the play, and the slot of the first brain."""
    path = str(path).removesuffix(".gz").removesuffix(".json")
    legs = json.loads(Path(path + ".json").read_text(encoding="utf-8"))["legs"]
    with gzip.open(path + ".json.gz", "rt", encoding="utf-8") as f:
        recorded = json.load(f)
    for k, (leg, film) in enumerate(zip(legs, recorded)):
        a = np.array(film, float) / 100
        people = a[:, 3:].reshape(len(a), 10, 4)
        yield leg, Play(a[:, :3], people[..., :2], people[..., 2:], leg["roles"]), 5 * (k % 2)


def bots(name, people):
    """Both forwards of a run, per 30 seconds for each."""
    ticks = waiting = shifts = 0
    rows = []
    for _, play, _ in films(RUNS / name):
        for me in (0, 5):
            shifts, ticks = shifts + 1, ticks + len(play)
            waiting += untouched(play, me)
            rows += chances(play, me)
    rows = np.array(rows)
    late = (rows[:, 8] - expected(rows, people)) / HZ
    slow = late > 1
    closest = rows[slow, 9]
    return dict(run=name, forward_shifts=shifts, untouched=30 * waiting / ticks,
                later_than_a_person=30 * HZ * late.sum() / ticks,
                chances=len(rows), over_a_second_late=int(slow.sum()), body_within_2_m=int((closest < 2).sum()),
                body_2_to_3_5_m=int(((closest >= 2) & (closest < 3.5)).sum()))


def match(path):
    """The main measure for the first brain of a run, start by start, and control for its whole team."""
    found, starts = [], {}
    seconds, control = 0, Counter()
    for leg, play, me in films(path):
        mine = approaches(play, me)
        found += mine
        n = starts.setdefault(leg["start"], [0, 0])
        n[0] += len(mine)
        n[1] += sum(who == "he" for _, who, _ in mine)
        seconds += leg["frames"] / HZ
        mates, rivals = play.sides(me)
        for key, who in (("he", [me]), ("mates", mates), ("rivals", rivals)):
            control[key] += sum(leg["metrics"][j].get("controlTicks", 0) for j in who) / 100
            control[key + "_shots"] += sum(leg["metrics"][j].get("shots", 0) for j in who)
    return dict(**tally(found), starts=starts, seconds=round(seconds, 1),
                control_seconds={k: round(control[k], 1) for k in ("he", "mates", "rivals")},
                team_control_per_minute=60 * (control["he"] + control["mates"]) / seconds,
                team_shots=control["he_shots"] + control["mates_shots"], shots_against=control["rivals_shots"])


# ---------------------------------------------------------------- people

def humans():
    """The same counts for every skater in 120 games."""
    ticks = waiting = 0
    rows, found = [], []
    for name in games("train"):
        g = load(name)
        for s in g.stretches():
            if s.stop - s.start < 2 * HZ:
                continue
            puck, body = g.puck[s].astype(float), g.body[s].astype(float)
            play = Play(puck[:, :3], body[..., :2], body[..., [7, 9]], [1, 1, 2, 2, 3] * 2,
                        puck[:, [3, 5]], body[..., 2:4])
            for me in (0, 1, 2, 3, 5, 6, 7, 8):
                ticks += len(play)
                waiting += untouched(play, me)
                rows += chances(play, me)
                found += approaches(play, me)
    return np.array(rows), dict(games=len(games("train")), untouched=30 * waiting / ticks, chances=len(rows), **tally(found))


# ---------------------------------------------------------------- 4. how many starts to see a change?

def power(starts, gain, sizes, draws=4000):
    """Chance that a run shows the gain (95% interval clear of zero). A start with both sides is one sample."""
    rng = np.random.default_rng(1)
    n, first = np.array(list(starts.values())).T
    share = first.sum() / n.sum()

    def brain(p, size):
        """The share of first touches in many made-up runs, and its squared error."""
        tried = rng.choice(n, (draws, size))
        won = rng.binomial(tried, p)
        rate = won.sum(1) / tried.sum(1)
        spread = ((won - tried * rate[:, None]) ** 2).sum(1) * size / (size - 1)
        return rate, spread / tried.sum(1) ** 2

    out = {}
    for size in sizes:
        (before, e0), (after, e1) = brain(share, size), brain(share + gain, size)
        out[size] = float((abs(after - before) > 2.1 * np.sqrt(e0 + e1)).mean())
    return out


# ---------------------------------------------------------------- report

def line(name, r):
    print(f"{name:<14}{r['approaches']:>7} approaches, he is first in {r['first']:>5} ({r['share']:.0%}), mate {r['mate']}, "
          f"rival {r['rival']}, nobody in 3 s {r['nobody']}, mean wait {r['wait']:.2f} s")


def team(r):
    print(f"{'':<14}team control {r['team_control_per_minute']:.1f} s a minute, in seconds {r['control_seconds']}, "
          f"shots {r['team_shots']}, against {r['shots_against']}")


def main():
    if len(sys.argv) > 1:
        for path in sys.argv[1:]:
            r = match(path)
            line(Path(path).name, r)
            team(r)
        return
    rows, people = humans()
    report = dict(people=people, formats={k: bots(run, rows) for k, run in FORMATS.items()},
                  matches=[dict(format=k, brain=b, run=run, **match(RUNS / run)) for k, b, run in MATCHES])
    starts = {f"{m['format']} {m['brain']}": m["starts"] for m in report["matches"]}
    report["power"] = {"2v2-g, 20 points": power(starts["2v2-g Edge"], 0.20, (6, 12, 18, 24)),
                       "5v5, 10 points": power(starts["5v5 Edge"], 0.10, (6, 24, 48, 96))}
    print("Seconds in every 30: a loose puck is his and stays untouched for another second, and later than people")
    for k, r in report["formats"].items():
        print(f"  {k:<7}{r['untouched']:6.2f}{r['later_than_a_person']:7.2f}   "
              f"over a second late {r['over_a_second_late']} of {r['chances']}, "
              f"body within 2 m {r['body_within_2_m']}, 2 to 3.5 m {r['body_2_to_3_5_m']}")
    print(f"  people {people['untouched']:6.2f}")
    line("People", people)
    for m in report["matches"]:
        line(f"{m['format']} {m['brain']}", m)
        team(m)
    print("Chance to see a gain, by number of starts:", report["power"])
    (HERE / "results.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
