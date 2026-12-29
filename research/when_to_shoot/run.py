"""From how far out is a shot worth more than keeping the puck?

Needs numpy and packs 1-12. Takes about a minute once research/replays.py has cached the games.
Run python -m research.when_to_shoot.run from the repository root.
"""
from pathlib import Path
import gzip
import json
import math

import numpy as np

from phl_brains.ctu.tracking import shots
from research.replays import games, load

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "progress" / "runs"
HZ, NET = 30, 40.25924
BANDS = (0, 8, 12, 16, 20, 25, 32, 90)          # metres from the puck to the middle of the net
WIDE = 8, 20, 45                                # metres, metres, degrees off the middle
AFTER = 6                                       # seconds in which the team may score
NEVER = 10 ** 6
CLOSE = 0.88                                    # blade to puck, metres
SKATERS = np.array([1, 1, 1, 1, 0] * 2, bool)
DRAWS = 4000
# Every published 1v1 run with both goalies on the D starts
DUELS = ("ladder-1v1-g", "team-1v1-g", "stride-1v1", "glide-1v1", "gather-1v1",
         "pickup-duel", "route-gather", "route-duel", "bend-gather")
BOT_BANDS = (0, 8, 20, 90)


def scorers(g):
    """1, -1 or 0 for each stretch of play. The replays have no goal event, so find pucks entering a net."""
    x, y, z, vx, _, vz = g.puck[g.start[1:] - 1].T.astype(float)
    side = np.where(z > 0, 1, -1)
    t = np.clip((40.26 - abs(z)) / np.maximum(vz * side, 0.01), 0, 1 / HZ)
    into = (abs(z) > 39) & (abs(z) < 42) & (abs(z) + np.maximum(vz * side, 0) / 15 >= 39.9)
    return np.where(g.last & into & (abs(x + vx * t) < 1.85) & (y < 1.75), side, 0)


def moments(index, name):
    """One row for each hard shot, and one a second while a skater has the puck.

    Columns: game, shot or not, distance, degrees off the middle, scored in time, conceded in time, went straight in,
    and the ticks until his own next hard shot.
    """
    g = load(name)
    goal, out = scorers(g), []
    gap = np.linalg.norm(g.body[:, :, 7:10] - g.puck[:, None, :3], axis=-1)
    pace = np.linalg.norm(g.body[:, :, 2:4], axis=-1)
    owner = np.where(gap.min(1) < CLOSE, gap.argmin(1), -1)
    for k, (a, z) in enumerate(zip(g.start, g.start[1:])):
        hard = list(shots(g.puck[a:z], gap[a:z], pace[a:z], SKATERS))

        def add(shot, who, t, straight=False, wait=0):
            side = 1 if who < 5 else -1
            x, away = float(g.puck[t, 0]), NET - float(g.puck[t, 2]) * side
            if away > 1:
                soon = z - 1 - t <= AFTER * HZ
                out.append((index, shot, math.hypot(x, away), math.degrees(math.atan2(abs(x), away)),
                            soon and goal[k] == side, soon and goal[k] == -side, straight, wait))

        for n, s in enumerate(hard):
            side = 1 if s["actor"] < 5 else -1
            again = any((e["actor"] < 5) == (side > 0) for e in hard[n + 1:])
            straight = goal[k] == side and s["target"] and not again and z - 1 - a <= s["arrival"] + 6
            add(1, s["actor"], a + max(s["frame"] - 2, 0), straight)
        for t in range(a + 15, z, HZ):
            who = owner[t]
            if who < 0 or not SKATERS[who] or g.puck[t, 1] > 0.4 or (owner[t - 4:t] != who).any():
                continue
            waits = [a + s["frame"] - t for s in hard if s["actor"] == who and a + s["frame"] >= t - 3]
            add(0, who, t, wait=min(waits, default=NEVER))
    return out


def rate(rows, column, draws):
    """Shot, keep and the difference, each with a 95% interval from drawing whole games."""
    n, hits = np.zeros((2, draws.shape[1])), np.zeros((2, draws.shape[1]))
    for shot in (0, 1):
        mine = rows[rows[:, 1] == shot]
        n[shot] = np.bincount(mine[:, 0].astype(int), minlength=draws.shape[1])
        hits[shot] = np.bincount(mine[:, 0].astype(int), mine[:, column], draws.shape[1])
    share = (hits @ draws.T) / np.maximum(n @ draws.T, 1)
    middle = hits.sum(1) / np.maximum(n.sum(1), 1)

    def cell(value, drawn):
        return [float(value), *map(float, np.quantile(drawn, (0.025, 0.975)))]

    return dict(keeps=int(n[0].sum()), shots=int(n[1].sum()), keep=cell(middle[0], share[0]),
                shoot=cell(middle[1], share[1]), shoot_minus_keep=cell(middle[1] - middle[0], share[1] - share[0]))


def between(rows, low, high):
    return rows[(rows[:, 2] >= low) & (rows[:, 2] < high)]


def people():
    names = games("train")
    rows = np.array(sum((moments(i, name) for i, name in enumerate(names)), []), float)
    draws = np.random.default_rng(1).multinomial(len(names), np.full(len(names), 1 / len(names)), DRAWS)
    swinging = (rows[:, 1] == 0) & (rows[:, 7] <= 3)                         # the shot has already begun
    every = rows[~swinging]
    rows = every[(every[:, 1] == 1) | (every[:, 7] > HZ)]                    # kept: no hard shot of his own for a second
    patient = every[(every[:, 1] == 1) | (every[:, 7] > 3 * HZ)]
    far, off = rows[:, 2], rows[:, 3]
    table = []
    for low, high in zip(BANDS, BANDS[1:]):
        band = rows[(far >= low) & (far < high)]
        hard = band[band[:, 1] == 1]
        table.append(dict(metres=[low, high], **rate(band, 4, draws), straight_in=int(hard[:, 6].sum()),
                          conceded=rate(band, 5, draws)["shoot_minus_keep"],
                          every_moment=rate(between(every, low, high), 4, draws)))
    near, end, angle = WIDE
    middle = (far >= near) & (far < end)
    return dict(games=len(names), hard_shots=int(rows[:, 1].sum()), keeps=int((rows[:, 1] == 0).sum()), distance=table,
                front=rate(rows[middle & (off < angle)], 4, draws), wide=rate(rows[middle & (off >= angle)], 4, draws),
                from_20_to_32_m=rate(between(rows, 20, 32), 4, draws),
                every_moment={"8 to 20 m, wide": rate(every[(every[:, 2] >= near) & (every[:, 2] < end) & (every[:, 3] >= angle)], 4, draws),
                              "12 to 20 m": rate(between(every, 12, 20), 4, draws),
                              "20 to 32 m": rate(between(every, 20, 32), 4, draws)},
                no_shot_for_3_s={"20 to 32 m": rate(between(patient, 20, 32), 4, draws)})


def bots():
    """Every different shot. Two shifts with the same film count once, and so does a shot from a shared opening."""
    films, seen, rows, runs = set(), set(), [], []
    for name in DUELS:
        legs = json.loads((RUNS / f"{name}.json").read_text(encoding="utf-8"))["legs"]
        with gzip.open(RUNS / f"{name}.json.gz", "rt", encoding="utf-8") as f:
            recorded = json.load(f)
        before = len(films), len(rows)
        for leg, film in zip(legs, recorded):
            copy = json.dumps([leg["start"], film])
            if copy in films:
                continue
            films.add(copy)
            counted = [e for e in leg["events"] if e["event"] == "shot"]
            for e in counted:
                key = leg["start"], e["actor"], e["tick"]
                if key in seen:
                    continue
                seen.add(key)
                side = 1 if e["actor"] < 5 else -1
                x, _, z = (v / 100 for v in film[min(int(e["tick"] * 0.3), len(film) - 1)][:3])
                wait = len(film) / HZ - e["tick"] / 100
                rows.append((math.hypot(x, NET - z * side), e["result"] == "goal", leg["goal"] == side and wait <= AFTER,
                             e["onTarget"], name, leg["start"], e["tick"] / 100))
        runs.append(dict(run=name, shifts=len(legs), new_shifts=len(films) - before[0], new_shots=len(rows) - before[1]))
    table = []
    for low, high in zip(BOT_BANDS, BOT_BANDS[1:]):
        band = [r for r in rows if low <= r[0] < high]
        table.append(dict(metres=[low, high], shots=len(band), on_target=sum(r[3] for r in band),
                          straight_in=sum(r[1] for r in band), team_scored_in_time=sum(r[2] for r in band)))
    return dict(runs=runs, shifts=len(films), shots=len(rows), distance=table,
                scored=[dict(metres=r[0], straight_in=r[1], run=r[4], start=r[5], second=r[6]) for r in rows if r[1] or r[2]])


def main():
    report = json.loads(json.dumps(dict(people=people(), bots=bots())), parse_float=lambda v: float(f"{float(v):.4g}"))
    (HERE / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    show(report)


def show(r):
    def cell(v, form=".1%"):
        return f"{v[0]:{form}} [{v[1]:{form}}, {v[2]:{form}}]"

    def line(name, v):
        print(f"{name:<22}{v['keeps']:>7,}{v['shots']:>7,}  {cell(v['keep']):<22}{cell(v['shoot']):<24}"
              f"{cell(v['shoot_minus_keep'], '+.1%')}")

    p, b = r["people"], r["bots"]
    print(f"{p['games']} games, {p['hard_shots']:,} hard shots, {p['keeps']:,} moments with the puck\n\n"
          f"His team scored within {AFTER} seconds\n{'Metres':<22}{'Keeps':>7}{'Shots':>7}  {'Kept it':<22}{'Shot':<24}Shot minus kept")
    for v in p["distance"]:
        line("{} to {}".format(*v["metres"]), v)
    line("8 to 20, in front", p["front"])
    line("8 to 20, wide", p["wide"])
    line("20 to 32", p["from_20_to_32_m"])
    print("Every moment with the puck counts, also right before his own shot")
    for v in p["distance"]:
        line("{} to {}".format(*v["metres"]), v["every_moment"])
    for name, v in p["every_moment"].items():
        line(name, v)
    print("Only moments with no shot of his own for three seconds")
    line("20 to 32 m", p["no_shot_for_3_s"]["20 to 32 m"])
    print("\nHard shots that went straight in:", ", ".join(
        "{}-{} m {} of {} ({:.1%})".format(*v["metres"], v["straight_in"], v["shots"], v["straight_in"] / v["shots"]) for v in p["distance"]))
    print("\nConceded within the same time, shot minus kept:", ", ".join(
        "{}-{} m {}".format(*v["metres"], cell(v["conceded"], "+.1%")) for v in p["distance"]))
    print(f"\nBots, 1v1 with goalies: {b['shifts']} different shifts, {b['shots']} different shots")
    for v in b["distance"]:
        print("  {} to {} m: {shots} shots, {on_target} on target, {straight_in} straight in, "
              "{team_scored_in_time} with a goal within 6 s".format(*v["metres"], **v))
    print("  " + "\n  ".join(json.dumps(v) for v in b["runs"] + b["scored"]))


if __name__ == "__main__":
    main()
