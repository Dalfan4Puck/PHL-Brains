"""What gets past the goalie? Needs numpy.

    python -m research.goalie.run              the goalie of our matches, from the films in progress/runs. Ten seconds
    python -m research.goalie.run --people     and the goalies of 112 human games. Needs packs 1-12, a few minutes the first time
    python -m research.goalie.drill --fetch    the same goalie in Codex's shooting drill, and the numbers behind the save rule

Writes results.json. Everything is turned so that the goalie stands at +z: x is sideways, "out" is the distance from the goal line.
A shot's line runs straight from the stick to where it reached the goal line.
"""
from argparse import ArgumentParser
from pathlib import Path
import gzip
import json
import math

import numpy as np

from examples.finish import weights
from examples.finish.goalie import G, beaten, beside, fly

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "progress" / "runs"
NET, HZ, GOALIE = 40.25924, 30, 3
METRES = (0, 7), (7, 16), (16, 999)
SECONDS, GAPS = ((0, .2), (.2, .45), (.45, 99)), ((0, .35), (.35, 99))
SIDE, QUICK, NEAR, WIDEST = 20, 24, (2, 12), 60             # a quick crossing: 20 degrees each side of the middle within 0.8 s
TURN = (0, .2), (.2, .4), (.4, 9)                           # change of the sine of the puck's angle in half a second
DRAWS = 4000
CLOSED = {f"G{n}" for n in range(113, 121)}                 # kept for the final test of our shooters, so nobody reads them here


def interval(values):
    return np.percentile(values, (2.5, 97.5)).tolist()


def room(puck, aim, goalie):
    """How far the line of the shot passes from his body, and at which part of the way (0 the stick, 1 the goal line)."""
    (x, out), (gx, gout) = puck, goalie
    dx, dz = aim - x, -out
    part = min(max(((gx - x) * dx + (gout - out) * dz) / max(dx * dx + dz * dz, 1e-6), 0), 1)
    return math.hypot(x + part * dx - gx, out + part * dz - gout), part


def films():
    """Every different recording of a house goalie: the puck (x, height, out), the goalie (x, out) and the shots at him."""
    known = set()
    for page in sorted(RUNS.glob("*.json")):
        run = json.loads(page.read_text(encoding="utf-8"))
        if "legs" not in run or not any(GOALIE in leg["roles"] for leg in run["legs"]):
            continue
        with gzip.open(page.with_name(page.name + ".gz"), "rt", encoding="utf-8") as f:
            recorded = json.load(f)
        for leg, film in zip(run["legs"], recorded, strict=True):
            copy = json.dumps(film)
            if copy in known:
                continue
            known.add(copy)
            at = np.array(film, float) / 100
            for side, slot in ((1, 9), (-1, 4)):
                if leg["roles"][slot] == GOALIE:
                    body = at[:, 3 + 4 * slot:5 + 4 * slot] * side
                    yield dict(film=len(known), run=page.stem, start=leg["start"], side=side, won=leg["goal"] == side,
                               puck=np.stack([at[:, 0] * side, at[:, 1], NET - side * at[:, 2]], 1),
                               goalie=np.stack([body[:, 0], NET - body[:, 1]], 1),
                               shots=[e for e in leg["events"] if e["event"] == "shot" and (e["actor"] < 5) == (side > 0)])


def last(r, e):
    """Did this shot bring the goal with which the film ends?"""
    return bool(r["won"]) and e is r["shots"][-1] and len(r["puck"]) / .3 - e["end"] <= 150


def on_target(recorded):
    """Different shots on target. The same start gives nearly the same shot in many runs, and we count it once. "keeper" only says
    that he touched it first. If the film ends with a goal within 1.5 s and nobody shot again, the puck went in off him: "off"."""
    out = []
    for r in recorded:
        crossed = [t for t, _ in crossings(r["puck"], r["goalie"])]
        for e in r["shots"]:
            if not e["onTarget"] or e["result"] not in ("goal", "plane", "keeper"):
                continue
            off = e["result"] == "keeper" and last(r, e)
            j = min(int(round(e["tick"] * .3)), len(r["puck"]) - 1)
            x, aim, out_ = r["puck"][j, 0], e["xy"][0] * r["side"], e["depth"]
            gap, part = room((x, out_), aim, r["goalie"][j])
            pace = (r["goalie"][j] - r["goalie"][max(j - 3, 0)]) * HZ / max(min(j, 3), 1)
            shot = dict(flight=(x, out_, max(r["puck"][j, 1], .05), e["speed"], aim, e["xy"][1], *r["goalie"][j], *pace),
                        run=r["run"], start=r["start"], side=r["side"], actor=e["actor"], tick=e["tick"], out=out_, speed=e["speed"],
                        goal=e["result"] != "keeper" or off, off=off, metres=math.hypot(x, out_), gap=gap,
                        crossed=any(t <= e["tick"] * .3 <= t + HZ for t in crossed),
                        seconds=float(part * math.hypot(aim - x, out_) / e["speed"]))
            if not any(s["start"] == shot["start"] and s["actor"] == shot["actor"] and s["goal"] == shot["goal"]
                       and abs(s["tick"] - shot["tick"]) <= 5 and abs(s["out"] - out_) < .5 and abs(s["speed"] - shot["speed"]) < 2
                       for s in out):
                out.append(shot)
    return out


def count(shots, *limits):
    """Goals and shots for which every (name, (low, high)) holds."""
    inside = [s for s in shots if all(low <= s[name] < high for name, (low, high) in limits)]
    return [sum(s["goal"] for s in inside), len(inside)]


def crossings(puck, goalie):
    """Ticks at which the puck crosses the middle quickly in front of the net, and to which side."""
    away = np.hypot(puck[:, 0], puck[:, 2])
    angle = np.degrees(np.arctan2(puck[:, 0], puck[:, 2]))
    ok = (puck[:, 2] > .8) & (away > NEAR[0]) & (away < NEAR[1]) & (np.abs(goalie[:, 1]) < 6)
    t = 0
    while t < len(puck) - 1:
        if ok[t] and ok[t + 1] and angle[t] * angle[t + 1] <= 0 and abs(angle[t] - angle[t + 1]) < WIDEST:
            to = np.sign(angle[t + 1] - angle[t]) or 1
            before = [q for q in range(max(0, t - 15), t + 1) if ok[q] and angle[q] * to < -SIDE]
            after = [q for q in range(t + 1, min(len(puck), t + 16)) if ok[q] and angle[q] * to > SIDE]
            if before and after and after[0] - before[-1] <= QUICK:
                yield t, to
                t += 15
                continue
        t += 1


def follow(puck, goalie, t, to):
    """Where the puck (sine of its angle) and the goalie are from 0.3 s before to 1.5 s after. Plus is the new side."""
    out = []
    for q in range(t - 9, t + 46, 3):
        there = 0 <= q < len(puck) and puck[q, 2] > .3
        out.append((to * puck[q, 0] / math.hypot(puck[q, 0], puck[q, 2]), to * goalie[q, 0]) if there else (np.nan, np.nan))
    return out


def late(rows):
    middle = np.nanmedian(np.array(rows), 0)
    return dict(crossings=len(rows), after=[dict(seconds=round((k * 3 - 9) / HZ, 1), puck=float(p), goalie=float(g))
                                            for k, (p, g) in enumerate(middle)])


def sorts(says, goal):
    """How often a goal gets the higher number when we take one goal and one save."""
    pairs = says[goal][:, None] - says[~goal]
    return float((pairs > 0).mean() + (pairs == 0).mean() / 2)


def rule(shots):
    """What the save rule of examples/finish says about these shots. It comes from the drill and has seen none of them.
    The intervals come from drawing whole starting positions, because their shots are alike."""
    x, out, high, speed, aim, end, gx, gout, vx, vout = np.array([s["flight"] for s in shots], float).T
    t, _ = fly(np.hypot(aim - x, out), speed, 0, high)
    rise = (end - high + .48 * G * t * t) / np.maximum(t * (1 - .25 * t), .01)      # back from the height on the goal line
    says = beaten(*beside((gx, gout, vx, vout), (x, out), aim, speed, rise, high), weights()["rule"])
    goal, near = np.array([s["goal"] for s in shots]), -np.array([s["metres"] for s in shots])
    start = np.array([s["start"] for s in shots])
    names, rng, more, ahead = np.unique(start), np.random.default_rng(3), [], []
    for _ in range(DRAWS):
        k = np.concatenate([np.flatnonzero(start == n) for n in rng.choice(names, len(names))])
        if 0 < goal[k].sum() < len(k):
            more.append(goal[k].sum() - says[k].sum())
            ahead.append(sorts(says[k], goal[k]) - sorts(near[k], goal[k]))
    rows = [(low, high, (says >= low) & (says < high)) for low, high in ((0, .1), (.1, .5), (.5, 1))]
    return dict(expected=float(says.sum()), more_came=[float(goal.sum() - says.sum()), *interval(more)], starts=len(names),
                rows=[dict(says=[low, high], shots=int(k.sum()), expected=float(says[k].sum()), goals=int(goal[k].sum())) for low, high, k in rows],
                goal_above_save=sorts(says, goal), distance_alone=sorts(near, goal), ahead_of_distance=interval(ahead))


def house():
    recorded = list(films())
    shots = on_target(recorded)
    rows, known, shot_after, scored = [], set(), 0, 0
    for r in recorded:
        for t, to in crossings(r["puck"], r["goalie"]):
            key = r["start"], round(t / 4), round(r["puck"][t, 2] * 2), to
            if key in known:
                continue
            known.add(key)
            rows.append(follow(r["puck"], r["goalie"], t, to))
            shot_after += any(t <= e["tick"] * .3 <= t + HZ for e in r["shots"])
            scored += any(t <= e["tick"] * .3 <= t + HZ and (e["result"] in ("goal", "plane") or last(r, e)) for e in r["shots"])
    return dict(runs=len({r["run"] for r in recorded}), films=len({r["film"] for r in recorded}), goalies=len(recorded), on_target=count(shots), off_him=sum(s["off"] for s in shots),
                metres=[count(shots, ("metres", m)) for m in METRES],
                grid=[[count(shots, ("gap", g), ("seconds", s)) for s in SECONDS] for g in GAPS],
                hard_from_7_to_16_m=count(shots, ("metres", METRES[1]), ("speed", (30, 99))),
                late=late(rows), shot_within_a_second=shot_after, goals_of_these=scored,
                goals_without_a_crossing=sum(s["goal"] and not s["crossed"] for s in shots), rule=rule(shots))


def people():
    from phl_brains.ctu.tracking import HALF, HEIGHT, shots
    from research.replays import games, load
    from research.when_to_shoot.run import SKATERS, scorers
    out, rows, every = [], [], 0
    for name in games("train"):
        if name in CLOSED:
            continue
        g = load(name)
        won = scorers(g)
        every += int((won != 0).sum())
        gap = np.linalg.norm(g.body[:, :, 7:10] - g.puck[:, None, :3], axis=-1)
        pace = np.linalg.norm(g.body[:, :, 2:4], axis=-1)
        for k, (a, z) in enumerate(zip(g.start, g.start[1:])):
            for side, slot in ((1, 9), (-1, 4)):
                puck = np.stack([g.puck[a:z, 0] * side, g.puck[a:z, 1], NET - side * g.puck[a:z, 2]], 1).astype(float)
                goalie = np.stack([g.body[a:z, slot, 0] * side, NET - side * g.body[a:z, slot, 1]], 1).astype(float)
                rows += [follow(puck, goalie, t, to) for t, to in crossings(puck, goalie)] if z - a > 60 else []
            hard = list(shots(g.puck[a:z], gap[a:z], pace[a:z], SKATERS))
            for n, s in enumerate(hard):
                side, last, t = (1 if s["actor"] < 5 else -1), a + s["frame"], min(a + s["frame"] + 1, z - 1)
                x, y, d = g.puck[t, 0] * side, float(g.puck[t, 1]), NET - g.puck[t, 2] * side
                vx, vy, vz = g.puck[t, 3] * side, float(g.puck[t, 4]), g.puck[t, 5] * side
                if vz <= 1 or d <= 0:
                    continue
                # The same rule for saved and scored shots: free flight from the first sample after the stick. The distance and the
                # turn are those of the last sample on the stick.
                aim, high = x + vx * d / vz, y + vy * d / vz - 4.905 * (d / vz) ** 2
                if abs(aim) > HALF or high > HEIGHT:
                    continue
                again = any((e["actor"] < 5) == (side > 0) for e in hard[n + 1:])
                keeper = g.body[t, 9 if side > 0 else 4, :2] * side
                far, part = room((x, d), aim, (keeper[0], NET - keeper[1]))
                angle = [g.puck[q, 0] * side / max(math.hypot(g.puck[q, 0], NET - g.puck[q, 2] * side), .1) for q in (last, max(a, last - 15))]
                out.append(dict(game=name, goal=bool(won[k] == side and not again and z - 1 - a <= s["arrival"] + 6),
                                metres=math.hypot(g.puck[last, 0], NET - g.puck[last, 2] * side), gap=far, seconds=float(part * d / vz), turn=abs(angle[0] - angle[1])))
    names = sorted({s["game"] for s in out})
    draws = np.random.default_rng(1).multinomial(len(names), np.full(len(names), 1 / len(names)), DRAWS)

    def share(*limits):
        """Goals, shots, and the 95% interval of the share from drawing whole games."""
        by = np.array([count([s for s in out if s["game"] == g], *limits) for g in names])
        drawn = draws @ by
        return [*by.sum(0).tolist(), *np.nanpercentile(drawn[:, 0] / np.maximum(drawn[:, 1], 1), (2.5, 97.5)).tolist()]

    return dict(games=len(names), all_goals=every, on_target=share(), metres=[share(("metres", m)) for m in METRES],
                grid=[[share(("gap", g), ("seconds", s)) for s in SECONDS] for g in GAPS],
                turn=[dict(metres=m, by_turn=[share(("metres", m), ("turn", t)) for t in TURN]) for m in ((0, 5), (5, 9), (9, 16))],
                late=late(rows))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--people", action="store_true", help="Also read the 112 open human games.")
    args = p.parse_args()
    target = HERE / "results.json"
    report = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    report["house"] = house()
    if args.people:
        report["people"] = people()
    report = json.loads(json.dumps(report), parse_float=lambda v: float(f"{float(v):.4g}"))
    target.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
