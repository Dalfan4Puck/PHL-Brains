"""What do people do in the last ten metres before the net that our forwards do not, and which of it goes with goals?

    python -m research.last_ten_metres.bots --fetch     once: our own recordings, 530 MB
    python -m research.last_ten_metres.run              about six minutes, writes results.json and goals.svg
    python -m research.last_ten_metres.run --keep FILE  keeps the measured rows in FILE, so that a second look takes seconds

Needs NumPy and packs 1 to 11 as arrays (research/replays.py). Games after G110 are not read.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from research.approach.run import effect, rest
from research.last_ten_metres import bots
from research.last_ten_metres.measure import ENDS, LINE, SHORTEST, WINDOWS, carry_rows, clip_of, path, shot_rows, spot_rows, table
from research.last_ten_metres.sayings import SAYINGS, facts
from research.last_ten_metres.shots import NET
from research.last_ten_metres.worth import worth

HERE = Path(__file__).resolve().parent
GAMES, FIND = range(1, 111), 80         # packs 1 to 11. Packs 1 to 8 find, packs 9 to 11 check
SPOTS = 10., 8., 6.                     # metres from the skater to the net: the same spot
CARRY = .5                              # seconds with the puck before the shot: a shot after a carry
IN_NET = 0., 5.                         # metres in front of the goal line: the goalie is there
MOVE, BACK = .5, .25                    # metres across his body in the last half second: a move, and there and back
OFF = 0., .5, .75, 1., 1.5, 99.         # metres from the goalie to the line between the puck and the middle of the net
LATE = .75                              # metres: the goalie is off
DRAWS = 2000


# The rows of people and bots, from the same code

def rows(clips):
    """clips: the clip, the side that attacks, our skater or None for the whole team, and tags for every row."""
    kept, paths, minutes, goals = {"shots": [], "carries": [], "spots": []}, [], 0., 0
    for clip, side, me, tag in clips:
        near = [q for q in clip.shots[side] if q["metres"] < LINE and NET - side * clip.puck[q["at"], 2] > 0]
        for q, r in zip(near, shot_rows(clip, side), strict=True):
            if me in (None, q["actor"]):
                kept["shots"].append({**r, **facts(clip, side, q), **tag})
                paths.append(path(clip, side, q))
        kept["carries"] += [{**r, **tag} for r in carry_rows(clip, side) if me in (None, r["actor"])]
        kept["spots"] += [{**r, **tag, "spot": m} for m in SPOTS for r in spot_rows(clip, side, m) if me in (None, r["actor"])]
        minutes += len(clip.puck) / 1800 / (2 if tag["both"] else 1)
        goals += clip.won == side
    return {"minutes": minutes, "goals": goals, "paths": np.array(paths, "f4").reshape(-1, 31, 7),
            **{f"{kind}/{k}": v for kind, found in kept.items() for k, v in table(found).items()}}


def people(games=GAMES):
    from research.replays import load
    from research.when_to_shoot.run import scorers
    for n in games:
        g = load(f"G{n:03d}")
        won = scorers(g)
        for k, part in enumerate(g.stretches()):
            if part.stop - part.start < 10:
                continue
            clip = clip_of(g.puck[part].astype(float), g.body[part].astype(float), g.touch[part], g.hand[k], won=int(won[k]), flag=g.flag[part])
            for side in (1, -1):
                yield clip, side, None, dict(unit=n, both=1)
        print(f"\rG{n:03d}", end="", flush=True)
    print()


def duel(name, folder, series):
    for j, me, _, clip in bots.shifts(name, folder):
        yield clip_of(**clip), 1 if me < 5 else -1, me, dict(unit=100 * series + j, both=0)


def drill(name, folder):
    for row, game, _, clip in bots.attacks(name, folder):
        yield clip_of(**clip), 1, None, dict(unit=game, both=0, row=row)


def measured(folder):
    """The rows of everybody, by name."""
    out = {"people": rows(people())}
    for name in bots.ATTACKS:
        out[f"drill {name}"] = rows(drill(name, folder))
    for i, name in enumerate(bots.DUELS):
        out[f"match {name}"] = rows(duel(name, folder, i))
        print(name, flush=True)
    return out


def kind(found, name, *only):
    """One kind of rows of one or more series as columns."""
    parts = [found[k] for k in only if f"{name}/at" in found[k]]
    return {k.split("/", 1)[1]: np.concatenate([p[k] for p in parts]) for k in parts[0] if k.startswith(f"{name}/")
            and all(k in p for p in parts)} if parts else {}


def pick(d, keep):
    return {k: v[keep] for k, v in d.items()}


# Numbers with their intervals. Whole games are drawn for people and for the drill, whole shifts for matches

def ratio(top, unit, bottom=1., digits=3):
    top, bottom = np.broadcast_arrays(np.asarray(top, float), np.asarray(bottom, float))
    if not len(top) or not bottom.sum():
        return None
    names, i = np.unique(unit, return_inverse=True)
    a, b = np.bincount(i, top), np.bincount(i, bottom)
    w = np.random.default_rng(1).multinomial(len(names), np.full(len(names), 1 / len(names)), DRAWS)
    with np.errstate(all="ignore"):
        drawn = (w @ a) / (w @ b)
    return [round(float(v), digits) for v in (a.sum() / b.sum(), *np.nanpercentile(drawn, (2.5, 97.5)))]


def middle(v, unit, digits=2):
    """The middle value and its interval."""
    ok = np.isfinite(v)
    v, unit = v[ok], unit[ok]
    if not len(v):
        return None
    parts, rng = [v[unit == u] for u in np.unique(unit)], np.random.default_rng(1)
    drawn = [np.median(np.concatenate([parts[i] for i in rng.integers(len(parts), size=len(parts))])) for _ in range(300)]
    return [round(float(x), digits) for x in (np.median(v), *np.percentile(drawn, (2.5, 97.5)))]


def count(hits, unit):
    """Hits, tries, and the share with its interval."""
    return [int(np.sum(hits)), len(hits), *(ratio(hits, unit) or [None] * 3)]


def interval(v, error):
    return [round(float(x), 1) for x in (v, v - 1.96 * error, v + 1.96 * error)]


# 1. How a carry ends, and what he does with the puck

def carrying(c):
    c = pick(c, c["samples"] >= SHORTEST)
    unit, with_puck = c["unit"], c["seconds"]
    return dict(carries=len(unit), units=len(np.unique(unit)), seconds=round(float(with_puck.sum())),
                ends={e: ratio(c["end"] == i, unit) for i, e in enumerate(ENDS)}, on_target=ratio(c["on"], unit), goal=ratio(c["goal"], unit),
                blade_changes=ratio(c["blade_changes"], unit, with_puck, 2), puck_changes=ratio(c["puck_changes"], unit, with_puck, 2),
                against=middle(c["against"], unit), against_fast=ratio(c["against_fast"] * with_puck, unit, with_puck),
                blade_far=ratio(c["far_gap"] * with_puck, unit, with_puck), blade_way=ratio(c["blade_way"], unit, with_puck, 1),
                speed=middle(c["speed_mean"], unit, 1), toward=middle(c["toward_mean"], unit, 1))


# 2. The shot after a carry

SHOWN = "metres angle speed toward had rival_blade shot_speed height body_far turn goalie_out room gap".split()


def in_net(s):
    return (s["goalie_out"] > IN_NET[0]) & (s["goalie_out"] < IN_NET[1])


def carried(s):
    """Shots after half a second with the puck, with a goalie in the net."""
    return pick(s, (s["had"] >= CARRY) & in_net(s))


def shape(s, window=".5"):
    """0: the puck stayed at one side of him, 1: it went one way, 2: there and back."""
    far, net = s[f"body_far {window}"], s[f"body_net {window}"]
    return np.where(far < MOVE, 0, np.where(far - net < BACK, 1, 2))


def shooting(s):
    unit, at = s["unit"], shape(s)
    out = dict(shots=len(unit), on_target=count(s["on"], unit), goals=int(s["goal"].sum()), hard=ratio(s["hard"], unit), middle={},
               off=ratio(abs(s["goalie_line"]) >= LATE, unit), blade_changed=ratio(s["blade_changes 1"] > 0, unit),
               shape=[ratio(at == k, unit) for k in range(3)])
    for name in SHOWN:
        column = name if name in s else f"{name} .5"
        out["middle"][column] = middle(np.clip(s[column], 0, None) if name == "height" else s[column], unit)
    out["middle"]["off the line"] = middle(abs(s["goalie_line"]), unit)
    return out


def arrival(s):
    """How he got the puck that he shot, and the goals from it."""
    carry, mate, rebound = s["had"] >= CARRY, s["mate_before"] > 0, s["rebound"] > 0
    parts = {"after half a second or more with the puck": carry, "sooner, a teammate had it before": ~carry & mate,
             "sooner, off the goalie": ~carry & rebound, "sooner, a loose or stolen puck": ~carry & ~mate & ~rebound}
    return {k: dict(shots=int(m.sum()), on_target=int(s["on"][m].sum()), goals=int(s["goal"][m].sum())) for k, m in parts.items()}


def off_the_line(s):
    """Goals by how far the goalie is from the line between puck and net when the puck leaves the stick."""
    s = pick(s, (s["on"] > 0) & in_net(s))
    off = abs(s["goalie_line"])
    parts = {"all": off >= 0, "from under 5.5 m": s["metres"] < 5.5, "from 5.5 m on": s["metres"] >= 5.5}
    return {name: [count(s["goal"][m], s["unit"][m]) for a, b in zip(OFF, OFF[1:]) for m in [part & (off >= a) & (off < b)]]
            for name, part in parts.items()}


# 3. Like with like

def begin(s):
    """Where he shoots from, how close the rivals are and how long he has had the puck."""
    return np.column_stack([s["metres"], s["out"], s["angle"], np.minimum(s["rival_blade"], 10), np.minimum(s["rival_body"], 10),
                            s["between"], np.minimum(s["had"], 3)])


def contrast(y, groups, start, unit):
    """Differences to the first group at the same start, in points: least squares, errors by whole games."""
    x = (start - start.mean(0)) / np.maximum(start.std(0), 1e-9)
    x = np.c_[np.ones(len(y)), groups, x, x[:, :3] ** 2]
    inverse = np.linalg.pinv(x.T @ x)
    slope = inverse @ x.T @ y
    names, i = np.unique(unit, return_inverse=True)
    sums = np.zeros((len(names), x.shape[1]))
    np.add.at(sums, i, x * (y - x @ slope)[:, None])
    error = np.sqrt(np.maximum(np.diag(inverse @ (sums.T @ sums) @ inverse), 0) * len(names) / (len(names) - 1))
    return [interval(100 * slope[k], 100 * error[k]) for k in range(1, groups.shape[1] + 1)]


def last_half_second(s):
    """The three shapes of the last half second: how often the goalie was off, and the goals."""
    at, off, on, half = shape(s), abs(s["goalie_line"]) >= LATE, s["on"] > 0, s["unit"] <= FIND
    groups = np.column_stack([at == 1, at == 2]).astype(float)
    out = dict(table=[dict(shots=int((at == k).sum()), metres=round(float(np.median(s["metres"][at == k])), 1), off=count(off[at == k], s["unit"][at == k]),
                           goals=count(s["goal"][(at == k) & on], s["unit"][(at == k) & on])) for k in range(3)])
    for name, part in (("all", at >= 0), ("packs 1 to 8", half), ("packs 9 to 11", ~half)):
        out[name] = {title: contrast(y[m].astype(float), groups[m], begin(pick(s, m)), s["unit"][m])
                     for title, y, m in (("off", off, part), ("goals", s["goal"], part & on))}
    out["limits"] = []                                              # the answer must not hang on the two limits
    for far in (.35, .5, .7):
        for back in (.15, .25, .4):
            a, b = s["body_far .5"][on], s["body_net .5"][on]
            groups = np.column_stack([(a >= far) & (a - b < back), (a >= far) & (a - b >= back)]).astype(float)
            out["limits"].append([far, back, int(groups[:, 1].sum()), contrast(s["goal"][on], groups, begin(pick(s, on)), s["unit"][on])[1]])
    return out


def sayings(s):
    """What players say: how often it was done before goals and before saves, and the goals at the same place with it and without it."""
    s = pick(s, in_net(s))
    on, half, out = s["on"] > 0, s["unit"] <= FIND, {}
    for name, rule in SAYINGS.items():
        done = rule(s)
        fits = np.isfinite(done)

        def points(part, y="goal"):
            m = part & fits
            return contrast(s[y][m].astype(float), done[m, None], begin(pick(s, m)), s["unit"][m])[0]
        r = dict(done=ratio(done[fits], s["unit"][fits]))
        for title, m in (("before goals", on & (s["goal"] > 0)), ("before saves", on & (s["goal"] == 0))):
            r[title] = count(done[m & fits], s["unit"][m & fits])
        for title, m in (("with", done == 1), ("without", done == 0)):
            r[title] = count(s["goal"][m & on], s["unit"][m & on])
        r["same place"], r["packs 1 to 8"], r["packs 9 to 11"] = points(on), points(on & half), points(on & ~half)
        r["same place, all shots"] = points(on | True) if fits.sum() > (fits & on).sum() else None
        error = (r["same place"][2] - r["same place"][1]) / 3.92
        steady = r["packs 1 to 8"][0] * r["packs 9 to 11"][0] > 0
        r["holds"] = bool(abs(r["same place"][0]) > 2.94 * error and steady)      # 15 sayings: 5% for all of them together
        r["leans"] = bool(abs(r["same place"][0]) > 1.96 * error)
        out[name] = r
    return out


HABITS = {**{f"{k} {w}": f"{k} {w}" for w in WINDOWS for k in ("turn", "mouth_net", "mouth_fast", "hands", "feet", "body_net", "body_far", "body_fast",
                                                              "blade_changes", "puck_changes")},
          "speed": "speed", "toward the net": "toward", "nose off the net": "nose", "puck beside him": "side", "puck ahead": "ahead",
          "puck against his body": "slip", "blade to puck": "reach", "shot speed": "shot_speed", "height": "height", "since the last move": "since body",
          "shot past the goalie": "gap", "goalie off the line": "goalie_line", "goalie late": "late", "goalie out": "goalie_out",
          "goalie off half a second before": "line .5"}
SIZE = "nose", "side", "goalie_line", "line .5"                     # the size counts, not the sign


def habits(s, redraws=60):
    """Points of the outcome for one spread more of a habit, at the same start. Shuffled outcomes say what luck gives."""
    columns = []
    for column in HABITS.values():
        v = np.abs(s[column]) if column in SIZE else s[column]
        columns.append(np.clip(v, 0, 1.6) if column == "height" else np.minimum(v, 1) if column == "since body" else v)
    x, half, unit, start = np.nan_to_num(np.column_stack(columns)), s["unit"] <= FIND, s["unit"].astype(int), begin(s)
    spread = x.std(0)
    x = np.clip((x - x.mean(0)) / spread, -4, 4)
    rng, out = np.random.default_rng(1), {"looked at": len(HABITS), "spread": dict(zip(HABITS, np.round(spread, 2).tolist()))}

    def halves(left, done, unit, half):
        (a, e), (b, f) = (effect(left, done, unit, part) for part in (half, ~half))
        return a, e, b, f, (abs(a / e) > 2.9) & (abs(b / f) > 1.96) & (a * b > 0)

    for name, y, m in (("goal per shot on target", s["goal"], s["on"] > 0), ("goal per shot", s["goal"], s["on"] > -1)):
        y, start_, unit_, half_ = y[m].astype(float), start[m], unit[m], half[m]
        left, done = rest(start_, y, unit_), rest(start_, x[m], unit_)
        a, e, b, f, holds = halves(left, done, unit_, half_)
        every, error = effect(left, done, unit_, half_ | True)
        chance = np.clip(y - left, .01, .99)
        by_luck = sum(int(halves(rest(start_, (rng.random(len(y)) < chance).astype(float), unit_), done, unit_, half_)[-1].sum()) for _ in range(redraws))
        out[name] = dict(shots=len(y), hits=int(y.sum()), holds=[k for k, ok in zip(HABITS, holds) if ok], by_luck=round(by_luck / redraws, 2),
                         points={k: dict(all=interval(every[i], error[i]), find=interval(a[i], e[i]), check=interval(b[i], f[i]))
                                 for i, k in enumerate(HABITS)})
    return out


# 4. From the same spot: what he did in the half second before it, and what came of it

BEFORE = "body_far", "turn", "blade_changes", "puck_changes", "stick", "front", "slide", "reach", "speed", "toward"


def same_spot(t):
    """Every carry in which the skater comes within 10, 8 or 6 m of the net after half a second with the puck. Lost pucks count."""
    t = pick(t, in_net(t))
    unit = t["unit"].astype(int)
    start = np.column_stack([t["metres"], t["spot"] == 8, t["spot"] == 6, t["angle"], np.minimum(t["rival_blade"], 10),
                             np.minimum(t["rival_body"], 10), t["between"], abs(t["nose"]), np.minimum(t["had"], 4)])
    x = np.column_stack([t[k] for k in BEFORE])
    spread = x.std(0)
    x = np.clip((x - x.mean(0)) / spread, -4, 4)
    half, done = unit <= FIND, rest(start, x, unit)
    out = dict(carries=len(unit), by_line=[int((t["spot"] == m).sum()) for m in SPOTS], spread=dict(zip(BEFORE, np.round(spread, 2).tolist())))
    lost = np.isin(t["end"], [ENDS.index(k) for k in ("rival", "goalie", "loose")])
    for name, y in (("goal", t["goal"] > 0), ("shot", t["end"] == 0), ("lost", lost)):
        left = rest(start, y.astype(float), unit)
        parts = [effect(left, done, unit, m) for m in (half | True, half, ~half)]
        out[name] = dict(share=ratio(y, unit), points={k: [interval(a[i], e[i]) for a, e in parts] for i, k in enumerate(BEFORE)})
    return out


def results(found):
    s, c, t = (kind(found, k, "people") for k in ("shots", "carries", "spots"))
    mine = carried(s)
    alone = (c["rival_blade"] >= 3) & (c["between"] == 0)
    out = {"people": dict(
        games=len(np.unique(c["unit"])), minutes=round(float(found["people"]["minutes"])), goals=int(found["people"]["goals"]),
        shots=len(s["unit"]), on_target=int(s["on"].sum()), goals_inside=int(s["goal"].sum()), soft_goals=int((s["goal"] * (1 - s["hard"])).sum()),
        arrival=arrival(s), carrying={"all": carrying(c), "nobody near": carrying(pick(c, alone)), "a rival within 3 m": carrying(pick(c, c["rival_blade"] < 3))},
        shooting=shooting(mine), last=last_half_second(mine), off=off_the_line(s), worth=worth(s), sayings=sayings(s), habits=habits(mine), spot=same_spot(t))}
    matches, ours = [k for k in found if k.startswith("match ")], {}
    groups = {**{f"drill {k}": [f"drill {k}"] for k in bots.ATTACKS}, "all drills": [f"drill {k}" for k in bots.ATTACKS], "all matches": matches,
              "Flow": [f"match {k}" for k in bots.FLOW], **{k: [k] for k in matches}}
    for name, only in groups.items():
        shots = kind(found, "shots", *only)
        after = carried(shots) if shots else {}
        ours[name] = r = dict(name=(bots.ATTACKS.get(name.split()[-1]) or bots.DUELS.get(name.split()[-1], [0, name])[1]), series=len(only),
                              minutes=round(float(sum(found[k]["minutes"] for k in only)), 1), goals=int(sum(found[k]["goals"] for k in only)),
                              carrying=carrying(kind(found, "carries", *only)), shots=len(shots.get("unit", ())),
                              on_target=int(sum(shots.get("on", ()))), goals_inside=int(sum(shots.get("goal", ()))), shots_after_a_carry=len(after.get("unit", ())))
        if name.startswith(("drill", "all")):
            r.update(shooting=shooting(after) if len(after["unit"]) >= 10 else None, off=off_the_line(shots)["all"],
                     last=[count(after["goal"][m], after["unit"][m]) for k in range(3) for m in [(shape(after) == k) & (after["on"] > 0)]],
                     sayings={k: count(v[np.isfinite(v)], shots["unit"][np.isfinite(v)]) for k, rule in SAYINGS.items() for v in [rule(shots)]})
        if name == "all drills":
            r["worth"] = worth(shots)
    out["ours"] = ours
    return out


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--folder", type=Path, default=bots.DEFAULT)
    p.add_argument("--keep", type=Path, help="a file for the measured rows. Read if it exists")
    args = p.parse_args()
    if args.keep and args.keep.exists():
        found = {}
        with np.load(args.keep, allow_pickle=False) as f:
            for k in f.files:
                name, column = k.split("|")
                found.setdefault(name, {})[column] = f[k]
    else:
        if bots.missing(args.folder):
            p.error("The recordings of our own forwards are missing. Get them with python -m research.last_ten_metres.bots --fetch")
        found = measured(args.folder)
        if args.keep:
            args.keep.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.keep, **{f"{name}|{k}": v for name, columns in found.items() for k, v in columns.items()})
    out = results(found)
    (HERE / "results.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    from research.last_ten_metres.draw import draw
    (HERE / "goals.svg").write_text(draw(found), encoding="utf-8")
    show(out)


def show(out):
    p = out["people"]
    print("{goals} goals, {goals_inside} from inside ten metres. {shots} shots, {on_target} on target".format(**p))
    for name, c in {"people": p["carrying"]["all"], **{f"{k} ({v['name']})": v["carrying"] for k, v in out["ours"].items()}}.items():
        if c["carries"]:
            print("{:60s} {:5d} carries, shot {:3.0%}, blade changes {:.2f} a second".format(name, c["carries"], c["ends"]["shot"][0], c["blade_changes"][0]))
    for name, r in p["sayings"].items():
        print("{:75s} goals {:3.0%} saves {:3.0%} same place {:+5.1f} [{:+.1f}, {:+.1f}] {}".format(
            name, r["before goals"][2], r["before saves"][2], *r["same place"], "HOLDS" if r["holds"] else "leans" if r["leans"] else ""))


if __name__ == "__main__":
    main()
