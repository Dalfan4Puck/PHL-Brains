"""Play three independent neural approaches against a carrier that learned to escape."""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from research.brain import openings
from . import angles, melee, pool, recount, run, scrimmage, turns

TOTAL = 2520
FIELDS = scrimmage.FIELDS_OUT + [
    "jerks",
    "carving",
    "wonAfterLate",
    "clearAfterLate",
    "deniedAfterLate",
    "anyLate",
]


def starts(a):
    # Reuse only the original training openings, never the observed outcomes.
    # Balance source games before drawing the first decision.
    rows = [pool.load(s, "learn") for s in (a.race, a.wide, a.rush)]
    games = pool.GROUPS["learn"]
    count = TOTAL // len(games)
    rng = np.random.default_rng(319905)
    kept = []
    for game in games:
        piles = [list(rng.permutation(np.flatnonzero(r["game"] == game))) for r in rows]
        stamps = []
        while len(stamps) < count and any(piles):
            for j, pile in enumerate(piles):
                if not pile or len(stamps) >= count:
                    continue
                idx = pile.pop()
                tick = int(rows[j]["tick"][idx])
                if any(abs(tick - prev) < 72 for prev in stamps):
                    continue
                kept.append((j, idx))
                stamps.append(tick)
        if len(stamps) != count:
            raise ValueError(f"Not enough spaced starts in training game {game} ({len(stamps)})")
    if len(kept) != TOTAL:
        raise ValueError("Wrong schedule")
    out = {k: np.stack([rows[j][k][idx] for j, idx in kept]) for k in rows[0] if k != "kind"}
    out["kind"] = np.full(TOTAL, "practice angle")
    out["source"] = np.asarray([j for j, idx in kept])
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **out)
    print(run.digest(a.dest), np.bincount(out["source"]))


def more(live, raw, start, slot, decision):
    from phl_brains.ctu import score, geometry as g
    from . import review

    b, h = score.samples(live.frames, raw)
    i, j = slot, 5 - slot
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    mine, other = (owner == i), (owner == j)
    stick = g.blade(b)[0]
    me = g.flat(b[:, i, 4:7])
    rival = g.flat(b[:, j, 4:7])
    line = np.asarray([0, g.NET if i else -g.NET]) - rival
    behind = ((rival - me) * g.unit(line)).sum(-1) > 0.65
    path = np.asarray([0, g.NET if i else -g.NET]) - g.flat(puck[:, :3])
    d = g.length(path)
    speed = (g.flat(puck[:, 3:6]) * g.unit(path)).sum(1)
    touch = (h[:, i, 0] > 0.5) & (h[:, i, 1] > 0.003)
    hits = review.disruptions(other, mine, touch, (h[:, :, 6:8] > 0).any((1, 2)), d, speed, behind)
    held = clear = timed = any_reach = False
    for v in hits:
        t = v["tick"]
        if t < start or not v["beaten"]:
            continue
        any_reach = True
        if t + 100 > len(other) or other[t : t + 100].any():
            continue
        timed = True
        held |= bool(v["held"])
        u = t + 29
        clear |= bool(
            not v["held"]
            and g.length(stick[u, j] - puck[u, :3]) > 1.4
            and d[u] >= d[t - 1]
            and speed[u] <= 0.0
        )
    steps = np.stack(live.commands)[max(0, decision - 2) :, i, 6:8]
    w = np.diff(steps, axis=0)
    sharp = (w[1:] * w[:-1] < 0) & (np.minimum(abs(w[1:]), abs(w[:-1])) > 3.0)
    moving = g.length(g.flat(b[:, i, 11:14])) >= 4
    from research.mentor.outcomes import stretches

    usable = (mine & moving & ~stretches(mine & touch, 50))[start:].sum()
    return np.array([sharp.any(1).sum(), usable, held, clear and not held, timed, any_reach], dtype="f")


def trial(ice, op, team, models, seed):
    base, attacker, checker, runner = models
    seat = 1 - int(op.focus) // 5

    def fresh():
        players = [team.new((base, attacker)[seat ^ k], seed + k) for k in (0, 1)]
        mark = team.new(checker, seed + seat).steer.check
        route = team.new(runner, seed + seat).lane.select
        players[seat].steer = angles.Decide(mark, route, lambda x: (0, 0.0), once=True)
        for player in players:
            player.reset()
        return players

    pair = fresh()
    decision = pair[seat].steer
    warm = scrimmage.prefix(ice, op, pair, decision, 180, 36)
    if warm is None:
        return None, "outside"
    tick, x = decision.first
    path, clone = turns.restore(op, warm, tick, fresh)
    start = sum(map(len, path.raw))
    n = len(angles.OPTIONS)
    scores = np.zeros((n + 1, len(FIELDS)), "f")
    changes = np.zeros(n + 1, "i1")
    drift = 0.0
    # The original twice. Every branch starts with the same two recurrent memories.
    for k in np.random.default_rng(seed + 867).permutation(n + 1):
        for _ in range(4):
            live = scrimmage.Ice(ice, op, 180)
            if melee.repeat(live, path):
                break
        else:
            return None, "prefix"
        actors = clone()
        bot = actors[seat].steer
        bot.select = lambda q, index=int(k) % n: (index, 0.0)
        for j in range(angles.HORIZON):
            done = live.step(actors)
            if not j:
                if bot.first is None or bot.first[0] != tick:
                    return None, "changed"
                drift = max(drift, float(np.max(abs(bot.first[1] - x))))
                if drift > 0.20:
                    return None, "drift"
            if done:
                break
        raw = np.concatenate(live.raw)
        scores[k] = np.r_[
            scrimmage.outcome(live.frames, raw, start, 5 * seat), more(live, raw, start, 5 * seat, tick)
        ]
        changes[k] = bot.changes
    if not np.isfinite(scores).all() or changes[[0, -1]].any():
        raise ValueError("Invalid comparison")
    return dict(x=x, scores=scores, changes=changes, drift=np.float32(drift), step=tick), "used"


def collect(a):
    from research.flight.local import open_ice

    if not 0 <= a.shard < a.parts or a.start < 0 or min(a.count, a.batch) < 1:
        raise ValueError("Invalid partition")
    if a.attacker not in (a.base, a.evade):
        raise ValueError("Invalid opponent")
    fields = FIELDS
    torch.set_num_threads(1)
    q = pool.load(a.source, "learn")
    team = run.Team(a.brain, a.wrist)
    roster = (a.base, a.attacker, a.turn, a.route)
    spec = [run.digest(k) for k in (a.brain, a.wrist, *roster, a.source)]
    if spec[2:-1] != [
        recount.SWITCH,
        recount.EVADE if a.attacker == a.evade else recount.SWITCH,
        recount.ANTICIPATE,
        recount.ANGLECUT,
    ]:
        raise ValueError("Unexpected player")
    if len(q["game"]) != TOTAL or not (q["kind"] == "practice angle").all():
        raise ValueError("Unknown source")
    models = tuple(map(str, roster))
    todo = np.random.default_rng(a.seed).permutation(len(q["game"]))[a.start : a.start + a.count][
        a.shard :: a.parts
    ]
    folder = a.dest / f"practice-{a.shard:02d}"
    folder.mkdir(parents=True, exist_ok=a.resume)
    began = monotonic()
    tally = Counter()
    with ExitStack() as stack, torch.inference_mode():

        def fresh():
            return stack.enter_context(
                open_ice(folder / ("ice-" + str(len(list(folder.glob("ice-*"))))))
            )

        ice = fresh()
        for z in range(0, len(todo), a.batch):
            f = folder / f"b-{z:05d}.npz"
            part = todo[z : z + a.batch]
            if a.resume and f.exists():
                with np.load(f, allow_pickle=False) as old:
                    if not (
                        np.array_equal(old["attempts"], part)
                        and int(old["seed"]) == a.seed
                        and np.array_equal(old["models"], spec)
                        and np.array_equal(old["actions"], angles.OPTIONS)
                        and list(old["fields"]) == fields
                        and old["horizon"] == angles.HORIZON
                    ):
                        raise ValueError("Different practice settings")
                continue
            if (a.dest / "stop").is_file():
                break
            trials = []
            for j in part:
                op = openings.built(q, j)
                tally["attempted"] += 1
                try:
                    r, why = trial(ice, op, team, models, a.seed + int(j) * 2)
                except FloatingPointError:
                    stack.close()
                    ice = fresh()
                    tally["unstable"] += 1
                    continue
                tally[why] += 1
                if r is None:
                    continue
                r["route"] = np.array([q["game"][j], q["tick"][j], op.focus, int(j)], "i8")
                trials.append(r)
                v = r["scores"]
                noise = np.max(abs(v[0, 7:9] - v[-1, 7:9])) > 0.08 or v[0, 17] != v[-1, 17]
                tally["noise"] += int(noise)
                tally["effect"] += int(r["changes"].max() > 0)
                tally["possibility"] += int(v[:, 1].max() > v[0, 1])
                tally["late"] += int(v[:, 25].max() > v[0, 25])
            data = {k: np.stack([r[k] for r in trials]) for k in trials[0]} if trials else {}
            with f.with_suffix(".part").open("xb") as file:
                np.savez_compressed(
                    file,
                    **data,
                    attempts=part,
                    models=spec,
                    seed=a.seed,
                    actions=angles.OPTIONS,
                    fields=fields,
                    horizon=angles.HORIZON,
                )
            f.with_suffix(".part").rename(f)
            print(z, dict(tally), round(monotonic() - began, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="sub", required=True)
    s = sub.add_parser("starts")
    for key in ("race", "wide", "rush", "dest"):
        s.add_argument(key, type=Path)
    c = sub.add_parser("collect")
    for key in ("brain", "wrist", "base", "turn", "route", "evade", "source", "dest"):
        c.add_argument(key, type=Path)
    c.add_argument("--ordinary", action="store_true")
    for key, default in [
        ("start", 0),
        ("count", TOTAL),
        ("seed", 724461),
        ("parts", 1),
        ("shard", 0),
        ("batch", 5),
    ]:
        c.add_argument("--" + key, type=int, default=default)
    c.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.sub == "starts":
        starts(a)
    else:
        a.attacker = a.base if a.ordinary else a.evade
        collect(a)
