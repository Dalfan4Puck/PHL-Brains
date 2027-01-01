"""Repeated native lessons at a contested stick movement, one player changed at a time."""

from pathlib import Path
from collections import Counter
from contextlib import ExitStack
from time import monotonic
import json
import argparse

import torch
import numpy as np
from research.brain import openings
from phl_brains.ctu import score, geometry as g
from . import hands, flow, intent, pool, run, scrimmage, turns, melee, review, guard

TOTAL = 3400
FIELDS = (
    scrimmage.FIELDS_OUT
    + "denied convert sustained heldOff knockedFree reversals jerk bladeTravel crossed".split()
)
STOP = 58


def mix(paths):
    # Use the close contests first. Later pools can fill in rushes at different times.
    examples = []
    seen = {}
    for path in paths:
        data = pool.load(path, "learn")
        ids = []
        for j, (game, time) in enumerate(zip(data["game"], data["tick"])):
            prev = seen.setdefault(game, [])
            if all(abs(other - time) >= 45 for other in prev):
                ids.append(j)
                prev.append(time)
        examples.append({k: v[ids] for k, v in data.items()})
    full = {k: np.concatenate([s[k] for s in examples])[:TOTAL] for k in examples[0]}
    if len(full["game"]) != TOTAL:
        raise ValueError("Missing approach starts")
    return full


def minds(parent, guide, risk):
    digest = run.digest(parent)
    with np.load(guide, allow_pickle=False) as f:
        cfg = json.loads(f["settings"].tobytes())["motionGuide"]
        if cfg["base"] != digest:
            raise ValueError("Different wrist")
        parts, _ = flow.read(f, cfg)
    with np.load(risk, allow_pickle=False) as f:
        meta = json.loads(f["meta"].tobytes())
        if meta["reader"] != digest:
            raise ValueError("Different reader")
        reader = intent.read(f, meta)
    return (*parts, reader)


def detail(raw, frames, orders, start, seat, decision):
    """Only labels see blade contacts or rider position at full speed."""
    b, h = score.samples(frames, raw)
    i = 5 * seat
    j = 5 - i
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    mine = owner == i
    foe = owner == j
    depth = np.linalg.norm(g.flat(puck[:, :3]) - np.array([0, g.NET * (1 if seat else -1)]), axis=1)
    touch = (h[:, i, 0] > 0.5) & (h[:, i, 1] > 0.003)
    blocked = (h[:, :, 6:8] > 0).any((1, 2))
    hits = review.disruptions(
        foe, mine, touch, blocked, depth, np.zeros(len(depth)), np.zeros(len(depth), bool)
    )
    good = [
        r
        for r in hits
        if start - 42 <= r["tick"]
        and r["tick"] + 100 <= len(mine)
        and not foe[r["tick"] : r["tick"] + 100].any()
    ]
    denied = len(mine) - start >= 100 and not foe[start : start + 100].any()
    previous = mine[start - 1]
    enemy = foe[start - 1]
    wrist = np.stack(orders)[max(0, decision - 2) : decision + 8, i, 6:8]
    rate = np.diff(wrist, axis=0)
    flick = ((rate[1:] * rate[:-1] < 0) & (np.minimum(abs(rate[1:]), abs(rate[:-1])) > 3)).any(-1)
    jerk = np.linalg.norm(np.diff(rate, axis=0), axis=1).clip(0, 34).mean() if len(rate) > 1 else 0.0
    tip = g.blade(b[:, i])[0]
    # Relative horizontal distance through the puck, normalized by blade travel.
    path = (g.flat(tip) - g.flat(puck[:, :3]))[start - 1 : start + 23]
    lateral = np.linalg.norm(path[-1] - path[0])
    stroke = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    clear = bool(
        (path[0] @ path[-1] < 0)
        and touch[start : start + 23].any()
        and lateral > 0.52
        and mine[start : start + 45].sum() >= 24
    )
    return [
        denied,
        any(r["held"] for r in good),
        bool(good),
        denied and previous,
        denied and enemy,
        flick.sum(),
        jerk,
        stroke,
        clear,
    ]


def prepare(ice, op, team, policy, read, seat, seed, protect=False, lesson=None):
    def fresh():
        skaters = [team.new(policy[k ^ seat], seed + k) for k in (0, 1)]
        skaters[seat].hands = (lesson.Sweep if lesson else hands.Choose)(read, once=True)
        for athlete in skaters:
            athlete.reset()
        return skaters

    first = scrimmage.Ice(ice, op, hands.DURATION)
    people = fresh()
    options = []
    for t in range(lesson.STOP if lesson else STOP):
        done = first.step(people)
        q = people[seat].hands.current
        if q is not None and (not protect or guard.active(q.state)):
            if q.step != t:
                raise ValueError("Wrong decision clock")
            options.append(q)
        if done:
            break
        # Take a window of encounters. Include the contest after the first approach.
        if options and (lesson or t - options[0].step >= 21):
            break
    if not options:
        return None
    rng = np.random.default_rng(seed + 34221)
    if rng.random() < 0.38:
        point = options[0]
    else:
        point = options[rng.integers(len(options))]
    path, clone = turns.restore(op, first, point.step, fresh)
    return point, path, clone


def table(ice, op, team, policy, read, seat, seed, capture=None, protect=False, lesson=None):
    start = prepare(ice, op, team, policy, read, seat, seed, protect, lesson)
    if start is None:
        return None, "outside"
    point, path, clone = start
    target = sum(map(len, path.raw))
    n = (lesson.N if lesson else hands.N) + 1
    fields = lesson.FIELDS if lesson else FIELDS + (guard.EXTRA if protect else [])
    scores = np.zeros((n, len(fields)), "f")
    changes = np.zeros(n, "i1")
    difference = 0.0
    retries = 0
    for j in np.random.default_rng(seed + 6912).permutation(n):
        # Retry only before the first experimental action in this branch.
        # All alternatives have to share the original observed approach.
        for _ in range(10):
            stage = scrimmage.Ice(ice, op, hands.DURATION)
            if melee.repeat(stage, path):
                break
            retries += 1
        else:
            return None, "prefix"
        people = clone()
        player = people[seat].hands
        player.decide = lambda x, k, move=j % (n - 1): (move, 0.0)
        for t in range(lesson.HORIZON if lesson else hands.HORIZON):
            done = stage.step(people)
            if not t:
                menu = player.first
                if menu is None or menu.step != point.step:
                    return None, "read"
                a = abs(menu.state - point.state).max()
                b = abs(menu.aims - point.aims).max()
                difference = max(difference, float(a), float(b))
                if difference > 0.20:
                    return None, "drift"
            if done:
                break
        raw = np.concatenate(stage.raw)
        y = scrimmage.outcome(stage.frames, raw, target, seat * 5)
        more = detail(raw, stage.frames, stage.commands, target, seat, point.step)
        if protect:
            more.extend(guard.detail(raw, stage.frames, target, seat))
        if lesson:
            more.extend(lesson.detail(raw, stage.frames, target, seat))
        scores[j] = np.r_[y, more]
        changes[j] = player.count
        if capture is not None:
            capture(j, stage)
    if changes[0] or changes[-1] or not np.isfinite(scores).all():
        raise ValueError("Bad reference")
    return dict(
        x=point.state,
        choices=point.keys,
        scores=scores,
        changes=changes,
        drift=np.float32(difference),
        retries=np.int32(retries),
        step=np.int32(point.step),
        side=np.int32(seat),
    ), "used"


def store(folder, stages, result, j, seed):
    """Keep every branch for visual review of an early subset of practice."""
    from . import practicefilm

    dest = folder / f"case-{int(j):04d}"
    if dest.exists():
        return
    path = folder / f"draft-{int(j):04d}-{len(list(folder.glob('draft-*')))}"
    path.mkdir()
    key = f"{int(j):04d}-" + ("blue" if stages[0].op.focus else "red")
    with (path / "trial.npz").open("xb") as f:
        np.savez_compressed(f, **result)
    for k, stage in sorted(stages.items()):
        practicefilm.cache(path / str(k), stage, key, seed, int(k), int(j))
    path.rename(dest)


def collect(a, lesson=None):
    from research.flight.local import open_ice

    if not 0 <= a.shard < a.parts or a.start < 0 or min(a.count, a.batch) < 1:
        raise ValueError("Invalid partition")
    torch.set_num_threads(1)
    team = run.Team(a.brain, a.wrist)
    if lesson:
        q, read, inputs = lesson.setup(a)
    else:
        q = mix(a.source)
        read = minds(a.player, a.guide, a.risk)
        inputs = [a.brain, a.wrist, a.player, a.rival, a.guide, a.risk, *a.source]
    policy = [str(a.player), str(a.rival)]
    spec = [run.digest(k) for k in inputs] + [a.seat]
    if a.protect:
        if a.seat != "carrier":
            raise ValueError("Start the carrier protection lesson on the puck")
        spec.append("protect")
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
        for pos in range(0, len(todo), a.batch):
            where = folder / f"b-{pos:05d}.npz"
            part = todo[pos : pos + a.batch]
            cfg = dict(
                attempts=part,
                models=spec,
                seed=a.seed,
                actions=lesson.ACTIONS if lesson else hands.ACTIONS,
                fields=lesson.FIELDS if lesson else FIELDS + (guard.EXTRA if a.protect else []),
                horizon=lesson.HORIZON if lesson else hands.HORIZON,
            )
            if a.resume and where.exists():
                with np.load(where, allow_pickle=False) as old:
                    if not all(np.array_equal(old[k], v) for k, v in cfg.items()):
                        raise ValueError("Settings changed")
                continue
            if (a.dest / "stop").is_file():
                break
            trials = []
            for j in part:
                op = openings.built(q, j)
                seat = int(op.focus) // 5
                if a.seat == "defender":
                    seat = 1 - seat
                tally["attempted"] += 1
                try:
                    example = len(list(folder.glob("case-*"))) < a.record
                    frames = {}
                    capture = (lambda k, s: frames.update({k: s})) if example else None
                    simulate = getattr(lesson, "paired", table)
                    r, reason = simulate(
                        ice,
                        op,
                        team,
                        policy,
                        read,
                        seat,
                        a.seed + int(j) * 2,
                        capture,
                        a.protect,
                        lesson,
                    )
                except FloatingPointError:
                    stack.close()
                    ice = fresh()
                    tally["unstable"] += 1
                    continue
                tally[reason] += 1
                if r is None:
                    continue
                r["route"] = np.array([q["game"][j], q["tick"][j], op.focus, int(j)], "i8")
                if lesson:
                    lesson.record(r, q, j, tally)
                if example:
                    store(folder, frames, r, j, a.seed + int(j) * 2)
                    frames.clear()
                trials.append(r)
                tally["retried"] += int(r["retries"] > 0)
                y = r["scores"]
                tally["noise"] += int(np.max(abs(y[0, 7:9] - y[-1, 7:9])) > 0.08)
                tally["effect"] += int(np.ptp(y[:, 7] - y[:, 8]) > 0.18)
                tally["late"] += int(y[0, FIELDS.index("wasBehind")])
                tally["won"] += int(y[:-1, 1].any())
                tally["possible"] += int(y[:-1, 2].any())
            rows = {k: np.stack([v[k] for v in trials]) for k in trials[0]} if trials else {}
            with where.with_suffix(".part").open("xb") as f:
                np.savez_compressed(f, **rows, **cfg)
            where.with_suffix(".part").rename(where)
            print(pos, dict(tally), round(monotonic() - began, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("brain", "wrist", "player", "rival", "guide", "risk", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("source", nargs=4, type=Path)
    p.add_argument("--seat", choices=("defender", "carrier"), required=True)
    for key, val in [
        ("seed", 972460),
        ("parts", 1),
        ("shard", 0),
        ("count", TOTAL),
        ("start", 0),
        ("batch", 5),
    ]:
        p.add_argument("--" + key, type=int, default=val)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--protect", action="store_true", help="Practice only when the skater reads control")
    p.add_argument(
        "--record",
        type=int,
        default=0,
        help="Keep all films from this many completed practices per worker",
    )
    collect(p.parse_args())
