"""Paired release timing and shot defence practice with two active skaters and both goalies."""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from time import monotonic

import numpy as np
import torch
from phl_brains.ctu import finish, protocol, score
from research.brain import openings
from research.teamplay import Shift
from . import clearance, pool, run, safety, scrimmage, shooter, timing

SHOT_FIELDS = "attempts targets placed high long hard shotGoals turnedAway saved".split()
FIELDS = (
    scrimmage.FIELDS_OUT + SHOT_FIELDS + ["otherTargets", "otherShots", "lost", "rivalCheck", "flicks"]
)


def count(shots, slot):
    items = [s for s in shots if s["actor"] == slot]
    targets = [s for s in items if s["onTarget"]]
    return [
        len(items),
        len(targets),
        sum(s["placed"] for s in targets),
        sum(s["corner"] for s in targets),
        sum(s["distant"] for s in targets),
        sum(s["speed"] >= 16.0 for s in targets),
        sum(s["result"] == "goal" for s in targets),
        sum(s["result"] == "blocked" for s in items),
        sum(s["result"] == "keeper" for s in targets),
    ]


def outcome(stage, start, person, index):
    raw = np.concatenate(stage.raw)
    b, h = score.samples(stage.frames, raw)
    shots = [s for s in finish.attempts(raw, b, h) if s["tick"] >= start]
    shots_for = count(shots, person)
    shots_against = count(shots, 5 - person)
    mine = scrimmage.outcome(stage.frames, raw, start, person)
    rival = scrimmage.outcome(stage.frames, raw, start, 5 - person)
    turns = np.diff(np.asarray(stage.commands)[max(0, index - 1) :, person, 6:8], axis=0)
    shake = ((turns[1:] * turns[:-1] < 0) & (np.minimum(abs(turns[1:]), abs(turns[:-1])) > 3)).any(-1)
    return np.r_[
        mine,
        shots_for,
        shots_against[1],
        shots_against[0],
        rival[scrimmage.FIELDS_OUT.index("clean")],
        rival[scrimmage.FIELDS_OUT.index("direct")],
        shake.sum(),
    ].astype("f")


def prepare(op, team, models, seed, defending, option):
    actor = 5 - int(op.focus) if defending else int(op.focus)
    agents = [team.new(models[int(5 * i != actor)], seed + i) for i in (0, 1)]
    bot = agents[actor // 5]
    if defending:
        choice = clearance.Exit(lambda cue: (timing.CHECKS[option], 0.0), once=True)
        bot.exit = choice
    else:
        choice = timing.Timing(shooter.engines(), lambda cue: (option, 0.0), once=True)
        bot.shot = choice
    return agents, actor, choice


def check_pose(frame):
    """Treat a skater launched outside the simulated rink as an unstable branch."""
    body = frame.b[[0, 5], 4:7]
    if not np.isfinite(body).all() or (abs(body) > [35, 20, 55]).any():
        raise FloatingPointError("Out-of-rink player pose")


def play(ice, op, team, keepers, models, seed, defending, option):
    agents, person, choice = prepare(op, team, models, seed, defending, option)
    keepers.begin(op)
    interface = Shift(op, 180, *agents)
    frame = op.reset(ice)
    stage = SimpleNamespace(frames=[frame], raw=[], commands=[])
    for j in range(15 + timing.HORIZON):
        check_pose(frame)
        u = keepers.step(frame)
        wrist = keepers.skating.wrists(frame, j, u)
        move, w = interface.step(frame, u, wrist)
        if choice.first is None and j >= 14:
            return None
        frame, sample = ice.interval(protocol.timing(j), move, w)
        stage.raw.append(sample)
        stage.frames.append(frame)
        stage.commands.append(move)
        if frame.f[11] or (choice.first is not None and j + 1 >= choice.first[0] + timing.HORIZON):
            break
    if choice.first is None:
        return None
    index, x = choice.first
    if index < 1:
        raise ValueError("Need the ordinary first frame")
    early = stage.commands[:index], np.concatenate(stage.raw[:index])
    t = len(early[1])
    return index, x, outcome(stage, t, person, index), choice.changes, early


def branches(ice, op, team, keepers, models, seed, defending):
    args = ice, op, team, keepers, models, seed, defending
    zero = play(*args, 0)
    if zero is None:
        return None, "outside"
    start, x, base, c, early = zero
    size = len(timing.actions(defending))
    scores = np.zeros((size + 1, len(FIELDS)), "f")
    changes = np.zeros(size + 1, "i1")
    scores[0], changes[0] = base, c
    drift = 0.0
    for i in np.random.default_rng(seed + 822).permutation(size) + 1:
        r = play(*args, int(i) % size)
        if r is None or r[0] != start or not safety.matched(early, r[-1]):
            return None, "prefix"
        drift = max(drift, float(abs(x - r[1]).max()))
        if drift > 0.2:
            return None, "drift"
        scores[i] = r[2]
        changes[i] = r[3]
    if not np.isfinite(x).all() or not np.isfinite(scores).all() or changes[[0, -1]].any():
        raise ValueError("Unusable choices")
    return dict(
        x=x, scores=scores, changes=changes, drift=np.float32(drift), tick=np.int32(start)
    ), "used"


def collect(a):
    from research.flight.local import open_ice
    from phl_brains.ctu import cli, house

    if not 0 <= a.shard < a.parts or a.batch < 1 or a.count < 1:
        raise ValueError("Bad partition")
    cli.numerics()
    torch.set_num_threads(1)
    team = run.Team(a.brain, a.wrist)
    goalies = house.load()
    goalies.skating.assign(1)
    if len(a.opponents) not in (1, 2):
        raise ValueError("Choose one or two opponents")
    q = pool.load(a.source, "learn")
    hashes = [run.digest(f) for f in [a.brain, a.wrist, a.source, a.player, *a.opponents]]
    order = np.random.default_rng(a.seed).permutation(len(q["game"]))[: a.count]
    seating = np.random.default_rng(a.seed + 21).integers(len(a.opponents), size=len(q["game"]))
    todo = order[a.shard :: a.parts]
    options = timing.actions(a.defend)
    folder = a.dest / f"practice-{a.shard:02d}"
    folder.mkdir(parents=True, exist_ok=a.resume)
    totals = Counter()
    begin = monotonic()
    with ExitStack() as stack, torch.inference_mode():

        def fresh():
            return stack.enter_context(
                open_ice(folder / ("ice-" + str(len(list(folder.glob("ice-*"))))))
            )

        ice = fresh()
        for left in range(0, len(todo), a.batch):
            target = folder / f"b-{left:05d}.npz"
            take = todo[left : left + a.batch]
            if a.resume and target.exists():
                with np.load(target, allow_pickle=False) as f:
                    if not (
                        np.array_equal(f["attempts"], take)
                        and f["seed"] == a.seed
                        and np.array_equal(f["models"], hashes)
                        and np.array_equal(f["actions"], options)
                        and list(f["fields"]) == FIELDS
                        and int(f["horizon"]) == timing.HORIZON
                    ):
                        raise ValueError("Mismatched practice")
                continue
            if (a.dest / "stop").is_file():
                break
            rows = []
            for t in take:
                op = openings.built(q, t)
                who = int(seating[t])
                players = str(a.player), str(a.opponents[who])
                totals["attempted"] += 1
                try:
                    r, reason = branches(ice, op, team, goalies, players, a.seed + 2 * int(t), a.defend)
                except FloatingPointError as failure:
                    print("Discarded unstable branch", int(t), str(failure), flush=True)
                    stack.close()
                    ice = fresh()
                    totals["unstable"] += 1
                    continue
                totals[reason] += 1
                if r is None:
                    continue
                r["route"] = np.array([q["game"][t], q["tick"][t], op.focus, who, t], dtype="i8")
                rows.append(r)
                z = r["scores"]
                targets = z[:, FIELDS.index("otherTargets" if a.defend else "targets")]
                own = z[:, FIELDS.index("own")]
                goals = z[:, FIELDS.index("goal")]
                totals["repeat"] += int(
                    targets[0] != targets[-1] or goals[0] != goals[-1] or abs(own[0] - own[-1]) > 0.09
                )
                totals["shots"] += int(z[0, FIELDS.index("otherShots" if a.defend else "attempts")])
                totals["targets"] += int(targets[0])
                totals["different"] += int(np.ptp(targets) > 0)
                totals["goal"] += int(abs(goals[0]))
                totals["control"] += int(np.ptp(own) > 0.12)
            payload = {k: np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}
            with target.with_suffix(".part").open("xb") as f:
                np.savez_compressed(
                    f,
                    **payload,
                    attempts=take,
                    models=hashes,
                    seed=a.seed,
                    fields=FIELDS,
                    actions=options,
                    horizon=timing.HORIZON,
                )
            target.with_suffix(".part").rename(target)
            print(left, dict(totals), round(monotonic() - begin, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("brain", "wrist", "source", "player", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("opponents", nargs="+", type=Path)
    for key, default in [("seed", 639232), ("count", 2400), ("shard", 0), ("parts", 1), ("batch", 5)]:
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--defend", action="store_true")
    p.add_argument("--resume", action="store_true")
    collect(p.parse_args())
