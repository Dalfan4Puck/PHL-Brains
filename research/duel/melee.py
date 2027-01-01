"""At a close contest test each move against every response in native practice.

Players see a common past through separate local observations. Only the
collector waits for a mutual opportunity when building the response table.
Both continue to decide on their own at 30 Hz, including after a turnover.
As in scrimmage, practice fixes the goalie inputs, evaluation does not.
"""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
import argparse

import numpy as np
import torch
from research.brain import openings
from . import duet, pool, run, scrimmage

N = len(duet.ACTIONS)
H = duet.HORIZON
STOP = 17


def common(players):
    local = [q.duet.obs for q in players]
    if not all(local) or local[0][0] + local[1][0] != 3:
        return None
    return 0 if local[0][0] == 1 else 1


def setups(ice, op, team, model, seed):
    """Restore the memories immediately before the chosen pair of decisions."""

    def fresh():
        pair = [team.new(model, seed + i) for i in range(2)]
        for skater in pair:
            skater.duet = duet.Contest()
            skater.reset()
        return pair

    scout = scrimmage.Ice(ice, op, 180)
    players = fresh()
    for start in range(STOP):
        if scout.step(players):
            return None
        attack = common(players)
        if attack is not None:
            break
    else:
        return None
    seats = [attack, 1 - attack]
    x = np.stack([players[k].duet.obs[1] for k in seats])
    players = fresh()
    prefix = scrimmage.Ice(ice, op, 180)
    for i in range(start):
        if prefix.step(players):
            return None
        if not np.allclose(prefix.commands[-1], scout.commands[i], atol=0.001, rtol=0):
            return None
    return seats, x, prefix, scrimmage.snapshots(players)


def repeat(stage, path):
    """Discard drift in puck, body, blade, contact or velocity before either move."""
    for u in path.commands:
        if stage.step(None, u):
            return False
    return aligned(np.concatenate(stage.raw), np.concatenate(path.raw))


def aligned(a, b):
    if a.shape != b.shape or a.ndim != 2 or not len(a):
        return False
    difference = abs(a - b)
    if not np.isfinite(difference).all():
        return False
    b = difference[:, 19:619].reshape(-1, 10, 60)
    return (
        b[:, :, [50, 56, 57]].max() <= 0.001
        and max(difference[:, 4:7].max(), b[:, :, [4, 5, 6, 22, 23, 24]].max()) <= 0.003
        and max(difference[:, 7:10].max(), b[:, :, [11, 12, 13, 29, 30, 31]].max()) <= 0.060
    )


def matrix(ice, op, team, model, seed, capture=None):
    start = setups(ice, op, team, model, seed)
    if start is None:
        return None, "no_pair"
    seats, x, path, clone = start
    point = sum(map(len, path.raw))
    n = N * N + 1
    y = np.zeros((n, 2, len(scrimmage.FIELDS_OUT)), "f")
    changed = np.zeros((n, 2), "i1")
    dx = 0.0
    for cell in np.random.default_rng(seed + 351).permutation(n):
        stage = scrimmage.Ice(ice, op, 180)
        if not repeat(stage, path):
            return None, "prefix"
        players = clone()
        for k, action in zip(seats, divmod(int(cell) % (N * N), N)):
            players[k].duet.select = lambda role, x, a=action: (a, 0.0)
        for t in range(H):
            over = stage.step(players)
            if t == 0:
                if seats[0] != common(players):
                    return None, "reading"
                dx = max(dx, float(np.max(abs(x - np.stack([players[k].duet.first[1] for k in seats])))))
                if dx > 0.20:
                    return None, "drift"
            if over:
                break
        if capture is not None:
            capture(int(cell), stage)
        raw = np.concatenate(stage.raw)
        for j, k in enumerate(seats):
            y[cell, j] = scrimmage.outcome(stage.frames, raw, point, k * 5)
            changed[cell, j] = players[k].duet.count
    if changed[[0, -1]].any() or not np.isfinite(y).all():
        raise ValueError("Invalid control comparison")
    if not np.array_equal(y[:, :, 7], y[:, ::-1, 8]):
        raise ValueError("Inconsistent possession")
    info = np.asarray([seats[0] * 5, point, len(path.commands)], "i4")
    return dict(x=x, scores=y, changes=changed, trigger=info, drift=np.float32(dx)), "used"


def collect(a, lesson=None):
    from research.flight.local import open_ice

    if not 0 <= a.shard < a.parts or a.batch <= 0 or a.count <= 0 or a.start < 0:
        raise ValueError("Invalid partition")
    torch.set_num_threads(1)
    team = run.Team(a.brain, a.wrist)
    q = pool.load(a.source, "learn")
    spec = [run.digest(k) for k in (a.brain, a.wrist, a.player, a.source)]
    if lesson is None:
        actions, fields, game = duet.ACTIONS, scrimmage.FIELDS_OUT, matrix
    else:
        lesson.validate(q, spec)
        actions, fields, game = lesson.ACTIONS, lesson.FIELDS, lesson.matrix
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
                        and old["seed"] == a.seed
                        and np.array_equal(old["models"], spec)
                        and np.array_equal(old["actions"], actions)
                        and list(old["fields"]) == fields
                    ):
                        raise ValueError("Changed conditions")
                continue
            if (a.dest / "stop").is_file():
                break
            trials = []
            for j in part:
                op = openings.built(q, j)
                tally["attempted"] += 1
                try:
                    r, why = game(ice, op, team, str(a.player), a.seed + int(j) * 2)
                except FloatingPointError:
                    stack.close()
                    ice = fresh()
                    tally["unstable"] += 1
                    continue
                tally[why] += 1
                if r is not None:
                    r["route"] = np.array([q["game"][j], q["tick"][j], op.focus, int(j)], "i8")
                    trials.append(r)
                    v = r["scores"]
                    if lesson is not None:
                        lesson.count(tally, v)
                        continue
                    tally["repeat"] += int(np.max(abs(v[0, :, 7] - v[-1, :, 7])) > 0.08)
                    tally["choice"] += int(np.ptp(v[:, 0, 7] - v[:, 1, 7]) > 0.18)
                    tally["take"] += int(v[:, :, 1].any())
                    tally["behind"] += int(v[:, :, 24].any())
                    tally["clear"] += int(v[:, :, 25].any())
            data = {k: np.stack([r[k] for r in trials]) for k in trials[0]} if trials else {}
            with f.with_suffix(".part").open("xb") as file:
                np.savez_compressed(
                    file,
                    **data,
                    attempts=part,
                    models=spec,
                    seed=a.seed,
                    actions=actions,
                    fields=fields,
                )
            f.with_suffix(".part").rename(f)
            print(z, dict(tally), round(monotonic() - began, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("brain", "wrist", "player", "source", "dest"):
        p.add_argument(field, type=Path)
    for key, default in [
        ("seed", 911972),
        ("start", 0),
        ("count", 100000),
        ("shard", 0),
        ("parts", 1),
        ("batch", 5),
    ]:
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--resume", action="store_true")
    collect(p.parse_args())
