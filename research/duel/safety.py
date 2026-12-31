"""Interventions in front of goal. Re-evaluate both skaters and house goalies."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from time import monotonic
import argparse
import numpy as np
import torch

from phl_brains.ctu import score, protocol
from .danger import goal_threat as threat
from research.brain import openings
from research.teamplay import Shift
from . import clearance, melee, pool, run, scrimmage

ZONE = (
    "concede finishWithPuck goalLineCarry crease carryRisk imminent blockedShot "
    "safeHold released endDanger endExit endOwn endRival slotTime trough urgentLoose"
).split()
FIELDS = scrimmage.FIELDS_OUT + ZONE
CHOICES = len(clearance.ACTIONS)


def measures(puck, owner, side, goal):
    f = threat(puck, owner, side)
    end = slice(-min(23, len(puck)), None)
    own = f["ours"]
    enemy = f["attack"]
    off = f["away"] & ~enemy
    save = f["shot"].any() and not f["shot"][end].any() and not goal
    late = bool(not goal and f["danger"][end].mean() < 0.2 and off[end].mean() > 0.7)
    return np.array(
        [
            goal,
            goal and own[-1],
            f["carried"].any(),
            f["low"].mean(),
            f["carried"].mean(),
            f["shot"].mean(),
            save,
            (own & (f["danger"] < 0.4)).mean(),
            late and not own[end].any(),
            f["danger"][end].mean(),
            off[end].mean(),
            own[end].mean(),
            enemy[end].mean(),
            f["danger"].mean(),
            f["depth"].min(),
            late and not enemy[-min(40, len(puck)) :].any(),
        ],
        dtype="f",
    )


def label(stage, start, side):
    raw = np.concatenate(stage.raw)
    rows = scrimmage.outcome(stage.frames, raw, start, side)
    b, h = score.samples(stage.frames, raw)
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    loss = raw[-1, 11] == (-1 if side == 0 else 1)
    return np.r_[rows, measures(puck[start:], owner[start:], side, loss)]


def play(ice, op, team, keepers, brain, seed, k):
    person = 5 - int(op.focus)
    choice = clearance.Exit(lambda x: (k, 0.0), once=True)
    players = [team.new(brain, seed + i) for i in (0, 1)]
    players[person // 5].exit = choice
    keepers.begin(op)
    interface = Shift(op, 180, *players)
    frame = op.reset(ice)
    stage = SimpleNamespace(frames=[frame], raw=[], commands=[])
    for i in range(15 + clearance.HORIZON):
        u = keepers.step(frame)
        w = keepers.skating.wrists(frame, i, u)
        move, wrist = interface.step(frame, u, w)
        if choice.first is None and i >= 14:
            return None
        frame, sample = ice.interval(protocol.timing(i), move, wrist)
        stage.raw.append(sample)
        stage.frames.append(frame)
        stage.commands.append(move)
        if frame.f[11] or (choice.first is not None and i + 1 >= choice.first[0] + clearance.HORIZON):
            break
    if choice.first is None:
        return None
    index, x = choice.first
    t = sum(map(len, stage.raw[:index]))
    early = (stage.commands[:index], np.concatenate(stage.raw[:index]))
    return index, x, label(stage, t, person), choice.changes, early


def matched(a, b):
    if not np.allclose(a[0], b[0], atol=0.001, rtol=0):
        return False
    return melee.aligned(a[1], b[1])


def branches(ice, op, team, keepers, brain, seed):
    args = ice, op, team, keepers, brain, seed
    zero = play(*args, 0)
    if zero is None:
        return None, "outside"
    start, x, base, c, early = zero
    scores = np.zeros((CHOICES + 1, len(FIELDS)), "f")
    change = np.zeros(CHOICES + 1, "i1")
    scores[0], change[0] = base, c
    drift = 0.0
    for i in np.random.default_rng(seed + 840).permutation(CHOICES) + 1:
        r = play(*args, int(i) % CHOICES)
        if r is None or r[0] != start or not matched(early, r[-1]):
            return None, "different"
        drift = max(drift, float(np.max(abs(x - r[1]))))
        if drift > 0.20:
            return None, "drift"
        scores[i] = r[2]
        change[i] = r[3]
    if not np.isfinite(scores).all() or change[[0, -1]].any():
        raise ValueError("Bad counterfactual")
    return dict(
        x=x, scores=scores, changes=change, drift=np.float32(drift), tick=np.int32(start)
    ), "used"


def collect(a):
    from research.flight.local import open_ice
    from phl_brains.ctu import cli, house

    if not 0 <= a.shard < a.parts or a.batch < 1 or a.count < 1 or a.start < 0:
        raise ValueError("Partition")
    cli.numerics()
    torch.set_num_threads(1)
    team = run.Team(a.brain, a.wrist)
    goalies = house.load()
    goalies.skating.assign(1)
    model = str(a.player)
    pools = [pool.load(f, "learn") for f in a.sources]
    hashes = [run.digest(f) for f in [a.brain, a.wrist, a.player, *a.sources]]
    work = [(s, j) for s, q in enumerate(pools) for j in range(len(q["game"]))]
    todo = np.random.default_rng(a.seed).permutation(len(work))[a.start : a.start + a.count][
        a.shard :: a.parts
    ]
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
                        and np.array_equal(f["actions"], clearance.ACTIONS)
                    ):
                        raise ValueError("Mismatched conditions")
                continue
            if (a.dest / "stop").is_file():
                break
            rows = []
            for t in take:
                s, j = work[t]
                q = pools[s]
                op = openings.built(q, j)
                totals["attempted"] += 1
                try:
                    r, reason = branches(ice, op, team, goalies, model, a.seed + 2 * int(t))
                except FloatingPointError:
                    stack.close()
                    ice = fresh()
                    totals["unstable"] += 1
                    continue
                totals[reason] += 1
                if r is None:
                    continue
                r["route"] = np.array([q["game"][j], q["tick"][j], op.focus, s, t], dtype="i8")
                rows.append(r)
                scores = r["scores"]
                y = scores[:, FIELDS.index("concede")]
                totals["repeat"] += int(y[0] != y[-1])
                totals["goals"] += int(y[0])
                totals["preventable"] += int(y[0] and y.min() == 0)
                totals["risk"] += int(np.ptp(y) > 0)
                totals["choice"] += int(np.ptp(scores[:, FIELDS.index("endDanger")]) > 0.2)
            payload = {k: np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}
            with target.with_suffix(".part").open("xb") as f:
                np.savez_compressed(
                    f,
                    **payload,
                    attempts=take,
                    models=hashes,
                    seed=a.seed,
                    fields=FIELDS,
                    actions=clearance.ACTIONS,
                )
            target.with_suffix(".part").rename(target)
            print(left, dict(totals), round(monotonic() - begin, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("brain", "wrist", "player", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    for key, default in [
        ("seed", 892341),
        ("start", 0),
        ("count", 100000),
        ("shard", 0),
        ("parts", 1),
        ("batch", 4),
    ]:
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--resume", action="store_true")
    collect(p.parse_args())
