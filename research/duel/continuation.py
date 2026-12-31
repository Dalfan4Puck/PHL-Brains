"""Repeated active continuations after a likely change of possession."""

from collections import Counter
from contextlib import ExitStack
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from phl_brains.ctu import score
from research.brain import openings
from . import intent, layout, livehands, melee, reclaim, regains, run, scrimmage, turns

TOTAL = 3400
FIELDS = scrimmage.FIELDS_OUT + "reversals impact firstSecond heldThrough".split()


def load(player, source):
    with np.load(source, allow_pickle=False) as f:
        meta = json.loads(f["meta"].tobytes())
        if meta["reader"] != run.digest(player):
            raise ValueError("Unknown detector parent")
        return intent.read(f, meta)


def grade(stage, start, step, seat, who, timeline=None):
    """After play only. Was there a real change of possession before we acted?"""
    raw = np.concatenate(stage.raw)
    allplay = scrimmage.outcome(stage.frames, raw, start, seat * 5)
    b, h = score.samples(stage.frames, raw)
    owner = score.custody(raw[:, 4:10], b, h)
    i = seat * 5
    j = 5 - i
    checker = i if who > 0 else j
    other = 5 - checker
    touched = (h[:, checker, 0] > 0.5) & (h[:, checker, 1] > 0.003)
    blocked = (h[:, :, 6:8] > 0).any((1, 2))
    marks = [
        t
        for t in range(max(8, start - 15), start)
        if touched[t] and not blocked[t] and (owner[t - 8 : t] == other).all() and owner[t] != other
    ]
    hit = bool(marks)
    # Anchor at the hit where possible, even if the detector noticed late.
    t = marks[-1] if hit else start
    if timeline is not None:
        timeline[:] = regains.note(owner, start, t if hit else -1, checker)
    span = owner[t : t + 100]
    end = hit and len(span) == 100 and (span != other).all() and span[-1] == checker
    speed = np.diff(np.stack(stage.commands)[step - 2 :, i, 6:8], axis=0)
    flips = (speed[1:] * speed[:-1] < 0) & (np.minimum(abs(speed[1:]), abs(speed[:-1])) > 3)
    return np.r_[
        allplay, float(flips.any(1).sum()), float(hit), float((span == i).sum()), float(end)
    ].astype("f")


def table(ice, op, team, parent, detector, seat, seed, capture=False):
    def fresh():
        players = [team.new(parent, seed + k) for k in (0, 1)]
        players[seat].spar = reclaim.Response(detector, once=True)
        for p in players:
            p.reset()
        return players

    pair = fresh()
    probe = pair[seat].spar
    trial = scrimmage.prefix(ice, op, pair, probe, 180, 60)
    if trial is None:
        return None, "outside", {}
    step, x = probe.first
    if step < 5 or len(trial.raw) != step + 1:
        raise ValueError("Invalid read time")
    path, clone = turns.restore(op, trial, step, fresh)
    t = sum(map(len, path.raw))
    n = reclaim.N + 1
    values = np.zeros((n, len(FIELDS)), "f")
    changed = np.zeros(n, "i1")
    timeline = np.empty((n, 365), "i2")
    drift = retries = 0
    films = {}
    for i in np.random.default_rng(seed + 1083).permutation(n):
        for _ in range(8):
            stage = scrimmage.Ice(ice, op, 180)
            if melee.repeat(stage, path):
                break
            retries += 1
        else:
            return None, "prefix", {}
        players = clone()
        control = players[seat].spar
        control.choose = lambda z, m=int(i % reclaim.N): m
        for k in range(reclaim.HORIZON):
            end = stage.step(players)
            if k == 0:
                if control.first is None or control.first[0] != step:
                    return None, "read", {}
                drift = max(drift, float(np.max(abs(control.first[1] - x))))
                if drift > 0.20:
                    return None, "drift", {}
            if end:
                break
        values[i] = grade(stage, t, step, seat, x[-1], timeline[i])
        changed[i] = control.changes
        if capture:
            films[int(i)] = stage
    if changed[[0, -1]].any() or not np.isfinite(values).all():
        raise ValueError("Bad control")
    row = dict(
        x=x,
        scores=values,
        changes=changed,
        timeline=timeline,
        step=np.int32(step),
        side=np.int32(seat),
        drift=np.float32(drift),
        retries=np.int32(retries),
    )
    return row, "used", films


def starts(banks):
    # Same distance between starts and order as livehands.mix, without copying poses.
    seen = {}
    subset = []
    for source, data in enumerate(banks):
        for index, (game, tick) in enumerate(zip(data["game"], data["tick"], strict=True)):
            history = seen.setdefault(int(game), [])
            if all(abs(int(tick) - previous) >= 45 for previous in history):
                subset.append((source, index))
                history.append(int(tick))
                if len(subset) == TOTAL:
                    return subset
    raise ValueError("Insufficient challenge positions")


def collect(a):
    from research.flight.local import open_ice

    if not 0 <= a.shard < a.parts or a.start < 0 or min(a.batch, a.count) < 1:
        raise ValueError("Invalid practice partition")
    torch.set_num_threads(1)
    instant = getattr(a, "instant", False)
    if instant and (not a.opinion or a.counterpart or getattr(a, "peel", False)):
        raise ValueError("One-decision trials use the original opinion schedule")
    team = run.Team(a.brain, a.wrist)
    models = [run.digest(k) for k in (a.brain, a.wrist, a.player, a.detector, *a.source)]
    if getattr(a, "peel", False):
        from . import peel

        if a.opinion or a.counterpart or models[2] != models[3]:
            raise ValueError("Turn practice needs two copies of the same unmodified player")
        detector = str(a.detector)
        simulate, fields, lesson = peel.table, peel.FIELDS, peel
        models.append("turn-1")
    elif a.opinion:
        from . import arbitrate

        detector = arbitrate.setup(a.player, a.detector, a.opinion)
        simulate, fields, lesson = arbitrate.table, arbitrate.FIELDS, arbitrate
        if instant:
            from functools import partial

            simulate = partial(simulate, instant=True)
        models.extend([arbitrate.INSTANT if instant else "opinion-1", run.digest(a.opinion)])
    else:
        detector = load(a.player, a.detector)
        simulate, fields, lesson = table, FIELDS, reclaim
    banks = list(layout.games(a.source, a.dest / "poses"))
    items = starts(banks)
    order = np.random.default_rng(a.seed).permutation(TOTAL)
    seats = np.random.default_rng(a.seed + 11).integers(2, size=TOTAL)
    if a.counterpart:
        seats ^= 1
        models.append("opposite-seat")
    todo = order[a.start : a.start + a.count][a.shard :: a.parts]
    folder = a.dest / f"practice-{a.shard:02d}"
    folder.mkdir(parents=True, exist_ok=a.resume)
    begin = monotonic()
    tally = Counter()
    with ExitStack() as stack, torch.inference_mode():

        def fresh():
            number = len(list(folder.glob("ice-*")))
            return stack.enter_context(open_ice(folder / f"ice-{number}"))

        ice = fresh()
        for pos in range(0, len(todo), a.batch):
            where = folder / f"b-{pos:05d}.npz"
            part = todo[pos : pos + a.batch]
            cfg = dict(
                attempts=part,
                models=models,
                seed=a.seed,
                actions=lesson.ACTIONS,
                fields=fields,
                horizon=lesson.HORIZON,
            )
            if a.resume and where.is_file():
                with np.load(where, allow_pickle=False) as f:
                    if any(not np.array_equal(f[k], v) for k, v in cfg.items()):
                        raise ValueError("Different practice settings")
                continue
            if (a.dest / "stop").is_file():
                break
            trials = []
            for j in part:
                src, ix = items[j]
                bank = banks[src]
                op = openings.built(bank, ix)
                seat = int(seats[j]) ^ (int(op.focus) // 5)
                seed = a.seed + int(j) * 2
                tally["attempted"] += 1
                capture = a.record > 0 and len(list(folder.glob("case-*"))) < a.record
                try:
                    result, reason, films = simulate(
                        ice, op, team, str(a.player), detector, seat, seed, capture
                    )
                except FloatingPointError:
                    stack.close()
                    ice = fresh()
                    tally["unstable"] += 1
                    continue
                tally[reason] += 1
                if result is None:
                    continue
                result["route"] = np.array([bank["game"][ix], bank["tick"][ix], op.focus, int(j)], "i8")
                if capture:
                    livehands.store(folder, films, result, j, seed)
                    films.clear()
                trials.append(result)
                y = result["scores"]
                if getattr(a, "peel", False):
                    tally["backchecker"] += int(5 * seat != op.focus)
                    tally["had"] += int(y[0, fields.index("had")])
                    tally["free"] += int(y[0, fields.index("freeBlade")])
                    tally["possible"] += int(y[:-1, fields.index("freeBlade")].any())
                elif a.opinion:
                    for name in ("chase", "feet", "hands"):
                        tally[name] += int(result[name])
                else:
                    tally["checker"] += int(result["x"][-1] > 0)
                    tally["actual"] += int(y[0, FIELDS.index("impact")])
                tally["noise"] += int(abs(y[0, 7:9] - y[-1, 7:9]).max() > 0.08)
                tally["effect"] += int(np.ptp(y[:, 7] - y[:, 8]) > 0.18)
            rows = {k: np.stack([v[k] for v in trials]) for k in trials[0]} if trials else {}
            temp = where.with_suffix(".part")
            with temp.open("xb") as f:
                np.savez_compressed(f, **cfg, **rows)
            temp.rename(where)
            print(pos, dict(tally), round(monotonic() - begin, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("brain", "wrist", "player", "detector", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("source", type=Path, nargs="+")
    for name, n in (
        ("seed", 794601),
        ("shard", 0),
        ("parts", 1),
        ("start", 0),
        ("count", TOTAL),
        ("batch", 5),
        ("record", 0),
    ):
        p.add_argument("--" + name, type=int, default=n)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--counterpart", action="store_true")
    p.add_argument("--opinion", type=Path, help="Compare readers with this pursuit opponent in rotation")
    p.add_argument(
        "--peel",
        action="store_true",
        help="Learn to turn out. Use the same two-way skater for player and detector.",
    )
    p.add_argument(
        "--instant",
        action="store_true",
        help="Allow only a single change of possession estimate near contact",
    )
    collect(p.parse_args())
