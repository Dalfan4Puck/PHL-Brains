"""Recheck training strokes on fresh ice with active opponents and goalies. Practice only."""

import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import torch
from research.brain import openings
from research.teamplay.play import leg
from phl_brains.ctu.protocol import timing
from . import pool, prefix, rake, reach, recount, relief, run, review


def play(team, forward, op, index, players, seed, out, action):
    carrier = int(op.focus) // 5
    slot = 1 - carrier
    pair = [team.new(str(players[s ^ carrier]), seed + s) for s in range(2)]
    check = rake.Follow(forward, lambda x, k: (action, 0.0), once=True)
    pair[slot].hands = check
    meta = dict(
        players=[run.digest(players[0]), "stroke-" + str(action) + "-" + run.digest(players[1])],
        seconds=6,
        seed=seed,
        index=index,
        carrier=5 * carrier,
        opening=op.id,
        kind="practice",
    )
    choices = [[], []]
    views = [[], []]

    def record(t, side, obs, roles, act):
        choices[side].append(pair[side].info.copy())
        views[side].append(obs[0].copy())

    receipt = leg(out, op, 6, *pair, record=record)
    if receipt["start"] != op.id:
        raise ValueError("Wrong opening")
    with (out / "views.npz").open("xb") as f:
        np.savez_compressed(
            f, obs=np.stack(views, axis=1), **{f"read_{s}": np.stack(v) for s, v in enumerate(choices)}
        )
    with (out / "duel.json").open("x") as f:
        json.dump(meta, f, indent=2)
    recount.audit(out)
    choice = check.first.step if check.first else None
    if choice is None:
        grades = None
    else:
        t = sum(timing(k) for k in range(choice))
        end = sum(timing(k) for k in range(choice + relief.HORIZON))
        with np.load(out / "tape.npz", allow_pickle=False) as f:
            b = f["b"][: choice + relief.HORIZON + 1]
            world = f["f"][: len(b)]
            frames = [SimpleNamespace(b=a, f=v) for a, v in zip(b, world, strict=True)]
            values = relief.detail(f["ticks"][:end], frames, t, slot)
        grades = {k: float(v) for k, v in zip(relief.EXTRA, values, strict=True)}
        if grades["firstStop"] >= 0:
            grades["firstStop"] += t
    full = review.leg(out)
    return dict(
        step=choice,
        edits=check.count,
        short=grades,
        full={
            k: full["defender"][k]
            for k in "control attackingTime direct strip lastResort escape moves flicks gf ga".split()
        },
        hits=full["events"]["defender"]["hits"],
    )


def collect(a):
    torch.set_num_threads(1)
    data = pool.load(a.source, "learn")
    team = run.Team(a.brain, a.wrist)
    forward = reach.load_motion(a.motion, "cpu")
    if (
        len(set(a.index)) != len(a.index)
        or len(set(a.moves)) != len(a.moves)
        or min(a.moves) < 1
        or max(a.moves) >= rake.N
        or any(i < 0 or i >= len(data["game"]) or data["game"][i] % 7 == 0 for i in a.index)
    ):
        raise ValueError("Fitting plays and distinct options only")
    a.dest.mkdir(parents=True)
    results = {}
    for index in a.index:
        op = openings.built(data, index)
        key = f"{index:04d}-" + ("blue" if op.focus else "red")
        results[key] = info = dict(translated=bool(data["source"][index]))
        for name, move in [("0", 0), *((str(i), i) for i in a.moves), ("repeat", 0)]:
            record = play(
                team,
                forward,
                op,
                index,
                (a.carrier, a.player),
                a.seed + index * 2,
                a.dest / name / key,
                move,
            )
            info[name] = record
            if name != "0":
                trial = prefix.check(a.dest / "0", a.dest / name, only=key)[0]
                earliest = trial["earliestDifferentCommand"]
                ok = (
                    not trial["early"]
                    and record["step"] == info["0"]["step"]
                    and (earliest == "" or (record["step"] is not None and earliest >= record["step"]))
                )
                record.update(prefix=trial, matched=ok)
            print(
                key,
                name,
                record["step"],
                record["edits"],
                record.get("matched"),
                [int(record["short"][k]) for k in ("earlyHit", "deniedFull", "wonFull", "clearedFull")]
                if record["short"]
                else "-",
                record["full"]["control"],
                flush=True,
            )
    with (a.dest / "outcomes.json").open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("brain", "wrist", "player", "carrier", "motion", "source", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--index", type=int, nargs="+", required=True)
    p.add_argument("--moves", type=int, nargs="+", default=[1, 2, 5])
    p.add_argument("--seed", type=int, default=951732)
    collect(p.parse_args())
