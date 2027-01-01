"""Recheck training combinations on fresh ice with active opponents and goalies. Practice only."""

import argparse
from pathlib import Path
import json
import numpy as np
import torch
from research.brain import openings
from research.teamplay.play import leg
from phl_brains.ctu.protocol import timing
from . import pool, prefix, contestice, shoulder, recount, run, review


def play(team, forward, op, index, players, seed, out, action):
    carrier = int(op.focus) // 5
    slot = carrier
    pair = [team.new(str(players[s ^ carrier]), seed + s) for s in range(2)]
    check = shoulder.Protect(forward, lambda x: (action, 0.0), once=True)
    pair[slot].spar = check
    meta = dict(
        players=["cover-" + str(action) + "-" + run.digest(players[0]), run.digest(players[1])],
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
    choice = check.first[0] if check.first else None
    full = review.leg(out)
    hold = None
    if choice is not None:
        t = sum(timing(k) for k in range(choice))
        hold = next(
            (min(100, hi - t) for lo, hi in full["events"]["carrier"]["control"] if lo < t <= hi), 0
        )
    return dict(
        step=choice,
        edits=check.edits.tolist(),
        carry=hold,
        full={k: full["carrier"][k] for k in "control attackingTime moves flicks gf ga".split()},
    )


def collect(a):
    torch.set_num_threads(1)
    data = pool.load(a.source, "learn")
    team = run.Team(a.brain, a.wrist)
    forward = contestice.models(a.motion, a.other, a.eye)
    if run.digest(a.carrier) != recount.EVADE or run.digest(a.player) != recount.SEIZE:
        raise ValueError("Expected Evade and Seize")
    if (
        len(set(a.index)) != len(a.index)
        or len(set(a.moves)) != len(a.moves)
        or min(a.moves) < 1
        or max(a.moves) >= shoulder.N
        or any(i < 0 or i >= len(data["game"]) or data["game"][i] % 7 == 0 for i in a.index)
    ):
        raise ValueError("Fitting plays and distinct options only")
    a.dest.mkdir(parents=True)
    results = {}
    for index in a.index:
        op = openings.built(data, index)
        key = f"{index:04d}-" + ("blue" if op.focus else "red")
        results[key] = info = {}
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
                record["carry"],
                record["full"]["control"],
                flush=True,
            )
    with (a.dest / "outcomes.json").open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("brain", "wrist", "player", "carrier", "motion", "other", "eye", "source", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--index", type=int, nargs="+", required=True)
    p.add_argument("--moves", type=int, nargs="+", default=[1, 2, 4, 7])
    p.add_argument("--seed", type=int, default=486013)
    collect(p.parse_args())
