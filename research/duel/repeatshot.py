"""Revisit a timing lesson with a new native host, both defenders and the same active goalies."""

import argparse
from pathlib import Path
import json

import torch
import numpy as np
from research.brain import openings
from research.teamplay.play import leg
from . import pool, prefix, recount, run, timed, timing


def play(team, op, index, players, seed, out, action):
    carrier = int(op.focus)
    choices = [[], []]
    observations = [[], []]
    actors, _, timing_head = timed.prepare(op, team, tuple(map(str, players)), seed, False, action)
    meta = dict(
        players=[
            "delay-" + str(timing.DELAYS[action]) + "-" + run.digest(players[0]),
            run.digest(players[1]),
        ],
        seconds=6,
        seed=seed,
        index=index,
        carrier=carrier,
        opening=op.id,
        kind="practice",
    )

    def capture(t, side, observations_t, roles, actions):
        observations[side].append(observations_t[0].copy())
        choices[side].append(actors[side].info.copy())

    receipt = leg(out, op, 6, *actors, record=capture)
    if receipt["start"] != op.id:
        raise ValueError("Wrong game")
    with (out / "views.npz").open("xb") as f:
        np.savez_compressed(
            f,
            obs=np.stack(observations, axis=1),
            **{f"read_{s}": np.stack(g) for s, g in enumerate(choices)},
        )
    with (out / "duel.json").open("x") as f:
        json.dump(meta, f, indent=2)
    recount.audit(out)
    reads = np.stack(choices[carrier // 5])
    return dict(
        choice=int(timing_head.first[0]) if timing_head.first else None,
        starts=np.flatnonzero(reads[:, 103] == 1).tolist(),
        targets=receipt["teams"][carrier // 5]["targets"],
        goals=[receipt["teams"][i]["gf"] for i in (carrier // 5, 1 - carrier // 5)],
        control=[receipt["teams"][i]["controlTicks"] for i in (carrier // 5, 1 - carrier // 5)],
        shots=[e for e in receipt["events"] if e["event"] == "shot"],
    )


def collect(a):
    torch.set_num_threads(1)
    q = pool.load(a.source, "learn")
    team = run.Team(a.brain, a.wrist)
    if (
        len(set(a.index)) != len(a.index)
        or len(a.moves) != len(set(a.moves))
        or min(a.moves) < 1
        or max(a.moves) >= len(timing.DELAYS)
    ):
        raise ValueError("Choose unique starts and nonzero timing alternatives")
    if any(not 0 <= i < len(q["game"]) or q["game"][i] % 7 == 0 for i in a.index):
        raise ValueError("Fitting games only")
    a.dest.mkdir()
    details = {}
    for index in a.index:
        op = openings.built(q, index)
        key = f"{index:04d}-" + ("blue" if op.focus else "red")
        seed = a.seed + index * 2
        for label, opponent in (("A", a.ordinary), ("G", a.chaser)):
            for suffix, move in [("0", 0), *((str(i), i) for i in a.moves), ("repeat", 0)]:
                name = label + suffix
                out = a.dest / name / key
                entry = play(team, op, index, (a.player, opponent), seed, out, move)
                if suffix != "0":
                    row = prefix.check(a.dest / (label + "0"), a.dest / name, only=key)[0]
                    first = row["earliestDifferentCommand"]
                    early = bool(
                        row["early"]
                        or (first != "" and (entry["choice"] is None or first < entry["choice"]))
                    )
                    entry.update(prefix=row, early=early)
                    if suffix == "repeat":
                        entry.update(exact=bool(not early and row["identical"] and first == ""))
                details.setdefault(key, {})[name] = entry
                print(
                    key,
                    name,
                    entry.get("early", False),
                    entry.get("exact"),
                    entry["choice"],
                    entry["starts"],
                    entry["goals"],
                    entry["targets"],
                    flush=True,
                )
    with (a.dest / "results.json").open("x") as f:
        json.dump(details, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("brain", "wrist", "source", "player", "ordinary", "chaser", "dest"):
        p.add_argument(n, type=Path)
    p.add_argument("--seed", type=int, default=639232)
    p.add_argument("--index", type=int, nargs="+", required=True)
    p.add_argument("--moves", type=int, nargs="+", default=[1])
    collect(p.parse_args())
