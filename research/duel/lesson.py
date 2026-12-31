"""Replay a practice choice on a fresh host with both active goalies.
This is a controlled illustration of an alternative, never a scored player.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from research.teamplay.play import leg
from research.brain import openings
from . import entry, run, pool


def show(a):
    torch.set_num_threads(1)
    team = run.Team(a.brain, a.wrist)
    data = [pool.load(p, "learn") for p in a.sources]
    index = [(s, i) for s, q in enumerate(data) for i in range(len(q["game"]))]
    models = [str(a.attacker), str(a.challenger)]
    if len(set(a.pick)) != len(a.pick) or not all(0 <= c < len(entry.STEPS) for c in a.pick):
        raise ValueError("Choose distinct moves from 0 through 7")
    for j in a.case:
        if not 0 <= j < len(index):
            raise ValueError("Practice only")
        dataset, i = index[j]
        d = data[dataset]
        op = openings.built(d, i)
        seed = a.seed + 2 * j
        carrier = op.focus // 5
        key = f"{j:04d}-" + ("blue" if carrier else "red")
        for choice in a.pick:
            dest = a.dest / f"try{choice}" / key
            if dest.exists():
                raise FileExistsError(dest)
            actors = [team.new(models[m ^ carrier], seed + m) for m in range(2)]
            defender = actors[1 - carrier]
            defender.approach = entry.Attempt(lambda x, opt=choice: (opt, 0.0))
            obs, read, changes = [[], []], [[], []], []

            def observe(n, side, x, roles, moves):
                obs[side].append(x[0].copy())
                read[side].append(actors[side].info.copy())
                if side != carrier:
                    changes.append(defender.approach.output)

            receipt = leg(dest, op, 3, *actors, record=observe)
            players = [run.digest(Path(m)) for m in models]
            players[1] += "-practice-" + str(choice)
            meta = dict(
                index=j,
                players=players,
                seconds=3,
                seed=seed,
                carrier=int(op.focus),
                opening=op.id,
                kind=str(d["kind"][i]),
            )
            with (dest / "views.npz").open("xb") as f:
                np.savez_compressed(f, obs=np.stack(obs, 1), read_0=read[0], read_1=read[1])
            with (dest / "practice.json").open("x") as f:
                json.dump(dict(forced=choice, decisions=changes), f)
            with (dest / "duel.json").open("x") as f:
                json.dump(meta, f)
            print(
                j,
                choice,
                defender.approach.changes,
                receipt["teams"][1 - carrier]["controlTicks"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("brain", "wrist", "attacker", "challenger", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--seed", type=int, default=705078)
    p.add_argument("--case", nargs="+", type=int, required=True)
    p.add_argument("--pick", nargs="+", type=int, default=[0, 2, 4])
    show(p.parse_args())
