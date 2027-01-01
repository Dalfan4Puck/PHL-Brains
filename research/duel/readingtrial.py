"""Isolate one neural read in a selected development play. Never use as a player.

The research harness switches possession readers for one decision only.
The skater still gets its own observations and chooses all eight inputs.
A selected play gives no information about the frequency of improvement.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research.brain import openings
from research.teamplay.play import leg

from . import observer, prefix, replyclock, review, run


class Single:
    """Observer hook in the experiment. Its clock is never a network input."""

    def __init__(self, at):
        if at < 0:
            raise ValueError("Negative decision")
        self.at = at
        self.reset()

    def reset(self):
        self.index = 0
        self.reads = []
        self.output = [0.0] * 4

    def consult(self, o, one, three, belief, newer, prior):
        before = belief[:, :3]
        changed = self.index == self.at
        self.index += 1
        self.reads.append(np.stack([before[0], newer[0]]))
        gap = float(abs(before - newer).max())
        self.output = [float(changed), gap, float(changed), float(changed)]
        return newer if changed else before


def one(team, config, ice, lookup, side, players, models, reader, at, out):
    stage, ix, first, key, seed = ice
    which = first ^ side
    bots = [team.new(players[i ^ first], seed + (i ^ first)) for i in (0, 1)]
    intervention = None
    if at is not None:
        bot = bots[which]
        if bot.tracker is not None or bot.trust is not None:
            raise ValueError("Cannot displace a second reader")
        bot.tracker = observer.Tracker(reader)
        bot.trust = intervention = Single(at)
    view = [[], []]
    logs = [[], []]

    def watch(t, i, obs, roles, actions):
        view[i].append(obs[0].copy())
        logs[i].append(bots[i].info.copy())

    folder = out / key
    if folder.exists():
        raise FileExistsError(folder)
    op = openings.built(stage, ix)
    if op.id != config["opening"]:
        raise ValueError("Unexpected opening")
    with torch.inference_mode():
        leg(folder, op, config["seconds"], *bots, record=watch)
    with (folder / "views.npz").open("xb") as f:
        np.savez_compressed(f, obs=np.stack(view, axis=1), read_0=logs[0], read_1=logs[1])
    if intervention is not None:
        if at >= len(intervention.reads):
            raise ValueError("The prescribed decision did not occur")
        with (folder / "opinions.npz").open("xb") as f:
            np.savez_compressed(f, reads=intervention.reads)
    versions = list(models)
    if at is not None:
        versions[side] = f"single-{versions[side]}-{lookup}-{at}"
    with (folder / "duel.json").open("x", encoding="utf8") as f:
        json.dump(
            dict(config, players=versions, experiment=dict(side=side, decision=at, source=lookup)), f
        )
    result = review.leg(folder)
    print(
        out.name,
        key,
        result["carrier"]["control"],
        result["defender"]["control"],
        result["carrier"]["gf"],
        result["carrier"]["ga"],
        flush=True,
    )
    return result


def study(a):
    if a.side not in ("carrier", "defender") or not 0 <= a.at < 270:
        raise ValueError("Specify a seat and decision")
    side = int(a.side == "defender")
    chosen = [row for row in run.schedule(a.starts, "exchange", True) if row[3] == a.key]
    if len(chosen) != 1:
        raise ValueError("Use a single development opening")
    ice = chosen[0]
    stage, i, first, key, seed = ice
    cfg = dict(
        seconds=9,
        index=i,
        seed=seed,
        carrier=first * 5,
        kind=str(stage["kind"][i]),
        opening=f"1v1-G{stage['game'][i]:03d}-{stage['tick'][i]}",
    )
    team = run.Team(a.brain, a.wrist)
    players = [str(a.carrier), str(a.defender)]
    models = [run.digest(Path(x)) for x in players]
    with np.load(a.reader, allow_pickle=False) as f:
        extra = observer.read(f, json.loads(f["eyeinfo"].tobytes()))
    a.dest.mkdir(parents=True, exist_ok=False)
    versions = [("base", None), ("swap", a.at), ("repeat", None)]
    summary = {}
    for tag, at in versions:
        tape = one(team, cfg, ice, run.digest(a.reader), side, players, models, extra, at, a.dest / tag)
        summary[tag] = {k: tape[k] for k in ("events", "carrier", "defender")}
    pairs = {}
    for u, v in (("base", "swap"), ("repeat", "swap"), ("base", "repeat")):
        diff = prefix.check(a.dest / u, a.dest / v, only=key)[0]
        pairs[u + "-" + v] = diff
        print(u, v, diff["early"], diff["earliestPossibleTick"], diff["identical"], flush=True)
    slot = 5 * (first ^ side)
    with np.load(a.dest / "swap" / key / "opinions.npz", allow_pickle=False) as f:
        reads = f["reads"][a.at]

    def command(tag):
        with np.load(a.dest / tag / key / "tape.npz", allow_pickle=False) as f:
            return f["commands"][a.at, slot, :8]

    delta = command("swap") - command("base")
    expected = int(replyclock.clock(a.at)[-1])
    with (a.dest / "case.json").open("x", encoding="utf-8") as f:
        json.dump(
            dict(
                key=key,
                side=a.side,
                decision=a.at,
                tick=expected,
                reads=reads.tolist(),
                change=delta.tolist(),
                records=summary,
                checks=pairs,
            ),
            f,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("starts", "brain", "wrist", "carrier", "defender", "reader", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("key")
    p.add_argument("side", choices=("carrier", "defender"))
    p.add_argument("at", type=int)
    torch.set_num_threads(1)
    study(p.parse_args())
