"""Repeat a practice experiment with one fresh native process per candidate, including the reference."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from phl_brains.ctu import runner
from research.brain import openings
from . import continuation, layout, practicefilm, reclaim, run, scrimmage


def matched(earlier, now, first, step):
    if first != step or runner.state_hash(earlier.frames[0]) != runner.state_hash(now.frames[0]):
        return False
    for a, b in ((earlier.commands, now.commands), (earlier.raw, now.raw)):
        if any(
            x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes()
            for x, y in zip(a[:step], b[:step], strict=True)
        ):
            return False
    return True


@torch.inference_mode()
def collect(a):
    from research.flight.local import open_ice

    torch.set_num_threads(1)
    if (
        not 0 <= a.index < continuation.TOTAL
        or a.moves[0] != 0
        or len(set(a.moves)) != len(a.moves)
        or any(not 0 <= move <= reclaim.N for move in a.moves)
    ):
        raise ValueError("Include the ordinary skater first and only valid choices")
    a.dest.mkdir(parents=True)
    team = run.Team(a.brain, a.wrist)
    detector = continuation.load(a.player, a.detector)
    banks = list(layout.games(a.source, a.dest / "poses"))
    items = continuation.starts(banks)
    src, ix = items[a.index]
    op = openings.built(banks[src], ix)
    seed = a.seed + a.index * 2
    seat = int(np.random.default_rng(a.seed + 11).integers(2, size=continuation.TOTAL)[a.index]) ^ (
        int(op.focus) // 5
    )
    if a.counterpart:
        seat = 1 - seat
    key = f"{a.index:04d}-" + ("blue" if op.focus else "red")
    ref = None
    report = {}
    for move in a.moves:
        players = [team.new(str(a.player), seed + k) for k in (0, 1)]
        node = reclaim.Response(detector, lambda z: move % reclaim.N, once=True)
        players[seat].spar = node
        for player in players:
            player.reset()
        with open_ice(a.dest / f"ice-{move}") as ice:
            stage = scrimmage.Ice(ice, op, 180)
            history = [[], []]
            for n in range(60 + reclaim.HORIZON):
                done = stage.step(players)
                for i, p in enumerate(players):
                    history[i].append(p.info.copy())
                if node.first is None and (done or n >= 59):
                    raise ValueError("No detector trigger on this cold start")
                if done or (node.first and len(stage.raw) - node.first[0] >= reclaim.HORIZON):
                    break
        step, x = node.first
        start = sum(map(len, stage.raw[:step]))
        if ref is None:
            ref, first = stage, step
        aligned = matched(ref, stage, first, step)
        reads = {f"read_{i}": np.stack(r) for i, r in enumerate(history)}
        practicefilm.cache(a.dest / str(move), stage, key, seed, move, a.index, observations=reads)
        values = continuation.grade(stage, start, step, seat, x[-1])
        row = dict(
            key=key,
            seat=seat,
            decision=step,
            intervention=start,
            checker=float(x[-1]),
            changes=node.changes,
            aligned=aligned,
            **dict(zip(continuation.FIELDS, values.tolist(), strict=True)),
        )
        report[move] = row
        print(
            move,
            key,
            seat,
            start,
            aligned,
            node.changes,
            round(row["clock"] * (row["own"] - row["them"])),
            flush=True,
        )
    with (a.dest / "report.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    if not all(row["aligned"] for row in report.values()):
        raise ValueError("Early difference on at least one trial, inspect before any comparison")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("brain", "wrist", "player", "detector", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("source", type=Path, nargs="+")
    p.add_argument("--seed", type=int, default=794601)
    p.add_argument("--index", required=True, type=int)
    p.add_argument("--counterpart", action="store_true")
    p.add_argument("--moves", type=int, nargs="+", default=list(range(reclaim.N + 1)))
    collect(p.parse_args())
