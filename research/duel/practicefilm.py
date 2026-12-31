"""Film an actual practice branch in Puck, with held goalie requests.

Each option must reproduce the same physics and inputs up to the disputed grip. Both neural
players then respond to the physics changes. This is a practice illustration only. It produces film
cache files and never writes a match score or league entry.
"""

import argparse
import base64
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from phl_brains.ctu import geometry as g, runner, score
from research.brain import openings
from research.flight.local import open_ice
from research.teamplay.play import totals
from . import film, pool, review, run, scrimmage, settle


def cache(target, stage, key, seed, turn, index, *, observations=None, duration=6):
    op = stage.op
    frames = stage.frames
    raw = np.concatenate(stage.raw)
    b, h = score.samples(frames, raw)
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    tips = g.blade(b)[0]
    meta = dict(
        index=index,
        kind=str(op.name),
        seed=int(seed),
        carrier=int(op.focus),
        seconds=duration,
        opening=op.id,
        players=["practice", f"practice move {turn}"],
    )
    metrics, _ = score.measure(frames, raw)
    info = dict(roles=op.roles.tolist(), goal=int(frames[-1].f[11]), metrics=metrics)
    info["teams"] = [totals(info, i) for i in (0, 1)]
    row = dict(meta=meta, ticks=len(raw), events={}, initial=runner.state_hash(frames[0]))
    commands = np.stack(stage.commands)
    data = dict(
        ticks=raw,
        commands=commands,
        f=np.stack([f.f for f in frames]),
        b=np.stack([f.b for f in frames]),
    )
    for role, side in (("carrier", op.focus), ("defender", 5 - op.focus)):
        row[role], row["events"][role] = review.skater(owner, puck, b, h, tips, side, info, data, True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp)
        with (folder / "tape.npz").open("xb") as f:
            np.savez(f, **data)
        with (folder / "views.npz").open("xb") as f:
            np.savez(f, **(observations or {}))
        payload = film.card(folder, row)
    compressed = gzip.compress(film.names(payload).encode(), compresslevel=4, mtime=0)
    meta["kind"] = "practice"
    manifest = {key: dict(meta=meta, initial=row["initial"], summary=film.summarize(row))}
    target.mkdir(exist_ok=False)
    with (target / (key + ".txt")).open("xb") as f:
        f.write(base64.b64encode(compressed))
    with (target / "list.json").open("x", encoding="utf8") as f:
        json.dump(manifest, f)
    return row


@torch.inference_mode()
def record(args):
    team = run.Team(args.brain, args.wrist)
    source = pool.load(args.pool, "learn")
    op = openings.built(source, args.index)
    slot = 1 - op.focus // 5
    starts = []
    if (
        len(set(args.options)) != len(args.options)
        or not args.options
        or args.options[0] != 0
        or any(not 0 <= x <= len(settle.STEPS) for x in args.options)
    ):
        raise ValueError("Start with the unchanged option")
    key = f"{args.index:04d}-" + ("blue" if op.focus else "red")
    args.dest.mkdir(parents=True)

    def capture(idx, stage, step, point, values, drift):
        if idx not in args.options:
            return
        turn = idx % len(settle.STEPS)
        first = stage.commands[step][slot * 5, :8].tolist()
        n = args.options.index(idx)
        start = dict(
            choice=turn,
            key=key,
            tick=point,
            drift=float(drift[0]),
            first=first,
            outcomes=dict(zip(settle.FIELDS, map(float, values))),
        )
        starts.append((n, start))
        print(
            key,
            n,
            turn,
            point,
            float(drift[0]),
            np.round(first, 2),
            np.round(values[[1, 6, 7, 8, 26]], 3),
            flush=True,
        )
        cache(args.dest / f"option{n}", stage, key, args.seed, turn, args.index)

    # Use a new host for each filmed option. Reusing practice ice can
    # leave tiny differences in its initial state even with matching orders.
    before = None
    for idx in args.options:
        with open_ice(args.dest / f"practice-{idx}") as ice:
            actors = [team.new(str(args.model), args.seed + i) for i in range(2)]
            decision = settle.Settle(lambda x: (idx % len(settle.STEPS), 0.0))
            actors[slot].transfer = decision
            for a in actors:
                a.reset()
            stage = scrimmage.prefix(ice, op, actors, decision, 180, 76)
            if stage is None:
                raise ValueError("No disputed recovery")
            step = len(stage.commands) - 1
            point = sum(map(len, stage.raw[:step]))
            initial = runner.state_hash(stage.frames[0])
            cmds = np.stack(stage.commands[:step])
            prefix = np.concatenate(stage.raw[:step])
            if before is None:
                before = (initial, cmds, prefix)
            if initial != before[0] or not np.array_equal(before[1], cmds):
                raise ValueError("Different initial state or controls before the recovery")
            if not np.array_equal(before[2], prefix):
                raise ValueError("Different physics before the recovery")
            for _ in range(settle.HORIZON - 1):
                if stage.frames[-1].f[11] or stage.step(actors):
                    break
            values = settle.outcome(stage.frames, np.concatenate(stage.raw), point, slot * 5)
            capture(idx, stage, step, point, values, [0.0])
    with (args.dest / "summary.json").open("x", encoding="utf8") as f:
        json.dump([v for _, v in sorted(starts)], f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("brain", "wrist", "model", "pool", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--options", nargs="+", type=int, default=[0, 1, 3, 13])
    torch.set_num_threads(1)
    record(p.parse_args())
