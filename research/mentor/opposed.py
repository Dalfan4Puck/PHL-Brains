"""Practice two-sided pickups against Link. The two goalies hold their starting requests."""

from contextlib import nullcontext
from pathlib import Path
from argparse import ArgumentParser
from collections import deque
import time
import numpy as np

from phl_brains import CONTROLS, FIELDS
from phl_brains.ctu import skater, protocol, score
from research.brain import openings
from research.brain.level import Guest
from research.flight.local import open_ice
from .collect import pack


def skates(brain, wrist, seed):
    from research.brain import apprentice, player

    actor = player.Player(brain, seed=seed, style=apprentice.style("teacher"), **apprentice.NIGHT)
    if wrist is not None:
        from .student import Student

        actor = Student(actor, wrist)
    actor.reset()
    return actor


def play(ice, opening, teachers, seeds, actors, seconds):
    total = 30 * seconds
    lag = deque(opening.b[-skater.LAG - 1 : -1], maxlen=skater.LAG)
    pose = opening.reset(ice)
    frames = [pose]
    raw = []
    eyes = [[], []]
    orders = [[], []]
    for k in range(total):
        use = pose.hold().copy()
        for team in (0, 1):
            slot = 5 * team
            old = use[slot, :8].copy()
            x = skater.view(pose.b, lag[0], pose.f[4:10], opening.roles, slot, old, k, total)
            o = np.array([x[z] for z in FIELDS[:152]], "f")
            if not np.isfinite(o).all() or abs(o).max() > 10000:
                raise FloatingPointError(
                    f"Invalid team view in {opening.id} team {team} decision {k}: {[(FIELDS[i], o[i]) for i in np.flatnonzero(~np.isfinite(o) | (abs(o) > 1e4))]}"
                )
            guest = teachers[team]
            aim = (*pose.extra[slot, :2], pose.b[slot, 35])
            if not k:
                guest.sit(x, aim)
            if actors[team] is not None and k:
                guest.hold(aim)
            advice = guest.step(x)
            cmd = np.array([advice.get(z, old[j]) for j, z in enumerate(CONTROLS)], "f")
            actual = cmd.copy()
            if actors[team] is not None:
                obs = np.zeros((4, 152), "f")
                obs[0] = o
                request = actors[team].step(obs, np.array([1, 0, 0, 0]))[0]
                actual = request
            use[slot, :8] = actual
            use[slot, 8:] = 0.0
            eyes[team].append(o)
            orders[team].append([old, cmd, actual])
        lag.append(pose.b.copy())
        pose, t = ice.interval(protocol.timing(k), use, {})
        frames.append(pose)
        raw.append(t)
        if pose.f[11]:
            break
    samples = np.concatenate(raw)
    states, h = score.samples(frames, samples)
    owner = score.custody(samples[:, 4:10], states, h)
    rows = []
    for team, i in enumerate([0, 5]):
        held = owner == i
        tap = (h[:, i, 0] > 0.5) & (h[:, i, 1] > 0.003)
        moving = np.linalg.norm(states[:, i][:, [11, 13]], axis=1) >= 4.0
        a = np.column_stack([held, tap, moving, h[:, i, 4] > 0, h[:, i, 5] > 0])
        rows.append((np.array(eyes[team]), np.array(orders[team]), a, seeds[team]))
    return rows


def generate(args):
    with np.load(args.root / "pool.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    if not np.isin(d["game"], np.arange(1, 41)).all():
        raise ValueError("Training only")
    if not 0 <= args.shard < args.parts:
        raise ValueError("Invalid shard")
    if args.wrist and not args.brain:
        raise ValueError("Need brain")
    brain = wrist = None
    if args.brain:
        import torch
        from research.brain import net

        torch.set_num_threads(1)
        brain = net.load(args.brain)
        if args.wrist:
            from .student import load

            wrist = load(args.wrist)
    entries = [
        i
        for i in range(len(d["game"]))
        if (not args.validation or d["game"][i] % 8 == 0)
        and (args.include or args.validation or d["game"][i] % 8 != 0)
    ]
    todo = entries[: args.count][args.shard :: args.parts]
    path = args.dest / f"ice-{args.version}-{args.shard}"
    path.mkdir(parents=True, exist_ok=True)
    teachers = [Guest("link"), Guest("link")]
    start = time.monotonic()
    fresh = getattr(args, "fresh", False)
    marker = path / "fresh"
    if marker.exists() != fresh and any(path.glob("link-*.npz")):
        raise ValueError("Use a separate folder for fresh launches")
    if fresh:
        marker.touch()
    session = path / f"session-{len(list(path.glob('session-*')))}"
    with nullcontext() if fresh else open_ice(session) as shared:
        for j in range(0, len(todo), 12):
            if (args.dest / "stop").exists():
                return
            target = path / f"link-{j:04d}.npz"
            if target.exists():
                continue
            clips = []
            for t in todo[j : j + 12]:
                o = openings.built(d, t)
                tags = [(int(d["game"][t]), int(d["tick"][t]), i) for i in (0, 5)]
                actors = [None, None]
                if brain is not None:
                    for team in [0, 1]:
                        if args.both or (o.focus // 5 == team) != args.reverse:
                            actors[team] = skates(brain, wrist, args.seed + 2 * t + team)
                try:
                    # A reset on a reused host can differ at the first observation.
                    with open_ice(session / str(t)) if fresh else nullcontext(shared) as ice:
                        clips += play(ice, o, teachers, tags, actors, args.seconds)
                except FloatingPointError as err:
                    print(str(err), flush=True)
                    raise
            batch = pack(clips)
            with target.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f, **batch)
            target.with_suffix(".tmp").rename(target)
            print(
                j + len(clips) // 2,
                len(todo),
                round(time.monotonic() - start, 1),
                batch["obs"].shape,
                batch["trace"].sum(0),
                flush=True,
            )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--version", type=int, default=3)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--count", type=int, default=960)
    p.add_argument("--seconds", type=int, default=3)
    p.add_argument("--seed", type=int, default=6901)
    p.add_argument("--brain", type=Path)
    p.add_argument("--wrist", type=Path)
    p.add_argument("--validation", action="store_true")
    p.add_argument("--include", action="store_true")
    p.add_argument("--fresh", action="store_true", help="Launch a new CTU process on every opening")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--both", action="store_true")
    generate(p.parse_args())
