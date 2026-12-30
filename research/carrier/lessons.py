"""Record complete solo and contested skills in CTU, on teaching starts only."""

from argparse import ArgumentParser
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

from phl_brains.ctu import score
from phl_brains.ctu.protocol import timing


def training_start(name):
    m = re.fullmatch(r"1v[01]-G([0-9]{3})-([0-9]+)", name)
    if not m or int(m[1]) not in (*range(59, 85), *range(90, 105)):
        raise ValueError("Expected a solo or duel opening from the learning split")
    return name


def supervision(frames, touches, owners, slot, release):
    """Time-align actions with the pickup they cause, never show outcomes to the player."""
    first = np.flatnonzero(np.diff(np.r_[0, owners == slot, 0])).reshape(-1, 2)
    times = np.cumsum([0] + [timing(k) for k in range(frames)])
    if len(owners) != times[-1]:
        raise ValueError("Tape duration differs from its decision count")
    future = np.zeros(frames, dtype="f4")
    for left, right in first:
        hits = np.flatnonzero(touches[left:right, slot])
        if not len(hits) or right - left - hits[0] < 35:
            continue
        start = left + hits[0]
        future[(times[:-1] >= start - 90) & (times[:-1] < right)] = 1
    for t in release:
        future[t : t + 12] = 2
    return future


def teach(opening, make, dest, seconds):
    from research.teamplay.play import leg

    name = training_start(opening.id)
    seats = [0] if name.startswith("1v0-") else [0, 5]
    players = [make() for _ in seats]
    seen = {k: [] for k in seats}

    def collect(t, side, obs, roles, commands):
        if tuple(np.flatnonzero(roles)) != (0,) or len(seen[side * 5]) != t:
            raise ValueError("Unexpected seat or skipped decision")
        seen[side * 5].append(np.concatenate([obs[0], commands[0]]))

    folder = dest / name
    match = leg(folder, opening, seconds, *players, record=collect)
    with np.load(folder / "tape.npz", allow_pickle=False) as archive:
        b, f, t = [archive[k] for k in ("b", "f", "ticks")]
    body, extra = score.samples([SimpleNamespace(b=x, f=y) for x, y in zip(b, f, strict=True)], t)
    owner = score.custody(t[:, 4:10], body, extra)
    touch = (extra[:, :, 0] > 0.5) & (extra[:, :, 1] > 0.001)
    samples = []
    for player, seat in zip(players, seats, strict=True):
        fired = [v["t"] for v in player.motor.offers if v["fired"]]
        weights = supervision(match["frames"], touch, owner, seat, fired)
        rows = np.asarray(seen[seat], dtype="f")
        if rows.shape != (match["frames"], 160) or not np.isfinite(rows).all():
            raise ValueError("Invalid skater lesson")
        samples.append((rows, weights))
    x, priority = map(np.stack, zip(*samples, strict=True))
    with (folder / "lesson.npz").open("xb") as stream:
        np.savez_compressed(stream, obs=x[:, :, :152], controls=x[:, :, 152:], priority=priority)
    print(
        name,
        match["frames"],
        int((priority == 1).sum()),
        "carry labels,",
        int((priority == 2).sum()),
        "swing labels",
        flush=True,
    )


def main():
    import torch
    from research.brain.openings import openings
    from .player import factory

    p = ArgumentParser(description=__doc__)
    p.add_argument("brain", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pairs", type=int, default=4)
    p.add_argument("--seconds", type=int, default=10)
    a = p.parse_args()
    torch.set_num_threads(1)
    make = factory(a.brain)
    kinds = ["loose open", "loose boards", "loose front", "loose corner", "rush", "breakaway", "rebound"]
    groups = [openings(mode, n=a.pairs, kind=kinds, split="learn", seed=91) for mode in ("1v0", "1v1")]
    a.out.mkdir(parents=True, exist_ok=False)
    for group in zip(*groups, strict=True):
        for opening in group:
            if (a.out / "stop").exists():
                return
            teach(opening, make, a.out, a.seconds)


if __name__ == "__main__":
    main()
