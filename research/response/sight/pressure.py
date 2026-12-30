"""Run 1v1 comparisons or a full shift with two pressure-aware players on a local CTU rink."""

import argparse
import json
from pathlib import Path

import numpy as np

from .. import verify
from ..__main__ import extra, loose, play, rushes
from ..release import Aligned
from ..together import Join
from .race import Guard
from .touch import Pressure
from .turn_test import boards


def player_for(name, w, seed, refit=False):
    from research.brain import apprentice, player

    base = player.Player(
        w / "pupil-b-brain.npz", seed=seed, style=apprentice.style("teacher"), **apprentice.NIGHT
    )
    if name == "guide":
        from .carry import Guide, Follow

        return Guide(Join(Follow(base, w, refit), w, coupled=True), w, refit=refit)
    coupled = Join(Guard(base, w, refit), w, coupled=True)
    if name == "guard":
        return Aligned(coupled, w, feedback=True)
    if name != "pressure":
        raise ValueError("Unknown player")
    return Pressure(coupled, w, refit=refit)


def save_readings(path, agents, slots):
    actors = [(a, i) for a, i in zip(agents, slots, strict=True) if isinstance(a, Pressure)]
    if not actors:
        return
    x = np.asarray([a.readings for a, _ in actors], dtype="f")
    assert x.ndim == 3 and x.shape[2] == 6 and np.isfinite(x).all()
    with (path / "senses.npz").open("xb") as f:
        traces = {
            f"line_{slot}": np.asarray(a.pupil.base.track, dtype="f").reshape(-1, 9)
            for a, slot in actors
            if hasattr(getattr(getattr(a, "pupil", None), "base", None), "track")
        }
        np.savez_compressed(f, q=x, slots=np.array([i for _, i in actors]), **traces)


def shift(w, path, name, refit):
    from phl_brains.ctu import openings
    from research.teamplay.play import leg

    case = openings.schedule(["D01"], "1v1-g")[0]
    agents = [player_for(name, w, seed, refit) for seed in [950, 951]]
    data = leg(path, case, 30, *agents)
    save_readings(path, agents, [0, 5])
    with (path / "plans.json").open("x", encoding="utf8") as f:
        json.dump([a.events for a in agents], f, allow_nan=False)
    for side, q in zip(["Red", "Blue"], data["teams"], strict=True):
        print(
            side,
            {
                k: q[k]
                for k in (
                    "controlTicks",
                    "movingTicks",
                    "backhandTicks",
                    "forehandTicks",
                    "shots",
                    "targets",
                    "gf",
                )
            },
        )
    return data


def series(w, path, name, group, count, refit):
    items, first, seconds = {
        "loose": (loose, 950, 7),
        "rush": (rushes, 7160, 7),
        "boards": (boards, 17340, 6),
    }[group]
    entries = items()
    count = len(entries) if count is None else count
    if not 1 <= count <= len(entries):
        raise ValueError(f"Use 1 to {len(entries)} starts")
    path.mkdir(parents=True, exist_ok=False)
    for j, opening in enumerate(entries[:count]):
        for seat, slot in [("focus", opening.focus), ("other", 5 - opening.focus)]:
            actor = player_for(name, w, first + j, refit)
            where = path / seat / opening.id
            play(
                where,
                w,
                opening,
                ["red", "blue"][slot // 5],
                seconds,
                first + j,
                "teacher",
                name,
                actor=actor,
            )
            save_readings(where, [actor], [slot])


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=["guard", "pressure", "guide"])
    p.add_argument("group", choices=["loose", "rush", "boards", "shift", "extended"])
    p.add_argument("--weights", type=Path, default=Path("local/response"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int)
    p.add_argument("--refit", action="store_true", help="Use a trusted local refit")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use an unused output directory")
    torch.set_num_threads(1)
    w = verify(a.weights, release=True, edge=True)
    if a.group == "shift":
        if a.count is not None:
            p.error("Use --count only for series")
        shift(w, a.out, a.name, a.refit)
    elif a.group == "extended":
        if a.count is not None and not 1 <= a.count <= len(extra()):
            p.error("Use one to fourteen starts")
        for j, opening in enumerate(extra()[: a.count]):
            actor = player_for(a.name, w, 15232 + j, a.refit)
            output = a.out / "focus" / opening.id
            play(output, w, opening, "focus", 14, 15232 + j, "teacher", a.name, actor=actor)
            save_readings(output, [actor], [opening.focus])
    else:
        series(w, a.out, a.name, a.group, a.count, a.refit)


if __name__ == "__main__":
    main()
