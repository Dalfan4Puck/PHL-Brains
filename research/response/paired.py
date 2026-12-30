"""Same Night player, both sides of every loose 1v1, paired with its own assisted version."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from .__main__ import loose, play
from .compare import paired, series, total
from .deflections import controller


def report(root, names=("plain", "assisted")):
    groups = []
    results = {}
    all_shifts = {v: {} for v in names}
    for side in ("focus", "other"):
        data = {v: series(root / side / v) for v in names}
        delta = paired(*data.values())
        groups.append(delta)
        results[side] = {v: total(d) for v, d in data.items()}
        results[side]["changeMovingTicks"] = delta
        for variant in names:
            all_shifts[variant].update({(side, k): row for k, row in data[variant].items()})
    if set(groups[0]) != set(groups[1]):
        raise ValueError("Need the same openings on both sides")
    for variant, data in all_shifts.items():
        for k in groups[0]:
            focus, other = (data[(s, k)][0] for s in ("focus", "other"))
            if {focus[2], other[2]} != {0, 5} or focus[3:] != other[3:]:
                raise ValueError(f"Need opposite seats, same time, seed and style for {variant} at {k}")
    results["both"] = {v: total(d) for v, d in all_shifts.items()}
    results["positiveBothAveraged"] = sum(groups[0][k]+groups[1][k] > 0 for k in groups[0])
    results["positiveShifts"] = sum(d > 0 for g in groups for d in g.values())
    return results


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--brain", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("local/response"))
    p.add_argument("--count", type=int, default=15)
    a = p.parse_args()
    if a.out.exists() or not 1 <= a.count <= 15:
        p.error("Use a new directory and a count of 1 to 15")
    a.out.mkdir(parents=True)
    digest = sha256(a.brain.read_bytes()).hexdigest()
    (a.out / "brain.txt").write_text(digest + "\n", encoding="ascii")
    import torch

    torch.set_num_threads(1)
    actors = {v: controller(a.weights, v, a.brain) for v in ("plain", "assisted")}
    for i, opening in enumerate(loose()[:a.count]):
        for j, side in enumerate(("focus", "other")):
            slot = opening.focus if side == "focus" else 5 - opening.focus
            team = "red" if slot == 0 else "blue"
            seed = 950 + i
            for variant in list(actors)[:: 1 if (i + j) % 2 == 0 else -1]:
                if (a.out / "stop").exists():
                    return
                actor = actors[variant]
                base = actor if variant == "plain" else actor.pupil.base.who
                base.seed = seed
                base.shifts = 0
                dest = a.out / side / variant / opening.id
                play(dest, a.weights, opening, team, 7, seed, "stored", variant, actor=actor)
    results = report(a.out)
    results["brainSha256"] = digest
    print(json.dumps(results["both"], indent=2), flush=True)
    (a.out / "paired.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
