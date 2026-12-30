"""Compare neural carries with unmodified Incoming on matched CTU practice starts."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import handoff, motion_pairs, team, verify


def advance(folder):
    """BREAKER's offensive-zone puck progress and open lanes. Report the denominator."""
    from research.brain.exam import from_tape
    from research.weak_spots import starts

    card = json.loads((folder / "score.json").read_text(encoding="utf8"))
    side = card["controlled"][0] // 5
    with np.load(folder / "tape.npz", allow_pickle=False) as tape:
        shift = from_tape(tape, card, side)
    v = starts.View(shift, side)
    near = v.far[:-1] - v.far[1:]
    eligible = v.we[:-1] & (v.p[:-1, 1] > 13) & (v.far[:-1] >= 8.0)
    answers = [
        yes for question, _, _, yes in starts.moments(shift, side) if question == "go" and yes is not None
    ]
    return int(eligible.sum()), float(near[eligible].sum()), len(answers), int(sum(answers))


def summary(rows):
    n, gain, asked, taken = (sum(field) for field in zip(*rows, strict=True))
    return dict(frames=n, metres=gain, mps=30.0 * gain / n if n else None, taken=taken, chances=asked)


def attack(out):
    stats = {}
    for name in ("incoming", "handoff"):
        rows = [advance(p.parent) for p in sorted((out / name).glob("*/*/score.json"))]
        if not rows:
            raise ValueError(f"No plays in {name}")
        stats[name] = summary(rows)
    print(json.dumps(stats, indent=2))
    return stats


def make_pair(weights, brain, custom=None):
    from .deflections import controller

    path = verify(weights, incoming=True)
    brain = team.verified_brain(brain)
    net = handoff.load(path, custom=custom)
    return {
        "incoming": controller(path, "assisted", brain),
        "handoff": handoff.solo(controller(path, "plain", brain), path, net),
    }


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--scenario", choices=["loose", "pressure"], default="loose")
    p.add_argument("--start", help="One opening with both colours")
    p.add_argument("--weights", type=Path, default=Path("local/response"))
    p.add_argument("--brain", type=Path, default=Path("local/night-2-brain.npz"))
    p.add_argument("--fitted", type=Path, help="A local refit npz file")
    p.add_argument("--report", action="store_true", help="Read completed pairs without a game install")
    a = p.parse_args()
    if a.report:
        motion_pairs.report(a.out, "handoff")
        attack(a.out)
        return
    import torch

    torch.set_num_threads(1)
    pair = make_pair(a.weights, a.brain, a.fitted)
    weights = a.fitted or a.weights / handoff.WEIGHT[0]
    digest = sha256(weights.read_bytes()).hexdigest()
    print("User-trained" if a.fitted else "Published", digest, flush=True)
    motion_pairs.play_set(a.out, a.scenario, pair, only=a.start, experiment="handoff")
    result = {"net": digest, "advance": attack(a.out)}
    (a.out / "carry.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
