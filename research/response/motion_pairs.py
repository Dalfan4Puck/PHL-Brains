"""Paired Night 2 practice with the same Incoming player and an optional learned motion prior."""

import json
from argparse import ArgumentParser
from pathlib import Path


def cases(group):
    from .__main__ import situations

    if group not in ("loose", "pressure"):
        raise ValueError("Choose loose or pressure")
    kinds = {"rush", "carry", "pressure", "battle", "pass"}
    rows = [
        s
        for s in situations()
        if (s.kind.startswith("loose ") if group == "loose" else s.kind in kinds)
    ]
    expected, seed, seconds = (15, 950, 7) if group == "loose" else (16, 5900, 8)
    if len(rows) != expected or [s.id for s in rows] != sorted(s.id for s in rows):
        raise ValueError("Different development openings")
    for i, opening in enumerate(rows):
        for side in ("focus", "other"):
            seat = opening.focus if side == "focus" else 5 - opening.focus
            yield i, opening, side, "red" if seat == 0 else "blue", seconds, seed + i


def fitted(folder, reference):
    """Read a user-trained pair with the released architecture."""
    import numpy as np

    from .motion import WEIGHTS

    model = {}
    for name in WEIGHTS:
        with np.load(folder / name, allow_pickle=False) as z:
            wanted = (
                {"weight"} if name == "inverse1.npz" else set(reference) - {"weight"}
            )
            if set(z.files) != wanted or len(z.files) != len(wanted):
                raise ValueError(f"Unexpected arrays in {name}")
            for key in wanted:
                a = z[key]
                if (
                    a.dtype != reference[key].dtype
                    or a.shape != reference[key].shape
                    or not np.isfinite(a).all()
                ):
                    raise ValueError(f"Invalid array {key} in {name}")
                model[key] = a
    if np.any(model["std"] <= 0) or np.any(model["scale"] <= 0):
        raise ValueError("Expected positive scale and std")
    return model


def make_pair(weights, brain, custom=None):
    from .deflections import controller
    from .motion import load_motion, skater
    from .team import verified_brain

    brain = verified_brain(brain)
    plain = controller(weights, "assisted", brain)
    model = fitted(custom, load_motion(weights)) if custom else None
    changed = skater(controller(weights, "plain", brain), weights, model)
    return {"incoming": plain, "motion": changed}


def restart(actor, seed):
    # A normal multi-shift reset changes the random draw. Each pair gets its own seed.
    base = actor.pupil.base.who
    base.seed = seed
    base.shifts = 0


def report(folder, experiment="motion"):
    from .compare import paired, series, total

    arms = ("incoming", experiment)
    runs = {a: {} for a in arms}
    gains = {}
    for side in ("focus", "other"):
        left, right = [series(folder / a / side) for a in arms]
        for a, d in zip(arms, (left, right), strict=True):
            runs[a].update({(side, k): v for k, v in d.items()})
        for start, ticks in paired(left, right).items():
            gains[start] = gains.get(start, 0) + int(ticks)
    totals = {a: total(rows) for a, rows in runs.items()}
    totals["movingTicksDeltaPerOpening"] = gains
    print(json.dumps(totals, indent=2))
    return totals


def play_set(dest, group, pair, *, only=None, experiment="motion"):
    from .__main__ import play

    if experiment not in ("motion", "handoff") or set(pair) != {"incoming", experiment}:
        raise ValueError("Expected Incoming and one comparison skater")
    rows = list(cases(group))
    if only is not None:
        rows = [row for row in rows if row[1].id == only]
        if not rows:
            raise ValueError("Start unavailable in this group")
    dest.mkdir(parents=True, exist_ok=False)
    for i, opening, side, team, seconds, seed in rows:
        arms = (
            ("incoming", experiment)
            if (i + int(side == "other")) % 2 == 0
            else (experiment, "incoming")
        )
        for name in arms:
            actor = pair[name]
            restart(actor, seed)
            sub = dest / name / side / opening.id
            play(sub, None, opening, team, seconds, seed, "stored", name, actor=actor)
            if name == "motion":
                m = actor.pupil
                info = dict(considered=m.eligible, chosen=m.motion, reranked=m.reranked)
                (sub / "motion.json").write_text(json.dumps(info), encoding="utf8")
            elif name == "handoff":
                m = actor.pupil
                info = dict(considered=m.eligible, chosen=m.chosen)
                (sub / "handoff.json").write_text(json.dumps(info), encoding="utf8")
    totals = report(dest, experiment)
    (dest / "comparison.json").write_text(json.dumps(totals, indent=2), encoding="utf8")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--scenario", choices=("loose", "pressure"), default="loose")
    p.add_argument("--start", help="Just this opening, both sides")
    p.add_argument("--brain", type=Path, default=Path("local/night-2-brain.npz"))
    p.add_argument("--weights", type=Path, default=Path("local/response"))
    p.add_argument(
        "--fitted", type=Path, help="Folder with your own motion1.npz and inverse1.npz"
    )
    p.add_argument(
        "--report",
        action="store_true",
        help="Read a completed comparison without launching Puck",
    )
    p.add_argument("out", type=Path)
    opt = p.parse_args()
    if opt.report:
        report(opt.out)
        return
    import torch

    torch.set_num_threads(1)
    from hashlib import sha256

    from .motion import WEIGHTS

    folder = opt.fitted or opt.weights
    hashes = {
        name: sha256((folder / name).read_bytes()).hexdigest() for name in WEIGHTS
    }
    print("User-trained" if opt.fitted else "Published", hashes, flush=True)
    play_set(
        opt.out,
        opt.scenario,
        make_pair(opt.weights, opt.brain, opt.fitted),
        only=opt.start,
    )
    (opt.out / "models.json").write_text(json.dumps(hashes, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
