"""Self-contained, offline rink. No engine, network, localhost or third-party assets."""
from __future__ import annotations

from importlib.resources import files
import json

from .archive import DEFAULT, find_race
from .bench import reference, case
from .data import find, START, LAST
from .race import Race, run


def _player(b):
    return [b.x, b.z, b.fx, b.fz, b.bx, b.bz, b.by, b.sprint, b.pivot, b.brake]


def render(ident, candidate=None, directory=DEFAULT) -> bytes:
    ident = ident.strip().upper()
    clip = find_race(ident, directory) if ident.startswith('G') else find(ident)
    if clip.kind != "race" and candidate is not None:
        raise ValueError("A challenger needs a race. Use E09-46 or omit the brain for a longer play.")
    frames = [[list(f.puck), [_player(b) for b in f.players]] for f in clip.frames()]
    trials = []
    if clip.kind == "race":
        race = Race.load(clip)
        for brain in (reference(), candidate):
            if brain is None:
                continue
            trial = run(race, brain)
            trials.append(dict(name=brain.name, score=case(trial.score),
                               path=[_player(b) for b in trial.path], controls=trial.controls))
    data = dict(id=clip.id, split=clip.split, frames=frames, trials=trials, focus=clip.focus,
                team=clip.team, start=START, last=LAST)
    # Only validated brain labels and numeric traces are embedded. Keep the
    # payload inert even if a future version accepts richer display names.
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = files(__package__).joinpath("viewer.html").read_text("utf-8")
    return template.replace("__PHL_DATA__", payload).encode("utf-8")
