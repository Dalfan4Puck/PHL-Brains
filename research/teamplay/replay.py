"""Run a local controller on recorded inputs or all 34 opening lineups. NumPy only."""

import json
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from examples import rink
from phl_brains.ctu import openings, drills
from . import N, TEAMS, Shift, checked, observe


def fixture(mode, start="D01", *, seconds=30):
    """Both sides' visible first observations before a native reset. No game files."""
    opening = openings.schedule([start], mode)[0]
    return tuple(
        observe(opening.b[-1], opening.b[-4], opening.f[-1, 4:10], opening.roles, side, 0, 30 * seconds)
        for side in range(2)
    )


def smoke(factory):
    """Validate shapes and reset behavior for all legal rosters, including the solo skater."""
    count = 0
    model = factory()
    for mode in drills.MODES:
        for seen, roles in fixture(mode):
            if not np.any(roles):
                continue
            model.reset()
            checked(model.step(seen.copy(), roles.copy()), roles)
            count += 1
    return count


def recorded(pack, leg=1, *, folder=rink.DEFAULT, fetch=False):
    """Return opening, scheduled duration and one verified public recording."""
    if pack not in rink.MATCHES or not 1 <= leg <= 12:
        raise ValueError("Use a public match name and a leg from 1 to 12")
    spec = json.loads((rink.ROOT / "progress" / "runs" / (pack + ".json")).read_bytes())["spec"]
    for j, info, tape in rink.readings(pack, folder, fetch=fetch, audit=True):
        if j == leg:
            play = openings.schedule([info["start"]], spec["mode"])[0]
            if not np.array_equal(play.roles, info["roles"]) or len(tape["commands"]) > spec["frames"]:
                raise ValueError("Bad lineup or clock")
            return play, spec["frames"], tape
    raise ValueError("Missing leg")


def inputs(play, duration, tape, side):
    """Rebuild exactly what a local side could have known. No access to recorded decisions."""
    if side not in (0, 1):
        raise ValueError("Expected side 0 or 1")
    previous = Shift(play, duration)
    for k in range(len(tape["b"]) - 1):
        if tape["f"][k, 0] != k or k >= duration:
            raise ValueError("Inconsistent replay clock")
        yield observe(tape["b"][k], previous.lag[0], tape["f"][k, 4:10], play.roles, side, k, duration)
        previous.lag.append(tape["b"][k].copy())


def baseline(play, duration, tape, side):
    """Return a training pair. The second array is a label only."""
    x = np.stack([row for row, _ in inputs(play, duration, tape, side)])
    start = TEAMS[side]
    return x, tape["commands"][:, start : start + 4, :8].copy()


def compare(agent, play, duration, tape, side):
    """A first difference is a fork. No new game result follows from a replay."""
    start = TEAMS[side]
    active = play.roles[start : start + 4] != 0
    if not active.any():
        raise ValueError("Missing side")
    agent.reset()
    actions = []
    for obs, roles in inputs(play, duration, tape, side):
        actions.append(checked(agent.step(obs, roles.copy()), roles))
    target = tape["commands"][:, start : start + 4, :8]
    delta = np.abs(np.stack(actions)[:, active] - target[:, active])
    diff = np.flatnonzero(delta.max((1, 2)) > 0.00002)
    return {
        "decisions": len(actions),
        "skaters": int(active.sum()),
        "firstChangedCommand": int(diff[0]) if diff.size else None,
        "meanAbsError": delta.mean((0, 1)).tolist(),
    }


class Probe:
    """A shape check. Holds the stick near the ice, leaves all skating inputs up."""

    def reset(self):
        pass

    def step(self, obs, roles):
        if obs.shape != (4, N) or obs.dtype != np.float32 or roles.dtype != np.int32:
            raise ValueError("Unexpected model input")
        actions = np.zeros((4, 8), "f")
        actions[roles != 0, 6] = 30
        return actions


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--pack", choices=sorted(rink.MATCHES))
    p.add_argument("--leg", type=int, choices=range(1, 13), default=1)
    p.add_argument("--folder", default=rink.DEFAULT, type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    print(len(drills.MODES), "lineups,", smoke(Probe), "active sides passed the shape probe")
    if args.pack:
        game = recorded(args.pack, args.leg, folder=args.folder, fetch=args.fetch)
        for side in (0, 1):
            print(side, compare(Probe(), *game, side))


if __name__ == "__main__":
    main()
