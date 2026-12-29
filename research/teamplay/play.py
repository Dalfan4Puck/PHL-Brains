"""Local 30 Hz team policies against each other or the house. Windows Puck B1692, CTU S5."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from phl_brains.ctu import drills, openings, score, tracking
from phl_brains.ctu.protocol import timing

from . import Shift


def totals(item, side):
    """Team totals, including forwards and defence. A goal comes from the game."""
    if side not in (0, 1):
        raise ValueError("Expected side 0 or 1")
    slots = [5 * side + j for j in range(4) if item["roles"][5 * side + j]]
    out = {
        k: sum(item["metrics"][i][k] for i in slots)
        for k in (
            "shots",
            "targets",
            "placed",
            "corners",
            "controlTicks",
            "movingTicks",
            "transfers",
            "contacts",
            "keptMoves",
            "forehandTicks",
            "backhandTicks",
            "netTicks",
            "wallTicks",
        )
    }
    out["gf"] = int(item["goal"] == 1 - 2 * side)
    out["ga"] = int(item["goal"] == 2 * side - 1)
    return out


def leg(dest, play, seconds, red=None, blue=None, *, entry_only=False, weights=None, record=None):
    """One local trial. The model receives only the current team observations and the roles.

    Both models are trusted local code. Keep this research interface separate from uploads.
    The optional record callback receives (decision, side, features, roles, actions).
    """
    import torch
    from phl_brains.ctu import cli, house, install, runner, series

    if type(seconds) is not int or not 1 <= seconds <= 30:
        raise ValueError("Duration must be 1 through 30 seconds")
    cli.numerics()
    torch.set_num_threads(1)
    version = series.cached_version("B1692")
    runtime, _ = install.installed(version)
    path = Path(dest)
    if path.resolve().is_relative_to(install.CACHE) or path.resolve().is_relative_to(series.ROOT):
        raise ValueError("Choose output outside the game cache and runner")
    ticks = 30 * seconds
    frames, raw, actions, targets = [], [], [], []
    elapsed = []
    with torch.inference_mode():
        team = house.load(weights)
        team.skating.assign(1)
        team.begin(play)
        interface = Shift(play, ticks, red, blue, entry_only=entry_only)
        with runner.Ice(runtime, version.ctu, path) as ice:
            frame = play.reset(ice)
            frames.append(frame)
            initial = runner.state_hash(frame)
            for k in range(ticks):
                u = team.step(frame)
                w = team.skating.wrists(frame, k, u)
                begin = perf_counter()
                move, wrist = interface.step(frame, u, w, record)
                elapsed.append(1000 * (perf_counter() - begin))
                n = timing(k)
                frame, sample = ice.interval(n, move, wrist)
                frames.append(frame)
                raw.append(sample)
                actions.append(np.frombuffer(ice.pack(n, move), "<f4").reshape(10, 12))
                packed = np.zeros((n, 10, 4), "<f4")
                for slot, seq in wrist.items():
                    packed[:, slot, 0] = 1
                    packed[:, slot, 1:] = seq
                targets.append(packed)
                if frame.f[11]:
                    break
            if set(team.guards) != set(np.flatnonzero(play.roles == 3)):
                raise ValueError("Goalkeeper lineup mismatch")
    if frame.f[11] not in (-1, 0, 1) or (interface.n != ticks and not frame.f[11]):
        raise ValueError("Unexpected end")
    if len(frames) != interface.n + 1 or runner.state_hash(frames[0]) != initial:
        raise ValueError("Changed initial state or bad clock")
    tape = runner.tape(frames, raw, actions, targets)
    measured, events = score.measure(frames, tape["ticks"])
    result = dict(
        format="teamplay.research.v1",
        start=play.id,
        mode=play.name,
        roles=play.roles.tolist(),
        pose=play.digest(),
        initial=initial,
        frames=interface.n,
        duration=ticks,
        controlled=np.flatnonzero(interface.mask).tolist(),
        goal=int(frame.f[11]),
        physics=ice.proof,
        callMsMedianP95Max=np.percentile(elapsed, [50, 95, 100]).round(4).tolist(),
        metrics=measured,
        events=events,
        tracking=tracking.from_game(frames, play.roles),
    )
    with (path / "tape.npz").open("xb") as f:
        np.savez_compressed(f, **tape)
    series.audit_tape(path / "tape.npz", result)
    result["teams"] = [totals(result, s) for s in range(2)]
    with (path / "score.json").open("xb") as f:
        f.write(install.encoded(result))
    return result


def play(
    dest, candidate, opponent=None, *, starts=("D01",), mode="5v5", seconds=30, entry_only=False, weights=None
):
    """Fresh instances each shift, then swap sides while preserving every player's opening.

    For solo modes the two factories take turns as the only skater. A factory of None
    keeps house controls. This creates a research tape outside the league format.
    """
    if not starts or not set(starts) <= set(openings.DEV) | set(openings.SOLO):
        raise ValueError("Use D01 to D06 or solo S01 to S06")
    games = openings.schedule(starts, mode)
    root = Path(dest)
    root.mkdir(parents=True, exist_ok=False)
    results = []
    for game in games:
        for i, pair in enumerate(((candidate, opponent), (opponent, candidate))):
            if game.solo:
                pair = pair[0], None
            red, blue = (factory() if factory is not None else None for factory in pair)
            record = leg(
                root / f"leg-{len(results) + 1:02d}",
                game,
                seconds,
                red,
                blue,
                entry_only=entry_only,
                weights=weights,
            )
            if i and record["initial"] != results[-1]["initial"]:
                raise ValueError("Side swap changed the opening, reject this pair")
            results.append(record)
            print(
                game.id,
                "red" if i == 0 else "blue" if not game.solo else "solo opponent",
                record["frames"],
                "decisions",
                record["teams"][0 if game.solo else i],
                flush=True,
            )
    with (root / "series.json").open("x", encoding="ascii") as f:
        json.dump(
            {
                "format": "teamplay.pairs.v1",
                "mode": mode,
                "entryOnly": entry_only,
                "legs": [
                    {
                        "start": r["start"],
                        "initial": r["initial"],
                        "controlled": r["controlled"],
                        "teams": r["teams"],
                    }
                    for r in results
                ],
            },
            f,
            allow_nan=False,
        )
    return results


def main():
    from .replay import Probe

    p = ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--mode", default="4v1-g", choices=drills.MODES)
    p.add_argument("--seconds", type=int, default=2)
    p.add_argument("--start", default="D01", choices=(*openings.DEV, *openings.SOLO))
    p.add_argument("--entry-only", action="store_true")
    p.add_argument("--weights", type=Path)
    args = p.parse_args()
    print("Wiring test with a stationary skater on each assigned slot against the house.")
    play(
        args.dest,
        Probe,
        starts=(args.start,),
        mode=args.mode,
        seconds=args.seconds,
        entry_only=args.entry_only,
        weights=args.weights,
    )


if __name__ == "__main__":
    main()
