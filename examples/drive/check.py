"""Compare measured 1v0 shots and replay the wrist on the recorded observations.
Only --play requests a new simulation. Supply an unused local path.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from phl_brains import CONTROLS, FIELDS
from phl_brains.ctu import cli
from examples.release import _read
from examples.release.skater import SHOT
from examples.pulse import approach
from . import ROOT
from .player import Drive

CASES = "d48c64162adfe236e363a15fe1f0a303a75a8efdec71413cdc8cc1b78fed83fa"
SCHEMA = {
    "offset": ("<i4", (318,)),
    "obs": ("<f8", (7930, 160)),
    "commands": ("<f4", (7930, 3)),
    "result": ("<f4", (317, 10)),
    "start": ("<i4", (317,)),
}


def data():
    d = _read(ROOT / "cases.npz", CASES, SCHEMA)
    if d["offset"][0] != 0 or d["offset"][-1] != len(d["obs"]) or (np.diff(d["offset"]) <= 0).any():
        raise ValueError("Invalid play offsets")
    return d


def practice():
    return Drive(cli.entry(ROOT / "none.brain.json"), drill=True)


def replay(actor, pack, previous, idx):
    """Rerun only the controls. An altered choice needs physics to measure its consequences."""
    start, end = pack["offset"][idx : idx + 2]
    obs = pack["obs"][start:end]
    roll, pitch, yaw = obs[0, 157:].tolist()
    mem = actor.reset((*previous[idx].tolist(), 9.0, pitch, yaw, 0.0, 0.0, roll))
    out = []
    first = -1
    for k, values in enumerate(obs):
        r = actor.step(dict(zip(FIELDS, values.tolist(), strict=True)), mem)
        mem = r.memory
        if first < 0 and SHOT in r.fired:
            first = k
        out.append([r.controls[c] for c in CONTROLS[5:]])
    return np.asarray(out, "f"), first


def verify(pack, previous, count):
    actor = practice()
    n = mismatch = starts = 0
    worst = 0.0
    for idx in range(count):
        start, end = pack["offset"][idx : idx + 2]
        predicted, first = replay(actor, pack, previous, idx)
        err = np.abs(predicted - pack["commands"][start:end]).max(1)
        mismatch += int(sum(err > 2e-4))
        starts += int(first != pack["start"][idx])
        worst = max(worst, float(err.max()))
        n += len(predicted)
    print(f"Checked {n} wrist requests across {count} approaches. Largest absolute difference {worst:.6f}.")
    if mismatch or starts:
        raise ValueError(
            f"{mismatch} different requests and {starts} different swing starts. Check the version and numeric environment."
        )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--check", type=int, default=0, metavar="N", help="Replay the first N approaches with NumPy"
    )
    p.add_argument("--play", type=Path, help="Run all 317 with your local CTU install")
    args = p.parse_args()
    if not 0 <= args.check <= 317:
        p.error("Choose a count between 0 and 317")
    table = approach.data()
    new = data()
    cases = [
        ("Pulse", table["results"][:, 1], table["details"][:, 1]),
        ("Drive", new["result"], new["start"][:, None]),
    ]
    if args.check:
        verify(new, table["previous"], args.check)
    if args.play:
        cases.append(("Local Drive", *approach.local(table, "quick", args.play, actor=practice())))
    print(
        "Empty rink, estimated free flight. Hard means on target at 32 m/s or faster. Quick means contact within 180 ms."
    )
    for title, y, d in cases:
        print(title, approach.summary(y, d))


if __name__ == "__main__":
    main()
