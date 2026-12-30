"""When does he lose the puck? A recount of the turns that Codex played in the game. Needs numpy.

    python -m research.pocket_ctu.run --fetch
    python -m research.entries.run --fetch
    python -m research.pocket_wrist.game

A few seconds. Control is Codex's: the puck near the blade, at his pace and touched by him in the last 0.3 seconds, for every hundredth of a second. The pocket files and
two of the big wrists are in the first recording, the old hands in the second. Both have the same 243 starts. The numbers go
to game.json.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

HARD, MOVE = 25, 3                  # degrees off his nose at the start, degrees of yaw per decision that count as a move
PARTS = {"0 to 0.3 s": (0, 30), "0.3 to 0.6 s": (30, 60), "0.6 to 0.9 s": (60, 90), "0.9 to 1.2 s": (90, 120),
         "1.2 to 1.5 s": (120, 150), "last 0.15 s": (135, 150), "whole turn": (0, 150)}
ARMS = {"none": dict(old=(1, 0), reach=(0, 5), touch=(0, 4), pocket=(0, 0)),
        "inside": dict(old=(1, 1), reach=(0, 2), touch=(0, 3), pocket=(0, 1))}      # which recording, which column


def changes(yaw):
    """How often the stick changes its direction, per second, for each turn. Small moves do not count."""
    step = np.diff(yaw, axis=1)
    kept = [np.sign(r[np.abs(r) > MOVE]) for r in step]
    return np.array([(k[1:] != k[:-1]).sum() for k in kept]) / (yaw.shape[1] / 30)


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("--pocket", type=Path, default=Path("local/pocket-ctu/pocket-turns.npz"))
    ask.add_argument("--entries", type=Path, default=Path("local/entries/inside-turns.npz"))
    args = ask.parse_args()
    tapes = []
    for path in (args.pocket, args.entries):
        with np.load(path, allow_pickle=False) as f:
            tapes.append(dict(f))
    game, first = tapes[0]["game"], tapes[0]["obs"][:, 0, 0]
    if np.abs(first - tapes[1]["obs"][:, 0, 0]).max() > 1e-4:
        raise SystemExit("the two recordings have different starts")
    hand = first[:, 10]
    net = np.degrees(np.arctan2(first[:, 30] * hand, first[:, 31]))
    sides = {"both sides": np.abs(net) >= HARD, "stick side": net >= HARD, "other side": net <= -HARD}
    rng, out = np.random.default_rng(1), {}

    def against(gap, keep):
        """The mean in points, and a 95% interval from drawing whole games. There are only five."""
        rows = [gap[keep & (game == g)] for g in np.unique(game[keep])]
        draws = [np.concatenate([rows[j] for j in rng.integers(len(rows), size=len(rows))]).mean() for _ in range(2000)]
        return [round(100 * float(v), 1) for v in (gap[keep].mean(), *np.quantile(draws, (.025, .975)))]

    for feet, arms in ARMS.items():
        has = {name: tapes[t]["custody"][:, k].astype(float) for name, (t, k) in arms.items()}
        out[feet] = {}
        for side, keep in sides.items():
            out[feet][side] = dict(
                starts=int(keep.sum()),
                control={name: {p: round(100 * float(v[keep, a:b].mean()), 3) for p, (a, b) in PARTS.items()} for name, v in has.items()},
                whole={f"pocket - {k}": against((has["pocket"] - has[k]).mean(1), keep) for k in ("old", "reach", "touch")},
                end={f"pocket - {k}": against((has["pocket"] - has[k])[:, 135:].mean(1), keep) for k in ("old", "reach", "touch")})
        hard = sides["both sides"]
        out[feet]["the stick"] = {name: dict(
            changes=round(float(changes(tapes[t]["move"][hard, k, :, 7]).mean()), 2),
            blade_metres=round(float(np.median(np.ptp(tapes[t]["obs"][hard, k, :, 24], axis=1))), 2)) for name, (t, k) in arms.items()}
    Path(__file__).with_name("game.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for feet, r in out.items():
        for side in sides:
            print(feet, side, r[side]["starts"], *(f"\n   {k:7}{v}" for k, v in r[side]["control"].items()))
            print("  ", r[side]["whole"], "\n  ", r[side]["end"])
        print(feet, "stick", r["the stick"])


if __name__ == "__main__":
    main()
