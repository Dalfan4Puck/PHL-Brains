"""The one check that decided, on starts nobody learned from. About three minutes per kind of feet.

    python -m phl_brains data --pack 9 10 11 12
    python -m research.pocket_two.check none
    python -m research.pocket_two.check inside

One skater, 1.5 seconds, the puck on his stick, the net 25 to 100 degrees off his nose. Up to seven moments from each game of packs 9
to 12 without G085 to G088, because those four are in the training. Three judges: the forecast of foresee.py, the same with only the
fifth contact net, which the training never used, and the pond, whose puck knows nothing of the contact model.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from examples.craft import weights
from progress.form import crosses
from research.pocket_two.foresee import AT, HARD, Errors, Rinks, codex, course, files, net, play
from research.pocket_wrist import train


def fresh():
    """Moments from packs 9 to 12."""
    from research.replays import games
    path = Path("local/pocket-two/fresh.npz")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        train.save(path, train.cut([g for g in games("train")[80:120] if g not in ("G085", "G086", "G087", "G088")], "turn", 7))
    return train.read(path)


def interval(d, game, rng):
    """The mean in points, and 95% from drawing whole games."""
    rows = [d[game == g] for g in np.unique(game)]
    draws = [np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))]).mean() for _ in range(3000)]
    return [round(100 * float(v), 1) for v in (d.mean(), *np.quantile(draws, (.025, .975)))]


def stick(z):
    """How he moves it in full seconds with the puck: sideways span, changes of side per second as in progress/form.py, and how far the
    blade is from the shoulder."""
    side, puck, ahead = (z[..., AT[k]] for k in ("stick.right", "puck.right", "stick.ahead"))
    near, span, across = z[..., AT["close_control"]] > 0, [], []
    for r in np.ndindex(z.shape[:2]):
        for a in (0, 15):
            if near[r][a:a + 30].mean() >= .9:
                x = side[r][a:a + 30]
                span.append(np.percentile(x, 90) - np.percentile(x, 10))
                across.append(crosses(x, puck[r][a:a + 30]))
    away = np.hypot(side * z[..., AT["hand"]] + .5, ahead - .3)[near]
    return dict(seconds=len(span), span=round(float(np.median(span)), 2), across=round(float(np.mean(across)), 2), shoulder=round(float(np.median(away)), 2))


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("feet", choices=("none", "inside"))
    feet = ask.parse_args().feet
    starts, rng, turns, out = fresh(), np.random.default_rng(3), codex()[2], {}
    first, z = np.array([s.game for s in starts]), Rinks(starts, range(len(starts))).table()
    before, off = z[:, [AT["attack_right"], AT["attack_ahead"]]], net(z)
    keep = off >= HARD if feet == "inside" else np.abs(off) >= HARD
    judges = {"forecast": dict(errors=Errors(turns), repeats=3, seed=101), "fifth net": dict(errors=Errors(turns, weights("contact")[4:]), repeats=2, seed=103),
              "pond": dict(errors=None, pond=True, repeats=2), "pond, aim slides": dict(errors=None, pond=True, slides=True, repeats=2)}
    for judge, how in judges.items():
        own = {}
        for name, (brain, hands) in files(feet).items():
            own[name], seen, _ = play(brain, hands, starts, before, **how)
            if judge == "forecast":
                out[f"stick of {name}"] = stick(seen[:, keep])
        end = {k: v[:, :, -15:].mean((0, 2)) for k, v in own.items()}
        out[judge] = dict(starts=int(keep.sum()), control={k: interval(v[keep], first[keep], rng) for k, v in end.items()},
                          course={k: course(v[:, keep]) for k, v in own.items()},
                          more={k: interval((end["pocket 2"] - v)[keep], first[keep], rng) for k, v in end.items() if k != "pocket 2"})
        print(feet, judge, json.dumps(out[judge]["control"]), "\n   Pocket 2 minus", json.dumps(out[judge]["more"]), flush=True)
    folder = Path("local/pocket-two")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"check-{feet}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
