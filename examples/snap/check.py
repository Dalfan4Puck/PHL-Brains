"""Compare Snap and Drive on fixed movement, defended looks or fresh CTU approaches."""

from pathlib import Path
from argparse import ArgumentParser
import numpy as np
from research.flight import bank, finalists, keeper, local, run, score
from .player import Snap
from .release import rank


def select(player, obs, arms, spin):
    choices = []
    for j in range(0, len(obs), 24):
        o, u, w = [x[j : j + 24] for x in (obs, arms, spin)]
        m = rank(o, u, w, player.base, player.clock, player.strike)
        choices.append(m.argmax(1))
    return np.concatenate(choices)


def fixed(player, folder, fetch=False):
    d, a = bank.outcomes(22, "check", folder, fetch=fetch)
    i = a["row"]
    inp = [d[key][i] for key in ("obs", "arms", "spin")]
    before = bank.drive(*inp)
    after = select(player, *inp)
    v, w = [bank.selection(a, p) for p in (before, after)]
    print("Fixed checks with 22 choices")
    report(v, w, v["complete"] & w["complete"])
    return before, after


def defended(player, folder, fetch=False):
    d = keeper.data(folder=folder, fetch=fetch)
    menu = finalists.data(folder, fetch=fetch)
    before = menu["pick"][d["index"]]
    after = select(player, *keeper.inputs(d, menu))
    m = keeper.measures(d)
    i = np.arange(len(before))
    good = keeper.common(d)
    for pick in (before, after):
        good &= d["shot"][i, pick, 7] != keeper.RESULTS.index("timeout")
    print("Same decisions with a house goalie")
    left, right = ({k: v[i, pick] for k, v in m.items()} for pick in (before, after))
    report(left, right, good)
    return before, after


def report(v, w, both):
    print("All / matched", len(both), int(both.sum()))
    print("Measure · Drive / Snap · matched Drive / Snap · gains / losses")
    for key in v:
        if key == "complete":
            continue
        a = v[key].astype(bool)
        b = w[key].astype(bool)
        print(
            key, a.sum(), b.sum(), a[both].sum(), b[both].sum(), (both & b & ~a).sum(), (both & a & ~b).sum()
        )


def play(player, dest, mode):
    source = run.sources("dev")
    actual = run.check(local.play(source, player, dest, mode), source)
    print(len(source["game"]), "starts", mode)
    print(*run.COLUMNS)
    print(*score.flags(actual).sum(0))
    return actual


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=bank.DEFAULT)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--play", type=Path)
    p.add_argument("--mode", choices=["hold", "linear"], default="hold")
    args = p.parse_args()
    player = Snap(drill=True)
    if args.play:
        play(player, args.play, args.mode)
    else:
        fixed(player, args.folder, args.fetch)
        defended(player, args.folder, args.fetch)


if __name__ == "__main__":
    main()
