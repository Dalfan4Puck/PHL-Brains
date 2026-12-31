"""Supplementary diagnostics for Link comparisons. The standard hold endpoint stays in audit.py."""

from pathlib import Path
from types import SimpleNamespace
from collections import Counter
from argparse import ArgumentParser
import numpy as np
from phl_brains.ctu import geometry, score
from research.mentor.audit import planned


def diagnose(path, slot):
    with np.load(path / "tape.npz", allow_pickle=False) as d:
        ts = d["ticks"]
        st, h = score.samples(
            [SimpleNamespace(f=f, b=b) for f, b in zip(d["f"], d["b"], strict=True)], ts
        )
        cmd = d["commands"][:, slot]
    own = score.custody(ts[:, 4:10], st, h)
    us = own == slot
    his = own == 5 - slot
    s = st[:, slot]
    blade = geometry.blade(s)[0]
    gap = np.linalg.norm(blade - ts[:, 4:7], axis=1)
    impulse = (h[:, slot, 0] > 0.5) & (h[:, slot, 1] > 0.003)
    tap = us & impulse
    back = tap & (h[:, slot, 4] > 0) & (h[:, slot, 5] <= 0)
    fore = tap & (h[:, slot, 5] > 0) & (h[:, slot, 4] <= 0)
    ix = np.arange(len(ts))
    speed = np.linalg.norm(s[:, [11, 13]], axis=1)
    net = int(us.sum()) - int(his.sum())
    stats = Counter(
        shifts=1,
        controlled=int(tap.any()),
        both=int(back.any() and fore.any()),
        back=int(back.any()),
        fore=int(fore.any()),
        win=int(net > 0),
        loss=int(net < 0),
        tie=int(net == 0),
        net=net,
        carry6=int((us & (speed >= 6.0)).sum()),
        front=int(fore.sum()),
        reverse=int(back.sum()),
        actions=len(cmd),
        rollSteps=int(np.count_nonzero(np.diff(cmd[:, 5]))),
        ticks=int(len(ts)),
    )
    if tap.any():
        f = np.flatnonzero(tap)[0]
        hold = int(np.argmax(np.r_[~us[f:], True]))
        stats.update(
            firstBack=int(back[f]),
            firstFore=int(fore[f]),
            firstOther=int(not (back[f] or fore[f])),
            run=hold,
            capped=min(hold, 100),
            censored=int(f + hold == len(ts)),
            repeat=int(tap[f + 10 : f + min(hold, 30)].any()),
        )
        for size in [25, 35, 50, 75, 100, 150]:
            stats["held" + str(size)] += int(hold >= size)
        # Sensitivity restricted to the same qualifying first hit.
        age = ix - np.maximum.accumulate(np.where(tap, ix, -1000))
        stats["close"] += int(
            hold >= 50 and (gap[f : f + 50] < 0.80).all() and (age[f : f + 50] <= 25).all()
        )
    return stats


def counts(root, player, groups):
    stats = Counter()
    for group in groups:
        for name, seed, folder, slot in planned(root, group):
            stats.update(diagnose(root / player / group / folder / name, slot))
    return stats


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--players", nargs="+", required=True)
    p.add_argument("--groups", nargs="+", default=["challenge"])
    args = p.parse_args()
    for player in args.players:
        print(player, dict(counts(args.root, player, args.groups)))
