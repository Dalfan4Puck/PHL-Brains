"""Reproduce next-touch estimates and separate a spill from a rival taking control."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import nexttouch, regains, recount, replyclock


def extract(owner, carrier, n):
    """Controller steps see play through the end of the previous physics tick."""
    ref = np.asarray(owner)
    if carrier not in (0, 5) or ref.ndim != 1 or not np.isin(ref, [-1, 0, 5]).all():
        raise ValueError("Invalid control clock")
    times = replyclock.clock(n)[:-1] - 1
    if n == 0 or times[-1] >= len(ref):
        raise ValueError("Tape ends before a decision")
    # regains.clocks uses relative carrier/checker roles. Translate back to physical seats.
    if carrier == 5:
        ref = np.where(ref < 0, ref, 5 - ref)
    now = np.full(n, -1, "i1")
    now[1:] = ref[times[1:]]
    if n < 14:
        return []
    rows = []
    for j, seat in enumerate([0, 5]):
        reads = np.lib.stride_tricks.sliding_window_view(now, 10)
        keep = (reads[:, 0] == seat) & (np.r_[-1, now[:-1]][: len(reads)] == seat)
        keep[:4] = False
        # Score both the trained clock and uninterrupted physics control.
        count = np.r_[0, np.cumsum(ref != seat)]
        for step in np.flatnonzero(keep):
            sample = reads[step]
            continuous = count[times[step] + 1] == count[times[step + 9] + 1]
            rows.append(
                (
                    j,
                    int(step),
                    bool(seat == carrier),
                    bool((sample != seat).any()),
                    bool((sample == 5 - seat).any()),
                    bool(not continuous),
                )
            )
    return rows


@torch.inference_mode()
def measure(model, root, book):
    net, mu, sd = model
    records = []
    for key, r in book.items():
        path = root / key
        with (
            np.load(path / "views.npz", allow_pickle=False) as f,
            np.load(path / "tape.npz", allow_pickle=False) as z,
        ):
            o = f["obs"].transpose(1, 0, 2)
            cmd = z["commands"][:, [0, 5], :8].transpose(1, 0, 2)
        rows = extract(regains.clocks(r), r["meta"]["carrier"], cmd.shape[1])
        if not rows:
            continue
        x = nexttouch.observations(o, cmd)
        out = net(torch.from_numpy(((x - mu) / sd).clip(-6, 6)))[0]
        prob = out[:, :, :3].sigmoid().numpy()
        adv = (out[:, :, 7:] - out[:, :, 3:7]).numpy() * nexttouch.SCALE
        delta = np.linalg.norm(0.5 * adv[:, :, :2] + 0.5 * adv[:, :, 2:], axis=2)
        for j, t, attack, lost, taken, gap in rows:
            records.append([attack, *prob[j, t], lost, taken, gap, delta[j, t]])
    return np.asarray(records, dtype=float)


def bins(rows):
    """The two future heads were trained together but predict different events."""
    if rows.ndim != 2 or rows.shape[1] != 8 or not np.isfinite(rows).all():
        raise ValueError("No complete estimates")

    def stats(x):
        if not len(x):
            return dict(n=0)
        _, own, loss, steal, lost, taken, gap, change = x.T
        return dict(
            n=len(x),
            ours=own.mean(),
            predictedLoss=loss.mean(),
            lost=lost.mean(),
            interrupted=gap.mean(),
            predictedSteal=steal.mean(),
            stolen=taken.mean(),
            differenceDegrees=change.mean(),
            lossError=((loss - lost) ** 2).mean(),
            stealError=((steal - taken) ** 2).mean(),
        )

    def separate(role):
        x = rows[rows[:, 0] == role]
        return dict(
            all=stats(x),
            loss=[
                stats(x[(x[:, 2] >= lo) & (x[:, 2] < hi)])
                for lo, hi in [(0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.01)]
            ],
            danger=[
                stats(x[(x[:, 3] >= lo) & (x[:, 3] < hi)])
                for lo, hi in [(0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.01)]
            ],
        )

    return dict(carrier=separate(1), defender=separate(0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw", "records", "model", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("tag", choices=tuple(recount.EXCHANGE))
    a = p.parse_args()
    torch.set_num_threads(1)
    book = json.loads((a.records / (a.tag + "All.json")).read_bytes())["byStart"]
    recount.check_set(book, a.tag)
    result = bins(measure(nexttouch.load(a.model), a.raw / a.tag, book))
    with a.out.open("x", encoding="utf8") as f:
        json.dump(dict(tag=a.tag, summary=result), f, indent=2, allow_nan=False)
    for role, q in result.items():
        print(role, "reads", q["all"]["n"])
        for name, stat in (("loss", "lost"), ("danger", "stolen")):
            print(name, [(x["n"], round(x[stat], 4)) if x["n"] else (0, None) for x in q[name]])
