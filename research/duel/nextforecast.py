"""Replay the legal features. The completed sample immediately before a read is its label."""

import argparse
from pathlib import Path
import json
import numpy as np
import torch

from . import nexttouch, recount, regains, replyclock


def intervals(owner, clock):
    """First read has no observed control. Mask all windows lacking nine later reads."""
    if clock[0] or clock[-1] != len(owner) or (np.diff(clock) <= 0).any():
        raise ValueError("Invalid decision clock")
    ix = clock[:-1] - 1
    held = np.stack([owner[ix] == seat for seat in (0, 5)])
    held[:, 0] = False
    use = np.zeros_like(held)
    lost = np.zeros_like(held)
    if len(ix) >= 14:
        use[:, 4:-9] = held[:, 4:-9] & held[:, 3:-10]
        windows = np.lib.stride_tricks.sliding_window_view(held, 10, axis=-1)
        lost[:, :-9] = ~windows.all(-1)
    return use, lost


@torch.inference_mode()
def examples(cue, folder, r):
    net, mu, sd = cue
    if json.loads((folder / "duel.json").read_bytes()) != r["meta"]:
        raise ValueError("Wrong recording")
    with (
        np.load(folder / "views.npz", allow_pickle=False) as f,
        np.load(folder / "tape.npz", allow_pickle=False) as z,
    ):
        o = f["obs"].transpose(1, 0, 2)
        cmd = z["commands"][:, [0, 5], :8].transpose(1, 0, 2)
        own = np.stack([f["read_0"][:, 1], f["read_1"][:, 1]])
    x = nexttouch.observations(o, cmd)
    z = net(torch.from_numpy(((x - mu) / sd).clip(-6, 6)))[0]
    y = z[:, :, :3].sigmoid().numpy()
    motion = (z[:, :, 7:] - z[:, :, 3:7]).numpy() * nexttouch.SCALE
    delta = np.linalg.norm(0.5 * motion[:, :, :2] + 0.5 * motion[:, :, 2:], axis=2)
    # The model has already made all predictions before the labels are available here.
    ref = regains.clocks(r)
    if r["meta"]["carrier"] == 5:
        ref = np.where(ref >= 0, 5 - ref, ref)
    active, lost = intervals(ref, replyclock.clock(o.shape[1]))
    for side, step in zip(*np.where(active), strict=True):
        yield [
            int(5 * side == r["meta"]["carrier"]),
            own[side, step],
            *y[side, step],
            lost[side, step],
            delta[side, step],
            o[side, step, 82],
        ]


def stats(values):
    results = {}
    if values.ndim != 2 or values.shape[1] != 8 or not np.isfinite(values).all():
        raise ValueError("Invalid sample")
    for s, side in enumerate(["defender", "carrier"]):
        b = values[values[:, 0] == s]
        records = []
        for lo, hi in [(0, 1.01), (0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.01)]:
            x = b[(b[:, 3] >= lo) & (b[:, 3] < hi)]
            item = dict(low=lo, high=min(hi, 1), samples=len(x))
            if len(x):
                item.update(
                    predicted=float(x[:, 3].mean()),
                    observed=float(x[:, 5].mean()),
                    brier=float(np.mean((x[:, 3] - x[:, 5]) ** 2)),
                    correction=float(x[:, 6].mean()),
                )
            records.append(item)
        if sum(t["samples"] for t in records[1:]) != records[0]["samples"]:
            raise ValueError("Wrong bins")
        results[side] = records
    return results


def audit(root, records, model, tag):
    if tag not in recount.EXCHANGE:
        raise ValueError("Unknown player")
    rows = json.loads((records / (tag + "All.json")).read_bytes())["byStart"]
    recount.check_set(rows, tag)
    if any(z["meta"]["players"] != recount.EXCHANGE[tag] for z in rows.values()):
        raise ValueError("Wrong pair")
    cue = nexttouch.load(model)
    all_rows = np.array(
        [v for key, r in sorted(rows.items()) for v in examples(cue, root / tag / key, r)]
    )
    return stats(all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "records", "model", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--tag", default="exchangeQ")
    a = p.parse_args()
    torch.set_num_threads(1)
    data = audit(a.root, a.records, a.model, a.tag)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    for side, rows in data.items():
        for row in rows:
            print(side, *row.values())
