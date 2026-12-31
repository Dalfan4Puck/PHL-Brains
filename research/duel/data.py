"""Build a training set from paired CTU drills. Label current custody on the preceding 100 Hz sample."""

from pathlib import Path
import argparse
import numpy as np
from phl_brains.ctu.protocol import timing

# Only self, puck, boards, goals and nearest opponent. Work in the skater's local frame.
SELECT = np.r_[2:43, 80:92]
N = 90
CLOCK = np.cumsum([0] + [timing(k) for k in range(N)])


def collate(d):
    obs = d["obs"]
    starts = d["cuts"]
    raw = d["tcuts"]
    row = d["coord"]
    if (
        len(row) % 2
        or not np.array_equal(row[::2, :2], row[1::2, :2])
        or not np.all(row[::2, 2] == 0)
        or not np.all(row[1::2, 2] == 5)
    ):
        raise ValueError("Expect adjacent red and blue skater rows")
    if not np.isin(row[:, 0], range(1, 41)).all():
        raise ValueError("Training games only")
    lens = np.diff(starts)
    ends = np.diff(raw)
    if (
        (lens > N).any()
        or (lens < 1).any()
        or (lens[::2] != lens[1::2]).any()
        or not np.array_equal(CLOCK[lens], ends)
    ):
        raise ValueError("Invalid clock")
    j = np.arange(N)
    valid = j[None] < lens[:, None]
    past = starts[:-1, None] + np.minimum(j, lens[:, None] - 1)
    raw_at = raw[:-1, None] + np.minimum(CLOCK[:N], ends[:, None])
    take = np.maximum(raw_at - 1, raw[:-1, None])
    tick = d["trace"][take].astype(bool)
    # Decision zero has no observed contact on this shift. Leave ownership unknown in the loss there.
    tick[:, 0] = False
    pulse = d["trace"][:, 1].astype(int)
    c = np.r_[0, pulse.cumsum()]
    signals = []
    for lo, hi in [(-30, 0), (-8, 0), (0, 15), (0, 42)]:
        a = np.clip(raw_at + lo, raw[:-1, None], raw[1:, None])
        b = np.clip(raw_at + hi, raw[:-1, None], raw[1:, None])
        signals.append(c[b] > c[a])
    own = tick[:, :, 0]
    opp = own[np.arange(len(lens)) ^ 1]
    if (own & opp).any():
        raise ValueError("Both skaters cannot own the puck")
    label = own.astype("i1") + 2 * opp.astype("i1")
    return dict(
        view=obs[past][:, :, SELECT],
        controls=d["ctrl"][past][:, :, 1:3],
        owner=label,
        valid=valid,
        touch=np.stack(signals, -1),
        row=row,
    )


def expand(x):
    a = np.zeros((*x.shape[:-1], 92), "f")
    a[..., SELECT] = x
    return a


def prepare(folders, dest):
    batches = []
    for root in folders:
        files = sorted(root.glob("ice-*/link-*.npz"))
        if not files:
            raise ValueError(f"No pairs in {root.name}")
        for p in files:
            with np.load(p, allow_pickle=False) as z:
                batches.append(collate(dict(z)))
        print(root.name, len(batches), sum(len(q["owner"]) for q in batches), flush=True)
    q = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    keep = q["row"][:, 0] % 8 != 0
    for tag, ix in (("fit", keep), ("held", ~keep)):
        use = q["valid"][ix]
        print(tag, int(use.sum()), np.bincount(q["owner"][ix][use]), flush=True)
    if not np.isfinite(q["view"]).all():
        raise ValueError("Nonfinite observations")
    with dest.open("xb") as f:
        np.savez(f, **q)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("dest", type=Path)
    a.add_argument("sets", type=Path, nargs="+")
    args = a.parse_args()
    prepare(args.sets, args.dest)
