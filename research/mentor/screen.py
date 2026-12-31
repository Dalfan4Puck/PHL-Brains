"""Recount a training comparison against Link. Shard resets make this a screen only."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import numpy as np


def record(root, name, version):
    with np.load(root / "pool.npz", allow_pickle=False) as f:
        wanted = {
            (g, t): s for g, t, s in zip(f["game"], f["tick"], f["focus"], strict=True) if g % 8 == 0
        }
    seen = set()
    count = Counter()
    for file in sorted(name.glob(f"ice-{version}-*/link-*.npz")):
        with np.load(file, allow_pickle=False) as f:
            raw = f["trace"]
            cut = f["tcuts"]
            actors = f["coord"]
            for i, (g, t, slot) in enumerate(actors):
                key = (g, t)
                if wanted.get(key) != slot:
                    continue
                if key in seen or tuple(actors[i ^ 1]) != (g, t, 5 - slot):
                    raise ValueError("Duplicate or unpaired rows")
                seen.add(key)
                a, b = cut[i : i + 2]
                u, v = cut[i ^ 1 : (i ^ 1) + 2]
                held, tap, fast, back, fore = raw[a:b].T
                hits = np.flatnonzero(held & tap)
                duration = np.argmax(np.r_[~held[hits[0] :], True]) if len(hits) else 0
                count.update(
                    shifts=1,
                    hit=int(len(hits) > 0),
                    hold=int(duration >= 50),
                    control=int(held.sum()),
                    moving=int((held & fast).sum()),
                    other=int(raw[u:v, 0].sum()),
                    back=int((held & back).sum()),
                    fore=int((held & fore).sum()),
                )
    if seen != set(wanted):
        raise ValueError("Incomplete drill")
    return dict(count)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("pool", type=Path)
    p.add_argument("clips", type=Path)
    p.add_argument("version", type=int)
    a = p.parse_args()
    print(record(a.pool, a.clips, a.version))
