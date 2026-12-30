"""Read the existing CTU recordings and the new unopposed lessons. No exam openings."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from phl_brains.ctu import score
from phl_brains.ctu.protocol import timing
from research.brain.see import compact
from research.teamplay.lessons import features
from .lessons import training_start
from .forward import state, SCALE


def before(x, t, n):
    s = np.r_[0.0, np.cumsum(x, dtype="f8")]
    return s[np.minimum(t + n, len(x))] - s[t]


def rows(tape, seats):
    b, f, t, cmd = (tape[k] for k in ("b", "f", "ticks", "commands"))
    n = len(cmd)
    edges = np.cumsum([0] + [timing(i) for i in range(n)])
    if len(t) != edges[-1] or len(b) != n + 1:
        raise ValueError("Inconsistent clock")
    post, h = score.samples([SimpleNamespace(b=a, f=y) for a, y in zip(b, f, strict=True)], t)
    owner = score.custody(t[:, 4:10], post, h)
    body, flags, hand = compact(b)
    for k in seats:
        m = np.zeros((n + 1, 20), "f")
        m[:, :13] = body[:, k]
        m[:, 16:20] = flags[:, k, :4]
        o = features(f[:, 4:10], m, hand[:, k], 1 if k == 0 else -1)
        o[:, 0] = np.arange(n + 1) / 30
        ok = (o[:-1, 17] < 5.5) & (o[:-1, 18] < 1.0) & (o[:-1, 9] == 0) & (edges[:-1] + 35 < len(t))
        ok[0] = False
        # Keep only the same 30 Hz actuator, never the separate house sub-tick path.
        override = tape["wrists"][:, k, 0] > 0
        ok &= np.add.reduceat(override.astype("i4"), edges[:-1]) == 0
        i = np.flatnonzero(ok)
        if not len(i):
            continue
        now = edges[i]
        hit = (h[:, k, 0] > 0.5) & (h[:, k, 1] > 0.003)
        x = state(o[i], o[i - 1, 13:15], cmd[i - 1, k, 5:8], cmd[i, k, :8])
        cnt = before(owner == k, now, 35)
        tap = before(hit, now, edges[i + 1] - now) > 0
        contact = before(hit, now, 12) > 0
        speed = o[i + 1, 22]
        target = np.column_stack(
            [tap, owner[edges[i + 1] - 1] == k, cnt / 35.0, contact & (cnt < 4), tap & (speed >= 14)]
        )
        delta = o[i + 1] - o[i]
        gap = np.column_stack(
            [
                delta[:, 24] * o[i, 10],
                delta[:, 25],
                delta[:, 15] * o[i, 10],
                delta[:, 16],
                speed - o[i, 22],
                o[i + 1, 26],
            ]
        )
        y = np.column_stack([target, (gap / SCALE).clip(-5, 5)]).astype("f")
        weight = 1.0 + 1.5 * contact + 1.8 * tap + 2.0 * (speed > 14) + 0.4 * o[i, 40]
        yield x, y, weight.astype("f")


def build(folder, lessons, out):
    from research.brain.corpus import series

    files = series()
    groups = []
    for name in (
        "flow-active",
        "flow-course",
        "flow-coach",
        "flow-finish",
        "flow-lanes",
        "flow-exit",
        "flow-smooth",
        "flow-snap",
        "drive-duels",
        "craft-inside-touch",
        "craft-short-touch",
    ):
        if name not in files:
            raise ValueError(name)
        # Closed with respect to G085-G089 and the D01/D02 development starts.
        for _, leg, tape, *_ in files[name][2](folder):
            if leg["start"] not in ("D03", "D04", "D05", "D06"):
                continue
            groups.extend((*r, leg["start"] == "D06") for r in rows(tape, (0, 5)))
        print(name, sum(len(x) for x, *_ in groups), flush=True)
    for file in sorted(lessons.glob("*/lesson.npz")):
        name = training_start(file.parent.name)
        with np.load(file.parent / "tape.npz", allow_pickle=False) as z:
            data = {k: z[k] for k in z}
        actors = (0,) if name.startswith("1v0-") else (0, 5)
        groups.extend((x, y, w * 2.5, False) for x, y, w in rows(data, actors))
    x, y, w, test = zip(*groups, strict=True)
    v = np.concatenate([np.full(len(q), i, bool) for q, i in zip(x, test, strict=True)])
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as f:
        np.savez(f, x=np.vstack(x), y=np.vstack(y), w=np.concatenate(w), check=v)
    print("fit and validation", int((~v).sum()), int(v.sum()))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("recordings", type=Path)
    p.add_argument("lessons", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.recordings, a.lessons, a.out)
