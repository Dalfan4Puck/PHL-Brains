"""Recount crossovers from a tape using Calibrated Ghosts' five sensitivity tests.

Protocol and caveats from Uriel, frozen before the first comparison:
https://gist.github.com/CalibratedGhosts/48e40fb89b8f1a5d0a0b0e23d59b6d82/26bf589c8c89bcfdea161ea7104c351e9fbd49b4
"""

from collections import Counter
from types import SimpleNamespace
import numpy as np
from phl_brains.ctu import geometry, score

PROBES = ("singleFace", "followUp", "onIce", "fixedAxis", "sameWay", "combined")


def crossings(held, fore, back, center, puck, tip, right):
    """Emit the first qualifying contact pair per probe per continuous run.

    All arguments share the 100 Hz grid. Positions are world XZ. fore and back
    already include custody, blade contact and the original impulse threshold.
    """
    lateral = np.sum((puck - center) * right, axis=1)
    blade = np.sum((tip - center) * right, axis=1)
    for a, b in np.flatnonzero(np.diff(np.r_[0, held, 0])).reshape(-1, 2):
        if b - a < 25:
            continue
        witnesses = {}
        for i in np.flatnonzero((fore | back)[a:b]) + a:
            span = slice(i + 10, min(i + 90, b - 7))
            opposite = (fore[i] & back[span]) | (back[i] & fore[span])
            valid = (
                opposite
                & (np.abs(lateral[span] - lateral[i]) >= 0.58)
                & (np.abs(blade[span] - blade[i]) >= 0.58)
            )
            for j in np.flatnonzero(valid) + i + 10:
                pair = (int(i), int(j))
                witnesses.setdefault("original", pair)
                v = slice(max(a, i - 12), i - 1) if i >= a + 2 else slice(0, 0)
                w = slice(j + 2, min(b, j + 13))
                supported = (fore[i] and back[j] and fore[v].any() and back[w].any()) or (
                    back[i] and fore[j] and back[v].any() and fore[w].any()
                )

                def moved(x):
                    return abs(((x[j] - center[j]) - (x[i] - center[i])) @ right[i]) >= 0.58

                checks = (
                    (fore[i] != back[i]) and (fore[j] != back[j]),
                    supported,
                    np.linalg.norm(puck[j] - puck[i]) >= 0.58,
                    moved(puck) and moved(tip),
                    (lateral[j] - lateral[i]) * (blade[j] - blade[i]) > 0,
                )
                for name, ok in zip(PROBES, (*checks, all(checks)), strict=True):
                    if ok:
                        witnesses.setdefault(name, pair)
                if "combined" in witnesses:
                    break
            if "combined" in witnesses:
                break
        if witnesses:
            yield dict(run=(int(a), int(b)), **witnesses)


def read(tape, slot):
    ticks = tape["ticks"]
    frames = [SimpleNamespace(b=b, f=f) for b, f in zip(tape["b"], tape["f"], strict=True)]
    states, h = score.samples(frames, ticks)
    held = score.custody(ticks[:, 4:10], states, h) == slot
    v = h[:, slot]
    hit = held & (v[:, 0] > 0.5) & (v[:, 1] > 0.003)
    st = states[:, slot]
    right = geometry.body_axes(st)[0]
    tip = geometry.blade(st)[0]
    return list(
        crossings(
            held,
            hit & (v[:, 5] > 0),
            hit & (v[:, 4] > 0),
            st[:, [4, 6]],
            ticks[:, [4, 6]],
            tip[:, [0, 2]],
            right,
        )
    )


def tally(pairs):
    counts = Counter(k for p in pairs for k in p)
    return {name: counts[name] for name in ("original", *PROBES)}
