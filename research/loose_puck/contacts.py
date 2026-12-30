"""Second check, CTU only. Ask whether the engine actually recorded a blade hit.

Uses the same contact threshold as phl_brains.ctu.score. Never substitute these
for the 30 Hz cross-source estimates. Real replays do not have this signal.
"""
from collections import Counter
from types import SimpleNamespace

import numpy as np
from phl_brains.ctu import score
from phl_brains.ctu.protocol import timing


def hits(tape):
    """Use the game's tick deltas. Raw counters reset once per decision."""
    t, f, b = tape["ticks"], tape["f"], tape["b"]
    states = [SimpleNamespace(b=seat, f=state) for seat, state in zip(b, f, strict=True)]
    seats, events = score.samples(states, t)
    frames = np.cumsum([timing(i) for i in range(len(b) - 1)]) - 1
    touch = (events[..., 0] > .5) & (events[..., 1] > .001)
    native = score.custody(t[:, 4:10], seats, events)
    return frames, touch, events, native


def add(rows, tape):
    frames, touch, events, native = hits(tape)
    for r in rows:
        t, i = r["frame"], r["slot"]
        start, end = frames[t], frames[t] + 51
        dt = np.flatnonzero(touch[start:end, i])
        # Keep the first impulse only. A cluster on one face must not count as ten pickups.
        k = int(start + dt[0]) if len(dt) else None
        face = ""
        if k is not None:
            back, fore = events[k, i, 4:6] > 0
            face = "unclear" if back == fore else "back" if back else "fore"
        r.update(hit=int(k - start) if k is not None else None,
                 lead=bool(touch[start - 10:start, i].any()), face=face,
                 native_ticks=int((native[start:end] == i).sum()),
                 body_hit=bool((events[start:end, i, 6] > 0).any()),
                 rail=bool((events[start:end, i, 2] > 0).any()))


def describe(rows):
    counts = Counter()
    for r in rows:
        if "hit" not in r:
            continue
        hit, won = r["hit"] is not None, r["control"] is not None
        counts["checked"] += 1
        counts["hits"] += int(hit)
        counts["hitAndControl"] += int(hit and won)
        counts["physics10"] += int(r["native_ticks"] >= 10)
        counts["priorOnly"] += int(not hit and r["lead"])
        counts["bodyHit"] += int(r["body_hit"])
        counts["boardHit"] += int(r["rail"])
        if hit:
            counts[r["face"]] += 1
    return dict(counts)
