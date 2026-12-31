"""Label how the first qualifying recovery arose. A late pickup can follow a spill
or a previous poke. Neither tells us that the challenger caused the first loss.
"""

import argparse
import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np
from .review import leg


def provenance(event, touch):
    first = np.flatnonzero(touch)
    when = int(first[0]) if len(first) else None
    loss = event["priorLoss"]
    start = event["long"]
    origin = event["origin"]
    if start is not None and (when is None or when > start):
        raise ValueError("Control before a stick contact")
    return dict(
        firstHit=when,
        loss=loss,
        firstHold=start,
        reason=origin,
        lossBeforeFirstHit=int(loss is not None and when is not None and loss < when),
        delayedBeforeFirstHit=int(origin == "delayed" and loss < when),
        stripOnFirstHit=int(origin == "takeaway" and loss == when),
    )


def collect(source, book=None):
    # Physical contact flags and impact strength for the skater. Use the
    # normal protocol reader so the contact and turn clocks stay distinct.
    from phl_brains.ctu import score
    from types import SimpleNamespace

    out = []
    if book is None:
        book = {p.parent.name: leg(p.parent, detail=False) for p in sorted(source.glob("*/duel.json"))}
    for key, row in book.items():
        path = source / key
        if row["meta"] != json.loads((path / "duel.json").read_bytes()):
            raise ValueError("Mismatched tape")
        with np.load(path / "tape.npz", allow_pickle=False) as f:
            ticks = f["ticks"]
            _, h = score.samples(
                [SimpleNamespace(b=b, f=z) for b, z in zip(f["b"], f["f"], strict=True)], ticks
            )
        if len(h) != row["ticks"]:
            raise ValueError("Unexpected clock")
        for role, seat in (
            ("carrier", row["meta"]["carrier"]),
            ("defender", 5 - row["meta"]["carrier"]),
        ):
            events = row["events"][role]
            touch = (h[:, seat, 0] > 0.5) & (h[:, seat, 1] > 0.003)
            item = provenance(events, touch)
            out.append(
                dict(
                    key=key,
                    opening=row["meta"]["opening"],
                    role=role,
                    slot=seat,
                    **item,
                    control=row[role]["control"],
                    moves=row[role].get("moves", ""),
                )
            )
    if not out:
        raise ValueError("Missing shifts")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    results = collect(a.source, json.loads(a.report.read_bytes())["byStart"] if a.report else None)
    with a.dest.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    for role in ["carrier", "defender"]:
        rows = [r for r in results if r["role"] == role]
        print(
            role,
            len(rows),
            dict(Counter(r["reason"] for r in rows)),
            {k: sum(r[k] for r in rows) for k in ("delayedBeforeFirstHit", "stripOnFirstHit")},
        )
