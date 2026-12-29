"""Find the bottleneck before a shot on D01–04 recordings, with NumPy alone."""

import argparse
from pathlib import Path
from examples import rink
from examples.release import moving
from phl_brains.ctu.skater import LAG, view
from .player import PLANS, aperture, window

SERIES = (
    "gather-1v1",
    "advance-gather",
    "patient-gather",
    "tempo-gather",
    "cradle-gather",
    "team-2v2-g",
    "lines-rush",
    "cradle-lines",
    "s5-dev",
    "lines-full",
    "cradle-full",
)


def intervals(frames):
    """Group qualifying decisions up to three indices apart. Never cross shifts."""
    visit = []
    for frame in frames:
        if visit and frame <= visit[-1]:
            raise ValueError("Expected distinct decisions in order")
        if visit and frame - visit[-1] > 3:
            yield visit
            visit = []
        visit.append(frame)
    if visit:
        yield visit


def summary(raw, visible):
    raw_groups = list(intervals(raw))
    filtered = list(intervals(visible))
    seen = set(visible)
    if not seen.issubset(raw):
        raise ValueError("Every visible pose should be a raw pose")
    return dict(
        raw_frames=len(raw),
        visible_frames=len(visible),
        raw_visits=len(raw_groups),
        visits_with_view=sum(not seen.isdisjoint(span) for span in raw_groups),
        visible_visits=len(filtered),
    )


def inspect(name, folder, fetch=False):
    """No neural inference. Each series supplies the original skater, stick and puck."""
    for j, leg, tape in rink.readings(name, folder, fetch=fetch):
        if leg["check"]:
            continue
        slot = 5 * ((j - 1) % 2)
        b = tape["b"]
        raw = {"Film": [], "Pulse": []}
        visible = {k: [] for k in raw}
        same = []
        for i, row in enumerate(tape["commands"]):
            x = view(b[i], b[max(0, i - LAG)], tape["f"][i, 4:10], leg["roles"], slot, row[slot], i, 900)
            for kind, allowed in (("Film", moving.offer(x)), ("Pulse", window(x, PLANS["quick"]))):
                if not allowed:
                    continue
                raw[kind].append(i)
                if aperture(x) >= 5:
                    visible[kind].append(i)
                    if kind == "Pulse" and x["goal.distance"] <= 21.5:
                        same.append(i)
        for kind in raw:
            yield dict(
                model=kind,
                series=name,
                shift=j,
                start=leg["start"],
                side=leg["candidate"],
                decisions=len(tape["commands"]),
                **summary(raw[kind], visible[kind]),
                visible_to_21_5=len(list(intervals(same if kind == "Pulse" else visible[kind]))),
            )


def totals(rows, model):
    kept = [d for d in rows if d["model"] == model]
    keys = ["decisions", *summary([], []), "visible_to_21_5"]
    return {k: sum(d[k] for d in kept) for k in keys}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tape", choices=tuple(rink.MATCHES) + ("all",), default="cradle-gather")
    p.add_argument("--folder", type=Path, default=rink.DEFAULT)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    all_rows = []
    for name in SERIES if args.tape == "all" else (args.tape,):
        rows = list(inspect(name, args.folder, args.fetch))
        all_rows.extend(rows)
        for kind in ("Film", "Pulse"):
            print(name, kind, totals(rows, kind), flush=True)
    if args.tape == "all":
        for kind in ("Film", "Pulse"):
            print("All", kind, totals(all_rows, kind))


if __name__ == "__main__":
    main()
