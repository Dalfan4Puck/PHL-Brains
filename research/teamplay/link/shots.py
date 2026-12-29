"""Regenerate all Link swing clips directly from verified 100 Hz tapes."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from examples.drive.duels import clip
from phl_brains.ctu import tracking

from . import records


def packet(folder=records.DEFAULT, *, fetch=False):
    hits = []
    attempts = []
    measured = []
    for j, leg, tape in records.shifts("duel", folder, fetch=fetch, audit=True):
        slot = 5 * ((j - 1) % 2)
        attempts.extend((j, e["tick"]) for e in leg["events"] if e["event"] == "shot" and e["actor"] == slot)
        for k in records.SWINGS.get(j, []):
            item = clip(j, leg, tape, k)
            shot = item["shot"]
            if shot:
                measured.append((j, shot["tick"]))
                if shot["result"] == "goal":
                    # A frame impact high in the mouth and a vertical velocity reversal.
                    raw = tape["ticks"]
                    a = shot["tick"]
                    end = shot["end"]
                    t = np.arange(a + 1, end)
                    change = (
                        (raw[t, 619] > 1)
                        & (raw[t, 5] > 1.4)
                        & (abs(raw[t, 4]) < tracking.HALF - 0.25)
                        & (raw[t - 1, 8] > 0)
                        & (raw[t, 8] < 0)
                    )
                    impacts = t[change]
                    if len(impacts) != 1:
                        raise ValueError("Different crossbar sequence")
                    item["bar"] = int(impacts[0])
            hits.append(item)
    if measured != attempts or len(measured) != 10 or len(hits) != 15:
        raise ValueError("Every shot should map to exactly one swing")
    hits.sort(key=lambda h: "bar" not in h)
    return dict(clips=hits, half=tracking.HALF, net=tracking.NET, height=tracking.HEIGHT)


def render(folder=records.DEFAULT, *, fetch=False):
    body = json.dumps(packet(folder, fetch=fetch), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return ("window.LINK_GAMES=" + body + ";\n").encode("ascii")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--folder", type=Path, default=records.DEFAULT)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    result = render(args.folder, fetch=args.fetch)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        f.write(result)


if __name__ == "__main__":
    main()
