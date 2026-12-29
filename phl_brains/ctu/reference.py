"""Compute build-specific, full-strength hockey ranges from the public training split."""

import json
from collections import Counter
from itertools import groupby
from pathlib import Path
from statistics import median, quantiles

from phl_brains.challenge.archive import blocks, catalog

from . import hockey

SOURCE = "replays-2026-12-v1"
PATH = Path(__file__).with_name("humans.json")
PACKS = tuple(range(1, 13))


def intervals(stream):
    """Merge adjacent blocks, never across a lineup, offset, period or clock discontinuity."""
    key = None
    end = None
    frames = []
    for b in stream:
        identity = (b.game, b.shift, b.period, b.roster)
        if b.split != "train":
            raise ValueError("Only training games may define a target.")
        if key != identity or b.offset != end or not b.five_on_five:
            if frames:
                yield frames
            frames = []
        if b.five_on_five:
            frames.extend(b.packed)
        end = b.offset + len(b.packed)
        key = identity
    if frames:
        yield frames


def arrays(segment):
    """Convert only the scaled physical fields. The last player fields are flags and event counts."""
    import numpy as np

    puck = np.asarray([p[0] for p in segment], "f") / 1000
    players = np.asarray([p[1:] for p in segment], "f")
    players[:, :, :16] /= 1000
    return puck, players


def measure(directory, number):
    from .tracking import track

    if number not in PACKS:
        raise ValueError("Use a training pack from 1 to 12.")
    part = next(p for p in catalog()["packs"] if p["pack"] == number)
    source = groupby(blocks(number, directory), key=lambda b: b.game)
    for game, (name, group) in zip(part["games"], source, strict=True):
        totals = [Counter(), Counter()]
        n = 0
        for segment in intervals(group):
            puck, b = arrays(segment)
            track30 = track(puck, b, [1, 1, 2, 2, 3] * 2)
            for side in (0, 1):
                totals[side].update(hockey.totals(track30, side))
            n += 1
        if name != game["id"] or not n or any(t["frames"] != game["five_on_five"] for t in totals):
            raise ValueError("Game coverage differs from the public catalog.")
        yield dict(id=name, build="B" + game["build"], segments=n, teams=totals)


def reference(games, build):
    pool = Counter()
    rows = []
    for game in games:
        if game["build"] != build:
            continue
        # Each game has one value per metric. Combine both teams, including
        # the two team-minutes of exposure in every minute of hockey.
        merged = Counter()
        for counts in game["teams"]:
            merged.update(counts)
        pool.update(merged)
        rows.append(hockey.rates(merged))
    if not rows:
        return None
    names = {}
    for key in hockey.NAMES:
        usable = [r[key] for r in rows if r[key] is not None]
        if len(usable) < 2:
            continue
        q1, _, q3 = quantiles(usable, n=4, method="inclusive")
        names[key] = dict(
            n=len(usable), p25=round(q1, 6), median=round(median(usable), 6), p75=round(q3, 6)
        )
    return dict(games=len(rows), frames=pool["frames"] // 2, pooled=hockey.rates(pool), ranges=names)


def build(directory, packs=PACKS):
    games = []
    if not packs or not set(packs) <= set(PACKS) or len(packs) != len(set(packs)):
        raise ValueError("Select different training packs in 1 to 12.")
    for number in sorted(packs):
        games.extend(measure(directory, number))
        print(f"Verified pack {number:02d} · {len(games)} games measured", flush=True)
    return dict(
        source=SOURCE,
        version=hockey.VERSION,
        split="train",
        packs=sorted(packs),
        games=games,
        builds={k: reference(games, k) for k in sorted({g["build"] for g in games})},
    )


def saved():
    data = json.loads(PATH.read_bytes())
    if (
        data["version"] != hockey.VERSION
        or data["source"] != SOURCE
        or data["packs"] != list(PACKS)
        or data["split"] != "train"
        or len(data["games"]) != 120
    ):
        raise ValueError("Wrong human reference set.")
    return data


def run(directory, numbers, destination):
    if destination and destination.exists():
        raise ValueError("Use a new file for the reference.")
    data = build(directory, numbers or PACKS)
    if destination:
        with destination.open("x", encoding="utf8", newline="\n") as f:
            json.dump(data, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
            f.write("\n")
    for build_id, result in data["builds"].items():
        print(f"{build_id} · {result['games']} games · {result['frames']:,} full-strength samples")
        for k, row in result["ranges"].items():
            print(f"{hockey.NAMES[k]:38s} {hockey.show(k, row['median'])}")
    if not destination and data["packs"] == list(PACKS):
        if data != saved():
            raise ValueError("The derived human ranges differ from the shipped values.")
        print("Identical to the shipped training reference.")
