"""Find short human 5v5 comparisons for the public CTU openings.

Only the start and its history choose a window. Events, scores, shot labels and
future movement are read AFTER selection. Use the 62 B1692 training games.
"""

import csv
import gzip
import io
import json
from argparse import ArgumentParser
from collections import Counter
from itertools import groupby
from pathlib import Path

from phl_brains.challenge.archive import DEFAULT, blocks, catalog
from phl_brains.ctu import hockey, reference

ROOT = Path(__file__).resolve().parent
BUILD = "B1692"
LIMIT = 30 * 30
PAST = 33
ROLES = (1, 1, 2, 2, 3) * 2
PUBLIC = ("development", "public test")
STARTS = (tuple(f"D{i:02d}" for i in range(1, 7)), tuple(f"T{i:02d}" for i in range(1, 19)))
FEATURES = {
    "lateral": 7,
    "depth": 12,
    "rail": 4,
    "blade": 0.8,
    "opponent": 4,
    "stick": 4,
    "pace": 4,
    "attackSpeed": 6,
    "puckPace": 5,
    "puckAttack": 7,
    "puckHeight": 0.35,
}


def geometry(p, b):
    """State at one or more instants, oriented by the skater nearest the puck."""
    import numpy as np

    from phl_brains.ctu.geometry import board, length

    n = len(p)
    t = np.arange(n)
    gap = length(b[:, :, 7:10] - p[:, None, :3])
    gap[:, (4, 9)] = np.inf
    j = gap.argmin(1)
    me = b[t, j]
    other = j[:, None] // 5 != np.arange(10)[None, :] // 5
    other[:, (4, 9)] = False
    distance = length(b[:, :, :2] - me[:, None, :2])
    sign = np.where(j < 5, 1, -1)
    near = gap[t, j]
    possession = (near < 0.88) & (length(me[:, 2:4] - p[:, [3, 5]]) < 8) & (p[:, 1] < 0.5)
    category = np.where(possession, 0, np.where(near >= 1.9, 2, 1))
    state = np.column_stack(
        [
            abs(p[:, 0]),
            sign * p[:, 2],
            board(p[:, [0, 2]])[0],
            np.minimum(near, 7),
            np.minimum(np.where(other, distance, np.inf).min(1), 14),
            np.minimum(np.where(other, gap, np.inf).min(1), 14),
            length(me[:, 2:4]),
            sign * me[:, 3],
            length(p[:, [3, 5]]),
            sign * p[:, 5],
            p[:, 1],
        ]
    )
    # Quantize each scaled feature to 0.001 for stable comparisons.
    features = np.rint(state / np.asarray(list(FEATURES.values())) * 1000).astype("i8")
    return features, category


def templates():
    import numpy as np

    from phl_brains.ctu.geometry import blade
    from phl_brains.ctu.openings import schedule

    deck = schedule(STARTS[0] + STARTS[1])
    p = np.stack([o.f[-1, 4:10] for o in deck])
    b = np.stack([o.b[-1] for o in deck])
    obs = np.zeros((len(deck), 10, 20), "f")
    obs[:, :, :2] = b[:, :, [4, 6]]
    obs[:, :, 2:4] = b[:, :, [11, 13]]
    obs[:, :, 7:10] = blade(b)[0]
    return geometry(np.rint(p * 1000) / 1000, np.rint(obs * 1000) / 1000)


def candidates(intervals):
    import numpy as np

    windows = []
    for k, (p, b) in enumerate(intervals):
        # Allow the source shift to end early, even immediately after the start.
        # Requiring 30 more seconds would filter out many real scoring chances.
        t = np.arange(PAST, len(p) - 1, 3)
        if not len(t):
            continue
        falls = (b[:, :, 19] > 0.5).any(1)
        last = np.maximum.accumulate(np.where(falls, np.arange(len(p)), -1))
        keep = (
            (last[t] < t - PAST)
            & (p[t, 1] < 0.65)
            & (abs(p[t, 2]) < 44.9)
            & (np.hypot(p[t, 3], p[t, 5]) < 21)
        )
        t = t[keep]
        if not len(t):
            continue
        features, category = geometry(p[t], b[t])
        windows.append((features, category, np.full(len(t), k), t))
    if not windows:
        raise ValueError("No eligible full-strength human starts.")
    return tuple(np.concatenate(items) for items in zip(*windows, strict=True))


def choose(pool, goals, ids):
    """Select without overlap within one game and one schedule, independent of outcomes."""
    import numpy as np

    features, category, segment, frame = pool
    desired, classes = goals
    allowed = np.ones(len(segment), bool)
    result = {}
    for name, point, kind in zip(ids, desired, classes, strict=True):
        # Choose a comparable puck state first, then nearest scaled opening.
        # There is no relaxation or silent fallback to a different category.
        options = np.flatnonzero(allowed & (category == kind))
        if not len(options):
            raise ValueError("No independent human window for " + name)
        dist = ((features[options] - point) ** 2).sum(1)
        order = int(dist.argmin())
        j = options[order]
        s, f = int(segment[j]), int(frame[j])
        allowed &= (segment != s) | (abs(frame - f) >= LIMIT)
        result[name] = (s, f, int(dist[order]))
    return result


def measurements(source, ids, matched):
    from phl_brains.ctu.tracking import track

    for name in ids:
        seg, frame, dist = matched[name]
        p, b = source[seg]
        window = slice(frame + 1, frame + LIMIT + 1)
        seen = track(p[window], b[window], ROLES, details=True)
        counts = Counter()
        for side in (0, 1):
            counts.update(hockey.totals(seen, side))
        yield dict(start=name, interval=seg, frame=frame, distance2=dist, **counts), seen["events"]


def games():
    return {
        g["id"]: p["pack"]
        for p in catalog()["packs"]
        if p["split"] == "train"
        for g in p["games"]
        if "B" + g["build"] == BUILD
    }


def coordinates(source, row):
    import numpy as np

    p, b = source[row["interval"]]
    a = row["frame"]
    # Initial position is frame 0, then the measured 30 Hz samples.
    window = slice(a, a + LIMIT + 1)
    players = b[window][:, :, [0, 1, 7, 9]].reshape(len(p[window]), 40)
    return np.rint(np.column_stack([p[window, :3], players]) * 100).astype(int).tolist()


def arrays(segment):
    """Convert only the scaled physical fields. The last player fields are flags and event counts."""
    import numpy as np

    puck = np.asarray([p[0] for p in segment], "f") / 1000
    players = np.asarray([p[1:] for p in segment], "f")
    players[:, :, :16] /= 1000
    return puck, players


def generate(directory):
    bank = games()
    lines = []
    examples = {}
    target, classes = templates()
    for number in sorted(set(bank.values())):
        stream = groupby(blocks(number, directory), key=lambda block: block.game)
        for key, group in stream:
            if key not in bank:
                continue
            source = [arrays(s) for s in reference.intervals(group)]
            pool = candidates(source)
            for stage, ids, span in zip(PUBLIC, STARTS, (slice(None, 6), slice(6, None)), strict=True):
                matches = choose(pool, (target[span], classes[span]), ids)
                for row, events in measurements(source, ids, matches):
                    item = dict(game=key, stage=stage, **row)
                    lines.append(item)
                    i = row["start"]
                    if i not in examples or row["distance2"] < examples[i]["distance2"]:
                        examples[i] = dict(item, events=events, track=coordinates(source, row))
            print(key, "·", len(lines), "windows", flush=True)
    return lines, examples


def summarize(rows):
    """Each game contributes one pooled team rate for each measured set."""
    pool = games()
    keys = {i: stage for stage, ids in zip(PUBLIC, STARTS, strict=True) for i in ids}
    observed = set()
    intervals = {}
    totals = {stage: {game: Counter() for game in pool} for stage in PUBLIC}
    counts = {stage: Counter() for stage in PUBLIC}
    for row in rows:
        game, stage, start = row["game"], row["stage"], row["start"]
        key = (game, start)
        if game not in pool or stage != keys.get(start) or key in observed:
            raise ValueError("Unexpected or duplicate human window.")
        observed.add(key)
        a = int(row["frame"])
        n = int(row["frames"])
        seg = int(row["interval"])
        prior = intervals.setdefault((game, stage, seg), [])
        if a < PAST or seg < 0 or n % 2 or not 0 < n <= 2 * LIMIT or any(abs(a - f) < LIMIT for f in prior):
            raise ValueError("Invalid or overlapping human windows.")
        prior.append(a)
        values = {
            k: int(v)
            for k, v in row.items()
            if k not in {"game", "stage", "start", "interval", "frame", "distance2"}
        }
        if (
            min(values.values()) < 0
            or values["unresolved"] > values["loose"]
            or values["possession"] * 2 + values["loose"] != n
            or not values["corners"] <= values["placed"] <= values["targets"] <= values["attempts"]
            or values["kept"] > values["moves"]
        ):
            raise ValueError("Impossible human measurements.")
        totals[stage][game].update(values)
        counts[stage]["windows"] += 1
        counts[stage]["short"] += int(n < 2 * LIMIT)
    if len(observed) != len(keys) * len(pool):
        raise ValueError("Missing human window.")
    result = {}
    for stage, by_game in totals.items():
        # Counters already pool two teams. reference.reference divides frame
        # exposure by two and takes quantiles over independent source games.
        r = reference.reference([dict(build=BUILD, teams=[values]) for values in by_game.values()], BUILD)
        result[stage] = dict(r, build=BUILD, **counts[stage])
    return result


def save(rows, films):
    summarize(rows)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    output = json.dumps(films, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return stream.getvalue().encode(), output


def read(root=ROOT):
    with (root / "windows.csv").open(encoding="utf8", newline="") as src:
        rows = list(csv.DictReader(src, strict=True))
    result = summarize(rows)
    with gzip.open(root / "human-film.json.gz", "rb") as f:
        payload = f.read(12_000_001)
    if len(payload) > 12_000_000:
        raise ValueError("Oversized human film")
    films = json.loads(payload)
    if set(films) != set(STARTS[0] + STARTS[1]):
        raise ValueError("Missing human film.")
    for key, movie in films.items():
        closest = min((row for row in rows if row["start"] == key), key=lambda r: int(r["distance2"]))
        if any(str(movie[k]) != v for k, v in closest.items()):
            raise ValueError("Window metadata differs from the closest human opening.")
        n = int(closest["frames"]) // 2
        if len(movie["track"]) != n + 1 or any(
            len(frame) != 43 or any(type(x) is not int or abs(x) > 15000 for x in frame)
            for frame in movie["track"]
        ):
            raise ValueError("Invalid human replay.")
        for e in movie["events"]:
            if (
                e["kind"] not in ("pass", "handle", "shot")
                or not 0 <= e["frame"] < n
                or e["actor"] not in (0, 1, 2, 3, 5, 6, 7, 8)
            ):
                raise ValueError("Invalid human event.")
    return result, films


def materialize(rows, films, out):
    data, movies = save(rows, films)
    if out is None:
        if (ROOT / "windows.csv").read_bytes() != data or gzip.decompress(
            (ROOT / "human-film.json.gz").read_bytes()
        ) != movies:
            raise ValueError("The derived human windows differ from the published sample.")
        print("All windows and replay positions match the published sample.")
        return
    out.mkdir(parents=True, exist_ok=False)
    (out / "windows.csv").write_bytes(data)
    with (out / "human-film.json.gz").open("xb") as dst:
        with gzip.GzipFile(filename="", mode="wb", fileobj=dst, mtime=0) as f:
            f.write(movies)
    read(out)
    print("Wrote", out)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, help="New folder. Omit to check against the published files.")
    args = p.parse_args()
    materialize(*generate(args.dir), args.out)


if __name__ == "__main__":
    main()
