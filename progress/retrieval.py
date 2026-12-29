"""Inspect 1v1 control and missed pickups from auditable CTU S5 tapes.

Usage: python -m progress.retrieval local/base local/trial
Requires NumPy and official completed runs with --tapes. No game installation.
"""

from argparse import ArgumentParser
from itertools import groupby
from pathlib import Path

from phl_brains.ctu import compare, series


def stretches(mask, minimum):
    for flag, values in groupby(range(len(mask)), key=mask.__getitem__):
        if flag:
            start = next(values)
            length = 1 + sum(1 for _ in values)
            if length >= minimum:
                yield start, length


def waits(puck, distance, blade_gap):
    """A shared clock for very slow pucks with a skater close and both blades absent."""
    from phl_brains.ctu.geometry import length

    stalled = (length(puck[:, 3:]) < 1.0) & (puck[:, 1] < 0.4)
    return list(stretches(stalled & (distance.min(1) < 5) & (blade_gap.min(1) > 0.88), 30))


def entries(distance, speed, height, blade_gap, side):
    """Count a new, low, open approach after six full samples outside a 3 m radius."""
    high = distance[:, side] >= 3
    for j in range(6, len(high)):
        if high[j] or not high[j - 6 : j].all():
            continue
        if height[j] < 0.4 and speed[j] < 8 and blade_gap[j].min() > 0.88:
            yield j


def first_control(tick, side, contacts, owner):
    """Require enough tape for a complete 1.25 s race and 0.50 s retention test."""
    import numpy as np

    if tick + 175 > len(owner):
        return "short"
    touches = contacts[tick : tick + 125]
    at = np.flatnonzero(touches.any(1))
    if not len(at):
        return "miss"
    k = int(at[0])
    if not touches[k, side] or touches[k].sum() != 1:
        return "lost"
    begin = tick + k
    held = owner[begin : begin + 50] == side
    return "kept" if next(stretches(held, 20), None) else "touch"


def shift(tape, side):
    """30 Hz opportunities. 100 Hz blade impulses and control after the first touch."""
    from phl_brains.ctu import score
    from phl_brains.ctu.geometry import blade, flat, length
    from phl_brains.ctu.protocol import Frame

    from .pairs import starts_at

    puck = tape["f"][1:, 4:10]
    body = tape["b"][1:, [0, 5]]
    dist = length(flat(puck[:, None, :3] - body[:, :, 4:7]))
    gap = length(puck[:, None, :3] - blade(body)[0])
    speed = length(puck[:, 3:])
    windows = waits(puck, dist, gap)
    frames = [Frame(*x) for x in zip(*(tape[k] for k in ("f", "spin", "b", "extra")), strict=True)]
    raw = tape["ticks"]
    b, h = score.samples(frames, raw)
    taps = (h[..., 0] > 0) & (h[..., 1] > 0.003)
    owner = score.custody(raw[:, 4:10], b, h)
    races = []
    for frame in entries(dist, speed, puck[:, 1], gap, side):
        tick = starts_at(frame + 1)
        # At the threshold the puck has already travelled through this sample.
        # Drop cases with another blade or goalie in control in the preceding 0.20 s.
        if (owner[tick - 20 : tick] >= 0).any() or taps[tick - 20 : tick].any():
            continue
        races.append((frame + 1, first_control(tick, side * 5, taps, owner)))
    return [(start + 1, count) for start, count in windows], races


def report(path, details=False):
    from collections import Counter

    import numpy as np

    directory = Path(path)
    doc = compare.read(directory)
    spec = doc["spec"]
    if not directory.is_dir() or not spec["tapes"] or spec["mode"] not in ("1v1", "1v1-g"):
        raise ValueError("Supply a 1v1 or 1v1-g directory with the original --tapes receipts")
    results = Counter()
    lines = []
    for j, leg in enumerate(doc["legs"]):
        proof = series.load_receipt(directory, spec, j)
        if proof["result"] != leg:
            raise ValueError("The receipt changed")
        p = directory / proof["directory"] / "tape.npz"
        series.audit_tape(p, leg)
        with np.load(p, allow_pickle=False) as archive:
            windows, races = shift(dict(archive), j % 2)
        wait = sum(n for _, n in windows)
        results["wait"] += wait
        results["count"] += len(windows)
        results.update(k for _, k in races)
        if details:
            stamp = f"{leg['start']} {'blue' if j % 2 else 'red'}"
            marks = ", ".join(f"{i / 30:.2f}s for {n / 30:.2f}s" for i, n in windows) or "—"
            plays = ", ".join(f"{i / 30:.2f}s {k}" for i, k in races) or "—"
            lines.append(f"| {stamp} | {marks} | {plays} |")
    s = doc["summary"]
    f = s["forwards"][0]
    time = sum(l["physics"]["ticks"] for l in doc["legs"]) / 100
    ice = sum(l["frames"] for l in doc["legs"]) / 30
    count = sum(results[k] for k in ("kept", "touch", "miss", "lost"))
    row = [
        spec["brains"][0][:10],
        f"{time:.2f}",
        f"{results['wait'] / 30:.2f}",
        f"{2 * results['wait'] / ice:.2f}",
        str(count),
        str(results["short"]),
        str(results["kept"] + results["touch"]),
        str(results["kept"]),
        f"{0.6 * f['controlTicks'] / time:.2f}",
        f"{0.6 * f['movingTicks'] / time:.2f}",
    ]
    return "| " + " | ".join(row) + " |", lines


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("challenger", type=Path, nargs="?")
    parser.add_argument(
        "--details", action="store_true", help="Include clip times and outcome of every approach"
    )
    a = parser.parse_args()
    try:
        paths = [a.original]
        if a.challenger is not None:
            compare.compare(a.original, a.challenger)
            paths.append(a.challenger)
        reports = [report(p, a.details) for p in paths]
    except (ValueError, KeyError, OSError, EOFError, TypeError, ImportError) as e:
        parser.error(str(e))
    print(
        "| Forward | Played s | Waiting s | Wait s/min | Races | Short | First | Kept | Control s/min | Moving s/min |"
    )
    print("|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for row, _ in reports:
        print(row)
    print(
        "\nBoth players share the wait clock. Races exclude short observations. First requires the first blade impulse. Kept requires 0.20 s of continuous control in the next 0.50 s. Moving means at least 4 m/s."
    )
    if a.details:
        for row, lines in reports:
            print(f"\n### {row.split('|')[1].strip()}\n")
            print("| Shift | Slow puck | Approaches |\n|:--|:--|:--|")
            print("\n".join(lines))


if __name__ == "__main__":
    main()
