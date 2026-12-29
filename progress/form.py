"""Inspect controlled carries and releases at a shared 30 Hz, using recorded poses.

Only input is a local CTU match with tapes, or the anonymous public training
split. This diagnostic never changes the score or feeds a skater.
"""

import json
import re
from argparse import ArgumentParser
from itertools import groupby
from pathlib import Path

import numpy as np

from phl_brains.challenge.archive import blocks
from phl_brains.ctu import compare, geometry, reference, series, tracking
from progress.windows import games

FPS = 30
ROLES = np.array([1, 1, 2, 2, 3] * 2)
SKATERS = tuple(np.flatnonzero(ROLES != 3))


def league(directory):
    """One uninterrupted piece of full-strength play at a time."""
    index = games()
    seen = set()
    for number in sorted(set(index.values())):
        for key, stream in groupby(blocks(number, directory), key=lambda block: block.game):
            if key not in index:
                continue
            seen.add(key)
            for j, part in enumerate(reference.intervals(stream)):
                p, b = reference.arrays(part)
                yield f"{key}.{j}", p, b, ROLES, SKATERS
    if seen != set(index):
        raise ValueError("Missing training games")


def replay_arrays(tape):
    """CTU tape to the same 30 Hz, millimetre format as the public replay poses."""
    raw = tape["b"][1:]
    p = tape["f"][1:, 4:10]
    b = np.zeros((*raw.shape[:2], 20), "f")
    b[:, :, :2] = raw[:, :, [4, 6]]
    b[:, :, 2:4] = raw[:, :, [11, 13]]
    b[:, :, 4:6] = geometry.body_axes(raw)[1]
    b[:, :, 7:10] = geometry.blade(raw)[0]
    b[:, :, 19] = raw[:, :, 3]
    return np.rint(p * 1000) / 1000, np.rint(b * 1000) / 1000


def matches(directory):
    """Both colors of entry A. For a mirror run use both skaters in leg 1 only."""
    directory = Path(directory)
    doc = compare.read(directory)
    spec = doc["spec"]
    if not spec["tapes"] or spec["solo"]:
        raise ValueError("Use a completed two-entry run with --tapes.")
    mirror = spec["brains"][0] == spec["brains"][1]
    for j, leg in enumerate(doc["legs"]):
        if mirror and j % 2:
            continue
        receipt = series.load_receipt(directory, spec, j)
        if receipt["result"] != leg:
            raise ValueError("Changed receipt")
        path = directory / receipt["directory"] / "tape.npz"
        series.audit_tape(path, leg)
        with np.load(path, allow_pickle=False) as archive:
            p, b = replay_arrays(archive)
        ids = (0, 5) if mirror else (5 * (j % 2),)
        yield (
            f"{leg['start']}.{j + 1}",
            p,
            b,
            np.array(leg["roles"]),
            ids,
        )


def carries(p, b, roles):
    """Return the actual intervals behind the replay clock in tracking.track."""
    n = len(b)
    gap = geometry.length(b[:, :, 7:10] - p[:, None, :3])
    gap[:, roles == 0] = np.inf
    slip = geometry.length(b[:, :, 2:4] - p[:, None, [3, 5]])
    front = np.partition(gap, 1, axis=1)
    who = gap.argmin(1)
    t = np.arange(n)
    ok = (
        (roles[who] > 0)
        & (roles[who] < 3)
        & (front[:, 0] < 0.88)
        & ((front[:, 1] - front[:, 0]) > 0.12)
        & (slip[t, who] < 8)
        & (b[t, who, 19] < 0.5)
        & (p[:, 1] < 0.50)
    )
    return tracking.spells(np.where(ok, who, -1), gap)[0]


def relative(p, b, i):
    """World right and ahead in each skater's own frame. Ignore handedness."""
    f = b[:, i, 4:6]
    r = f[:, [1, 0]] * [1, -1]
    return (
        geometry.vector(b[:, i, [7, 9]] - b[:, i, :2], r, f),
        geometry.vector(p[:, [0, 2]] - b[:, i, :2], r, f),
    )


def blade_motion(p, b, i):
    """Changes of side across the puck, body-relative blade speed and immediate reversals."""
    blade, puck = relative(p, b, i)
    face = blade[:, 0] - puck[:, 0]
    side = np.sign(face[np.abs(face) > 0.25])
    steps = np.diff(np.column_stack((blade, b[:, i, 8])), axis=0)
    lateral = steps[:, 0]
    flip = (lateral[:-1] * lateral[1:] < 0) & (np.minimum(abs(lateral[:-1]), abs(lateral[1:])) > 0.05)
    return dict(
        swaps=int(np.count_nonzero(np.diff(side))),
        speed90=float(np.quantile(geometry.length(steps), 0.90) * FPS),
        reversals=int(np.count_nonzero(flip)),
    )


def span(x):
    return float(np.percentile(x, 90) - np.percentile(x, 10))


def crosses(tx, px):
    """Count a transfer only when the puck AND blade get past the centreline."""
    same = (np.sign(tx) == np.sign(px)) & (np.abs(tx) > 0.25) & (np.abs(px) > 0.25)
    return int(np.count_nonzero(np.diff(np.sign(tx[same]))))


def windows(p, b, roles, ids, *, solo=False):
    """Split each clear carry from the beginning into disjoint full seconds."""
    for first, stop, i in carries(p, b, roles):
        if i not in ids or stop - first < FPS:
            continue
        rivals = (roles > 0) & (roles < 3) & ((np.arange(10) // 5) != (i // 5))
        if not rivals.any() and not solo:
            continue
        for a in range(first, stop - FPS + 1, FPS):
            rows = slice(a, a + FPS)
            me = b[rows, i]
            blade, disk = relative(p[rows], b[rows], i)
            pace = geometry.length(me[:, 2:4]).mean()
            # A solo drill has no opposing skater. Use the same out-of-rink distance as the sensors.
            dist = (
                geometry.length(b[rows][:, rivals, :2] - me[:, None, :2]).min(1).mean()
                if rivals.any()
                else 120.0
            )
            lateral = blade[:, 0]
            motion = np.diff(lateral)
            signs = np.sign(motion[abs(motion) > 0.025])
            yield dict(
                actor=i,
                start=a,
                speed=float(pace),
                rival=float(dist),
                blade=span(lateral),
                puck=span(disk[:, 0]),
                travel=float(geometry.length(np.diff(blade, axis=0)).sum()),
                turns=int(np.count_nonzero(np.diff(signs))),
                changes=crosses(lateral, disk[:, 0]),
                gap=float(geometry.length(blade - disk).mean()),
                forward=float((me[:, 1][-1] - me[:, 1][0]) * (1 if i < 5 else -1)),
            )


def open_ice(m):
    return 6 <= m["speed"] <= 8.2 and m["rival"] >= 3


def summary(rows):
    """Describe typical windows without promoting frames to independent trials."""
    names = ("speed", "blade", "puck", "travel", "turns", "gap", "forward")
    result = dict(n=len(rows), shifts=len(set(m["key"].split(".")[0] for m in rows)))
    result.update({k: round(float(np.median([m[k] for m in rows])), 3) if rows else None for k in names})
    result["across"] = sum(m["changes"] >= 1 for m in rows)
    result["back"] = sum(m["changes"] >= 2 for m in rows)
    return result


def clip(p, b, roles, m, shot):
    j = m["actor"]
    t = m["start"]
    a = max(0, t - (24 if shot else 6))
    end = min(len(p), t + (30 if shot else 36))
    ids = [int(i) for i in np.flatnonzero(roles)]

    def mm(x):
        return np.rint(x * 1000).astype(int).tolist()

    poses = b[a:end][:, ids]
    return dict(
        mark=t - a,
        ids=ids,
        player=j,
        frame=t,
        key=m["key"],
        puck=mm(p[a:end, :3]),
        b=mm(poses[:, :, [0, 1, 4, 5, 7, 8, 9]]),
    )


def shot_rows(key, p, b, roles, ids):
    """Shared 30 Hz release detector. A flight classification is not a goal."""
    gap = geometry.length(b[:, :, 7:10] - p[:, None, :3])
    gap[:, roles == 0] = np.inf
    pace = geometry.length(b[:, :, 2:4])
    for e in tracking.shots(p, gap, pace, (roles == 1) | (roles == 2)):
        i = e["actor"]
        if i not in ids:
            continue
        t = e["frame"]
        yield dict(
            key=key,
            start=t,
            actor=i,
            depth=e["depth"],
            target=e["target"],
            placed=e["placed"],
            flight=float(geometry.length(p[t + 1, 3:6])),
            speed=float(pace[t, i]),
            xy=e["xy"],
        )


def choices(rows, shots, *, solo=False):
    """Select a near-median carry, the clearest transfer and shot examples."""
    fast = [m for m in rows if open_ice(m)]
    if fast:
        middle = summary(fast)
        scales = dict(speed=1, blade=0.6, puck=0.5, travel=1.4, turns=2)

        def central(m):
            return sum(((m[k] - middle[k]) / v) ** 2 for k, v in scales.items())

        typical = min(fast, key=central)
        yield "usual", typical
        keep = [m for m in fast if m["changes"]]
        if solo and len(keep) > 1:
            keep = [m for m in keep if m is not typical]
        if keep:
            yield "across", min(keep, key=lambda m: (-min(2, m["changes"]), -min(1, m["puck"]), central(m)))
    if rows:
        yield "quiet", min(fast or rows, key=lambda m: m["travel"])
    for label, on in [("aim", True), ("wide", False)]:
        # Require a visible approach. Prefer a clear flight in the sample.
        selected = [m for m in shots if m["start"] >= 24 and m["target"] == on]
        if selected:
            yield label, min(selected, key=lambda m: (not m["placed"], abs(m["depth"] - 12), -m["flight"]))
            if on:
                yield "power", max(selected, key=lambda m: m["flight"])


def review(stream, *, solo=False):
    """Collect short examples. Retain a compact array while picking across all plays."""
    rows = []
    shots = []
    tracks = {}
    for key, p, b, roles, ids in stream:
        actions = list(windows(p, b, roles, ids, solo=solo))
        for m in actions:
            m["key"] = key
        rows.extend(actions)
        attempts = [] if solo else list(shot_rows(key, p, b, roles, ids))
        shots.extend(attempts)
        for shot, items in [(False, actions), (True, attempts)]:
            for m in items:
                # Store only the selected time range alongside each candidate.
                a = max(0, m["start"] - (24 if shot else 6))
                end = min(len(p), m["start"] + (30 if shot else 36))
                tracks[id(m)] = (p[a:end, :3].copy(), b[a:end, :, :10].copy(), roles, a)
    reels = {}
    for label, m in choices(rows, shots, solo=solo):
        p, b, roles, a = tracks[id(m)]
        reel = clip(p, b, roles, dict(m, start=m["start"] - a), "depth" in m)
        reel["frame"] = m["start"]
        reels[label] = dict(metric=m, clip=reel)
    return dict(
        all=summary(rows),
        fast=summary([m for m in rows if open_ice(m)]),
        reels=reels,
        shots=dict(
            n=len(shots), target=sum(m["target"] for m in shots), placed=sum(m["placed"] for m in shots)
        ),
    )


WEB = Path(__file__).resolve().parents[1] / "docs" / "motion"
PRE = "window.PHL_MOTION="


def packaged():
    data = (WEB / "reels.js").read_text(encoding="utf8").strip()
    if not data.startswith(PRE) or not data.endswith(";"):
        raise ValueError("Missing reference clips.")
    return json.loads(data[len(PRE) : -1])


def embed(result, *, solo=False):
    """Write a self-contained film comparison using only verified numeric poses."""
    if not result["reels"]:
        raise ValueError("No full carry or visible shot. Try a longer match.")
    rows = dict(
        phl=packaged()["phl"],
        local=dict(
            name="Your player",
            title="Local recording",
            drill=solo,
            note="Solo grip drill with fixed skating and no opponent."
            if solo
            else "Entry A in your recorded match.",
            data=result,
        ),
    )
    payload = json.dumps(rows, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html = (WEB / "index.html").read_text(encoding="utf8")
    css = (WEB / "motion.css").read_text(encoding="utf8")
    js = (WEB / "motion.js").read_text(encoding="utf8")
    html = html.replace('href="../', 'href="https://dalfan4puck.github.io/PHL-Brains/')
    # The site can change each cache version independently of offline export.
    html, styles = re.subn(
        r'<link rel="stylesheet" href="motion\.css(?:\?v=[\w.-]+)?">',
        lambda _: f"<style>{css}</style>",
        html,
    )
    html, scripts = re.subn(r'<script src="(?:reels|motion)\.js(?:\?v=[\w.-]+)?" defer></script>', "", html)
    if styles != 1 or scripts != 2 or "<script src=" in html:
        raise ValueError("The film page needs an updated offline template.")
    html = html.replace(
        "script-src 'self'; style-src 'self'", "script-src 'unsafe-inline'; style-src 'unsafe-inline'"
    )
    return html.replace("</body>", f"<script>{PRE}{payload};\n{js}</script></body>")


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--match", type=Path, help="Directory of a completed match with --tapes.")
    group.add_argument("--league", type=Path, help="Training packs 6 through 12.")
    parser.add_argument("--out", type=Path, help="Write statistics and anonymous clips as JSON.")
    parser.add_argument(
        "--watch", type=Path, help="Save a local, offline HTML comparison against the PHL reference."
    )
    args = parser.parse_args()
    if args.watch and not args.match:
        parser.error("--watch requires --match")
    result = review(matches(args.match) if args.match else league(args.league))
    print(json.dumps({k: v for k, v in result.items() if k != "reels"}, allow_nan=False))
    if args.watch:
        document = embed(result)
        with args.watch.open("x", encoding="utf8") as out:
            out.write(document)
    if args.out:
        with args.out.open("x", encoding="utf8") as out:
            json.dump(result, out, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
