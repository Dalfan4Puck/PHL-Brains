"""Verify the two Flow series, replay the decisions and render their actual swings."""

from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from examples.drive import duels
from phl_brains.ctu import geometry, tracking
from . import records

DEST = Path(__file__).resolve().parents[2] / "docs" / "drive"
# 1-based shift, zero-based request. These are recording bookmarks only.
REQUESTS = {
    "smooth": [[2, 15], [2, 316], [2, 677], [4, 668], [5, 172], [6, 709], [7, 215], [9, 679], [12, 20]],
    "active": [
        [2, 15],
        [2, 593],
        [4, 592],
        [5, 149],
        [6, 456],
        [7, 565],
        [8, 53],
        [10, 432],
        [10, 620],
        [10, 874],
        [12, 286],
    ],
}


def footage(folder=records.DEFAULT, fetch=False, *, audit=False):
    from progress.build import film

    clips = []
    for style in ("active", "smooth"):
        movies = []
        for j, leg, t, _ in records.shifts(folder, fetch, style=style, audit=audit):
            b = t["b"]
            people = np.concatenate((b[..., [4, 6]], geometry.blade(b)[0][..., [0, 2]]), axis=-1)
            rows = np.column_stack((t["f"][:, 4:7], people.reshape(len(b), -1)))
            movies.append(np.rint(rows * 100).astype(int).tolist())
            for shift, k in REQUESTS[style]:
                if j != shift:
                    continue
                c = duels.clip(j, leg, t, k)
                c["style"] = style
                clips.append(c)
        key = "flow-" + style
        raw = film(
            records.meet(folder, style=style),
            movies,
            dict(candidate="Flow " + style.title(), opponent="Gather", id=key),
        )
        raw = raw.replace(f"../index.html?run={key}".encode(), b"flow.html").replace(
            b"All benchmarks", b"Flow swings"
        )
        yield key + ".html", raw
    packet = dict(clips=clips, half=tracking.HALF, net=tracking.NET, height=tracking.HEIGHT)
    body = json.dumps(packet, sort_keys=True, separators=(",", ":"), allow_nan=False)
    yield "strokes.js", ("window.FLOW_GAMES=" + body + ";\n").encode("ascii")


def tally(folder, style, fetch=False, *, check=False):
    entry = None
    if check:
        from .player import Flow

        entry = Flow(hands=style, release="finish")
    totals = np.zeros((2, 7))
    steps = ticks = 0
    for j, leg, t, obs in records.shifts(folder, fetch, style=style, audit=True):
        actor = 5 * ((j - 1) % 2)
        for row, i in enumerate((actor, 5 - actor)):
            f = leg["metrics"][i]
            totals[row] += [
                f["controlTicks"] / 100,
                f["movingTicks"] / 100,
                f["wallTicks"] / 100,
                f["shots"],
                f["targets"],
                f["placed"],
                int(leg["goal"] == (1 if i == 0 else -1)),
            ]
        if check:
            requests = []
            diff = records.check_controls(entry, obs, t["commands"][:, actor, :8], requests=requests)
            if diff is not None:
                raise ValueError(f"Different controls in shift {j} at {diff[0]}")
            if requests != [k for shift, k in REQUESTS[style] if shift == j]:
                raise ValueError(f"Request times differ in shift {j}")
        steps += len(obs)
        ticks += len(t["ticks"])
    print(style, steps, "decisions", ticks, "ticks", len(REQUESTS[style]), "committed swings")
    print("control, moving control, wall control, shots, on, placed, goals")
    print(totals.round(2))
    if check:
        print("Controls match. Public player", entry.digest)


def carries(stream):
    """Count only complete, non-overlapping open-ice seconds under 30 Hz control."""
    from progress import form

    for key, p, b, roles, ids in stream:
        for m in form.windows(p, b, roles, ids):
            if form.open_ice(m):
                part = slice(m["start"], m["start"] + form.FPS)
                yield dict(m, key=key, **form.blade_motion(p[part], b[part], m["actor"]))


def game_poses(folder, style):
    from progress.form import replay_arrays

    for j, leg, tape, _ in records.shifts(folder, style=style):
        yield f"{leg['start']}.{j}", *replay_arrays(tape), np.array(leg["roles"]), (5 * ((j - 1) % 2),)


def training_poses(directory):
    from progress.form import league

    for row in league(directory):
        game = int(row[0][1:4])
        if 59 <= game <= 84 or 90 <= game <= 104:
            yield row


def form_result(name, stream):
    rows = list(carries(stream))
    if not rows:
        print(name, "no qualifying open seconds")
        return
    print(name, len(rows), "open seconds. Mean changes of side, median blade speed, mean reversals")
    print(
        np.round(
            [
                np.mean([r["swaps"] for r in rows]),
                np.median([r["speed90"] for r in rows]),
                np.mean([r["reversals"] for r in rows]),
            ],
            3,
        )
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=records.DEFAULT)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--check",
        action="store_true",
        help="Also replay the exact decision sequence with optional Finish installed",
    )
    p.add_argument("--film", action="store_true", help="Rebuild the published movies in a new local folder")
    p.add_argument(
        "--verify-web", action="store_true", help="Rebuild and compare against GitHub Pages source"
    )
    p.add_argument("--human", type=Path, help="Also measure carries in a local public replay directory")
    args = p.parse_args()
    for name in REQUESTS:
        tally(args.folder, name, args.fetch, check=args.check)
        form_result(name, game_poses(args.folder, name))
    if args.human:
        form_result("People", training_poses(args.human))
    if args.film or args.verify_web:
        local = args.folder / "replays"
        if args.film:
            local.mkdir(exist_ok=False)
        for filename, blob in footage(args.folder):
            if args.verify_web and (DEST / filename).read_bytes() != blob:
                raise ValueError(f"Rebuild {filename}")
            if args.film:
                with (local / filename).open("xb") as f:
                    f.write(blob)
            print(filename, len(blob))


if __name__ == "__main__":
    main()
