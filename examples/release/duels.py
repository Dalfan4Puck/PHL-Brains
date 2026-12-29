"""Compare a fixed practice skater with Cradle on both sides of T01–18.

Read-only by default. No game, model execution, NumPy or account required
for the published results. The experimental skater is outside the league.
"""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from phl_brains.ctu import compare, hockey
from . import ROOT

BASE = ROOT.parents[1] / "progress" / "runs"
FILM = ROOT / "runs" / "film-test.json"
CRADLE = BASE / "cradle-test.json"
STARTS = [f"T{i:02d}" for i in range(1, 19)]


def measure(doc):
    """Group by the same forward on both colors. Use actual playing time."""
    spec = doc["spec"]
    if (spec["mode"] != "1v1-g" or len(doc["legs"]) != 2 * len(spec["starts"])
            or [x[0] for x in spec["starts"]] != STARTS):
        raise ValueError("Expected all 18 public duel starts, both sides with goalies.")
    us, them = Counter(), Counter()
    shots = []
    starts = Counter()
    for j, leg in enumerate(doc["legs"]):
        side = j % 2
        if leg["start"] != STARTS[j // 2]:
            raise ValueError("Unexpected start order")
        for team, record in ((side, us), (1 - side, them)):
            record.update(hockey.totals(leg["tracking"], team))
            row = leg["metrics"][5 * team]
            record.update({"ice": row["controlTicks"], "wall": row["wallTicks"],
                           "back": row["backhandTicks"], "fore": row["forehandTicks"]})
            record["goals"] += int(leg["goal"] == 1 - 2 * team)
            starts[leg["start"]] += (1 if team == side else -1) * row["controlTicks"]
        shots.extend(e for e in leg["events"] if e["event"] == "shot" and e["actor"] == 5 * side)
    on = [s for s in shots if s["onTarget"]]
    fast = [s for s in on if s["speed"] >= 32]
    placed = [s for s in on if s["placed"]]
    controlled = us["ice"] + them["ice"]
    return dict(
        shifts=len(doc["legs"]), goals=(us["goals"], them["goals"]),
        controlled_share=round(us["ice"] / controlled, 4) if controlled else None,
        control_wins=sum(v > 0 for v in starts.values()),
        control_draws=sum(v == 0 for v in starts.values()),
        game_minutes=round(us["frames"] / 1800, 3),
        puck_time=hockey.rates(us)["control"], loose_time=hockey.rates(us)["free"],
        kept=us["kept"], moves=us["moves"], kept_per_min=round(1800 * us["kept"] / us["frames"], 2),
        backhand_ticks=us["back"], forehand_ticks=us["fore"],
        shots=len(shots), on_frame=len(on), placed=len(placed), fast_on=len(fast),
        fast_placed=sum(s["placed"] for s in fast),
        shot_speed=round(median(s["speed"] for s in shots), 2) if shots else None,
        on_speed=round(median(s["speed"] for s in on), 2) if on else None,
    )


def play(folder, resume):
    from phl_brains.ctu import cli, series
    from .skater import Skater

    cli.numerics()
    pair = (Skater(cli.entry(str(ROOT.parent / "cradle.brain.json"))),
            cli.entry(str(ROOT.parent / "gather.brain.json")))
    if folder.resolve().is_relative_to(series.install.CACHE) or folder.resolve().is_relative_to(series.ROOT):
        raise ValueError("Keep practice outside the game cache and runner.")
    series.play(pair, STARTS, 30, folder, "B1692", traces=True, tapes=True, mode="1v1-g", resume=resume)
    series.audit(folder, pair)
    return folder


def pages():
    """Rebuild the two recorded viewers from the reviewed numeric files."""
    from progress import build, change

    doc, tapes = change.load(FILM)
    meta = dict(candidate="Film", opponent="Gather", id="film-test")
    replay = build.film(doc, tapes, meta)
    yield "release/film.html", replay.replace(
        b'../index.html?run=film-test', b'../compare/film.html'
    ).replace(b"All benchmarks", b"Cradle comparison")
    yield "compare/film.html", change.render(CRADLE, FILM)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--play", type=Path, help="Replay all public starts locally with Puck and CTU")
    g.add_argument("--candidate", type=Path, help="Compare your own finished T01–18 series")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--details", action="store_true", help="Include the full paired comparison")
    args = p.parse_args()
    if args.resume and not args.play:
        p.error("Use --resume with --play.")
    path = play(args.play, args.resume) if args.play else args.candidate or FILM
    summary = compare.compare(CRADLE, path)
    print("1v1 with goalies against Gather. Practice only.")
    for name, source in (("Cradle", CRADLE), ("Candidate" if args.candidate else "Film", path)):
        print(name, measure(compare.read(source)))
    if args.details:
        print(summary)


if __name__ == "__main__":
    main()
