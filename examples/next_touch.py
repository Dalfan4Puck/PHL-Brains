"""Score next-touch predictions. See benchmarks/reads-v1/README.md.

python -m examples.next_touch                 bundled dev clips, no download
python -m examples.next_touch --recent        the benchmark, needs pack 13
python -m examples.next_touch --recent --fit  refit every baseline, needs packs 1-13
"""
import argparse
from importlib import import_module
import json
from pathlib import Path

from phl_brains.challenge import manifest, reads
from phl_brains.challenge.archive import DEFAULT, blocks, catalog
from phl_brains.challenge.data import clips

SAVED = Path(__file__).resolve().parents[1] / "benchmarks/reads-v1/scores.json"


def saved_model():
    return reads.Model.load(json.loads(SAVED.read_bytes())["model"])


def refit(packs, directory):
    """The first and last training packs cover both game builds, so measure the ice there."""
    ice = reads.measure_ice(s.rows for n in dict.fromkeys((packs[0], packs[-1]))
                            for s in reads.shifts(blocks(n, directory)))
    print("Drag, fast drag and rebound", ice, flush=True)
    population = list(reads.recent("train", directory, packs=packs))
    return reads.fit(population, ice), population


def report(name, result):
    a = result["overall"]
    if not a["n"]:
        print(f"{name:<15} no scored reads")
        return
    games = [g["top1"] for g in result["games"].values()]
    print(f"{name:<15} {a['n']:6} {a['top1']:8.4f} {a['team']:8.4f} {a['log_loss']:9.4f}"
          f"   {min(games):.3f}-{max(games):.3f}", flush=True)


def show(ident, directory):
    """Print the question, the race baseline's best guesses and the later contacts."""
    prefix, _, start = ident.rpartition("/")
    game = prefix.split("/")[0].split("-")[0]
    if "-" in prefix:
        sources = ((c.packed, 0, c.id) for g in manifest()["games"] if g["game"] == game
                   for c in clips(g["split"], "play", game=game))
    else:
        sources = ((s.rows, s.offset, f"{s.game}/{s.shift}") for p in catalog()["packs"]
                   if game in [g["id"] for g in p["games"]]
                   for s in reads.shifts(blocks(p["pack"], directory, game=game)))
    for rows, offset, name in sources:
        if name != prefix:
            continue
        for r in reads.reads(rows, game, lambda t: f"{name}/{offset+t}"):
            if r.id != ident:
                continue
            who = [f"slot {i} {reads.role(i, r.view.releaser)}" for i in range(10)] + ["nobody"]
            answer = " and ".join(who[i] for i in r.touched) or "nobody"
            print(f"{r.id}: {who[r.view.releaser]} lets the puck go. Next touch {answer}, "
                  f"{r.delay} ticks after the question.{' Goal.'*r.goal}{' Not scored.'*r.cut}")
            p = saved_model().predictor("race")(r.view)
            print("Race says", ", ".join(f"{who[i]} {p[i]:.2f}" for i in
                                         sorted(range(11), key=lambda i: -p[i])[:3]))
            first = int(start) - offset
            for t in range(first, min(len(rows), first+reads.WAIT+r.delay+45)):
                for i, b in enumerate(rows[t][1:]):
                    if b[23] or b[24]:
                        x, y, z, vx, _, vz = (n/1000 for n in rows[t][0])
                        print(f"  {t-first:+4} {who[i]:<20} enters {b[23]} exits {b[24]}  puck"
                              f" x {x:.1f} y {y:.1f} z {z:.1f} speed {reads.hypot(vx, vz):.1f}")
            return
    raise ValueError(f"Unknown read {ident}.")


def run(args, train_packs):
    result = dict(benchmark=reads.VERSION, population="recent" if args.recent else "bundled",
                  split=args.split)
    train = None
    if args.fit:
        result["fit_packs"] = args.packs or train_packs
        model, train = refit(result["fit_packs"], args.dir)
    else:
        model = saved_model()
    result["model"] = model.data()
    predictors = {name: model.predictor(name) for name in reads.BASELINES}
    if args.entry:
        module, _, function = args.entry.partition(":")
        predictors[args.entry] = getattr(import_module(module), function or "predict")
    if args.recent:
        population = list(reads.recent(args.split, args.dir))
    else:
        population = list(reads.bundled(args.split))
        print("Bundled clips are a smoke check. They were selected by a later contact.")
    result["splits"] = {}
    for split, rows in (("train", train), (args.split, population)):
        if rows is None or split in result["splits"]:
            continue
        counts = reads.census(rows)
        print(f"\n{split}: {counts['reads']} reads, {counts['scored']} scored, "
              f"{counts['games']} games")
        print("Answers", counts["labels"])
        print(f"{'Predictor':<15} {'Reads':>6} {'Top-1':>8} {'Team':>8} {'Log loss':>9}"
              "   Top-1 by game")
        scores = {}
        for name, predict in predictors.items():
            scores[name] = reads.score(predict, rows)
            report(name, scores[name])
        for name in scores if counts["scored"] else ():
            if name != "race":
                scores[name]["against_race"] = {m: reads.gain(scores[name], scores["race"], m)
                                                for m in ("top1", "team", "log_loss")}
        if args.entry and counts["scored"]:
            for metric, (mean, low, high) in scores[args.entry]["against_race"].items():
                print(f"Against race, {metric:<8} {mean:+.4f} (95% {low:+.4f} to {high:+.4f}, "
                      "resampling games)")
        if split == "train":
            for s in scores.values():
                del s["games"]
        result["splits"][split] = dict(census=counts, scores=scores)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
        print("Saved", args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recent", action="store_true", help="score full games, not clips")
    parser.add_argument("--split", choices=reads.SPLITS, default="dev")
    parser.add_argument("--fit", action="store_true", help="refit on the training packs")
    parser.add_argument("--packs", type=int, nargs="+", help="fewer training packs for --fit")
    parser.add_argument("--entry", help="your predictor as module:function")
    parser.add_argument("--show", metavar="ID", help="print one read and its contacts")
    parser.add_argument("--dir", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, help="write a JSON report")
    args = parser.parse_args()
    train_packs = [p["pack"] for p in catalog()["packs"] if p["split"] == "train"]
    if args.packs and not args.fit:
        parser.error("--packs chooses training packs. Add --fit.")
    if not set(args.packs or ()) <= set(train_packs):
        parser.error("Fit on training packs 1-12 only.")
    try:
        show(args.show, args.dir) if args.show else run(args, train_packs)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
