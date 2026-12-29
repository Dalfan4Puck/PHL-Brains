"""Rebuild or verify the published measurements. Development rows only, unless you add --test."""
from argparse import ArgumentParser
import json
from pathlib import Path

from phl_brains import compile_brain
from phl_brains.__main__ import starter
from phl_brains.challenge.bench import DATA, VERSION, evaluate
from .train_pickup import build

PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "v1" / "scores.json"


def entries():
    return [*(compile_brain(starter(name)) for name in ("rush", "edge", "outlet")), build()]


def board(bots, splits=("dev",)):
    result = dict(benchmark=VERSION, data_sha256=DATA, entries=[])
    for bot in bots:
        item = dict(name=bot.name, sha256=bot.digest)
        for split in splits:
            r = evaluate(bot, split)
            item[split] = dict(summary=r["overall"]["candidate"],
                               gained=r["overall"]["gained"], lost=r["overall"]["lost"],
                               games={k: v["candidate"] for k, v in r["games"].items()},
                               slices={k: v["candidate"] for k, v in r["slices"].items()})
        result["entries"].append(item)
    return result


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true", help="Print the scores by game and slice instead of checking them")
    p.add_argument("--test", action="store_true",
                   help="Also score the public test games. Wait until you are done choosing between ideas.")
    args = p.parse_args(argv)
    splits = ("dev", "test") if args.test else ("dev",)
    published = json.loads(PATH.read_bytes())
    bots = entries()
    if not args.json:
        # Stop before any scoring. An edited recipe must not reach the test games by accident.
        for bot, row in zip(bots, published["entries"]):
            if bot.digest != row["sha256"]:
                raise SystemExit(f"{row['name']} is not the published brain. Run this on clean main, without "
                                 "edits to examples/train_pickup.py or phl_brains/starters.")
    scores = board(bots, splits)
    if args.json:
        print(json.dumps(scores, indent=2))
        return
    for item in scores["entries"]:
        for split in splits:
            s = item[split]["summary"]
            print(f"{item['name']:<15} {split:4}   {s['gap_m']:.6f} m   {s['clean']:3}/{s['n']} clean"
                  f"   {s['blocked']:2} blocked   {s['route_m']:.6f} m body error")
    if not args.test:
        for row in published["entries"]:
            del row["test"]
    if scores != published:
        wrong = [row["name"] for row in scores["entries"] if row not in published["entries"]]
        raise SystemExit(f"Scores differ from the published board ({', '.join(wrong) or 'header'}). "
                         "Inspect --json before making a claim.")
    print("All published numbers reproduced." if args.test else
          "Published development rows reproduced. Test rows were not run. "
          "Add --test when you are done choosing between ideas.")


if __name__ == "__main__":
    main()
