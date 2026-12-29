"""Rebuild or verify the published measurements from scratch."""
from argparse import ArgumentParser
import json
from pathlib import Path

from phl_brains import compile_brain
from phl_brains.__main__ import starter
from phl_brains.challenge.bench import DATA, VERSION, evaluate
from .train_pickup import build

PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "v1" / "scores.json"


def board():
    entries = [compile_brain(starter(name)) for name in ("rush", "edge", "outlet")]
    entries.append(build())
    result = dict(benchmark=VERSION, data_sha256=DATA, entries=[])
    for bot in entries:
        item = dict(name=bot.name, sha256=bot.digest)
        for split in ("dev", "test"):
            r = evaluate(bot, split)
            item[split] = dict(summary=r["overall"]["candidate"],
                               gained=r["overall"]["gained"], lost=r["overall"]["lost"],
                               games={k: v["candidate"] for k, v in r["games"].items()},
                               slices={k: v["candidate"] for k, v in r["slices"].items()})
        result["entries"].append(item)
    return result


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true", help="Print the complete score table")
    args = p.parse_args()
    scores = board()
    if args.json:
        print(json.dumps(scores, indent=2))
        return
    for item in scores["entries"]:
        for split in ("dev", "test"):
            s = item[split]["summary"]
            print(f"{item['name']:<15} {split:4}   {s['gap_m']:.6f} m   {s['clean']:3}/{s['n']} clean"
                  f"   {s['blocked']:2} blocked   {s['route_m']:.6f} m body error")
    if scores != json.loads(PATH.read_bytes()):
        raise SystemExit("Scores differ from the published board. Inspect --json before making a claim.")
    print("All published numbers reproduced.")


if __name__ == "__main__":
    main()
