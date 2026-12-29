"""Build a skater file locally without a Puck installation."""
from argparse import ArgumentParser
from importlib.resources import files
from itertools import count
from pathlib import Path
import gzip
import json
import sys

from . import BrainError, CONTROLS, LIMIT, MEMORY, compile_brain
from .practice import samples
from .review import observations, compare


def load(path):
    with Path(path).open("rb") as stream:
        return compile_brain(stream.read(LIMIT + 1))


def fresh(path):
    """Refuse a bad output path before the work starts. Exclusive opens remain the real guard."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists. Choose another name.")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"There is no folder {path.parent}. Create it first.")


def write(path, content):
    fresh(path)
    with Path(path).open("xb") as stream:
        stream.write(content)
    print("Saved", path)


def starter(name):
    if name not in ("outlet", "edge", "rush"):
        raise BrainError("Unknown starter.")
    return files("phl_brains").joinpath("starters", name + ".brain.json").read_bytes()


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    p = commands.add_parser("init", help="Copy an editable starter")
    p.add_argument("path", type=Path, nargs="?", default=Path("my.brain.json"))
    p.add_argument("--starter", choices=["edge", "outlet", "rush"], default="edge")
    for name, help_text in (("check", "Validate a file"), ("try", "Print decisions on five examples"),
                            ("pack", "Write a compact upload"), ("replay", "Inspect a private observation log"),
                            ("compare", "Compare a draft with a previous version on one shift")):
        p = commands.add_parser(name, help=help_text)
        p.add_argument("path", type=Path, nargs="?", default=Path("my.brain.json"))
        if name == "pack":
            p.add_argument("-o", "--out", type=Path, default=Path("upload.brain.json"))
        if name == "compare":
            p.add_argument("--against", type=Path, required=True, help="Previous version file")
        if name in ("replay", "compare"):
            p.add_argument("--log", type=Path, required=True)
    p = commands.add_parser("bench", help="Score a skater against Rush on real PHL starts")
    p.add_argument("path", type=Path, nargs="?", help="Defaults to frozen Rush")
    p.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    p.add_argument("--json", action="store_true", help="Print one machine-readable report")
    p.add_argument("--recent", action="store_true", help="Test transfer on pack 13 (dev) or 14 and 15 (test)")
    p.add_argument("--dir", type=Path, default=Path("local/replays"))
    p.add_argument("-o", "--out", type=Path, help="Also save the per-case JSON report")
    p = commands.add_parser("watch", help="Write an interactive offline replay with skater overlays")
    p.add_argument("clip", nargs="?", default="E09-46", help="Race or open play ID")
    p.add_argument("path", type=Path, nargs="?", help="Optional challenger brain")
    p.add_argument("--dir", type=Path, default=Path("local/replays"))
    p.add_argument("-o", "--out", type=Path, help="Defaults to a new name such as E09-46.brain.html")
    p = commands.add_parser("data", help="Check bundled replays or fetch optional full games")
    p.add_argument("--pack", type=int, nargs="+", help="Download one or more numbered packs")
    p.add_argument("--dir", type=Path, default=Path("local/replays"))
    p.add_argument("--list", action="store_true", help="List full-match packs without downloading")
    from . import evidence
    evidence.options(commands.add_parser("evidence", help="Ask how much a report or a match comparison can show"))
    from .ctu import cli as match
    match.register(commands)
    args = parser.parse_args(argv)
    try:
        if args.cmd == "evidence":
            return evidence.run(args)
        if args.cmd == "match":
            return match.run(args)
        if args.cmd == "bench":
            from .challenge.bench import display, evaluate
            if args.out:
                fresh(args.out)
            result = evaluate(load(args.path) if args.path else None, args.split,
                              recent=args.recent, directory=args.dir)
            payload = json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"
            try:  # A failed save must not hide the scores, and a closed pipe must not stop the save.
                if args.json:
                    print(payload, end="")
                else:
                    display(result)
            finally:
                if args.out:
                    with args.out.open("xb") as stream:
                        stream.write(payload.encode())
            return 0
        if args.cmd == "watch":
            from .challenge.viewer import render
            brain = load(args.path) if args.path else None
            page = render(args.clip, brain, args.dir)
            stem = "-".join([args.clip.strip().upper(), *(brain.name.lower().split() if brain else ())])
            names = (Path(f"{stem}{f'-{n}' if n > 1 else ''}.brain.html") for n in count(1))
            write(args.out or next(path for path in names if not path.exists()), page)
            return 0
        if args.cmd == "data":
            from .challenge.archive import data_command
            data_command(args)
            return 0
        if args.cmd == "init":
            write(args.path, starter(args.starter))
            return 0
        brain = load(args.path)
        if args.cmd not in ("replay", "compare"):
            print(f"{brain.name}  |  {len(brain.rules)} rules  |  {len(brain.canonical)} bytes")
            print("SHA-256", brain.digest)
        if args.cmd == "pack":
            write(args.out, brain.canonical)
        elif args.cmd == "try":
            print("These are isolated input examples. They do not simulate hockey.")
            print(f"{'Sample':17}", " ".join(f"{name:>7}" for name in CONTROLS), "  rules")
            for name, view in samples():
                result = brain.step(view)
                print(f"{name:17}", " ".join(f"{v:7.2f}" for v in result.controls.values()), result.fired)
        elif args.cmd == "replay":
            memory = (0.,) * MEMORY
            with (gzip.open(args.log, "rb") if args.log.suffix == ".gz" else args.log.open("rb")) as stream:
                for tick, observation in enumerate(observations(stream)):
                    try:
                        result = brain.step(observation, memory)
                    except BrainError as error:
                        raise BrainError(f"Log line {tick + 1}. {error}") from None
                    memory = result.memory
                    print(json.dumps(dict(tick=tick, actions=result.controls, rules=result.fired,
                                          assigned=sorted(result.assigned))))
        elif args.cmd == "compare":
            previous = load(args.against)
            with (gzip.open(args.log, "rb") if args.log.suffix == ".gz" else args.log.open("rb")) as stream:
                review = compare(previous, brain, stream)
            print(f"{previous.name} -> {brain.name} | {review['changed']} of {review['ticks']} decisions differ")
            print(" ".join(f"{k}={v}" for k, v in review["counts"].items() if v) or "Same requests")
            def value(x):
                return "host" if x is None else f"{x:g}"
            for e in review["events"][:8]:
                changes = " ".join(f"{k} {value(a)}->{value(b)}" for k, (a, b) in e["controls"].items())
                print(f"{e['tick']/30:6.3f}s  {changes}  |  stamina {e['stamina']:.0%}, "
                      f"wall {e['wall']:.2f}m, blade gap {e['gap']:.2f}m")
            print("Review uses recorded observations only. It cannot predict a different score.")
        return 0
    except FileExistsError as error:
        print(f"{error.filename} already exists. Choose another name." if error.filename else error,
              file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
