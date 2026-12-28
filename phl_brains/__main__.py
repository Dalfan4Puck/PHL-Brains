"""Build a skater file locally without a Puck installation."""
from argparse import ArgumentParser
from importlib.resources import files
from pathlib import Path
import json
import sys

from . import BrainError, CONTROLS, LIMIT, MEMORY, compile_brain
from .practice import samples
from .review import observations, compare


def load(path):
    with Path(path).open("rb") as stream:
        return compile_brain(stream.read(LIMIT + 1))


def write(path, content):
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
    args = parser.parse_args(argv)
    try:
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
            with args.log.open("rb") as stream:
                for tick, observation in enumerate(observations(stream)):
                    result = brain.step(observation, memory)
                    memory = result.memory
                    print(json.dumps(dict(tick=tick, actions=result.controls, rules=result.fired,
                                          assigned=sorted(result.assigned))))
        elif args.cmd == "compare":
            previous = load(args.against)
            with args.log.open("rb") as stream:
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
    except (OSError, BrainError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
