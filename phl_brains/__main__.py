"""Build a skater file locally without a Puck installation."""
from argparse import ArgumentParser
from importlib.resources import files
from pathlib import Path
import json
import sys

from . import BrainError, CONTROLS, LIMIT, MEMORY, compile_brain, parse_json
from .practice import samples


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
                            ("pack", "Write a compact upload"), ("replay", "Inspect a private observation log")):
        p = commands.add_parser(name, help=help_text)
        p.add_argument("path", type=Path, nargs="?", default=Path("my.brain.json"))
        if name == "pack":
            p.add_argument("-o", "--out", type=Path, default=Path("upload.brain.json"))
        if name == "replay":
            p.add_argument("--log", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.cmd == "init":
            write(args.path, starter(args.starter))
            return 0
        brain = load(args.path)
        if args.cmd != "replay":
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
                for tick in range(900):
                    line = stream.readline(LIMIT + 1)
                    if not line:
                        break
                    observation = parse_json(line)
                    if type(observation) is not dict:
                        raise BrainError("A replay line must be an observation object.")
                    result = brain.step(observation, memory)
                    memory = result.memory
                    print(json.dumps(dict(tick=tick, actions=result.controls, rules=result.fired)))
                if stream.read(1):
                    raise BrainError("Use one leg of at most 900 observations.")
        return 0
    except (OSError, BrainError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
