"""Make an editable Edge variant. Run with python -m examples.tune_edge."""
from argparse import ArgumentParser
import json
from pathlib import Path

from phl_brains import compile_brain
from phl_brains.__main__ import starter, write


def build(sprint=.62, lead=.42, push=1.35):
    if not (.25 <= sprint <= .95 and .15 <= lead <= .65 and .6 <= push <= 2.4):
        raise ValueError("Choose a sprint threshold, brake lead and push distance in the editor ranges.")
    recipe = json.loads(starter("edge"))
    recipe["name"] = "Wide Turn"
    sprint_rule, brake_rule, escape_rule, _ = recipe["rules"]
    sprint_rule["when"][2][1][2] = sprint
    brake_rule["when"][1][2][2][1] = lead
    escape_rule["when"][1][2] = push
    return compile_brain(json.dumps(recipe))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sprint", type=float, default=.62, help="Minimum energy, from .25 to .95")
    p.add_argument("--lead", type=float, default=.42, help="Brake lead in seconds, from .15 to .65")
    p.add_argument("--push", type=float, default=1.35, help="Push distance in metres, from .6 to 2.4")
    p.add_argument("--out", type=Path, default=Path("wide-turn.brain.json"))
    args = p.parse_args()
    try:
        write(args.out, build(args.sprint, args.lead, args.push).canonical)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
