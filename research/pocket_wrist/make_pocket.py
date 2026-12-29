"""Put a small learned wrist into Cradle's file: one network for the pickup and for the hands with the puck. Standard library only.

    python -m research.pocket_wrist.make_pocket                        the four files, the same bytes as in this folder
    python -m research.pocket_wrist.make_pocket teams inside           one of them

"teams" is for games with teammates, "alone" for 1v1. The feet with the puck are those of research/approach/make_feet.py.
The network has 32 inputs. With a loose puck it gets what Gather's pickup reads, and the rest is zero. With the puck at the
stick it also sees the blade, the last arm and the net. weights.json holds what train.py learned.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

from phl_brains import compile_brain
from research.approach import make_feet
from research.cradle_lines import make_cradle_lines as lines

HERE = Path(__file__).resolve().parent
FILES = "none", "inside"
CLOSE, LOW, CARRY = 1.45, .42, 22           # the wrist works with the puck this near the blade, this low, and this far from the net
NOTCH, PITCH, YAW = 1, 11.5, 17             # the most that the arm may change in one decision
OUT = 20                                    # on the way out the house player's arm is held to the same limits, down to this distance
EASY, ROOM = 7, .7                          # as in Cradle Lines: to a loose puck the stick goes without haste, and only if no rival blade is this near
# Memory: 0 the last heading, 2 the pause after having the puck, 3, 4 and 6 the last roll, pitch and yaw, 5 whether the puck is his,
# 7 the switch for a shot rule. Alone, cell 5 says how far to skate beside the puck. Cell 1 is free. In the first decision of a shift
# nobody knows the last arm. The house player has it then, and our limits count from there. drill.py fills the cells before the start.
HAD, ROLL, UP, SIDE, SWITCH = "mem.2", "mem.3", "mem.4", "mem.6", "mem.7"
add, sub, mul, side, every = lines.add, lines.sub, lines.mul, lines.side, lines.every


def held(x):
    """x with the puck, 0 without."""
    return ["if", HAD, x, 0]


def inputs(pickup):
    """17 for the pickup, as they were, then the blade, and then what only the wrist needs. The last one says where the puck
    really is, for the arm: alone, the feet see it shifted to the side."""
    return [*pickup, side("stick.right"), "stick.ahead", HAD, *(held(x) for x in (
        side(ROLL), UP, side(SIDE), side("stick.vr"), "stick.vf", "stick.height", "stick.gap", "puck.height", "puck.rise",
        side(["atan2", "goal.right", "goal.ahead"]), side("wall.right"))), ["if", HAD, "wall.distance", side("puck.right")]]


def within(x, last, by):
    """x, but no further from the last arm than the limit."""
    return ["clip", x, sub(last, by), add(last, by)]


def build(players="teams", feet="none", network=None):
    """network: layers for the 32 inputs, as in weights.json. Outputs 0-4 are the pickup's feet and 5-7 move the arm with the puck.
    8 and 9 are pitch and yaw on the way to a loose puck."""
    old = make_feet.named(feet, players)
    names = [r for r in make_feet.RULES if players == "teams" or r not in ("reach", "ease")]
    rule = dict(zip(names, old["rules"]))
    pickup, memory = old["network"]["inputs"], old["memory"]
    if players == "alone":                                          # cell 4 moves to cell 5
        beside = memory.pop("4")                                    # and is 0 with the puck, so that the wrist sees where it is
        beside[2][2] = ["and", beside[2][2], ["not", ["or", "close_control", [">", HAD, lines.PAUSE]]]]
        memory["5"] = beside
        pickup = json.loads(json.dumps(pickup).replace('"mem.4"', '"mem.5"'))
    memory.update({"3": "out.roll", "4": "out.pitch", "6": "out.yaw"})
    chase = rule["go"]["when"]
    ours = [">", "mem.5", SWITCH] if players == "teams" else ["<", add("fallen", SWITCH), .5]
    far, low = [">", "goal.distance", CARRY], ["<", "puck.height", LOW]

    # The brake key is a flag while these rules run. At 1 the arm is ours, and the rule "smooth" holds it to the limits.
    roll, up, turn = (["clip", f"net.{k}", -1, 1] for k in (5, 6, 7))
    carry = {"when": every(ours, HAD, far, low, ["<", "stick.gap", CLOSE]), "set": {
        "roll": add(ROLL, side(roll)), "pitch": add(UP, mul(PITCH, up)), "yaw": add(SIDE, side(mul(YAW, turn)))}}
    to_it = {"when": every("time", chase, low, [">", "threat", ROOM]), "set": {
        "roll": 0, "pitch": mul(50, "net.8"), "yaw": within(side(mul(50, "net.9")), SIDE, EASY), "brake": 1}}
    smooth = {"when": ["and", "time", ["or", "out.brake", ["and", HAD, [">", "goal.distance", OUT]]]], "set": {
        "roll": within("out.roll", ROLL, NOTCH), "pitch": within("out.pitch", UP, PITCH), "yaw": within("out.yaw", SIDE, YAW)}}
    old["rules"] = [{"set": {"brake": 0}}, to_it, carry, smooth, {"set": {"brake": "base.brake"}},
                    *(rule[k] for k in ("sprint", "feet", "wall", "stuck", "tired", "go"))]
    network = network or json.loads((HERE / "weights.json").read_text(encoding="utf-8"))
    old["network"] = dict(inputs=inputs(pickup), layers=network)
    old["name"] = "Pocket Turn" if feet != "none" else "Pocket"
    return old


def nodes(brain):
    """How many of the 512 expression nodes a file uses."""
    def count(x):
        return sum(map(count, x)) if isinstance(x, list) else sum(map(count, x.values())) if isinstance(x, dict) else 1
    return count(brain["network"]["inputs"]) + count(brain["rules"]) + count(brain["memory"]) + sum("when" not in r for r in brain["rules"])


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("players", nargs="?", choices=make_feet.FORMATS, help="Default: both")
    ask.add_argument("feet", nargs="?", choices=FILES, help="Default: both")
    args = ask.parse_args()
    folder = Path("local/pocket")
    folder.mkdir(parents=True, exist_ok=True)
    for players in [args.players] if args.players else make_feet.FORMATS:
        for feet in [args.feet] if args.feet else FILES:
            brain = build(players, feet)
            text = json.dumps(brain, separators=(",", ":")) + "\n"
            name = f"{players}-{feet}.brain.json"
            (folder / name).write_text(text, encoding="utf-8", newline="\n")
            same = (HERE / name).is_file() and text.encode() == (HERE / name).read_bytes()
            print(folder / name, compile_brain(text).digest, nodes(brain), "nodes,", "same bytes as here" if same else "differs from the file here")


if __name__ == "__main__":
    main()
