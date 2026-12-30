"""Two unplayed league files that carry the puck closer to the net than Pocket 2. Standard library only.

    python -m research.pocket_three.make_pocket_three            writes both files into local/pocket-three

carry   Pocket 2 with its own wrist down to 12 metres from the net instead of 22. Nothing else is new.
lend    Pocket 2 with its own wrist all the way. The house player gets the stick only when he decides about the puck,
        near the net, and he keeps it for the whole swing if he swings.
"""
from pathlib import Path
import json

from phl_brains import compile_brain
from research.pocket_two import make_pocket_two
from research.pocket_wrist import make_pocket as pocket

CLOCK = "mem.7"
BEAT = 47.1239                      # 15 pi: the sine and cosine of BEAT * time come back every fourth decision
REST = 12                           # with the puck in reach he decides every 12th decision, and after a swing he waits 7 more
SWING = 9                           # degrees in one decision. When his wish moves faster than that, it is a swing
add, sub, mul, every = pocket.add, pocket.sub, pocket.mul, pocket.every


def swap(x, old, new, times):
    """x with old replaced by new, and exactly so many of them."""
    text, a = json.dumps(x), json.dumps(old)
    if text.count(a) != times:
        raise ValueError("make_pocket.py has other rules now")
    return json.loads(text.replace(a, json.dumps(new)))


def carry(line=12):
    brain = make_pocket_two.build("alone", "inside")
    rules = brain["rules"]
    rules[2] = swap(rules[2], [">", "goal.distance", pocket.CARRY], [">", "goal.distance", line], 1)
    rules[3] = swap(rules[3], [">", "goal.distance", pocket.OUT], [">", "goal.distance", min(line, pocket.OUT)], 1)
    brain["name"] = "Pocket 3 Carry"
    return brain


def lend(zone=20, ahead=.6, give=5):
    """zone: he may shoot from this near. ahead: the net is in front of him by more than this share of the distance.
    give: he keeps the stick for so many decisions when he does not swing.

    Memory 7 counts. give to 1: the stick is lent. 6 more when his wish moves like a swing. Below 0: we wait for his next decision."""
    brain = make_pocket_two.build("alone", "inside")
    brain["rules"] = swap(brain["rules"], ["<", add("fallen", CLOCK), .5], ["not", ["max", "fallen", CLOCK]], 4)
    brain["rules"][2] = swap(brain["rules"][2], [">", "goal.distance", pocket.CARRY], [">", "goal.distance", 0], 1)
    wish = ["hypot", ["-", "base.yaw", pocket.SIDE], ["-", "base.pitch", pocket.UP]]
    decides = ["and", [">", CLOCK, -.5], ["and", "close_control", [">", ["cos", mul(BEAT, "time")], .5]]]
    near = ["and", ["<", "goal.distance", zone], [">", "goal.ahead", mul(ahead, "goal.distance")]]
    his = ["if", ["and", ["<", CLOCK, give - .5], [">", wish, SWING]], add(CLOCK, REST - 1 - give),
           ["if", [">", CLOCK, 1.5], sub(CLOCK, 1), give + 1 - REST]]
    brain["memory"]["7"] = ["if", [">", CLOCK, 0], his, ["if", decides, ["if", near, give, 1 - REST], ["min", 0, add(CLOCK, 1)]]]
    brain["name"] = "Pocket 3 Lend"
    return brain


def main():
    folder = Path("local/pocket-three")
    folder.mkdir(parents=True, exist_ok=True)
    for name, brain in (("carry", carry()), ("lend", lend())):
        text = json.dumps(brain, separators=(",", ":")) + "\n"
        (folder / f"{name}.brain.json").write_text(text, encoding="utf-8", newline="\n")
        print(folder / f"{name}.brain.json", compile_brain(text).digest, pocket.nodes(brain), "nodes of 512")


if __name__ == "__main__":
    main()
