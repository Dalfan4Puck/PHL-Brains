"""Build Gather Lines from Gather. Standard library only.

    python -m research.line_pickup.make_lines
    python -m research.line_pickup.make_lines --reach

It writes local/lines/gather-lines.brain.json, the same bytes as the file in this folder. With --reach it also
writes Gather Reach, which uses the new hands when the skater is alone too. That one is only a cheap test in 1v1.
"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import json

from phl_brains import compile_brain

HERE = Path(__file__).resolve().parent
GATHER = HERE.parents[1] / "examples" / "gather.brain.json"

# Gather uses memory cells 0 to 4: the last heading (0, 1), a pause after having the puck (2), the last stick angles (3, 4).
ALONE = [">", "mate1.distance", 105]                    # a missing teammate reads 120 metres
MINE = "mem.5"                                          # our new cell: 1 while the loose puck is his
SKATE = 4                                               # Gather's rule in which the network skates
HANDS = 5                                               # Gather's rule with one fixed stick pose
TURNING = ["*", 30, ["-", ["*", "mem.0", "attack_ahead"], ["*", "mem.1", "attack_right"]]]      # radians per second


def every(*conditions):
    """All of them, as a balanced tree, because a brain may only be 12 levels deep."""
    if len(conditions) == 1:
        return conditions[0]
    half = len(conditions) // 2
    return ["and", every(*conditions[:half]), every(*conditions[half:])]


def mine():
    """Whose puck is it? Once it is his, the limits are a little wider, so the answer does not flicker."""
    def to_net(goal):
        return ["hypot", ["-", "puck.right", goal + ".right"], ["-", "puck.ahead", goal + ".ahead"]]

    mates = ["min", "mate1.puck_gap", ["min", "mate2.puck_gap", "mate3.puck_gap"]]
    return every(
        ["<", ["+", "puck.distance", ["-", 1.0, ["*", 0.7, MINE]]], mates],         # nearer than mates by 1 m, then 0.3 m
        ["<", "puck.distance", ["min", ["+", 7.0, MINE], ["+", "threat", 3.0]]],    # within 7 m, no rival far ahead of him
        [">", ["min", "threat", "mate_gap"], 0.7],                                  # no skater has it
        [">", ["min", "goalie.puck_gap", "our_goalie.puck_gap"], 1.5],              # no goalie has it
        ["<", "puck.height", 0.6],
        ["<", "puck.speed", ["+", 7.5, MINE]],
        [">", ["min", to_net("goal"), to_net("own_goal")], 2.2],                    # not against the frame of a net
    )


def hands(low, close):
    """Two rules. The first parks the spot where the puck will be, seen from the top hand, in the two wrist outputs
    (metres times 20). The second turns it into angles, at most 5 and 7 degrees per decision.
    Far from the puck the spot is Gather's ready pose: 51 degrees down, 12 to the stick side."""
    drift_right = ["-", ["-", "puck.vr", "vr"], ["*", TURNING, "puck.ahead"]]
    drift_ahead = ["+", ["-", "puck.vf", "vf"], ["*", TURNING, "puck.right"]]
    right = ["+", ["+", "puck.right", ["*", 0.07, drift_right]], ["*", 0.5, "hand"]]
    ahead = ["-", ["+", "puck.ahead", ["*", 0.07, drift_ahead]], ["+", 0.3, ["*", 0.024, "vf"]]]

    def ease(cell, name, goal, most):
        last = ["if", "time", "mem." + cell, "base." + name]
        return ["+", last, ["clip", ["-", goal, last], -most, most]]

    down = ["-", 95.5, ["*", 1.465, ["hypot", "out.yaw", "out.pitch"]]]
    across = ["*", 57.29578, ["atan2", "out.yaw", "out.pitch"]]
    return [
        {"when": low, "set": {"yaw": ["if", close, ["*", 20, right], ["*", 6.31531, "hand"]],
                              "pitch": ["if", close, ["*", 20, ahead], 29.71123]}},
        {"when": low, "set": {"roll": 0, "pitch": ease("3", "pitch", ["clip", down, 37, 66], 5),
                              "yaw": ease("4", "yaw", across, 7)}},
    ]


def build(gather, name, as_gather_when_alone):
    """as_gather_when_alone leaves play without teammates as it is."""
    def alone(yes, no):
        return ["if", ALONE, yes, no] if as_gather_when_alone else no

    d = deepcopy(gather)
    d["name"] = name
    has_it = ["and", "close_control", ["<", "stick.gap", alone(9, 0.4)]]            # hand back at 0.40 m
    d["memory"]["5"] = mine()
    d["memory"]["2"] = ["if", has_it, 9, ["max", 0, ["-", "mem.2", 1]]]
    on = every(["max", ALONE, MINE], ["<", "puck.speed", 8.5], ["not", "fallen"], ["not", has_it], ["<", "mem.2", 0.5])
    d["rules"][SKATE]["when"] = on
    # No sliding near the puck
    d["rules"][SKATE]["set"]["pivot"] = ["and", [">=", "net.3", 0], [">", "puck.distance", alone(0, 3.5)]]
    low = every(on, ["<", "puck.height", 0.42], [">", "threat", alone(1.4, 0.7)])
    near = ["<", "puck.distance", 5]
    d["rules"][HANDS:HANDS + 1] = hands(low, ["and", near, ["not", ALONE]] if as_gather_when_alone else near)
    return d


def main():
    ask = ArgumentParser(description=__doc__.splitlines()[0])
    ask.add_argument("--gather", type=Path, default=GATHER)
    ask.add_argument("--out", type=Path, default=Path("local/lines"))
    ask.add_argument("--reach", action="store_true", help="also write Gather Reach, for a test in 1v1")
    a = ask.parse_args()
    gather = json.loads(a.gather.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    for name, as_gather in (("Gather Lines", True), ("Gather Reach", False))[:1 + a.reach]:
        blob = json.dumps(build(gather, name, as_gather), separators=(",", ":")).encode() + b"\n"
        path = a.out / (name.lower().replace(" ", "-") + ".brain.json")
        path.write_bytes(blob)
        published = HERE / path.name
        same = published.exists() and published.read_bytes() == blob
        print(path, compile_brain(blob).digest, "same bytes as the published file" if same else "")


if __name__ == "__main__":
    main()
