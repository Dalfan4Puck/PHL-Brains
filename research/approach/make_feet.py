"""Build Cradle Lines with other feet in the last metres before the 22 m line. Standard library only.

    python -m research.approach.make_feet                          the eight files that we compared
    python -m research.approach.make_feet teams short              one file

It writes to local/approach. "teams" is for games with teammates and "alone" for 1v1. Each leaves out what only the
other one needs. The pieces change nothing but the feet with the puck, from 30 m (36 m with "early") to 22 m from the
net. Memory cell 7 at 1 switches these feet off, as in Cradle Lines. None of the first pieces saved pucks in the pond.

"short" is the way people turn (sides.py): the puck settles, one hard turn to the net, then straight again. Memory cell 1
is its clock. Below 0 he is turning, above 0 it counts the decisions since the puck settled. A learned wrist can read it.

"inside" needs hands that hold the puck in a turn, such as Touch (examples/craft). With the net on his stick side he turns
to it at a steady pace and no longer curls after the puck. With the net on the other side he is Cradle.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

from phl_brains import compile_brain
from research.cradle_lines import make_cradle_lines as lines

FORMATS = "teams", "alone"
FILES = "none", "sprint", "free+net+early", "free+net+sprint"       # the first one is Cradle Lines itself
RULES = "flags spot ready reach aim flat ease back sprint feet wall stuck tired go".split()
START, EARLY = 30, 36       # metres from the net where the new feet begin, and where they begin with "early"
HARDER = 2                  # net: he turns to the net this many times as hard
LOOSE = .5                  # free: his feet follow the puck to the side half as much, and cancel less of that turn
SETTLED, LONGEST = 9, 12    # short: decisions with the puck before a turn, and the longest turn, 0.3 and 0.4 s
OFF, DONE = .44, .17        # radians: he turns when the net is 25 degrees off his nose or more, and stops at 10
FAR = 45                    # and only this close to the net, where we saw people do it
PACE, EAGER = 1., 3         # inside: radians per second at most, and how much of the angle he wants to close in a second
AHEAD = .5                  # sprint: only with the puck this far in front of him


def replace(x, known):
    """Put in what we know about the format, then drop what is always true or always false."""
    if isinstance(x, dict):
        return {k: replace(v, known) for k, v in x.items()}
    for old, new in known:
        if x == old:
            return new
    if not isinstance(x, list):
        return x
    x = [replace(v, known) for v in x]
    if x[0] == "if" and x[1] in (0, 1):
        return x[2] if x[1] else x[3]
    if x[0] == "or" and x[1] in (0, 1):
        return 1 if x[1] else x[2]
    if x[0] == "and" and 1 in x[1:]:
        return x[2] if x[1] == 1 else x[1]
    return x[1] if x[0] == "*" and x[2] == 1 else x


def cut(brain, players):
    """Leave out what this format never needs. The decisions stay those of Cradle Lines."""
    distance = lines.only_with_mates("puck.distance")
    if players == "teams":
        del brain["memory"]["4"]
        return replace(brain, [(lines.ALONE, 0), (["<", "mate1.distance", 105], 1), (distance, "puck.distance"),
                               (lines.sub("puck.right", lines.BESIDE), "puck.right")])
    brain["rules"] = [rule for name, rule in zip(RULES, brain["rules"]) if name not in ("reach", "ease")]
    del brain["memory"]["5"], brain["memory"]["6"]
    ready = ["<", lines.add("fallen", lines.SWITCH), .5]            # alone, every loose puck is his
    farther = ["min", "goal.distance", lines.sub("mate1.distance", 100 - lines.NET + 5)]
    return replace(brain, [(lines.ALONE, 1), (["<", lines.SWITCH, lines.OURS], ready), (lines.OURS, ready),
                           ([">", distance, 3.5], 1), (farther, "goal.distance")])


def build(gather, players="teams", pieces=()):
    """players: teams or alone. pieces: any of sprint, net, free and early, or one of onesided, short, inside."""
    if players not in FORMATS or not set(pieces) <= {"sprint", "net", "free", "early", "onesided", "short", "inside"}:
        raise ValueError("Choose teams or alone, and any of sprint, net, free, early, onesided, short and inside")
    if "onesided" in pieces:
        pieces = {*pieces, "net", "free", "early"}
    brain = lines.build(gather)
    feet = brain["rules"][RULES.index("feet")]["set"]
    close = ["<", "goal.distance", EARLY if "early" in pieces else START]
    if "onesided" in pieces:                                        # only while the net is on his stick side
        close = ["and", close, [">", lines.side("goal.right"), 0]]
    _, to_net, to_puck = feet["strafe"][2][1]                       # the two wishes that Cradle's feet add up
    if "net" in pieces:
        to_net[1] = lines.mul(["if", close, HARDER, 1], to_net[1])
    if "free" in pieces:
        to_puck[1][1] = ["if", close, LOOSE * lines.CURL, lines.CURL]
    if "sprint" in pieces:
        feet["sprint"] = ["and", close, [">", "puck.ahead", AHEAD]]
    if "short" in pieces:
        short_turns(brain, feet)
    if "inside" in pieces:
        want = ["clip", lines.mul(EAGER, ["atan2", "goal.right", "goal.ahead"]), -PACE, PACE]
        there = lines.every(carrying(), [">", lines.side("goal.right"), 0])
        feet["strafe"] = ["if", there, lines.mul(lines.KEEN, lines.sub(want, lines.TURNING)), feet["strafe"]]
    brain["name"] = "Cradle Turn" if {"short", "inside"} & {*pieces} else "Cradle Arrive" if pieces else "Cradle Lines"
    return json.loads(json.dumps(cut(brain, players)))


def carrying():
    """Is he where we saw people turn, 22 to 45 metres from the net?"""
    return ["<", ["abs", lines.sub("goal.distance", (lines.NET + FAR) / 2)], (FAR - lines.NET) / 2]


def short_turns(brain, feet):
    """Turn with the full key while the clock is below 0. Else his feet are those of Cradle."""
    clock, off = "mem.1", ["abs", ["atan2", "goal.right", "goal.ahead"]]
    feet["strafe"] = ["if", ["<", clock, 0], lines.mul(9, "goal.right"), feet["strafe"]]
    begin = lines.every([">=", clock, SETTLED], [">", off, OFF], carrying())
    turning = ["if", ["<", off, DONE], 0, lines.add(clock, 1)]
    settling = ["if", begin, -LONGEST, ["min", SETTLED, lines.add(clock, 1)]]
    brain["memory"]["1"] = ["if", ["not", "close_control"], 0, ["if", ["<", clock, 0], turning, settling]]


def named(file, players):
    """The brain for a name such as none or free+net+early."""
    gather = json.loads(lines.GATHER.read_text(encoding="utf-8"))
    return build(gather, players, () if file == "none" else file.split("+"))


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("players", nargs="?", choices=FORMATS, help="Default: both")
    ask.add_argument("pieces", nargs="?", help="Joined by +, or none. Default: the four that we compared")
    args = ask.parse_args()
    folder = Path("local/approach")
    folder.mkdir(parents=True, exist_ok=True)
    for players in [args.players] if args.players else FORMATS:
        for file in [args.pieces] if args.pieces else FILES:
            text = json.dumps(named(file, players), separators=(",", ":")) + "\n"
            out = folder / f"{players}-{file}.brain.json"
            out.write_text(text, encoding="utf-8", newline="\n")
            print(out, compile_brain(text).digest)


if __name__ == "__main__":
    main()
