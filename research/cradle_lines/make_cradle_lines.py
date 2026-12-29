"""Build Cradle Lines from Gather: the pickup of Gather Lines and the carry of Cradle in one file. Standard library only.

    python -m research.cradle_lines.make_cradle_lines

It writes local/cradle-lines/cradle-lines.brain.json, the same bytes as the file in this folder. Gather's network keeps its weights. The scales of its inputs are moved into the weights, so the
same numbers come out with fewer expression nodes. Nothing depends on the clock, the start or a place on the ice.
"""
from copy import deepcopy
from pathlib import Path
import json

from phl_brains import compile_brain

HERE = Path(__file__).resolve().parent
GATHER = HERE.parents[1] / "examples" / "gather.brain.json"

SIDE = .47                                  # Cradle: without teammates the feet bring the puck this far to the stick side
NET = 22                                    # closer to the net than this the house player has stick and feet, so he can shoot
REACH, RIVAL = 2.9, 1.25                    # Cradle's hands: the puck this close, no rival blade closer to it than this
FOREHAND, BACKHAND, LEAD = .8, .15, .5      # where the puck should ride on either face, and how much of the push stays forward
PULL, SLIP, NOTCH = 1.7, .5, 2
TURN, CURL, ROOM, KEEN = 1.2, 1.6, 1.7, 8   # Cradle's feet
RIDE, DROP = .3, -.15
WAIT = 8                                    # decisions before the chase starts again
PAUSE = 9                                   # one decision of waiting counts 9, more than any puck speed that starts a chase
# Memory: 0 the last heading, 2 the pause after having the puck, 3 the face of the blade, 4 how far to skate beside the puck,
# 5 whether the puck is his, 6 the last yaw. Cell 1 is free. Nothing here writes cell 7. It is the switch for a shot rule: at 1
# our hands and feet with the puck are off in the same decision, the pickup one decision later, and the house player has the
# skater. Gather's four short rules for sprinting, the boards, being stuck and being tired stay on.
HEAD, HAD, FACE, BESIDE, OURS, YAW, SWITCH = (f"mem.{i}" for i in (0, 2, 3, 4, 5, 6, 7))


def add(a, b): return ["+", a, b]
def sub(a, b): return ["-", a, b]
def mul(a, b): return ["*", a, b]
def side(k): return mul("hand", k)


def every(*x):
    return x[0] if len(x) == 1 else ["and", every(*x[:len(x) // 2]), every(*x[len(x) // 2:])]


ALONE = [">", "mate1.distance", 105]                                                        # a missing teammate reads 120
TURNING = mul(30, ["sin", sub(HEAD, ["atan2", "attack_right", "attack_ahead"])])            # radians per second
PUCK = side("puck.right")


def only_with_mates(x):
    """The value x, but far above it when he has no teammates. Teammates are never 100 m away."""
    return ["max", x, sub("mate1.distance", 100)]


def network(net):
    """The same network with plainer inputs. Old input k = scale * new input, so the scale goes into the weights."""
    net = deepcopy(net)
    b = sub("puck.right", BESIDE)
    way = ["atan2", b, "puck.ahead"]
    far = ["hypot", b, "puck.ahead"]
    new = [side(b), "puck.ahead", side(["sin", way]), ["cos", way], far, ["min", far, 4.78],
           ["atan2", add(side(b), .43), sub("puck.ahead", .25)], side("vr"), "vf", side(TURNING[2]), side("puck.vr"), "puck.vf", "puck.closing",
           "stamina", "sprinting", "sliding", "stopping"]
    first = net["layers"][0]
    rows, bias = [], []
    for w, c in zip(first["weights"], first["bias"]):
        r = [w[0] / 7, w[1] / 7, w[2], w[3], w[4] / 9, w[5] / 2, w[6] / 1.6, w[7] / 3 + w[13] / 6, w[8] / 6 + w[14] / 6, w[9] * 15,
             w[10] / 6 - w[13] / 6, w[11] / 6 - w[14] / 6, w[12] / 6, *w[15:19]]
        rows.append([float(f"{v:.13g}") for v in r])
        bias.append(float(f"{c - .89 * w[5]:.13g}"))
    first["weights"], first["bias"] = rows, bias
    last = net["layers"][-1]
    last["bias"] = [last["bias"][0], last["bias"][1], *(v + .5 for v in last["bias"][2:])]  # the switch point of a key is 0.5
    net["inputs"] = new
    return net


def mine():
    """Gather Lines: is this loose puck his? Once it is, the limits are a little wider. New: no speed limit while he carries it."""
    def to_net(goal):
        return ["hypot", sub("puck.right", goal + ".right"), sub("puck.ahead", goal + ".ahead")]
    mates = ["min", "mate1.puck_gap", ["min", "mate2.puck_gap", "mate3.puck_gap"]]
    return every(
        ["<", add("puck.distance", ["if", OURS, .3, 1]), mates],
        ["<", "puck.distance", ["min", add(7.0, OURS), add("threat", 3.0)]],
        [">", ["min", "threat", "mate_gap"], .7],
        [">", ["min", "goalie.puck_gap", "our_goalie.puck_gap"], 1.5],
        ["<", "puck.height", .6],
        ["<", "puck.speed", add(7.5, ["max", OURS, HAD])],
        [">", ["min", to_net("goal"), to_net("own_goal")], 2.2])


def build(gather, name="Cradle Lines"):
    d = dict(format=gather["format"], name=name, network=network(gather["network"]))
    sprint, wall, stuck, tired = deepcopy(gather["rules"][:4])
    wall["when"] = every(["<", "wall.distance", add(1.15, mul(.35, "wall.closing"))], [">", "wall.closing", 2])     # same without the max
    wall["set"]["drive"] = mul("base.drive", ["<=", "wall.ahead", .5])
    far = [">", "goal.distance", NET]
    chase = every(OURS, ["not", "close_control"], ["<", "puck.speed", sub(8.5, HAD)])

    # Hands. drive says that Cradle's hands are on, strafe that the waiting or reaching stick is on. The feet rules below replace both.
    live = ["<", SWITCH, OURS]                                                              # the switch works in the same decision
    near = every(live, ["<", "puck.height", .3], ["<", "puck.distance", REACH], [">", "threat", RIVAL], far, ["<", "puck.closing", 12])
    room = ["if", ALONE, ["if", ["<", "goal.distance", NET], 1.4, 999], .7]                 # alone, Gather's waiting stick is for the last 22 m
    wait = every(chase, ["<", "puck.height", .42], [">", "threat", room])
    flags = {"set": {"drive": near, "strafe": wait}}
    # The place for the blade, seen from the top hand, to the stick side and ahead, metres times 20
    spot = {"when": "out.drive", "set": {
        "yaw": mul(20, ["clip", add(PUCK, add(.5, mul(.06, FACE))), -1.1, 2.0]), "pitch": mul(20, ["clip", sub("puck.ahead", .35), -.3, 1.2])}}
    ready = {"when": "out.strafe", "set": {"yaw": 6.54188, "pitch": 30.77705}}              # 51 degrees down, 12 to the stick side
    will = add(side(add("puck.right", mul(.07, sub(sub("puck.vr", "vr"), mul(TURNING, "puck.ahead"))))), .5)
    reach = {"when": ["and", "out.strafe", ["<", only_with_mates("puck.distance"), 5]], "set": {
        "yaw": mul(20, will), "pitch": mul(20, add("puck.ahead", sub(mul(.07, "puck.vf"), add(.3, mul(.094, "vf")))))}}
    r, stick = ["hypot", "out.yaw", "out.pitch"], ["atan2", "out.yaw", "out.pitch"]
    place = ["if", [">", FACE, -.5], PULL / SLIP * FOREHAND, PULL / SLIP * BACKHAND]
    # atan2(PULL * (place - puck) - SLIP * slide, LEAD), all divided by SLIP
    push = ["atan2", sub(place, side(add(mul(PULL / SLIP, "puck.right"), sub("puck.vr", "vr")))), LEAD / SLIP]
    aim = {"when": ["max", "out.drive", "out.strafe"], "set": {
        "pitch": mul(114.6, ["atan2", ["sqrt", sub(50, r)], ["sqrt", add(50, r)]]),         # the angle whose cosine is r / 50
        "yaw": side(mul(57.3, stick)),
        "roll": side(mul(-NOTCH, add(mul(1.5708, FACE), sub(push, stick))))}}
    flat = {"when": "out.strafe", "set": {"roll": 0, "pitch": ["clip", "out.pitch", 37, 66]}}
    # With teammates the stick turns to the puck without haste, at most 7 degrees per decision, as in Gather Lines. Its limit on
    # pitch did not fit. Alone it goes there in one step, as in Cradle.
    ease = {"when": ["and", "out.strafe", ["<", "mate1.distance", 105]], "set": {"yaw": ["clip", "out.yaw", sub(YAW, 7), add(YAW, 7)]}}
    back = {"set": {"drive": "base.drive", "strafe": "base.strafe"}}

    # Feet with the puck, Cradle
    want = add(["clip", ["atan2", "goal.right", "goal.ahead"], -TURN, TURN], ["clip", mul(CURL, sub("puck.right", side(RIDE))), -ROOM, ROOM])
    feet = {"when": every(live, ["or", "close_control", HAD], far), "set": {
        "strafe": mul(KEEN, sub(want, TURNING)), "drive": [">", "puck.ahead", DROP], "brake": 0, "pivot": 0, "sprint": 0}}
    go = {"when": chase, "set": {"strafe": side("net.0"), "drive": "net.1", "sprint": "net.2", "brake": "net.4",
                                 "pivot": mul("net.3", [">", only_with_mates("puck.distance"), 3.5])}}
    d["rules"] = [flags, spot, ready, reach, aim, flat, ease, back, sprint, feet, wall, stuck, tired, go]

    # On which side of the line from the top hand through the blade does the puck lie?
    across = [">", add(side(sub(mul(sub("stick.ahead", .3), "puck.right"), mul("stick.right", sub("puck.ahead", .3)))), mul(.5, sub("stick.ahead", "puck.ahead"))), mul(.29, FACE)]
    d["memory"] = {"0": HEADING, "2": ["if", "close_control", PAUSE * WAIT, ["max", 0, sub(HAD, PAUSE)]], "3": ["if", across, -1, 1],
                   "4": side(mul(SIDE, [">", ["min", "goal.distance", sub("mate1.distance", 100 - NET + 5)], NET])),
                   "5": every(["<", add("fallen", SWITCH), .5], ["or", ALONE, mine()]), "6": "out.yaw"}
    return d


HEADING = ["atan2", "attack_right", "attack_ahead"]


def main():
    text = json.dumps(build(json.loads(GATHER.read_text(encoding="utf-8"))), separators=(",", ":")) + "\n"
    out = Path("local/cradle-lines/cradle-lines.brain.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    same = text.encode() == (HERE / "cradle-lines.brain.json").read_bytes()
    print(out, compile_brain(text).digest, "same bytes as the published file" if same else "differs from the published file")


if __name__ == "__main__":
    main()
