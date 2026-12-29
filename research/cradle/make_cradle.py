"""Build Cradle from Gather. Standard library only.

    python -m research.cradle.make_cradle

It writes local/cradle/cradle.brain.json, the same bytes as the file in this folder.
Gather's network and its weights stay. Every number below is a distance in metres, an angle in radians or a gain.
Nothing depends on the clock, the start or a place on the ice.
"""
from copy import deepcopy
from pathlib import Path
import json

from phl_brains import compile_brain

HERE = Path(__file__).resolve().parent
GATHER = HERE.parents[1] / "examples" / "gather.brain.json"

SIDE = .47          # the feet bring the puck this far to the stick side of the body, not to the middle
NET = 22            # closer to the net than this the house player has stick and feet, so he can shoot
REACH = 2.9         # the hands go to a puck this close
RIVAL = 1.25        # a rival blade closer to the puck than this: the house player has the stick
BEHIND, BESIDE = .05, .06                   # the blade aims this far behind the puck and this far to its own side of it
SPOT = (-1.6, 1.5), (0, 1.5)                # where the blade may go: side, ahead
FOREHAND, BACKHAND, LEAD = .8, .15, .5      # the side where the puck should ride on either face, and how much of the push stays forward
PULL, SLIP, NOTCH = 1.7, .5, 2              # how hard the face opens toward that side, against a puck that slides away, and how quickly
TURN, CURL, ROOM, KEEN = 1.2, 1.6, 1.7, 8   # turning to the net, curling after the puck, its limit, quickness
RIDE, DROP = .3, -.15                       # the feet keep the puck this far to the stick side, and stop pushing when it is behind this line
WAIT = 8            # decisions before the chase starts again after the puck has left


def add(a, b):
    return ["+", a, b]


def sub(a, b):
    return ["-", a, b]


def mul(a, b):
    return ["*", a, b]


def every(*x):
    return x[0] if len(x) == 1 else ["and", every(*x[:len(x) // 2]), every(*x[len(x) // 2:])]


def clip(v, low, high):
    return ["clip", v, low, high]


def side(k):
    """Toward the stick side, for either hand."""
    return mul("hand", k)


def build(gather):
    b = deepcopy(gather)
    b["name"] = "Cradle"
    sprint, wall, stuck, tired, chase = b["rules"][:5]
    alone = [">", "mate1.distance", 105], ["not", "fallen"]
    puck = side("puck.right")

    # The chase network looks at a spot beside the puck, so the puck arrives on the stick side. Cell 4 holds how far, and nothing near the net.
    beside = sub("puck.right", "mem.4")
    look = {"puck.right": beside, "puck.distance": ["hypot", beside, "puck.ahead"]}

    def swap(e):
        return [swap(x) for x in e] if isinstance(e, list) else deepcopy(look.get(e, e))

    b["network"]["inputs"] = [swap(e) for e in b["network"]["inputs"]]

    # Feet with the puck: turn to the net, but curl after the puck when it leaves its place.
    turning = mul(30, sub(mul("mem.0", "attack_ahead"), mul("mem.1", "attack_right")))
    want = add(clip(["atan2", "goal.right", "goal.ahead"], -TURN, TURN), clip(mul(CURL, sub("puck.right", side(RIDE))), -ROOM, ROOM))
    feet = dict(when=every(*alone, ["or", "close_control", [">", "mem.2", .5]], [">", "goal.distance", NET]),
                set=dict(strafe=clip(mul(KEEN, sub(want, turning)), -1, 1), drive=[">", "puck.ahead", DROP], brake=0, pivot=0, sprint=0))

    # Hands, first half: the spot behind the puck. out.yaw and out.pitch carry it to the second half, times 40.
    near = every(*alone, ["<", "puck.height", .3], ["<", "puck.distance", REACH],
                 [">", "threat", RIVAL], [">", "goal.distance", NET], ["<", "puck.closing", 12])
    spot = dict(when=near, set=dict(yaw=mul(40, clip(add(puck, mul(BESIDE, "mem.3")), *SPOT[0])), pitch=mul(40, clip(sub("puck.ahead", BEHIND), *SPOT[1]))))
    # Second half: the aim that puts the blade there, and the notch that opens the face toward where the puck should go.
    x, y = add(["/", "out.yaw", 40], .5), sub(["/", "out.pitch", 40], .3)
    reach, stick = ["hypot", x, y], ["atan2", x, y]
    place = ["if", [">", "mem.3", -.5], FOREHAND, BACKHAND]
    push = ["atan2", sub(mul(PULL, sub(place, puck)), mul(SLIP, side(sub("puck.vr", "vr")))), LEAD]
    aim = dict(when=near, set=dict(
        pitch=mul(57.3, ["atan2", ["sqrt", sub(6.25, mul(reach, reach))], reach]),
        yaw=side(mul(57.3, stick)),
        roll=side(clip(mul(-NOTCH, add(mul(1.5708, "mem.3"), sub(push, stick))), -4, 4))))

    # Near the net Gather's stick waits for the puck as before, so the house player can shoot at once.
    ease = dict(when=every(chase["when"], ["<", "goal.distance", NET], [">", "threat", 1.4], ["<", "puck.height", .42]),
                set=dict(pitch=51, yaw=side(12), roll=0))

    b["rules"] = [sprint, feet, wall, stuck, tired, chase, ease, spot, aim]
    # Cell 3: +1 when the puck lies on the forehand face, -1 on the backhand face. The line from the top hand through the blade decides.
    across = [">", mul(sub("stick.ahead", .3), add(puck, .5)), add(mul(add(side("stick.right"), .5), sub("puck.ahead", .3)), mul(.29, "mem.3"))]
    b["memory"] = {"0": "attack_right", "1": "attack_ahead",
                   "2": ["if", "close_control", WAIT, ["max", 0, sub("mem.2", 1)]], "3": ["if", across, -1, 1],
                   "4": ["if", [">", "goal.distance", NET], side(SIDE), 0]}
    return b


def main():
    text = json.dumps(build(json.loads(GATHER.read_text(encoding="utf-8"))), separators=(",", ":")) + "\n"
    out = Path("local/cradle/cradle.brain.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    same = text.encode() == (HERE / "cradle.brain.json").read_bytes()
    print(out, compile_brain(text).digest, "same bytes as the published file" if same else "differs from the published file")


if __name__ == "__main__":
    main()
