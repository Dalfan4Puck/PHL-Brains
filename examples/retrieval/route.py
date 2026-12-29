"""Feed a goal-aware approach point to an existing neural pickup controller."""

import json
from argparse import ArgumentParser
from pathlib import Path

from phl_brains import compile_brain


def route(actor, name="Route", width=2.70, first=5.5, last=3.6, advance=4.7, near=1.25, *, bend=False):
    # Horizontal coordinates normalized to the attacking team. "depth" increases
    # toward the end boards at either end. No labels from a recorded shift.
    pose = actor["memory"]
    actor["name"] = name

    def plus(a, b):
        return ["+", a, b]

    def sub(a, b):
        return ["-", a, b]

    def mul(a, b):
        return ["*", a, b]

    def cond(a, b, c):
        return ["if", a, b, c]

    def norm(a):
        return ["abs", a]

    def sign(a):
        return cond([">", a, 0], 1, -1)

    def more(a, b):
        return [">", a, b]

    def less(a, b):
        return ["<", a, b]

    def both(a, b):
        return ["and", a, b]

    def either(a, b):
        return ["or", a, b]

    r, f = "attack_right", "attack_ahead"
    x, z = "x", "z"
    px = plus(x, sub(mul(f, "puck.right"), mul(r, "puck.ahead")))
    pz = norm(plus(z, plus(mul(r, "puck.right"), mul(f, "puck.ahead"))))
    ax, az = norm(x), norm(z)
    end = sign(z)
    net = 40.72
    if bend:
        # Bend keeps the board braking rule and both pickup rules.
        # Remove the three other overrides to stay within the same node budget.
        actor["rules"] = actor["rules"][1:2] + actor["rules"][4:]
        # ±1 crosses the goal line, ±2 goes across the face or back of the cage.
        # The sign distinguishes the front and back paths.
        # With the puck level with the goal, go across the front or behind
        # the cage, on the same side that the skater is already on.
        behind = more(pz, net + 0.95)
        front = less(pz, net - 0.96)
        across = both(
            less(mul(x, px), 0), both(less(norm(sub(pz, net)), 1.12), less(norm(sub(az, net)), 3.25))
        )
        obstacle = both(both(more(az, net - 10), less(ax, 6.7)), less(norm(px), 6.1))
        state = cond(
            across,
            mul(2, sign(sub(az, net))),
            cond(behind, less(az, net + near), cond(both(front, more(az, net - 0.88)), -1, 0)),
        )
        pose["7"] = cond(obstacle, state, 0)
        lateral = more(norm("mem.7"), 1.5)
        inside = less(ax, width)
        aim = cond(lateral, -2.8, cond(inside, first, last))
        tx = sub(mul(sign(x), aim), x)
        depth = mul(sign("mem.7"), cond(lateral, 3.8, cond(inside, -1.9, advance)))
        tz = mul(end, sub(plus(net, depth), az))
        pose["5"] = plus(mul(f, tx), mul(r, tz))
        pose["6"] = sub(mul(f, tz), mul(r, tx))
        enabled = norm("mem.7")
    else:
        # If obstructed, head around the nearer outside post. Leave space for
        # the stick between the skates and the target. Use the real puck again
        # once both player and puck are on the same side of the cage.
        behind = more(pz, net + 0.70)
        front = less(pz, net - 0.58)
        cross = either(both(behind, less(az, net + near)), both(front, more(az, net - 0.88)))
        obstacle = both(both(more(az, net - 10), less(ax, 5.35)), both(less(norm(px), 5.5), cross))
        # A first point wide of the crease and a second point behind the post.
        # The network chooses all movement commands.
        inside = less(ax, width)
        tx = sub(mul(sign(x), cond(inside, first, last)), x)
        depth = cond(inside, cond(behind, -1.98, 1.80), cond(behind, advance, -advance))
        tz = mul(end, sub(plus(net, depth), az))
        pose["5"] = plus(mul(f, tx), mul(r, tz))
        pose["6"] = sub(mul(f, tz), mul(r, tx))
        pose["7"] = obstacle
        enabled = "mem.7"
    # Project a temporary target into our local frame. It arrives a decision later.
    # Outside a crossing the original puck observations pass through unchanged.
    lookup = {
        "puck.right": "mem.5",
        "puck.ahead": "mem.6",
        "puck.distance": ["hypot", "mem.5", "mem.6"],
        "puck.vr": 0,
        "puck.vf": 0,
        "puck.closing": "vf",
    }

    def guide(v):
        if isinstance(v, list):
            return [guide(child) for child in v]
        if v in lookup:
            return cond(enabled, lookup[v], v)
        return v

    actor["network"]["inputs"] = guide(actor["network"]["inputs"])
    return actor


def build(*, bend=False):
    source = Path(__file__).resolve().parents[1] / "gather.brain.json"
    actor = route(json.loads(source.read_bytes()), name="Bend" if bend else "Route", bend=bend)
    return compile_brain(json.dumps(actor, allow_nan=False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bend", action="store_true", help="Cross level with the net too.")
    a = parser.parse_args()
    player = build(bend=a.bend)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as f:
        f.write(player.canonical + b"\n")
    print(player.digest)


if __name__ == "__main__":
    main()
