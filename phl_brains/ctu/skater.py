"""Map visible rink measurements to one skater's bounded, data-only policy."""

import math
from collections import deque

import numpy as np

from phl_brains import CONTROLS, FIELDS, MEMORY

from .geometry import NET, blade, board, body_axes, flat

SLOTS = (0, 5)
LAG = 3


def view(b, previous, puck, role, slot, controls, t, ticks):
    """The skater and puck are current. Other bodies and sticks lag by 100 ms."""
    if slot not in SLOTS or role[slot] != 1 or int(b[slot, 0]) != (1 if slot == 0 else -1):
        raise ValueError("Only the designated forward can receive an entry")
    me = b[slot]
    side = int(me[0])
    origin = flat(me[4:7])
    right, ahead = body_axes(me[None])
    axes = np.stack((right[0] * me[1], ahead[0]))
    velocity = flat(me[11:14])
    disk, vdisk = puck[:3], puck[3:6]
    tip, vtip = blade(me[None])
    tip, vtip = tip[0], vtip[0]
    surface, normal = board(origin[None])

    def local(v):
        return axes @ v

    def position(v):
        d = v - origin
        return (*local(d), np.linalg.norm(d))

    def norm(v):
        return np.linalg.norm(v)

    gap = norm(disk - tip)
    vr, vf = local(velocity)
    stick_r, stick_f = local(flat(tip) - origin)
    svr, svf = local(flat(vtip))
    delta = flat(disk) - origin
    approach = np.dot(delta, velocity - flat(vdisk)) / max(0.05, norm(delta))
    s = dict(
        time=t / 30,
        remaining=(ticks - t) / 30,
        speed=norm(velocity),
        vr=vr,
        vf=vf,
        stamina=me[17],
        sprinting=me[19],
        sliding=me[20],
        stopping=me[21],
        fallen=me[3],
        hand=me[1],
        x=origin[0] * side,
        z=origin[1] * side,
        attack_right=axes[0, 1] * side,
        attack_ahead=axes[1, 1] * side,
        close_control=gap < 0.88 and norm(velocity - flat(vdisk)) < 8.0 and disk[1] < 0.5,
    )
    s.update(
        {
            "puck.height": disk[1],
            "puck.rise": vdisk[1],
            "puck.speed": norm(flat(vdisk)),
            "puck.closing": approach,
            "stick.right": stick_r,
            "stick.ahead": stick_f,
            "stick.height": tip[1],
            "stick.vr": svr,
            "stick.vf": svf,
            "stick.gap": gap,
            "wall.distance": surface[0],
            "wall.closing": velocity @ normal[0],
        }
    )
    s["wall.right"], s["wall.ahead"] = local(normal[0])
    s["puck.vr"], s["puck.vf"] = local(flat(vdisk))
    for name, pos in (("goal", [0.0, side * NET]), ("own_goal", [0.0, -side * NET]), ("puck", flat(disk))):
        s[name + ".right"], s[name + ".ahead"], s[name + ".distance"] = position(pos)
    # Sort players by distance to our forward. The stable tie order is roster order.
    distances = np.linalg.norm(flat(previous[:, 4:7]) - origin, axis=1)
    mates, rivals = [], []
    for i in np.argsort(distances, kind="stable"):
        if i == slot or previous[i, 2] or not previous[i, 0]:
            continue
        (mates if previous[i, 0] == side else rivals).append(int(i))
    # In small games use an out-of-rink distance for empty sensor slots.
    # Never report a nonexistent skater standing at centre ice.
    from phl_brains.sensors import PEOPLE, PERSON

    for name in PEOPLE:
        for field in PERSON:
            s[name + "." + field] = 120.0 if field in ("distance", "stick_gap", "puck_gap") else 0.0
    sticks = blade(previous)[0]
    others = [
        *(("mate" + str(j), i) for j, i in enumerate(mates, 1)),
        *(("rival" + str(j), i) for j, i in enumerate(rivals, 1)),
        ("goalie", 9 - slot),
        ("our_goalie", 4 + slot),
    ]
    for name, i in others:
        z = previous[i]
        if not z[0]:
            continue
        xy, v = flat(z[4:7]), flat(z[11:14])
        r, f, d = position(xy)
        dr, df = local(v)
        sr, sf = local(flat(sticks[i]) - origin)
        values = dict(
            right=r,
            ahead=f,
            distance=d,
            speed=norm(v),
            vr=dr,
            vf=df,
            stick_right=sr,
            stick_ahead=sf,
            stick_gap=norm(sticks[i] - disk),
            puck_gap=norm(xy - flat(disk)),
            fallen=z[3],
            forward=role[i] == 1,
        )
        s.update((name + "." + k, v) for k, v in values.items())
    s["pressure"] = distances[rivals[0]] if rivals else 120.0
    s["threat"] = min((norm(sticks[i] - disk) for i in rivals), default=120.0)
    s["mate_gap"] = min((norm(sticks[i] - disk) for i in mates), default=120.0)
    s.update(("base." + k, v) for k, v in zip(CONTROLS, controls[:8], strict=True))
    if s.keys() != set(FIELDS):
        raise ValueError("Mismatched SDK fields")
    return {k: float(v) for k, v in s.items()}


class Pair:
    """Install two entries after house decisions. No entry sees the other's actions."""

    def __init__(self, play, brains, ticks):
        if len(brains) != (1 if play.solo else 2) or not 1 <= ticks <= 900:
            raise ValueError("Invalid pairing")
        self.brains = tuple(brains)
        self.roles = play.roles.copy()
        self.lag = deque(play.b[-LAG - 1 : -1].copy(), maxlen=LAG)
        if len(self.lag) != LAG:
            raise ValueError("Missing public history")
        self.ticks = ticks
        self.memory = [(0.0,) * MEMORY, (0.0,) * MEMORY]
        self.changed = [0, 0]
        self.triggered = [0, 0]
        self.n = 0

    def apply(self, frame, commands, wrists, t, record=None):
        if t != self.n or t >= self.ticks or int(frame.f[0]) != t:
            raise ValueError("Missing or duplicate observation")
        out = commands.copy()
        updates = {i: np.asarray(p).copy() for i, p in wrists.items()}
        for j, slot in enumerate(SLOTS[: len(self.brains)]):
            observed = view(
                frame.b, self.lag[0], frame.f[4:10], self.roles, slot, commands[slot], t, self.ticks
            )
            decision = self.brains[j].step(observed, self.memory[j])
            self.memory[j] = decision.memory
            self.triggered[j] += int(bool(decision.fired))
            if record is not None:
                record(j, observed, decision)
            altered = False
            for index, name in enumerate(CONTROLS):
                if name not in decision.assigned:
                    continue
                val = decision.controls[name]
                if not math.isfinite(val):
                    raise ValueError("Non-finite action")
                out[slot, index] = val
                if index >= 5 and slot in updates:
                    wrist = updates[slot]
                    wrist[:, index - 5] = val
                    altered |= not np.array_equal(wrist, wrists[slot])
            self.changed[j] += int(altered or not np.array_equal(out[slot], commands[slot]))
        self.lag.append(frame.b.copy())
        self.n += 1
        return out, updates
