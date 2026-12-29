"""Give the public skater the same field names and visibility delay as in 5v5."""
from math import acos, atan2, degrees, hypot

from ..sensors import CONTROLS
from .motion import boards, clamp, rotate
from .data import HZ

LAG = 3
NET = 40.25924


def roles(previous, focus):
    """No position labels are in the archive. Estimate roles once, at takeover."""
    forwards = set()
    for start, sign in ((0, 1), (5, -1)):
        by_depth = sorted(range(start, start + 4),
                          key=lambda i: (i != focus, -sign*previous[i].z))
        forwards.update(by_depth[:2])
    return forwards


def wrist(r, f, hand):
    """Approximate a low working blade at the requested local offset."""
    x, z = r - hand*.50, f - .30
    yaw = degrees(atan2(x, z))
    pitch = degrees(acos(min(1., hypot(x, z)/2.5)))
    return clamp(pitch, 28., 80.), clamp(yaw, -92.5, 92.5)


def pursuit(s):
    """A fixed public fallback. Every brain sees this same base player."""
    r, f = s["puck.right"], s["puck.ahead"]
    vr, vf = s["puck.vr"] - s["vr"], s["puck.vf"] - s["vf"]
    pitch, yaw = wrist(r+.07*vr, f+.07*vf, s["hand"])
    steer = r + .20*vr
    turn = 0 if abs(steer) < .8 else (1 if steer > 0 else -1)
    drive = 1 if f + .20*vf > 1.8 else 0
    return turn, drive, 0, 0, 0, 0, pitch, yaw


def observe(me, previous, puck, slot, hand, forwards, t, ticks):
    """Current player and puck, delayed bodies and blades. No labels or clip ID."""
    sign = 1 if slot < 5 else -1

    def axes(x, z):
        return rotate(me.fx, me.fz, x, z)

    def position(x, z):
        x, z = x-me.x, z-me.z
        return *axes(x, z), hypot(x, z)

    def gap(person):
        return hypot(person.bx-puck.x, person.by-puck.y, person.bz-puck.z)

    vr, vf = axes(me.vx, me.vz)
    clearance, nx, nz = boards(me.x, me.z)
    s = dict(time=t/HZ, remaining=(ticks-t)/HZ, speed=hypot(vr, vf), vr=vr, vf=vf,
             stamina=me.stamina, sprinting=me.sprint, sliding=me.pivot, stopping=me.brake,
             fallen=me.fallen, hand=hand, x=me.x*sign, z=me.z*sign,
             attack_right=-me.fx*sign, attack_ahead=me.fz*sign,
             close_control=int(gap(me)<.88 and hypot(me.vx-puck.vx, me.vz-puck.vz)<8
                               and puck.y < .5))
    for name, x, z in (("puck", puck.x, puck.z), ("goal", 0, sign*NET),
                       ("own_goal", 0, -sign*NET)):
        s[name+".right"], s[name+".ahead"], s[name+".distance"] = position(x, z)
    s["puck.vr"], s["puck.vf"] = axes(puck.vx, puck.vz)
    s["puck.height"], s["puck.rise"] = puck.y, puck.vy
    s["puck.speed"] = hypot(puck.vx, puck.vz)
    s["puck.closing"] = ((puck.x-me.x)*(me.vx-puck.vx)
                         + (puck.z-me.z)*(me.vz-puck.vz)) / max(.05, s["puck.distance"])
    s["stick.right"], s["stick.ahead"] = axes(me.bx-me.x, me.bz-me.z)
    s["stick.height"], s["stick.gap"] = me.by, gap(me)
    s["stick.vr"], s["stick.vf"] = axes(me.bvx, me.bvz)
    s["wall.distance"] = clearance
    s["wall.right"], s["wall.ahead"] = axes(nx, nz)
    s["wall.closing"] = nx*me.vx + nz*me.vz

    def distance(i):
        return hypot(previous[i].x-me.x, previous[i].z-me.z)

    own = 0 if sign == 1 else 5
    mates = sorted((i for i in range(own, own+4) if i != slot), key=distance)
    rivals = sorted(range(5-own, 9-own), key=distance)
    names = [("mate"+str(j), i) for j, i in enumerate(mates, 1)]
    names += [("rival"+str(j), i) for j, i in enumerate(rivals, 1)]
    names.extend([("goalie", 9-own), ("our_goalie", 4+own)])
    for name, i in names:
        b = previous[i]
        r, f, d = position(b.x, b.z)
        dr, df = axes(b.vx, b.vz)
        sr, sf = axes(b.bx-me.x, b.bz-me.z)
        values = dict(right=r, ahead=f, distance=d, speed=hypot(b.vx, b.vz), vr=dr, vf=df,
                      stick_right=sr, stick_ahead=sf, stick_gap=gap(b),
                      puck_gap=hypot(b.x-puck.x, b.z-puck.z), fallen=b.fallen,
                      forward=int(i in forwards))
        s.update((name+"."+k, v) for k, v in values.items())
    s["pressure"] = distance(rivals[0])
    s["threat"] = min(gap(previous[i]) for i in rivals)
    s["mate_gap"] = min(gap(previous[i]) for i in mates)
    s.update(("base."+k, v) for k, v in zip(CONTROLS, pursuit(s), strict=True))
    return s
