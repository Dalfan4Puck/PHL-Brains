"""One row for every shot and every carry inside the last ten metres. The same code for people and for bots, at 30 Hz.

A clip is a stretch of play: puck (n, 6), body (n, 10, 13) and touch (n, 10, 2) as in research/replays.py, the hands, who is
on the ice, and which side scored at the end of it. Everything is turned so that the team attacks a net at out = 0. In the
skater's own view plus is the side of his stick.

A carry: a skater has the puck (nearest blade, within 0.88 m) less than ten metres from the middle of the goal line. It ends
with his shot, when somebody else has it for two samples, when he has it more than eleven metres out, or after half a second
without it. Rates count carries of 0.2 seconds or more.
"""
from types import SimpleNamespace
import math

import numpy as np

from research.last_ten_metres.shots import HALF, HZ, NET, SKATERS, found, gaps

LINE, AGAIN = 10., 11.                  # metres: the carry begins, he has left again
CLOSE = .88                             # metres from blade to puck: he has it
BRIDGE, SHORTEST = 15, 6                # samples without the puck, samples of a carry
GONE = 9                                # samples without the puck when the recording ends: he had lost it
STROKE = 3                              # samples from the first push of a shot to the last one at the stick
WINDOWS = {".3": 9, ".5": 15, "1": 30}  # the last seconds before the stroke, in samples
ACROSS, OUT = .25, .30                  # metres: the blade is on one side of the puck, the puck is on one side of him
FAST = 3.                               # metres a second: a sideways move
BODY = 1.2                              # metres from the line between puck and net: a rival is in the way
ENDS = "shot", "teammate", "rival", "goalie", "loose", "out again", "whistle"


def owners(gap):
    return np.where(gap.min(1) < CLOSE, gap.argmin(1), -1)


def view(clip, side, me, a, z):
    """What happens around one skater in the samples a to z, turned and seen from him."""
    p, b, hand = clip.puck[a:z].astype(float), clip.body[a:z].astype(float), clip.hand[me]
    s, v = SimpleNamespace(), b[:, me, 2:4] * side
    s.x, s.high, z_, s.vx, s.vz = side * p[:, 0], p[:, 1], side * p[:, 2], side * p[:, 3], side * p[:, 5]
    s.out = NET - z_
    s.far = np.hypot(s.x, s.out)
    s.sine = s.x / np.maximum(s.far, .1)
    o, front = b[:, me, :2] * side, b[:, me, 4:6] * side
    front = front / np.maximum(np.linalg.norm(front, axis=1, keepdims=True), 1e-6)
    right = np.stack([front[:, 1], -front[:, 0]], 1) * hand

    def local(q):
        return (q * right).sum(1), (q * front).sum(1)

    s.side, s.ahead = local(np.stack([s.x, z_], 1) - o)
    s.body_x, s.body_far = o[:, 0], np.hypot(o[:, 0], NET - o[:, 1])
    s.blade_side, s.blade_ahead = local(b[:, me][:, [7, 9]] * side - o)
    net = np.array([0, NET]) - o
    s.nose = np.degrees(np.arctan2(*local(net)))
    s.speed = np.hypot(*v.T)
    s.toward = (v * net).sum(1) / np.maximum(np.linalg.norm(net, axis=1), .1)
    s.puck_speed = np.linalg.norm(p[:, 3:6], axis=1)
    s.slip = np.hypot(s.vx - v[:, 0], s.vz - v[:, 1])               # the puck against his body
    goalie = 9 if side > 0 else 4
    s.gx, s.gout = side * b[:, goalie, 0], NET - side * b[:, goalie, 1]
    s.gvx = side * b[:, goalie, 2]
    if not clip.on[goalie]:
        s.gx, s.gout, s.gvx = (np.full(len(p), np.nan) for _ in range(3))
    s.gap = clip.gap[a:z, me]
    s.slide = clip.flag[a:z, me, 1] > 0
    s.tank, s.down = b[:, goalie, 6], clip.flag[a:z, goalie, 1] > 0
    s.line = beside(s.x, s.out, s.gx, s.gout, 0.)
    s.room = np.maximum(np.abs(beside(s.x, s.out, s.gx, s.gout, HALF)), np.abs(beside(s.x, s.out, s.gx, s.gout, -HALF)))
    rivals = [j for j in (range(5, 9) if side > 0 else range(4)) if clip.on[j]]
    if rivals:
        q = b[:, rivals][:, :, :2] * side
        s.rival_blade = clip.gap[a:z][:, rivals].min(1)
        s.rival_body = np.linalg.norm(q - o[:, None], axis=2).min(1)
        way = np.stack([-s.x, s.out], 1)
        length = np.maximum(np.linalg.norm(way, axis=1), .1)
        way = way / length[:, None]
        off = q - np.stack([s.x, z_], 1)[:, None]
        along = (off * way[:, None]).sum(2)
        beside_ = np.abs(off[..., 0] * way[:, None, 1] - off[..., 1] * way[:, None, 0])
        s.between = ((along > .3) & (along < length[:, None]) & (beside_ < BODY)).any(1)
    else:
        s.rival_blade = s.rival_body = np.full(len(p), 99.)
        s.between = np.zeros(len(p), bool)
    return s


def beside(x, out, gx, gout, aim):
    """Metres from the goalie to the straight line from the puck to a point on the goal line. Plus: he stands to the right of it."""
    dx, dz = aim - x, -out
    return ((gx - x) * -dz + (gout - out) * dx) / np.maximum(np.hypot(dx, dz), .1)


def sides(v, least):
    """How often a value goes from more than least on one side to more than least on the other."""
    s = np.sign(v[np.abs(v) > least])
    return int(np.count_nonzero(np.diff(s)))


def step(v, k=3):
    """Speed over the last k samples, for every sample from the k-th on."""
    return (v[k:] - v[:-k]) * HZ / k


def fastest(v):
    return float(np.abs(step(v)).max()) if len(v) > 3 else 0.


def before(s, b, back, first):
    """What the puck did in the samples from b - back to b. Across his body only while he had it, from first on."""
    w, h = slice(max(0, b - back), b + 1), slice(max(0, b - back, min(first, b)), b + 1)
    side, x, sine = s.side[h], s.x[w], s.sine[w]
    way, feet = np.sign(x[-1] - x[0]), s.body_x[w][-1] - s.body_x[w][0]
    return dict(body_far=float(np.ptp(side)), body_net=float(abs(side[-1] - side[0])), body_fast=fastest(side),
                mouth_far=float(np.ptp(x)), mouth_net=float(abs(x[-1] - x[0])), mouth_fast=fastest(x), turn=float(abs(sine[-1] - sine[0])),
                feet=float(way * feet), hands=float(way * (x[-1] - x[0] - feet)),        # who moved it across the mouth
                blade_changes=sides((s.blade_side - s.side)[h], ACROSS), puck_changes=sides(side, OUT))


def ways(s, f, back=WINDOWS[".5"]):
    """How he carried it in the half second up to f: metres of blade, share of the time with the puck in front of him, sliding."""
    w = slice(max(0, f - back), f + 1)
    return dict(stick=float(np.hypot(np.diff(s.blade_side[w]), np.diff(s.blade_ahead[w])).sum()), slide=float(s.slide[w].mean()),
                front=float(((np.abs(s.side[w]) < .5) & (s.ahead[w] > 1)).mean()), ahead_mean=float(s.ahead[w].mean()))


def moment(s, f):
    """The state in one sample."""
    return dict(metres=s.far[f], out=s.out[f], angle=off_middle(s, f), speed=s.speed[f], toward=s.toward[f],
                nose=s.nose[f], side=s.side[f], ahead=s.ahead[f], face=s.blade_side[f] - s.side[f], puck_speed=s.puck_speed[f], slip=s.slip[f], reach=s.gap[f],
                goalie_out=s.gout[f], goalie_line=s.line[f], goalie_pace=s.gvx[f], room=s.room[f], rival_blade=s.rival_blade[f],
                rival_body=s.rival_body[f], between=float(s.between[f]))


def possession(own, me, f):
    """When he got the puck that he has at f, and who had it before: the sample and the owner, or -1."""
    first = t = f
    while t >= 0 and first - t <= BRIDGE:
        if own[t] == me:
            first = t
        elif own[t] >= 0 and t > 0 and own[t - 1] == own[t]:
            return first, int(own[t]), t
        t -= 1
    while t >= 0 and own[t] < 0:
        t -= 1
    return first, int(own[t]) if t >= 0 else -1, t


def shot_rows(clip, side):
    """Every shot of one team from inside ten metres.

    f is the last sample with the puck at the stick. The stroke pushes the puck in the last tenth of a second, so what he
    did before the shot ends at b, three samples earlier.
    """
    n = len(clip.puck)
    for q in clip.shots[side]:
        if q["metres"] >= LINE or NET - side * clip.puck[q["at"], 2] <= 0:
            continue
        me, a = q["actor"], max(0, q["at"] - 45)
        s, f = view(clip, side, me, a, min(n, q["at"] + 46)), q["at"] - a
        b = max(f - STROKE, 0)
        first, who, when = possession(clip.own, me, q["at"])
        row = {**q, **moment(s, b), "shot_speed": q["speed"], "history": f}
        row.update(metres=q["metres"], out=s.out[f], angle=off_middle(s, f), goalie_out=s.gout[f], goalie_line=s.line[f], room=s.room[f],
                   goalie_pace=s.gvx[f], between=float(s.between[f]), had=max(q["at"] - STROKE - first, 0) / HZ)
        row["mate_before"] = who >= 0 and SKATERS[who] and (who < 5) == (side > 0) and who != me
        row["since_other"] = (q["at"] - when) / HZ if who >= 0 else 99.
        row["rebound"] = who in (4, 9)
        for name, back in WINDOWS.items():
            row.update({f"{k} {name}": v for k, v in before(s, b, back, first - a).items()})
            row[f"line {name}"] = s.line[max(0, b - back)]          # where the goalie stood when the window began
        # The same windows, but ending 0.2 seconds before the last touch: is it a move, or only a long stroke?
        early = max(f - 2 * STROKE, 0)
        row.update({f"{k} early": v for k, v in before(s, early, WINDOWS[".5"], first - a).items()})
        # The last time that the puck went sideways fast: across his body while he had it, and across the mouth of the goal
        for name, v, since in (("body", s.side, max(first - a, 0)), ("mouth", s.x, 0)):
            fast = np.flatnonzero(np.abs(step(v[since:b + 1])) >= FAST) + 3 + since if b - since > 3 else []
            row[f"since {name}"] = (b - fast[-1]) / HZ if len(fast) else 99.
        came = np.sign(s.sine[b] - s.sine[max(0, b - 15)])          # plus: the puck went to the right in the last half second
        row["late"] = -came * s.line[f]                             # plus: the goalie stands on the side that it came from
        shot = clip.puck[min(q["at"] + 1, n - 1)] * side
        aim = q["aim"] if math.isfinite(q["aim"]) else 0.
        past = beside(shot[0], NET - shot[2], s.gx[f], s.gout[f], aim)
        row["gap"], row["open_side"] = abs(past), float(past * s.line[f] > 0)
        # The same when the puck, flying free, comes to where he stands: did he get there in time?
        free = NET - shot[2] - shot[5] * np.arange(len(s.x) - f - 1) / HZ
        there = np.flatnonzero(free <= s.gout[f + 1:]) if shot[5] > .5 else []
        c = f + 1 + int(there[0]) if len(there) else len(s.x) - 1
        row["gap_then"], row["flight"] = abs(beside(shot[0], NET - shot[2], s.gx[c], s.gout[c], aim)), (c - f) / HZ
        yield row


def path(clip, side, q, back=30):
    """The last second before a shot, one row per sample up to its last one at the stick: puck across and out, puck beside and
    ahead of him, goalie across and out, and 1 if he had it. Samples from before the clip are not a number."""
    a, z = max(0, q["at"] - back), q["at"] + 1
    s = view(clip, side, q["actor"], a, z)
    first = possession(clip.own, q["actor"], q["at"])[0]
    out = np.full((back + 1, 7), np.nan)
    out[back + 1 - (z - a):] = np.column_stack([s.x, s.out, s.side, s.ahead, s.gx, s.gout, np.arange(a, z) >= first])
    return out


def off_middle(s, f):
    return abs(math.degrees(math.atan2(s.x[f], s.out[f])))


def carries(clip, side):
    """Every carry of one team inside ten metres: samples a to z, the skater, how it ended, and its shot."""
    own, n = clip.own, len(clip.own)
    far = np.hypot(clip.puck[:, 0], NET - side * clip.puck[:, 2])
    team = np.zeros(10, bool)
    team[range(4) if side > 0 else range(5, 9)] = True
    team &= clip.on
    shots, t = clip.shots[side], 0
    while t < n:
        me = own[t]
        if me < 0 or not team[me] or far[t] >= LINE:
            t += 1
            continue
        first = last = t
        end, shot, u = "whistle", None, t
        while u < n:
            shot = next((q for q in shots if q["actor"] == me and q["at"] == u), None)
            if shot:
                end, last = "shot", u
                break
            if own[u] == me:
                last = u
                if far[u] > AGAIN:
                    end = "out again"
                    break
            elif own[u] >= 0 and own[u - 1] == own[u]:
                end = "goalie" if own[u] in (4, 9) else "teammate" if (own[u] < 5) == (side > 0) else "rival"
                break
            elif u - last > BRIDGE:
                end = "loose"
                break
            u += 1
        if end == "whistle" and n - 1 - last >= GONE:
            end = "loose"
        yield me, first, last, end, shot
        t = max(u, first) + 1
        if shot:                                                    # the puck is still near his blade while it leaves
            while t < min(n, u + 1 + SHORTEST) and own[t] == me:
                t += 1


def carry_rows(clip, side):
    for me, a, z, end, shot in carries(clip, side):
        back = min(a, 30)
        s = view(clip, side, me, a - back, z + 1)
        has = clip.own[a:z + 1] == me
        inside = SimpleNamespace(**{k: v[back:] for k, v in vars(s).items()})
        face = (inside.blade_side - inside.side)[has]
        first, who, when = possession(clip.own, me, a)
        yield dict(actor=me, at=a, samples=z - a + 1, seconds=has.sum() / HZ, end=ENDS.index(end), nearest=float(inside.far.min()),
                   on=bool(shot and shot["on"]), goal=bool(shot and shot["goal"]), hard=bool(shot and shot["hard"]),
                   shot_metres=shot["metres"] if shot else math.nan,
                   blade_changes=sides(face, ACROSS), puck_changes=sides(inside.side[has], OUT),
                   blade_way=float(np.hypot(np.diff(inside.blade_side), np.diff(inside.blade_ahead)).sum()),
                   gap=float(np.median(clip.gap[a:z + 1, me][has])), far_gap=float((clip.gap[a:z + 1, me][has] > .6).mean()), had=(a - first) / HZ,
                   against=float(np.median(inside.slip[has])), against_fast=float((inside.slip[has] > 4).mean()),
                   puck_side=float(np.median(np.abs(inside.side[has]))), puck_ahead=float(np.median(inside.ahead[has])),
                   mate_before=who >= 0 and SKATERS[who] and (who < 5) == (side > 0) and who != me and (a - when) / HZ < 1.5,
                   speed_mean=float(inside.speed.mean()), toward_mean=float(inside.toward.mean()),
                   **moment(inside, 0))


def spot_rows(clip, side, metres):
    """Carries seen from the same spot: the skater comes this close to the net after half a second or more with the puck.
    What he did in that half second, and how the carry ends. Nothing that he does later is used. The spot is where he is and not
    where the puck is, because a shot throws the puck across every line. A stroke that has begun already is left out too."""
    half = WINDOWS[".5"]
    for me, a, z, end, shot in carries(clip, side):
        back = min(a, half)
        s = view(clip, side, me, a - back, min(len(clip.own), z + 2))
        part = slice(back, back + z - a + 1)
        near = np.flatnonzero((s.body_far[part] < metres) & (s.out[part] > 1) & (clip.own[a:z + 1] == me))
        if not len(near) or a + near[0] < half:
            continue
        t, f = a + int(near[0]), back + int(near[0])
        first, who, when = possession(clip.own, me, t)
        if t - first < half or s.body_far[f] < metres - 1 or (shot and shot["at"] - t <= STROKE):
            continue
        yield dict(actor=me, at=t, end=ENDS.index(end), left=(z - t) / HZ, on=bool(shot and shot["on"]), goal=bool(shot and shot["goal"]),
                   had=(t - first) / HZ, **ways(s, f), **before(s, f, half, 0), **moment(s, f))


def clip_of(puck, body, touch, hand, on=np.ones(10, bool), won=0, flag=None, **more):
    """Everything that the rows need, once per clip."""
    on = np.asarray(on, bool)
    flag = np.zeros((len(puck), 10, 7), int) if flag is None else flag
    gap = gaps(puck, body, on)
    c = SimpleNamespace(puck=puck, body=body, touch=touch, flag=flag, hand=np.asarray(hand, float), on=on, won=won, gap=gap, own=owners(gap), **more)
    c.shots = {side: list(found(puck, body, touch, side, won, on, gap)) for side in (1, -1)}
    return c


def table(rows):
    """Rows as columns."""
    rows = list(rows)
    return {k: np.array([r[k] for r in rows], float) for k in (rows[0] if rows else ())}
