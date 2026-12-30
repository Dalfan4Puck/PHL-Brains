"""What do people do with their feet before a shot under pressure, and can a shooter start there?

Needs numpy, the training packs and the public 100 Hz recordings. About a minute once the games are cached.

    python -m examples.rink all --fetch
    python -m examples.rink lines --fetch
    python -m research.approach.run
    python -m research.approach.run --shooter film pulse     # also asks two learned shooters, two more minutes each

An entry is a skater who brings the puck inside 22 m of the net. Everything is seen from him and mirrored, so that his
stick is on the right. Packs 13 to 15 and the starts D05, D06 and T01 to T18 are not read.
"""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np

from phl_brains.ctu.tracking import HALF, shots

HERE = Path(__file__).resolve().parent
HZ, NET, LINE = 30, 40.25924, 22.0
CLOSE, NEAR, BESIDE = .88, 3.0, 5.0     # metres: he has the puck, he is under pressure, a rival is around before the line
SWING, VIEW = .15, 5                    # seconds from the start of a swing to the touch, degrees of net in view then
GAP, GONE, LONGEST = 2, 45, 8 * HZ      # ticks: another owner counts, a loose puck is gone, the longest entry
BEFORE, AFTER = 45, 10                  # ticks kept before the line and after the end
SKATERS = np.array([1, 1, 1, 1, 0] * 2, bool)
ENDS = ("on target", "off target", "lost to a rival", "goalie", "teammate", "taken back out", "loose", "still going",
        "whistle")
FLAGS = "sprint", "pivot", "brake", "fallen", "strafe", "drive"
COLS = """own dist lane range speed face travel turn puck_side puck_ahead blade_side blade_ahead gap slip height
          rival_gap rival_side rival_ahead rival_close second between sprint pivot brake fallen strafe drive x
          depth sideways inward""".split()
C = {k: i for i, k in enumerate(COLS)}
START = """dist lane speed face travel turn puck_side puck_ahead gap rival_gap rival_side rival_ahead rival_close
           second between""".split()
BOTS = {"gather-1v1": "gather", "advance-gather": "advance", "patient-gather": "patient", "tempo-gather": "tempo",
        "cradle-gather": "cradle", "team-2v2-g": "edge", "lines-rush": "gather-lines", "cradle-lines": "cradle-lines",
        "s5-dev": "edge", "lines-full": "gather-lines", "cradle-full": "cradle-lines"}
HABITS = """body path turning stick_turn unsteady speeds_up speed net_speed middle shield from_rival
            sprint brake pivot strafe forward""".split()


def c(rows, name):
    return rows[..., C[name]]


# The entries

def entries(game, on=np.ones(10, bool)):
    """All entries of a game. on says which of the ten places are filled."""
    keep = SKATERS & on
    for k, part in enumerate(game.stretches()):
        p, b, flag = game.puck[part].astype(float), game.body[part].astype(float), game.flag[part]
        hand, n = np.asarray(game.hand[k], float), len(p)
        if n < 20:
            continue
        gap = np.linalg.norm(b[:, :, 7:10] - p[:, None, :3], axis=2)
        gap[:, ~on] = 99
        own = np.where(gap.min(1) < CLOSE, gap.argmin(1), -1)
        hard = list(shots(p, gap, np.linalg.norm(b[:, :, 2:4], axis=2), keep))
        for side in (1, -1):
            d, busy = np.hypot(p[:, 0], NET - side * p[:, 2]), -1
            for t in np.flatnonzero((d[1:] < LINE) & (d[:-1] >= LINE) & (side * p[1:, 2] < NET)) + 1:
                last = own[max(0, t - 9):t + 1]
                me = np.bincount(last[last >= 0], minlength=10).argmax() if (last >= 0).any() else -1
                if t <= busy or t < 6 or me < 0 or not keep[me] or (me < 5) != (side > 0) or (last == me).sum() < 5:
                    continue
                if d[max(0, t - 30):t].min() < LINE:                # he was inside a moment ago
                    continue
                end, stop = ending(own, d, me, t, n)
                shot = next((h for h in hard if h["actor"] == me and t - 1 <= h["frame"] <= stop + 3), None)
                if shot:
                    end, stop = int(not shot["target"]), shot["frame"]
                busy, a, z = stop, max(0, t - BEFORE), min(n, stop + 1 + AFTER)
                rows = seen(p[a:z], b[a:z], flag[a:z], gap[a:z], own[a:z], me, side, hand[me], keep)
                yield SimpleNamespace(end=end, at=t - a, stop=max(stop - a, t - a), rows=rows)


def ending(own, d, me, t, n):
    """How an entry ends if he does not shoot, and the last tick he had the puck."""
    mine, other = t, None
    for u in range(t, min(n, t + LONGEST)):
        if own[u] == me:
            mine, other = u, None
        elif own[u] >= 0:
            other = u if other is None else other
            if u - other >= GAP:
                return (4 if (own[u] < 5) == (me < 5) else 2 if SKATERS[own[u]] else 3), mine
        elif u - mine > GONE:
            return 6, mine
        if d[u] > LINE + 1 and own[u] == me:
            return 5, u
    return (7, t + LONGEST - 1) if t + LONGEST < n else (8, mine)


def seen(p, b, flag, gap, own, me, side, hand, keep):
    """One row per tick with the columns COLS. Angles in degrees, + is toward his stick side."""
    n, tick, r = len(p), np.arange(len(p)), {}
    o, v, front = b[:, me, :2], b[:, me, 2:4], b[:, me, 4:6]
    front = front / np.maximum(np.linalg.norm(front, axis=1, keepdims=True), 1e-6)
    right = np.stack([front[:, 1], -front[:, 0]], 1) * hand
    puck, goal, lane = p[:, [0, 2]], np.array([0, side * NET]), np.array([side * hand, 0.])

    def local(q):
        return (q * right).sum(1), (q * front).sum(1)

    (gx, gz), (r["puck_side"], r["puck_ahead"]), (vr, vf) = local(goal - o), local(puck - o), local(v)
    r["blade_side"], r["blade_ahead"] = local(b[:, me][:, [7, 9]] - o)
    r["own"], r["dist"], r["x"] = own == me, np.hypot(*(goal - puck).T), puck @ lane
    r["depth"], r["sideways"], r["inward"] = NET - side * puck[:, 1], p[:, 3] * side * hand, p[:, 5] * side
    r["lane"] = np.degrees(np.arctan2(r["x"], np.maximum(r["depth"], .01)))
    r["range"], r["speed"], r["face"] = np.hypot(gx, gz), np.hypot(*v.T), np.degrees(np.arctan2(gx, gz))
    r["travel"] = (r["face"] - np.degrees(np.arctan2(vr, vf)) + 180) % 360 - 180
    r["turn"] = np.gradient(np.unwrap(np.arctan2(front @ lane, side * front[:, 1]))) * HZ
    r["gap"], r["height"], r["slip"] = gap[:, me], p[:, 1], np.linalg.norm(v - p[:, [3, 5]], axis=1)
    rivals = np.array([j for j in range(10) if keep[j] and (j < 5) != (me < 5)])
    near = rivals[gap[:, rivals].argmin(1)]
    q = b[tick, near]
    r["rival_gap"], (r["rival_side"], r["rival_ahead"]) = gap[tick, near], local(q[:, :2] - o)
    far = np.maximum(np.hypot(r["rival_side"], r["rival_ahead"]), .1)
    r["rival_close"] = -((q[:, :2] - o) * (q[:, 2:4] - v)).sum(1) / far
    bodies = np.linalg.norm(b[:, rivals, :2] - o[:, None], axis=2)
    r["second"] = np.partition(bodies, 1, 1)[:, 1] if len(rivals) > 1 else np.full(n, 99.)
    way, off = goal - puck, b[:, rivals, :2] - puck[:, None]
    length = np.linalg.norm(way, axis=1, keepdims=True)
    way = way / length
    along = (off * way[:, None]).sum(2)
    across = np.abs(off[..., 0] * way[:, None, 1] - off[..., 1] * way[:, None, 0])
    r["between"] = ((along > .3) & (along < length) & (across < 1.2)).any(1)    # a rival on the line from puck to net
    for j, key in enumerate(FLAGS):
        r[key] = flag[:, me, j] * (hand if key == "strafe" else 1)
    return np.column_stack([r[k] for k in COLS]).astype("f4")


def from_tape(tape, roles):
    """A recorded shift of bots in the shape of a full game. Teams change ends if the first attacks -z."""
    from phl_brains.ctu.geometry import blade, rot
    b, f, keys, n = tape["b"], tape["f"], tape["commands"], len(tape["commands"])
    end, body, flag = b[0, 0, 0], np.zeros((n, 10, 13)), np.zeros((n, 10, 7), int)
    for j in np.flatnonzero(roles):
        me, k = b[:n, j], keys[:, j]
        body[:, j, :2], body[:, j, 2:4] = me[:, [4, 6]] * end, me[:, [11, 13]] * end
        body[:, j, 4:6] = rot(me[:, 7:11], [0, 0, 1.])[:, [0, 2]] * end
        body[:, j, 7:10] = blade(me)[0] * [end, 1, end]
        flag[:, j, :6] = np.column_stack([*(x > .5 for x in (k[:, 2], k[:, 3], k[:, 4], me[:, 3])), np.round(k[:, :2])])
    puck = np.c_[f[:n, 4:7] * [end, 1, end], f[:n, 7:10] * [end, 1, end]]
    return SimpleNamespace(puck=puck, body=body, flag=flag, hand=b[0, None, :, 1], stretches=lambda: [slice(0, n)])


def people():
    from research.replays import games, load
    out = []
    for i, name in enumerate(games("train")):
        for e in entries(load(name)):
            e.group, e.half = i, int(i >= 80)                       # packs 1 to 8, and 9 to 12
            out.append(e)
    return out


def bots(folder):
    from examples.rink import readings
    out = []
    for i, name in enumerate(BOTS):
        for j, leg, tape in readings(name, folder):
            if not leg["check"]:                                    # D01 to D04
                roles = np.array(leg["roles"])
                for e in entries(from_tape(tape, roles), roles > 0):
                    e.group, e.half = 100 * i + j, 0
                    out.append(e)
    return out


# What the feet did, and what came of it

def habits(q):
    """q: the ticks of one window. The order is that of HABITS."""
    face, travel, turn, speed, x = (c(q, k) for k in ("face", "travel", "turn", "speed", "x"))
    rival = np.sign(c(q, "rival_side"))
    return [abs(face[0]) - abs(face[-1]), abs(travel[0]) - abs(travel[-1]), abs(turn).mean(), turn.mean(), turn.std(),
            speed[-1] - speed[0], speed[-1], speed[-1] * np.cos(np.radians(travel[-1])), abs(x[0]) - abs(x[-1]),
            (rival != np.sign(c(q, "puck_side"))).mean(), -(rival[0] * turn).mean(), c(q, "sprint").mean(),
            c(q, "brake").mean(), c(q, "pivot").mean(), (abs(c(q, "strafe")) > .5).mean(), (c(q, "drive") > .5).mean()]


def windows(found, where, ticks):
    """Start values, habits, endings, games and halves of the window that begins at where(e)."""
    start, feet, keep = [], [], []
    for e in found:
        t = where(e)
        if t is not None:
            r = e.rows
            x = [c(r[t], k) for k in START]
            x[START.index("turn")] = c(r[max(0, t - 3):t + 1], "turn").mean()
            x[START.index("second")] = min(c(r[t], "second"), 12)
            start.append([*x, *(abs(c(r[t], k)) for k in ("lane", "face", "travel"))])
            feet.append(habits(r[t:t + ticks + 1]))
            keep.append((e.end, e.group, e.half))
    end, group, half = np.array(keep).T
    return SimpleNamespace(start=np.array(start, float), feet=np.array(feet, float), end=end, group=group, half=half)


def under_pressure(e, ticks=15):
    """First tick inside the line, 10 m out or more, with a rival blade within 3 m. He has the puck half a second later."""
    r = e.rows
    for t in range(e.at, e.stop):
        if c(r[t], "own") and c(r[t], "dist") > 10 and c(r[t], "rival_gap") < NEAR:
            return t if t + ticks < e.stop and c(r[t + ticks - 3:t + ticks + 1], "own").any() else None


def before_the_line(e, back=30):
    """One second before the line, with the puck at the blade."""
    t = e.at - back
    return t if t >= 3 and c(e.rows[t - 3:t + 1], "own").any() else None


def rest(start, y, group, ridge=30.):
    """What is left of y after predicting it from the start in other games. Bends are allowed."""
    z = np.clip((start - start.mean(0)) / (start.std(0) + 1e-9), -4, 4)
    x = np.c_[z, z ** 2, np.maximum(z, 0), np.ones(len(z))]
    size, out = np.eye(x.shape[1]) * ridge, np.zeros_like(y, dtype=float)
    size[-1, -1] = 0
    for f in range(10):
        test = group % 10 == f
        a = x[~test]
        out[test] = y[test] - x[test] @ np.linalg.solve(a.T @ a + size, a.T @ y[~test])
    return out


def effect(left, feet, group, part):
    """Points of the outcome for one spread of a habit, and the standard error by games."""
    e, h, group = left[part], feet[part], group[part]
    h = h / h.std(0)
    total = (h ** 2).sum(0)
    slope = (e[:, None] * h).sum(0) / total
    games, i = np.unique(group, return_inverse=True)
    sums = np.zeros((len(games), h.shape[1]))
    np.add.at(sums, i, (e[:, None] - h * slope) * h)
    return 100 * slope, 100 * np.sqrt((sums ** 2).sum(0)) / total


def tested(w, rng, redraws=100):
    """Every habit against three outcomes, the same start taken out of both. A habit holds if it shows in both halves."""
    z = np.clip((w.feet - w.feet.mean(0)) / (w.feet.std(0) + 1e-9), -4, 4)
    feet, everybody, out = rest(w.start, z, w.group), np.ones(len(w.end), bool), {"n": len(w.end)}

    def halves(left):
        a, b = (np.divide(*effect(left, feet, w.group, w.half == k)) for k in (0, 1))
        return a, b, (abs(a) > 2.9) & (abs(b) > 1.96) & (a * b > 0)

    for name, good in (("on target", w.end == 0), ("any hard shot", w.end <= 1), ("lost to a rival", w.end == 2)):
        y = good.astype(float)
        left = rest(w.start, y, w.group)
        chance, by_luck, spread = np.clip(y - left, .01, .99), 0, []
        for _ in range(redraws):                                    # outcomes that depend on the start and not on the feet
            a, b, holds = halves(rest(w.start, (rng.random(len(y)) < chance).astype(float), w.group))
            by_luck += int(holds.sum())
            spread += [a, b]
        a, b, holds = halves(left)
        near = c_start(w, "rival_gap") < BESIDE
        table = {}
        for part_name, part in (("all", everybody), ("a rival within 5 m", near), ("no rival within 5 m", ~near)):
            if part.sum() > 100:
                size, error = effect(left, feet, w.group, part)
                cells = np.round([size, size - 1.96 * error, size + 1.96 * error], 1).T.tolist()
                table[part_name] = dict(zip(HABITS, cells))
        out[name] = dict(holds=[h for h, ok in zip(HABITS, holds) if ok], points=table,
                         luck=dict(found=by_luck, tests=redraws * len(HABITS), spread_of_z=round(float(np.std(spread)), 2)))
    return out


def c_start(w, name):
    return w.start[:, START.index(name)]


# Can a shooter start here?

def gate(q):
    """Every condition of the learned shooter (examples/release/moving.py), one entry each, and its angle in degrees."""
    face = np.radians(c(q, "face"))
    gx, gz, px, pz = np.sin(face) * c(q, "range"), np.cos(face) * c(q, "range"), c(q, "puck_side"), c(q, "puck_ahead")
    s = np.where(gx < px, 1, -1)
    puck = np.arctan2(s * (px + .5), pz - .3)
    blade = np.arctan2(s * (c(q, "blade_side") + .5), c(q, "blade_ahead") - .3)
    angle, reach = puck - np.arctan2(s * (gx - px), gz - pz), np.hypot(px + .5, pz - .3)
    return {"close control": (c(q, "gap") < .88) & (c(q, "slip") < 8) & (c(q, "height") < .5),
            "on his feet": c(q, "fallen") < .5, "blade within 0.66 m": c(q, "gap") < .66, "puck low": c(q, "height") < .29,
            "not too near the net": c(q, "range") > 4.25, "within 21.5 m": c(q, "range") <= 21.5, "net ahead": gz > .75,
            "angle over 56 degrees": angle > .98, "angle under 115 degrees": angle < 2,
            "blade behind the puck": blade - puck > .055, "puck not too near": reach > 1.2, "puck not too far": reach < 2.42
            }, np.degrees(angle)


PLACE = "not too near the net", "within 21.5 m", "net ahead"
ANGLE = "angle over 56 degrees", "angle under 115 degrees"      # between puck and net. Feet and hands make it together
FEET = *PLACE, *ANGLE
HANDS = "close control", "blade within 0.66 m", "puck low", "blade behind the puck"
REACH = "puck not too near", "puck not too far"


def pose(q):
    """The limits of our main measure, set before Codex sent the gate."""
    angle = gate(q)[1]
    size = np.minimum(abs(angle), 360 - abs(angle))
    return ((c(q, "own") > 0) & (c(q, "gap") < .5) & (c(q, "range") > 3.8) & (c(q, "range") < 23)
            & (np.cos(np.radians(c(q, "face"))) * c(q, "range") > 1) & (size > 62) & (size < 111))


def view(x, depth, sideways=0, inward=0, ahead=SWING):
    """Degrees between the two posts, seen from where the puck will be. Nothing behind the goal line."""
    x, depth = x + ahead * sideways, depth - ahead * inward
    return np.where(depth > 0, np.degrees(np.arctan2(x + HALF, depth) - np.arctan2(x - HALF, depth)), 0)


def longest(m):
    z = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    return int((z[1::2] - z[::2]).max()) if len(z) else 0


def share(v, group, rng, draws=1000):
    """A share with its 95% interval from drawing whole games or shifts."""
    parts = [np.flatnonzero(group == g) for g in np.unique(group)]
    b = [v[np.concatenate([parts[i] for i in rng.integers(len(parts), size=len(parts))])].mean() for _ in range(draws)]
    return [round(float(x), 3) for x in (v.mean(), *np.quantile(b, (.025, .975)))]


def arrivals(found, rng):
    """How often an entry offers a start to the shooter, and what is missing when it does not."""
    group, inside = np.array([e.group for e in found]), [e.rows[e.at:e.stop + 1] for e in found]
    who, q = np.repeat(np.arange(len(inside)), [len(r) for r in inside]), np.concatenate(inside)
    ok = gate(q)[0]
    m, near = np.column_stack(list(ok.values())), c(q, "rival_gap") < NEAR
    whole, held = m.all(1), near & (c(q, "own") > 0)
    count = np.array([[(near[k]).any(), longest(pose(q[k]) & near[k]), longest(whole[k] & near[k]), longest(whole[k])]
                      for k in (who == i for i in range(len(inside)))])
    came = count[:, 0] > 0
    net = view(*(c(q, k) for k in ("x", "depth", "sideways", "inward")))
    clear = (net >= VIEW) & ok["within 21.5 m"] & (c(q, "own") > 0)
    sees = np.bincount(who[clear], minlength=len(inside)) >= 5
    best = np.array([net[k].max(initial=0) for k in (whole & (who == i) for i in range(len(inside)))])

    def fixed(names):
        """Entries with a chance under pressure if these conditions were always met."""
        others = [i for i, k in enumerate(ok) if k not in names]
        return round(float(np.isin(np.flatnonzero(came), who[near & m[:, others].all(1)]).mean()), 3)

    return {"entries": len(found), "a rival came": int(came.sum()),
            "main measure": share(count[:, 1] >= 3, group, rng),
            "main measure, a rival came": share(count[came, 1] >= 3, group[came], rng),
            "shooter, any pressure": {f"{k}+": share(count[:, 3] >= k, group, rng) for k in (1, 2, 3)},
            "net in view": dict(chances=int((best > 0).sum()), middle=round(float(np.median(best[best > 0])), 1),
                                enough=int((best >= VIEW).sum()), share=share(best >= VIEW, group, rng)),
            "sees the net": share(sees, group, np.random.default_rng(2)),
            "chance once he sees it": share(best[sees] >= VIEW, group[sees], np.random.default_rng(3)),
            "shooter, under pressure": {f"{k}+": share(count[:, 2] >= k, group, rng) for k in (1, 2, 3)},
            "missing under pressure": {k: round(float(1 - m[held, i].mean()), 3) for i, k in enumerate(ok)},
            "chance if a rival came": {"now": fixed(()), "feet always right": fixed(FEET),
                                       "hands always right": fixed(HANDS), "place always right": fixed(PLACE),
                                       "hands, distance and angle always right": fixed(HANDS + REACH + ANGLE)}}


def endings(found):
    """How entries end, by the rival, the lane and his side at the line."""
    at, end = np.array([e.rows[e.at] for e in found]), np.array([e.end for e in found])
    gap, lane = c(at, "rival_gap"), abs(c(at, "lane"))
    near, same = gap < NEAR, np.sign(c(at, "rival_side")) == np.sign(c(at, "puck_side"))
    parts = {"all": gap > -1, "rival blade within 1.25 m": gap < 1.25, "1.25 to 3 m": near & (gap >= 1.25),
             "3 to 6 m": ~near & (gap < 6), "over 6 m": gap >= 6, "near, lane under 20 degrees": near & (lane < 20),
             "near, lane 20 to 40": near & (lane >= 20) & (lane < 40), "near, lane over 40": near & (lane >= 40),
             "near, his body between": near & ~same, "near, rival on the puck's side": near & same}
    return {k: dict(n=int(v.sum()), **{name: round(float((end[v] == i).mean()), 3) for i, name in enumerate(ENDS)})
            for k, v in parts.items() if v.any()}


def hits_by_view(found):
    """Hard shots of people: how often on target, by the degrees of net in view when the puck leaves."""
    shot = [e for e in found if e.end <= 1]
    last = np.array([e.rows[e.stop] for e in shot])
    net, on = view(c(last, "x"), c(last, "depth"), ahead=0), np.array([e.end == 0 for e in shot])
    return {f"{a} to {b}": [int(((net >= a) & (net < b)).sum()), round(float(on[(net >= a) & (net < b)].mean()), 3)]
            for a, b in ((0, 9), (9, 12), (12, 20), (20, 180))}


def at_the_line(found):
    """Middle values of a few numbers when the puck crosses the line."""
    at = np.array([e.rows[e.at] for e in found])
    names = {"lane": "lane", "net off his nose": "face", "net off his path": "travel", "speed": "speed"}
    return {name: round(float(np.median(abs(c(at, k)))), 1) for name, k in names.items()}


def shooter(folder, name_of):
    """On the same recordings: decisions on which a learned shooter could start, and how often it would."""
    if name_of == "pulse":
        from examples.pulse.__main__ import recorded
        from examples.pulse.player import Pulse as Skater
    else:
        from examples.release.skater import Skater, recorded
    from examples.rink import readings
    from phl_brains.ctu import cli
    examples, out = HERE.parents[1] / "examples", {}
    for name, brain in BOTS.items():
        file = examples / f"{brain}.brain.json"
        # Edge has no file there. Its feet do not matter on a recording
        body = cli.entry(str(file if file.exists() else examples / "cradle.brain.json"))
        rows = list(recorded(Skater(body), name, folder, False))
        visits = seen_net = 0
        for r in rows:                                              # Pulse also reports poses without net in view
            r.setdefault("raw_pose_frames", r["pose_frames"])
        for r, (j, _, tape) in zip(rows, (leg for leg in readings(name, folder) if not leg[1]["check"])):
            end = tape["b"][0, 5 * ((j - 1) % 2), 0]                # the way he attacks
            frames = np.array(r["raw_pose_frames"], int)
            for k in np.split(frames, np.flatnonzero(np.diff(frames) > 3) + 1):
                if not len(k):
                    continue
                puck = tape["f"][k]
                net = view(puck[:, 4], NET - end * puck[:, 6], puck[:, 7], end * puck[:, 9])
                visits, seen_net = visits + 1, seen_net + int(net.max() >= VIEW)
        out[name] = dict(minutes=round(sum(r["decisions"] for r in rows) / 60 / HZ, 1), shifts=len(rows),
                         with_a_chance=sum(bool(r["raw_pose_frames"]) for r in rows), chances=visits, net_in_view=seen_net,
                         decisions=sum(len(r["raw_pose_frames"]) for r in rows),
                         would_shoot=sum(len(r["swing_starts"]) for r in rows))
    return out


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--folder", type=Path, default=Path("local/rink"))
    p.add_argument("--shooter", nargs="+", choices=("film", "pulse"), default=(),
                   help="also run a learned shooter on the recordings of the bots")
    args = p.parse_args()
    out, rng = HERE / "results.json", np.random.default_rng(1)
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    found, ours = people(), bots(args.folder)
    results = {"endings": dict(people=endings(found), bots=endings(ours)),
               "at the line": dict(people=at_the_line(found), bots=at_the_line(ours)),
               "shots of people by degrees of net in view": hits_by_view(found),
               "inside the line": tested(windows(found, under_pressure, 15), rng),
               "the second before the line": tested(windows(found, before_the_line, 30), rng),
               "chances": dict(people=arrivals(found, rng), bots=arrivals(ours, rng)),
               **{f"{who} on recordings": shooter(args.folder, who) if who in args.shooter
                  else old.get(f"{who} on recordings", {}) for who in ("film", "pulse")}}
    out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    for name, part in results.items():
        print(f"\n{name}")
        for k, v in part.items():
            print("  ", k, json.dumps(v))


if __name__ == "__main__":
    main()
