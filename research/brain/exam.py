"""The exam: how well does a brain play in every line-up?

    python -m research.brain.exam play FOLDER --brain brain.npz    # 56 shifts in the real game (Windows). Goes on after a stop
    python -m research.brain.exam table FOLDER                     # any finished series: an exam, or published ones like local/stock
    python -m research.brain.exam zero local/stock                 # the zero line: how the house player did in the same places

Every source is counted by the same code from the same arrays (point 1 of the contract in README.md, thirty times a second), so a number
from the practice rink and a number from the game mean the same. Needs NumPy. The events come from phl_brains/ctu/tracking.py.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
import hashlib
import io
import json
import os
import time
import traceback
import zipfile

import numpy as np

from phl_brains.ctu import tracking
from phl_brains.ctu.geometry import NET, blade, body_axes

HERE = Path(__file__).resolve().parent
COLOURS = "red", "blue"
# What is played: the line-up and how many of the starts D01 to D06, each from both sides. In this order, so that a stop costs little.
# Four or three against one come first: nobody scored there in 24 shifts of the zero line, so every goal is news.
GAMES = ("4v1", 6), ("3v1", 6), ("5v5", 2), ("1v1", 2), ("2v1", 2), ("2v2", 2), ("3v2", 2), ("3v3", 2), ("4v2", 2), ("4v3", 2)
LINEUPS = "1v1", "2v1", "2v2", "3v1", "3v2", "3v3", "4v1", "4v2", "4v3", "5v5"      # skaters, 5v5 is four and a goalie on each side
HZ = 30
CURVE = 2.051, -1.742                           # chance of a goal against the house goalie: 1 / (1 + exp(-(a + b ln metres))), see chance()
LOOSE = 10                                      # samples. A puck that nobody has for a third of a second is loose
STUCK = 30, 0.5, 27                             # samples, metres, samples: pressed for this long and moved less than this
COUNTS = ("goals", "chances", "shots", "target", "passes", "puck", "front", "first", "alone", "stuck", "falls")


@dataclass
class Shift:
    """One shift in the shapes of the contract. side says where the brain in the exam plays, 0 red or 1 blue."""
    lineup: str
    start: str
    side: int
    puck: np.ndarray                            # T, 6
    body: np.ndarray                            # T, 10, 13
    flag: np.ndarray                            # T, 10, 7
    roles: np.ndarray                           # 10
    goal: int                                   # 1 red has scored, -1 blue, 0 nobody
    name: str = ""
    counts: tuple = field(default=None, repr=False)


def chance(metres):
    """How often a counted shot from here goes in against the house goalie. From 42 goals in 455 different shots of 770 bot shifts."""
    return 1 / (1 + np.exp(-(CURVE[0] + CURVE[1] * np.log(np.maximum(metres, 0.5)))))


def lineup(roles):
    r, b = ((np.asarray(roles)[a:a + 4] > 0).sum() for a in (0, 5))
    return "5v5" if r == b == 4 else f"{r}v{b}"


def from_tape(tape, leg, side, name=""):
    """A tape of the game: 48 numbers for each player, one more picture than decisions."""
    b, roles = tape["b"][1:], np.asarray(leg["roles"])
    there = b[..., 0:1] != 0
    tip, move = blade(b)
    body = np.concatenate((b[..., [4, 6, 11, 13]], body_axes(b)[1], b[..., [17]], tip, move), -1) * there
    return Shift(lineup(roles), leg["start"], side, tape["f"][1:, 4:10], body, b[..., [19, 20, 21, 3, 36, 37, 35]] * there, roles, int(leg["goal"]), name)


def spells(puck, body, flag, roles):
    """Who has the puck, by the rule of the tracker: a list of (first sample, end, slot)."""
    n, active = len(puck), np.asarray(roles) != 0
    skaters = np.isin(roles, (1, 2))
    gap = np.linalg.norm(body[..., 7:10] - puck[:, None, :3], axis=-1)
    gap[:, ~active] = np.inf
    slip = np.linalg.norm(body[..., 2:4] - puck[:, None, [3, 5]], axis=-1)
    order, owner, t = np.partition(gap, 1, axis=1), gap.argmin(1), np.arange(n)
    ok = (skaters[owner] & (order[:, 0] < 0.88) & (order[:, 1] - order[:, 0] > 0.12) & (slip[t, owner] < 8)
          & (flag[t, owner, 3] < 0.5) & (puck[:, 1] < 0.5))
    return tracking.spells(np.where(ok, owner, -1), gap)[0], gap


def count(s):
    """Everything the table needs from one shift: one Counter for each side, and the events for the film."""
    if s.counts is not None:
        return s.counts
    puck, body = np.rint(np.asarray(s.puck, float) * 1000) / 1000, np.rint(np.asarray(s.body, float) * 1000) / 1000
    flag, roles, n = np.asarray(s.flag, float), np.asarray(s.roles), len(s.puck)
    people = np.zeros((n, 10, 20))
    people[..., :13], people[..., 19] = body, flag[..., 3]
    seen = tracking.track(puck, people, roles, details=True)
    runs, gap = spells(puck, body, flag, roles)
    out = Counter(), Counter()
    events = []
    for c in out:
        c["samples"] = n
    if s.goal:
        out[0 if s.goal > 0 else 1]["goals"] += 1
    for i, row in enumerate(seen["skaters"]):
        c = out[i // 5]
        c["puck"], c["passes"], c["skaters"] = c["puck"] + row["possession"], c["passes"] + row["passes"], c["skaters"] + int(roles[i] in (1, 2))
    for e in seen["events"]:
        if e["kind"] == "shot":
            at = min(e["frame"] + 1, n - 1)
            far = float(np.hypot(puck[at, 0], e["depth"]))
            c = out[e["actor"] // 5]
            c["shots"], c["target"], c["chances"] = c["shots"] + 1, c["target"] + e["target"], c["chances"] + float(chance(far))
            events.append(dict(kind="shot", sample=at, slot=e["actor"], metres=far, target=e["target"]))
        elif e["kind"] == "pass":
            events.append(dict(kind="pass", sample=e["frame"], slot=e["actor"], to=e["receiver"]))
    passed = {e["sample"] for e in events if e["kind"] == "pass"}
    last = 0
    for k, (a, end, i) in enumerate(runs):
        c, way = out[i // 5], 1 if i < 5 else -1
        if a - last >= LOOSE and a not in passed:
            c["first"] += 1
        depth = NET - way * puck[a:end, 2]
        far = np.hypot(puck[a:end, 0], depth)
        c["front"] += int(((far <= 15) & (depth > far / 2)).sum())
        rivals = [j for j in range(10) if j // 5 != i // 5 and roles[j]]
        body_gap = np.linalg.norm(body[end - 1, rivals, :2] - puck[end - 1, [0, 2]], axis=-1).min()
        shot = any(e["kind"] == "shot" and e["slot"] == i and a <= e["sample"] <= end + 6 for e in events)
        sent = k + 1 < len(runs) and runs[k + 1][0] in passed
        alone = end < n and not shot and not sent and gap[end - 1, rivals].min() > 1.25 and body_gap > 3
        c["alone"] += int(alone)
        events.append(dict(kind="carry", sample=a, end=end, slot=i, alone=alone, passed=sent, shot=shot, best=float(np.where(depth > far / 2, far, 99).min())))
        last = end
    span, little, pressed = STUCK
    if n > span:
        keys = ((flag[..., 4] != 0) | (flag[..., 5] != 0)) & (flag[..., 2] < 0.5) & (flag[..., 3] < 0.5)
        total = np.cumsum(np.concatenate((np.zeros((1, 10)), keys)), 0)
        still = (np.linalg.norm(body[span:, :, :2] - body[:-span, :, :2], axis=-1) < little) & (total[span:n] - total[:n - span] >= pressed)
        held = np.zeros((n, 10), bool)
        for d in range(span):
            held[d:d + len(still)] |= still
        fell = (flag[1:, :, 3] > 0.5) & (flag[:-1, :, 3] < 0.5)
        for i in range(10):
            if roles[i] in (1, 2):
                out[i // 5]["stuck"] += int(held[:, i].sum())
                out[i // 5]["falls"] += int(fell[:, i].sum())
    s.counts = out, sorted(events, key=lambda e: e["sample"])
    return s.counts


def pairs(shifts):
    """Both sides of one start together, because one start gives one piece of evidence. Yields the Counter of the brain and of the other."""
    by = defaultdict(lambda: (Counter(), Counter()))
    for s in shifts:
        c, _ = count(s)
        for mine, theirs in ((0, s.side), (1, 1 - s.side)):
            by[s.start][mine].update(c[theirs])
            by[s.start][mine]["shifts"] += 1
    return by


def spread(values):
    """Mean and half the width of a 95% interval from a few independent numbers (Student's t)."""
    t = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 11: 2.20, 19: 2.09, 23: 2.07, 47: 2.01}
    v = np.asarray(values, float)
    free = len(v) - 1
    q = t.get(free) or next((x for k, x in sorted(t.items(), reverse=True) if k <= free), 12.71)
    return float(v.mean()), float(q * v.std(ddof=1) / len(v) ** 0.5) if free else float("nan")


def table(shifts):
    """One line for each line-up. Counts are sums over all its shifts, pucks and stuck times are per minute."""
    out = {}
    for name in sorted({s.lineup for s in shifts}, key=lambda k: LINEUPS.index(k) if k in LINEUPS else 99):
        by = pairs([s for s in shifts if s.lineup == name])
        a, b = Counter(), Counter()
        for x, y in by.values():
            a.update(x)
            b.update(y)
        minutes = a["samples"] / HZ / 60
        net = [(x["chances"] - y["chances"]) / x["shifts"] for x, y in by.values()]
        mid, half = spread(net)
        row = dict(starts=len(by), shifts=a["shifts"], minutes=round(minutes, 1), net=round(100 * mid, 1), net_range=round(100 * half, 1))
        for side, c in (("mine", a), ("theirs", b)):
            row[side] = {k: round(float(c[k]), 2) for k in ("goals", "chances", "shots", "target", "passes", "alone", "first", "falls")}
            row[side] |= dict(puck=round(c["puck"] / HZ / minutes, 1), front=round(c["front"] / HZ / minutes, 2),
                              stuck=round(c["stuck"] / HZ / minutes / max(c["skaters"] / c["shifts"], 1), 2))
        out[name] = row
    return out


def show(rows, mine="the brain", theirs="the other"):
    print(f"Every cell: {mine} / {theirs}. Both play both sides of every start.\n")
    print("| Line-up | Shifts | Goals | Chances | Shots | On target | Passes | Puck, s a minute | In front, s a minute | First at loose pucks | Lost alone "
          "| Stuck, s a minute | Falls | Net chances per 100 shifts |")
    print("|---|" + "--:|" * 13)
    for name, r in rows.items():
        a, b = r["mine"], r["theirs"]
        two = lambda k, f="{:.0f}": f"{f.format(a[k])} / {f.format(b[k])}"
        print(f"| {name} | {r['shifts']} | {two('goals')} | {two('chances', '{:.1f}')} | {two('shots')} | {two('target')} | {two('passes')} | {two('puck', '{:.1f}')} | "
              f"{two('front', '{:.1f}')} | {two('first')} | {two('alone')} | {two('stuck', '{:.1f}')} | {two('falls')} | {r['net']:+.1f} ± {r['net_range']:.1f} |")


def tapes(info, archive, swap=False):
    """A published series: NAME.json with the shifts and NAME.zip with one tape for each. The candidate wears red on odd shifts."""
    doc = json.loads(Path(info).read_text(encoding="utf-8"))
    with zipfile.ZipFile(archive) as z:
        for j, leg in enumerate(doc["legs"]):
            with np.load(io.BytesIO(z.read(f"leg-{j + 1:02d}.npz")), allow_pickle=False) as t:
                yield from_tape({k: t[k] for k in ("f", "b")}, leg, (j + swap) % 2, f"{Path(info).stem} {j + 1}")


def folder(path):
    """All shifts of a folder: an exam, or published series."""
    path, out = Path(path), []
    for mark in sorted(path.glob("*.json")):
        if mark.with_suffix(".zip").exists():
            out += tapes(mark, mark.with_suffix(".zip"))
            continue
        row = json.loads(mark.read_text(encoding="utf-8"))
        if isinstance(row, dict) and row.get("format") == FORMAT:
            with np.load(path / row["folder"] / "tape.npz", allow_pickle=False) as t:
                out.append(from_tape({k: t[k] for k in ("f", "b")}, row, row["side"], mark.stem))
    return out


# ---- playing -------------------------------------------------------------------------------------------------------

FORMAT = "phl.brain.exam.v1"
TOTALS = "gf", "ga", "shots", "targets", "transfers", "controlTicks"


def mode(name):
    return name if name == "5v5" else name + "-g"


def plan(games=GAMES):
    """Every shift of the exam as (line-up, start, colour of our brain). Red has the extra men."""
    return [(name, f"D{k:02d}", side) for name, n in games for k in range(1, n + 1) for side in (0, 1)]


def stalled(ticks, roles):
    """Seconds in which each skater stands at the boards, the net, a goalie or another skater, away from the puck.
    The definition of research/teamplay/recovery.py for every place, from the 100 Hz physics."""
    people = ticks[:, 19:619].reshape(-1, 10, 60)
    at, puck = people[:, :, [4, 6]], ticks[:, None, [4, 6]]
    slow = (np.linalg.norm(people[:, :, [11, 13]], axis=-1) < 1.35) & (np.linalg.norm(at - puck, axis=-1) > 2.8)
    x, z = np.abs(at[..., 0]), np.abs(at[..., 1])
    held = np.hypot(np.maximum(0, np.maximum(z - 41.61, 39.90 - z)), np.maximum(0, x - 1.70)) < 0.88
    held |= (people[..., 52] > 0) | (people[..., 53] > 0)
    out = np.zeros(10)
    for i in range(10):
        if roles[i] not in (1, 2):
            continue
        close = held[:, i].copy()
        for j in range(10):
            reach = 0.95 if roles[j] in (1, 2) else 1.2 if roles[j] and j == (9 if i < 5 else 4) else 0
            if j != i and reach:
                close |= np.linalg.norm(at[:, i] - at[:, j], axis=-1) < reach
        out[i] = (slow[:, i] & close).sum() / 100
    return out


def same_keys(commands, slots):
    """How often a skater keeps all five keys of his last decision. People do it in 88 of 100."""
    keys = commands[:, slots, :5]
    return round(float((keys[1:] == keys[:-1]).all(-1).mean()), 3) if len(keys) > 1 and len(slots) else None


def rehearsal(dest, play, seconds, red=None, blue=None):
    """The wires without the game: skaters slide to where their keys point, the puck glides and sticks to the first blade.
    It writes a tape like research.teamplay.play.leg. Its numbers mean nothing about hockey."""
    from research.teamplay import Shift as Hook

    n = HZ * seconds
    hook = Hook(play, n, red, blue)
    f, b = play.f[-1].copy(), play.b[-1].copy()
    f[0] = f[10] = f[11] = 0
    frames, commands, spent = [SimpleNamespace(f=f.copy(), b=b.copy())], [], []
    skaters = np.isin(play.roles, (1, 2))
    for k in range(n):
        house = np.zeros((10, 12), "f")
        house[skaters, 1] = 1
        begin = time.perf_counter()
        u, _ = hook.step(frames[-1], house, {})
        spent.append(1000 * (time.perf_counter() - begin))
        commands.append(u)
        way = body_axes(b)[1]
        push = u[:, 1:2] * way + u[:, 0:1] * np.stack((way[:, 1], -way[:, 0]), -1)
        speed = np.where(skaters[:, None], 0.95 * b[:, [11, 13]] + 0.35 * push, 0)
        for at, v in ((4, 11), (22, 29)):
            b[:, [at, at + 2]] += speed / HZ
            b[:, [v, v + 2]] = speed
        gap = np.where(skaters, np.linalg.norm(blade(b)[0] - f[4:7], axis=-1), np.inf)
        if gap.min() < 0.9:
            f[[7, 9]] = speed[gap.argmin()] * 1.1
        f[4:7] += f[7:10] / HZ
        for j, wall in ((4, 20), (6, 44)):
            if abs(f[j]) > wall:
                f[j], f[j + 3] = np.clip(f[j], -wall, wall), -f[j + 3]
        f[0] = k + 1
        frames.append(SimpleNamespace(f=f.copy(), b=b.copy()))
    Path(dest).mkdir(parents=True)
    with (Path(dest) / "tape.npz").open("xb") as out:
        np.savez_compressed(out, f=np.stack([v.f for v in frames]), b=np.stack([v.b for v in frames]), commands=np.stack(commands))
    return dict(start=play.id, roles=play.roles.tolist(), frames=n, goal=0, teams=[dict.fromkeys(TOTALS, 0) for _ in range(2)],
                callMsMedianP95Max=np.percentile(spent, [50, 95, 100]).round(2).tolist())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else "untrained"


def write(path, data):
    """Whole or not at all. Windows may hold a file for a moment, so try again."""
    path = Path(path)
    part = path.with_name(path.name + ".part")
    part.write_text(data if isinstance(data, str) else json.dumps(data, indent=1) + "\n", encoding="utf-8")
    for k in range(20):
        try:
            return os.replace(part, path)
        except PermissionError:
            if k == 19:
                raise
            time.sleep(0.25)


def play(out, brain=None, shifts=None, *, seconds=30, minutes=None, game=True, say=print):
    """Play the shifts that are not there yet. Our brain takes every place of its side, the house player the other side.

    One shift is one folder with its tape, and one small file that is written last. So the same call goes on after a stop.
    brain: a file of net.py, or None for a brain that has learned nothing. Returns the number of finished shifts of this brain."""
    from phl_brains.ctu import openings
    from research.brain.player import factory

    if game:
        from research.teamplay.play import leg
    else:
        leg = rehearsal
    out, code, begin, longest, broken, there = Path(out), sha(brain), time.monotonic(), 0, 0, 0
    out.mkdir(parents=True, exist_ok=True)
    make, shifts = factory(brain), shifts or plan()
    for name, start, side in shifts:
        mark = out / f"{name}-{start}-{COLOURS[side]}.json"
        old = json.loads(mark.read_text(encoding="utf-8")) if mark.exists() else {}
        if (old.get("brain"), old.get("seconds"), old.get("game")) == (code, seconds, game) and (out / old["folder"] / "tape.npz").exists():
            there += 1
            continue
        if minutes and time.monotonic() - begin + 1.2 * longest > 60 * minutes:
            say(f"No time for another shift. {there} of {len(shifts)} are there", flush=True)
            break
        if broken == 3:
            say("Three shifts in a row went wrong, so I stop here", flush=True)
            break
        for _ in range(2):                      # a shift that breaks gets a second chance
            where = next(p for k in range(1, 1000) if not (p := out / f"{mark.stem}-{k}").exists())
            clock = time.monotonic()
            try:
                opening, line = openings.schedule([start], mode(name))[0], make()
                result = leg(where, opening, seconds, *((None, line) if side else (line, None)))
                with np.load(where / "tape.npz", allow_pickle=False) as t:
                    commands, ticks = t["commands"], t["ticks"] if "ticks" in t.files else None
            except Exception:
                say(f"{mark.stem} went wrong\n{traceback.format_exc()}", flush=True)
                continue
            still, took = stalled(ticks, result["roles"]) if ticks is not None else np.zeros(10), time.monotonic() - clock
            a, b = ({k: result["teams"][s][k] for k in TOTALS} | dict(stuck=round(float(still[5 * s:5 * s + 4].sum()), 2)) for s in (side, 1 - side))
            write(mark, dict(format=FORMAT, lineup=name, start=start, side=side, brain=code, game=game, seconds=seconds, folder=where.name,
                             roles=result["roles"], goal=result["goal"], frames=result["frames"], mine=a, theirs=b,
                             same=same_keys(commands, [i for i in range(5 * side, 5 * side + 4) if result["roles"][i]]),
                             ms=result["callMsMedianP95Max"], took=round(took, 1)))
            there, longest, broken = there + 1, max(longest, took), 0
            say(f"{mark.stem:14} goals {a['gf']}-{a['ga']}, shots {a['shots']}-{b['shots']}, puck {a['controlTicks'] / 100:.0f}-{b['controlTicks'] / 100:.0f} s, "
                f"{result['frames'] / HZ:.0f} s played in {took:.0f} s", flush=True)
            break
        else:
            broken += 1
    return there


def marks(path):
    """The small files of an exam, in the order of the plan."""
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in Path(path).glob("*-D*-*.json")]
    order = [name for name, _ in GAMES]
    return sorted((r for r in rows if r.get("format") == FORMAT), key=lambda r: (order.index(r["lineup"]), r["start"], r["side"]))


def zero(path):
    """How the house player did in the same places: one row for each of the 120 shifts of research/teamplay/STOCK.md."""
    from research.teamplay.play import totals

    rows = []
    for name in LINEUPS:
        info = Path(path) / f"stock-{name}.json"
        doc = json.loads(info.read_text(encoding="utf-8"))
        with zipfile.ZipFile(info.with_suffix(".zip")) as z:
            for j, leg in enumerate(doc["legs"]):
                side = j % 2
                with np.load(io.BytesIO(z.read(f"leg-{j + 1:02d}.npz")), allow_pickle=False) as t:
                    still = stalled(t["ticks"], leg["roles"])
                    same = same_keys(t["commands"], [i for i in range(5 * side, 5 * side + 4) if leg["roles"][i]])
                mine, theirs = ({k: totals(leg, s)[k] for k in TOTALS} | dict(stuck=round(float(still[5 * s:5 * s + 4].sum()), 2)) for s in (side, 1 - side))
                rows.append(dict(lineup=name, start=leg["start"], side=side, frames=leg["frames"], mine=mine, theirs=theirs, same=same))
    return rows


def by_place(rows, base=None):
    """One line for each line-up, and for each side when one side has more men: our brain, and the house player in the same shifts."""
    order, out = [name for name, _ in GAMES], []
    even = lambda name: name[0] == name[2]
    for name, side in sorted({(r["lineup"], 0 if even(r["lineup"]) else r["side"]) for r in rows}, key=lambda k: (order.index(k[0]), k[1])):
        here = [r for r in rows if r["lineup"] == name and (even(name) or r["side"] == side)]
        line = dict(lineup=name, men=4 if name == "5v5" else int(name[2 * side]), shifts=len(here), minutes=round(sum(r["frames"] for r in here) / HZ / 60, 1))
        line["same"] = round(float(np.mean([r["same"] for r in here if r["same"] is not None] or [0])), 2)
        old = [z for r in here for z in base or () if (z["lineup"], z["start"], z["side"]) == (r["lineup"], r["start"], r["side"])]
        for label, group in (("mine", here), ("house", old)):
            line[label] = {k: [round(sum(r[who][k] for r in group), 1) for who in ("mine", "theirs")] for k in (*TOTALS, "stuck")} if group else None
        out.append(line)
    return out


def lines(rows, base=None):
    """The table of by_place as plain text, one row for each place. In brackets the house player in the same shifts."""
    out = [f"{'place':9}{'shifts':>7}{'goals':>11}{'shots':>13}{'on target':>12}{'passes':>14}{'puck, s':>18}{'stuck, s':>11}{'same keys':>11}"]
    for r in by_place(rows, base):
        a, z = r["mine"], r["house"]

        def cell(k, over=1, one=False):
            text = lambda c: "-".join(f"{v / over:.0f}" for v in (c[k][:1] if one else c[k]))
            return text(a) + (f" ({text(z)})" if z else "")

        def goals(c):
            return f"{c['gf'][0]:.0f}-{c['ga'][0]:.0f}"

        out.append(f"{r['lineup'] + ' as ' + str(r['men']):9}{r['shifts']:7}{goals(a) + (f' ({goals(z)})' if z else ''):>11}{cell('shots'):>13}{cell('targets'):>12}"
                   f"{cell('transfers'):>14}{cell('controlTicks', 100):>18}{cell('stuck', one=True):>11}{r['same']:>11.0%}")
    return out


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=("play", "table", "zero"))
    p.add_argument("folder", type=Path)
    p.add_argument("--brain", type=Path, help="a file of net.py. Without it a brain plays that has learned nothing")
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--minutes", type=float, help="start no shift after this time")
    p.add_argument("--no-game", action="store_true", help="a rehearsal of the wires without the game")
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    if args.what == "zero":
        rows = zero(args.folder)
        write(args.json or HERE / "zero.json", "[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n]\n")
        return print(len(rows), "shifts of the house player")
    if args.what == "play":
        n = play(args.folder, args.brain, seconds=args.seconds, minutes=args.minutes, game=not args.no_game)
        print("\n".join(lines(marks(args.folder), json.loads((HERE / "zero.json").read_text(encoding="utf-8")))))
        raise SystemExit(0 if n else 1)
    rows = table(folder(args.folder))
    show(rows)
    if args.json:
        write(args.json, rows)


if __name__ == "__main__":
    main()
