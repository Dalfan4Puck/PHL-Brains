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
from threading import Thread
from types import SimpleNamespace
import hashlib
import io
import json
import os
import subprocess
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
JAM = 30, 1.0                                   # samples, metres a second: a direction key held for this long and never faster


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


def jams(keys, speed):
    """Samples in which each player holds strafe or drive and gets nowhere, for a second or longer. The rule of tests/test_break_jams.py.
    keys T, players, 2 (strafe and drive) and speed T, players in metres a second."""
    held = (np.asarray(keys) != 0).any(-1) & (np.asarray(speed) < JAM[1])
    edge = np.diff(held.astype(int), axis=0, prepend=0, append=0)
    out = np.zeros(held.shape[1], int)
    for i in range(held.shape[1]):
        long = np.flatnonzero(edge[:, i] < 0) - np.flatnonzero(edge[:, i] > 0)
        out[i] = long[long >= JAM[0]].sum()
    return out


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
    skaters = np.isin(roles, (1, 2))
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
    stuck = jams(flag[..., 4:6], np.linalg.norm(body[..., 2:4], axis=-1))
    fell = ((flag[1:, :, 3] > 0.5) & (flag[:-1, :, 3] < 0.5)).sum(0)
    for i in np.flatnonzero(skaters):
        out[i // 5]["jam"] += int(stuck[i])
        out[i // 5]["falls"] += int(fell[i])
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
                              jam=round(c["jam"] / HZ / minutes / max(c["skaters"] / c["shifts"], 1), 2))
        out[name] = row
    return out


def show(rows, mine="the brain", theirs="the other"):
    print(f"Every cell: {mine} / {theirs}. Both play both sides of every start.\n")
    print("| Line-up | Shifts | Goals | Chances | Shots | On target | Passes | Puck, s a minute | In front, s a minute | First at loose pucks | Lost alone "
          "| Jammed, s a minute | Falls | Net chances per 100 shifts |")
    print("|---|" + "--:|" * 13)
    for name, r in rows.items():
        a, b = r["mine"], r["theirs"]
        two = lambda k, f="{:.0f}": f"{f.format(a[k])} / {f.format(b[k])}"
        print(f"| {name} | {r['shifts']} | {two('goals')} | {two('chances', '{:.1f}')} | {two('shots')} | {two('target')} | {two('passes')} | {two('puck', '{:.1f}')} | "
              f"{two('front', '{:.1f}')} | {two('first')} | {two('alone')} | {two('jam', '{:.1f}')} | {two('falls')} | {r['net']:+.1f} ± {r['net_range']:.1f} |")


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
            tape, sheet = path / row["folder"] / "tape.npz", path.parent / "answers" / f"{row['folder']}.npz"
            with np.load(tape if tape.exists() else sheet, allow_pickle=False) as t:
                if tape.exists():
                    out.append(from_tape({k: t[k] for k in ("f", "b")}, row, row["side"], mark.stem))
                else:                           # the small zip of tonight.py has only the states of research/brain/house.py
                    roles = np.asarray(row["roles"])
                    out.append(Shift(row["lineup"], row["start"], row["side"], t["puck"], t["body"], t["flag"], roles, row["goal"], mark.stem))
    return out


# ---- playing -------------------------------------------------------------------------------------------------------

FORMAT = "phl.brain.exam.v1"
TOTALS = "gf", "ga", "shots", "targets", "transfers", "controlTicks"


def mode(name):
    return name if name == "5v5" else name + "-g"


def plan(games=GAMES):
    """Every shift of the exam as (line-up, start, colour of our brain). Red has the extra men."""
    return [(name, f"D{k:02d}", side) for name, n in games for k in range(1, n + 1) for side in (0, 1)]


def place(name, start):
    """The opening and its dice: D01 to D06 of the game, always with the same dice, or a shift out of a list of fixed.py by its id."""
    if start[1:].isdigit():
        from phl_brains.ctu import openings
        return openings.schedule([start], mode(name))[0], 0
    from research.brain.fixed import find
    number, *_, opening = find(start)
    return opening, number


def jammed(tape, roles):
    """Seconds of jams of the red and of the blue skaters together, from the orders that were given."""
    n, b = len(tape["commands"]), tape["b"]
    long = jams(tape["commands"][..., :2], np.hypot(b[:n, :, 11], b[:n, :, 13])) * np.isin(roles, (1, 2)) / HZ
    return [round(float(long[s:s + 4].sum()), 2) for s in (0, 5)]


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
    commands = np.stack(commands).astype("f4")
    extra = np.zeros((n + 1, 10, 12), "f4")                    # the first two columns are the aim of the stick
    extra[1:, :, :2] = commands[:, :, 6:8]
    with (Path(dest) / "tape.npz").open("xb") as out:
        np.savez_compressed(out, f=np.stack([v.f for v in frames]), b=np.stack([v.b for v in frames]), commands=commands, extra=extra,
                            spin=np.repeat(play.spin[None], n + 1, 0))
    result = dict(start=play.id, mode=play.name, roles=play.roles.tolist(), frames=n, duration=n, goal=0, teams=[dict.fromkeys(TOTALS, 0) for _ in range(2)],
                  callMsMedianP95Max=np.percentile(spent, [50, 95, 100]).round(2).tolist())
    write(Path(dest) / "score.json", result)
    return result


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


def read(mark):
    """One small file of the exam. A power cut can leave an empty one, then the shift was not played."""
    try:
        row = json.loads(Path(mark).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return row if isinstance(row, dict) else {}


FRESH = "D01", "D02"                            # no lesson begins there, see HELD in corpus.py
# The ways to play an exam, options of player.Player. "odd" is run 1: dice as the brain has learned them, and half of the starts hide its last
# order. "calm" never shows it and throws milder dice for the feet, because with free dice a brain that does not see its last order turns the
# drive key round twice a second (CLAUDE-BREAKER, issue 21). Another way is another exam, so it stands in every mark.
WAYS = dict(odd={}, calm=dict(hide=True, heat=[.3, .5, .5, .5]))


def watch(clock, say=print, *, every=10, old=300, end=None):
    """Ends this process, and the game that it has started, when the loop that has started it is gone. The loop writes its clock.json all the time.
    A file that nobody writes while we run says nothing: then somebody has started us by hand, or the loop does not write in this part."""
    def look():
        seen, ticks, late = None, 0, 0
        while late < 4:                         # after a sleep of the computer the loop needs a moment too
            time.sleep(every)
            try:
                now = clock.stat().st_mtime
            except OSError:
                continue
            ticks, seen = ticks + (seen is not None and now != seen), now
            late = late + 1 if ticks > 1 and time.time() - now > old else 0
        say("SUMMARY THE LOOP THAT STARTED THIS IS GONE, so this process ends itself", flush=True)
        if end:
            return end()
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(os.getpid())], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os._exit(3)

    Thread(target=look, daemon=True).start()


def play(out, brain=None, shifts=None, *, seconds=30, minutes=None, game=True, hide="odd", way="odd", say=print, rule=None):
    """Play the shifts that are not there yet. Our brain takes every place of its side, the house player the other side.

    One shift is one folder with its tape, and one small file that is written last. So the same call goes on after a stop.
    brain: a file of net.py, or None for a brain that has learned nothing. Returns the number of finished shifts of this brain.
    hide: may the brain see its own last order? "no" always, "yes" never, "odd" not in D01, D03 and D05. A brain that has learned
    from films can fall in love with its last order and repeat it for ever, so one exam shows both.
    way: a name in WAYS or options of player.Player. It stands in every mark, and a folder keeps to one way for each brain.
    rule: something else than a brain, as (its name, a function that plays one shift), see bar.py."""
    way = json.loads(json.dumps(dict(name=way, **WAYS[way]) if isinstance(way, str) else way))
    if rule is None:
        from research.brain.player import factory
        if game:
            from research.teamplay.play import leg
        else:
            leg = rehearsal
        make = {h: factory(brain, **{"hide": h, **{k: v for k, v in way.items() if k != "name"}}) for h in (False, True)}
    out, code, begin, longest, broken, there = Path(out), rule[0] if rule else sha(brain), time.monotonic(), 0, 0, 0
    out.mkdir(parents=True, exist_ok=True)
    shifts = shifts or plan()
    if any(r.get("brain") == code and r.get("way", dict(name="odd")) != way for r in marks(out)):
        raise SystemExit(f"This brain has played its exam in {out.name} in another way. Two ways never mix, so give this one a folder of its own")
    if (clock := out.resolve().parent / "clock.json").exists():
        watch(clock, say)

    def stuck(shift):
        """Two folders and no result: this shift has stopped an earlier start twice, so it comes last."""
        stem = f"{shift[0]}-{shift[1]}-{COLOURS[shift[2]]}"
        return not (out / f"{stem}.json").exists() and len(list(out.glob(f"{stem}-*"))) > 1

    for name, start, side in sorted(shifts, key=stuck):
        mark = out / f"{name}-{start}-{COLOURS[side]}.json"
        old, hidden = read(mark), bool(way.get("hide", hide == "yes" or hide == "odd" and start[1:].isdigit() and int(start[1:]) % 2 == 1))
        if [old.get(k) for k in ("brain", "seconds", "game", "hide")] == [code, seconds, game, hidden] and (out / old["folder"] / "tape.npz").exists():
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
                opening, dice = place(name, start)
                if rule:
                    result = rule[1](where, opening, side, seconds, game)
                else:
                    line = make[hidden]()
                    if dice:
                        line.seed = dice
                    result = leg(where, opening, seconds, *((None, line) if side else (line, None)))
                with np.load(where / "tape.npz", allow_pickle=False) as t:
                    tape = {k: t[k] for k in ("b", "commands")}
            except Exception:
                say(f"{mark.stem} went wrong\n{traceback.format_exc()}", flush=True)
                try:
                    (where / "tape.npz").unlink(missing_ok=True)   # nobody shall count half a shift
                except PermissionError:         # Windows holds it. Without a mark it does not count
                    pass
                continue
            still, took = jammed(tape, result["roles"]), time.monotonic() - clock
            a, b = ({k: result["teams"][s][k] for k in TOTALS} | dict(jam=still[s]) for s in (side, 1 - side))
            write(mark, dict(format=FORMAT, lineup=name, start=start, side=side, brain=code, hide=hidden, way=way, game=game, seconds=seconds, folder=where.name,
                             roles=result["roles"], goal=result["goal"], frames=result["frames"], mine=a, theirs=b,
                             same=same_keys(tape["commands"], [i for i in range(5 * side, 5 * side + 4) if result["roles"][i]]),
                             ms=result.get("callMsMedianP95Max"), took=round(took, 1)))
            there, longest, broken = there + 1, max(longest, took), 0
            say(f"{mark.stem:14} goals {a['gf']}-{a['ga']}, shots {a['shots']}-{b['shots']}, puck {a['controlTicks'] / 100:.0f}-{b['controlTicks'] / 100:.0f} s, "
                f"{result['frames'] / HZ:.0f} s played in {took:.0f} s", flush=True)
            break
        else:
            broken += 1
    return there


def marks(path):
    """The small files of an exam, in the order of the plan."""
    rows = [read(p) for p in Path(path).glob("*-*-*.json")]
    order = [name for name, _ in GAMES]
    return sorted((r for r in rows if r.get("format") == FORMAT and {"lineup", "start", "side", "mine"} <= set(r)), key=lambda r: (order.index(r["lineup"]), r["start"], r["side"]))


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
                    tape = {k: t[k] for k in ("b", "commands")}
                still, same = jammed(tape, leg["roles"]), same_keys(tape["commands"], [i for i in range(5 * side, 5 * side + 4) if leg["roles"][i]])
                mine, theirs = ({k: totals(leg, s)[k] for k in TOTALS} | dict(jam=still[s]) for s in (side, 1 - side))
                rows.append(dict(lineup=name, start=leg["start"], side=side, frames=leg["frames"], mine=mine, theirs=theirs, same=same))
    return rows


def by_place(rows, base=None):
    """One line for each line-up, and for each side when one side has more men: our brain, and the house player in the same shifts."""
    order, out = [name for name, _ in GAMES], []
    even = lambda name: name[0] == name[2]
    for name, side in sorted({(r["lineup"], 0 if even(r["lineup"]) else r["side"]) for r in rows}, key=lambda k: (order.index(k[0]), k[1])):
        here = [r for r in rows if r["lineup"] == name and (even(name) or r["side"] == side)]
        line = dict(lineup=name, men=4 if name == "5v5" else int(name[2 * side]), shifts=len(here), minutes=max(sum(r["frames"] for r in here), 1) / HZ / 60)
        line["same"] = round(float(np.mean([r["same"] for r in here if r["same"] is not None] or [0])), 2)
        old = [z for r in here for z in base or () if (z["lineup"], z["start"], z["side"]) == (r["lineup"], r["start"], r["side"])]
        for label, group in (("mine", here), ("house", old)):
            line[label] = {k: [round(sum(r[who][k] for r in group), 1) for who in ("mine", "theirs")] for k in (*TOTALS, "jam")} if group else None
            if group:                           # his shifts may have been longer than ours, a goal ends one
                line[label]["minutes"] = max(sum(r["frames"] for r in group), 1) / HZ / 60
        out.append(line)
    return out


def lines(rows, base=None):
    """The table of by_place as plain text, one row for each place. In brackets the house player in the same shifts.
    his last keys: in so many decisions he gave the same five keys as in the one before. It is not agreement with a teacher."""
    heads = ("place", 9), ("shifts", 7), ("goals", 11), ("shots", 13), ("a min of puck", 14), ("on target", 11), ("passes", 13), ("puck, s", 16), ("jam, s/min", 12), ("his last keys", 15)
    out = ["".join(f"{h:{'<' if k == 0 else '>'}{w}}" for k, (h, w) in enumerate(heads))]
    for r in by_place(rows, base):
        a, z = r["mine"], r["house"]
        cell = lambda f: f(a) + (f" ({f(z)})" if z else "")
        both = lambda k, over=1: cell(lambda c: "-".join(f"{v / over:.0f}" for v in c[k]))
        name = r["lineup"]
        cells = (name if name[0] == name[2] else f"{name} as {r['men']}", str(r["shifts"]), cell(lambda c: f"{c['gf'][0]:.0f}-{c['ga'][0]:.0f}"), both("shots"),
                 cell(lambda c: f"{c['shots'][0] / max(c['controlTicks'][0] / 6000, 1 / 60):.1f}"), both("targets"), both("transfers"), both("controlTicks", 100),
                 cell(lambda c: f"{c['jam'][0] / c['minutes'] / r['men']:.1f}"), f"{r['same']:.0%}")
        out.append("".join(f"{c:{'<' if k == 0 else '>'}{w}}" for k, (c, (_, w)) in enumerate(zip(cells, heads))))
    return out


def told(rows):
    """The table for a summary: what stands in the brackets, the starts that no lesson knows, then the others."""
    base = json.loads((HERE / "zero.json").read_text(encoding="utf-8"))
    if len({(r.get("brain"), json.dumps(r.get("way", dict(name="odd")))) for r in rows}) > 1:
        yield "TWO BRAINS OR TWO WAYS TO PLAY ARE MIXED IN THIS TABLE"
    yield "In brackets the house player in our place in the same shifts, but against Gather (1v1) or a line with Cradle Lines. We meet the plain house player"
    new, seen = ([r for r in rows if (r["start"] in FRESH) == fresh] for fresh in (True, False))
    yield from lines(new, base)
    if seen:
        yield "The same from D03 to D06. Lessons of other bots begin there, so these starts are not new to him. No lesson begins at D01 or D02"
        yield from lines(seen, base)[1:]


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=("play", "table", "zero"))
    p.add_argument("folder", type=Path)
    p.add_argument("--brain", type=Path, help="a file of net.py. Without it a brain plays that has learned nothing")
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--minutes", type=float, help="start no shift after this time")
    p.add_argument("--no-game", action="store_true", help="a rehearsal of the wires without the game")
    p.add_argument("--way", choices=WAYS, default="odd", help="calm: never shows the last order and throws milder dice for the feet. Its own folder, please")
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    if args.what == "zero":
        rows = zero(args.folder)
        write(args.json or HERE / "zero.json", "[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n]\n")
        return print(len(rows), "shifts of the house player")
    if args.what == "play":
        n = play(args.folder, args.brain, seconds=args.seconds, minutes=args.minutes, game=not args.no_game, way=args.way)
        print("\n".join(told(marks(args.folder))))
        raise SystemExit(0 if n else 1)
    rows = table(folder(args.folder))
    show(rows)
    if args.json:
        write(args.json, rows)


if __name__ == "__main__":
    main()
