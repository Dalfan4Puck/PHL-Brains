"""The exam: how well does a brain play in every line-up?

    python -m research.brain.exam table stock                      # Codex's 120 shifts of the house player, --fetch downloads them
    python -m research.brain.exam table FOLDER                     # any finished series: tapes of the game, of a rink or of people

Every source is counted by the same code from the same arrays (point 1 of the contract in README.md, thirty times a second), so a number
from the practice rink and a number from the game mean the same. Needs NumPy. The events come from phl_brains/ctu/tracking.py.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import io
import json
import zipfile

import numpy as np

from phl_brains.ctu import tracking
from phl_brains.ctu.geometry import NET, blade, body_axes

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
    """All shifts of a folder with published series."""
    path = Path(path)
    return [s for info in sorted(path.glob("*.json")) if info.with_suffix(".zip").exists() for s in tapes(info, info.with_suffix(".zip"))]


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=("table",))
    p.add_argument("source", type=Path)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    rows = table(folder(args.source))
    show(rows)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
