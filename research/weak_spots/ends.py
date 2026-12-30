"""Every possession from the pickup to its end: how it ended, the best chance that nobody used, and whether a second man took part.

    python -m research.weak_spots.ends exam-read.zip duet-2.zip

Reads the archives of the releases without unpacking them. Exam shifts are only counted here, they teach nothing.
"""
from argparse import ArgumentParser
from collections import Counter
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from phl_brains.ctu.geometry import NET
from research.brain import exam

from . import lost, starts
from .habits import off_line, runs

GROUPS = ("more men", "equal", "fewer men", "alone")
ENDS = ("shot", "swung, no counted shot", "taken by a man", "slipped off, they got it", "left lying", "sent away", "boards or net", "end of the shift")
HOW = {"front": ENDS[2], "side": ENDS[2], "alone": ENDS[3], "sent": ENDS[5], "rink": ENDS[6]}
GAP = 90            # samples without the puck that still belong to one possession, 3 s
LASTS = 6           # a chance must last so many samples, 0.2 s
SHOOT, FEED = 25., 20.          # metres to their net: own chance, chance of a mate


def archive(path):
    """(shift, counted events, who gave the order in our four seats) for every shift of a release archive"""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".json")]
        names = [n for n in names if n.startswith("d/")] or names      # DUET-2: only the team with Read
        for name in names:
            mark = json.loads(z.read(name))
            with np.load(io.BytesIO(z.read(name[:-5] + ".npz")), allow_pickle=False) as t:
                events = mark["events"] if "events" in mark else json.loads(str(t["facts"]))["events"]
                s = exam.Shift(mark["lineup"], mark["start"], mark["side"], t["puck"], t["body"], t["flag"], np.asarray(t["roles"]), mark["goal"], name[:-5])
                yield s, events, t["gave"]


def front(v):
    """The puck is nearer than SHOOT metres and not beside or behind their net."""
    return (v.far < SHOOT) & (NET - v.p[:, 1] > v.far / 2)


def chances(v):
    """(own shot, shot of each mate) for every sample: how often a counted shot from there goes in, 0 where a rival is in the way"""
    own, mate, before = np.zeros(v.n), np.zeros((v.n, 10)), front(v)
    for k in np.flatnonzero(v.we):
        p, rivals = v.p[k], v.x[k, v.theirs]
        clear = lambda a, b, room: (off_line(a[None], b[None], rivals[None]) > room).all()
        if before[k] and clear(p, v.net, .9):
            own[k] = exam.chance(v.far[k])
        for j in v.ours:
            x = v.x[k, j]
            far, way = np.hypot(*(x - v.net)), np.hypot(*(x - p))
            if j != v.own[k] and far < FEED and NET - x[1] > far / 2 and 3 < way < 30 and np.hypot(*(rivals - x).T).min() >= 2.5 and clear(p, x, 1.2) and clear(x, v.net, .9):
                mate[k, j] = exam.chance(far)
    for row in (own, *mate.T):
        for a, b in runs(row > 0):
            if b - a < LASTS:
                row[a:b] = 0
    return own, mate


def possessions(s, side, events, gave=None):
    """One dictionary for every possession of this side. `gave` (our seats only): 1 where the hands swing."""
    v = starts.View(s, side)
    if not v.ours or not v.theirs:
        return []
    mine = [(min(v.n - 1, int(e["tick"] * .3)), e) for e in events if e["event"] in ("shot", "transfer") and e["actor"] // 5 == side]
    shot = lambda c: any(e["event"] == "shot" and e["actor"] == c["slot"] and c["a"] <= k <= c["b"] + 6 for k, e in mine)
    fed = lambda c: c["end"] == "mate" and any(e["event"] == "transfer" and e["actor"] == c["slot"] and c["b"] - 4 <= k <= c["b"] + 45 for k, e in mine)
    out = []
    for c in lost.carries(s, side):
        end = "shot" if shot(c) else "again" if c["end"] == "shot" else c["end"]
        if not (out and out[-1]["end"] in ("mate", "again") and c["a"] - out[-1]["b"] <= GAP):
            out.append(dict(a=c["a"], held=[], passes=0))
        out[-1]["held"].append(np.arange(c["a"], c["b"]))
        out[-1].update(b=c["b"], end=end, why=c["why"], passes=out[-1]["passes"] + fed(c))
    own, mate = chances(v)
    before = front(v)
    puck, body = np.asarray(s.puck, float), np.asarray(s.body, float)
    near = np.linalg.norm(body[:, :, 7:10] - puck[:, None, :3], axis=-1)
    near = np.minimum(near, np.where((puck[:, 1] < 1.2)[:, None], np.linalg.norm(v.x - v.p[:, None], axis=-1) - .35, 9))
    more = len(v.ours) - len(v.theirs)
    for p in out:
        a, b, held = p["a"], p["b"], np.concatenate(p.pop("held"))
        swung = gave is not None and bool((gave[a:b + 6] == 1).any())
        if p["end"] in ("mate", "again"):
            p["end"] = "end" if b > v.n - GAP else "left lying"
        scored = s.goal and (s.goal > 0) == (side == 0) and p is out[-1] and b > v.n - GAP
        p["end"] = ENDS[0] if p["end"] == "shot" or scored else ENDS[1] if swung else HOW[p["why"]] if p["end"] == "lost" else p["end"] if p["end"] == "left lying" else ENDS[7]
        w = np.arange(a, b)[v.we[a:b]]
        early = w[w < v.n - 15] if (w < v.n - 15).any() else w[:1]
        shoot, feed = own[early].max(), mate[early].max()
        p["unused"] = None if p["end"] == "shot" or p["passes"] or not max(shoot, feed) else "pass" if feed > shoot else "shot"
        z = np.arange(a, min(v.n, b + 30))
        carrier = v.own[np.maximum.accumulate(np.where(v.we[z], z, a))]
        p["second"] = len(set(v.own[w])) > 1 or any(near[k, j] < .5 for k, i in zip(z, carrier) for j in v.ours if j != i)
        p.update(film=s.name, group="alone" if len(v.ours) == 1 else GROUPS[1 - np.sign(more)], seconds=len(held) / 30, start=v.far[held[0]], nearest=v.far[held].min(), last=v.far[held[-1]], front=(before[w]).sum() / 30)
    return out


def table(rows):
    """The table of the page, in Markdown"""
    count = lambda f: [sum(f(p) and p["group"] == g for p in rows) for g in GROUPS] + [sum(map(f, rows))]
    lines = ["| | More men | Equal | Fewer men | Alone | All |", "|:--|--:|--:|--:|--:|--:|", "| **Possessions** | " + " | ".join(f"**{n}**" for n in count(lambda p: True)) + " |"]
    for e in ENDS:
        lines.append(f"| {e[0].upper() + e[1:]} | " + " | ".join(map(str, count(lambda p: p["end"] == e))) + " |")
    lines.append("| A second man of ours touched it or came within half a metre | " + " | ".join(map(str, count(lambda p: p["second"]))) + " |")
    for kind in ("shot", "pass"):
        lines.append(f"| Best chance not used: a {kind} | " + " | ".join(map(str, count(lambda p: p["unused"] == kind))) + " |")
    return "\n".join(lines)


def main():
    p = ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("archives", type=Path, nargs="+", help="exam-read.zip, duet-2.zip")
    ours, theirs = [], []
    for path in p.parse_args().archives:
        for s, events, gave in archive(path):
            ours += possessions(s, s.side, events, gave)
            theirs += possessions(s, 1 - s.side, events)
    for name, rows in (("Our side", ours), ("The other side", theirs)):
        time = sum(q["seconds"] for q in rows)
        print(f"\n{name}: {time:.0f} s with the puck\n\n{table(rows)}\n")
        for e in ENDS:
            q = [x for x in rows if x["end"] == e]
            if q:
                print(f"{e:<26} {sum(x['seconds'] for x in q):4.0f} s, metres to the net at the start, nearest, end: " + ", ".join(f"{np.median([x[k] for x in q]):.0f}" for k in ("start", "nearest", "last")))


if __name__ == "__main__":
    main()
