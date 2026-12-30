"""How does he lose the puck, what does he do with it at his own net, and what comes of a free road? For our brain, for the other side, for people.

    python -m research.weak_spots.lost local/night/exam                # any exam folder of research/brain, both sides
    python -m research.weak_spots.lost local/night/exam --people 6     # and open games of people beside them, never the check games

A carry is one man's time with the puck. It is lost when a rival has the puck next. The reason is the first one that fits:

    sent     it left his stick with 9 m/s or more (12 if a rival was at it): a pass, a dump or a shot that they got
    front    a blade or a body of theirs was at the puck (1.3 m), and one second earlier that man was in front of him, 2 m away or more
    side     the same, but he came from behind or beside, or was on him already
    rink     a net within 2 m, or the boards within half a metre before they had it
    alone    none of this. It left his stick and nobody was near

Compare free roads only in the same class of speed. A man who is already on his way takes nearly every one, whoever he is.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from phl_brains.ctu.geometry import NET, board
from research.brain import exam
from research.weak_spots import habits, starts

WHY = dict(alone="It left his stick, nobody near", front="To a man he had in front of him", side="To a man from behind, beside or on him", rink="At the boards or a net",
           sent="He sent it away himself")
SPEED = {"under 1 m/s to the net": (-99, 1), "1 to 4 m/s": (1, 4), "over 4 m/s": (4, 99)}
HOME = 12                                       # metres: "at the own net"


def carries(s, side):
    """[dict(slot, a, b, end, why, home)]: end is lost, mate, again, shot or end. home: the way to the own net at the start, and samples under HOME metres"""
    v, way = starts.View(s, side), 1 - 2 * side
    if not v.ours or not v.theirs:
        return []
    body, move = np.asarray(s.body, float), np.asarray(s.puck, float)[:, [3, 5]]
    face, tip, wall = body[..., 4:6] * way, body[..., [7, 9]] * way, board(v.p.astype("f4"))[0]
    shots = [e for e in exam.count(s)[1] if e["kind"] == "shot"]
    spells, home, out = habits.joined(s.puck, s.body, s.flag, s.roles), np.linalg.norm(v.p - v.home, axis=-1), []
    for (i, a, b), after in zip(spells, [*spells[1:], None]):
        if i not in v.ours:
            continue
        end = ("shot" if any(e["slot"] == i and a <= e["sample"] <= b + 6 for e in shots) else "end" if after is None else "again" if after[0] == i
               else "mate" if after[0] in v.ours else "lost")
        out.append(row := dict(slot=int(i), a=int(a), b=int(b), end=end, why=None, home=float(home[a]), low=int((home[a:b] < HOME).sum())))
        if end != "lost":
            continue
        last, before, near = b - 1, max(a, b - 31), slice(max(a, b - 6), min(v.n, b + 4))
        man = v.theirs[int(v.gap[last, v.theirs].argmin())]
        reach = min(np.linalg.norm(tip[near][:, v.theirs] - v.p[near][:, None], axis=-1).min(), v.gap[near][:, v.theirs].min() - .3)
        fast, to = np.linalg.norm(move[b:b + 10], axis=-1).max(initial=0), v.x[before, man] - v.x[before, i]
        ahead, x, z = to @ face[before, i] > 0 and np.linalg.norm(to) >= 2, *v.p[last]
        row["why"] = ("sent" if fast >= (12 if reach < 1.3 else 9) else ("front" if ahead else "side") if reach < 1.3
                      else "rink" if np.hypot(x, abs(z) - NET) < 2 or wall[last:max(b, min(after[1], last + 46))].min() < .5 else "alone")
    return out


def ways(s, side):
    """[(speed to the net in m/s, taken)] for every free road"""
    v, out = starts.View(s, side), []
    for q, k, slot in starts.situations(v):
        if q == "go" and k > 3 and (yes := starts.verdict(q, v, k)) is not None:
            to = v.net - v.x[k, slot]
            out.append((float((v.x[k, slot] - v.x[k - 3, slot]) @ to / np.linalg.norm(to) * 10), yes))
    return out


def ask(rows):
    """rows: (shift, side). Everything that the table needs"""
    c, seconds = Counter(), 0
    for s, side in rows:
        seconds, c["shots"] = seconds + len(s.puck) / 30, c["shots"] + exam.count(s)[0][side]["shots"]
        for r in carries(s, side):
            c["puck"] += (r["b"] - r["a"]) / 30
            c["low"] += r["low"] / 30
            c[r["end"]] += 1
            c[r["why"]] += r["why"] is not None
            if r["home"] < HOME:
                c["home"] += 1
                c["home lost"] += r["why"] not in (None, "sent")
        for u, yes in ways(s, side):
            name = next(n for n, (lo, hi) in SPEED.items() if lo <= u < hi)
            c[name], c[name, "yes"] = c[name] + 1, c[name, "yes"] + yes
    c["minutes"] = seconds / 60
    return c


def show(columns):
    """columns: {name: counts of ask()}"""
    line = lambda name, f: print(f"| {name} | " + " | ".join(f(c) for c in columns.values()) + " |")
    print("| | " + " | ".join(columns) + " |\n|:--|" + "--:|" * len(columns))
    line("Seconds with the puck a minute", lambda c: f"{c['puck'] / c['minutes']:.1f}")
    line("Shots, minutes", lambda c: f"{c['shots']} in {c['minutes']:.0f}")
    line("**Lost in a minute with the puck**", lambda c: f"**{60 * c['lost'] / max(c['puck'], 1):.1f}** ({c['lost']})")
    for why, name in WHY.items():
        line(name, lambda c: f"{60 * c[why] / max(c['puck'], 1):.1f} ({c[why]})")
    line(f"Seconds with the puck under {HOME} m from the own net, a minute", lambda c: f"{c['low'] / c['minutes']:.1f}")
    line("Carries that begin there, lost without sending it away", lambda c: f"{c['home lost']} of {c['home']}")
    for name in SPEED:
        line(f"Free road taken, {name}", lambda c: f"{c[name, 'yes']} of {c[name]}")


def main():
    p = ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folder", type=Path, help="an exam folder")
    p.add_argument("--people", type=int, default=0, help="so many open games of people beside them, half a minute for ten")
    a = p.parse_args()
    shifts = exam.folder(a.folder)
    columns = {"Our brain": ask([(s, s.side) for s in shifts]), "The other side": ask([(s, 1 - s.side) for s in shifts])}
    if a.people:
        games = [f"G{g:03d}" for g in range(3, 113, 4) if not 85 <= g <= 89][:a.people]
        columns["People"] = ask([(s, side) for _, s, side in habits.people(games)])
    show(columns)


if __name__ == "__main__":
    main()
