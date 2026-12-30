"""How would you beat this team? Habits of one side, counted from the arrays of the contract (research/brain/README.md, point 1).

    python -m research.weak_spots.habits stock link            # the house player in ten line-ups: 120 published shifts and 60 against Link
    python -m research.weak_spots.habits people                # the same questions to people, eight open games

`habits(shift, side)` works for a shift of the game, a stretch of a people's game and a rink of the practice rink. Every rule is one line
of RULES. A habit is only a hole if people on full lines do not have it, or if it stays the same when the numbers on the ice change.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np

from phl_brains.ctu.geometry import NET
from research.brain import exam

HERE = Path(__file__).resolve().parent
HZ = 30
RULES = {
    "road": "They have the puck in our half, in front of our goal line, and none of our skaters is within 2 m of the straight line from the puck to the middle of our net",
    "behind": "The same seconds: none of our skaters is nearer to our net than the puck",
    "late": "A spell of theirs in which none of our skaters comes within 2.5 m of the puck, from its first sample to one second after it",
    "alone": "A spell of theirs of one second or longer in which no second skater of ours comes within 5 m of the puck",
    "ran": "We had it, they have it next, and it was neither hit away (10 m/s or more) nor taken (they had it within 0.3 s, a rival within 3 m)",
    "free": "The puck is in our zone and a man of theirs without it stands within 10 m of our net, in front, with none of our skaters within 3 m",
    "tired": "A skater of ours has less than 20% in his sprint tank",
    "open": "We lost it in their half and none of our skaters was nearer to our net than the puck when they got it",
}
PEOPLE = "G003", "G017", "G031", "G045", "G059", "G073", "G087", "G101"


def runs(mask):
    edge = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask).astype(int), 0]))
    return list(zip(edge[::2], edge[1::2]))


def joined(puck, body, flag, roles):
    """Who has the puck: [slot, first sample, end]. Two spells of one man with a third of a second or less between them are one."""
    out = []
    for a, b, i in exam.spells(puck, body, flag, roles)[0]:
        if out and out[-1][0] == i and a - out[-1][2] <= 10:
            out[-1][2] = b
        else:
            out.append([i, a, b])
    return out


def off_line(a, b, q):
    """Distance of the points q (T, k, 2) from the lines a to b (T, 2 each)"""
    d = b - a
    u = np.clip(((q - a[:, None]) * d[:, None]).sum(-1) / np.maximum((d ** 2).sum(-1), 1)[:, None], 0, 1)
    return np.linalg.norm(a[:, None] + u[..., None] * d[:, None] - q, axis=-1)


def habits(s, side):
    """s: research.brain.exam.Shift. side: 0 red or 1 blue, whose habits. A Counter of seconds and counts, and the moments
    (rule, first sample, end, slot of the man with the puck or of the free man)."""
    way, roles, n = 1 - 2 * side, np.asarray(s.roles), len(s.puck)
    ours = [i for i in range(side * 5, side * 5 + 4) if roles[i]]
    theirs = [i for i in range(5 - side * 5, 9 - side * 5) if roles[i]]
    p, x = np.asarray(s.puck, float)[:, [0, 2]] * way, np.asarray(s.body, float)[..., :2] * way
    home = np.array([0., -NET])
    c, moments = Counter(shifts=1, seconds=n / HZ), []
    if not ours or not theirs:
        return c, moments
    turns = joined(s.puck, s.body, s.flag, roles)
    own = np.full(n, -1)
    for i, a, b in turns:
        own[a:b] = i
    has = np.isin(own, theirs)
    gap = np.linalg.norm(x[:, ours] - p[:, None], axis=-1)
    near = np.sort(gap, 1)
    puck_home, men_home = np.linalg.norm(p - home, axis=-1), np.linalg.norm(x - home, axis=-1)
    c["they have it"], c["we have it"] = has.sum() / HZ, np.isin(own, ours).sum() / HZ
    # the road to our net
    half = has & (p[:, 1] < 0) & (p[:, 1] > -NET)
    road = half & (off_line(p, np.broadcast_to(home, p.shape), x[:, ours]) > 2).all(1)
    behind = half & ~(men_home[:, ours] < puck_home[:, None]).any(1)
    c["half"], c["road"], c["behind"] = half.sum() / HZ, road.sum() / HZ, behind.sum() / HZ
    c["shifts with road"] = int(road.sum() >= HZ)
    moments += [("road", a, b, int(own[a])) for a, b in runs(road) if b - a >= HZ // 2]
    # their spells: do we come, and with how many
    for i, a, b in turns:
        if i in theirs:
            if b - a >= 5:
                c["their spells"] += 1
                if near[a:b + HZ, 0].min() > 2.5:
                    c["late"] += 1
                    moments.append(("late", a, b, i))
            if b - a >= HZ and len(ours) > 1:
                c["their long spells"] += 1
                if near[a:b, 1].min() > 5:
                    c["alone"] += 1
                    moments.append(("alone", a, b, i))
    # our own losses
    for (i, a, b), (j, a2, b2) in zip(turns, turns[1:]):
        if i in ours and j in theirs:
            e = min(b, n - 1)
            speed = np.linalg.norm(s.puck[min(b + 4, n - 1)][[3, 5]])
            rival = np.linalg.norm(x[e, theirs] - p[e], axis=-1).min()
            how = "hit" if speed >= 10 else "taken" if a2 - b <= 9 and rival < 3 else "ran"
            c["losses"], c[how] = c["losses"] + 1, c[how] + 1
            c["losses " + ("own zone" if p[e, 1] < -15 else "middle" if p[e, 1] <= 15 else "their zone")] += 1
            if how == "ran":
                moments.append(("ran", a, b, i))
            if p[e, 1] > 0:
                c["losses in their half"] += 1
                if not (men_home[a2, ours] < puck_home[a2]).any():
                    c["open"] += 1
                    moments.append(("open", a2, b2, j))
    # their man at our net
    zone = p[:, 1] < -15
    for j in theirs:
        there = zone & (own != j) & (men_home[:, j] < 10) & (x[:, j, 1] > -NET)
        free = there & (np.linalg.norm(x[:, ours] - x[:, [j]], axis=-1).min(1) > 3)
        c["man at net"], c["free"] = c["man at net"] + there.sum() / HZ, c["free"] + free.sum() / HZ
        moments += [("free", a, b, j) for a, b in runs(free) if b - a >= HZ // 2]
    c["skater seconds"], c["tired"] = len(ours) * n / HZ, (np.asarray(s.body)[:, ours, 6] < .2).sum() / HZ
    return c, moments


# ---- where the shifts come from. Every file is checked by size and SHA-256 before it is opened.

def taped(tape, leg, side, name):
    """exam.from_tape, and which hand everybody shoots with"""
    s = exam.from_tape(tape, leg, side, name)
    s.hand = np.sign(tape["b"][0, :, 1]) * (np.asarray(s.roles) > 0)
    return s


def stock(folder=Path("local/stock"), fetch=False):
    """(name, exam.Shift, side of the house player) for the 120 shifts of the zero line"""
    from research.teamplay import stock as made
    for lineup in made.FORMATS:
        for j, leg, tape in made.shifts(lineup, folder, fetch=fetch):
            side = (j - 1) % 2
            yield f"stock-{lineup} {j}", taped(tape, leg, side, lineup), side


def link(folder=Path("local/link"), fetch=False):
    """The house player against Link: 20 shifts each in 1v1, 2v2 and 5v5"""
    from research.teamplay.link import records
    for trial in ("duel", "pair", "team"):
        for j, leg, tape in records.shifts(trial, folder, fetch=fetch):
            side = j % 2
            yield f"link-{trial} {j}", taped(tape, leg, side, trial), side


def flow(folder=Path("local/flow"), fetch=False):
    """Our newest solo players in 1v1 against Gather, 12 shifts each. side is theirs"""
    from examples.flow import records
    for style in ("finish", "course", "coach", "smooth", "active", "snap"):
        for j, leg, tape, *_ in records.shifts(folder, fetch, style=style):
            side = (j - 1) % 2
            yield f"{style} {j}", taped(tape, leg, side, style), side


def people(games=PEOPLE, least=90):
    """Every stretch of full lines of a few open games, seen from both sides"""
    from research import replays
    roles = np.array([1, 1, 2, 2, 3] * 2)
    for g in games:
        game = replays.load(g)
        for k, w in enumerate(game.stretches()):
            if w.stop - w.start >= least:
                s = exam.Shift("5v5", g, 0, game.puck[w], game.body[w], game.flag[w], roles, 0, g)
                for side in (0, 1):
                    yield f"{g} {k}", s, side


def lineup(s, side):
    a, b = ((np.asarray(s.roles)[k * 5:k * 5 + 4] > 0).sum() for k in (side, 1 - side))
    return f"{a}v{b}"


def collect(source):
    """{line-up seen from that side: [(name, start, Counter, moments)]}"""
    out = defaultdict(list)
    for name, s, side in source:
        c, m = habits(s, side)
        out[lineup(s, side)].append((name, s.start, c, m))
    return out


def total(rows):
    c = Counter()
    for _, _, one, _ in rows:
        c.update(one)
    return Counter({k: float(v) for k, v in c.items()})


def share(c, a, b):
    return round(100 * c[a] / c[b]) if c[b] else None


def line(c):
    """The numbers of one line-up as they stand in results.json"""
    return dict(shifts=int(c["shifts"]), minutes=round(c["seconds"] / 60, 1), we_have_it=share(c, "we have it", "seconds"), they_have_it=share(c, "they have it", "seconds"),
                half=round(c["half"], 1), road=round(c["road"], 1), road_share=share(c, "road", "half"), behind_share=share(c, "behind", "half"), shifts_with_road=int(c["shifts with road"]),
                their_spells=int(c["their spells"]), late=int(c["late"]), their_long_spells=int(c["their long spells"]), alone=int(c["alone"]),
                losses=int(c["losses"]), ran=int(c["ran"]), taken=int(c["taken"]), hit=int(c["hit"]), losses_own_zone=int(c["losses own zone"]),
                losses_their_half=int(c["losses in their half"]), open=int(c["open"]), man_at_net=round(c["man at net"], 1), free=round(c["free"], 1), free_share=share(c, "free", "man at net"),
                tired_share=share(c, "tired", "skater seconds"))


def main():
    p = ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("source", nargs="+", choices=("stock", "link", "people"))
    p.add_argument("--data", type=Path, default=Path("local"), help="the folder that holds stock/ and link/")
    p.add_argument("--fetch", action="store_true", help="download the published shifts that are missing (398 MB for each of the two)")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    rows = defaultdict(list)
    for name in a.source:
        made = people() if name == "people" else dict(stock=stock, link=link)[name](a.data / name, a.fetch)
        for k, v in collect(made).items():
            rows["people" if name == "people" else k] += v
    out = {k: line(total(rows[k])) for k in sorted(rows)}
    for k, r in out.items():
        print(k, r)
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
