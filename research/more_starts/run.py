"""Choose 240 new 5v5 starts from real play, and measure what a start is worth.

Needs numpy and packs 1-13. About a minute on two cores. Run from the repository root.

    python -m research.more_starts.run            rebuild starts.csv and results.json
    python -m research.more_starts.run --check    test every row against the original packs
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import dist, hypot
from pathlib import Path
import csv
import io
import json
import random

import numpy as np

from phl_brains.challenge.archive import catalog
from phl_brains.ctu.geometry import NET, blade, board
from phl_brains.ctu.tracking import shots, spells
from research.more_starts.rebuild import OPENINGS, errors
from research.replays import games, load, read

HERE = Path(__file__).resolve().parent
BOTS = HERE.parents[1] / "progress/runs/s5-dev.json"
SEED, DRAWS = 2026, 400
SIDE = np.repeat([1, -1], 5)
SKATER = np.arange(10) % 5 != 4
THIRDS, LINE = ("own", "middle", "attacking"), 13.42  # A third of the way from net to net.
HORIZONS, MEASURES = (5, 10, 20, 30), ("control, s", "shot attempts", "goals")
# The selection rule. Times in 30 Hz ticks, distances in metres.
PAST, SETTLED, LEFT, GOAL, APART = 33, 300, 900, 90, 1800
BODIES, BOARDS, KEEPER = .6, .2, 6
DROP = 3, 4, 13.25  # Wings, centre and defenders behind the middle line when the puck drops.
FACTS = dict(has="Puck under control", own="Puck in own third", attacking="Puck in attacking third",
             speed="Puck speed, m/s", fast="Puck faster than 12.5 m/s", air="Puck off the ice",
             boards="Puck to the boards, m", pressure="Nearest opponent to the puck, m",
             back="Opponents behind the puck, of 4", forward="Tested forward to the puck, m",
             spread="First to last skater, m", skating="Skating speed, m/s", stamina="Stamina, 0 to 1")


def owner(p, b, down):
    """The skater the tracker would credit on each tick, or -1. Also every blade's distance."""
    gap = np.linalg.norm(b[:, :, 7:10] - p[:, None, :3], axis=2)
    two, own, t = np.partition(gap, 1, 1), gap.argmin(1), np.arange(len(p))
    slip = np.hypot(b[t, own, 2] - p[:, 3], b[t, own, 3] - p[:, 5])
    ok = SKATER[own] & (two[:, 0] < .88) & (two[:, 1] - two[:, 0] > .12) & (slip < 8) & ~down[t, own] & (p[:, 1] < .5)
    return np.where(ok, own, -1), gap


def describe(p, b, own, front):
    """Facts at each launch tick. Own holds the owner on the last three ticks. Front marks the forwards."""
    t = np.arange(len(p))
    far = np.sqrt((b[:, :, 0] - p[:, None, 0]) ** 2 + (b[:, :, 1] - p[:, None, 2]) ** 2 + p[:, None, 1] ** 2)
    # The runner's own ranking of who is on the puck.
    rank = np.minimum(np.linalg.norm(b[:, :, 7:10] - p[:, None, :3], axis=2), far + .2) + .16 * far
    rank = np.where(SKATER, rank, 99)
    has = (own[:, 2] >= 0) & (own == own[:, 2:]).all(1)
    near = np.where(has, own[:, 2], rank.argmin(1))
    side = SIDE[near]
    rival = SKATER & (SIDE != side[:, None])
    third = np.digitize(p[:, 2] * side, (-LINE, LINE))
    lead = np.stack([np.where(front & (SIDE == s), rank, 99).argmin(1) for s in (1, -1)], 1)
    speed = np.hypot(p[:, 3], p[:, 5])
    return dict(
        has=has, near=near, side=side, third=third, own=third == 0, attacking=third == 2, speed=speed,
        fast=speed > 12.5, air=p[:, 1] > .3, boards=board(p[:, [0, 2]])[0],
        pressure=np.where(rival, far, 99).min(1),
        back=(rival & (b[:, :, 1] * side[:, None] > (p[:, 2] * side)[:, None])).sum(1),
        forward=far[t[:, None], lead].mean(1), spread=np.ptp(b[:, SKATER, 1], 1),
        skating=np.hypot(b[:, SKATER, 2], b[:, SKATER, 3]).mean(1), stamina=b[:, SKATER, 6].mean(1)), rank


def legal(p, b):
    """Nobody overlaps, everyone is inside the boards, goalies are home, the puck is not in a net."""
    apart = np.linalg.norm(b[:, :, None, :2] - b[:, None, :, :2], axis=3) + 99 * np.eye(10)
    wall = np.min([board(b[:, j, :2])[0] for j in range(10)], 0)
    home = np.max([np.hypot(b[:, j, 0], b[:, j, 1] + NET * SIDE[j]) for j in (4, 9)], 0)
    netted = (abs(p[:, 0]) < 1.9) & (abs(p[:, 2]) > NET) & (abs(p[:, 2]) < 41.6) & (p[:, 1] < 1.7)
    return (apart.min((1, 2)) >= BODIES) & (wall >= BOARDS) & (home <= KEEPER) & ~netted


def edge(p, b, side, rank):
    """Red's advantage at the launch in eight numbers. Swapping the teams flips every sign."""
    red, blue = SKATER & (SIDE > 0), SKATER & (SIDE < 0)
    z = p[:, 2]
    return np.stack([
        side, z / 40, p[:, 5] / 10, np.tanh((rank[:, blue].min(1) - rank[:, red].min(1)) / 3),
        ((b[:, red, 1] < z[:, None]).sum(1) - (b[:, blue, 1] > z[:, None]).sum(1)) / 4,
        b[:, SKATER, 1].mean(1) / 40, b[:, SKATER, 3].mean(1) / 8,
        b[:, red, 6].mean(1) - b[:, blue, 6].mean(1)], 1)


def goal(p):
    """1 or -1 if the last recorded puck position is on its way into that net."""
    x, y, z, vx, _, vz = map(float, p)
    d = 1 if z > 0 else -1
    t = max(0, min(1 / 30, (NET - abs(z)) / max(vz * d, .01)))
    return d * (39 < abs(z) < 42 and abs(x + vx * t) < 1.85 and y < 1.75 and abs(z) + max(0, vz * d) / 15 >= 39.9)


def lineup(b):
    """Who stands on a forward's spot when the puck drops, and whether both teams show two and two."""
    back = -b[:, 1] * SIDE
    front = SKATER & (back < 8)
    return front, abs(back[SKATER, None] - DROP).min(1).max() < .3 and front[:4].sum() == 2 == front[5:9].sum()


def moments(name):
    """One look a second at a whole game, with the facts and what came next."""
    g, parts = load(name), []
    for k, s in enumerate(g.stretches()):
        n = s.stop - s.start
        i = np.arange(PAST, n, 30)
        if not len(i):
            continue
        p, b, down = g.puck[s].astype("f8"), g.body[s].astype("f8"), g.flag[s][:, :, 3] > 0
        own, gap = owner(p, b, down)
        front, clear = lineup(b[0])
        now, rank = describe(p[i], b[i], own[i[:, None] - [2, 1, 0]], np.tile(front, (len(i), 1)))
        end = goal(p[-1]) if g.last[k] else 0
        fallen, left = np.r_[0, np.cumsum(down.any(1))], n - 1 - i
        held = spells(own, gap)[1]
        # Control, shot attempts and goals. Red minus blue, then both teams together.
        gain = np.zeros((6, n))
        gain[0], gain[3] = np.where(held < 0, 0, SIDE[held]) / 30, (held >= 0) / 30
        for shot in shots(p, gap, np.hypot(b[..., 2], b[..., 3]), SKATER):
            gain[1, shot["frame"]] += SIDE[shot["actor"]]
            gain[4, shot["frame"]] += 1
        gain[2, -1], gain[5, -1] = end, abs(end)
        gain = np.cumsum(gain, 1)
        play = (fallen[i + 1] == fallen[i - PAST]) & (g.offset[s][i] >= SETTLED)
        parts.append(dict(
            now, play=play, live=play & clear & (g.offset[s.start] == 0),
            ends=(left >= LEFT) | ((end != 0) & (left >= GOAL)), legal=legal(p[i], b[i]),
            row=s.start + i, shift=g.shift[s][i], offset=g.offset[s][i], puck=np.rint(p[i, :3] * 1000).astype(int),
            front=np.tile(front, (len(i), 1)), rank=rank, edge=edge(p[i], b[i], np.where(now["has"], now["side"], 0), rank),
            later=np.stack([gain[:, np.minimum(i + 30 * h, n - 1)] - gain[:, i] for h in HORIZONS], 2).transpose(1, 0, 2)))
    out = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    return dict(out, game=np.full(len(out["row"]), int(name[1:])), build=np.full(len(out["row"]), int(g.build)))


def gather(names):
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(moments, names))
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def keep(d, mask):
    return {k: v[mask] for k, v in d.items()}


def pick(pool, spots, labels, names, rnd):
    """One bank. Five series of 24. Each of the 24 games gives one start to every series."""
    chosen, taken = [], defaultdict(list)
    for series in range(5):
        todo, part = labels[series::5], []
        # Games with the fewest usable moments choose first.
        for g in sorted(names, key=lambda g: (spots[g], g)):
            for label in sorted(todo, key=lambda _: rnd()):
                free = [m for m in spots[g, label] if all(abs(pool["row"][m] - r) >= APART for r in taken[g])]
                if free:
                    break
            else:
                return None
            todo.remove(label)
            part.append(free[int(rnd() * len(free))])
            taken[g].append(pool["row"][part[-1]])
        chosen += sorted(part, key=lambda _: rnd())
    return np.array(chosen)


def choose(d):
    """Two banks of 120 with the same mix as live play. What came after a start is used only to see
    that the shift goes on for 30 s or ends in a goal."""
    live = keep(d, d["live"] & (d["build"] == 1692))
    pool = keep(live, live["ends"] & live["legal"])
    cells = [(h, t) for h in (False, True) for t in range(3)]
    share = np.array([120 * ((live["has"] == h) & (live["third"] == t)).mean() for h, t in cells])
    count = share.astype(int)
    count[np.argsort(count - share)[:120 - count.sum()]] += 1
    labels = [(*c, 1 - 2 * (i % 2)) for i, c in enumerate(c for c, n in zip(cells, count) for _ in range(n))]
    spots = defaultdict(list, Counter(pool["game"].tolist()))  # Usable moments per game, then per game and label.
    for m, (g, *label) in enumerate(zip(*(pool[k].tolist() for k in ("game", "has", "third", "side")))):
        spots[g, tuple(label)].append(m)
    rnd = random.Random(SEED).random
    elite = {int(g["id"][1:]) for p in catalog()["packs"] for g in p["games"] if g["tier"] == "elite"}
    # 48 games by lot, dealt out in turn so that both banks get their share of elite games.
    names = sorted(sorted(np.unique(pool["game"]).tolist(), key=lambda _: rnd())[:48], key=elite.__contains__)
    mean, sd = (np.array([f(live[k]) for k in FACTS]) for f in (np.mean, np.std))
    banks, gaps = {}, {}
    for bank, mine in dict(A=names[::2], B=names[1::2]).items():
        draws = [m for m in (pick(pool, spots, labels, mine, rnd) for _ in range(DRAWS)) if m is not None]
        miss = [round(float(max(abs(np.array([pool[k][m].mean() for k in FACTS]) - mean) / sd)), 9) for m in draws]
        banks[bank], gaps[bank] = keep(pool, draws[miss.index(min(miss))]), min(miss)
    return live, pool, banks, gaps


def lines(banks):
    for bank, a in banks.items():
        for j in range(120):
            slots = [[int(k) for k in sorted(team, key=lambda k: (not a["front"][j][k], a["rank"][j][k]))]
                     for team in (range(4), range(5, 9))]
            blue = int(a["side"][j] < 0)
            yield dict(
                id=f"{bank}{j + 1:03}", bank=bank, series=j // 24 + 1, game=f"G{a['game'][j]:03}",
                shift=a["shift"][j], offset=a["offset"][j], team_on_puck="blue" if blue else "red",
                puck="held" if a["has"][j] else "loose", third=THIRDS[a["third"][j]],
                puck_x_mm=a["puck"][j][0], puck_y_mm=a["puck"][j][1], puck_z_mm=a["puck"][j][2],
                puck_speed=f"{a['speed'][j]:.1f}", to_boards=f"{a['boards'][j]:.1f}",
                nearest_opponent=f"{a['pressure'][j]:.1f}", opponents_behind=a["back"][j],
                forward_to_puck=f"{a['forward'][j]:.1f}", red_slots=" ".join(map(str, slots[0])),
                blue_slots=" ".join(map(str, slots[1])), focus=5 * blue + slots[blue].index(a["near"][j]))


def write(banks):
    text, table = io.StringIO(), list(lines(banks))
    out = csv.DictWriter(text, table[0], lineterminator="\n")
    out.writeheader()
    out.writerows(table)
    path, new = HERE / "starts.csv", text.getvalue().encode()
    print("starts.csv is", "unchanged." if path.exists() and path.read_bytes() == new else "new.")
    path.write_bytes(new)


def interval(game, top, bottom, rng, mate=None, draws=4000):
    """95% interval of sum(top) / sum(bottom) when whole games are drawn again. In a pair both games are."""
    names, n = np.unique(game, return_inverse=True)
    k = len(names)
    w = rng.multinomial(k, np.full(k, 1 / k), draws)
    if mate is None:
        a, b = (w @ np.bincount(n, q) for q in (top, bottom))
    else:
        pair = k * n + np.searchsorted(names, mate)
        a, b = (((w @ np.bincount(pair, q, k * k).reshape(k, k)) * w).sum(1) for q in (top, bottom))
    return np.quantile(a / b, (.025, .975))


def fit(x, y):
    return np.linalg.solve(x.T @ x + 1e-5 * len(x) * np.eye(x.shape[1]), x.T @ y)


def worth(d, rng):
    """How much of the red-minus-blue difference after a launch was already there at the launch."""
    d = keep(d, d["live"] & d["ends"])
    x, fold, out = d["edge"], np.unique(d["game"], return_inverse=True)[1] % 10, []
    # The ten most similar moments from other games stand in for playing the same start again.
    scaled, some = (x / x.std(0)).astype("f4"), rng.permutation(len(x))[:9000]
    size, twin = (scaled ** 2).sum(1), np.zeros((9000, 10), int)
    for a in range(0, 9000, 500):
        i = some[a:a + 500]
        far = size - 2 * scaled[i] @ scaled.T
        far[d["game"][i][:, None] == d["game"]] = np.inf
        twin[a:a + 500] = np.argpartition(far, 10, 1)[:, :10]
    pairs = np.repeat(d["game"][some], 10), d["game"][twin].ravel()
    for m, name in enumerate(MEASURES):
        for h, seconds in enumerate(HORIZONS):
            y, guess = d["later"][:, m, h], np.zeros(len(x))
            for k in range(10):
                guess[fold == k] = x[fold == k] @ fit(x[fold != k], y[fold != k])
            miss, a, b = (y - guess) ** 2, np.repeat(y[some], 10), y[twin].ravel()
            low, high = 1 - interval(d["game"], miss, y ** 2, rng)[::-1]
            alike, both = a * b, (a * a + b * b) / 2
            near, wide = interval(pairs[0], alike, both, rng, pairs[1])
            out.append(dict(
                measure=name, seconds=seconds, spread=np.sqrt((y ** 2).mean()), each_team=d["later"][:, m + 3, h].mean() / 2,
                share=1 - miss.sum() / (y ** 2).sum(), low=low, high=high,
                twin_share=alike.sum() / both.sum(), twin_low=near, twin_high=wide))
    return out


def bots():
    """The published Edge against Rush run on D01-D06. How far control swings, and how much stays when the sides swap."""
    legs = json.loads(BOTS.read_text(encoding="utf-8"))["legs"]
    gap = np.array([[r["possession"] for r in leg["tracking"]["skaters"]] for leg in legs]) @ (SIDE * SKATER) / 30
    alike = gap[::2] * gap[1::2]
    # The same sum for all 64 ways to flip the sign of a start.
    luck = (1 - 2 * (np.arange(2 ** len(alike))[:, None] >> np.arange(len(alike)) & 1)) @ alike
    return dict(shifts=len(gap), control_spread=np.sqrt((gap ** 2).mean()), share=2 * alike.sum() / (gap ** 2).sum(),
                chance_of_that_by_luck=(luck > alike.sum() - 1e-9).mean())


def old():
    """The 24 starts of the current benchmark, described the same way."""
    with np.load(OPENINGS, allow_pickle=False) as z:
        f, b = z["f"].astype("f8"), z["b"].astype("f8")
    tip, speed = blade(b)
    b13 = np.concatenate([b[..., [4, 6, 11, 13]], np.zeros((*b.shape[:3], 2)), b[..., 17:18], tip, speed], 3)
    own = np.stack([owner(f[j, :, 4:10], b13[j], b[j, :, :, 3] > 0)[0][-3:] for j in range(len(b))])
    front = np.tile(np.isin(np.arange(10) % 5, (0, 1)), (len(b), 1))
    return describe(f[:, -1, 4:10], b13[:, -1], own, front)[0]


def compare(live, banks, rng):
    """Average facts for real play, 24 random moments, the current starts and both banks."""
    now, out = old(), []
    by = [np.flatnonzero(live["game"] == g) for g in np.unique(live["game"])]
    some = np.array([[rng.choice(by[k]) for k in rng.integers(len(by), size=24)] for _ in range(4000)])
    for k, name in FACTS.items():
        low, high = np.quantile(live[k][some].mean(1), (.025, .975))
        out.append(dict(fact=name, real_play=live[k].mean(), random_24_low=low, random_24_high=high,
                        current_24=now[k].mean(), **{f"bank_{b}": a[k].mean() for b, a in banks.items()}))
    return out


def last_look(d, live, banks, rng):
    """Pack 13, used once. Do the shares hold there, and is real play there like the banks?"""
    fresh, share = gather(games("dev")), []
    a, b = (keep(q, q["live"] & q["ends"]) for q in (d, fresh))
    for m, name in enumerate(MEASURES):
        for h, seconds in enumerate(HORIZONS):
            y = b["later"][:, m, h]
            miss = (y - b["edge"] @ fit(a["edge"], a["later"][:, m, h])) ** 2
            low, high = 1 - interval(b["game"], miss, y ** 2, rng)[::-1]
            share.append(dict(measure=name, seconds=seconds, share=1 - miss.sum() / (y ** 2).sum(), low=low, high=high))
    fresh = keep(fresh, fresh["live"])
    gap = {bank: max(abs(q[k].mean() - fresh[k].mean()) / live[k].std() for k in FACTS) for bank, q in banks.items()}
    return share, dict(facts={name: fresh[k].mean() for k, name in FACTS.items()}, largest_gap_to_banks_in_sd=gap)


def rail(x, z):
    """Distance to the rounded boards."""
    x, z = abs(x) - 9, abs(z) - 33
    return 13.5 - (hypot(x, z) if min(x, z) > 0 else max(x, z))


def audit(job):
    """Test the starts of one game against its original pack with separate, slower code."""
    name, mine = job
    raw, wrong, tiny = read(name), [], 1e-6
    clock = {(int(s), int(o)): n for n, (s, o) in enumerate(zip(raw["shift"], raw["offset"]))}
    lost = [f"{r['id']}: no such moment" for r in mine if (int(r["shift"]), int(r["offset"])) not in clock]
    if lost:
        return lost
    ticks = sorted(clock[int(r["shift"]), int(r["offset"])] for r in mine)
    if any(b - a < APART for a, b in zip(ticks, ticks[1:])):
        wrong.append(f"{name}: starts too close together")
    for r in mine:
        n = clock[int(r["shift"]), int(r["offset"])]
        k = int(np.searchsorted(raw["start"], n, "right")) - 1
        first, last = int(raw["start"][k]), int(raw["start"][k + 1]) - 1
        men, ice, time = raw["skaters"][first:last + 1] / 1000, raw["ice"][first:last + 1] / 1000, raw["offset"][first:last + 1]
        n, left = n - first, last - n
        x, y, z = ice[n, :3]
        spot = [tuple(m[:2]) for m in men[n]]
        far = [hypot(a - x, y, b - z) for a, b in spot]
        rank = {i: min(dist(men[n, i, 7:10], (x, y, z)), far[i] + .2) + .16 * far[i] for i in range(10) if i % 5 != 4}
        red, blue = ([int(i) for i in r[c].split()] for c in ("red_slots", "blue_slots"))
        lead = [*red, 4, *blue, 9][int(r["focus"])]
        side = 1 if lead < 5 else -1
        rivals = [i for i in rank if (i < 5) != (lead < 5)]
        # How far behind the middle line everyone stood when the puck dropped.
        drop = [-m[1] if i < 5 else m[1] for i, m in enumerate(men[0])]
        holders = set()
        for t in (n - 2, n - 1, n):
            (near, i), (second, _) = sorted((dist(m[7:10], ice[t, :3]), i) for i, m in enumerate(men[t]))[:2]
            fine = near < .88 and second - near > .12 and ice[t, 1] < .5 and dist(men[t, i, 2:4], ice[t, [3, 5]]) < 8
            holders.add(i if fine and i % 5 != 4 else None)
        held = None not in holders and len(holders) == 1
        numbers = dict(
            puck_x_mm=x * 1000, puck_y_mm=y * 1000, puck_z_mm=z * 1000, puck_speed=hypot(ice[n, 3], ice[n, 5]),
            to_boards=rail(x, z), nearest_opponent=min(far[i] for i in rivals),
            opponents_behind=sum(spot[i][1] * side > z * side for i in rivals), forward_to_puck=(far[red[0]] + far[blue[0]]) / 2)
        tests = {
            "incomplete history": n >= PAST and time[n] - time[n - PAST] == PAST,
            "too soon after a whistle": time[n] >= SETTLED,
            "too little left": left >= LEFT or left >= GOAL and raw["last"][k] and goal(ice[-1]),
            "a player is down": not men[n - PAST:n + 1, :, 19].any(),
            "players overlap": min(dist(a, b) for i, a in enumerate(spot) for b in spot[:i]) >= BODIES - tiny,
            "in the boards": min(rail(*a) for a in spot) >= BOARDS - tiny and rail(x, z) > 0,
            "a goalie is out": max(dist(spot[4], (0, -NET)), dist(spot[9], (0, NET))) <= KEEPER + tiny,
            "roles or slot order": sorted(red + blue) == sorted(rank) and time[0] == 0
            and all(2.6 < drop[i] < 4.4 for i in red[:2] + blue[:2]) and all(12.9 < drop[i] < 13.6 for i in red[2:] + blue[2:])
            and all(rank[a] <= rank[b] for q in (red, blue) for a, b in (q[:2], q[2:])),
            "who is on the puck": r["puck"] == ("held" if held else "loose") and lead == (min(holders) if held else min(rank, key=rank.get)),
            "team or third": r["team_on_puck"] == ("red" if side > 0 else "blue")
            and r["third"] == THIRDS[int(z * side > -LINE) + int(z * side > LINE)],
            "facts": all(abs(v - float(r[c])) < .06 for c, v in numbers.items())}
        wrong += [f"{r['id']}: {what}" for what, fine in tests.items() if not fine]
    return wrong


def check():
    with (HERE / "starts.csv").open(newline="", encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    info = {g["id"]: (p["split"], g["build"]) for p in catalog()["packs"] for g in p["games"]}
    jobs = [(n, [r for r in table if r["game"] == n]) for n in sorted({r["game"] for r in table})]
    mix = [Counter((r["puck"], r["third"], r["team_on_puck"]) for r in table if r["bank"] == b) for b in "AB"]
    tests = {
        "IDs": [r["id"] for r in table] == [f"{b}{j:03}" for b in "AB" for j in range(1, 121)],
        "The banks differ in their mix": mix[0] == mix[1],
        "A game is not from training on build 1692": all(info[n] == ("train", "1692") for n, _ in jobs),
        "A game does not give one start to each series of one bank": all(
            sorted((r["bank"], r["series"]) for r in q) == [(q[0]["bank"], str(j)) for j in range(1, 6)] for _, q in jobs)}
    with ProcessPoolExecutor(2) as pool:
        return [what for what, fine in tests.items() if not fine] + sum(pool.map(audit, jobs), [])


def plain(x):
    """Numbers rounded for JSON."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [plain(v) for v in x]
    return round(float(x), 4) if isinstance(x, (float, np.floating)) else x


def show(title, table):
    cells = [list(table[0])] + [[f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values()] for r in table]
    wide = [max(map(len, column)) for column in zip(*cells)]
    print("\n" + title)
    for row in cells:
        print("  ".join(c.rjust(w) if j else c.ljust(w) for j, (c, w) in enumerate(zip(row, wide))))


def main():
    ask = ArgumentParser(description=__doc__)
    ask.add_argument("--check", action="store_true", help="Test every row of starts.csv against the original packs")
    if ask.parse_args().check:
        wrong = check()
        print("\n".join(wrong) or "All 240 starts pass.")
        raise SystemExit(bool(wrong))
    d, rng = gather(games("train")), np.random.default_rng(SEED)
    live, pool, banks, gaps = choose(d)
    write(banks)
    start = worth(d, rng)
    margin = []
    for r in (r for r in start if r["seconds"] == 30):
        # The 95% margin on candidate minus opponent, per 30 s shift. Both sides cancel the start's own share.
        error = {n: r["spread"] * ((1 - r["share"]) / 2 / n) ** .5 for n in (24, 120)}
        margin.append(dict(
            measure=r["measure"], each_team=r["each_team"], **{f"{n} starts, both sides": 1.96 * e for n, e in error.items()},
            **{"240 starts, one side": 1.96 * r["spread"] / 240 ** .5},
            **{f"two runs of {n}": 1.96 * 2 ** .5 * e for n, e in error.items()},
            # Two brains on 120 starts. The team's share, up from half, that gives p <= 0.01 four times in five.
            share_to_confirm=.5 + (2.576 + .842) * 2 ** .5 * error[120] / 4 / r["each_team"]))
    builds = {b: keep(d, d["live"] & (d["build"] == b)) for b in (1572, 1692)}
    report = plain(dict(
        seed=SEED, draws=DRAWS, moments=dict(training=len(d["row"]), live_1692=len(live["row"]), usable_1692=len(pool["row"])),
        left_out=dict(
            no_clear_line_up=1 - len(live["row"]) / (d["play"] & (d["build"] == 1692)).sum(),
            too_little_left=1 - live["ends"].mean(), positions=1 - live["legal"].mean()),
        largest_gap_to_real_play_in_sd=dict(
            gaps, usable=max(abs(pool[k].mean() - live[k].mean()) / live[k].std() for k in FACTS)),
        builds={name: [builds[b][k].mean() for b in builds] for k, name in FACTS.items()},
        facts=compare(live, banks, rng), start=start, margin=margin, bots=bots(), rebuilt=errors()))
    report["pack_13_start"], report["pack_13"] = map(plain, last_look(d, live, banks, rng))
    for key in ("facts", "start", "margin", "rebuilt", "pack_13_start"):
        show(key, report[key])
    print("\n" + json.dumps({k: v for k, v in report.items() if not isinstance(v, list)}, indent=1))
    (HERE / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
