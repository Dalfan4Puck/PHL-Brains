"""What decides a shift? Every number of the page, from spells.csv and shifts.csv.

    python -m research.shift_ledger.run               # prints the tables, writes results.json, about 3 minutes
    python -m research.shift_ledger.run --draws 0     # without the ranges, seconds

Needs NumPy. Build the two tables again with research.shift_ledger.ledger.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np

from research.shift_ledger import chain
from research.shift_ledger.ledger import BOARDS, NET, read

HERE = Path(__file__).resolve().parent
HANDS = "coach", "smooth", "active", "snap"                                   # the four series with the hands of Flow
SINCE = ("cradle-gather", "cradle-test", "film-test", "release-duel", "short-base", "inside-touch", "none-touch", "short-touch",
         "drive-duels", "setup-duels", "pocket-inside", "pocket-two-inside", "finish", "course")       # players that keep the puck
GROUPS = {"flow": "the four series with Flow's hands", "since": "14 series since Cradle", "early": "earlier players against Gather",
          "rush": "against Rush"}
ARMS = {"finish": "old route, old hands", "course": "new route, old hands", "coach": "old route, Smooth hands", "smooth": "new route, Smooth hands",
        "active": "new route, Active hands", "snap": "new route, Smooth hands, Snap"}
WORDS = {"series", "shift", "nr", "who", "kind", "began", "ended", "five", "result", "start", "colour", "candidate", "opponent", "same"}
RNG = 7


def load():
    """Shifts and spells with numbers in them. Every spell knows its shift, the spell before and the one after."""
    shifts, rows = read("shifts.csv"), read("spells.csv")
    for r in shifts + rows:
        for k, v in r.items():
            if k not in WORDS:
                r[k] = float(v) if v != "" else None
    book = {(h["series"], h["shift"]): h for h in shifts}
    for h in shifts:
        h["group"] = "flow" if h["series"] in HANDS else "since" if h["series"] in SINCE else "rush" if h["opponent"] == "Rush" else "early"
        h["rows"] = []
    for r in rows:
        r["home"] = h = book[r["series"], r["shift"]]
        r["d0"], r["d1"] = float(np.hypot(r["x0"], r["out0"])), float(np.hypot(r["x1"], r["out1"]))
        r["gone"] = max(r["to"], r["shot"] or 0)
        r["d"] = float(np.hypot(r["x"], r["out"])) if r["shot"] is not None and r["result"] != "film" else None
        h["rows"].append(r)
    for h in shifts:                                    # a shift that is a copy of an earlier one shows the spells of that one
        if h["same"]:
            name, j = h["same"].split()
            twin = book[name, j]
            flip = twin["colour"] != h["colour"]
            h["rows"] = [r | dict(who={"us": "them", "them": "us"}[r["who"]] if flip else r["who"], home=h) for r in twin["rows"]]
        for i, r in enumerate(h["rows"]):
            r["last"], r["next"] = h["rows"][i - 1] if i else None, h["rows"][i + 1] if i + 1 < len(h["rows"]) else None
    return shifts


def fit(shots):
    """Chance of a goal by distance: a logistic curve on the logarithm of the metres."""
    x = np.array([[1, np.log(max(r["d"], 0.5))] for r in shots])
    y = np.array([r["goal"] == 1 for r in shots], float)
    b = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ b))
        b += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + 1e-9 * np.eye(2), x.T @ (y - p))
    return b


def chance(b, d):
    return 1 / (1 + np.exp(-(b[0] + b[1] * np.log(np.maximum(d, 0.5)))))


def plays(h):
    """A play is a row of spells of one side."""
    rows, i = h["rows"], 0
    while i < len(rows):
        k = i
        while k < len(rows) and rows[k]["who"] == rows[i]["who"]:
            k += 1
        yield rows[i:k]
        i = k


def boards(x, out):
    """Metres from a place on the ice to the boards."""
    half, long, corner = BOARDS
    x, y = abs(x), abs(NET - out)
    if x > half - corner and y > long - corner:
        return corner - float(np.hypot(x - half + corner, y - long + corner))
    return min(half - x, long - y)


def shots(hs, who):
    return [r for h in hs for r in h["rows"] if r["who"] == who and r["d"] is not None]


def worth(b, rows):
    return float(sum(chance(b, r["d"]) for r in rows if r["d"] is not None))


def side(b, hs, who):
    """One line of the match table, per 12 shifts."""
    k, rows = 12 / len(hs), [r for h in hs for r in h["rows"] if r["who"] == who]
    p, s = [q for h in hs for q in plays(h) if q[0]["who"] == who], shots(hs, who)
    front = [q for q in p if sum(r["front"] or 0 for r in q) > 0]
    out = dict(puck=sum(r["to"] - r["from"] for r in rows), front=sum(r["front"] or 0 for r in rows), behind=sum(r["deep"] or 0 for r in rows),
               to25=sum(min(r["near"] for r in q) <= 25 for q in p), to15=sum(min(r["near"] for r in q) <= 15 for q in p),
               to10=sum(min(r["near"] for r in q) <= 10 for q in p), in_front=len(front),
               front_shot=sum(any(r["d"] is not None and r["d"] < 16 for r in q) for q in front),
               alone=sum(r["ended"] == "alone" for r in rows), taken=sum(r["ended"] == "taken" for r in rows), shots=len(s),
               target=sum(r["target"] for r in s), worth=worth(b, s),
               goals=sum(r["goal"] == 1 for r in rows) + sum(r["goal"] == -1 for h in hs for r in h["rows"] if r["who"] != who))
    return {n: round(float(v) * k, 2) for n, v in out.items()} | dict(shifts=len(hs), all_goals=int(out["goals"]), all_worth=round(float(out["worth"]), 2),
                                                                      all_shots=len(s))


def origins(b, hs, who):
    """Where the plays with a shot come from."""
    names = {"given": "the start gave the puck", "first": "the start gave the puck", "alone": "the other lost it alone", "near": "the other lost it in a scramble",
             "taken": "taken off the other", "shot": "the other had shot", "hard": "the other had shot", "end": "the other lost it in a scramble"}
    out = defaultdict(lambda: [0, 0.0, 0])
    for h in hs:
        for q in plays(h):
            if q[0]["who"] != who:
                continue
            word, count = names[q[0]["began"].split()[-1]], 0
            for r in q:
                if r["d"] is not None or r["goal"] == 1:
                    n = out["second shot of the same play" if count else word]
                    n[0], n[1], n[2] = n[0] + (r["d"] is not None), n[1] + (float(chance(b, r["d"])) if r["d"] is not None else 0), n[2] + (r["goal"] == 1)
                    count += 1
    return {k: dict(shots=v[0], worth=round(v[1], 2), goals=v[2]) for k, v in sorted(out.items())}


def after(b, hs, who, seconds=5.0):
    """What the other side does in the five seconds after a loss, and how many of its shots that is."""
    other, out, near = "them" if who == "us" else "us", {}, 0
    for how in ("alone", "near", "taken"):
        q = [r for h in hs for r in h["rows"] if r["who"] == who and r["ended"] == how]
        n = Counter(r["five"] for r in q)
        out[how] = dict(losses=len(q), puck=round((len(q) - n[""]) / max(len(q), 1), 3), shot=round((n["shot"] + n["goal"]) / max(len(q), 1), 3))
    all_ = shots(hs, other)
    for r in all_:
        q = [z for z in r["home"]["rows"] if z["who"] == who and z["to"] <= r["shot"] and z["ended"] in ("alone", "near", "taken")]
        near += bool(q) and r["shot"] - q[-1]["to"] <= seconds
    return out | dict(shots=len(all_), soon=near)


def defence(b, hs):
    """Where is our man when they get the puck and when they shoot? And what comes of it?"""
    first = [q for h in hs for q in plays(h) if q[0]["who"] == "them"]
    word = lambda r: "beaten" if r["behind"] > 0 else "near" if r["rival"] < chain.CLOSE else "far"
    table = {}
    for name, lo, hi in (("to 16 m", 0, 16), ("16 to 45 m", 16, 45), ("beyond 45 m", 45, 200)):
        for w in ("beaten", "far", "near"):
            q = [p for p in first if p[0]["out0"] > 0 and lo <= p[0]["d0"] < hi and word(p[0]) == w]
            table[f"{name}, {w}"] = dict(plays=len(q), shot=sum(any(r["d"] is not None for r in p) for p in q), worth=round(sum(worth(b, p) for p in q), 2))
    s = shots(hs, "them")
    lost = [r for h in hs for r in h["rows"] if r["who"] == "us" and r["next"] and r["next"]["who"] == "them"]
    back = [r["next"]["back"] for r in lost if r["left"] is not None]
    late = [v for v in back if v is None or v > 0]
    return dict(plays=table, shots=len(s), goal_side=sum(r["late"] < 0 for r in s), lane=int(sum(r["lane"] for r in s)), within2=sum(r["close"] < 2 for r in s),
                changes=len(back), at_once=sum(v == 0 for v in back), never=sum(v is None for v in back),
                median_back=round(float(np.median([v for v in late if v is not None])), 2))


def wall(hs):
    """Codex's question: shots against us after a loose puck at the boards that we could have reached."""
    found = close = 0
    for h in hs:
        for q in plays(h):
            r, last = q[0], q[0]["last"]
            if r["who"] != "them" or last is None or r["wait"] < 0.3 or not any(z["d"] is not None for z in q):
                continue
            if boards(r["x0"], r["out0"]) < 2:
                found += 1
                close += last["mine"] is not None and (last["mine"] if last["who"] == "us" else last["his"]) - (last["his"] if last["who"] == "us" else last["mine"]) < 3
    return dict(shots=found, we_were_near=int(close))


def behind_net(hs, who):
    q = [p for h in hs for p in plays(h) if p[0]["who"] == who and p[0]["out0"] <= 0]
    return dict(plays=len(q), with_a_shot=sum(any(r["d"] is not None for r in p) for p in q), goals=sum(any(r["goal"] == 1 for r in p) for p in q))


def repairs(m):
    """The repairs of the page, each with the number of the model that stands for it."""
    won = [r["next"]["who"] == "us" for r in m.rows if r["own"] and r["next"] and chain.race(r, r["next"], r["links"][0][1])]
    share = sum(won) / len(won)
    return share, {
        "shoots every time he has the puck in front of the net, inside 15 m": (m.shoot(front=15), 1),
        "shoots half of those times": (m.shoot(front=15, value=0.5), 1),
        "every carry inside 10 m ends in a shot": (m.shoot(front=10, reach=10), 1),
        "never loses the puck alone": (m.keep("alone", 1), 1),
        "loses it alone half as often": (m.keep("alone", 0.5), 1),
        "between puck and net and within 4 m whenever they get it": (m.goalside(near=True), 1),
        "beaten half as often when they get it": (m.goalside(0.5), 1),
        "his shots are 1.3 times as good": (None, 1.3),
        "first at every loose puck in front of our net": (m.win(chain.our_net, 1), 1),
        "it is taken off him half as often": (m.keep("taken", 0.5), 1),
        "wins 60% of the races": (m.win(chain.race, max(0.0, (0.6 - share) / (1 - share))), 1),
        "no shots from beyond 20 m": (m.near_only(20), 1),
        "loses it alone half as often and shoots half of the times in front": (m.both(m.shoot(front=15, value=0.5), m.keep("alone", 0.5)), 1)}


def model(b, hs, helpers, weight, draws):
    m = chain.Model(hs, lambda d: chance(b, d), helpers, weight)
    draw = m.draws(draws, RNG)
    base, V = m.solve(draw)
    share, todo = repairs(m)
    out = dict(shifts=len(hs), forecast=[round(float(v), 2) for v in base[:, 0]], races_won=round(share, 3), repairs={})
    for name, (change, gain) in todo.items():
        v = m.solve(draw, change, gain)[0] - base
        net = v[0] - v[1]
        out["repairs"][name] = dict(more=round(float(v[0, 0]), 2), fewer=round(float(-v[1, 0]), 2), net=round(float(net[0]), 2),
                                    range=[round(float(q), 2) for q in np.percentile(net[1:], (2.5, 97.5))] if draws else None)
    net = (V[0, 0] - V[1, 0])[:, 0] * 100
    names = ["behind the goal line"] + [f"{a} to {z} m" for a, z in zip((0,) + chain.ZONES, chain.ZONES)] + [f"beyond {chain.ZONES[-1]} m"]
    seen = np.bincount([m.begin(r) for r in m.rows if r["own"]], minlength=2 * m.half)
    value = {n: {w: round(float(net[k * m.half + 3 * i + f]), 1) if seen[k * m.half + 3 * i + f] >= 5 else None
                 for k, who in enumerate(("our puck", "their puck")) for f, w in ((0, who + ", the other is beaten"), (1, who + ", the other is near and goal side"))}
             for i, n in enumerate(names)}
    return out, value


def unseen(b, hs):
    """Leave one start out: does the model foresee what the rest of a shift brings?"""
    got = []
    rest = lambda h, t, who: sum(float(chance(b, r["d"])) if r["d"] is not None else float(r["goal"] == 1) for r in h["rows"] if r["who"] == who and r["gone"] >= t)
    for s in sorted({h["start"] for h in hs}):
        m = chain.Model([h for h in hs if h["start"] != s], lambda d: chance(b, d))
        V = m.solve(m.draws(0, 0))[1][..., 0]
        for h in hs:
            for r in h["rows"] if h["start"] == s else ():
                k = min(int(round(r["from"] / m.step)), m.T)
                got.append((V[0, k, m.begin(r)], V[1, k, m.begin(r)], rest(h, r["from"], "us"), rest(h, r["from"], "them")))
    a = np.array(got)
    return {n: round(float(np.polyfit(a[:, i], a[:, i + 2], 1)[0]), 2) for i, n in enumerate(("for", "against"))}


def needed(b, hs):
    """How many shifts until a difference shows in four tries out of five (5% error)? For a direct match of two players."""
    per = lambda f: np.array([f(h, "us") - f(h, "them") for h in hs], float)
    goals = per(lambda h, w: sum(r["goal"] == 1 for r in h["rows"] if r["who"] == w) + sum(r["goal"] == -1 for r in h["rows"] if r["who"] != w))
    worths = per(lambda h, w: worth(b, [r for r in h["rows"] if r["who"] == w]))
    count = per(lambda h, w: sum(r["d"] is not None for r in h["rows"] if r["who"] == w))
    puck = per(lambda h, w: sum(r["to"] - r["from"] for r in h["rows"] if r["who"] == w) * 30 / h["seconds"])
    price = worth(b, shots(hs, "us") + shots(hs, "them")) / len(shots(hs, "us") + shots(hs, "them"))
    out = {}
    for name, x, step in (("goals", goals, 0.02), ("worth of the shots", worths, 0.02), ("shots", count, 0.02 / price), ("time with the puck", puck, 1.0)):
        spread = float(x.std(ddof=1))
        n = (1.96 + 0.84) ** 2 * spread ** 2 / step ** 2
        out[name] = dict(spread=round(spread, 3), step=round(step, 3), shifts=int(round(n, -1)),
                         seen={str(k): round(2.8 * spread / k ** 0.5 * (100 if name != "time with the puck" else 1), 1) for k in (12, 48, 240, 480, 1600)})
    return out


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--draws", type=int, default=100, help="How often the starts are drawn again for the ranges")
    args = p.parse_args()
    shifts = load()
    new = [h for h in shifts if not h["same"]]
    G = {g: [h for h in new if h["group"] == g] for g in GROUPS}
    every = [r for h in new for r in h["rows"] if r["d"] is not None]
    known = [r for r in every if not r["copy"]]
    b = fit(known)
    edges = (0, 4, 7, 10, 13, 16, 20, 25, 90)
    out = dict(series=len({h["series"] for h in shifts}), shifts=len(shifts), different=len(new), spells=sum(len(h["rows"]) for h in new),
               copies={s: sum(bool(h["same"]) for h in shifts if h["series"] == s) for s in ("finish", "snap")},
               chance=dict(curve=[round(float(v), 4) for v in b], shots=len(known), goals=sum(r["goal"] == 1 for r in known),
                           places=[dict(metres=[lo, hi], shots=sum(lo <= r["d"] < hi for r in known), goals=sum(lo <= r["d"] < hi and r["goal"] == 1 for r in known))
                                   for lo, hi in zip(edges, edges[1:])],
                           at={str(d): round(float(chance(b, d)), 3) for d in (2, 4, 6, 8, 10, 12, 15, 20, 25, 30)}))
    out["match"] = {g: {who: side(b, hs, who) for who in ("us", "them")} for g, hs in G.items()}
    out["arms"] = {a: {who: side(b, [h for h in shifts if h["series"] == a], who) for who in ("us", "them")} for a in ARMS}
    both = G["flow"] + G["since"]
    out["origins"] = {who: origins(b, both, who) for who in ("us", "them")}
    out["after"] = {who: after(b, both, who) for who in ("us", "them")}
    out["defence"] = defence(b, both)
    out["boards"] = wall(both)
    out["behind"] = {who: behind_net(both, who) for who in ("us", "them")}
    out["wrist"] = {s: round(float(np.mean([r["wrist"] for h in shifts if h["series"] == s for r in h["rows"] if r["who"] == "us" and r["wrist"] is not None])), 2)
                    for s in ("drive-duels", "setup-duels", "pocket-inside", "pocket-two-inside", "smooth", "active")}
    out["unseen"] = unseen(b, both)
    out["model"], out["value"] = {}, None
    for g, hs, helpers, weight in (("flow", G["flow"], G["since"], 0.1), ("since", G["since"], G["flow"], 0.01), ("rush", G["rush"], G["early"], 0.01)):
        out["model"][g], value = model(b, hs, helpers, weight, args.draws)
        out["value"] = value if g == "since" else out["value"]
        print(g, out["model"][g]["forecast"])
        for name, r in out["model"][g]["repairs"].items():
            print(f"   {name:68} for {r['more']:+6.2f} against {-r['fewer']:+6.2f} net {r['net']:+6.2f} {r['range']}")
    out["needed"] = needed(b, both + G["early"])
    if args.draws:
        (HERE / "results.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for k in ("chance", "match", "arms", "origins", "after", "defence", "boards", "behind", "wrist", "unseen", "value", "needed"):
        print(k, json.dumps(out[k], indent=None))


if __name__ == "__main__":
    main()
