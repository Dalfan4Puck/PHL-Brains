"""The judge of the practice rinks: what does a rink make of the same moments and the same commands as the game?

    python -m research.brain.judge slow --fetch                 the slow rink (slow.py), 100 public shifts of the game
    python -m research.brain.judge rink --device cuda           the fast rink (rink.py)
    python -m research.brain.judge my.module:Rink --tune        another rink, on the 80 shifts that everybody may tune on

It cuts recordings of the real game, one against one up to full lines, into pieces of three seconds. The rink gets the first
moment of every piece and then only what the skaters did with their eight controls. The same code counts both sides.
Afterwards it starts the rink half a second before every pick-up, pass and shot.

A rink that is not the game loses the puck sooner here than with a player who looks: the recorded hands answer the recorded
puck. So read these numbers as a comparison of rinks. How a rink does with players who look stands in research/attack_rink.

The laws of the slow rink were measured on all 180 shifts, so the 100 shifts that are called the exam here are no exam for it.
For the laws of a rink all these shifts are open, those from the starts D01 and D02 too. Closed for every tuning of a rink are the exam
shifts of our own brains, because the forecasts of foretell.py are judged by them. Every table names the starts it used.
"""
import argparse
import importlib
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np

from phl_brains.challenge import motion
from phl_brains.ctu import tracking
from phl_brains.ctu.geometry import NET, board, length
from phl_brains.ctu.protocol import timing
from research.teamplay import stock
from research.teamplay.link import records

from .slow import GOALIES, SEATS, compact

HERE, LOCAL = Path(__file__).resolve().parent, Path("local")
STOCK = [f"stock-{f}" for f in stock.FORMATS]
LINK = ["link-duel", "link-pair", "link-team"]                          # ten other starts, of G106 and G107
LONG, EARLY = 90, 15                                                    # decisions in a piece, and before an event
FAR = 1e3
GROUPS = {"1v1": ("1v1",), "2v1 to 3v3": ("2v1", "2v2", "3v1", "3v2", "3v3"), "4v1 to 4v3": ("4v1", "4v2", "4v3"), "5v5": ("5v5",)}


# ---------------------------------------------------------------- the game

def shifts(pack, folder, fetch):
    if pack.startswith("stock-"):
        yield from stock.shifts(pack[6:], folder / "stock", fetch=fetch)
    else:
        yield from records.shifts(pack[5:], folder / "link", fetch=fetch)


def holder(puck, body, flag, roles):
    """Who has the puck, by the 30 Hz referee of the repo (phl_brains/ctu/tracking.py). -1: nobody. Also its stretches."""
    skaters = np.isin(roles, (1, 2))
    gap = length(body[:, :, 7:10] - puck[:, None, :3])
    gap[:, roles == 0] = np.inf
    slip = length(body[:, :, 2:4] - puck[:, None, [3, 5]])
    order = np.partition(gap, 1, axis=1)
    own, t = gap.argmin(1), np.arange(len(puck))
    ok = skaters[own] & (order[:, 0] < .88) & (order[:, 1] - order[:, 0] > .12) & (slip[t, own] < 8) & (flag[t, own, 3] < .5) & (puck[:, 1] < .5)
    stretches, now = tracking.spells(np.where(ok, own, -1), gap)
    return now, stretches


def count(puck, body, flag, roles):
    """All events of the referee, for a tape and for a rink alike."""
    b = np.zeros((*body.shape[:2], 20), "f")
    b[..., :13], b[..., 19] = body, flag[..., 3]
    return tracking.track(np.rint(puck * 1000) / 1000, np.rint(b * 1000) / 1000, roles, details=True)


def moments(puck, body, flag, roles, K):
    """Where the pieces begin. Every start is a multiple of three decisions, so that the 10 ms steps fall as in the game."""
    out = [("cut", k, min(LONG, K - k), -1, -1, -1) for k in range(0, K - 29, LONG)]
    now, stretches = holder(puck, body, flag, roles)
    begin = lambda t: max(0, (t - EARLY) // 3 * 3)
    for j, (a, end, i) in enumerate(stretches):                         # somebody gets the puck after half a second without it
        if a >= EARLY and not (now[a - EARLY:a] == i).any():
            k = begin(a)
            if K - k >= 45:
                out.append(("pickup", k, 45, a - k, i, -1))
    for e in count(puck, body, flag, roles)["events"]:
        if e["kind"] == "pass":
            left = [end for a, end, i in stretches if i == e["actor"] and end <= e["frame"]][-1]
            k = begin(left)
            if K - k >= e["frame"] - k + 6:
                out.append(("pass", k, min(LONG, K - k, e["frame"] - k + 21), e["frame"] - k, e["actor"], e["receiver"]))
        if e["kind"] == "shot":
            k = begin(e["frame"])
            out.append(("shot", k, min(60, K - k), e["frame"] - k, e["actor"], -1))
    return out


def bank(packs, folder, fetch, keep=True):
    """All pieces of these packs: the recorded states, the commands, and the exact first moment."""
    parts = []
    for pack in packs:
        path = folder / "judge" / f"{pack}-1.npz"
        if not path.exists():
            rows = []
            for leg, item, tape in shifts(pack, folder, fetch):
                K, roles = len(tape["commands"]), np.array(item["roles"])
                puck, (body, flag, hand) = tape["f"][:, 4:10], compact(tape["b"])
                ends = np.cumsum([0] + [timing(t) for t in range(K)])
                people = np.concatenate([np.concatenate([tape["b"][0], tape["extra"][0]], 1)[None], tape["ticks"][:, 19:619].reshape(-1, 10, 60)])
                slide = people[:, :, 20] > .5
                changed = np.maximum.accumulate(np.where(np.concatenate([slide[:1] & False, slide[1:] != slide[:-1]]), np.arange(len(slide))[:, None], -99), 0)
                for kind, k, long, at, who, to in moments(puck, body, flag, roles, K):
                    now, fill = np.minimum(np.arange(k, k + LONG + 1), k + long), np.minimum(np.arange(k, k + LONG), k + long - 1)
                    three = np.maximum(ends[k] - np.arange(3), 0)
                    seen = people[three]
                    rows.append(dict(
                        pack=pack, leg=leg, start=item["start"], kind=kind, first=k, long=long, at=at, who=who, to=to, roles=roles, hand=hand[k],
                        puck=puck[now], body=body[now], flag=flag[now].astype("i1"), puck3=puck[max(0, k - 3)], body3=body[max(0, k - 3)], flag3=flag[max(0, k - 3)],
                        commands=tape["commands"][fill], path=np.stack([tape["wrists"][ends[t]:ends[t + 1], :, 0].any(0) for t in fill]),
                        touch=tape["extra"][now[1:], :, 2].astype("i1"), pad=(tape["extra"][now[1:], :][:, :, 8:10] > 0).any((1, 2)), goal=np.where(now == K, item["goal"], 0),
                        rows=seen[:, :, :48], aims=seen[:, :, 48:50], since=np.minimum(ends[k] - changed[ends[k]], 99), lateral=seen[0, :, 59], dashed=np.full(10, 9.), spin=(tape["ticks"][ends[k] - 1, 17] if k else tape["spin"][0, 5])))
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **{key: np.array([r[key] for r in rows]) for key in rows[0]})
        with np.load(path, allow_pickle=False) as z:
            parts.append({key: z[key] for key in z.files})
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def choose(bank, mask):
    return {k: v[mask] for k, v in bank.items()}


def half(bank, tune):
    """D01 to D04 are for tuning. D05, D06 and the ten starts of Link are the exam."""
    early = np.isin(bank["start"], ["D01", "D02", "D03", "D04"]) & np.char.startswith(bank["pack"], "stock-")
    return choose(bank, early if tune else ~early)


# ---------------------------------------------------------------- the rink

def numbers(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def play(make, bank, batch=0, tape=True, seed=0, says=None, **more):
    """The rink gets the first moment and the commands of every piece. Returns its states in the shapes of the bank."""
    P, out, began = len(bank["long"]), {k: [] for k in ("puck", "body", "flag", "goal", "touch")}, time.time()
    order = np.argsort(-bank["long"], kind="stable")
    for a in range(0, P, batch or P):
        j = order[a:a + (batch or P)]
        rink = make(len(j), seed=seed + a, **more)
        starts = {k: bank[k][j] if k in ("roles", "hand", "puck3", "body3", "flag3") else bank[k][j, 0] for k in ("roles", "hand", "puck", "body", "flag", "puck3", "body3", "flag3")}
        if tape:
            starts["tape"] = {k: bank[k][j] for k in ("rows", "aims", "since", "lateral", "dashed", "spin")}
        rink.reset(np.arange(len(j)), starts)
        takes = inspect.signature(rink.step).parameters
        film = {k: [numbers(getattr(rink, k)).copy()] for k in ("puck", "body", "flag", "goal")}
        film["touch"] = []
        for t in range(LONG):
            if t >= bank["long"][j].max():
                break
            u = bank["commands"][j, t]
            extra = {}
            if "goalies" in takes:
                extra["goalies"] = u[:, GOALIES]
            rink.step(u[:, SEATS, :8].reshape(len(j), 2, 4, 8), **extra)
            for k in ("puck", "body", "flag", "goal"):
                film[k].append(numbers(getattr(rink, k)).copy())
            film["touch"].append(numbers(rink.touch).copy() if hasattr(rink, "touch") else np.zeros((len(j), 10)))
        for k, v in film.items():
            v = np.stack(v, 1)
            out[k].append(np.concatenate([v, np.repeat(v[:, -1:], LONG + (k != "touch") - v.shape[1], 1)], 1))
        if says:
            says(f"{min(P, a + len(j))} of {P} pieces, {time.time() - began:.0f} s")
    back = np.argsort(order, kind="stable")
    film = {k: np.concatenate(v)[back] for k, v in out.items()}
    return {**film, "goal": first_goal(film["goal"])}


def first_goal(goal):
    """Once scored, always scored."""
    at = (goal != 0).argmax(1)
    return np.where((goal != 0).any(1)[:, None] & (np.arange(goal.shape[1]) >= at[:, None]), goal[np.arange(len(goal)), at][:, None], 0)


# ---------------------------------------------------------------- the counts

def middle(x, scale=100.):
    """Middle and worst tenth, in centimetres."""
    x = np.asarray(x, float)
    return dict(n=len(x), middle=round(float(np.median(x)) * scale, 1), tenth=round(float(np.quantile(x, .9)) * scale, 1)) if len(x) else dict(n=0, middle=None, tenth=None)


def share(x):
    x = np.asarray(x, float)
    return dict(n=len(x), share=round(100 * float(x.mean()), 1)) if len(x) else dict(n=0, share=None)


def clearance(x, z):
    return np.vectorize(lambda a, b: motion.boards(a, b)[0])(x, z)


def feet(game, rink):
    """Skaters alone on free ice, skaters at the boards, and skaters who bump."""
    cut = game["kind"] == "cut"
    G, R, there = game["body"][cut], rink["body"][cut], game["roles"][cut] > 0
    long, end = game["long"][cut], np.arange(LONG + 1)
    at = G[..., :2].astype(float)
    apart = length(at[:, :, :, None] - at[:, :, None])                  # P, T, 10, 10
    apart[~np.broadcast_to((there[:, None, :, None] & there[:, None, None, :]), apart.shape)] = FAR
    apart[:, :, range(10), range(10)] = FAR
    near = apart.min(-1)
    wall = clearance(at[..., 0], at[..., 1])
    net = (np.abs(at[..., 0]) < 2.6) & (np.abs(np.abs(at[..., 1]) - 40.7) < 1.6)
    off = length(G[..., :2] - R[..., :2])
    skater = there & ~np.isin(np.arange(10), GOALIES)
    out = {}
    free = np.logical_and.accumulate((near > 1.4) & (wall > .6) & ~net, 1)
    for name, T in (("0.5 s", 15), ("1 s", 30), ("2 s", 60), ("3 s", 90)):
        ok = skater & free[:, T] & (long >= T)[:, None]
        out[f"feet, free ice, {name}"] = middle(off[:, T][ok])
        if T in (30, 90):
            turn = np.degrees(np.arccos(np.clip((G[:, T, :, 4:6] * R[:, T, :, 4:6]).sum(-1), -1, 1)))
            out[f"facing, free ice, {name}"] = middle(turn[ok], 1)
    for name, hit in (("bump", near < .95), ("boards", (wall < .42) & (near > 1.2)), ("net", net & (near > 1.2))):
        first = np.where(hit.any(1), hit.argmax(1), 999)
        calm = np.logical_and.accumulate((near > (1.1 if name == "bump" else 1.4)) & ((wall > .6) | (name == "boards")) & (~net | (name == "net")) | (end[None, :, None] >= first[:, None]), 1).all(1)
        p, i = np.nonzero(skater & (first >= 3) & (first + 15 <= long[:, None]) & calm)
        t = first[p, i]
        before, after = off[p, t - 1, i], off[p, t + 15, i]
        good = before < .15                                              # only where the way there was right
        out[f"feet, half a second after a {name}" if name != "boards" else "feet, half a second along the boards"] = middle(after[good])
        if name == "bump":
            v = lambda b, t: b[p, t, i, 2:4]
            q = np.minimum(t + 6, long[p])
            out["speed after a bump, off by"] = middle(length(v(G, q) - v(R, q))[good])
    keeper = there & np.isin(np.arange(10), GOALIES)
    for name, T in (("1 s", 30), ("3 s", 90)):
        out[f"goalie, {name}"] = middle(off[:, T][keeper & (long >= T)[:, None]])
    return out


def sticks(game, rink):
    cut = game["kind"] == "cut"
    G, R, skater = game["body"][cut], rink["body"][cut], (game["roles"][cut] > 0) & ~np.isin(np.arange(10), GOALIES)

    def reach(b):                                                       # the blade as its skater sees it: right, up, ahead
        d = b[..., [7, 9]] - b[..., :2]
        return np.stack([d[..., 0] * b[..., 5] - d[..., 1] * b[..., 4], b[..., 8], d[..., 0] * b[..., 4] + d[..., 1] * b[..., 5]], -1)
    off = length(reach(G) - reach(R))
    return {f"blade, {name}": middle(off[:, T][skater & (game["long"][cut] >= T)[:, None]]) for name, T in (("0.1 s", 3), ("0.5 s", 15), ("1 s", 30), ("3 s", 90))}


def loose(game, rink):
    """The puck while nobody touches it in the game, and just after the first touch."""
    out, off = {}, length(game["puck"][..., :3] - rink["puck"][..., :3])
    touched = (game["touch"] > 0).any(-1) | game["pad"]
    first = np.where(touched.any(1), touched.argmax(1), 999)            # touched in decision `first`: seen in the state after it
    now = (length(game["body"][:, 0, :, 7:10] - game["puck"][:, 0, None, :3]) < .88).any(-1)       # on a stick already
    cut = game["kind"] == "cut"
    for name, T in (("0.5 s", 15), ("1 s", 30), ("2 s", 60)):
        ok = cut & (first >= T) & (game["long"] >= T) & ~now
        out[f"free puck, {name}"] = middle(off[:, T][ok])
    p = np.flatnonzero((first >= 2) & (first < 60) & (first + 7 <= game["long"]) & ~now)
    p = p[off[p, first[p]] < .10]                                       # it came to the blade in the right way
    for name, d in (("0.1 s", 4), ("0.2 s", 7)):
        out[f"puck, {name} after the first touch"] = middle(off[p, first[p] + d])
    return out


def carries(game, rink):
    """Pieces that begin with the puck on a stick: how many skaters still have it, without a break of 0.4 s?"""
    out = {}
    kept = []
    for p in np.flatnonzero(game["kind"] == "cut"):
        T = int(game["long"][p])
        a, _ = holder(game["puck"][p, :T + 1], game["body"][p, :T + 1], game["flag"][p, :T + 1], game["roles"][p])
        if a[0] < 0 or T < LONG:
            continue
        b, _ = holder(rink["puck"][p], rink["body"][p], rink["flag"][p], game["roles"][p])
        i = a[0]
        lost = []
        for now in (a, b):
            gone = np.convolve(now != i, np.ones(12), "valid") >= 12
            lost.append(gone.argmax() if gone.any() else 999)
        kept.append(lost)
    kept = np.array(kept).reshape(-1, 2)
    for name, T in (("0.5 s", 15), ("1 s", 30), ("1.5 s", 45), ("2 s", 60)):
        g, r = kept[:, 0] > T, kept[:, 1] > T
        if g.any():
            out[f"still has it after {name}"] = dict(n=len(g), game=round(100 * g.mean(), 1), rink=round(100 * r.mean(), 1), same=round(100 * r[g].mean(), 1))
    return out


def plays(game, rink):
    """Pick-ups, passes and shots, started half a second before."""
    out, hits = {}, {}
    found = dict(pickup=[], late=[], held=[], passed=[], reached=[], sent=[], way=[], shot=[], speed=[], aim=[], height=[], frame=[], frames=[], goal=[], goals=[])
    for p in np.flatnonzero(game["kind"] != "cut"):
        T, at, i, j, roles = int(game["long"][p]), int(game["at"][p]), int(game["who"][p]), int(game["to"][p]), game["roles"][p]
        view = lambda d: (d["puck"][p, :T + 1].astype(float), d["body"][p, :T + 1], d["flag"][p, :T + 1], roles)
        if game["kind"][p] == "pickup":
            now, _ = holder(*view(rink))
            mine = np.flatnonzero(now == i)
            mine = mine[mine >= 3]
            t = mine[0] if len(mine) else 999
            found["pickup"].append(abs(t - at) <= 9)
            if abs(t - at) <= 9:
                found["late"].append((t - at) / 30)
            g, _ = holder(*view(game))
            if at + 15 <= T and (g[at + 9:at + 16] == i).any():
                found["held"].append((now[at + 9:at + 16] == i).any())
        elif game["kind"][p] == "pass":
            now, stretches = holder(*view(rink))
            got = [a for a, _, w in stretches if w == j and a > 3]
            found["passed"].append(any(abs(a - at) <= 15 for a in got))
            t = min(T, EARLY + 6)
            v = [d["puck"][p, t, [3, 5]].astype(float) for d in (game, rink)]
            found["sent"].append(abs(length(v[0]) - length(v[1])))
            found["way"].append(np.degrees(np.arccos(np.clip(v[0] @ v[1] / max(1e-6, length(v[0]) * length(v[1])), -1, 1))))
        else:
            side, u = (1 if i < 5 else -1), at + 2
            if u > T:
                continue
            a, b = (d["puck"][p, u].astype(float) for d in (game, rink))
            ok = side * b[5] > 6 and length(b[[3, 5]]) > .6 * length(a[[3, 5]])
            found["shot"].append(ok)
            here, there = tracking.projection(a, side), tracking.projection(b, side)
            if ok and here and there:
                found["speed"].append(length(b[[3, 5]]) / length(a[[3, 5]]) - 1)
                found["aim"].append(abs(here[0] - there[0]))
                found["height"].append(abs(here[1] - there[1]))
                found["frame"].append(tracking.region(*here)[0])
                found["frames"].append(tracking.region(*there)[0])
            found["goal"].append(game["goal"][p, T] == side)
            found["goals"].append(rink["goal"][p, T] == side)
    out["pick-ups: the same skater, 0.3 s early or late at the most"] = share(found["pickup"])
    out["pick-ups: and still has it 0.4 s later"] = share(found["held"])
    out["passes that arrive at the same stick"] = share(found["passed"])
    out["passes: speed off, m/s"] = middle(found["sent"], 1)
    out["passes: direction off, degrees"] = middle(found["way"], 1)
    out["shots that leave the stick as a shot"] = share(found["shot"])
    out["shots: speed off, percent"] = middle(np.abs(found["speed"]), 100)
    out["shots: place at the net off, sideways"] = middle(found["aim"])
    out["shots: place at the net off, height"] = middle(found["height"])
    f, g = np.array(found["frame"], bool), np.array(found["frames"], bool)
    out["shots on the frame"] = dict(n=len(f), game=round(100 * float(f.mean()), 1), rink=round(100 * float(g.mean()), 1), same=round(100 * float((f == g).mean()), 1)) if len(f) else dict(n=0)
    out["shots: goals"] = dict(n=len(found["goal"]), game=int(np.sum(found["goal"])), rink=int(np.sum(found["goals"])))
    return out


def everything(game, rink):
    """The referee's counts over all pieces of three seconds, per minute of play."""
    out = {}
    cut = np.flatnonzero(game["kind"] == "cut")
    lineup = np.array([f"{(r[:4] > 0).sum()}v{(r[5:9] > 0).sum()}" for r in game["roles"]])
    lineup = np.where(lineup == "4v4", "5v5", lineup)
    for name, those in [("all", None), *GROUPS.items()]:
        rows = {}
        for who, d in (("game", game), ("rink", rink)):
            c = dict(frames=0, possession=0, carries=0, sustained=0, passes=0, attempts=0, targets=0, goals=0)
            for p in cut if not those else cut[np.isin(lineup[cut], those)]:
                T = int(game["long"][p])
                r = count(d["puck"][p, 1:T + 1].astype(float), d["body"][p, 1:T + 1], d["flag"][p, 1:T + 1], game["roles"][p])
                c["frames"] += T
                c["goals"] += int(d["goal"][p, T] != 0)
                for s in r["skaters"]:
                    for k in ("possession", "carries", "sustained", "passes", "attempts", "targets"):
                        c[k] += s[k]
            if not c["frames"]:
                continue
            m = c["frames"] / 1800
            rows[who] = dict(minutes=round(m, 1), control=round(100 * c["possession"] / c["frames"], 1), carries=round(c["carries"] / m, 1), passes=c["passes"], shots=c["attempts"], targets=c["targets"], goals=c["goals"])
        if rows:
            out[name] = rows
    return out


def judge(game, rink):
    return dict(feet=feet(game, rink), sticks=sticks(game, rink), puck=loose(game, rink), carries=carries(game, rink), plays=plays(game, rink), all=everything(game, rink))


# ---------------------------------------------------------------- the table

def lines(result):
    for part in ("feet", "sticks", "puck", "carries", "plays"):
        for name, r in result[part].items():
            if "middle" in r:
                unit = "°" if "facing" in name or "degrees" in name else "%" if "percent" in name else "m/s" if "m/s" in name else "cm"
                yield name, r["n"], "", f"{r['middle']} / {r['tenth']} {unit}"
            elif "share" in r:
                yield name, r["n"], "100", str(r["share"])
            elif r.get("n"):
                yield name, r["n"], str(r["game"]), f"{r['rink']}" + (f" (same {r['same']})" if "same" in r else "")
    for name, r in result["all"].items():
        for k in ("control", "carries", "passes", "shots", "targets", "goals"):
            label = dict(control="time with the puck on a stick, %", carries="times somebody gets it, per minute", passes="passes", shots="shots", targets="shots on the frame", goals="goals")[k]
            yield f"{name}: {label}", f"{r['game']['minutes']} min", str(r["game"][k]), str(r["rink"][k])


def show(result):
    rows = [("What", "Cases", "Game", "Rink"), *[tuple(map(str, r)) for r in lines(result)]]
    wide = [max(len(r[c]) for r in rows) for c in range(4)]
    for j, r in enumerate(rows):
        print("| " + " | ".join(v.ljust(w) if c == 0 else v.rjust(w) for c, (v, w) in enumerate(zip(r, wide))) + " |")
        if j == 0:
            print("|:" + "-" * wide[0] + " |" + "|".join("-" * (w + 1) + ":" for w in wide[1:]) + "|")


def load(name):
    if ":" in name:
        module, thing = name.split(":")
    else:
        module, thing = f"research.brain.{name}", "Rink"
    return getattr(importlib.import_module(module), thing)


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("rink", help="slow, rink, or module:Class")
    ask.add_argument("--tune", action="store_true", help="The shifts that may be used for tuning. Without it: the exam")
    ask.add_argument("--packs", nargs="+", default=STOCK + LINK, choices=STOCK + LINK)
    ask.add_argument("--folder", type=Path, default=LOCAL, help="Has stock/ and link/ with the recordings")
    ask.add_argument("--fetch", action="store_true", help="Download the recordings (590 MB) if they are missing")
    ask.add_argument("--device", default="cpu")
    ask.add_argument("--batch", type=int, default=0, help="Rinks at once. 0 is all")
    ask.add_argument("--arrays-only", action="store_true", help="Do not give the rink the exact first moment of the tape, only the arrays of README.md")
    ask.add_argument("--every", type=int, default=1, help="Take only every n-th piece")
    ask.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="More settings for the rink")
    ask.add_argument("--out", type=Path, help="Write the numbers as JSON")
    ask.add_argument("--film", type=Path, help="Keep what the rink played in this file, or read it if it is there")
    a = ask.parse_args()
    game = half(bank(a.packs, a.folder, a.fetch), a.tune)
    if a.every > 1:
        game = choose(game, np.arange(len(game["long"])) % a.every == 0)
    more = {k: json.loads(v) if v[:1] in "0123456789-tf[{" else v for k, v in (s.split("=", 1) for s in a.set)}
    if a.film and a.film.exists():
        with np.load(a.film, allow_pickle=False) as z:
            rink = {k: z[k] for k in z.files}
    else:
        rink = play(load(a.rink), game, a.batch, not a.arrays_only, device=a.device, says=lambda s: print(s, file=sys.stderr, flush=True), **more)
        if a.film:
            a.film.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(a.film, **rink)
    result = judge(game, rink)
    names, many = np.unique(game["start"], return_counts=True)
    print("Starts, with their pieces: " + ", ".join(f"{s} {n}" for s, n in zip(names, many)) + "\n")
    if a.rink == "slow":
        print("The laws of the slow rink were measured on all 180 shifts, so the shifts that are called the exam are no exam for it.\n")
    show(result)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
