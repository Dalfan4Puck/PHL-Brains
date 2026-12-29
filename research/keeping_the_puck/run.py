"""What decides whether you keep a loose puck? Every number in README.md.

Needs numpy and packs 1-13. Takes a few minutes in two processes.
Run python -m research.keeping_the_puck.run from the repository root.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
import json

import numpy as np

from phl_brains import compile_brain
from phl_brains.challenge.data import LAST, START, clips
from phl_brains.challenge.observe import wrist
from phl_brains.challenge.race import GAP, Race, run, score
from phl_brains.ctu.geometry import NET, board, length, vector
from phl_brains.ctu.tracking import spells
from research.replays import games, load

HERE = Path(__file__).resolve().parent
REACH, HIGH, QUIET = .30, .15, 9.      # the version 2 rule, in m, m and m/s
AFTER = {"0.5 s": 15, "1 s": 30}       # ticks after the touch
WHO = ("nobody", "ours", "rival")
REACHES = (.25, .30, .35, .40)
CLOSE = ["gap 0.65", *(f"reach {r:.2f}" for r in REACHES), "too high", *(f"edge {r:.2f}" for r in REACHES)]
MATES = np.array([[j for j in range(k // 5 * 5, k // 5 * 5 + 4) if j != k][:3] for k in range(10)])
RIVALS = np.array([[5, 6, 7, 8], [0, 1, 2, 3]])
FACTS = {
    "gap": "blade to puck, the version 1 number",
    "flat_gap": "blade to puck along the ice",
    "path": "closest the blade will come in the next tick",
    "stick": "stick speed, compared with the body",
    "slide": "sliding",
    "meet": "blade speed, compared with the puck",
    "pace": "puck speed, compared with the skater",
    "puck": "puck speed",
    "height": "puck height",
    "skate": "skating speed",
    "ahead": "puck ahead of the body",
    "side": "puck toward the stick side",
    "facing": "angle between facing and the incoming puck",
    "rival_blade": "nearest rival blade to the puck",
    "rival_body": "nearest rival body to the skater",
    "rival_speed": "how fast that rival closes in",
    "mate": "nearest teammate to the skater",
    "boards": "puck to the boards"}
NAMES = list(FACTS)
RULES = ["version 1, clean", "version 2, soft", "quiet stick, on skates"]
TOGETHER = {
    "stick and slide": ["stick", "slide"],
    "stick, slide and gap": ["stick", "slide", "gap"],
    "five facts": ["stick", "slide", "meet", "path", "rival_blade"],
    "all facts": NAMES}


# --- Measuring a touch -------------------------------------------------------

def control(p, b, fallen):
    """Who controls the puck on each tick, by the rule in HOCKEY.md. -1 is nobody."""
    gap = length(b[..., 7:10] - p[:, None, :3])
    slip = np.hypot(b[..., 2] - p[:, None, 3], b[..., 3] - p[:, None, 5])
    near, owner, t = np.partition(gap, 1, 1), gap.argmin(1), np.arange(len(p))
    ok = ((owner % 5 != 4) & (near[:, 0] < .88) & (near[:, 1] - near[:, 0] > .12)
          & (slip[t, owner] < 8) & ~fallen[t, owner] & (p[:, 1] < .5))
    return spells(np.where(ok, owner, -1), gap)[1]


def stick(b):
    return np.hypot(b[..., 10] - b[..., 2], b[..., 12] - b[..., 3])


def approach(p, b):
    """If nothing changes, how close does the blade come in the next tick, and how high above the puck?"""
    d, w = b[..., 7:10] - p[..., :3], b[..., 10:13] - p[..., 3:6]
    s = np.clip(-(d * w).sum(-1) / np.maximum((w * w).sum(-1), 1e-9), 0, 1 / 30)
    d = d + w * s[..., None]
    return length(d), d[..., 1]


def facts(p, b, slide, hand, t, k):
    """What can be measured on tick t about skater k and the puck, in the order of FACTS."""
    i, p, me, mates, rivals = np.arange(len(t)), p[t], b[t, k], b[t[:, None], MATES[k]], b[t[:, None], RIVALS[k // 5]]
    front = me[:, 4:6]
    right = np.stack([front[:, 1], -front[:, 0]], 1)
    come = p[:, [3, 5]] - me[:, 2:4]
    side, ahead = vector(p[:, [0, 2]] - me[:, :2], right, front).T
    away = me[:, None, :2] - rivals[..., :2]
    j = length(away).argmin(1)
    away, body = away[i, j], length(away[i, j])
    cos = -(come * front).sum(1) / np.maximum(length(come), .01)
    return np.stack([
        length(me[:, 7:10] - p[:, :3]), length(me[:, [7, 9]] - p[:, [0, 2]]), approach(p, me)[0], stick(me), slide[t, k],
        length(me[:, 10:13] - p[:, 3:6]), length(come), length(p[:, [3, 5]]), p[:, 1], length(me[:, 2:4]),
        ahead, side * hand[k], np.degrees(np.arccos(np.clip(cos, -1, 1))),
        length(rivals[..., 7:10] - p[:, None, :3]).min(1), body,
        ((rivals[i, j, 2:4] - me[:, 2:4]) * away).sum(1) / np.maximum(body, .1),
        length(mates[..., :2] - me[:, None, :2]).min(1), board(p[:, [0, 2]])[0]], 1)


def arrival(p, me, slide, blocked, reach=REACH):
    """Both versions of the drill. Arrays are races x 19 ticks, from takeover to one tick before the touch."""
    near, up = approach(p, me)
    close = (near <= reach) & (up <= HIGH)
    close[:, 0] = False
    met, i = close.any(1), np.arange(len(p))[:, None]
    at = np.where(met, close.argmax(1), 18)[:, None]
    three = np.maximum(at + [-2, -1, 0], 0)
    quiet, skating = (stick(me)[i, three] <= QUIET).all(1), ~slide[i, three].any(1)
    clean, soft = (length(me[:, -1, 7:10] - p[:, -1, :3]) <= GAP) & ~blocked, met & quiet & skating & ~blocked
    return dict(clean=clean, met=met, quiet=quiet, skating=skating, soft=soft,
                rules=np.stack([clean, soft, quiet & skating], 1).astype(float))


def obstacles(me, everyone, k):
    """The wall, traffic and net flags of version 1, on a recorded path."""
    rail, out = (v.reshape(*me.shape[:2], -1) for v in board(me[..., :2].reshape(-1, 2)))
    body = length(everyone[..., :2] - me[:, :, None, :2])
    body[np.arange(len(k)), :, k] = 9
    x, z = np.abs(me[..., 0]), np.abs(me[..., 1])
    flag = ((rail[..., 0] < .38) & ((out * me[..., 2:4]).sum(-1) > 1.8) | (body < .70).any(-1)
            | (x < 1.96) & (z > NET - .25) & (z < NET + 1.5))
    return flag[:, 1:].any(1)


def meetings(p, b, fallen, enter, last):
    """When a blade first gets this close to a loose puck, does that skater touch it? In the order of CLOSE."""
    n = len(p)
    near, up = approach(p[:, None], b)
    able = ((np.arange(n) - last >= 19) & (p[:, 1] <= .72) & (np.arange(n) < n - 3))[:, None] & ~fallen
    able[:, [4, 9]] = False
    soon = np.stack([np.r_[enter[j:], np.zeros((j, 10), bool)] for j in (1, 2, 3)])
    low = up <= HIGH
    ways = [length(b[..., 7:10] - p[:, None, :3]) <= GAP, *(low & (near <= r) for r in REACHES), ~low & (near <= REACH)]
    edges = [low & (near <= r) & (near > r - .05) for r in REACHES]
    out = []
    for j, hit in enumerate(ways + edges):
        hit = hit & able
        if j < len(ways):
            seen = np.cumsum(hit, 0)
            hit &= seen - 1 == np.where(last[:, None] >= 0, seen[last], 0)
        out.append([hit.sum(), (hit & soon[0]).sum(), (hit & soon.any(0)).sum()])
    return np.array(out)


def before(v):
    """For each tick, how many earlier ticks were true."""
    return np.cumsum(np.r_[np.zeros_like(v[:1]), v], 0, dtype=int)


def study(name):
    """Every first touch in one game, and every time a blade got close."""
    g, rows, close = load(name), [], np.zeros((len(CLOSE), 3), int)
    for s, hand in zip(g.stretches(), g.hand):
        p, b, change = g.puck[s].astype(float), g.body[s].astype(float), g.touch[s].astype(int)
        slide, fallen, enter, t = g.flag[s][..., 1] > 0, g.flag[s][..., 3] > 0, change[..., 0] > 0, np.arange(len(p))
        # A stick is on the puck from the tick it begins to touch until every touch has ended.
        on = np.cumsum(change[..., 0] - change[..., 1], 0)
        busy = (change > 0).any((1, 2)) | (on > np.minimum(np.minimum.accumulate(on, 0), 0)).any(1)
        last = np.maximum.accumulate(np.where(busy, t, -1))
        close += meetings(p, b, fallen, enter, last)
        T = np.flatnonzero((enter.sum(1) == 1) & ~enter[:, [4, 9]].any(1) & (t >= 19) & ~np.r_[True, busy[:-1]])
        if not len(T):
            continue
        k, W, since = enter[T].argmax(1), T[:, None] + np.arange(-19, 0), last[T - 1] + 1
        P, me, owner = p[W], b[W, k[:, None]], control(p, b, fallen)
        # The drill's own filter. The wide one only asks for three ticks without anyone in control.
        far, down, loose = length(P[:, 1, [0, 2]] - me[:, 1, :2]), before(fallen), before(owner < 0)
        drill = ((T - since >= 19) & (T >= 48) & (p[T, 1] <= .72) & (far > 2) & (far < 19)
                 & (length(P[:, 1, [3, 5]]) <= 29) & (down[T + 1, k] == down[np.maximum(T - 48, 0), k]))
        # 0 nobody, 1 our team, 2 the rival, -9 play has stopped.
        team = np.r_[np.where(owner < 0, -1, owner // 5), np.full(121, -9)][T[:, None] + np.arange(121)]
        who = np.select([team == -9, team == -1, team == k[:, None] // 5], [-9, 0, 1], 2)
        path = P, me, slide[W, k[:, None]], obstacles(me, b[W], k)
        rows.append(dict(
            arrival(*path), soft_at=np.stack([arrival(*path, r)["soft"] for r in REACHES], 1),
            **{h: who[:, n] for h, n in AFTER.items()},
            next=who[np.arange(len(T)), 30 + (who[:, 30:] > 0).argmax(1)],
            sent=length(np.r_[p, np.zeros((3, 6))][T + 3][:, [3, 5]]) >= 15,
            game=np.full(len(T), int(name[1:])), drill=drill, wide=loose[T] - loose[since] >= 3,
            **{when: facts(p, b, slide, hand, T - n, k) for when, n in (("takeover", 19), ("before", 1), ("touch", 0))}))
    return {q: np.concatenate([r[q] for r in rows]) for q in rows[0]}, close


def gather(split):
    with ProcessPoolExecutor(2) as pool:
        rows, close = zip(*pool.map(study, games(split), chunksize=5))
    return {q: np.concatenate([r[q] for r in rows]) for q in rows[0]}, sum(close)


# --- Judging a number --------------------------------------------------------

def show(x):
    return f"{100 * x[0]:5.1f} [{100 * x[1]:.1f}, {100 * x[2]:.1f}]"


def bend(X, seen):
    """Each column as a line that may bend at the quintiles of the games it was fitted on."""
    out = []
    for x, old in zip(X.T, seen.T):
        out.append(x)
        if len(np.unique(old)) > 2:
            low, *corners, high = np.quantile(old, [.005, .2, .4, .6, .8, .995])
            out[-1] = x = np.clip(x, low, high)
            out += [np.maximum(x - c, 0) for c in corners]
    return np.stack(out, 1)


def logistic(X, y, *new):
    """Fit on X and y, then predict each table in new."""
    mid, width = X.mean(0), X.std(0) + 1e-9
    X, *new = (np.c_[np.ones(len(v)), (v - mid) / width] for v in (X, *new))
    w, ridge = np.zeros(X.shape[1]), np.eye(X.shape[1])
    ridge[0, 0] = 0
    for _ in range(8):
        q = 1 / (1 + np.exp(-X @ w))
        w -= np.linalg.solve((X.T * (q * (1 - q))) @ X + ridge, X.T @ (q - y) + ridge @ w)
    return [1 / (1 + np.exp(-v @ w)) for v in new]


def predict(X, y, game):
    """Predictions for twelve games at a time from a fit on the other 108."""
    p = np.zeros(len(y))
    for f in range(10):
        out = game % 10 == f
        p[out], = logistic(bend(X[~out], X[~out]), y[~out], bend(X[out], X[~out]))
    return p


def resample(game, draws=400):
    """Weights for the games as played, then for whole games drawn with replacement."""
    names, where = np.unique(game, return_inverse=True)
    r = np.random.default_rng(7)
    yield np.ones(len(game))
    for _ in range(draws):
        yield np.bincount(r.integers(0, len(names), len(names)), minlength=len(names))[where].astype(float)


def interval(stat, game):
    """Each number with its 95% interval."""
    first, *many = [stat(w) for w in resample(game)]
    return np.round(np.stack([first, *np.quantile(many, [.025, .975], 0)], -1), 4).tolist()


def rate(flags, game):
    return interval(lambda w: np.array([(w * v).sum() / w.sum() for v in flags]), game)


def judge(p, y, game):
    """How often p ranks a kept puck above a lost one, and the share of a constant guess's log loss it saves."""
    level, at = np.unique(p, return_inverse=True)
    loss = -np.where(y, np.log(p), np.log(1 - p))

    def stat(w):
        kept, lost = np.bincount(at, w * y), np.bincount(at, w * ~y)
        base = kept.sum() / w.sum()
        return np.array([(kept * (np.cumsum(lost) - lost / 2)).sum() / (kept.sum() * lost.sum()),
                         1 + (w * loss).sum() / w.sum() / (base * np.log(base) + (1 - base) * np.log(1 - base))])
    return dict(zip(("auc", "saved"), interval(stat, game)))


def versus(name, flag, y, game):
    """How much more often the puck is kept with the flag than without it."""
    def stat(w):
        yes, no = (np.average(y[m], weights=w[m]) for m in (flag, ~flag))
        return np.array([yes, no, yes - no])
    yes, no, gap = interval(stat, game)
    ahead = sum(y[flag & (game == g)].mean() > y[~flag & (game == g)].mean() for g in np.unique(game))
    n = len(np.unique(game))
    print(f"{name:36} {100 * flag.mean():.1f}% of touches. {100 * yes[0]:.1f} against {100 * no[0]:.1f}, "
          f"difference {show(gap)}, ahead in {ahead} of {n} games")
    return dict(share=round(float(flag.mean()), 4), yes=yes[0], no=no[0], difference=gap, games_ahead=int(ahead), games=n)


def same_start(flag, X, y, game):
    """The difference with every fact at takeover held fixed. The error comes from leaving out a tenth of the games."""
    def gap(m):
        Z = bend(X, X)
        yes, no = logistic(np.c_[flag, Z][m], y[m], np.c_[np.ones(len(y)), Z], np.c_[np.zeros(len(y)), Z])
        return (yes - no).mean()
    parts = np.array([gap(game % 10 != f) for f in range(10)])
    whole, error = gap(np.ones(len(y), bool)), (.9 * ((parts - parts.mean()) ** 2).sum()) ** .5
    return np.round([whole, whole - 1.96 * error, whole + 1.96 * error], 4).tolist()


# --- The report --------------------------------------------------------------

def describe(D, split):
    """How many touches there are and what follows them."""
    out = {}
    for name in ("drill", "wide"):
        out[name] = row = dict(touches=int(D[name].sum()), per_game=round(D[name].sum() / len(games(split)), 1))
        for h in AFTER:
            m = D[name] & (D[h] >= 0)
            row[h] = dict(zip(WHO, rate([D[h][m] == i for i in range(3)], D["game"][m])))
            row[h]["cut_off"] = int(D[name].sum() - m.sum())
            print(f"{split} {name}, {row['touches']} touches, {row['per_game']} a game. After {h}:",
                  ", ".join(f"{v} {show(row[h][v])}" for v in WHO))
    return out


def rank(train, dev):
    """Each rule and each fact alone, then a few together. Fitted on training games only."""
    out, tables = {}, dict(rules=RULES, before=NAMES, touch=NAMES, takeover=NAMES)
    tests = [(when, n, [n]) for when, names in tables.items() for n in names]
    tests += [("before", n, c) for n, c in TOGETHER.items()] + [("takeover", "all facts", NAMES)]
    for when, name, c in tests:
        c, row = [tables[when].index(n) for n in c], out.setdefault(when, {}).setdefault(name, {})
        for h in AFTER:
            X, y = train[when][:, c], train[h] == 1
            row[h] = dict(train=judge(predict(X, y, train["game"]), y, train["game"]))
            if dev:
                p, = logistic(bend(X, X), y, bend(dev[when][:, c], X))
                row[h]["dev"] = judge(p, dev[h] == 1, dev["game"])
        print(f"{when:9}{name:23}", " | ".join(f"{h} {s}: order {show(v['auc'])}, saved {show(v['saved'])}"
                                               for h in AFTER for s, v in row[h].items()))
    return out


def cuts(D):
    """Keeping the puck by gap and by stick speed, and the best place to split people in two."""
    out = {}
    for fact, edges, grid in (("gap", [0, .3, .4, .5, .65, .8, 9], np.arange(.30, 1.01, .05)),
                              ("stick", [0, 3, 6, 9, 12, 99], np.arange(4, 15, 1.))):
        x, out[fact] = D["before"][:, NAMES.index(fact)], {}
        for h in AFTER:
            y, below = D[h] == 1, [x <= c for c in grid]

            def loss(w, m=1):
                n, k = (w * m).sum(), (w * m * y).sum()
                return -k * np.log(k / n) - (n - k) * np.log(1 - k / n)
            saved = np.array([[1 - (loss(w, m) + loss(w, ~m)) / loss(w) for m in below]
                              for w in resample(D["game"], 200)])
            best = grid[saved.argmax(1)]
            span = np.quantile(best[1:], [.025, .975])
            steps = {f"{a} to {z}": rate([y[(x > a) & (x <= z)]], D["game"][(x > a) & (x <= z)])[0]
                     for a, z in zip(edges, edges[1:])}
            out[fact][h] = dict(kept=steps, best_cut=[round(float(v), 2) for v in (best[0], *span)],
                                saved={f"{c:.2f}": round(float(v), 4) for c, v in zip(grid, saved[0])})
            print(f"{fact}, kept after {h}:", ", ".join(f"{n} {show(v)}" for n, v in steps.items()))
            print(f"  best cut {best[0]:.2f} {span.round(2)}, saves {100 * saved[0].max():.1f}%")
    return out


def compare(D):
    """How often people keep the puck, by the way they arrived."""
    quiet, skating, soft, sent, game = (D[n] for n in ("quiet", "skating", "soft", "sent", "game"))
    kept = {h: D[h] == 1 for h in AFTER}
    groups = {"quiet stick, on skates": quiet & skating, "quiet stick, sliding": quiet & ~skating,
              "swinging, on skates": ~quiet & skating, "swinging, sliding": ~quiet & ~skating,
              "quiet stick": quiet, "swinging": ~quiet, "on skates": skating, "sliding": ~skating,
              "version 1, clean": D["clean"], "version 1, not clean": ~D["clean"],
              "version 2, soft": soft, "version 2, not soft": ~soft, "blade met the puck": D["met"]}
    out = dict(groups={}, differences={})
    for n, m in groups.items():
        out["groups"][n] = r = dict(share=round(float(m.mean()), 4))
        r |= {h: rate([y[m]], game[m])[0] for h, y in kept.items()}
        r["next in control after 1 s"] = dict(zip(WHO, rate([D["next"][m] == i for i in range(3)], game[m])))
        r["sent away at 15 m/s"] = round(float(sent[m].mean()), 4)
        print(f"{n:24}{100 * m.mean():5.1f}% of touches.", " ".join(f"{h} {show(r[h])}" for h in AFTER))
    rival, every = D["before"][:, NAMES.index("rival_blade")], np.ones(len(game), bool)
    for n, flag, m in (("clean", D["clean"], every), ("quiet stick, on skates", quiet & skating, every),
                       ("soft", soft, every), ("soft, rival blade within 2 m", soft, rival < 2),
                       ("soft, rival blade farther", soft, rival >= 2),
                       ("soft, puck not sent away", soft, ~sent), ("soft, version 1 clean", soft, D["clean"])):
        out["differences"][n] = {h: versus(f"{n}, {h}", flag[m], y[m], game[m]) for h, y in kept.items()}
    return out


class Aim:
    """The same skating with the stick aimed this many seconds ahead of the puck. The shared default is 0.07."""
    def __init__(self, brain, seconds):
        self.brain, self.seconds = brain, seconds

    def step(self, view, memory):
        move = self.brain.step(view, memory)
        right, ahead = (view["puck." + side] + self.seconds * (view["puck." + v] - view[v])
                        for side, v in (("right", "vr"), ("ahead", "vf")))
        pitch, yaw = wrist(right, ahead, view["hand"])
        return replace(move, controls=move.controls | dict(pitch=pitch, yaw=yaw))


def bundled(brain):
    """Both versions on the 336 bundled training races, and the new one with other reaches. No brain means the people."""
    p, me, slide, old, who = [], [], [], [], []
    for clip in clips("train"):
        race = Race.load(clip)
        frames = [race.frames[t] for t in range(START, LAST + 1)]
        trial = run(race, brain) if brain else None
        path = trial.path if brain else [f.players[race.slot] for f in frames]
        old.append(trial.score if brain else score(race, path))
        p.append([f.puck for f in frames])
        me.append([m[:13] for m in path])
        slide.append([m.pivot > 0 for m in path])
        who.append(int(race.group[1:]))
    path = np.array(p), np.array(me), np.array(slide), np.array([s.blocked for s in old])
    a = arrival(*path)
    flags = dict(clean=a["clean"], met=a["met"], soft=a["soft"], clean_but_never_met=a["clean"] & ~a["met"],
                 **{f"soft at {r:.2f}": arrival(*path, r)["soft"] for r in REACHES})
    return dict(races=len(old), mean_gap_m=round(float(np.mean([s.gap for s in old])), 3),
                **{n: [int(v.sum()), *r] for (n, v), r in zip(flags.items(), rate(flags.values(), np.array(who)))})


def main(splits=("train", "dev"), folder=HERE):
    found = {s: gather(s) for s in splits}
    report = dict(rule=dict(reach_m=REACH, above_puck_m=HIGH, stick_mps=QUIET, ticks=3), facts=FACTS,
                  touches={}, meetings={}, arrivals={}, reach={}, same_start={}, bundled_races={})
    for s, (D, close) in found.items():
        report["touches"][s] = describe(D, s)
        report["meetings"][s] = {n: dict(times=int(a), next_tick=round(b / a, 4), within_three=round(c / a, 4))
                                 for n, (a, b, c) in zip(CLOSE, close)}
        for n, r in report["meetings"][s].items():
            print(f"{s} {n}: {r['times']} times, touched next tick {r['next_tick']:.3f}, in three {r['within_three']:.3f}")

    def full(split, name):
        """The same touches for both horizons."""
        D, _ = found[split]
        m = D[name] & (D["0.5 s"] >= 0) & (D["1 s"] >= 0)
        return {q: v[m] for q, v in D.items()}
    use = {s: full(s, "drill") for s in found}
    report["alone_and_together"] = rank(use["train"], use.get("dev"))
    report["cuts"] = cuts(use["train"])
    for s in found:
        for name in ("drill", "wide"):
            print(f"\n{s}, {name}")
            report["arrivals"][f"{s}, {name}"] = compare(full(s, name))
    D = use["train"]
    print("\nHow close must the blade come? train, 1 s")
    for r, soft in zip(REACHES, D["soft_at"].T):
        report["reach"][f"{r:.2f}"] = versus(f"soft, reach {r:.2f}", soft, D["1 s"] == 1, D["game"])
    for n in ("clean", "soft"):
        report["same_start"][n] = r = {h: same_start(D[n], D["takeover"], D[h] == 1, D["game"]) for h in AFTER}
        print(f"\n{n}, difference from the same start:", ", ".join(f"{h} {show(v)}" for h, v in r.items()))
    rush, edge = (compile_brain(files("phl_brains").joinpath("starters", f"{n}.brain.json").read_bytes())
                  for n in ("rush", "edge"))
    for n, brain in (("People", None), ("Rush", rush), ("Edge", edge), ("Rush, aiming 0.05 s ahead", Aim(rush, .05))):
        report["bundled_races"][n] = r = bundled(brain)
        print(f"{n}: mean gap {r['mean_gap_m']} m.",
              " ".join(f"{q} {r[q][0]} of {r['races']}, {show(r[q][1:])}." for q in list(r)[2:]))
    (folder / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
