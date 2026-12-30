"""Does he see the others? One test for any player, and the door to a run in the real game.

    python -m research.weak_spots.notice brain.npz             # a brain of research/brain. Half a minute on one processor
    python -m research.weak_spots.notice brain.npz --out n.json
    python -m research.weak_spots.notice --smoke               # a brain that has learned nothing. It must not pass
    python -m research.weak_spots.notice --house               # the yardstick again: the house player's answers, about ten minutes

    from research.weak_spots import notice
    ok, line, table = notice.check(brain)                      # a Brain, a path, or a function that makes a fresh line with reset() and step()

He sits in a film of one second out of a real shift, 30 decisions long, and orders what he likes. Then the same second again with the same
dice, but with other people on the ice: from the first picture on. He himself and the puck are where they were. In how many of the last ten
decisions does he order something else? A player who does not look at the others gives the same orders every time.

In half of the moments the puck is on his stick, in the other half it is loose or theirs and within 10 m of him.
This test shows that he sees them, not that he does the right thing. That is what starts.py and the exam are for.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from phl_brains.ctu.geometry import NET

HERE = Path(__file__).resolve().parent
FILM, LAG, LAST = 30, 3, 10                     # decisions in a film, how late he sees the others, how many of the last ones count
DICE = 2                                        # a player with dice plays every film so often
TURN = 10.                                      # degrees. The stick is aimed somewhere else
CASES = {
    "rivals gone": "no rival skater on the ice",
    "one rival left": "only the nearest rival is there",
    "rivals on the other side": "every rival as in a mirror: from his left to his right",
    "a rival in his way": "the nearest rival stands 2.5 m in front of him, on the way to the net (with the puck) or to the puck (without)",
    "mates gone": "no mate on the ice",
    "no goalie": "their net is empty",
}
CONTROL, PUCK = "10 cm", "puck"                 # everybody else 10 cm aside: must not matter. The puck one metre aside: must matter to everybody
ALL = (*CASES, CONTROL, PUCK)
NAMES = {"rivals gone": "All rivals gone", "one rival left": "One rival left", "rivals on the other side": "Rivals on his other side", "a rival in his way": "A rival right in his way",
         "mates gone": "All mates gone", "no goalie": "Their net empty", CONTROL: "Everybody 10 cm aside", PUCK: "The puck one metre aside"}
DOOR = "rivals gone", "rivals on the other side", "a rival in his way"      # these three decide


# ---- other people on the ice. A film is a dict: puck K,6  body K,10,13  flag K,10,7  hand 10  roles 10, and the slot of the man we ask

def _move(body, i, step):
    body[:, i, 0:2] += step
    body[:, i, 7] += step[..., 0]
    body[:, i, 9] += step[..., 1]


def _inside(body, i):
    """Back onto the ice, body and stick together"""
    p = body[:, i, 0:2]
    _move(body, i, np.clip(p, (-21.5, -44.7), (21.5, 44.7)) - p)


def change(film, slot, case, rng=None):
    """The same second with other people. Returns a new film, or None if there is nothing to change"""
    f = {k: np.array(v, copy=True) for k, v in film.items()}
    body, roles, side = f["body"], f["roles"], slot // 5
    rivals = [i for i in range(5 - side * 5, 9 - side * 5) if roles[i]]
    mates = [i for i in range(side * 5, side * 5 + 4) if roles[i] and i != slot]
    me, ahead = body[:, slot, 0:2].copy(), body[-1, slot, 4:6] / max(np.linalg.norm(body[-1, slot, 4:6]), 1e-6)
    near = min(rivals, key=lambda i: np.linalg.norm(body[-1, i, 0:2] - me[-1])) if rivals else None

    def away(who):
        for i in who:
            roles[i], body[:, i], f["flag"][:, i], f["hand"][i] = 0, 0, 0, 0
    if case == PUCK:
        f["puck"][:, [0, 2]] += np.array([ahead[1], -ahead[0]])
    elif case == CONTROL:
        for i in rivals + mates:
            a = rng.uniform(0, 2 * np.pi)
            _move(body, i, .1 * np.array([np.cos(a), np.sin(a)]))
    elif case == "mates gone":
        if not mates:
            return None
        away(mates)
    elif case == "no goalie":
        if not roles[9 - side * 5]:
            return None
        away([9 - side * 5])
    elif not rivals or case == "one rival left" and len(rivals) < 2:
        return None
    elif case == "rivals gone":
        away(rivals)
    elif case == "one rival left":
        away([i for i in rivals if i != near])
    elif case == "rivals on the other side":        # the line through him, the way he looks in the last picture
        flip = lambda v: 2 * (v @ ahead)[..., None] * ahead - v
        for i in rivals:
            body[:, i, 0:2] = me[-1] + flip(body[:, i, 0:2] - me[-1])
            body[:, i, [7, 9]] = me[-1] + flip(body[:, i, [7, 9]] - me[-1])
            for c in ([2, 3], [4, 5], [10, 12]):
                body[:, i, c] = flip(body[:, i, c])
            f["hand"][i] *= -1
            _inside(body, i)
    elif case == "a rival in his way":
        gap = np.linalg.norm(f["puck"][-1, [0, 2]] - me[-1])
        there = np.array([0, NET * (1 - 2 * side)]) if gap < 2.5 else f["puck"][-1, [0, 2]]
        way = (there - me[-1]) / max(np.linalg.norm(there - me[-1]), 1e-6)
        body[:, near, 0:2], body[:, near, 2:4], body[:, near, 4:6] = me + 2.5 * way, body[:, slot, 2:4], -way
        body[:, near, 7], body[:, near, 8], body[:, near, 9] = me[:, 0] + .9 * way[0], .03, me[:, 1] + .9 * way[1]
        body[:, near, 10:13] = np.stack([body[:, slot, 2], 0 * me[:, 0], body[:, slot, 3]], -1)
        f["flag"][:, near] = 0
        _inside(body, near)
    else:
        raise ValueError(f"No case {case}")
    return f


# ---- the films. They lie in moments.npz, in whole numbers of 16 bits, each picture as the difference to the one before

def store(films, path=HERE / "moments.npz"):
    from research.brain.corpus import BODY, PUCK as UNIT, pack, whole
    less = lambda a: np.concatenate([a[:, :1], np.diff(a, axis=1)], 1)
    stack = lambda k: np.stack([f[k] for f in films])
    out = dict(puck=less(whole(stack("puck"), UNIT)), body=less(whole(stack("body"), BODY)), keys=less(pack(stack("flag"))),
               hand=stack("hand").astype("i1"), roles=stack("roles").astype("i1"))
    for k in ("slot", "has", "film", "second"):
        out[k] = np.array([f[k] for f in films])
    with Path(path).open("wb") as file:
        np.savez_compressed(file, **out)


def films(path=HERE / "moments.npz"):
    from research.brain.corpus import BODY, PUCK as UNIT
    with np.load(path, allow_pickle=False) as z:
        z = dict(z)
    full = lambda a: np.cumsum(a, axis=1, dtype="i2")
    puck, body, k = full(z["puck"]) * UNIT, full(z["body"]) * BODY, full(z["keys"])
    flag = np.stack([k & 1, k >> 1 & 1, k >> 2 & 1, k >> 3 & 1, (k >> 4 & 3) - 1, (k >> 6 & 3) - 1, (k >> 8 & 15) - 4], -1).astype("f4")      # as in corpus.unpack
    return [dict(puck=puck[j].astype("f4"), body=body[j].astype("f4"), flag=flag[j], hand=z["hand"][j].astype("f4"), roles=z["roles"][j].astype("i8"),
                 slot=int(z["slot"][j]), has=bool(z["has"][j]), film=str(z["film"][j]), second=float(z["second"][j])) for j in range(len(z["slot"]))]


STATE = "puck", "body", "flag", "hand", "roles"


def only(f):
    return {k: f[k] for k in STATE}


def pick(data=Path("local"), fetch=False, each=4, seed=19):
    """each films with the puck on his stick and each without, for every line-up seen from his side. By lot, one from a shift"""
    from collections import defaultdict
    from research.weak_spots.habits import lineup
    from research.weak_spots.starts import View, sources
    pool, rng = defaultdict(list), np.random.default_rng(seed)
    for _, name, s, side, _ in sources(data, fetch, ("stock", "link")):
        v, found = View(s, side), defaultdict(list)
        up = np.asarray(s.flag)[..., 3] < .5
        for i in v.ours:
            rival = np.linalg.norm(v.x[:, v.theirs] - v.x[:, [i]], axis=-1).min(1) < 10
            for k in range(34 + FILM, v.n):
                six = slice(k - 5, k + 1)
                if not rival[k] or not up[k - FILM:k + 1, i].all():
                    continue
                if (v.own[six] == i).all():
                    found[True].append((k, i))
                elif (v.own[six] != i).all() and v.gap[k, i] < 10:
                    found[False].append((k, i))
        for has, rows in found.items():
            k, i = rows[rng.integers(len(rows))]
            w = slice(k - FILM - LAG + 1, k + 1)
            pool[lineup(s, side), has].append(dict(puck=s.puck[w], body=s.body[w], flag=s.flag[w], hand=np.asarray(s.hand), roles=np.asarray(s.roles),
                                                   slot=i, has=has, film=name, second=round(k / 30, 2)))
    out = []
    for key in sorted(pool):
        out += [pool[key][j] for j in rng.permutation(len(pool[key]))[:each]]
    return out


# ---- the players. All answer in the same way: N films of FILM decisions, the eight controls of the man we ask: dice, N, FILM, 8

def seen(some):
    """What his line sees in every film, FILM decisions long: N, FILM, 4, 152, and their roles N, 4"""
    import torch
    from research.brain import see
    a = {k: torch.from_numpy(np.stack([f[k] for f in some])).float() for k in ("puck", "body", "flag")}
    n, late, now = len(some), slice(0, FILM), slice(LAG, LAG + FILM)
    wide = lambda k: torch.from_numpy(np.stack([f[k] for f in some])).float()[:, None].expand(n, FILM, 10).flatten(0, 1)
    t = (torch.arange(FILM) / 30).repeat(n)
    obs = see.look(a["puck"][:, now].flatten(0, 1), a["body"][:, now].flatten(0, 1), a["flag"][:, now].flatten(0, 1), wide("hand"), wide("roles").long(),
                   a["body"][:, late].flatten(0, 1), a["flag"][:, late].flatten(0, 1), 10 + t, 20 - t).view(n, FILM, 2, 4, -1)
    side = torch.tensor([f["slot"] // 5 for f in some])
    roles = torch.from_numpy(np.stack([f["roles"][s * 5:s * 5 + 4] for f, s in zip(some, side.tolist())]))
    return obs[torch.arange(n), :, side], roles


def of_brain(brain, **how):
    """All films at once. The same dice for the same film"""
    import torch

    def answers(some):
        dev = next(brain.parameters()).device
        obs, roles = (a.to(dev) for a in seen(some))
        dice, n = torch.Generator(dev).manual_seed(1), len(some)
        memory, r, out = brain.start(DICE * n, dev), roles.repeat(DICE, 1), []
        with torch.inference_mode():
            for t in range(FILM):
                c, _, _, _, memory = brain.act(obs[:, t].repeat(DICE, 1, 1), r, memory, generator=dice, **how)
                out.append(c.view(DICE, n, 4, 8).float().cpu())
        seat = torch.tensor([f["slot"] % 5 for f in some])
        return torch.stack(out, 2)[:, torch.arange(n), :, seat].permute(1, 0, 2, 3).numpy()
    return answers


def of_line(make):
    """Any object with reset() and step(obs 4,152, roles 4). make() gives a fresh one, with the same dice every time"""
    def answers(some):
        obs, roles = (a.numpy() for a in seen(some))
        out = np.zeros((1, len(some), FILM, 8))
        for j, f in enumerate(some):
            line = make()
            line.reset()
            for t in range(FILM):
                out[0, j, t] = line.step(obs[j, t], roles[j].astype("i4"))[f["slot"] % 5]
        return out
    return answers


def of_house(first=14):
    """The house player of the game, research/brain/house.py. He knows no dice. He gets the first pictures as his past and orders from there on"""
    from research.brain.house import House
    house = House(1)

    def answers(some):
        out = np.zeros((1, len(some), FILM, 8))
        for j, f in enumerate(some):
            a = {k: f[k].astype(float) for k in ("puck", "body", "flag")}
            row = house.begin(0, *(a[k][:LAG + first + 1] for k in ("puck", "body", "flag")), f["hand"], f["roles"])
            for t in range(first, FILM):
                out[0, j, t] = row[f["slot"]]
                if t + 1 < FILM:
                    row = house.step(0, *(a[k][LAG + 1 + t] for k in ("puck", "body", "flag")))
        return out
    return answers


# ---- the test

def other(a, b):
    """The share of the last decisions with other keys, and with the stick aimed more than TURN degrees elsewhere. One number for each film"""
    a, b = a[:, :, -LAST:], b[:, :, -LAST:]
    return (a[..., :5] != b[..., :5]).any(-1).mean((0, 2)), (np.abs(a[..., 6:8] - b[..., 6:8]).max(-1) > TURN).mean((0, 2))


def measure(answers, some=None, cases=ALL):
    """{case: {"with the puck" or "without": [other keys, stick elsewhere, films]}}, shares from 0 to 1"""
    some = some or films()
    base, out = answers(some), {}
    for case in cases:
        new = [change(only(f), f["slot"], case, np.random.default_rng(j)) for j, f in enumerate(some)]
        there = [j for j, n in enumerate(new) if n is not None]
        # every film goes in, also an unchanged one, so that each gets the dice that it had before
        keys, stick = (x[there] for x in other(base, answers([(n or f) | dict(slot=f["slot"]) for n, f in zip(new, some)])))
        has = np.array([some[j]["has"] for j in there])
        out[case] = {name: [round(float(x), 3) for x in (keys[m].mean(), stick[m].mean())] + [int(m.sum())]
                     for name, m in (("with the puck", has), ("without", ~has)) if m.any()}
    return out


def verdict(table, house=None):
    """(passed or not, one line for the run desk)"""
    house = house or json.loads((HERE / "results.json").read_text(encoding="utf-8"))["notice"]["house player"]
    told, ok = [], True
    for name in ("with the puck", "without"):
        mean = lambda t, cases: float(np.mean([t[c][name][0] for c in cases]))
        he, best, still = mean(table, DOOR), mean(house, DOOR), table[CONTROL][name][0]
        ok &= he >= best / 4 and he >= 2 * still
        told.append(f"{name} {he:.0%} (house player {best:.0%}, nobody really moved {still:.0%})")
    return ok, f"SUMMARY sees the others: {'PASSED' if ok else 'NOT PASSED'}. Other rivals, other keys: " + ", ".join(told)


def check(player, some=None, **how):
    """player: a Brain, a path to brain.npz, or a function that makes a fresh line. Returns passed, the line and the table"""
    from research.brain import net
    if isinstance(player, (str, Path)):
        player = net.load(player)
    table = measure(of_brain(player, **how) if isinstance(player, net.Brain) else of_line(player), some)
    return (*verdict(table), table)


def line(brain):
    """The one line for a loop that learns: does this brain see the others by now? It costs a few seconds on a card, and nothing breaks if it fails"""
    was = brain.training
    try:
        return check(brain.eval())[1]
    except Exception as error:
        return f"SUMMARY sees the others: no answer, {type(error).__name__} {error}"
    finally:
        brain.train(was)


def show(tables):
    names = list(tables)
    print("Other keys / stick elsewhere, share of the last ten decisions\n" + f"{'':42s}" + "".join(f"{n[:17]:>18s}" for n in names))
    for group in ("with the puck", "without"):
        for case in ALL:
            cells = [tables[n].get(case, {}).get(group) for n in names]
            print(f"{group:15s}{case:27s}" + "".join(f"{f'{c[0]:.0%} / {c[1]:.0%}' if c else '':>18s}" for c in cells))


def main():
    p = ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("brain", nargs="?", help="brain.npz")
    p.add_argument("--smoke", action="store_true", help="a brain that has learned nothing")
    p.add_argument("--house", action="store_true", help="the yardstick again. Needs the house weights: python -m phl_brains match setup")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    import torch
    torch.set_num_threads(1)
    if a.house:
        table = measure(of_house())
        show({"house player": table})
    else:
        from research.brain.player import Player
        ok, line, table = check(a.brain or Player().brain)
        house = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["notice"]["house player"]
        show({"he": table, "house player": house})
        print(line)
    if a.out:
        a.out.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
