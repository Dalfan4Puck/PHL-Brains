"""What is a pass across worth in people's games? 110 open games of five against five, G001 to G110.

    python -m research.pass_across.people local/pass-people.npz      needs NumPy and the replay packs 1 to 11 (python -m phl_brains data --pack N)

The first run reads the games and keeps three tables in that file, the next ones only count. What a shot and a goal is comes from
research/last_ten_metres/shots.py, so that both studies count the same. Rink axes: x is sideways and out is the distance from the goal
line, both as the attacker sees them.
"""
import json
import sys
from pathlib import Path

import numpy as np

HZ, GAMES = 30, 110
SHOT = "game hard on goal metres x out mate sx sout gx gout top since_shot keeper_x keeper_out had blade body".split()
OPEN = "game metres action reached goal_in lost_in".split()
STAND = "x out keeper_x keeper_out".split()
KEPT, SHOT_IT, PASSED, ELSEWHERE, LOST = range(5)


def aside(points, a, b):
    """Metres from each of these points to the straight way from a to b."""
    way = b - a
    part = np.clip((points - a) @ way / max(float(way @ way), 1e-6), 0, 1)
    return np.linalg.norm(a + part[:, None] * way - points, axis=1)


def turn(a, b):
    """Degrees between two places, seen from the middle of the net."""
    return np.degrees(np.arctan2(a[0], np.maximum(a[1], .1)) - np.arctan2(b[0], np.maximum(b[1], .1)))


def game(name):
    """Three lists of rows: shots, moments with an open mate, and places of a goalie who has a quiet puck in front of him."""
    from research.labels.run import contacts
    from research.last_ten_metres.shots import NET, found, gaps
    from research.replays import load
    from research.when_to_shoot.run import scorers
    g, number, shots, moments, stands = load(name), int(name[1:]), [], [], []
    won = scorers(g)
    for k, (first, last) in enumerate(zip(g.start, g.start[1:])):
        n, part = last - first, slice(first, last)
        if n < 10:
            continue
        on, gap = contacts(g.touch[part])[0], gaps(g.puck[part], g.body[part])
        p, b = g.puck[part].astype(float), g.body[part].astype(float)
        for side, keeper, team, foes in ((1, 9, range(4), range(5, 9)), (-1, 4, range(5, 9), range(4))):
            team, foes = list(team), list(foes)
            q = np.stack([p[:, 0] * side, NET - p[:, 2] * side], 1)
            v = np.stack([p[:, 3] * side, -p[:, 5] * side], 1)
            men = np.stack([b[:, :, 0] * side, NET - b[:, :, 1] * side], 2)
            tips = np.stack([b[:, :, 7] * side, NET - b[:, :, 9] * side], 2)
            sine = q[:, 0] / np.maximum(np.hypot(*q.T), .1)
            for t in range(30, n, 10):
                if 2 < q[t, 1] < 16 and np.ptp(sine[t - 30:t + 1]) < .12 and abs(v[t, 1]) < 9 and b[t, keeper, 2:4] @ b[t, keeper, 2:4] < 4:
                    stands.append((*q[t], *men[t, keeper]))
            fired = list(found(g.puck[part], g.body[part], g.touch[part], side, won[k], gap=gap))
            goal_in, lost_in = ((n - 1 - np.arange(n)) / HZ if won[k] == s else np.full(n, 99.) for s in (side, -side))
            earlier = []
            for s in fired:                                     # who had the puck before the shooter, and since when has he had it
                t, i = s["at"], s["actor"]
                if s["metres"] < 15:
                    others = on.copy()
                    others[:, i] = False
                    e = np.flatnonzero(others[:t + 1].any(1))
                    e = int(e[-1]) if len(e) else -1
                    mine = np.flatnonzero(on[e + 1:t + 6, i])
                    got = min(t, int(mine[0]) + e + 1) if len(mine) else t
                    giver = int(np.flatnonzero(others[e])[-1]) if e >= 0 else -1
                    before = [u for u in earlier if u < e + 3]
                    shots.append((number, s["hard"], s["on"], s["goal"], s["metres"], *q[t], giver in team, *q[max(e, 0)], *q[got], p[max(e, 0):got + 1, 1].max(),
                                  (got - before[-1]) / HZ if before else 99, *men[t, keeper], (t - got) / HZ, gap[t, foes].min(), np.linalg.norm(men[t, foes] - q[t], axis=1).min()))
                earlier.append(t)
            owner, now = np.full(n, -1), -1
            for t in range(n):
                if on[t].any():
                    now = now if on[t].sum() > 1 and now >= 0 and on[t, now] else int(on[t].argmax())
                owner[t] = now
            seen = (-1, -99)
            for t in range(6, n - 3, 3):                        # a mate stands open on the other side: what does the carrier do in the next second?
                i = owner[t]
                if i not in team or np.hypot(*q[t]) >= 15 or q[t, 1] <= .5 or p[t, 1] >= .6 or gap[t, i] >= 1.1 or not on[t - 6:t + 1, i].any():
                    continue
                best = None
                for j in team:
                    c, far = men[t, j], np.linalg.norm(men[t, j] - q[t])
                    angle = abs(turn(c, q[t]))
                    if j == i or np.hypot(*c) > 11 or c[1] < 1 or not 3 < far < 14 or angle < (40 if c[0] * q[t, 0] > 0 else 25):
                        continue
                    lane = min(aside(men[t, foes], q[t], c).min(), aside(tips[t, foes], q[t], c).min())
                    if np.linalg.norm(men[t, foes] - c, axis=1).min() > 1.5 and lane > 1 and aside(men[t, [keeper]], q[t], c)[0] > 1.3 and (best is None or np.hypot(*c) < best[1]):
                        best = j, np.hypot(*c)
                if best is None:
                    continue
                if seen[0] != i or t - seen[1] > 15:
                    j, action, reached = best[0], KEPT, False
                    shot = [s["at"] for s in fired if s["actor"] == i and t - 2 <= s["at"] <= t + HZ and (s["hard"] or s["goal"])]
                    away = next((u for u in range(t, min(t + HZ + 1, n)) if on[u].any() and not on[u, i]), None)
                    if shot and (away is None or shot[0] <= away + 1):
                        action = SHOT_IT
                    elif away is not None:
                        mine = np.flatnonzero(on[t - 3:away, i])
                        left = int(mine[-1]) + t - 3 if len(mine) else t
                        u, c, to = v[min(left + 2, n - 1)], men[left, j] - q[left], int(np.flatnonzero(on[away])[0])
                        toward = abs(np.degrees(np.arctan2(u[0] * c[1] - u[1] * c[0], u @ c))) < 25
                        action, reached = PASSED if np.hypot(*u) > 5 and (to == j or toward) else ELSEWHERE if to in team else LOST, to == j
                    moments.append((number, np.hypot(*q[t]), action, reached, goal_in[t], lost_in[t]))
                seen = i, t
    return shots, moments, stands


def beside(x, out, gx, gout):
    """How far the goalie stands to the right of the straight way from the puck to the middle of the net."""
    return (gx * out - gout * x) / np.maximum(np.hypot(x, out), .1)


def bends(x, out):
    sine, r = x / np.maximum(np.hypot(x, out), .1), np.hypot(x, out) / 10
    return np.stack([sine, sine * abs(sine), sine * r, sine * abs(sine) * r], -1)


def logistic(x, y):
    w = np.zeros(x.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-x @ w))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + 1e-3 * np.eye(len(w)), x.T @ (p - y) + 1e-3 * w)
        w -= step
        if abs(step).max() < 1e-7:
            break
    return w


def count(d, draws=4000):
    """All numbers of the page about people. Intervals are 95% and come from drawing whole games."""
    s, o = ({n: d[name][:, i].astype(float) for i, n in enumerate(names)} for name, names in (("shots", SHOT), ("moments", OPEN)))
    rng = np.random.default_rng(1)
    pick = rng.multinomial(GAMES, np.full(GAMES, 1 / GAMES), draws)

    def share(table, rows, hit):
        a, n = (np.bincount(table["game"][rows].astype(int), w, GAMES + 1)[1:] for w in (hit[rows] * 1., np.ones(rows.sum())))
        return [float(hit[rows].mean()), *np.quantile((pick @ a) / np.maximum(pick @ n, 1), (.025, .975)).tolist()]

    usual = np.linalg.lstsq(bends(*d["stands"][:, :2].T), beside(*d["stands"].T), rcond=None)[0]
    off = abs(beside(s["x"], s["out"], s["keeper_x"], s["keeper_out"]) - bends(s["x"], s["out"]) @ usual)
    quick, mate, hard = s["had"] < 1, s["mate"] > 0, s["hard"] > 0
    rebound = quick & (s["since_shot"] < 2)
    side = np.sign(s["sx"]) != np.sign(s["gx"])
    across = quick & mate & ~rebound & side & (abs(turn((s["gx"], s["gout"]), (s["sx"], s["sout"]))) > 25) & (s["sout"] < 20) & (s["top"] < .6)
    kinds = {"carried a second or more": ~quick, "pass across": across, "another pass": quick & mate & ~rebound & ~across, "rebound": rebound, "loose or won puck": quick & ~mate & ~rebound}
    out = dict(games=GAMES, shots=int(hard.sum()), before={})
    for name, k in kinds.items():
        k = k & hard
        out["before"][name] = dict(shots=int(k.sum()), goals=int(s["goal"][k].sum()), goal=share(s, k, s["goal"]), on_net=share(s, k, s["on"]), goal_on_net=share(s, k & (s["on"] > 0), s["goal"]),
                                   metres=float(np.median(s["metres"][k])), goalie_off=float(np.median(off[k])), had_it_under_a_tenth=float((s["had"][k] < .1).mean()))
    a = np.radians(abs(np.degrees(np.arctan2(s["x"], np.maximum(s["out"], .05)))))
    place = np.stack([np.ones(len(a)), np.log(np.maximum(s["metres"], .5)), s["metres"] / 10, a, a * a, np.minimum(s["blade"], 6) / 3, np.minimum(s["body"], 8) / 4], 1)
    kind = np.stack([kinds[k] for k in list(kinds)[1:]], 1) * 1.
    out["same_place"] = {}
    for name, rows, y in (("goal", hard, s["goal"]), ("on_net", hard, s["on"]), ("goal_on_net", hard & (s["on"] > 0), s["goal"])):
        rows = rows & (s["metres"] > 1)
        x, y, number = np.column_stack([place, kind])[rows], y[rows], s["game"][rows].astype(int)
        like = x[kinds["carried a second or more"][rows]].copy()

        def both(w):
            """From the places of the shots after a carry: after a carry, and after a pass across."""
            q = like.copy()
            q[:, place.shape[1]:] = 0
            plain = (1 / (1 + np.exp(-q @ w))).mean()
            q[:, place.shape[1]] = 1
            return plain, (1 / (1 + np.exp(-q @ w))).mean()
        more = []
        for _ in range(draws // 10):
            c = np.bincount(rng.integers(1, GAMES + 1, GAMES), minlength=GAMES + 1)
            again = np.repeat(np.arange(len(number)), c[number])
            more.append(np.subtract(*both(logistic(x[again], y[again]))[::-1]))
        plain, after = both(logistic(x, y))
        out["same_place"][name] = dict(after_a_carry=float(plain), after_a_pass_across=float(after), more=[float(after - plain), *np.quantile(more, (.025, .975)).tolist()])
    close = hard & (s["on"] > 0) & (s["metres"] < 10)
    out["goalie_off"] = [dict(metres=[low, high], shots=int((close & (off >= low) & (off < high)).sum()), went_in=float(s["goal"][close & (off >= low) & (off < high)].mean()))
                         for low, high in ((0, .25), (.25, .5), (.5, .8), (.8, 1.2), (1.2, 2.))]
    out["open_mate"] = dict(moments=len(o["game"]))
    for name, action in (("shot", SHOT_IT), ("passed to him", PASSED), ("kept it a second", KEPT), ("lost it", LOST)):
        k = o["action"] == action
        out["open_mate"][name] = dict(times=int(k.sum()), goal_in_3_s=share(o, k, o["goal_in"] <= 3))
        if action == PASSED:
            out["open_mate"][name]["reached_him"] = float(o["reached"][k].mean())
    return out


def main():
    path = Path(sys.argv[1])
    if not path.exists():
        parts = [game(f"G{i:03d}") for i in range(1, GAMES + 1)]
        tables = {name: np.array([row for p in parts for row in p[i]], "f4") for i, name in enumerate(("shots", "moments", "stands"))}
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            np.savez_compressed(f, **tables)
    with np.load(path, allow_pickle=False) as z:
        out = count({k: z[k] for k in z.files})
    file = Path(__file__).with_name("results.json")
    file.write_text(json.dumps({**json.loads(file.read_text() if file.exists() else "{}"), "people": out}, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
