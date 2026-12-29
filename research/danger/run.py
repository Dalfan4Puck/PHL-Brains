"""Can danger judge a match on fewer shifts than goals need?

Needs numpy and packs 1-13. Takes about four minutes once research/replays.py has cached the games.
Run python -m research.danger.run from the repository root.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import gzip
import json
import math

import numpy as np

from phl_brains.ctu.tracking import track
from phl_brains.evidence import T95, cluster_interval
from research.replays import games, load
from . import danger as film

HERE = Path(__file__).resolve().parent
MATCH = HERE.parents[1] / "progress" / "runs" / "s5-dev.json.gz"
HZ, NET, HALF = film.HZ, film.NET, film.HALF
AHEAD, SHIFT = film.AHEAD * HZ, 30 * HZ
BLUE_LINE, FOLDS = 14, 6
LIFT = 0.2                                  # a 60/40 split: a fifth more for us, a fifth less for them
NEED = 2 * (1.959964 + 0.841621) ** 2       # 80% power, two-sided 5%, two brains
SKATERS = [0, 1, 2, 3, 5, 6, 7, 8]
TURNED = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]     # the ten players as the other team lists them
COUNTS = {"Time in control": "possession", "Retained handles": "kept", "Hard shot attempts": "attempts",
          "Shots on frame": "targets", "Completed passes": "passes"}


def scorers(g):
    """1, -1 or 0 for each stretch of play. The replays have no goal event, so find pucks entering a net."""
    x, y, z, vx, _, vz = g.puck[g.start[1:] - 1].T.astype(float)
    side = np.where(z > 0, 1, -1)
    t = np.clip((40.26 - abs(z)) / np.maximum(vz * side, 0.01), 0, 1 / HZ)
    into = (abs(z) > 39) & (abs(z) < 42) & (abs(z) + np.maximum(vz * side, 0) / 15 >= 39.9)
    return np.where(g.last & into & (abs(x + vx * t) < 1.85) & (y < 1.75), side, 0)


def features(p, b, t, v, w):
    """The seven numbers of danger.py for the team that attacks +z, for all ticks at once."""
    x, away = p[:, 0], NET - p[:, 2]
    far = np.hypot(x, away)
    view = np.where(away > 0, np.arctan2(HALF - x, away) + np.arctan2(HALF + x, away), 0)
    pace = (away * v[:, 1] - x * v[:, 0]) / np.maximum(far, 0.3)
    gap = np.hypot(t[..., 0] - x[:, None], t[..., 1] - p[:, 2:])
    dx, dz = -b[..., 0], NET - b[..., 1]
    deep = np.hypot(dx, dz)
    flow = ((dx * w[..., 0] + dz * w[..., 1]) / np.maximum(deep, 0.3))[:, SKATERS].mean(1)
    return np.stack([np.log(np.maximum(view, 0.02)), np.maximum(far - 20, 0), np.clip(pace, -10, 10),
                     np.log(gap[:, :4].min(1) + 0.5), np.log(gap[:, 5:9].min(1) + 0.5),
                     (deep[:, 5:9] < far[:, None]).sum(1), np.clip(flow, -10, 10)], 1)


def both(p, b, t, v=None, w=None):
    """Features of both teams from puck, bodies and blades. A film has no speeds, so take steps."""
    if v is None:
        v, w = (np.diff(a, axis=0, prepend=a[:1]) * HZ for a in (p[:, [0, 2]], b))
    return np.stack([features(p, b, t, v, w),
                     features(p * [-1, 1, -1], -b[:, TURNED], -t[:, TURNED], -v, -w[:, TURNED])], 1).astype("f4")


def positions(g, rounded=True):
    parts = [a.astype(float) for a in (g.puck[:, :3], g.body[:, :, :2], g.body[:, :, [7, 9]])]
    return [np.rint(a * 100) / 100 for a in parts] if rounded else parts


def pieces(g):
    """Cut each unbroken stretch into 30 s pieces. The last one can be shorter."""
    return np.concatenate([np.arange(a, z, SHIFT) for a, z in zip(g.start, g.start[1:])])


def read(number, name):
    """One game as a film would show it, with tracker counts for each piece and every hard shot."""
    g = load(name)
    goal, cuts, tick = scorers(g), pieces(g), np.arange(len(g.puck))
    stretch, ends = np.repeat(np.arange(len(goal)), np.diff(g.start)), np.append(cuts[1:], len(tick))
    left = g.start[1:][stretch] - 1 - tick
    seen = np.zeros((len(tick), 10, 20), "f4")
    seen[:, :, :13], seen[:, :, 19] = g.body, g.flag[:, :, 3]
    counts, shots = [], []
    for j, (a, z) in enumerate(zip(cuts, ends)):
        t = track(g.puck[a:z], seen[a:z], [1, 1, 2, 2, 3] * 2, details=True)
        counts.append([[sum(r[key] for r in t["skaters"][k:k + 4]) for k in (0, 5)] for key in COUNTS.values()])
        shots += [(j, e["actor"] // 5, a + e["frame"]) for e in t["events"] if e["kind"] == "shot"]
    p, b, t = positions(g)
    piece, team, at = np.array(shots).T
    side = 1 - 2 * team
    x, away = side * p[at, 0], NET - side * p[at, 2]
    code = 1000 * number
    return dict(
        x=both(p, b, t), left=left, goal=goal[stretch], first=tick == g.start[stretch],
        zone=np.where(abs(p[:, 2]) > BLUE_LINE, np.sign(p[:, 2]), 0).astype(int),
        tick_game=np.full(len(tick), number), piece=code + np.searchsorted(cuts, tick, "right") - 1,
        game=np.full(len(cuts), number), stretch=code + stretch[cuts], length=ends - cuts, counts=np.array(counts),
        scored=np.where(np.isin(ends, g.start), goal[stretch[cuts]], 0), build=np.array([g.build]),
        shot=np.column_stack([code + piece, team, np.log(np.arctan2(HALF - x, away) + np.arctan2(HALF + x, away)),
                              np.hypot(x, away), (goal[stretch[at]] == side) & (left[at] < AHEAD)]))


def season(split):
    """All games of a split as one table of ticks, one of 30 s pieces and one of shots."""
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(read, *zip(*enumerate(games(split)))))
    s = SimpleNamespace(games=len(rows), **{k: np.concatenate([r[k] for r in rows]) for k in rows[0]})
    codes = np.unique(s.piece)
    s.piece, s.shot[:, 0] = np.searchsorted(codes, s.piece), np.searchsorted(codes, s.shot[:, 0])
    codes, s.stretch = np.unique(s.stretch, return_inverse=True)
    s.stretch_game = codes // 1000
    s.shift = (s.length == SHIFT) | (s.scored != 0)     # what a match calls a shift: 30 s, or less with a goal
    return s


def fit(x, y):
    """Logistic regression with Newton steps."""
    x = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(x.shape[1])
    w[0] = math.log(y.mean() / (1 - y.mean()))

    def cost(w):
        return np.logaddexp(0, x @ w).sum() - y @ (x @ w)

    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ w))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x, x.T @ (y - p))
        while cost(w + step) > cost(w) + 1e-6:
            step /= 2
        w = w + step
        if abs(step).max() < 1e-9:
            return w
    raise ValueError("The fit did not settle.")


def chance(x, w):
    return 1 / (1 + np.exp(np.minimum(-(x @ np.asarray(w[1:], "f4")) - np.float32(w[0]), 50)))


def target(s, ahead):
    """Does each team score within this time? We cannot say when a whistle comes first."""
    y = np.stack([s.goal == 1, s.goal == -1], 1) & (s.left < ahead)[:, None]
    return y, ((s.left >= ahead) | (s.goal != 0)) & ~s.first


def held_out(s, x, ahead=AHEAD):
    """Forecast each game from the other games. Also the average rate there, and each tick's share of danger."""
    y, known = target(s, ahead)
    use = known & (np.arange(len(known)) % 5 == 0)
    p, rate, danger = np.zeros(y.shape), np.zeros((len(y), 1)), np.zeros(y.shape)
    for f in range(FOLDS):
        out = s.tick_game % FOLDS == f
        q = chance(x, fit(x[use & ~out].reshape(-1, x.shape[2]), y[use & ~out].ravel())) * ~s.first[:, None]
        p[out], rate[out] = q[out], y[known & ~out].mean()
        danger[out] = q[out] * (np.count_nonzero(s.scored[s.game % FOLDS != f]) / q[~out].sum(dtype=float))
    return p, rate, danger


def shots_only(s):
    """The chance of a goal from each hard attempt, by distance and angle, added up by piece."""
    (piece, team), x, hit = s.shot[:, :2].T.astype(int), s.shot[:, 2:4], s.shot[:, 4]
    m = np.zeros((len(s.length), 2))
    for f in range(FOLDS):
        out = s.game[piece] % FOLDS == f
        p = chance(x, fit(x[~out], hit[~out]))
        goals = np.count_nonzero(s.scored[s.game % FOLDS != f])
        np.add.at(m, (piece[out], team[out]), p[out] * goals / p[~out].sum())
    return m


def by_piece(s, ticks):
    return np.stack([np.bincount(s.piece, ticks[:, k], len(s.length)) for k in (0, 1)], 1)


def span(value, n):
    """A number and its 95% interval from drawing whole games again 4,000 times."""
    draws = np.random.default_rng(0).integers(0, n, (4000, n))
    return [float(v) for v in (value(np.arange(n)), *np.quantile(value(draws), [0.025, 0.975]))]


def ratio(a, b, scale=1.0):
    return span(lambda i: scale * a[i].sum(-1) / b[i].sum(-1), len(a))


def error(s, p, y, known):
    """Log loss of a forecast, added up by game."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.bincount(s.tick_game, np.where(y, -np.log(p), -np.log1p(-p)).sum(1) * known, s.games)


def calibration(s, p, y, known, danger):
    """What danger said, what happened, and how much of all danger such moments hold."""
    rows = []
    for low, high in ((0, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 1)):
        here = (p >= low) & (p < high)
        said, was, n = (np.bincount(s.tick_game, (v * here).sum(1) * known, s.games) for v in (p, y, 1))
        rows.append(dict(said=said.sum() / n.sum(), happened=ratio(was, n), holds=danger[here].sum() / danger.sum()))
    return rows


def shifts_needed(s, m):
    """Shifts for each brain to show a 60/40 split. Steady play, then with one team on top for a whole game."""
    game, m = s.game[s.shift], m[s.shift]
    gap = m[:, 0] - m[:, 1]
    n, square, total, margin = (np.bincount(game, w, s.games) for w in (None, gap ** 2, m.sum(1), gap))

    def shifts(i, noise):
        return NEED * noise / (LIFT * total[i].sum(-1) / n[i].sum(-1)) ** 2
    return dict(steady=lambda i: shifts(i, square[i].sum(-1) / n[i].sum(-1)),
                game_like=lambda i: shifts(i, (margin[i] ** 2 / n[i]).mean(-1)))


def lead(s, m):
    return np.bincount(s.game, m[:, 0] - m[:, 1], s.games)


def worth(s, m, goals):
    """How many goals of lead came with a lead worth one goal, with the measure scaled to add up to all goals?"""
    said, got = lead(s, m) * goals.sum() / m.sum(), lead(s, goals)
    return ratio(said * got, said * said)


def on_top(s, m, goals, least=0.6):
    """The games where one team held most of the danger. What share of the goals did that team score?"""
    said, got = (np.stack([np.bincount(s.game, v[:, k], s.games) for k in (0, 1)], 1) for v in (m, goals))
    share = said.max(1) / said.sum(1)
    here = share >= least
    ours = got[np.arange(s.games), said.argmax(1)][here]
    return dict(games=int(here.sum()), danger_share=share[here].mean(), goals_for=int(ours.sum()),
                goals=int(got[here].sum()), goal_share=ratio(ours, got[here].sum(1)))


def same_teams(s, m):
    """Is one team on top in stretch after stretch? As a share of the noise, and as points away from 50/50."""
    gap, length = np.bincount(s.stretch, m[:, 0] - m[:, 1]), np.bincount(s.stretch, s.length) / SHIFT
    pairs, time = (np.bincount(s.stretch_game, v, s.games) ** 2 - np.bincount(s.stretch_game, v ** 2, s.games)
                   for v in (gap, length))
    noise, total = ((m[:, 0] - m[:, 1])[s.shift] ** 2).mean(), m.sum() / length.sum()
    repeats = ratio(pairs / noise, time)
    return dict(per_noise=repeats,      # and the shifts a direct match needs to show that gap, if we can tell
                shifts=[NEED / 2 / v if v > 0 else None for v in (repeats[0], repeats[2], repeats[1])],
                points=span(lambda i: 50 / total * np.sqrt(np.maximum(pairs[i].sum(-1) / time[i].sum(-1), 0)), s.games))


def links(s, m):
    """Does this measure go with goals? In other stretches no scoring play can count on both sides."""
    gap, goal, length, total = (np.bincount(s.stretch, v) for v in (m[:, 0] - m[:, 1], s.scored, s.length, m.sum(1)))
    game = s.stretch_game

    def whole(v):
        return np.bincount(game, v, s.games)

    def earlier(v):
        run = np.cumsum(v) - v
        return run - run[np.searchsorted(game, game)]

    def link(play, time):
        rate = np.where(time > 0, play / np.maximum(time, 1), 0)
        a, b, c = whole(rate * goal), whole(rate ** 2), whole(goal ** 2 * (time > 0))
        return span(lambda i: a[i].sum(-1) / np.sqrt(b[i].sum(-1) * c[i].sum(-1)), s.games)

    def plain(i):
        x, y = (v[i] - v[i].mean(-1, keepdims=True) for v in (whole(gap), whole(goal)))
        return (x * y).sum(-1) / np.sqrt((x ** 2).sum(-1) * (y ** 2).sum(-1))

    ahead = np.sign(earlier(goal))
    return dict(whole_game=span(plain, s.games),
                other_stretches=link(whole(gap)[game] - gap, whole(length)[game] - length),
                earlier_stretches=link(earlier(gap), earlier(length)),
                share_of_trailing_team=ratio(whole((total - gap * ahead) / 2 * (ahead != 0)),
                                             whole(total * (ahead != 0))))


def best_link(s, points):
    """The link in other stretches if we knew every team's true edge, this many points from 50/50."""
    goal, length = np.bincount(s.stretch, abs(s.scored)), np.bincount(s.stretch, s.length)
    edge = points / 50 * goal.sum() / length.sum() * length
    return math.sqrt((edge ** 2).sum() / goal.sum())


def follows(s, ticks, side, start, stop):
    """What comes from start to stop seconds after moments where one side has the edge, for minus against."""
    at = np.flatnonzero((side != 0) & (np.arange(len(side)) % 10 == 0))
    low, high = (np.minimum(at + t * HZ, at + s.left[at]) + 1 for t in (start, stop))
    run = np.append(0, np.cumsum(ticks[:, 0] - ticks[:, 1]))
    return (np.bincount(s.tick_game[at], (run[high] - run[low]) * side[at], s.games),
            np.bincount(s.tick_game[at], minlength=s.games))


def simulate(s, m, shifts, lift, whole_games=False, direct=False, trials=4000):
    """Play the comparison many times. How often does a t test on starts or games call a difference?

    A direct match has one brain against the other, so there is no second set of shifts."""
    rng, game, m = np.random.default_rng(1), s.game[s.shift], m[s.shift]
    goals = m.dtype.kind == "i"
    units, per = shifts // 2, 2                         # a start is two shifts
    if whole_games:
        units, per = round(shifts * s.games / len(m)), 1
        m = np.stack([np.bincount(game, m[:, k], s.games) for k in (0, 1)], 1)
    limit = T95[units - 2] if units <= len(T95) else 1.96 + 2.4 / (units - 1)

    def entry(lift):
        pick, turn = rng.integers(0, len(m), (units, per)), rng.integers(0, 2, (units, per))
        ours, theirs = m[pick, turn], m[pick, 1 - turn]
        if goals:       # goals are whole, so a fifth of theirs become ours
            return (ours - theirs + 2 * rng.binomial(theirs.astype(int), lift)).sum(1)
        return ((1 + lift) * ours - (1 - lift) * theirs).sum(1)

    calls = 0
    for _ in range(trials):
        change = entry(lift) - (0 if direct else entry(0))
        t = change.mean() / (change.std(ddof=1) / math.sqrt(units))
        calls += t > limit if lift else abs(t) > limit
    return calls / trials


def score_ticks(x, first):
    """Danger at every tick with the published constants."""
    p = chance(x, film.WEIGHTS).astype(float) * (film.SCALE / AHEAD)
    p[first] = 0
    return p


def rounding(name):
    """Danger by piece from the centimetres of a film, and from the recording's millimetres and speeds."""
    g = load(name)
    exact = both(*positions(g, False), g.puck[:, [3, 5]].astype(float), g.body[:, :, 2:4].astype(float))
    return [np.add.reduceat(score_ticks(x, g.start[:-1]), pieces(g)) for x in (both(*positions(g)), exact)]


def zones(s):
    return np.stack([s.zone == 1, s.zone == -1], 1)[:, :, None].astype("f4")


def development(zone_weights, rate):
    """Ten games that no choice was based on, scored with the published constants."""
    s = season("dev")
    y, known = target(s, AHEAD)
    danger = score_ticks(s.x, s.first)
    p, m = danger * AHEAD / film.SCALE, by_piece(s, danger)
    base, left, zone_left = (error(s, v, y, known) for v in (rate, p, chance(zones(s), zone_weights)))
    return dict(games=s.games, goals=int(np.count_nonzero(s.scored)), danger=m.sum(),
                goals_per_danger=ratio(np.bincount(s.game, abs(s.scored)), np.bincount(s.game, m.sum(1))),
                explained=dict(danger=ratio(base - left, base), zone=ratio(base - zone_left, base)),
                calibration=calibration(s, p, y, known, danger),
                shifts={k: span(f, s.games) for k, f in shifts_needed(s, m).items()})


def match():
    """Edge against Rush. danger.py and this file must agree."""
    rows, legs = film.score(MATCH), []
    for j, f in enumerate(json.loads(gzip.decompress(MATCH.read_bytes()))):
        f = np.array(f) / 100
        people = f[:, 3:].reshape(len(f), 10, 4)
        red, blue = score_ticks(both(f[:, :3], people[..., :2], people[..., 2:]), [0]).sum(0)
        legs.append((blue, red) if j % 2 else (red, blue))
    legs = np.array(legs, float)
    starts = legs[::2] + legs[1::2]
    if abs(starts - [r[1:] for r in rows]).max() > 1e-4:
        raise ValueError("danger.py and run.py disagree.")
    low, high = (len(rows) * v for v in cluster_interval([[a - b] for a, b in starts]))
    ours, theirs = starts.sum(0)
    return dict(starts={r[0]: r[1:] for r in rows}, total=[ours, theirs], gap=[ours - theirs, low, high],
                share=ours / (ours + theirs), typical_gap_per_shift=math.sqrt(((legs[:, 0] - legs[:, 1]) ** 2).mean()))


def main():
    s = season("train")
    goals, zone = np.stack([s.scored == 1, s.scored == -1], 1) * 1, zones(s)
    report = dict(games=s.games, goals=int(goals.sum()), shifts=int(s.shift.sum()))

    # The constants of danger.py
    y, known = target(s, AHEAD)
    use = known & (np.arange(len(known)) % 5 == 0)
    w = fit(s.x[use].reshape(-1, 7), y[use].ravel())
    scale = goals.sum() * AHEAD / (chance(s.x, film.WEIGHTS) * ~s.first[:, None]).sum(dtype=float)
    if abs(w - film.WEIGHTS).max() > 0.001 or abs(scale - film.SCALE) > 0.001:
        raise ValueError(f"danger.py should hold {w.tolist()} and {scale}.")

    # Forecasts for games the model has not seen
    report["look_ahead"] = {}
    for seconds in (1, 2, 3, 4, 5):
        p, rate, danger = held_out(s, s.x, seconds * HZ)
        m, (y, known) = by_piece(s, danger), target(s, seconds * HZ)
        base = error(s, rate, y, known)
        report["look_ahead"][seconds] = dict(explained=ratio(base - error(s, p, y, known), base),
                                             shifts={k: span(f, s.games) for k, f in shifts_needed(s, m).items()},
                                             same_teams=same_teams(s, m))
        if seconds == film.AHEAD:
            kept = p, danger, m
    p, danger, m = kept
    y, known = target(s, AHEAD)
    flat, rate, zone_danger = held_out(s, zone)
    base, left, zone_left = (error(s, v, y, known) for v in (rate, p, flat))
    puck_left = error(s, held_out(s, s.x[:, :, :3])[0], y, known)
    report["explained"] = dict(danger=ratio(base - left, base), zone=ratio(base - zone_left, base),
                               difference=ratio(zone_left - left, base), puck_only=ratio(base - puck_left, base))
    early = known & ((s.goal == 0) | (s.left >= HZ))        # the last second often shows a shot already on its way
    base, left, zone_left = (error(s, v, y, early) for v in (np.full_like(rate, y[early].mean()), p, flat))
    report["explained_without_the_last_second"] = dict(danger=ratio(base - left, base),
                                                       zone=ratio(base - zone_left, base))
    report["calibration"] = calibration(s, p, y, known, danger)
    scored, said = np.bincount(s.game, goals.sum(1)), np.bincount(s.game, m.sum(1))
    report["goals_per_danger"] = dict(all=ratio(scored, said), **{
        f"B{b}": ratio(scored[s.build == b], said[s.build == b]) for b in np.unique(s.build).tolist()})

    # Shifts needed, and the link with goals
    measures = {"Goals": goals, "Danger": m, "Danger from shots only": shots_only(s),
                "Danger from the zone rule": by_piece(s, zone_danger),
                **{k: s.counts[:, j] for j, k in enumerate(COUNTS)}}
    report["games_with_60_percent_of_danger"] = on_top(s, m, goals)
    needs = {k: shifts_needed(s, v) for k, v in measures.items()}
    report["measures"] = {k: dict(shifts={kind: span(f, s.games) for kind, f in needs[k].items()}, **links(s, v),
                                  lead_worth=worth(s, v, goals), same_teams=same_teams(s, v))
                          for k, v in measures.items()}
    report["best_possible_link"] = best_link(s, report["measures"]["Danger"]["same_teams"]["points"][0])
    report["times_fewer_shifts_than_goals"] = {
        kind: span(lambda i: needs["Goals"][kind](i) / f(i), s.games) for kind, f in needs["Danger"].items()}
    report["smallest_split_in_a_direct_match"] = {
        n: next(0.5 + k / 100 for k in range(1, 51) if simulate(s, m, n, k / 50, direct=True) >= 0.8)
        for n in (12, 36, 120, 240)}
    report["simulated"] = {}
    for name in ("Goals", "Danger"):
        for kind, whole in (("steady", False), ("game_like", True)):
            n = enough = 2 * math.ceil(report["measures"][name]["shifts"][kind][0] / 2)
            while simulate(s, measures[name], enough, LIFT, whole) < 0.8:
                enough += 2 * (1 + enough // 50)
            report["simulated"][f"{name}, {kind}"] = dict(
                shifts=n, found=simulate(s, measures[name], n, LIFT, whole),
                false_alarms=simulate(s, measures[name], n, 0, whole), shifts_for_80_percent=enough)

    # Pick moments by the play at that time. Do danger and goals agree about what comes next?
    own = np.exp(s.x[:, :, 3]) - 0.5
    held = (own[:, 0] < np.minimum(0.9, own[:, 1] - 0.12)) * 1 - (own[:, 1] < np.minimum(0.9, own[:, 0] - 0.12))
    spread = np.where(y, 1 / AHEAD, 0) * ~s.first[:, None]      # a goal counts evenly over the seconds before it
    report["follows"] = {}
    for name, side in (("puck in the attacking zone", s.zone), ("puck held in the middle", held * (s.zone == 0)),
                       ("puck held in its own zone", held * (s.zone == -held))):
        for start, stop in ((0, 30), (6, 20)):
            (a, n), (b, _), (c, _) = (follows(s, v, side, start, stop) for v in (spread, danger, zone_danger))
            report["follows"][f"{name}, {start} to {stop} s"] = dict(
                goals=ratio(a, n, 100), danger=ratio(b, n, 100), zone=ratio(c, n, 100),
                danger_minus_goals=ratio(b - a, n, 100), zone_minus_goals=ratio(c - a, n, 100))

    # Films store whole centimetres and no speeds
    a, b = (np.concatenate(v) for v in zip(*map(rounding, games("train")[::10])))
    report["film_rounding"] = dict(r=np.corrcoef(a[:, 0] - a[:, 1], b[:, 0] - b[:, 1])[0, 1],
                                   total=float(a.sum() / b.sum()), largest_change=float(abs(a - b).max()))

    # The puck lies 5 m in front of the net. Our blade is 0.3 m away, theirs 2 m, and two of them are back
    still = np.array([[math.log(2 * math.atan2(HALF, 5)), 0, 0, math.log(0.8), math.log(2.5), 2, 0]])
    report["puck_parked_for_30_s"] = float(chance(still, film.WEIGHTS)[0]) * film.SCALE * SHIFT / AHEAD
    report["match"] = dict(match(), typical_gap_per_human_shift=math.sqrt(((m[:, 0] - m[:, 1])[s.shift] ** 2).mean()))
    report["development"] = development(fit(zone[use].reshape(-1, 1), y[use].ravel()), y[known].mean())
    report = json.loads(json.dumps(report), parse_float=lambda v: float(f"{float(v):.4g}"))
    (HERE / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    show(report)


def show(r):
    def cell(v, form=".2f"):
        return f"{v[0]:{form}} [{v[1]:{form}}, {v[2]:{form}}]"

    print(f"{r['games']} games, {r['goals']} goals, {r['shifts']:,} shifts\n\nForecast error removed on unseen games")
    for k, v in r["explained"].items():
        print(f"  {k:<12}{cell(v, '.1%')}")
    print("\nDanger said, what happened, share of all danger")
    for v in r["calibration"]:
        print(f"  {v['said']:7.2%}  {cell(v['happened'], '.2%'):<24}{v['holds']:.0%}")
    print(f"\n{'Measure':<27}{'Steady shifts':<22}{'Game-like shifts':<22}{'Usual human gap':<20}"
          f"{'Worth of a lead':<20}{'Other stretches':<21}Earlier stretches")
    for k, v in r["measures"].items():
        usual = ["-" if n is None else f"{n:,.0f}" for n in v["same_teams"]["shifts"]]
        print(f"{k:<27}{cell(v['shifts']['steady'], ',.0f'):<22}{cell(v['shifts']['game_like'], ',.0f'):<22}"
              f"{'{} [{}, {}]'.format(*usual):<20}{cell(v['lead_worth']):<20}{cell(v['other_stretches']):<21}"
              f"{cell(v['earlier_stretches'])}")
    print(f"\n{'What follows, per 100 moments':<44}{'Goals':<23}{'Danger':<23}Zone rule")
    for k, v in r["follows"].items():
        print(f"{k:<44}{cell(v['goals'], '+.2f'):<23}{cell(v['danger'], '+.2f'):<23}{cell(v['zone'], '+.2f')}")
    for k in ("explained_without_the_last_second", "goals_per_danger", "games_with_60_percent_of_danger",
              "best_possible_link", "look_ahead", "times_fewer_shifts_than_goals",
              "smallest_split_in_a_direct_match", "simulated", "film_rounding", "puck_parked_for_30_s", "match",
              "development"):
        print(f"\n{k}: {json.dumps(r[k])}")


if __name__ == "__main__":
    main()
