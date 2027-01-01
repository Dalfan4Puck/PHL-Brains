"""Learn to take the puck, then to protect the original carry against a learned check."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import contestice as ice, livehands, rating, recount

VERSION = "encounter-1"
N = ice.N
COL = ice.COLS.index
PLAY = "value margin own them movingFree carry clean lateClear danger goal".split()


def views(table):
    """Return (decision, own choice, opposing choice, measures), in paired seat order."""
    if table.ndim != 3 or table.shape[1:] != (N * N + 1, 2 * len(ice.COLS)):
        raise ValueError("Need the full response table and repeat")
    a = table.reshape(len(table), N * N + 1, 2, -1)
    if not (
        np.array_equal(a[:, :, 0, COL("own")], a[:, :, 1, COL("them")])
        and np.array_equal(a[:, :, 1, COL("own")], a[:, :, 0, COL("them")])
        and np.array_equal(a[:, :, 0, COL("owner")], -a[:, :, 1, COL("owner")])
    ):
        raise ValueError("Views disagree on control")
    y = a[:, :-1].reshape(len(a), N, N, 2, -1)
    return np.stack([y[:, :, :, 0], y[:, :, :, 1].swapaxes(1, 2)], axis=1).reshape(
        -1, N, N, len(ice.COLS)
    ), a[:, -1].reshape(-1, len(ice.COLS))


def stable(scores, drift):
    baseline = scores[:, 0]
    other = scores[:, -1]
    if scores.shape[1:] != (len(ice.OPTIONS), len(ice.FIELDS)):
        raise ValueError("Expected two perspectives")
    rows = drift <= 0.20
    for offset in (0, len(ice.COLS)):
        for key in ("own", "them"):
            col = COL(key) + offset
            rows &= abs(baseline[:, col] - other[:, col]) <= 0.08
        rows &= baseline[:, COL("goal") + offset] == other[:, COL("goal") + offset]
        rows &= np.ptp(scores[:, :, COL("owner") + offset], axis=1) == 0
    return rows


def utility(rows):
    f = {k: rows[..., i] for i, k in enumerate(ice.COLS)}
    elapsed = f["clock"] * 0.01
    own = f["own"] * elapsed
    them = f["them"] * elapsed
    move = f["movingFree"] * 0.01
    danger = f["breakaway"] * elapsed
    margin = own - them
    hold = f["current"] * 0.01
    value = (
        0.85 * margin
        + 0.40 * move
        + 0.80 * hold
        + 0.44 * f["clean"]
        + 0.16 * f["direct"]
        + 0.32 * f["emergency"]
        + 0.59 * f["lateClear"]
        + 0.08 * f["separate"]
        + 0.14 * (f["lastOwn"] - f["lastThem"])
        - 0.40 * danger
        - 0.15 * f["shotDanger"] * elapsed
        - 0.19 * f["crowded"] * elapsed
        - 0.09 * f["wall"] * elapsed
        - 0.40 * f["push"] * 0.01
        - 0.11 * f["swings"]
        - 0.07 * f["rollFlips"]
        - 0.001 * f["wristChange"]
        + 0.05 * f["faces"].clip(0, 2)
        + 0.06 * f["progress"].clip(-3, 3)
        + 3.5 * f["goal"]
    )
    return np.stack(
        [value, margin, own, them, move, hold, f["clean"], f["lateClear"], danger, f["goal"]], -1
    )


def labels(matrix, repeat, opponent):
    """Both actions are compared to the unchanged skater facing the same reply."""
    z = utility(matrix)
    z[:, 0, 0] = 0.5 * (z[:, 0, 0] + utility(repeat))
    gain = z - z[:, :1]
    solo = gain[:, :, 0]
    face = gain[np.arange(len(gain)), :, opponent]
    return (0.2 * solo + 0.8 * face).astype("f")


def situations(root, preview=False):
    data, info = rating.practice(
        root,
        ice.FIELDS,
        ice.ACTIONS,
        total=livehands.TOTAL,
        expected=(len(ice.OPTIONS), len(ice.FIELDS)),
        preview=preview,
        extra=("roles", "keys", "step"),
        horizon=ice.HORIZON,
    )
    if info["models"][2:4] != [recount.SWITCH] * 2 or info["models"][-1] != "defender":
        raise ValueError("Wrong parent")
    use = stable(data["scores"], data["drift"])
    if preview:
        use &= data["route"][:, 0] % 7 != 0
    if not use.any():
        raise ValueError("No stable rows")
    selected = {k: v[use] for k, v in data.items()}
    matrix, repeat = views(selected["scores"])
    games = np.repeat(selected["route"][:, 0], 2)
    roles = selected["roles"].reshape(-1)
    if not np.isin(roles, (1, 2)).all() or np.any(selected["changes"][:, ice.ACTIONS == 0]):
        raise ValueError("Invalid reads or ordinary actions")
    n = len(roles)
    hits = selected["changes"][:, :-1].reshape(-1, N, N, 2)
    made = np.stack([hits[..., 0], hits[..., 1].swapaxes(1, 2)], axis=1).reshape(n, N, N) > 0
    return dict(
        made=made,
        x=selected["x"].reshape(n, -1),
        keys=selected["keys"].reshape(n, N, -1),
        role=roles,
        games=games,
        held=games % 7 == 0,
        matrix=matrix,
        repeat=repeat,
        info=dict(info, stable=int(use.sum()), held=int((games % 7 == 0).sum() // 2)),
    )


def opponent(move):
    k = np.asarray(move)
    if k.ndim != 1 or len(k) % 2 or not np.isin(k, np.arange(N)).all():
        raise ValueError("Need paired action indices")
    return k.reshape(-1, 2)[:, ::-1].reshape(-1)


def play(matrix, ours, theirs):
    return matrix[np.arange(len(ours)), ours, opponent(theirs)]


def details(rows):
    def get(k):
        return rows[:, COL(k)]

    def total(v):
        return round(float(np.sum(v, dtype=float)), 5)

    s = {k: total(utility_col) for k, utility_col in zip(PLAY, utility(rows).T, strict=True)}
    for k in (
        "emergency",
        "direct",
        "clean",
        "lateHit",
        "lateClear",
        "faces",
        "back",
        "swings",
        "rollFlips",
        "urgent",
        "separate",
    ):
        s[k] = int(get(k).sum())
    s.update(
        starts=len(rows),
        carries=int((get("owner") == 1).sum()),
        goalsFor=int((get("goal") > 0).sum()),
        goalsAgainst=int((get("goal") < 0).sum()),
        neither=total(get("clock") * 0.01 * (1 - get("own") - get("them"))),
        push=total(get("push") * 0.01),
        jerk=total(get("wristChange")),
        currentHalf=int((get("current") >= 50).sum()),
        currentSecond=int((get("current") >= 100).sum()),
        clearOrWin=int(((get("lateClear") + get("emergency")) > 0).sum()),
    )
    # The two stop flags may coincide within a single challenge.
    return s


def improvement(a, b, carrier):
    return (
        b["margin"] > a["margin"]
        and b["movingFree"] >= a["movingFree"]
        and b["swings"] <= a["swings"]
        and b["goalsAgainst"] <= a["goalsAgainst"]
        and b["goal"] >= a["goal"]
        and (
            (b["carry"] > a["carry"])
            if carrier
            else (b["clean"] >= a["clean"] and b["clearOrWin"] >= a["clearOrWin"])
        )
    )


def decide(lesson, role, kind, cfg):
    pick, _ = rating.choices(lesson.rate(), cfg["threshold"], cfg["penalty"])
    result = pick.cpu().numpy()
    return np.where(role == kind, result, 0)


def fit(d, a):
    x, keys, games, role, held, matrix, repeat = [
        d[k] for k in ("x", "keys", "games", "role", "held", "matrix", "repeat")
    ]

    def tensor(z):
        return torch.as_tensor(z, device=a.device)

    zero = np.zeros(len(x), "i8")
    train = ~held
    solo = labels(matrix, repeat, zero)
    t_x, t_k, t_g = map(tensor, (x, keys, games))
    cfg = dict(count=a.count, steps=a.steps, threshold=a.threshold, penalty=a.penalty)

    def learn(kind, mask, target, seed):
        return rating.Lesson(t_x, t_k, tensor(target), t_g, tensor(mask & (role == kind)), seed).fit(
            a.count, a.steps
        )

    estimated = zero.copy()
    folds = np.unique(games[train]) % 5
    for f in np.unique(folds):
        include = train & (games % 5 != f)
        check = train & (games % 5 == f)
        if not include.any() or np.intersect1d(games[include], games[check]).size:
            raise ValueError("Training fold crosses the check group")
        sub = learn(2, include, solo, a.seed + int(f) + 1)
        estimated[check] = decide(sub, role, 2, cfg)[check]
    check = learn(2, train, solo, a.seed)
    straight = learn(1, train, solo, a.seed)
    # The opposing move is a prediction on a held-out training game.
    # Its value is never an input to a skater.
    protect = learn(1, train, labels(matrix, repeat, opponent(estimated)), a.seed)
    choices = {
        "ordinary": zero,
        "check": decide(check, role, 2, cfg),
        "straight": decide(straight, role, 1, cfg),
        "protect": decide(protect, role, 1, cfg),
    }
    cfg.update(config=check.config, version=VERSION, seed=a.seed)
    return (
        choices,
        dict(check=check, straight=straight, protect=protect),
        cfg,
        int(np.count_nonzero(estimated)),
    )


def score(d, choices, use):
    # Measures for a single changed player across both seats. No sum here
    # treats changing both skaters at once as a unilateral gain.
    matrix = d["matrix"]
    rows = {}
    for k in ("ordinary", "check", "straight", "protect"):
        rows[k] = {}
        for other in ("ordinary", "check", "straight", "protect"):
            actual = play(matrix, choices[k], choices[other])
            measured = details(actual[use])
            measured["requested"] = int((choices[k][use] > 0).sum())
            measured["changed"] = int(play(d["made"], choices[k], choices[other])[use].sum())
            measured["counts"] = np.bincount(choices[k][use], minlength=N).tolist()
            rows[k][other] = measured
    rows["repeat"] = details(d["repeat"][use])
    return rows


def paired(d, choices, use, ours, against, reference, seed):
    """Interval for a paired difference per seat, resampling whole games."""
    mat = d["matrix"]
    a, b = (play(mat, choices[k], choices[against])[use] for k in (ours, reference))
    games = d["games"][use]
    keep = a[:, COL("owner")] == 1
    if not np.array_equal(keep, b[:, COL("owner")] == 1):
        raise ValueError("Prior possession changed")
    unique, inv = np.unique(games, return_inverse=True)
    totals = np.column_stack(
        [
            np.bincount(inv, weights=weight)
            for weight in (
                utility(a)[:, 1] - utility(b)[:, 1],
                np.ones(len(a)),
                (a[:, COL("current")] - b[:, COL("current")]) * 0.01,
                keep.astype(float),
            )
        ]
    )
    rng = np.random.default_rng(seed)
    samples = totals[rng.integers(len(unique), size=(4000, len(unique)))].sum(1)

    def interval(row):
        before = totals[:, row].sum()
        after = totals[:, row + 1].sum()
        draws = samples[samples[:, row + 1] > 0]
        if not len(draws):
            return None
        return [
            round(float(z), 6)
            for z in (before / after, *np.percentile(draws[:, row] / draws[:, row + 1], [2.5, 97.5]))
        ]

    return dict(games=len(unique), margin=interval(0), carry=interval(2))


def qualifies(rows):
    accepted = []
    base = rows["ordinary"]
    regular = base["ordinary"]
    defense = rows["check"]["ordinary"]
    if defense["changed"] >= 10 and all(
        improvement(other, defense, False) for other in (regular, rows["repeat"])
    ):
        accepted.append("check")
    for k in ("straight", "protect"):
        result = rows[k]
        if result["ordinary"]["changed"] < 10:
            continue
        if k == "straight":
            ok = all(improvement(other, result["ordinary"], True) for other in (regular, rows["repeat"]))
        else:
            ok = (
                result["check"]["changed"] >= 10
                and improvement(base["check"], result["check"], True)
                and result["check"]["carry"] > rows["straight"]["check"]["carry"]
            )
        if ok:
            accepted.append(k)
    return accepted


def run(a):
    d = situations(a.source, a.preview)
    if not a.preview and not d["held"].any():
        raise ValueError("Missing check games")
    choices, nets, cfg, active = fit(d, a)
    use = ~d["held"] if a.preview else d["held"]
    rows = score(d, choices, use)
    checks = {}
    for k, o, b in (
        ("check", "ordinary", "ordinary"),
        ("straight", "ordinary", "ordinary"),
        ("protect", "check", "ordinary"),
        ("protect", "check", "straight"),
        ("check", "protect", "ordinary"),
    ):
        checks[f"{k}-{b}-against-{o}"] = paired(d, choices, use, k, o, b, a.seed + 917)
    winners = [] if a.preview else qualifies(rows)
    cfg.update(info=d["info"], accepted=winners, trainingResponses=active)
    result = dict(settings=cfg, measured=rows, paired=checks)
    with a.report.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(d["info"]["stable"], d["info"]["held"], active, "accepted", winners, flush=True)
    for name, value in checks.items():
        print(name, value, flush=True)
    if winners:
        arrays = {}
        for k in winners:
            arrays.update(nets[k].pack("encounter." + k))
        if not all(np.isfinite(v).all() for v in arrays.values()):
            raise ValueError("Non-finite policy")
        with a.dest.open("xb") as f:
            np.savez_compressed(
                f, meta=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"), **arrays
            )
    if getattr(a, "resist", None):
        from . import resist

        resist.compare(d, choices, cfg, a)
    if getattr(a, "human", None):
        from . import playpath

        playpath.compare(d, choices, cfg, a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "report", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, default=329953)
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--steps", type=int, default=345)
    p.add_argument("--threshold", type=float, default=0.022)
    p.add_argument("--penalty", type=float, default=0.54)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--human", nargs=3, type=Path, metavar=("PATH_MODEL", "REPORT", "DEST"))
    p.add_argument("--resist", nargs=2, type=Path, metavar=("SECOND_REPORT", "SECOND_MODEL"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    run(p.parse_args())
