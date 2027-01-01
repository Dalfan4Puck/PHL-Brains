"""A second neural check against the first carrier taught to answer it."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import duelnet as d, rating, resist

KINDS = {"check": 2, "straight": 1, "protect": 1, "recheck": 2}
TEACHER = {"protect": "check", "recheck": "protect"}
SEED = 697241
COUNT = 6
STEPS = 380
COST = 0.035
PENALTY = 0.60
VERSION = "answer-the-carrier-1"


def consequence(table, opposite):
    """Ten signals, in seconds or discrete events. No action earns credit on input."""
    c = d.COL

    def get(key):
        return table[..., c(key)]

    sec = 0.01 * get("clock")
    movement = 0.01 * get("movingFree")
    own = sec * get("own")
    margin = own - sec * get("them")
    clean = get("clean")
    emergency = np.maximum(get("emergency"), get("lateClear"))
    late = get("urgent")
    hold = 0.01 * get("current")
    other = 0.01 * opposite[..., c("current")]
    risk = sec * (get("breakaway") + 0.45 * get("shotDanger"))
    abrupt = get("swings")
    value = (
        0.68 * margin
        + 0.48 * own
        + 1.38 * movement
        + 1.35 * hold
        + 0.79 * clean
        + 0.56 * emergency
        + 0.32 * late * emergency
        - (0.25 + 0.51 * late) * other
        - 0.50 * risk
        - 0.68 * abrupt
        - 0.05 * get("rollFlips")
        - 0.0014 * get("wristChange")
        - 0.09 * sec * (get("crowded") + get("wall"))
        - 0.003 * get("push")
        + 0.09 * (get("lastOwn") - get("lastThem"))
        + 3.5 * get("goal")
    )
    return np.stack([value, margin, own, movement, clean, emergency, hold, other, risk, abrupt], -1)


def credit(q):
    """Compare to the original facing exactly this reply, averaging duplicate neutral rows."""
    y = q["matrix"]
    first = consequence(y, resist.opposite(y))
    alt = q["repeat"]
    second = consequence(alt, alt.reshape(-1, 2, alt.shape[-1])[:, ::-1].reshape(alt.shape))
    first[:, 0, 0] = 0.5 * (first[:, 0, 0] + second)
    if q["made"][:, 0].any():
        raise ValueError("Ordinary play cannot edit the input")
    return np.where(q["made"][..., None], first - first[:, :1], 0.0).astype("f")


def groups(games, held):
    if not np.array_equal(games[::2], games[1::2]) or not np.array_equal(games % 7 == 0, held):
        raise ValueError("Broken practice partition")
    ids = np.unique(games[~held])
    if len(ids) < 3:
        raise ValueError("Need three training groups")
    assignment = np.full(len(games), -1, int)
    for k in range(3):
        assignment[np.isin(games, ids[k::3])] = k
    return assignment


def response(table, role, split, fit):
    """A teacher can use neither our own game's group nor any of its student's excluded games."""
    if (
        not np.isin(split, [-1, 0, 1, 2]).all()
        or len(split) % 2
        or not np.array_equal(split[::2], split[1::2])
    ):
        raise ValueError("Bad game groups")
    saved = {}
    predictions = {}
    trace = []

    def get(name, skip):
        key = (name, skip)
        if key in predictions:
            return predictions[key]
        allowed = (split >= 0) & ~np.isin(split, skip)
        if not allowed.any():
            raise ValueError("All fitting games excluded")
        ordinary = table[:, :, 0]
        target = ordinary
        teacher = TEACHER.get(name)
        reply = np.zeros(len(split), int)
        if teacher:
            for block in np.unique(split[allowed]):
                excluded = tuple(sorted((*skip, int(block))))
                opponent = get(teacher, excluded)
                test = split == block
                reply[test] = d.opponent(opponent)[test]
            chosen = table[np.arange(len(split)), :, reply]
            target = 0.25 * ordinary + 0.75 * chosen
        subset = allowed & (role == KINDS[name])
        # A training callback sees only the relevant response targets.
        moves, model = fit(name, subset, target, skip)
        if not np.isin(moves, [0, 1, 2]).all() or (moves[role != KINDS[name]] != 0).any():
            raise ValueError("Decision in the wrong role")
        trace.append(
            dict(
                kind=name,
                omit=list(skip),
                used=int(subset.sum()),
                replies=int((reply[subset] > 0).sum()),
            )
        )
        predictions[key] = moves
        if not skip:
            saved[name] = model
        return moves

    result = {"ordinary": np.zeros(len(split), int)}
    for name in KINDS:
        result[name] = get(name, ())
    return result, saved, trace


def models(data, device, preview):
    def t(x):
        return torch.as_tensor(x, device=device)

    x, k, games = t(data["x"]), t(data["keys"]), t(data["games"])
    split = groups(data["games"], data["held"])
    if not preview and any(len(np.unique(data["games"][split == i])) != 10 for i in range(3)):
        raise ValueError("Each group needs ten games")
    cfg = dict(
        count=2 if preview else COUNT,
        steps=8 if preview else STEPS,
        seed=SEED,
        threshold=COST,
        penalty=PENALTY,
        version=d.VERSION,
        course=VERSION,
        info=data["info"],
    )

    def fit(name, mask, y, skip):
        seed = SEED + sum(1 << i for i in skip)
        lesson = rating.Lesson(x, k, t(y), games, t(mask), seed).fit(cfg["count"], cfg["steps"])
        pick = d.decide(lesson, data["role"], KINDS[name], cfg)
        print(name, skip, int(mask.sum()), int(np.count_nonzero(pick[mask])), flush=True)
        return pick, lesson if not skip else None

    moves, nets, steps = response(credit(data), data["role"], split, fit)
    cfg.update(config=nets["check"].config, history=steps)
    return moves, nets, cfg


def defends(old, new):
    return bool(
        new["changed"] >= 10
        and d.improvement(old, new, False)
        and new["own"] >= old["own"]
        and (new["clean"] > old["clean"] or new["clearOrWin"] > old["clearOrWin"])
    )


def passed(rows):
    main = rows["ordinary"]
    baseline = (main["ordinary"], rows["repeat"])
    first = all(defends(b, rows["check"]["ordinary"]) for b in baseline)
    again = (
        all(defends(b, rows["recheck"]["ordinary"]) for b in baseline)
        and defends(main["protect"], rows["recheck"]["protect"])
        and rows["recheck"]["protect"]["margin"] > rows["check"]["protect"]["margin"]
    )
    carrier = rows["protect"]["check"]
    protect = (
        carrier["changed"] >= 10
        and d.improvement(main["check"], carrier, True)
        and carrier["carry"] > rows["straight"]["check"]["carry"]
    )
    return dict(check=first, recheck=again, protect=protect)


def export(folder, label, net, moves, cfg, data, use):
    key = "protect" if label == "protect" else "check"
    cfg = dict(cfg, accepted=[key], sourceRole=label)
    tag = "encounter." + key
    arrays = net.pack(tag)
    idx = use & (data["role"] == KINDS[label])
    out = rating.unpack(arrays, tag, cfg)(data["x"][idx], data["keys"][idx])[0]
    if not np.array_equal(out.numpy(), moves[idx]):
        raise ValueError("Choices differ on CPU")
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Invalid fit")
    with (folder / (label + ".npz")).open("xb") as f:
        np.savez_compressed(
            f, meta=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"), **arrays
        )


def train(a):
    torch.set_num_threads(1)
    data = d.situations(a.source, a.preview)
    use = ~data["held"] if a.preview else data["held"]
    if not a.preview and len(np.unique(data["games"][use])) != 5:
        raise ValueError("Missing evaluation games")
    moves, nets, cfg = models(data, a.device, a.preview)
    rows = resist.score(data, moves, use)
    status = passed(rows)
    intervals = {}
    for name, opp, ref in (
        ("check", "ordinary", "ordinary"),
        ("protect", "check", "ordinary"),
        ("protect", "check", "straight"),
        ("recheck", "ordinary", "ordinary"),
        ("recheck", "protect", "ordinary"),
        ("recheck", "protect", "check"),
    ):
        intervals[name + "-" + ref + "-against-" + opp] = d.paired(
            data, moves, use, name, opp, ref, SEED + 52
        )
    cfg.update(qualified=status if not a.preview else {})
    a.dest.mkdir(exist_ok=False)
    for name, ok in cfg["qualified"].items():
        if ok:
            export(a.dest, name, nets[name], moves[name], cfg, data, use)
    with (a.dest / "scores.json").open("x", encoding="utf8") as f:
        json.dump(dict(settings=cfg, measured=rows, paired=intervals), f, indent=2, allow_nan=False)
    for k, opponent in (
        ("check", "ordinary"),
        ("protect", "check"),
        ("recheck", "ordinary"),
        ("recheck", "protect"),
    ):
        r = rows[k][opponent]
        print(
            k,
            opponent,
            *[
                r[x]
                for x in "changed margin movingFree carry clean clearOrWin swings goalsFor goalsAgainst".split()
            ],
        )
    print("accepted", cfg["qualified"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    train(p.parse_args())
