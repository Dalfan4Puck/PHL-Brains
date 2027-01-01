"""Price a rushed clearance relative to a clean win on the same ice."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from . import denial as d, rating, rake, repoke, takeback

SEED = 409273
RULE = "cost-of-a-clear-1"


def targets(y, long, conditional):
    """Fit decisions from paired differences. Only the labeler knows the ordinary outcome."""
    fields = repoke.FIELDS if long else d.FIELDS
    if y.ndim != 3 or y.shape[1:] != (d.N + 1, len(fields)) or not np.isfinite(y).all():
        raise ValueError("Incomplete alternatives")
    q = {k: y[..., i] for i, k in enumerate(fields)}
    seconds = q["clock"] * 0.01
    own, them, moving = [seconds * q[k] for k in ("own", "them", "moving")]
    later = 0
    recovered = 0
    risk = q["dangerousTicks"] * 0.01
    goal = q["goal"]
    clean = q["earlyClean"] if long else q["clean"]
    if long:
        # The later race is less attributable to this one request. Weight it by half.
        own = own - 0.005 * q["laterOwn"]
        them = them - 0.005 * q["laterThem"]
        moving = moving - 0.005 * q["laterMoving"]
        risk = risk + 0.005 * q["laterRisk"]
        recovered = q["recovered"] * (1 - q["comeback"])
        later = 0.22 * q["clean"] + 0.24 * recovered
    safe = (goal >= 0).astype("f")
    win = q["wonFull"] * safe
    clear = q["clearedFull"] * (1 - win) * safe
    delay = q["deniedFull"] * (1 - win) * (1 - clear) * safe
    clean = clean * safe
    grip = np.maximum(clean, win)
    if long:
        grip = np.maximum(grip, safe * recovered)
    # A win is worth more than a clear. Temporary disruption alone is worth little.
    base = (
        0.72 * (own - them)
        + 0.26 * own
        + 0.35 * moving
        + 0.68 * clean
        + 0.52 * win
        + 0.33 * clear
        + 0.10 * delay
        + later * safe
        - 0.80 * risk
        - 0.23 * q["reversals"]
        - 0.008 * q["jerk"]
        + 2 * (goal > 0)
        - 5 * (goal < 0)
    )
    aux = np.stack([base, own, them, moving, clean, win, clear, delay, risk, q["reversals"], goal], -1)
    pairs = []
    for j in (0, -1):
        diff = aux - aux[:, [j]]
        if conditional:
            # A clean win on this same continuation is the opportunity cost.
            saved = grip[:, [j]]
            failed = (1 - q["deniedFull"][:, [j]]) * (1 - saved)
            run = q["pastBlade"][:, [j]] * failed
            diff[..., 0] += 0.79 * run * (clear + win) - 0.95 * saved * (1 - grip)
        pairs.append(diff)
    label = 0.5 * (pairs[0] + pairs[1])
    label[:, 0] = 0
    return label[:, :-1].astype("f")


def emphasis(route):
    """One start's combined sampling weight is one across both durations."""
    index = {}
    for row in route:
        prev = index.setdefault(int(row[-1]), row)
        if not np.array_equal(prev, row):
            raise ValueError("Different histories at the same start")
    idx = route[:, -1]
    _, rev, num = np.unique(idx, return_counts=True, return_inverse=True)
    return (1.0 / num[rev]).astype("f")


def passes(r):
    if not r["n"] or r["active"] < 10:
        return False
    b, c = r["before"], r["after"]
    clean = c["clean"] - b["clean"]
    rescue = c["wonFull"] + c["clearedFull"] - b["wonFull"] - b["clearedFull"]
    return bool(
        clean >= 0
        and rescue >= 0
        and clean + rescue > 0
        and r["margin"] > 0
        and c["own"] >= b["own"]
        and c["moving"] >= b["moving"]
        and c["ga"] <= b["ga"]
        and c["reversals"] <= b["reversals"] + 0.1 * r["active"]
    )


def train(a):
    quick, src = takeback.read_tables(a.short, False, a.preview)
    full, dst = takeback.read_tables(a.long, True, a.preview)
    if src["models"] != dst["models"] or src["seed"] != dst["seed"]:
        raise ValueError("Different opponents or draws")

    def tensor(v):
        return torch.as_tensor(v, device=a.device)

    def combine(k):
        return np.concatenate([quick[k], full[k]])

    route = combine("route")
    train, held = d.partitions(route)
    if not train.any() or (a.preview and held.any()) or (not a.preview and not held.any()):
        raise ValueError("Wrong practice split")
    if not np.all(train | held):
        raise ValueError("Unexpected inspected start")
    n = len(quick["route"])
    weight = tensor(emphasis(route))
    count, steps = (2, 15) if a.preview else (8, 490)
    report = {}
    for name, condition in (("same", False), ("relative", True)):
        labels = np.concatenate(
            [targets(q["scores"], long, condition) for long, q in enumerate([quick, full])]
        )
        lesson = rating.Lesson(
            tensor(combine("x")),
            tensor(combine("choices")),
            tensor(labels),
            tensor(route[:, 0]),
            tensor(train),
            SEED,
        )
        lesson.fit(count, steps, weight)
        moves = rating.choices(lesson.rate(), 0.06, 0.70)[0].cpu().numpy()
        scope = train if a.preview else held
        choice = moves[n:]
        score = takeback.compare(full, choice, scope[n:])
        score["passed"] = all(passes(score[k]) for k in ("first", "second"))
        sub = {}
        for key, mask in (("original", full["translated"] == 0), ("relocated", full["translated"] != 0)):
            sub[key] = d.long_summary(full["scores"], choice, full["changes"], scope[n:] & mask)
        report[name] = dict(
            long=score,
            subsets=sub,
            short=d.summary(quick["scores"], moves[:n], quick["changes"], scope[:n]),
        )
        for k in ("first", "second"):
            r = score[k]
            print(
                name,
                k,
                r["n"],
                r["active"],
                r["margin"],
                *[
                    r["after"][f]
                    for f in ("own", "moving", "clean", "wonFull", "clearedFull", "ga", "reversals")
                ],
                passes(r),
                flush=True,
            )
    cfg = dict(
        lesson=RULE,
        actions=d.ACTIONS,
        count=count,
        steps=steps,
        seed=SEED,
        threshold=0.06,
        penalty=0.70,
        duration=rake.Follow.length,
        horizon=repoke.HORIZON,
        short=src,
        practice=dst,
        config=lesson.config,
        criteria=score,
        passed=score["passed"] and not a.preview,
    )
    with a.report.open("x", encoding="utf-8") as f:
        json.dump(dict(cfg=cfg, results=report), f, indent=2, allow_nan=False)
    if cfg["passed"]:
        weights = lesson.pack("deny")
        ix = np.flatnonzero(scope[n:])
        cpu = rating.unpack(weights, "deny", cfg)(full["x"][ix], full["choices"][ix])[0].numpy()
        if not np.array_equal(cpu, choice[ix]):
            raise ValueError("Choice changes on CPU")
        with a.out.open("xb") as f:
            np.savez_compressed(f, **weights, denycfg=np.frombuffer(json.dumps(cfg).encode(), "u1"))
    print("exported", cfg["passed"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("short", "long", "report", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    train(p.parse_args())
