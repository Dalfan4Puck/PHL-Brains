"""Fit a wrist to retain the next touch or interrupt an attack, comparing two possession labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from phl_brains.ctu.protocol import timing
from . import (
    carryover,
    crossing,
    deflect,
    glide,
    glidefit,
    native,
    pool,
    reach,
    returnstroke,
    run,
    strikepath,
    tipcast,
    trajectory,
)

VERSION = "recent-contact-1"
COLUMNS = trajectory.EVENTS + glidefit.MORE
LEGS = ("fresh", "restored")


def role(belief):
    if (
        belief.ndim != 2
        or belief.shape[1] < 3
        or not np.all((belief[:, :3] >= 0) & (belief[:, :3] <= 1))
        or not np.allclose(belief[:, :3].sum(1), 1, atol=1e-4)
    ):
        raise ValueError("Missing learned ownership")
    return np.where(belief[:, 1] > belief[:, 2], "carrier", "defender")


def rank(pred, valid, urgent, minimum, penalty, *, longer=False):
    if (
        pred.ndim != 4
        or not len(pred)
        or not np.isfinite([minimum, penalty]).all()
        or min(minimum, penalty) < 0
        or pred.shape[2:] != (deflect.N, 12 + len(COLUMNS) + (2 if longer else 0))
        or pred.shape[1:3] != valid.shape
        or valid.dtype != np.bool_
        or not valid[:, 0].all()
        or urgent.shape != (len(valid),)
        or urgent.dtype != np.bool_
        or not np.isfinite(pred).all()
    ):
        raise ValueError("Invalid choice table")
    d = {k: pred[..., 12 + i] for i, k in enumerate(COLUMNS)}
    # Longer effects dominate the mere fact of touching the puck. Allow
    # more separation from the blade on a last-ditch clearance.
    u = urgent[None, :, None].astype("f")
    outcome = (
        0.28 * (d["own"] - d["theirs"])
        + 0.68 * d["margin"]
        + 0.37 * d["moving"]
        + 0.14 * d["speedOwn"]
        + 0.08 * d["follow"]
        - 0.1 * d["battle"]
        - 0.085 * d["frozen"]
        - 0.56 * d["bad"]
        + 0.18 * d["exact"]
        + (0.08 + 0.64 * u) * d["clear"]
        + (0.06 + 0.28 * u) * d["safe"]
        - (0.95 - 0.85 * u)
        * (0.18 * d["race"] + 0.18 * d["away"] + 0.10 * d["rush"] + 0.08 * d["slip"] + 0.07 * d["gap"])
    )
    if longer:
        # Predict the *change* to both clocks from this request. Finishing a
        # takeaway with the puck matters more than scattering it into open ice.
        outcome += 1.10 * (pred[..., -2] - pred[..., -1]) + 0.55 * pred[..., -2]
    gain = outcome.mean(0) - penalty * outcome.std(0)
    best = np.where(valid, gain, -np.inf).argmax(1)
    predicted = gain[np.arange(len(best)), best]
    return np.where(predicted > minimum, best, 0), predicted


def choices(q, previous, idx, scores):
    """Eased commands, not the old abrupt handoff, for the reversal count."""
    n = len(idx)
    rows = np.arange(n)
    old = q["prior"]
    last = np.where((q["tick"] < 2)[:, None], old, previous)
    original = q["keys"][rows, :, q["seat"], 5:8]
    selected = original.copy()
    for j in np.flatnonzero(idx):
        selected[j] = deflect.commands(q, j)[idx[j]]
        for i in range(3, native.HORIZON):
            selected[j, i] = returnstroke.ease(selected[j, i - 2], selected[j, i - 1], original[j, i])
        if not strikepath.compatible(last[j], old[j], selected[j, :3]):
            raise ValueError("Infeasible action")
    phases = np.asarray([[timing(i + k) for k in range(native.HORIZON)] for i in range(3)])
    steps = (phases.cumsum(1) - phases)[q["tick"] % 3]

    def count(keys, total):
        r = np.diff(np.concatenate((last[:, None], old[:, None], keys), axis=1)[:, :, 1:], axis=1)
        a, b = r[:, :-1], r[:, 1:]
        return ((a * b < 0) & (np.minimum(abs(a), abs(b)) > 3)).any(2) & (steps < total[:, None])

    end = scores[:, :, glide.FIELDS.index("last")]
    return np.stack(
        [count(original, end[:, 0]), count(selected, end[rows, idx]), count(original, end[:, -1])], 1
    )


def table(y, decision, urgent, snaps):
    def summary(z, s):
        def feature(k):
            return z[:, glide.FIELDS.index(k)]

        def total(k):
            return int(feature(k).sum())

        def seconds(k):
            return round(float((feature(k) * feature("last")).sum(dtype="f8")) * 0.01, 5)

        return dict(
            own=seconds("own"),
            rival=seconds("theirs"),
            moving=seconds("speedOwn"),
            lateMoving=total("moving"),
            lateMargin=total("margin"),
            lateRival=total("hazard"),
            away=total("away"),
            race=total("race"),
            runaway=total("rush"),
            touch=total("ownHit"),
            check=total("exact"),
            clear=total("clear"),
            beatenClear=int(feature("clear")[urgent].sum()),
            follow=total("follow"),
            reversals=int(s.sum()),
            frozen=seconds("frozen"),
            danger=int(np.rint((feature("bad") * np.minimum(feature("last"), 10)).sum())),
            gf=int((feature("ended") > 0).sum()),
            ga=int((feature("ended") < 0).sum()),
        )

    j = np.arange(len(y))
    chosen = y[j, decision]
    change = chosen[:, glide.FIELDS.index("margin")] - y[:, 0, glide.FIELDS.index("margin")]
    return dict(
        n=len(j),
        changed=int((decision > 0).sum()),
        gains=int((change > 0).sum()),
        losses=int((change < 0).sum()),
        original=summary(y[:, 0], snaps[:, 0]),
        chosen=summary(chosen, snaps[:, 1]),
        repeat=summary(y[:, -1], snaps[:, 2]),
    )


def passed(card, seat):
    if seat not in strikepath.ROLES:
        raise ValueError("Unknown seat")
    new = card["chosen"]
    if card["changed"] < 10:
        return False
    for tag in ("original", "repeat"):
        v = card[tag]
        if (
            new["ga"] > v["ga"]
            or new["gf"] - new["ga"] < v["gf"] - v["ga"]
            or new["danger"] > v["danger"]
            or new["reversals"] > v["reversals"]
            or new["lateMargin"] < v["lateMargin"]
        ):
            return False
        if seat == "carrier":
            if (
                new["lateMargin"] <= v["lateMargin"]
                or new["moving"] <= v["moving"]
                or new["race"] > v["race"]
                or new["away"] > v["away"]
            ):
                return False
        elif (
            new["lateMargin"] + new["lateRival"] <= v["lateMargin"] + v["lateRival"]
            and new["beatenClear"] <= v["beatenClear"]
        ):
            return False
    return True


def fetch(a):
    with np.load(a.source, allow_pickle=False) as f, np.load(a.ages, allow_pickle=False) as h:
        if (
            h["source"].item() != run.digest(a.source)
            or h["history"].item() != run.digest(a.history)
            or len(f["tick"]) != 7417
            or not np.isin(f["route"][:, 0], pool.GROUPS["learn"]).all()
        ):
            raise ValueError("Wrong practice")
        ages = h["age"]
        q = {k: f[k] for k in ("tick", "raw", "route", "prior", "keys", "seat", "who", "pred")}
    values, drift, ok = carryover.load_rows(q, a.folder, ages, True, deflect.ACTIONS)
    spec = dict(
        source=run.digest(a.source),
        ages=run.digest(a.ages),
        attempts=len(ok),
        kept=int(ok.sum()),
        lost=int((~np.isfinite(drift)).sum()),
        preview=False,
    )
    scores = values[ok]
    ids = np.flatnonzero(ok)
    sample = {k: v[ok] for k, v in q.items()}
    sample["indices"] = ids
    return sample, carryover.controls(scores), spec


def train(a):
    q, (real, fresh), spec = fetch(a)
    games = q["route"][:, 0]
    hold = games % 7 == 0
    if set(games[hold]) != {7, 14, 21, 28, 35} or set(games) != set(pool.GROUPS["learn"]):
        raise ValueError("Need all source games")
    n = len(games)
    print("Practice", spec, int(hold.sum()), flush=True)
    order = q["keys"][np.arange(n), 0, q["seat"]]
    response = reach.load_motion(a.motion, "cpu")
    x, k, _, valid, previous, uncertain, state = crossing.inputs(a, q, order, response, aligned=True)
    pos = role(q["pred"])
    urgent = trajectory.behind(q["raw"]) & (pos == "defender")
    reports = {}
    for tag, y in zip(LEGS, (fresh, real), strict=True):
        t = [glidefit.train_labels(q["raw"], q["seat"], y, reference) for reference in (0, -1)]
        cfg, params, pred = trajectory.fit(x, k, (t[0] + t[1]) * 0.5, games, ~hold, a)
        idx, _ = rank(pred, valid, urgent, a.minimum, a.penalty)
        paths = [trajectory.assess(target[hold], pred.mean(0)[hold]) for target in t]
        forecast = all(trajectory.passed(z) for z in paths)
        snaps = choices(q, previous, idx, real)
        by = {}
        for name, mask in (("fit", ~hold), ("check", hold)):
            fields = {}
            for i, side in enumerate(strikepath.ROLES):
                take = mask & (pos == side)
                result = table(real[take], idx[take], urgent[take], snaps[take])
                result["uncertain"] = int((take & uncertain & (idx > 0)).sum())
                result["misread"] = int((take & (q["who"] != i + 1) & (idx > 0)).sum())
                result["accepted"] = forecast and passed(result, side)
                fields[side] = result
                print(
                    tag,
                    name,
                    side,
                    result["accepted"],
                    result["n"],
                    result["changed"],
                    *[
                        [
                            v[p]
                            for p in ("lateMargin", "moving", "beatenClear", "danger", "reversals", "ga")
                        ]
                        for v in (result["original"], result["chosen"], result["repeat"])
                    ],
                    flush=True,
                )
            by[name] = fields
        reports[tag] = dict(roles=by, paths=paths, forecast=forecast)
    cards = reports["restored"]["roles"]["check"]
    roles = [k for k in strikepath.ROLES if cards[k]["accepted"]]
    settings = dict(
        version=VERSION,
        config=cfg,
        practice=spec,
        minimum=a.minimum,
        penalty=a.penalty,
        steps=a.steps,
        seed=a.seed,
        count=a.count,
        motion=run.digest(a.motion),
        actions=deflect.ACTIONS.tolist(),
        roles=roles,
        forecast=reports["restored"]["forecast"],
        lesson="restored",
        criteria=cards,
        **state,
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(settings=settings, results=reports), f, indent=2, allow_nan=False)
    if roles:
        with a.out.open("xb") as f:
            np.savez_compressed(
                f, **params, travelcfg=np.frombuffer(json.dumps(settings, sort_keys=True).encode(), "u1")
            )
    print("Practice roles", roles, flush=True)


class Active(returnstroke.Blend):
    def proposal(self, o, one, three, belief, last, old, request):
        if not crossing.permitted(o, belief)[0] or role(belief)[0] not in self.roles:
            return None
        return self.decide(o, one, three, belief, last, old, request, (self.t - 1) % 3)


def reader(f, cfg, estimate, response):
    longer = cfg.get("version", VERSION) == "next-second-1"
    screen = passed
    if longer:
        from . import aftertouch

        screen = aftertouch.qualified
    if cfg["lesson"] != "restored" or cfg["roles"] != [
        s for s in strikepath.ROLES if screen(cfg["criteria"][s], s)
    ]:
        raise ValueError("Unqualified resumed wrist")
    other = tipcast.read(f, cfg["othercfg"])

    @torch.inference_mode()
    def act(o, one, three, belief, last, old, ask, phase):
        x, k, _, valid, plans = crossing.encode(
            o, one, three, belief, last, old, ask, response, other, phase=np.array([phase])
        )
        urgent = trajectory.behind(o) & (role(belief) == "defender")
        idx, gain = rank(estimate(x, k), valid, urgent, cfg["minimum"], cfg["penalty"], longer=longer)
        return int(idx[0]), float(gain[0]), plans[0, idx[0]]

    return tuple(cfg["roles"]), act, Active


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in "source folder history ages motion other report out".split():
        p.add_argument(key, type=Path)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--minimum", type=float, default=0.108)
    p.add_argument("--penalty", type=float, default=0.63)
    p.add_argument("--seed", type=int, default=472518)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    train(a)
