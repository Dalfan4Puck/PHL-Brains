"""Ease a trained wrist back into the next ordinary request after a three-step touch."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from research.mentor import student
from . import deflect, glide, native, run, strikepath, trajectory

OPTIONS = ("original", "fast", "braked")
TIME = 9


def ease(last, old, wanted):
    """Follow the current request. No future request is available to plan the turn."""
    # Roll is a discrete notch. Pitch and yaw share a change-of-rate budget.
    new = np.clip(wanted, old - student.LIMIT, old + student.LIMIT)
    limits = student.LIMIT[1:]
    speed = (old[1:] - last[1:]) / limits
    target = (new[1:] - old[1:]) / limits
    delta = target - speed
    factor = min(1.0, 0.70 / max(1e-5, float(np.linalg.norm(delta))))
    rate = (speed + factor * delta) * limits
    previous = old[1:] - last[1:]
    reverse = (previous * rate < 0) & (abs(previous) > 3) & (abs(rate) > 2.75)
    if factor < 1 or reverse.any():
        rate[reverse] = np.copysign(2.75, rate[reverse])
        new[1:] = np.clip(old[1:] + rate, student.LO[1:], student.HI[1:])
    return new


def orders(q, j):
    idx = int(q["chosen"][j])
    if not 1 <= idx < deflect.N:
        raise ValueError("Only changed interventions")
    base = deflect.commands(q, j)
    selected = base[idx].copy()
    if not strikepath.compatible(q["previous"][j], q["prior"][j], selected[:3]):
        raise ValueError("Incompatible wrist")
    for k in range(3, 3 + TIME):
        selected[k] = ease(selected[k - 2], selected[k - 1], base[0, k])
    return np.stack([base[0], base[idx], selected])


def prepare_subset(source, history, rows, chosen, metadata, out):
    with np.load(source, allow_pickle=False) as f, np.load(history, allow_pickle=False) as before:
        if before["contact"].item() != run.digest(source):
            raise ValueError("Mismatched preceding views")
        if not len(rows) or len(rows) != len(chosen) or len(np.unique(rows)) != len(rows):
            raise ValueError("Need a unique affected set")
        q = {
            k: f[k][rows]
            for k in (
                "keys",
                "tick",
                "seat",
                "disk",
                "rig",
                "raw",
                "prior",
                "aim",
                "truthX",
                "route",
                "x",
                "who",
            )
        }
        q.update(previous=before["previous"][rows], chosen=chosen, original=rows)
    metadata.update(source=run.digest(source), history=run.digest(history))
    q["definition"] = np.frombuffer(json.dumps(metadata, sort_keys=True).encode(), "u1")
    print(
        "Changed",
        len(rows),
        "by practice split",
        np.bincount((q["route"][:, 0] % 7 == 0).astype(int)),
        flush=True,
    )
    for j in range(len(rows)):
        orders(q, j)
    with out.open("xb") as f:
        np.savez(f, **q)


@torch.inference_mode()
def contested(a):
    q, _, spec = trajectory.gather(a.source, a.folder)
    with np.load(a.player, allow_pickle=False) as f:
        cfg = json.loads(f["settings"].tobytes())["travel"]
        if cfg["version"] != trajectory.VERSION or cfg["practice"]["source"] != spec["source"]:
            raise ValueError("Wrong motion model")
        roles, propose, _ = strikepath.read(f, cfg)
    with np.load(a.source, allow_pickle=False) as raw, np.load(a.history, allow_pickle=False) as prev:
        b = raw["pred"][q["indices"]]
        last = prev["previous"][q["indices"]]
    if "carrier" not in roles:
        raise ValueError("No carrier")
    raw = q["raw"]
    ids = np.zeros(len(raw), "i")
    # Use the same observed role and the same availability as the player.
    for j in range(len(raw)):
        o = raw[j : j + 1]
        if q["tick"][j] < 3 or strikepath.role(o, b[j : j + 1]) != "carrier":
            continue
        ask = q["keys"][j, :1, int(q["seat"][j])]
        k, _, plan = propose(o, q["prior"][j : j + 1], ask)
        if k and strikepath.compatible(last[j], q["prior"][j], plan):
            ids[j] = k
    info = dict(
        kind="contested",
        player=run.digest(a.player),
        available=len(ids),
        check=int((q["route"][:, 0] % 7 == 0).sum()),
    )
    keep = ids > 0
    prepare_subset(a.source, a.history, q["indices"][keep], ids[keep], info, a.out)


def counts(q, scores, rows):
    chosen = scores[rows]

    def view(key):
        return chosen[:, :, glide.FIELDS.index(key)]

    tick = view("last")
    snap = np.zeros((len(rows), 4), "i")
    jerk = np.zeros((len(rows), 4), "f")
    start = np.r_[0, np.cumsum([3, 4, 3] * 4)[:-1]]
    for i, row in enumerate(rows):
        moves = orders(q, row)[[0, 1, 2, 0]]
        lead = np.stack([q["previous"][row], q["prior"][row]])
        ask = np.concatenate([np.broadcast_to(lead, (4, 2, 3)), moves], axis=1)
        rate = np.diff(ask[:, :, 1:], axis=1)
        x, y = rate[:, :-1], rate[:, 1:]
        mask = start[None] < tick[i, :, None]
        snap[i] = (((x * y < 0) & (np.minimum(abs(x), abs(y)) > 3)).any(2) & mask).sum(1)
        jerk[i] = (np.linalg.norm(x - y, axis=2) * mask).sum(1)
    group = {}
    for col, name in enumerate(OPTIONS + ("repeat",)):

        def total(k):
            return round(float((view(k)[:, col] * tick[:, col]).sum(dtype="f8") * 0.01), 6)

        group[name] = dict(
            n=len(rows),
            snaps=int(snap[:, col].sum()),
            jerk=round(float(jerk[:, col].sum()), 2),
            margin=round(total("own") - total("theirs"), 6),
            moving=total("speedOwn"),
            danger=round(
                float((view("bad")[:, col] * np.minimum(10, tick[:, col])).sum(dtype="f8") * 0.01), 6
            ),
            gf=int((view("ended")[:, col] > 0).sum()),
            ga=int((view("ended")[:, col] < 0).sum()),
            follow=int(view("follow")[:, col].sum()),
            frozen=total("frozen"),
            **{k: int(view(k)[:, col].sum()) for k in ("away", "race", "rush", "hazard")},
            lastMoving=int(view("moving")[:, col].sum()),
            lastMargin=int(view("margin")[:, col].sum()),
        )
    return group


def better(table, kind):
    new = table["braked"]
    check = kind == "open"
    if new["n"] < 10 or new["snaps"] >= table["fast"]["snaps"]:
        return False
    for tag in ("original", "repeat"):
        base = table[tag]
        if new["snaps"] > base["snaps"] or new["gf"] - new["ga"] < base["gf"] - base["ga"]:
            return False
        if check:
            if (
                new["lastMargin"] <= base["lastMargin"]
                or new["lastMoving"] <= base["lastMoving"]
                or new["away"] > base["away"]
                or new["race"] > base["race"]
            ):
                return False
        elif (
            new["margin"] <= base["margin"]
            or new["moving"] <= base["moving"]
            or new["danger"] > base["danger"]
        ):
            return False
    return True


def report(a):
    with np.load(a.source, allow_pickle=False) as f:
        q = dict(f)
    spec = json.loads(q["definition"].tobytes())
    n = len(q["chosen"])
    scores = np.zeros((n, 4, len(glide.FIELDS)), "f")
    drift = np.full(n, np.inf)
    seen = np.zeros(n, bool)
    for p in sorted(a.folder.glob("part-*/b-*.npz")):
        with np.load(p, allow_pickle=False) as f:
            sel = f["ids"]
            batch = np.r_[sel, f["lost"]]
            if (
                len(np.unique(batch)) != len(batch)
                or (batch < 0).any()
                or (batch >= n).any()
                or seen[batch].any()
            ):
                raise ValueError("Repeated or invalid order")
            if (
                not np.array_equal(f["options"], OPTIONS)
                or not np.array_equal(f["fields"], glide.FIELDS)
                or any(not np.array_equal(q[k][sel], f[k]) for k in ("tick", "route"))
            ):
                raise ValueError("Mismatched replay")
            scores[sel] = f["scores"]
            drift[sel] = f["drift"]
            seen[batch] = True
    if not seen.all() or not np.isfinite(scores).all():
        raise ValueError("Incomplete comparison")
    points = deflect.points(scores[:, :, : len(deflect.FIELDS)])
    repeat = np.linalg.norm(points[:, 0, :, :3] - points[:, -1, :, :3], axis=-1)
    goals = scores[..., glide.FIELDS.index("ended")]
    ok = (
        (drift <= 0.01) & (repeat[:, 2] <= 0.03) & (repeat[:, 3] <= 0.12) & (goals[:, 0] == goals[:, -1])
    )
    check = q["route"][:, 0] % 7 == 0
    data = dict(policy=spec, subset=run.digest(a.source), lost=int((~np.isfinite(drift)).sum()))
    for name, mask in (("training", ~check), ("check", check)):
        expected = spec["check"] if name == "check" else spec["available"] - spec["check"]
        rows = np.flatnonzero(mask & ok)
        table = counts(q, scores, rows)
        base = np.flatnonzero(mask & ~ok & np.isfinite(drift))
        aux = dict(
            attempted=int(mask.sum()),
            excluded=int((mask & ~ok).sum()),
            unchanged=expected - int(mask.sum()),
            total=expected,
            mislabeled=int((q["who"][rows] != 1).sum()),
            accepted=better(table, spec["kind"]),
            results=table,
            omitted=counts(q, scores, base),
            wrongRole=counts(q, scores, rows[q["who"][rows] != 1]),
        )
        data[name] = aux
        print(name, aux["attempted"], len(rows), aux["mislabeled"], aux["accepted"])
        for k, v in table.items():
            print(
                k,
                *[
                    v[vx]
                    for vx in (
                        "snaps",
                        "margin",
                        "moving",
                        "danger",
                        "gf",
                        "ga",
                        "lastMargin",
                        "lastMoving",
                        "away",
                        "race",
                        "follow",
                    )
                ],
            )
    with a.out.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


class Blend(strikepath.Stroke):
    """Choose a learned touch. Follow the live ordinary wrist during the return."""

    def reset(self):
        super().reset()
        self.recovery = 0

    def proposal(self, o, one, three, belief, last, old, request):
        if self.roles == ("open",):
            if (self.t - 1) % 3 or not glide.active(o, belief)[0]:
                return None
            return self.decide(o, last, old, request)
        return super().proposal(o, one, three, belief, last, old, request)

    def act(self, o, one, three, belief, prior, request):
        last = self.before
        pending = bool(self.left)
        if self.recovery:
            # Do not begin another stroke on the first nine requests back.
            self.off = max(self.off, self.recovery + 1)
        result = super().act(o, one, three, belief, prior, request)
        if self.output[0]:
            if not self.left:
                self.recovery = TIME
            return result
        if pending and not self.left:
            # An interrupted move hands back control on this request.
            self.recovery = TIME
        if self.recovery:
            self.recovery -= 1
            key = ease(last, self.before, request[0, 5:8])
            changed = not np.array_equal(key, request[0, 5:8])
            if changed:
                result = request.copy()
                result[0, 5:8] = key
                self.count += 1
            self.output = [
                float(-20 - self.k),
                self.gain,
                float(3 + TIME - self.recovery),
                float(changed),
            ]
        return result


def checked(data, kind):
    if (
        data["policy"]["kind"] != kind
        or not data["check"]["accepted"]
        or not better(data["check"]["results"], kind)
    ):
        raise ValueError("Failed the physical return check")
    return data["check"]["results"]


def equip(a):
    comparison = json.loads(a.report.read_bytes())
    kind = "open" if a.base is not None else "contested"
    card = checked(comparison, kind)
    trial = comparison["policy"]
    if trial["player"] != run.digest(a.player) or comparison["subset"] != run.digest(a.subset):
        raise ValueError("Wrong trial or wrist")
    with np.load(a.subset, allow_pickle=False) as f:
        if json.loads(f["definition"].tobytes()) != trial:
            raise ValueError("Different conditions")
    with np.load(a.base or a.player, allow_pickle=False) as f:
        data = dict(f)
    cfg = json.loads(data.pop("settings").tobytes())
    if kind == "contested":
        skill = cfg["travel"]
        if (
            skill["version"] != trajectory.VERSION
            or "carrier" not in skill["roles"]
            or skill["practice"]["source"] != trial["source"]
            or "ease" in skill
        ):
            raise ValueError("Wrong pressure model")
        skill["roles"] = ["carrier"]
    else:
        if set(cfg) & {"travel", "deny", "motionGuide", "swing", "pull", "spar", "release"}:
            raise ValueError("Use an ordinary wrist")
        with np.load(a.player, allow_pickle=False) as f:
            weights = dict(f)
        skill = json.loads(weights.pop("stridecfg").tobytes())
        if (
            a.motion is None
            or skill["base"] != run.digest(a.base)
            or skill["motion"] != run.digest(a.motion)
            or skill["practice"]["source"] != trial["source"]
            or skill["history"] != trial["history"]
            or not skill["mechanics"]
            or any(not k.startswith("travel.") for k in weights)
        ):
            raise ValueError("Unrelated opening, base, mechanics or motion")
        with np.load(a.motion, allow_pickle=False) as f:
            weights.update({k: f[k] for k in f if k.startswith("motion.")})
            skill["response"] = json.loads(f["motioncfg"].tobytes())
        if set(weights) & set(data) or not all(np.isfinite(z).all() for z in weights.values()):
            raise ValueError("Invalid weights")
        data.update(weights)
        skill.update(file=trial["player"], roles=["open"], forecast=True)
        cfg["travel"] = skill
    skill["ease"] = dict(kind=kind, results=card, report=run.digest(a.report))
    strikepath.read(data, skill)
    with a.out.open("xb") as f:
        np.savez_compressed(
            f, settings=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"), **data
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    make = sub.add_parser("prepare")
    for key in ("source", "folder", "history", "player", "out"):
        make.add_argument(key, type=Path)
    test = sub.add_parser("report")
    for key in ("source", "folder", "out"):
        test.add_argument(key, type=Path)
    trial = sub.add_parser("play")
    trial.add_argument("source", type=Path)
    trial.add_argument("dest", type=Path)
    trial.set_defaults(seed=21461, start=0, count=999999, resume=False, shard=0, parts=1)
    wear = sub.add_parser("equip")
    for key in ("player", "subset", "report", "out"):
        wear.add_argument(key, type=Path)
    wear.add_argument("--base", type=Path)
    wear.add_argument("--motion", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        contested(args)
    elif args.mode == "play":
        native.trials(args, OPTIONS, orders, glide.FIELDS, glide.assess)
    elif args.mode == "report":
        report(args)
    elif args.mode == "equip":
        equip(args)
