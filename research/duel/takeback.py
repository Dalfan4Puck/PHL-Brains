"""Keep a likely recovery and learn when to risk a clearing stroke.

The two simulation lengths provide complementary targets. No game index,
true carrier, future puck location or rival command is available on ice.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import denial, mind, rake, rating, relief, repoke

VERSION = "keep-the-reach-1"
EARLY = "held pastBlade earlyHit deniedFull wonFull clearedFull earlyClean snap".split()
LATE = "recovered clean threat goalAgainst".split()
TIME = "own them moving laterOwn laterThem laterMoving danger laterDanger jerk".split()
LABELS = EARLY + LATE + TIME
P = len(EARLY + LATE)
N = len(denial.ACTIONS)


def targets(y, long):
    """Provide a mask separately for each measured target. Never fabricate a later result."""
    fields = repoke.FIELDS if long else denial.FIELDS
    if y.shape[1:] != (N + 1, len(fields)):
        raise ValueError("Expected ordinary, six choices and an ordinary repeat")
    q = {name: y[..., j] for j, name in enumerate(fields)}
    clock = q["clock"] * 0.01
    # Separate disjoint time windows. Early rushes use controlled carries.
    # The later danger count includes uncontrolled fast pucks at our goal.
    v = {k: q[k] for k in ("pastBlade", "earlyHit", "deniedFull", "wonFull", "clearedFull")}
    v.update(
        earlyClean=q["earlyClean"] if long else q["clean"],
        snap=(q["reversals"] > 0).astype("f"),
        danger=q["dangerousTicks"] * 0.01,
        jerk=q["jerk"] * 0.1,
    )
    for k in ("own", "them", "moving"):
        v[k] = clock * q[k]
    if long:
        v.update(
            recovered=q["recovered"],
            clean=q["clean"],
            threat=q["nearRisk"],
            goalAgainst=(q["goal"] < 0).astype("f"),
            laterDanger=q["laterRisk"] * 0.01,
        )
        for k in ("own", "them", "moving"):
            later = "later" + k.capitalize()
            v[later] = q[later] * 0.01
            v[k] = v[k] - v[later]
    else:
        v["held"] = q["held"]
    z = np.zeros((*y.shape[:2], len(LABELS)), "f")
    valid = np.zeros(len(LABELS), "f")
    for k, a in v.items():
        i = LABELS.index(k)
        valid[i] = 1
        z[..., i] = a
    if not np.isfinite(z).all() or z.min() < -0.0001 or z[..., :P].max() > 1:
        raise ValueError("Invalid recovery labels")
    z[:, 0] = (z[:, 0] + z[:, -1]) * 0.5
    return z[:, :-1].clip(min=0), np.broadcast_to(valid, (len(z), len(valid))).copy()


def read_tables(folder, long, preview):
    fs = repoke.FIELDS if long else denial.FIELDS
    raw, info = rating.practice(
        folder,
        fs,
        denial.ACTIONS,
        total=denial.TOTAL,
        expected=(N + 1, len(fs)),
        preview=preview,
        extra=("step", "choices", "side", "translated"),
        horizon=repoke.HORIZON if long else relief.HORIZON,
    )
    if (
        len(info["models"]) != 7
        or info["models"][-1] != "defender"
        or raw["x"].shape[1:] != (159,)
        or raw["choices"].shape[1:] != (N, 50)
    ):
        raise ValueError("Not a defender follow-through")
    fit, check = denial.partitions(raw["route"])
    keep = fit if preview else (fit | check)
    ok = (denial.repeat_long if long else denial.clean)(raw["scores"], raw["drift"]) & keep
    info.update(fit=int((ok & fit).sum()), check=int((ok & check).sum()))
    return {k: v[ok] for k, v in raw.items()}, info


class Contest(nn.Module):
    """Forecast absolute outcomes and learn paired differences with the same heads."""

    def __init__(self, inputs=159, options=50, width=80):
        super().__init__()
        self.state = nn.Sequential(
            nn.Linear(inputs, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.stroke = nn.Sequential(nn.Linear(options, width), nn.SiLU(), nn.Linear(width, width))
        self.head = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, len(LABELS)))

    def forward(self, x, key):
        v = self.stroke(key)
        h = self.state(x)[:, None, :].expand_as(v)
        return self.head(torch.cat([h, v, h * v], -1))


def units(pred):
    return torch.cat([pred[..., :P].sigmoid(), pred[..., P:]], -1)


def loss(raw, y, valid):
    p = F.binary_cross_entropy_with_logits(raw[..., :P], y[..., :P], reduction="none")
    cont = F.smooth_l1_loss(raw[..., P:], y[..., P:], beta=0.18, reduction="none")
    e = units(raw) - y
    diff = e[:, 1:] - e[:, :1]
    paired = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=0.20, reduction="none")
    direct = torch.cat([p, cont], -1)
    return ((direct.mean(1) + 0.65 * paired.mean(1)) * valid).sum() / valid.sum()


def decide(pred, protect=True, hold=None):
    """Use only estimates made from the player's own view."""
    q = {k: pred[..., j] for j, k in enumerate(LABELS)}
    own = q["own"] + q["laterOwn"]
    other = q["them"] + q["laterThem"]
    risk = q["threat"][:, :, :1]
    v = (
        0.46 * (own - other)
        + 0.23 * own
        + 0.31 * (q["moving"] + q["laterMoving"])
        + 0.30 * q["held"]
        + 0.42 * q["recovered"]
        + 0.26 * q["clean"]
        + (0.13 + 0.48 * risk) * q["deniedFull"]
        + 0.46 * q["wonFull"]
        + (0.32 + 0.44 * risk) * q["clearedFull"]
        - 0.60 * (q["danger"] + q["laterDanger"])
        - 4.7 * q["goalAgainst"]
        - 0.22 * q["snap"]
        - 0.07 * q["jerk"]
    )
    gain = v - v[:, :, :1]
    score = gain.mean(0) - 0.70 * gain.std(0, unbiased=False)
    snap = q["snap"].mean(0)
    score = score.masked_fill(snap > snap[:, :1] + 0.10, -torch.inf)
    best, key = score.max(1)
    enabled = best > 0.06
    if protect:
        if hold is None:
            hold = q["held"][:, :, 0].mean(0)
        if hold.shape != best.shape:
            raise ValueError("Need one ordinary forecast per decision")
        enabled &= hold < 0.35
        enabled &= q["pastBlade"][:, :, 0].mean(0) >= 0.25
    return torch.where(enabled, key, 0), best


def fits(x, key, y, valid, games, ids, args):
    xm, xs = rating.scale(x[ids])
    km, ks = rating.scale(key[ids].flatten(0, 1))
    x = rating.apply(x, xm, xs)
    key = rating.apply(key, km, ks)
    group, ix = torch.unique(games[ids], return_inverse=True)
    if len(group) < 5:
        raise ValueError("Need independent games")
    stats = {f"deny.{k}": v.cpu().numpy() for k, v in zip(("xm", "xs", "km", "ks"), (xm, xs, km, ks))}
    out = []
    for j in range(args.count):
        torch.manual_seed(args.seed + 149 * j)
        model = Contest().to(x.device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.105)
        weights = 0.25 + torch.empty(len(group), device=x.device).exponential_()[ix]
        draw = ids[torch.multinomial(weights, 144 * args.steps, replacement=True)].view(args.steps, -1)
        for k, i in enumerate(draw):
            if k == int(0.71 * args.steps):
                opt.param_groups[0]["lr"] = 0.0006
            error = loss(model(x[i], key[i]), y[i], valid[i])
            opt.zero_grad(set_to_none=True)
            error.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat(
                [units(model(x[a : a + 256], key[a : a + 256])) for a in range(0, len(x), 256)]
            )
            if not torch.isfinite(pred).all():
                raise ValueError("Invalid estimates")
            out.append(pred)
        stats.update(mind.arrays(model, "deny.%d." % j))
        print(j + 1, float(error.detach()), flush=True)
    return torch.stack(out), stats


def qualify(r):
    if r["n"] == 0 or r["active"] < 10:
        return False
    a, b = r["before"], r["after"]
    return bool(
        r["margin"] > 0
        and b["laterOwn"] > a["laterOwn"]
        and b["moving"] >= a["moving"]
        and b["deniedFull"] >= a["deniedFull"]
        and b["clean"] >= a["clean"]
        and b["wonFull"] + b["clearedFull"] >= a["wonFull"] + a["clearedFull"]
        and b["ga"] <= a["ga"]
        and b["gf"] - b["ga"] >= a["gf"] - a["ga"]
        and b["reversals"] <= a["reversals"] + 0.1 * r["active"]
    )


def compare(table, choice, subset):
    z = table["scores"]
    alt = z.copy()
    # When the learner declines to change the input, compare each control
    # to itself. The ordinary repeat is never offered as an extra move.
    alt[:, [0, -1]] = z[:, [-1, 0]]
    pair = [denial.long_summary(y, choice, table["changes"], subset) for y in (z, alt)]
    return dict(first=pair[0], second=pair[1], passed=all(qualify(r) for r in pair))


def reproduce(record, labels, cfg):
    # A separate diagnostic. Never relabel a failed forecasting trial.
    old = record["cfg"]
    if old.get("direct") or "ordinary" in old or "ordinary" in cfg:
        raise ValueError("Need the original estimate, without an additional model")
    for k in ("seed", "steps", "count", "horizon", "duration", "method", "practice", "short"):
        if old[k] != cfg[k]:
            raise ValueError("Changed fit")
    if old["practice"]["partial"] or old["short"]["partial"]:
        raise ValueError("Incomplete fit")
    if record["comparisons"] != labels:
        raise ValueError("Did not reproduce both practice comparisons")
    return all(qualify(labels["without"][k]) for k in ("first", "second"))


def train(a):
    short, src = read_tables(a.short, False, a.preview)
    long, dst = read_tables(a.long, True, a.preview)
    if src["models"] != dst["models"]:
        raise ValueError("Different opponents or physical models")
    rows = {int(r[-1]): r for r in short["route"]}
    if any(r[-1] in rows and not np.array_equal(r, rows[r[-1]]) for r in long["route"]):
        raise ValueError("Two games claim the same start")

    def t(z):
        return torch.as_tensor(z, device=a.device)

    def cat(k):
        return t(np.concatenate([short[k], long[k]]))

    s = targets(short["scores"], False)
    e = targets(long["scores"], True)
    y, valid = [t(np.concatenate(v)) for v in zip(s, e, strict=True)]
    games = cat("route")[:, 0]
    train = games % 7 != 0
    ids = torch.where(train)[0]
    pred, weights = fits(cat("x"), cat("choices"), y, valid, games, ids, a)
    clamped = pred.mean(0)
    hold = prior = None
    if a.chance:
        from . import winchance

        with np.load(a.chance, allow_pickle=False) as f:
            prior = json.loads(f["chancecfg"].tobytes())
            hold = winchance.read(f, prior)(cat("x")).to(a.device)
            weights.update({k: f[k] for k in f.files if k.startswith("deny.chance.")})
        # Leave action scores, their relative ordering and the ablation untouched.
        clamped[:, 0, LABELS.index("held")] = hold
    subset = train if a.preview else ~train
    if not subset.any():
        raise ValueError("Missing evaluation")
    scores = {}
    for k in ("held", "pastBlade", "goalAgainst", "threat", "clean", "snap"):
        j = LABELS.index(k)
        keep = subset & valid[:, j].bool()
        base = y[train & valid[:, j].bool(), 0, j].mean()
        if not keep.any():
            raise ValueError("Missing score")
        truth = y[keep, 0, j]
        scores[k] = dict(
            n=len(truth),
            observed=float(truth.mean()),
            prior=float(base),
            reference=float((base - truth).square().mean()),
            model=float((clamped[keep, 0, j] - truth).square().mean()),
        )
    verify = all(scores[k]["reference"] > scores[k]["model"] for k in ("held", "pastBlade"))
    selection = {}
    labels = {}
    focus = subset[len(short["route"]) :].cpu().numpy()
    for name, protect in [("full", True), ("without", False)]:
        offset = len(short["route"])
        ordinary = None if hold is None else hold[offset:]
        actions = decide(pred[:, offset:], protect, ordinary)[0].cpu().numpy()
        report = compare(long, actions, focus)
        for basis, mask in (
            ("natural", long["translated"] == 0),
            ("translated", long["translated"] != 0),
        ):
            report[basis] = compare(long, actions, focus & mask)
        labels[name] = report
        selection[name] = actions[focus]
        r = report["first"]
        if not r["n"]:
            raise ValueError("Missing long check")
        print(
            name,
            r["n"],
            r["active"],
            r["margin"],
            r["before"]["laterOwn"],
            r["after"]["laterOwn"],
            report["passed"],
            flush=True,
        )
    if a.trace is not None:
        with a.trace.open("xb") as f:
            ordinary = hold if hold is not None else clamped[:, 0, LABELS.index("held")]
            np.savez_compressed(
                f,
                route=long["route"][focus],
                **selection,
                hold=ordinary[offset:].cpu().numpy()[focus],
                beaten=clamped[offset:, 0, LABELS.index("pastBlade")].cpu().numpy()[focus],
            )
    ok = bool(labels["full"]["passed"] and verify and not a.preview)
    cfg = dict(
        method=VERSION,
        actions=denial.ACTIONS,
        labels=LABELS,
        count=a.count,
        seed=a.seed,
        steps=a.steps,
        horizon=repoke.HORIZON,
        duration=rake.Follow.length,
        practice=dst,
        short=src,
        passed=ok,
        config=dict(inputs=159, options=50, width=80),
    )
    if prior is not None:
        cfg["ordinary"] = prior
    if a.reproduce is not None:
        if a.preview:
            raise ValueError("A preview cannot verify an ice trial")
        ok = reproduce(json.loads(a.reproduce.read_bytes()), labels, cfg)
        cfg.update(direct=True, passed=ok, criteria=labels["without"])
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(cfg=cfg, ordinary=scores, comparisons=labels), f, indent=2, allow_nan=False)
    if ok:
        with a.out.open("xb") as f:
            np.savez_compressed(
                f, **weights, denycfg=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
            )
    print("passed", ok)


def read(f, cfg):
    if (
        cfg.get("method") != VERSION
        or cfg.get("labels") != LABELS
        or cfg["horizon"] != repoke.HORIZON
        or tuple(cfg["actions"]) != denial.ACTIONS
        or cfg["short"]["models"] != cfg["practice"]["models"]
        or cfg["short"]["partial"]
        or cfg["short"]["attempts"] != denial.TOTAL
        or not cfg["passed"]
        or cfg["count"] < 2
    ):
        raise ValueError("Expected a verified two-length policy")
    direct = cfg.get("direct", False)
    if direct and (
        "ordinary" in cfg or not all(qualify(cfg["criteria"][k]) for k in ("first", "second"))
    ):
        raise ValueError("Invalid direct comparison")
    models = []
    for i in range(cfg["count"]):
        net = Contest(**cfg["config"])
        net.load_state_dict({k: torch.from_numpy(f[f"deny.{i}." + k]) for k in net.state_dict()})
        models.append(net.eval())
    xm, xs, km, ks = [torch.from_numpy(f["deny." + k]) for k in ("xm", "xs", "km", "ks")]

    forecast = None
    if "ordinary" in cfg:
        from . import winchance

        forecast = winchance.read(f, cfg["ordinary"])

    @torch.inference_mode()
    def select(state, features):
        x = rating.apply(torch.from_numpy(state), xm, xs)
        k = rating.apply(torch.from_numpy(features), km, ks)
        predictions = torch.stack([units(m(x, k)) for m in models])
        hold = None if forecast is None else forecast(torch.from_numpy(state))
        return decide(predictions, protect=not direct, hold=hold)

    return select


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("short", "long", "report", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--seed", type=int, default=615120)
    p.add_argument("--chance", type=Path)
    p.add_argument("--trace", type=Path)
    p.add_argument(
        "--reproduce", type=Path, help="Verify the original fit to test direct selection on ice"
    )
    p.add_argument("--preview", action="store_true")
    p.add_argument("--steps", type=int, default=440)
    p.add_argument("--count", type=int, default=8)
    a = p.parse_args()
    if a.count < 2 or a.steps < 1 or (not a.preview and (a.steps != 440 or a.count != 8)):
        p.error("Only preview runs may shorten the fit")
    train(a)
