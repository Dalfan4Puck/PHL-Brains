"""Estimate the effect of short, closed-loop approaches from ordinary player views.

The old skating model predicts all eight first steps. For each proposal a
small network learns which of those differences matter in real CTU play
against a reacting wrist. Nothing from the practice outcome enters features.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import entry, mind, stride, scrimmage, outlet


def project(x, skate):
    """All directions are mirrored to the player's stick hand."""
    if x.ndim != 2 or x.shape[1] != 210:
        raise ValueError("Expected the approach features")
    # 53 geometry, five original skating keys, eleven possession estimates,
    # then actor.scene. The last 60 numbers are five projected puck locations.
    scene = x[:, 69:]
    n = len(x)
    options = torch.as_tensor(entry.STEPS, device=x.device)[None].expand(n, -1, -1).clone()
    options[:, 0] = x[:, 53:58]
    base = options[:, :1]
    hold = torch.zeros_like(options[..., 0])
    hold[:, 0] = 1

    def feature(i):
        return scene[:, i, None].expand_as(hold)

    vr, vf, rate = feature(32), feature(33), feature(31)
    step = stride.parameters(
        vr, vf, rate, feature(0), feature(1), feature(2), options[:, :, None, :].expand(-1, -1, 4, -1)
    )
    dx, dz, dr, df, da, dt = skate(step).unbind(-1)
    time = stride.SECONDS
    first = da + rate * time
    # The network also receives the differences to holding today's keys.
    columns = [options, options - base, hold[..., None], torch.stack((dx, dz, dr, df, da, dt), -1)]
    q = []
    for j in (0, 1, 2, 3):
        t = mind.HORIZONS[j] / 30.0
        scale = t / time
        a = min(scale, 1.0)
        coef = a * a + max(0, scale - 1) * 1.50
        turn = rate * t + coef * (first - rate * time)
        sn, cs = turn.sin(), turn.cos()
        px, pz = dx * coef, dz * coef
        wx, wz = feature(81 + j * 12) - px, feature(82 + j * 12) - pz
        r = cs * wx - sn * wz + 0.5
        f = sn * wx + cs * wz - 0.30
        radius = torch.hypot(r, f)
        # Current opponent pose is the same lag-compensated body estimate
        # used by the other players. Its future response is unknown.
        ox = feature(42) + (feature(46) - vr) * t - px
        oz = feature(43) + (feature(47) - vf) * t - pz
        dist = torch.hypot(ox, oz)
        gap = torch.hypot(wx, wz)
        foot = (feature(18) - (px + t * vr) * feature(25) - (pz + t * vf) * feature(26)).clamp(-1, 3)
        own_x = feature(29) * 30 - px - t * vr
        own_z = feature(30) * 30 - pz - t * vf
        late = (own_x * ox + own_z * oz) / torch.hypot(own_x, own_z).clamp_min(0.1)
        diff = radius - 2.12
        z = torch.stack(
            [
                r,
                f,
                diff.clamp(-2, 3),
                torch.exp(-((diff * 1.4) ** 2)),
                (f < 0).float(),
                gap,
                dist.clamp(0, 6),
                (1.5 - dist).relu(),
                late.clamp(-4, 4),
                foot,
                torch.hypot(own_x, own_z).clamp(0, 4),
            ],
            -1,
        )
        q.extend((z, (z - z[:, :1]).clamp(-2, 2)))
    return torch.cat(columns + q, -1)


def utility(y):
    """Reward outcomes for the challenger. Claim the puck if possible.
    Downgrade collisions, traffic in front of goal and a striker escaping.
    """
    d = {k: y[..., i] for i, k in enumerate(scrimmage.FIELDS_OUT)}
    result = (
        1.35 * d["clean"]
        + 0.65 * d["held"]
        + 1.45 * d["own"]
        + 0.47 * d["stable"]
        + 0.60 * d["lastOwn"]
        + 0.54 * d["moving"]
        + 0.68 * d["exit"]
        + 0.46 * d["direct"]
        + 0.48 * d["separate"]
        + 0.38 * d["lateHit"]
        + 0.96 * d["lateClear"]
        + 0.40 * d["emergency"]
        - 0.80 * d["them"]
        - 0.25 * d["lastThem"]
        - 0.63 * d["turn"]
        - 0.48 * d["breakaway"]
        - 0.36 * d["shotDanger"]
        - 0.42 * d["chips"]
        - 0.38 * d["tied"]
        - 0.22 * d["posture"]
        - 0.92 * d["crowded"]
        - 0.40 * d["wall"]
        + 0.13 * np.clip(d["progress"] / 5, -1, 1)
        + 0.05 * d["clearance"]
        + 4.0 * d["goal"]
    )
    return result


def rows(root, complete=True, carrying=False, transfer=False):
    from . import settle

    fields = settle.FIELDS if transfer else outlet.FIELDS if carrying else scrimmage.FIELDS_OUT
    options = settle.STEPS if transfer else entry.STEPS
    groups = []
    ids = set()
    stamp = None
    for path in sorted(root.glob("practice-*/b-*.npz")):
        with np.load(path, allow_pickle=False) as f:
            key = tuple(f["models"]) + (int(f["seed"]),)
            if stamp is None:
                stamp = key
            if (
                key != stamp
                or f["fields"].tolist() != fields
                or not np.array_equal(f["actions"], options)
            ):
                raise ValueError("Mixed experiments")
            trial = f["attempts"].tolist()
            if ids.intersection(trial) or len(trial) != len(set(trial)):
                raise ValueError("Repeated training starts")
            ids.update(trial)
            if "scores" not in f:
                continue
            g = {k: f[k] for k in ("x", "route", "drift", "changes", "scores", "tick")}
            if not np.isin(g["route"][:, 4], trial).all():
                raise ValueError("Missing route")
            groups.append(g)
    if complete and ids != set(range(2662)):
        raise ValueError("Missing attempts")
    if not groups:
        raise ValueError("No complete batches")
    book = {k: np.concatenate([r[k] for r in groups]) for k in groups[0]}
    game = book["route"][:, 0]
    if not np.isin(game, [n for n in range(1, 41) if n % 8]).all() or len(
        set(book["route"][:, 4])
    ) != len(game):
        raise ValueError("Practice pool only")
    if any(not np.isfinite(v).all() for v in book.values()):
        raise ValueError("Nonfinite example")
    if book["scores"].shape[1:] != (len(options) + 1, len(fields)):
        raise ValueError("Need a duplicate control")
    return book, len(ids), stamp


def reliable(scores):
    # Discard inconsistent trials as a whole. Do not compare an intervention
    # with whichever of two controls happened to work less well.
    a, b = scores[:, 0], scores[:, -1]
    same = (a[:, :5] == b[:, :5]).all(1) & (a[:, 17] == b[:, 17])
    return same & (np.abs(a[:, 7:9] - b[:, 7:9]).max(1) < 0.08)


class Value(nn.Module):
    def __init__(self, context, options, width=48):
        super().__init__()
        self.cfg = dict(context=context, options=options, width=width)
        self.body = nn.Sequential(
            nn.Linear(context, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(0.22)
        )
        self.try_move = nn.Sequential(nn.Linear(options, width), nn.SiLU(), nn.Linear(width, width))
        self.end = nn.Sequential(
            nn.Linear(width * 2, width), nn.SiLU(), nn.Dropout(0.12), nn.Linear(width, 9)
        )

    def forward(self, x, q):
        state = self.body(x)[:, None, :]
        proposal = self.try_move(q)
        out = self.end(torch.cat((F.silu(proposal + state), proposal * state), -1))
        return out[..., 0], out[..., 1:]


def predict(models, x, q):
    raw = torch.stack([net(x, q)[0] for net in models])
    margin = raw - raw[..., :1]
    return margin.mean(0) - 0.45 * margin.std(0, unbiased=False)


def counterfactual(t):
    return t - t.mean(1, keepdim=True)


def train(x, q, y, aux, eligible, game, steps, count, seed):
    models = []
    for i in range(count):
        torch.manual_seed(seed + i)
        # Reserve whole games for each estimator, keep the diagnostic games out of all fits.
        keep = eligible & ((game + i) % 9 != 0)
        ix = torch.where(keep)[0]
        if not len(ix):
            raise ValueError("Need a training sample")
        net = Value(x.shape[-1], q.shape[-1]).to(x.device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.09)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0018, total_steps=steps, pct_start=0.1)
        for _ in range(steps):
            j = ix[torch.randint(len(ix), (96,), device=x.device)]
            z, w = net(x[j], q[j])
            target = y[j]
            loss = F.smooth_l1_loss(counterfactual(z), counterfactual(target), beta=0.5)
            # Learning absolute value helps the body estimate where a recovery
            # is even possible. The paired changes matter most for action choice.
            before = F.smooth_l1_loss(z, target, beta=0.9)
            signal = F.binary_cross_entropy_with_logits(w, aux[j])
            diff = F.smooth_l1_loss(counterfactual(w.sigmoid()), counterfactual(aux[j]), beta=0.11)
            cost = loss + 0.16 * before + 0.45 * signal + 0.54 * diff
            opt.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.6)
            opt.step()
            sch.step()
        models.append(net.eval())
    return models


def evaluate(args):
    carrying = args.carrying
    fields = outlet.FIELDS if carrying else scrimmage.FIELDS_OUT
    headline = (
        ("escape", "lost", "held", "skating", "own", "them")
        if carrying
        else ("clean", "direct", "held", "lateClear", "own", "them")
    )
    book, n, stamp = rows(args.trials, not args.preview, carrying)
    y = book["scores"]
    usable = reliable(y)
    fresh = y[:, :-1].copy()
    fresh[:, 0] = 0.5 * (y[:, 0] + y[:, -1])
    signal = outlet.utility(fresh) if carrying else utility(fresh)
    target = fresh[:, :, [0, 1, 2, 7, 8, 9, 12 if carrying else 13, 18]]
    device = args.device
    skating = stride.read(args.stride, device)
    obs = torch.as_tensor(book["x"], device=device)
    with torch.no_grad():
        projection = project(obs, skating)
        if carrying:
            projection = outlet.geometry(obs, projection)
    games = torch.as_tensor(book["route"][:, 0], device=device)
    eligible = torch.as_tensor(usable, device=device)
    trainable = eligible & (games % 7 != 0)
    check = eligible & ~trainable
    if not check.any():
        raise ValueError("Need diagnostic games")

    def norm(x, axes):
        mu = x[trainable].double().mean(axes).float()
        sd = x[trainable].double().std(axes).float().clamp_min(0.075)
        return ((x - mu) / sd).clamp(-5, 5), mu.cpu().numpy(), sd.cpu().numpy()

    x, mu, sd = norm(obs, 0)
    q, qmu, qsd = norm(projection, (0, 1))
    print(
        "practice",
        n,
        "kept",
        len(x),
        "unstable",
        int((~eligible).sum()),
        "fit",
        int(trainable.sum()),
        "other",
        int(check.sum()),
        flush=True,
    )
    networks = train(
        x,
        q,
        torch.as_tensor(signal, dtype=torch.float32, device=device),
        torch.as_tensor(target, dtype=torch.float32, device=device),
        trainable,
        games,
        args.steps,
        args.count,
        args.seed,
    )
    with torch.inference_mode():
        values = predict(networks, x, q).cpu().numpy()
    winners = values.argmax(1)
    pick = np.where(values.max(1) > args.threshold, winners, 0)
    present = check.cpu().numpy()
    late = fresh[:, 0, 23] > 0.5
    reports = {}
    for name, t in (
        ("all", present),
        ("ahead" if carrying else "behind", present & late),
        ("natural", present & (book["route"][:, 3] == 0)),
    ):
        j = np.flatnonzero(t)
        if not len(j):
            continue
        before = fresh[j, 0]
        after = fresh[j, pick[j]]
        u = signal[j, pick[j]] - signal[j, 0]
        rec = dict(
            count=len(j),
            took=int(np.count_nonzero(pick[j])),
            gain=float(u.mean()),
            oracle=float((signal[j].max(1) - signal[j, 0]).mean()),
            moves=np.bincount(pick[j], minlength=8).tolist(),
            won=int((u > 0.15).sum()),
            lost=int((u < -0.15).sum()),
        )
        rec["metrics"] = {
            k: [round(float(a[:, i].sum()), 4) for a in (before, after)] for i, k in enumerate(fields)
        }
        reports[name] = rec
        print(
            name,
            len(j),
            rec["took"],
            "utility",
            round(rec["gain"], 4),
            "won/lost",
            rec["won"],
            rec["lost"],
            *[rec["metrics"][k] for k in headline],
            flush=True,
        )
    if args.preview:
        return
    if not args.dest:
        raise ValueError("Supply a name for the approach")
    spec = dict(
        seed=args.seed,
        count=args.count,
        steps=args.steps,
        threshold=args.threshold,
        fit=int(trainable.sum()),
        repeats=int((~eligible).sum()),
        trials=len(x),
        attempts=n,
        reference=str(stamp[1]),
        attacker=str(stamp[0]),
        skate=skating.cfg,
        architecture=networks[0].cfg,
    )
    if carrying:
        spec["carrying"] = True
    package = dict(amu=mu, asd=sd, aqmu=qmu, aqsd=qsd, **mind.arrays(skating, "entry.motion."))
    for i, net in enumerate(networks):
        package.update(mind.arrays(net, f"entry.{i}."))
    with args.dest.open("xb") as f:
        np.savez_compressed(
            f, entrycfg=np.frombuffer(json.dumps(spec, sort_keys=True).encode(), "u1"), **package
        )
    if args.report:
        with args.report.open("x") as f:
            json.dump(dict(info=spec, checks=reports), f, indent=2, allow_nan=False)


def load(f, spec, carrying=False):
    if bool(spec.get("carrying")) != carrying:
        raise ValueError("Wrong role for skating choices")
    if spec.get("architecture") == "pressure":
        from . import guardplay

        return guardplay.read(f, spec)

    def read(m, prefix):
        m.load_state_dict({k: torch.from_numpy(f[prefix + k]) for k in m.state_dict()})
        return m.eval()

    base = read(stride.Stride(**spec["skate"]), "entry.motion.")
    ensemble = [read(Value(**spec["architecture"]), f"entry.{i}.") for i in range(spec["count"])]
    mu, sd, qmu, qsd = [torch.from_numpy(f[k]) for k in ("amu", "asd", "aqmu", "aqsd")]

    @torch.inference_mode()
    def choose(key):
        raw = torch.from_numpy(key[None])
        q = project(raw, base)
        if carrying:
            q = outlet.geometry(raw, q)
        scores = predict(ensemble, ((raw - mu) / sd).clamp(-5, 5), ((q - qmu) / qsd).clamp(-5, 5))[0]
        advantage, index = scores.max(0)
        return (int(index) if float(advantage) > spec["threshold"] else 0), float(advantage)

    return choose


def equip(args):
    from . import actor, run

    with np.load(args.parent, allow_pickle=False) as f:
        state = dict(f)
    settings = json.loads(state["settings"].tobytes())
    if settings["format"] != "duel-press-1":
        raise ValueError("Expected earlier player")
    with np.load(args.value, allow_pickle=False) as f:
        spec = json.loads(f["entrycfg"].tobytes())
        keys = [k for k in f if k.startswith("entry.") or k in ("amu", "asd", "aqmu", "aqsd")]
        carrying = bool(spec.get("carrying"))
        role = "outlet" if carrying else "entry"
        prefix = "outlet." if carrying else ""
        if role in settings or {prefix + k for k in keys} & state.keys():
            raise ValueError("Conflicting weights")
        state.update({prefix + k: f[k] for k in keys})
    if run.digest(args.parent) != spec["attacker" if carrying else "reference"]:
        raise ValueError("Expected the original player in this role")
    settings[role] = spec
    state["settings"] = np.frombuffer(json.dumps(settings, sort_keys=True).encode(), "u1")
    with args.dest.open("xb") as f:
        np.savez_compressed(f, **state)
    actor.load(args.dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_subparsers(required=True)
    a = g.add_parser("train")
    a.set_defaults(func=evaluate)
    a.add_argument("trials", type=Path)
    a.add_argument("stride", type=Path)
    a.add_argument("dest", type=Path, nargs="?")
    a.add_argument(
        "--carrying", action="store_true", help="Train on the carriers instead of the defenders"
    )
    a.add_argument("--preview", action="store_true")
    a.add_argument("--report", type=Path)
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a.add_argument("--seed", type=int, default=23806)
    a.add_argument("--count", type=int, default=7)
    a.add_argument("--steps", type=int, default=185)
    a.add_argument("--threshold", type=float, default=0.17)
    b = g.add_parser("equip")
    b.set_defaults(func=equip)
    for key in ("parent", "value", "dest"):
        b.add_argument(key, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.func(args)
