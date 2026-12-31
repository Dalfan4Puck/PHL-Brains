"""Learn a first-grip response to a countercheck from contested recoveries."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from research.mentor import student
from . import angle, motion, mind, physical, reach, run, settle, retain


@torch.no_grad()
def features(samples, forward, device, prior=None):
    def cast(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    if samples.ndim != 2 or samples.shape[1] != 145:
        raise ValueError("Wrong decision context")
    o = samples[:, :92]
    if o[:, :2].any() or o[:, 11:13].any():
        raise ValueError("Only the local view is allowed")
    old, ask = samples[:, 92:95], samples[:, 95:103]
    belief, rival = samples[:, 103:124], samples[:, 124:128]
    phase = samples[:, 128].astype(int)
    history = samples[:, 129:]
    if not np.isin(phase, [0, 1, 2]).all():
        raise ValueError("Bad clock")
    flip = student.flip(o[:, 10])
    norm = rival * flip[:, [0, 1, 0, 1]]
    core = physical.features(o, old, ask, belief)[:, 0, :65]
    # Don't read a held-back state, even when producing the training features.
    context = np.column_stack(
        [
            core,
            norm,
            history,
            o[:, [2, 5, 6, 7, 8, 36, 39]],
            o[:, 37:39] * flip[:, :2],
            o[:, 13:15] * flip[:, :2],
            o[:, 30:32] * flip[:, :2] / 40,
        ]
    )
    opts = settle.requests(o, old, ask)
    n, d = opts.shape[:2]
    net, (xm, xs, um, us, ym, ys), _ = forward
    z = motion.sensors(o, old, phase)
    u = motion.command(o[:, None], old[:, None], opts)
    shared = cast((z - xm) / xs).clamp(-7, 7)
    trial = cast((u - um) / us).clamp(-7, 7)
    common = shared[:, None].expand(-1, d, -1)
    change = net(common.flatten(0, 1), trial.flatten(0, 1)).view(n, d, 3, 6)
    path = cast(motion.reference(o, phase))[:, None] + change * cast(ys) + cast(ym)
    # Same geometry as the measured wrist comparison. Use the actual clipped
    # request, including the neutral option and either player's handedness.
    a = cast(np.column_stack([core, np.zeros((n, 6), "f")]))[:, None].expand(-1, d, -1).clone()
    a[..., 68:71] = cast(opts[..., 5:8] * flip[:, None])
    heights = cast(o[:, 18] - o[:, 26])[:, None, None].expand(-1, d, 1)
    arc = reach.geometry(path, a, cast(norm), heights)
    steer = cast(u[:, :, :5])
    # Local pressure on the left and right, body speed and actual puck slide.
    side = cast(np.column_stack([norm[:, [0, 2]], core[:, [12, 18, 22, 24, 28, 35, 39]]]))
    stretch = steer[..., :1] * side[:, None]
    twist = cast(u[..., 10:11]) * side[:, None]
    proposal = torch.cat([cast(u), stretch, twist, arc], -1)
    if prior is not None:
        predictor, center, sd = prior
        f = retain.inputs(o, old, opts, belief, rival, phase, history, forward, device)
        probs = predictor(((f - center) / sd).clamp(-6, 6)).sigmoid()
        proposal = torch.cat([proposal, probs], -1)
    ident = cast(np.eye(d, dtype="f"))[None].expand(n, -1, -1)
    return cast(context), torch.cat([proposal, proposal - proposal[:, :1], ident], -1)


def reliable(y):
    i = {k: n for n, k in enumerate(settle.FIELDS)}
    a, b = y[:, 0], y[:, -1]
    same = [i[k] for k in ("held", "clean", "kept", "escape", "stolen", "goal", "wasOurs")]
    close = [i[k] for k in ("own", "them", "first", "longest")]
    return (a[:, same] == b[:, same]).all(1) & (abs(a[:, close] - b[:, close]).max(1) < 0.075)


def labels(y):
    r = y[:, :-1].copy()
    r[:, 0] = (y[:, 0] + y[:, -1]) * 0.5
    d = {k: r[..., i] for i, k in enumerate(settle.FIELDS)}
    value = (
        0.80 * d["clean"]
        + 0.64 * d["kept"]
        + 0.80 * d["first"]
        + 1.05 * d["own"]
        + 0.48 * d["lastOwn"]
        + 0.48 * d["moving"]
        + 0.27 * d["within"]
        + 0.51 * d["escape"]
        + 0.58 * d["timeFree"]
        + 0.29 * d["longest"]
        + 0.23 * d["safe"]
        + 0.05 * d["pace"].clip(0, 12)
        - 0.51 * d["stolen"]
        - 0.81 * d["them"]
        - 0.29 * d["lastThem"]
        - 0.29 * d["shared"]
        - 0.28 * d["stall"]
        - 0.25 * d["shove"]
        - 0.21 * d["earlyLost"]
        - 0.27 * d["loose"]
        - 0.18 * d["distance"]
        - 0.022 * d["slip"]
        - 0.46 * d["shotRisk"]
        + 8.0 * d["goal"]
    )
    aux = np.stack(
        [d[k] for k in ("first", "clean", "stolen", "moving", "own", "them", "escape", "shared")], -1
    )
    return d, value, aux


def normalize(x, train):
    axes = tuple(range(x.ndim - 1))
    mu = x[train].double().mean(axes).float()
    sd = x[train].double().std(axes).float().clamp_min(0.015)
    return ((x - mu) / sd).clamp(-5.0, 5.0), mu, sd


def checks(y, d, score, mask, threshold):
    j = np.flatnonzero(mask)
    s = score[j]
    best = np.where(s.max(1) > threshold, s.argmax(1), 0)
    delta = y[j, best] - y[j, 0]
    diffs = {k: [float(v[j, 0].sum()), float(v[j, best].sum())] for k, v in d.items()}
    result = dict(
        n=len(j),
        choices=np.bincount(best, minlength=len(settle.STEPS)).tolist(),
        improved=int((delta > 0.1).sum()),
        worse=int((delta < -0.1).sum()),
        value=float(delta.mean()),
        sums=diffs,
    )
    print(
        "held out",
        len(j),
        "choose",
        int((best != 0).sum()),
        "gain",
        round(result["value"], 3),
        "wins and losses",
        result["improved"],
        result["worse"],
        [
            (k, round(diffs[k][1] - diffs[k][0], 2))
            for k in ("clean", "own", "first", "them", "shared", "timeFree", "escape", "goal")
        ],
        flush=True,
    )
    return result


def fit(args):
    book, attempts, stamp = angle.rows(args.trials, not args.preview, transfer=True)
    if stamp[0] != stamp[1]:
        raise ValueError("Expected a mirror")
    ok = reliable(book["scores"])
    print("attempts", attempts, "trials", len(ok), "drop", int((~ok).sum()), flush=True)
    if not args.preview and (args.dest is None or args.report is None):
        raise ValueError("Provide the weights and report destinations")
    d, y, aux = labels(book["scores"][ok])
    game = book["route"][ok, 0]
    if len(game) < 30 or not (game % 7 == 0).any():
        raise ValueError("Not enough training and diagnostic data")
    dev = args.device
    m = reach.load_motion(args.motion, dev)
    g = torch.from_numpy(game).to(dev)
    train = g % 7 != 0
    tests = {}
    trials = []
    for name in ["direct", "prior"] if args.prior else ["direct"]:
        prior, saved = None, {}
        if name == "prior":
            with np.load(args.prior, allow_pickle=False) as f:
                extra = json.loads(f["retaincfg"].tobytes())
                if extra["motion"] != run.digest(args.motion):
                    raise ValueError("Wrong motion basis")
                prior = retain.read(f, extra, dev)
                saved = {k: f[k] for k in f if k.startswith("retain.")}
        x, q = features(book["x"][ok], m, dev, prior)
        x, mx, sx = normalize(x, train)
        q, mq, sq = normalize(q, train)
        if not torch.isfinite(x).all() or not torch.isfinite(q).all():
            raise ValueError("Bad geometry")
        nets = angle.train(
            x,
            q,
            torch.from_numpy(y).to(dev),
            torch.from_numpy(aux).to(dev),
            train,
            g,
            args.steps,
            args.count,
            args.seed,
        )
        with torch.inference_mode():
            scores = angle.predict(nets, x, q).cpu().numpy()
        print(name, flush=True)
        tests[name] = checks(y, d, scores, game % 7 == 0, args.threshold)
        trials.append((name, mx, sx, mq, sq, nets, saved))
    chosen, mx, sx, mq, sq, nets, saved = max(trials, key=lambda r: tests[r[0]]["value"])
    result = tests[chosen]
    print("selected", chosen, flush=True)
    if args.preview:
        return
    if result["value"] <= 0:
        print("No measured gain in the practice diagnostic. No policy exported.")
        return
    spec = dict(
        reference=str(stamp[0]),
        motion=run.digest(args.motion),
        attempts=attempts,
        rows=len(game),
        fit=int(train.sum()),
        seed=args.seed,
        threshold=args.threshold,
        count=args.count,
        steps=args.steps,
        architecture=nets[0].cfg,
    )
    spec["selection"] = chosen
    if saved:
        spec["prior"] = extra
    state = {"transfer." + k: v.cpu().numpy() for k, v in dict(mx=mx, sx=sx, mq=mq, sq=sq).items()}
    state.update(saved)
    for i, net in enumerate(nets):
        state.update(mind.arrays(net, f"transfer.{i}."))
    with args.dest.open("xb") as f:
        np.savez_compressed(
            f, **state, transfercfg=np.frombuffer(json.dumps(spec, sort_keys=True).encode(), "u1")
        )
    with args.report.open("x", encoding="utf8") as f:
        json.dump(dict(config=spec, held=result, variants=tests), f, indent=2, allow_nan=False)


def read(f, spec):
    motion_net = motion.read(f, spec["forward"])
    prior = retain.read(f, spec["prior"]) if "prior" in spec else None
    nets = []
    for i in range(spec["count"]):
        model = angle.Value(**spec["architecture"])
        model.load_state_dict({k: torch.from_numpy(f[f"transfer.{i}." + k]) for k in model.state_dict()})
        nets.append(model.eval())
    mx, sx, mq, sq = [torch.from_numpy(f["transfer." + k]) for k in ("mx", "sx", "mq", "sq")]

    @torch.inference_mode()
    def select(z):
        x, q = features(z[None], motion_net, "cpu", prior)
        v = angle.predict(nets, ((x - mx) / sx).clamp(-5, 5), ((q - mq) / sq).clamp(-5, 5))[0]
        value, index = v.max(0)
        return (int(index) if value > spec["threshold"] else 0), float(value)

    return select


def equip(args):
    from . import actor
    import io

    with np.load(args.parent, allow_pickle=False) as f:
        data = dict(f)
    cfg = json.loads(data["settings"].tobytes())
    if "transfer" in cfg or not cfg.get("observer", {}).get("sticks"):
        raise ValueError("Need the original skater with vision")
    with np.load(args.value, allow_pickle=False) as f:
        spec = json.loads(f["transfercfg"].tobytes())
        if spec["reference"] != run.digest(args.parent) or spec["motion"] != run.digest(args.motion):
            raise ValueError("Wrong parent or motion model")
        if "prior" in spec and spec["prior"]["reader"] != cfg.get("assembled", {}).get("observer"):
            raise ValueError("Wrong observer for this recovery model")
        data.update({k: f[k] for k in f if k.startswith(("transfer.", "retain."))})
    with np.load(args.motion, allow_pickle=False) as f:
        spec["forward"] = json.loads(f["motioncfg"].tobytes())
        data.update({k: f[k] for k in f if k.startswith("motion.")})
    cfg["transfer"] = spec
    data["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    buf.seek(0)
    actor.load(buf)
    with args.dest.open("xb") as f:
        f.write(buf.getvalue())
    print(run.digest(args.dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(required=True)
    a = modes.add_parser("fit")
    a.add_argument("trials", type=Path)
    a.add_argument("motion", type=Path)
    a.add_argument("dest", type=Path, nargs="?")
    a.add_argument("report", type=Path, nargs="?")
    a.add_argument(
        "--prior", type=Path, help="Compare with the grip predictor on separate practice games"
    )
    a.add_argument("--steps", type=int, default=188)
    a.add_argument("--count", type=int, default=7)
    a.add_argument("--seed", type=int, default=85230)
    a.add_argument("--threshold", type=float, default=0.25)
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a.add_argument("--preview", action="store_true")
    a.set_defaults(func=fit)
    b = modes.add_parser("equip")
    for k in ("parent", "value", "motion", "dest"):
        b.add_argument(k, type=Path)
    b.set_defaults(func=equip)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.func(args)
