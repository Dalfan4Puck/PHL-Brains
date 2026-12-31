"""Compare possession reads on the same recorded observations. Never replay stored commands in a match."""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from . import observer, switches, recount
from phl_brains.ctu.protocol import timing


def collect(root, book, role):
    rows = []
    for key, record in book.items():
        slot = record["meta"]["carrier"] // 5 ^ int(role == "defender")
        with np.load(root / key / "views.npz", allow_pickle=False) as f:
            obs = f["obs"][:, slot]
            belief = f["read_" + str(slot)][:, :3]
        n = len(obs)
        labels = switches.ownership(record["events"], role, record["ticks"])
        before = np.cumsum([0] + [timing(t) for t in range(n)])
        if before[-1] != len(labels) or belief.shape != (n, 3):
            raise ValueError("Mismatched clocks")
        rows.append((obs, belief, np.r_[0, labels][before[:-1]]))
    return rows


@torch.inference_mode()
def predict(pack, rows):
    net, mu, sd, cfg = pack
    length = np.array([len(r[0]) for r in rows])
    width = length.max()
    o, old, y = [np.stack([v[np.minimum(np.arange(width), len(v) - 1)] for v in a]) for a in zip(*rows)]
    valid = np.arange(width) < length[:, None]
    arr = []
    corrections = []
    for start in range(0, len(o), 64):
        x = observer.batch(o[start : start + 64], cfg.get("sticks"))
        u = torch.from_numpy(((x - mu) / sd).clip(-6, 6))
        prediction = net(u)[0]
        corrections.append(prediction[..., 12:16].numpy())
        arr.append((prediction[..., :3] / cfg["temperature"]).softmax(-1).numpy())
    new = np.concatenate(arr)
    # Explicitly check that playing one decision at a time is equivalent.
    for j in (0, len(rows) // 2):
        online = observer.Tracker(pack)
        replayed = np.concatenate([online.step(f[None]) for f in rows[j][0]])
        np.testing.assert_allclose(new[j, : length[j]], replayed, rtol=0.0001, atol=2e-5)
    return o, y, valid, old, new, np.concatenate(corrections)


def compare(o, y, valid, old, new):
    changed = y != np.column_stack([y[:, 0], y[:, :-1]])
    handoff = (y > 0) & changed
    close = (o[:, :, 17] < 3.4) & (o[:, :, 82] < 4.0)
    item = {}
    for k, mask in [
        ("all", valid),
        ("close", close),
        ("starts", handoff),
        ("ours", handoff & (y == 1)),
        ("theirs", handoff & (y == 2)),
        ("lost", changed & (y == 0)),
        ("tightStarts", close & handoff),
    ]:
        use = mask & valid
        a = y[use].astype(int)
        if not len(a):
            continue

        def count(probs):
            q = probs[use]
            pred = q.argmax(1)
            return dict(
                correct=int((pred == a).sum()),
                n=len(a),
                confusion=np.bincount(3 * a + pred, minlength=9).reshape(3, 3).tolist(),
                logloss=float(-np.log(q[np.arange(len(a)), a].clip(1e-8, 1)).mean()),
            )

        item[k] = dict(before=count(old), after=count(new))
    return item


def direction(sides):
    from .anticipate import labels

    # Prediction happens in two independent passes. Recover the held-back
    # targets from the paired bodies only once both passes are complete.
    obs, _, valid, _, _, y = [np.stack(p, axis=1).reshape(-1, *p[0].shape[1:]) for p in zip(*sides)]
    truth = labels(obs, valid)
    near = (obs[..., 17] < 3.4) & (obs[..., 82] < 4) & valid
    target = truth["offset"]
    result = {}
    for name, j in (("present", 0), ("future", 2)):
        take = near if not j else near & truth["later"]

        def error(x):
            e = np.linalg.norm(x[..., j : j + 2], axis=-1)[take]
            return dict(
                n=len(e),
                mean=float(e.mean()),
                median=float(np.median(e)),
                p95=float(np.percentile(e, 95)),
                within25=int((e < 0.25).sum()),
            )

        result[name] = dict(before=error(target), after=error(target - y))
        print(name, result[name], flush=True)
    return result


def run(args):
    with np.load(args.reader, allow_pickle=False) as z:
        pack = observer.read(z, json.loads(z["eyeinfo"].tobytes()))
    book = json.loads((args.records / (args.tag + "All.json")).read_bytes())["byStart"]
    recount.check_set(book, args.tag)
    result = {}
    sides = []
    for role in ("defender", "carrier"):
        rows = collect(args.matches / args.tag, book, role)
        predicted = predict(pack, rows)
        sides.append(predicted)
        result[role] = counts = compare(*predicted[:5])
        for k, e in counts.items():
            a = e["before"]
            b = e["after"]
            print(
                role,
                k,
                a["n"],
                a["correct"],
                b["correct"],
                "%.4f -> %.4f" % (a["correct"] / a["n"], b["correct"] / a["n"]),
                flush=True,
            )
    if pack[-1].get("sticks"):
        result["rival"] = direction(sides)
    with args.dest.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", type=Path)
    p.add_argument("matches", type=Path)
    p.add_argument("records", type=Path)
    p.add_argument("tag")
    p.add_argument("dest", type=Path)
    torch.set_num_threads(1)
    run(p.parse_args())
