"""Write an offline viewer of simultaneous perception estimates at each real decision."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch
from phl_brains.ctu.protocol import timing
from . import anticipate, readback, observer, recount


def world(o, delta):
    s, c = o[..., 13:14], o[..., 14:15]
    x, z = delta[..., :1], delta[..., 1:2]
    return o[..., 11:13] + np.concatenate((c * x - s * z, s * x + c * z), -1)


def frame(o, old, new, correction):
    # Coordinates relative to our own goal. The opposite seat is rotated by 180 degrees.
    puck = o[..., 15:17]
    before = puck + anticipate.estimate(o)[..., :2]
    after = before + correction[..., :2]
    return np.concatenate(
        [
            o[..., 11:13],
            world(o, o[..., 24:26]),
            o[..., 13:15],
            world(o, o[..., 86:88]),
            world(o, before),
            world(o, after),
            old,
            new,
        ],
        -1,
    )


def collect(weights, source, book):
    with np.load(weights, allow_pickle=False) as z:
        pack = observer.read(z, json.loads(z["eyeinfo"].tobytes()))
    if not pack[-1].get("sticks"):
        raise ValueError("Need an observer that predicts the other blade")
    result = []
    for name in ("defender", "carrier"):
        result.append(readback.predict(pack, readback.collect(source, book, name)))
    # Verify pairing and the delay before drawing the other skater.
    accuracy = readback.direction(result)["present"]
    rows = []
    for o, y, valid, old, new, offset in result:
        rows.append(frame(o, old, new, offset))
    o, y, valid, old, new, _ = result[0]
    p = world(o, o[..., 15:17])
    other = result[1][0]
    err = np.linalg.norm(p + world(other, other[..., 15:17]), axis=-1)
    if not np.all(err[valid] < 0.015) or not np.array_equal(valid, result[1][2]):
        raise ValueError("Mismatched views")
    combined = np.concatenate([*rows, p, y[..., None]], axis=-1)
    if not np.isfinite(combined).all() or combined.shape[-1] != 39 or np.max(np.abs(combined)) >= 120:
        raise ValueError("Unexpected range")
    games = []
    for i, (key, leg) in enumerate(book.items()):
        n = int(valid[i].sum())
        code = np.rint(combined[i, :n] * 256).astype("<i2")
        games.append(
            dict(
                key=key,
                kind=leg["meta"]["kind"],
                red=leg["meta"]["carrier"] == 5,
                b=base64.b64encode(code.tobytes()).decode("ascii"),
            )
        )
    clock = np.cumsum([0] + [timing(i) for i in range(o.shape[1] - 1)])
    return dict(
        games=games,
        clock=clock.tolist(),
        accuracy=accuracy,
        touch=readback.compare(o, y, valid, old, new)["starts"],
    )


def build(args):
    book = json.loads((args.records / (args.tag + "All.json")).read_bytes())["byStart"]
    recount.check_set(book, args.tag)
    result = collect(args.reader, args.matches / args.tag, book)
    result["fixture"] = args.tag
    template = Path(__file__).with_name("sight.html").read_text(encoding="utf8")
    payload = json.dumps(result, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    if template.count("__PLAYS__") != 1:
        raise ValueError("Bad viewer template")
    with args.dest.open("x", encoding="utf8") as fp:
        fp.write(template.replace("__PLAYS__", payload))
    print(len(book), "shifts in", args.dest.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", type=Path)
    p.add_argument("matches", type=Path)
    p.add_argument("records", type=Path)
    p.add_argument("tag", choices=list(recount.PLAYERS))
    p.add_argument("dest", type=Path)
    torch.set_num_threads(1)
    build(p.parse_args())
