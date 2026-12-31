"""Show a blade estimate at the decision it predicts, on the original recording."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile

import numpy as np
import torch

from . import film, mind, overview, sight, tipcast


def world(o, x):
    return sight.world(o[..., None, :], x)


def predict(bundle, obs):
    if obs.ndim != 3 or obs.shape[1:] != (2, 152) or len(obs) < 10:
        raise ValueError("Need both skaters")
    n = len(obs)
    o = obs.transpose(1, 0, 2)
    same = sight.world(o, o[..., 15:17])
    if np.abs(same[0] + same[1]).max() > 0.001:
        raise ValueError("Mismatched opposing views")
    view = o.reshape(-1, 152)
    positions, prob = tipcast.predict(
        bundle, view, mind.past(o, 1).reshape(-1, 152), mind.past(o, 3).reshape(-1, 152)
    )
    positions = positions.reshape(2, n, 3, 2)
    prob = prob.reshape(2, n, 3)
    records = []
    for i, sign in enumerate((1, -1)):
        a = o[i]
        b = o[1 - i]
        old = world(a, tipcast.reference(a)) * sign
        new = world(a, positions[i]) * sign
        true = sight.world(b, b[:, 24:26]) * (-sign)
        delayed = sight.world(a, a[:, 86:88]) * sign
        if np.abs(true[:-3] - delayed[3:]).max() > 0.001:
            raise ValueError("Clock mismatch")
        frames = []
        for t in range(n):
            r = []
            for k, lag in enumerate(tipcast.STEPS):
                j = t - lag
                if j < 3 or a[j, 17] >= 6 or a[j, 82] >= 8 or a[j, 9] >= 0.5 or a[j, 18] >= 0.5:
                    r.append(None)
                else:
                    r.append(
                        np.rint(1000 * np.r_[old[j, k], new[j, k], true[t], prob[i, j, k]])
                        .astype(int)
                        .tolist()
                    )
            frames.append(r)
        records.append(frames)
    return records


def build(a):
    with np.load(a.skill, allow_pickle=False) as f:
        bundle = tipcast.read(f, json.loads(f["othercfg"].tobytes()))
    opts = SimpleNamespace(
        sets=[a.cache, a.cache],
        labels=["Skating estimate|Skating estimate", "Learned forecast|Learned forecast"],
        pair=[(0, 1, "Same recording")],
        partial=True,
        highlights=a.picks,
        reel=True,
        view="hands",
        title="Can the defender read the other stick?",
        intro="Both panels show the same recorded shift. The rings compare two forecasts of the opposing blade. Neither changes this play.",
        note="The estimate uses the skater’s delayed view. The measured position comes from the recording at the target decision. Markers update 30 times per second. They pause outside close play. The rink runs at 100 Hz.",
    )
    with tempfile.TemporaryDirectory() as tmp:
        opts.dest = Path(tmp) / "input.html"
        film.assemble(opts)
        doc, _ = overview.recordings(opts.dest)
        template = opts.dest.read_text(encoding="utf8")
    payload = film.names(doc)
    if payload not in template:
        raise ValueError("Invalid template")
    doc["forecast"] = True
    for panel in doc["panels"]:
        path = a.source / panel["key"]
        meta = json.loads((path / "duel.json").read_bytes())
        if meta["opening"] != "1v1-" + panel["title"]:
            raise ValueError("Incorrect start")
        with np.load(path / "views.npz", allow_pickle=False) as f:
            obs = f["obs"]
        with np.load(path / "tape.npz", allow_pickle=False) as f:
            b = f["b"][:-1]
        if len(b) != len(obs):
            raise ValueError("Wrong action clock")
        projections = predict(bundle, obs)
        for seat, r in enumerate(projections):
            tip = film.g.flat(film.g.blade(b[:, 5 - 5 * seat])[0])
            for t, frame in enumerate(r):
                for entry in frame:
                    if entry and not np.allclose(
                        np.array(entry[4:6]) / 1000, tip[t], atol=0.001, rtol=0
                    ):
                        raise ValueError("Predicted target differs from tape")
        panel["forecast"] = projections
    template = template.replace(payload, film.names(doc))
    controls = (film.HERE / "tipfilm.html").read_text(encoding="utf8")
    js = (film.HERE / "tipfilm.js").read_text(encoding="utf8")
    template = template.replace('<div class="filters">', controls + '\n<div class="filters">').replace(
        '"use strict";', '"use strict";\n' + js, 1
    )
    with a.dest.open("x", encoding="utf8", newline="\n") as f:
        f.write(template)
    print(a.dest.name, len(doc["panels"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cache", "skill", "picks", "dest"):
        p.add_argument(name, type=Path)
    torch.set_num_threads(1)
    build(p.parse_args())
