"""Score forecasts on both sides of an audited exchange schedule, without driving either skater."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import recount, tipcast


@torch.inference_mode()
def measure(bundle, obs, verify=False):
    if obs.ndim != 3 or obs.shape[1:] != (2, 152) or not np.isfinite(obs).all():
        raise ValueError("Expected both original views")
    o = obs.transpose(1, 0, 2).copy()
    valid = np.ones(o.shape[:2], bool)
    block = tipcast.extract(o, valid, np.zeros(2))
    if not block:
        return None
    net, mu, sd = bundle
    out = net(torch.from_numpy((block["x"] - mu) / sd).clamp(-7, 7))
    if verify:
        t = np.arange(o.shape[1])
        keep = (t >= tipcast.LAG) & (t + max(tipcast.STEPS) < len(t))
        index = np.argwhere(
            keep & (o[..., 82] < 8) & (o[..., 17] < 6) & (o[..., 18] < 0.5) & (o[..., 9] < 0.5)
        )
        if len(index) != len(out):
            raise ValueError("Prediction clock changed")
        for z, (i, j) in enumerate(index):
            pos, risk = tipcast.predict(bundle, *[o[i : i + 1, j - d] for d in (0, 1, 3)])
            if not np.allclose(
                pos[0], out[z, :, :2].numpy() + block["ref"][z], atol=2e-5, rtol=0
            ) or not np.allclose(risk[0], out[z, :, 2].sigmoid().numpy(), atol=2e-5, rtol=0):
                raise ValueError("Batch and individual decisions disagree")
    part = {k: torch.from_numpy(block[k][block["near"]]) for k in ("dest", "ref", "old")}
    part["pred"] = out[block["near"]]
    return len(out), part


def check(root, records, skill, tag):
    if tag not in recount.EXCHANGE:
        raise ValueError("Need a development exchange set")
    rows = json.loads((records / (tag + "All.json")).read_bytes())["byStart"]
    recount.check_set(rows, tag)
    with np.load(skill, allow_pickle=False) as f:
        bundle = tipcast.read(f, json.loads(f["othercfg"].tobytes()))
    sets = []
    for key, row in sorted(rows.items()):
        path = root / tag / key
        meta = json.loads((path / "duel.json").read_bytes())
        if any(meta[k] != row["meta"][k] for k in ("opening", "players", "seed", "carrier")):
            raise ValueError("Schedule changed")
        with np.load(path / "views.npz", allow_pickle=False) as f:
            result = measure(bundle, f["obs"], not sets)
        if result:
            count, part = result
            if not sets:
                print(key, count, "individual predictions verified", flush=True)
            sets.append(part)
    if not sets:
        raise ValueError("No nearby encounters")
    d = {k: torch.cat([s[k] for s in sets]) for k in sets[0]}
    # The best constant in hindsight is only a diagnostic on this schedule.
    prior = d["dest"][:, :, 2].mean(0)
    return tipcast.assess(d["dest"], d["pred"], d["ref"], d["old"], prior)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "records", "skill"):
        p.add_argument(name, type=Path)
    p.add_argument("tag", choices=list(recount.EXCHANGE))
    a = p.parse_args()
    torch.set_num_threads(1)
    for r in check(a.root, a.records, a.skill, a.tag):
        print(" ".join(f"{k}={v:.5f}" for k, v in r.items()))
