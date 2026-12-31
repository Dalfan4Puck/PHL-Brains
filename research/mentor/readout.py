"""Refit the two output rows from successful practice catches, with a fixed change budget.

This is an offline edit. There are no new branches, lookahead or teacher calls
in the player that takes the ice. Use only the historical lesson directories.
"""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from .fit import CLOCK
from .retouch import labels
from .student import load, save, flip, SCALE, LIMIT
from .outcomes import friction

SIX = "4d0c9d6ec7353b404029b437721aec6f10b8ba5d8544d4c469873a9c69affae0"


def focus(q):
    """Mark commands near first receptions, not a later recovery of a lost initial catch."""
    weights = np.zeros(len(q["obs"]), dtype="f")
    for j, game in enumerate(q["coord"][:, 0]):
        if game % 8 == 0:
            continue
        a, b = q["cuts"][j : j + 2]
        u, v = q["tcuts"][j : j + 2]
        own, tap, moving, back, fore = q["trace"][u:v].astype(bool).T
        h = np.flatnonzero(own & tap)
        if not len(h) or h[0] + 50 > v - u:
            continue
        i = int(h[0])
        if not own[i : i + 50].all():
            continue
        # Prefer controllable returns after a gap, with skating speed and similar travel.
        took = friction(own, tap, back ^ fore, moving)
        if took["pinnedHold"]:
            continue
        tick = CLOCK[: b - a]
        k = np.searchsorted(tick, i + 5)
        sample = q["obs"][a + k]
        slip = np.linalg.norm(sample[19:21] - sample[3:5])
        cue = (0.35 + 0.65 * took["retouchClear"]) * (0.4 + 0.6 * moving[i : i + 50].mean())
        gain = (0.5 + 0.5 * np.exp(-slip / 4)) * cue
        weights[a:b] = gain * np.clip(1 - np.abs(tick - i + 5) / 21, 0, 1)
    return weights


def targets(q):
    """Average neighbouring changes, in the mirrored hand frame. Never smooth across a reset."""
    c = q["ctrl"][:, 2, 6:8] * flip(q["obs"][:, 10])[:, 1:]
    start = np.repeat(q["cuts"][:-1], np.diff(q["cuts"]))
    end = np.repeat(q["cuts"][1:], np.diff(q["cuts"]))
    i = np.arange(len(c))
    step = np.clip(c - c[np.maximum(i - 1, start)], -LIMIT[1:], LIMIT[1:]) / SCALE[1:]
    w = focus(q)
    w[(i - start < 2) | (i + 1 >= end)] = 0
    smooth = 0.75 * step + 0.125 * (step[np.maximum(i - 1, start)] + step[np.minimum(i + 1, end - 1)])
    return smooth, w


def solve(gram, penalty, cross):
    # No intercept. Anchor the original policy over all training states.
    s = gram + 0.015 * penalty
    d = np.linalg.solve(s + 0.0005 * np.trace(s) / len(s) * np.eye(len(s)), cross)
    predicted = np.sqrt(np.maximum(0.0, (d * (penalty @ d)).sum(0)))
    # Cap the RMS change of each raw request on the entire training set.
    budget = np.array([0.22, 0.33]) / SCALE[1:]
    d *= np.minimum(1.0, budget / np.maximum(predicted, 1e-12))
    return d


def apply(start, folders, dest, device="cpu"):
    if sha256(start.read_bytes()).hexdigest() != SIX:
        raise ValueError("Need released renewal-6.npz")
    torch.set_num_threads(1)
    model, mu, sd, notes = load(start)
    model.to(device)
    width = model.config["width"]
    gram = np.zeros((width, width))
    anchor = np.zeros_like(gram)
    cross = np.zeros((width, 2))
    examples = count = 0
    code = sha256()
    for folder in folders:
        files = sorted(folder.glob("ice-*/link-*.npz"))
        if not files:
            raise ValueError("Missing practice data")
        for path in files:
            with np.load(path, allow_pickle=False) as z:
                q = dict(z)
            for key in sorted(q):
                code.update(q[key].tobytes())
            x, _, mask, g = labels(q)
            if not np.isin(g, np.arange(1, 41)).all():
                raise ValueError("Unexpected games")
            keep = (g % 8 != 0)[:, None] & (mask[:, :, 0] > 0)
            if not keep.any():
                continue
            y, w = targets(q)
            active = np.repeat(g % 8 != 0, np.diff(q["cuts"]))
            y, w = y[active], w[active]
            with torch.inference_mode():
                a = model.eye(torch.from_numpy(((x - mu) / sd).clip(-6, 6)).to(device))
                r, _ = model.mind(a)
                h = model.motor[:2](torch.cat((a, r), -1))
                H = h[torch.from_numpy(keep).to(device)]
                out = model.motor[2](H)[:, 1:3].cpu().numpy()
                full = H.cpu().numpy().astype("d")
            if len(full) != len(w):
                raise ValueError("Training rows misaligned")
            anchor += full.T @ full
            count += len(w)
            idx = w > 0
            examples += int(idx.sum())
            h = full[idx]
            lhs = h.T * w[idx]
            gram += lhs @ h
            cross += lhs @ np.clip(y[idx] - out[idx], -0.65, 0.65)
    if count != notes["fit"] or code.hexdigest() != notes["training"]:
        raise ValueError("Need the same lesson files in the original order")
    d = solve(gram / count, anchor / count, cross / count)
    rms = np.sqrt((d * ((anchor / count) @ d)).sum(0)) * SCALE[1:]
    model.cpu()
    with torch.no_grad():
        target = model.motor[2].weight[1:3]
        before = target.clone()
        target.add_(torch.from_numpy(d.T).float())
        changed = int((target != before).sum().item())
    update = dict(
        source=SIX, changed=changed, examples=examples, rms=rms.tolist(), method="successful-catch-v1"
    )
    print(count, update, flush=True)
    save(dest, model, mu, sd, dict(**notes, readout=update))
    print(sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    a = ArgumentParser(description=__doc__)
    a.add_argument("start", type=Path)
    a.add_argument("dest", type=Path)
    a.add_argument("practice", type=Path, nargs="+")
    a.add_argument("--device", default="cpu")
    args = a.parse_args()
    apply(args.start, args.practice, args.dest, args.device)
