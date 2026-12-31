"""One direct two-row edit to an existing GRU policy. No optimizer, new units or game feedback loop."""

import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from .student import features, flip, reset_wrist, pressure, load, save, SCALE
from .fresh import games
from phl_brains.ctu import skater
from phl_brains import FIELDS, CONTROLS
from research.brain.level import Guest

THIRD = "740c08df6a61c597ef1ba0e89f803c08e7325f8b32a5cd2f529aa6e1ce6cb086"


def direction(event, protect):
    """One unit of output on event, zero on the protected activations, minimum L2 norm."""
    # Projection of one key onto the orthogonal complement of the control cases.
    v = np.asarray(event, "d")
    basis = np.asarray(protect, "d")
    unused = v - basis.T @ (np.linalg.pinv(basis.T, rcond=1e-8) @ v)
    if np.linalg.norm(unused) < np.linalg.norm(v) * 0.015:
        raise ValueError("Indistinguishable cases")
    key = unused / np.dot(unused, v)
    if not np.allclose(basis @ key, 0, atol=1e-6):
        raise ValueError("Protection failed")
    return key


def recording(root, situation, count, model, mu, sd):
    # Reconstruct a short prefix including opponent lag and the actual actions.
    o = next(p for p in games(group="challenge") if p.id == situation)
    seat = "focus" if o.focus == 0 else "other"
    path = root / "learner3" / "challenge" / seat / o.id / "tape.npz"
    with np.load(path, allow_pickle=False) as f:
        b = f["b"][:count]
        puck = f["f"][:count, 4:10]
        cmd = f["commands"][:count, 0, :8]
        extra = f["extra"][:count, 0, :2]
    lag = np.concatenate([o.b[-skater.LAG - 1 : -1], b], axis=0)
    observations = []
    advice = []
    guest = Guest("link")
    for j in range(count):
        x = skater.view(b[j], lag[j], puck[j], o.roles, 0, np.zeros(8), j, 210)
        aim = (*extra[j], b[j, 0, 35])
        if j:
            guest.hold(aim)
        else:
            guest.sit(x, aim)
        said = guest.step(x)
        advice.append([said.get(k, cmd[j, i]) for i, k in enumerate(CONTROLS)])
        observations.append([x[k] for k in FIELDS[:152]])
    obs = np.array(observations, "f")
    prev = np.maximum(0, np.arange(count) - 1)
    h = flip(obs[:, 10])
    old = cmd[prev, 5:8] * h
    old[0] = reset_wrist(obs[:1])[0]
    rate = old - old[prev]
    rate[:2] = 0
    x = np.column_stack([features(obs, obs[prev], old, rate, cmd[:, :5]), pressure(obs, obs[prev])])
    with torch.inference_mode():
        inp = torch.from_numpy(((x - mu) / sd).clip(-6, 6))[None]
        z = model.eye(inp)
        r, _ = model.mind(z)
        hidden = model.motor[:2](torch.cat([z, r], -1))
        out = model.motor[2](hidden)
    targets = (np.asarray(advice)[:, 5:8] * h - old) / SCALE
    return hidden[0].numpy(), out[0].numpy(), targets, cmd[:, 5:8] * h, old


def moment(model, mu, sd, folder):
    """Unlabelled second moment of activations on the earlier student practice shifts."""
    from .fit import prepare

    width = model.motor[2].weight.shape[1]
    total = np.zeros((width, width))
    count = 0
    for path in sorted(folder.glob("ice-6-*/link-*.npz")):
        with np.load(path, allow_pickle=False) as f:
            d = dict(f)
        if not np.isin(d["coord"][:, 0], [i for i in range(1, 41) if i % 8]).all():
            raise ValueError("Use training shifts only")
        # Only observation vectors, actual requests and lengths contribute.
        d["trace"][:] = 0
        x, _, mask, _ = prepare(d, True)
        with torch.inference_mode():
            z = model.eye(torch.from_numpy(((x - mu) / sd).clip(-6, 6)))
            y, _ = model.mind(z)
            hidden = model.motor[:2](torch.cat([z, y], -1)).numpy()[mask[:, :, 0] > 0].astype("d")
        total += hidden.T @ hidden
        count += len(hidden)
    if not count:
        raise ValueError("Missing practice")
    return total / count


def local_key(event, anchor, cov):
    """Keep the equality constraints and minimize squared effect on common inputs."""
    scale = np.trace(cov) / len(cov)
    lmat = np.linalg.cholesky(cov + 0.0005 * scale * np.eye(len(cov)))
    key = direction(np.linalg.solve(lmat, event), np.linalg.solve(lmat, anchor.T).T)
    return np.linalg.solve(lmat.T, key)


def apply(model, h, key, desired):
    layer = model.motor[2]
    weight = layer.weight
    before = weight.detach().clone()
    with torch.no_grad():
        hx = torch.tensor(h)
        delta = desired - layer(hx)[1:3].numpy().astype("d")
        weight[1:3].add_(torch.from_numpy(np.outer(delta, key)).float())
        if not np.allclose(layer(hx)[1:3].numpy(), desired, atol=2e-6):
            raise ValueError("Missed target")
    return int(torch.count_nonzero(before - weight).item())


def edit(root, initial, dest, practice=None):
    torch.set_num_threads(1)
    if sha256(initial.read_bytes()).hexdigest() != THIRD:
        raise ValueError("Use student 3")
    m, mu, sd, n = load(initial)
    h, y, t, played, old = recording(root, "1v1-G051-13874", 101, m, mu, sd)
    good = recording(root, "1v1-G049-14390", 21, m, mu, sd)[0]
    # One failure at sample 332. Protect the prior low-blade posture at 322
    # and eight observations around a successful sweep identified independently.
    anchor = np.vstack([h[97], good[13:21]])
    key = direction(h[100], anchor)
    if not np.allclose(old[100, 1:] + y[100, 1:3] * SCALE[1:], played[100, 1:], atol=0.001):
        raise ValueError("Could not reproduce the original request")
    if practice:
        cov = moment(m, mu, sd, practice)
        new = local_key(h[100], anchor, cov)
        for i in (key, new):
            print("expected RMS pitch change", abs(t[100, 1] - y[100, 1]) * 10 * np.sqrt(i @ cov @ i))
        key = new
    count = apply(m, h[100], key, t[100, 1:])
    print("parameters", count, sum(p.numel() for p in m.parameters()))
    print("pitch yaw", played[100, 1:], old[100, 1:] + t[100, 1:] * SCALE[1:])
    print("predicted pitch shifts", np.round((h[93:101] @ key) * 10 * (t[100, 1] - y[100, 1]), 3))
    print("control residual", np.max(abs(anchor @ key)))
    save(
        dest,
        m,
        mu,
        sd,
        dict(
            **n,
            weightEdit=dict(
                source=THIRD,
                event="G051-13874 red 332",
                protect="G051-13874 red 322 and G049-14390 red decisions 13 through 20",
                changed=count,
                # Preserve the metadata on the pre-localization artifact.
                **({"practiceMoment": True} if practice else {}),
            ),
        ),
    )
    print(sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("initial", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--practice", type=Path)
    a = p.parse_args()
    edit(a.packet, a.initial, a.dest, a.practice)
