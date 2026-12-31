"""Run a policy on the observations it originally saw and verify its actions and readout."""

from pathlib import Path
import json
import argparse
import numpy as np
import torch
from .run import Team, digest


@torch.inference_mode()
def verify(team, model, path, role):
    meta = json.loads((path / "duel.json").read_bytes())
    seat = (meta["carrier"] // 5) ^ role
    expected = "six" if model == "six" else digest(Path(model))
    if meta["players"][role] != expected:
        raise ValueError("Wrong player weights")
    actor = team.new(model, meta["seed"] + role)
    actor.reset()
    key = f"read_{seat}"
    with np.load(path / "views.npz", allow_pickle=False) as f:
        obs = f["obs"][:, seat]
        status = f[key] if key in f else None
    with np.load(path / "tape.npz", allow_pickle=False) as f:
        controls = f["commands"][:, seat * 5, :8]
    out = []
    roles = np.array([1, 0, 0, 0], "i4")
    x = np.zeros((4, 152), "f")
    for i, (o, cmd) in enumerate(zip(obs, controls, strict=True)):
        x[0] = o
        u = actor.step(x.copy(), roles.copy())[0]
        if not np.array_equal(u, cmd):
            raise ValueError(
                f"Changed action at {path.name} decision {i} seat {seat}, worst error {abs(u - cmd).max()}"
            )
        if hasattr(actor, "info"):
            out.append(actor.info.copy())
    values = np.stack(out) if out else None
    if status is not None and not np.array_equal(values, status):
        raise ValueError(f"Changed readout in {path.name}")
    return key, values, len(controls)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("brain", "wrist", "matches"):
        p.add_argument(k, type=Path)
    p.add_argument("model")
    p.add_argument("--carrier", action="store_true")
    p.add_argument("--dest", type=Path)
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    torch.set_num_threads(1)
    team = Team(a.brain, a.wrist)
    total = 0
    games = 0
    for file in sorted(a.matches.glob("*/duel.json")):
        d = file.parent
        if a.only and d.name not in a.only:
            continue
        name, output, n = verify(team, a.model, d, 0 if a.carrier else 1)
        if a.dest and output is not None:
            a.dest.mkdir(exist_ok=True, parents=True)
            with (a.dest / (d.name + ".npz")).open("xb") as f:
                np.savez_compressed(f, **{name: output})
        total += n
        games += 1
    if not games:
        raise ValueError("No shifts to replay")
    print(games, "games", total, "actions reproduced")
