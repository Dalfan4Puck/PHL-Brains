"""Run matched practice pairs with the same learned wrist or the full 1v1 skater."""

from pathlib import Path

import numpy as np

from .turn import Turn, actions, importance, projected


def choose(net, body, puck, old, previous):
    from phl_brains.ctu.geometry import body_axes

    from .turn_roll import scene

    h = body[1]
    base = scene(body, puck, old)
    g = body_axes(body)[1]
    base[13] = np.clip((g[0] * previous[1] - g[1] * previous[0]) * 30 * h, -5.8, 5.8)
    batch = np.repeat(base[None], len(actions) + 1, axis=0)
    last = batch[:, 15:20].copy()
    batch[1:, 15:20] = actions
    y = net.raw(projected(batch, last)) @ importance
    delta = y - y[:, :1]
    merit = delta.mean(0) - 0.34 * delta.std(0)
    merit -= np.abs(batch[:, 15:20] - last) @ np.array([0.009, 0.010, 0.009, 0.014, 0.025])
    move = batch[merit.argmax(), 15:20].copy()
    move[0] *= h
    return move


def practice(here, dest, n, refit):
    from .turn_roll import Nerve, Value, frame, geometry, open_ice, play, protocol

    dest.mkdir(parents=True, exist_ok=False)
    fit = Turn(here / "turn-sync.npz", refit)
    model = Nerve(here / "nerve1.npz")
    value = Value(here / "value1.npz")
    with np.load(here / "practice_offer1.npz", allow_pickle=False) as z:
        bodies, pucks, m = z["body"], z["puck"], z["coords"]
    ix = np.random.default_rng(1478).permutation(np.flatnonzero((m[:, 0] >= 47) & (m[:, 0] <= 48)))[:n]
    scores = []
    changed = 0
    with open_ice(dest / "sim") as ice:
        for ex in ix:
            b = np.zeros((10, 48), "f")
            b[0] = bodies[ex, -1]
            if frame(b[0, 4], b[0, 6]) < 0.45:
                continue
            ang = protocol.angles(b)
            f = np.zeros(12, "f")
            f[4:10] = pucks[ex]
            old = b[0, [36, 37, 19, 20, 21]].copy()
            rng = np.random.default_rng(789 + int(ex))
            f[[7, 9]] += rng.normal(0, 2.0) * geometry.body_axes(b[0])[0]
            alt = choose(fit, b[0], f, old, geometry.body_axes(bodies[ex, -2])[1])
            differs = np.any(old != alt)
            changed += int(differs)
            raw = play(ice, model, value, b, f, ang, old, old)
            selected = play(ice, model, value, b, f, ang, alt, old) if differs else raw
            x, s, h = map(np.stack, zip(raw, selected))
            scores.append(s)
            np.savez_compressed(dest / f"{ex:04d}.npz", x=x, score=s, trace=h, coord=m[ex])
    if ice.certify() != (len(scores) + changed) * 135:
        raise ValueError("Unexpected physics tick count")
    a = np.stack(scores)
    print("Practice starts", len(a), "changed", changed)
    print("Columns show original feet, chosen feet")
    print("Held from first touch for at least half a second", (a[:, :, 1] >= 50).sum(0))
    print("Moving control in seconds", a[:, :, 4].sum(0) * 0.01)


def boards():
    from phl_brains.ctu.geometry import board
    from research.response.__main__ import situations

    return [
        q
        for q in situations()
        if not q.kind.startswith("loose ") and float(board(q.f[None, -1, [4, 6]])[0][0]) < 3.5
    ]


def duels(here, dest, n, mode, refit, rail):
    import torch

    from research.brain import apprentice, player
    from research.response import verify
    from research.response.__main__ import loose, play

    from ..edge import Edge
    from ..release import Aligned
    from ..together import Join
    from .race import Guard, Race, Rail
    from .sync import Sync

    torch.set_num_threads(1)
    w = verify(here, release=True, edge=True)
    dest.mkdir(parents=True, exist_ok=False)
    for i, op in enumerate((boards() if rail else loose())[:n]):
        for seat, slot in [("focus", op.focus), ("other", 5 - op.focus)]:
            seed = (17340 if rail else 950) + i
            base = player.Player(
                w / "pupil-b-brain.npz", seed=seed, style=apprentice.style("teacher"), **apprentice.NIGHT
            )
            feet = (
                Edge(base, w)
                if mode == "edge"
                else dict(sync=Sync, race=Race, wall=Rail, guard=Guard)[mode](base, w, refit)
            )
            actor = Aligned(Join(feet, w, coupled=True), w, feedback=True)
            play(
                dest / seat / op.id,
                w,
                op,
                ["red", "blue"][slot // 5],
                6 if rail else 7,
                seed,
                "teacher",
                mode,
                actor=actor,
            )


def main():
    from argparse import ArgumentParser

    arg = ArgumentParser(description=__doc__)
    arg.add_argument("mode", choices=["practice", "edge", "sync", "race", "wall", "guard"])
    arg.add_argument("--weights", type=Path, default=Path("local/response"))
    arg.add_argument("--out", type=Path, required=True)
    arg.add_argument("--count", type=int)
    arg.add_argument("--refit", action="store_true", help="Use a local turn model")
    arg.add_argument("--boards", action="store_true", help="Use the additional 1v1 starts near the wall")
    a = arg.parse_args()
    if a.boards and a.mode == "practice":
        arg.error("Use --boards in a 1v1 mode")
    limit = 120 if a.mode == "practice" else len(boards()) if a.boards else 15
    n = a.count if a.count is not None else limit
    if not 1 <= n <= limit:
        arg.error(f"Use 1 to {limit} starts")
    if a.mode == "practice":
        practice(a.weights, a.out, n, a.refit)
    else:
        duels(a.weights, a.out, n, a.mode, a.refit, a.boards)


if __name__ == "__main__":
    main()
