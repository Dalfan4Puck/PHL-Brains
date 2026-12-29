"""Recount the Pocket wrist turns and audit eight 1v1 shifts. NumPy only."""

from argparse import ArgumentParser
from pathlib import Path
import io
import json
from zipfile import ZipFile
import numpy as np

from examples.drive.duels import verified
from phl_brains import CONTROLS, FIELDS, compile_brain
from phl_brains.ctu import series, report, geometry
from research.entries import run as entries

URL = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-pocket-v1/"
ASSETS = {
    "pocket-turns.npz": (8394315, "f5172f5ed691de6a778ebeefd4cd5018e7fa9ba20a77d4d2e82e880c3f21058c"),
    "pocket-inside.zip": (14766408, "ad8dcd58dc39647c1fdfa8397291cbe893c2252e7dc1ef9203c2ab46ffca340d"),
    "pocket-inside.json": (84004, "f89110d283d0f0911cca4225736c8476b10c6d883fffaa22e166d6834f66b8fb"),
    "pocket-inputs.npz": (2185043, "801f0b313a4d1ae00f692bd7e3351c372f6101eb62ac2031729fce1b97013312"),
}
INSIDE = "de3cc5dbaa7a7b1a4482845417eea44b8390bc2a62824caf194a50b20be775f4"
DEFAULT = Path("local/pocket-ctu")


def asset(folder, name, fetch=False):
    return verified(folder, name, fetch, assets=ASSETS, base=URL)


def arrays(name, folder=DEFAULT, fetch=False):
    with np.load(io.BytesIO(asset(folder, name, fetch)), allow_pickle=False) as f:
        return dict(f)


def split(turns):
    """Angles and sides are measured before the first action, with the same denominator for every arm."""
    entries.validate(turns)
    z = turns["obs"]
    angle = np.degrees(np.abs(np.arctan2(z[..., 30], z[..., 31])))
    matched = np.ptp(z[:, :, 0], axis=1).max(-1) < 0.0001
    side = z[:, 0, 0, 10] * z[:, 0, 0, 30] > 0
    group = matched & (angle[:, 0, 0] >= 25)
    end = turns["custody"][:, :, -15:].mean(-1)
    facing = end * (angle[:, :, -1] <= 30)
    for title, keep in (("Both", group), ("Stick", group & side), ("Other", group & ~side)):
        for suffix, mask in (("", keep), (" G089", keep & (turns["game"] == 89))):
            if mask.any():
                yield title + suffix, int(mask.sum()), end[mask].mean(0), facing[mask].mean(0)


def study(folder=DEFAULT, fetch=False):
    legs = json.loads(asset(folder, "pocket-inside.json", fetch))["legs"]
    if len(legs) != 8 or any(leg["players"][j % 2]["brain"] != INSIDE for j, leg in enumerate(legs)):
        raise ValueError("Unexpected pairing")
    spec = dict(
        starts=[[f"D{i + 1:02d}", leg["pose"]] for i, leg in enumerate(legs[::2])],
        game="B1692",
        ctu="0.6a-b1127",
        mode="1v1-g",
        solo=False,
        frames=900,
        roles=[[1, 0, 0, 0, 3] * 2 for _ in range(4)],
        brains=[p["brain"] for p in legs[0]["players"]],
    )
    return dict(legs=legs, spec=spec, summary=report.summarize(spec, legs))


def shifts(folder=DEFAULT, fetch=False):
    """Each shift with inputs, assignments, tape and event log. The candidate alternates red then blue."""
    d = arrays("pocket-inputs.npz", folder, fetch)
    legs = study(folder, fetch)["legs"]
    packet = io.BytesIO(asset(folder, "pocket-inside.zip", fetch))
    with ZipFile(packet) as z:
        for j, leg in enumerate(legs):
            tape = io.BytesIO(z.read(f"leg-{j + 1:02d}.npz"))
            series.audit_tape(tape, leg)
            tape.seek(0)
            with np.load(tape, allow_pickle=False) as t:
                a, b = d["offset"][j : j + 2]
                if b - a != leg["frames"]:
                    raise ValueError("Decision count differs")
                yield j + 1, leg, dict(t), d["obs"][a:b], d["assigned"][a:b]


def verify(brain, obs, assigned, commands):
    if brain.digest != INSIDE:
        raise ValueError("Use the original Pocket Turn JSON for this check")
    state = (0.0,) * 8
    actions = []
    for k, row in enumerate(obs):
        r = brain.step(dict(zip(FIELDS, row.tolist(), strict=True)), state)
        state = r.memory
        actions.append([r.controls[q] for q in CONTROLS])
        if not np.array_equal(assigned[k], [q in r.assigned for q in CONTROLS]):
            raise ValueError(f"Wrist or foot assignments differ at decision {k}")
    if not np.allclose(commands, np.array(actions, "f"), atol=0.00001, rtol=0):
        raise ValueError("Controls differ")


def movie(folder):
    from progress.build import film

    clips = []
    for _, _, t, _, _ in shifts(folder):
        b = t["b"]
        people = np.concatenate((b[..., [4, 6]], geometry.blade(b)[0][..., [0, 2]]), axis=-1)
        rows = np.column_stack((t["f"][:, 4:7], people.reshape(len(b), -1)))
        clips.append(np.rint(rows * 100).astype(int).tolist())
    key = "pocket-inside"
    raw = film(study(folder), clips, dict(candidate="Pocket", opponent="Gather", id=key))
    link = b"https://github.com/Dalfan4Puck/PHL-Brains/tree/main/research/pocket_ctu"
    return raw.replace(f"../index.html?run={key}".encode(), link).replace(b"All benchmarks", b"Pocket study")


def fast_carries(folder=DEFAULT):
    """Run the common one-second carry test on Pocket's shifts on both sides."""
    from progress.form import windows, summary, open_ice

    rows = []
    for j, leg, t, _, _ in shifts(folder):
        raw = t["b"][1:]
        b = np.zeros((*raw.shape[:2], 20), "f")
        b[:, :, :2] = raw[:, :, [4, 6]]
        b[:, :, 2:4] = raw[:, :, [11, 13]]
        b[:, :, 4:6] = geometry.body_axes(raw)[1]
        b[:, :, 7:10] = geometry.blade(raw)[0]
        b[:, :, 19] = raw[:, :, 3]
        for m in windows(
            np.rint(t["f"][1:, 4:10] * 1000) / 1000,
            np.rint(b * 1000) / 1000,
            np.array(leg["roles"]),
            (5 * ((j - 1) % 2),),
        ):
            if open_ice(m):
                rows.append(dict(m, key=f"{leg['start']}.{j}"))
    return summary(rows)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=DEFAULT)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--brain", type=Path, help="Recompute decisions from the original Pocket Turn JSON")
    p.add_argument("--film", action="store_true")
    args = p.parse_args()
    brain = compile_brain(args.brain.read_bytes()) if args.brain else None
    turns = arrays("pocket-turns.npz", args.dir, args.fetch)
    print("End control and end control facing the net, %")
    print(*entries.NAMES)
    for title, n, end, ready in split(turns):
        print(title, n, (end * 100).round(2), (ready * 100).round(2))
    count = ticks = 0
    for j, leg, t, obs, assigned in shifts(args.dir, args.fetch):
        actor = 0 if j % 2 else 5
        if brain is not None:
            verify(brain, obs, assigned, t["commands"][:, actor, :8])
        count += len(obs)
        ticks += len(t["ticks"])
        for e in leg["events"]:
            if e["event"] == "shot" and e["actor"] == actor:
                k = (e["tick"] - 1) * 3 // 10
                use = assigned[max(0, k - 7) : k + 1, 7]
                print(
                    "Shift",
                    j,
                    "tick",
                    e["tick"],
                    e["result"],
                    e["speed"],
                    "m/s, yaw assigned",
                    int(use.sum()),
                    "of",
                    len(use),
                )
    print("Fast carries", fast_carries(args.dir))
    print("Shift goals", study(args.dir)["summary"]["goals"])
    print(ticks, "physics ticks and", count, "decisions", "matched" if brain else "recorded")
    if args.film:
        t = movie(args.dir)
        path = args.dir / "pocket.html"
        if path.exists():
            if path.read_bytes() != t:
                raise FileExistsError(path)
        else:
            with path.open("xb") as stream:
                stream.write(t)
        print(path)


if __name__ == "__main__":
    main()
