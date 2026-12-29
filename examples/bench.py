"""Reconstruct the house choices from saved CTU poses. No game process or server."""

from argparse import ArgumentParser
import csv
from pathlib import Path
import json
import numpy as np
from examples import rink
from phl_brains.ctu import openings
from phl_brains.ctu.protocol import Frame, timing

PACKS = (
    "team-2v2-g",
    "s5-dev",
    "lines-rush",
    "lines-full",
    "stride-2v2",
    "stride-dev",
    "cradle-lines",
    "cradle-full",
)
MODES = ("carry", "hold", "handle", "pass", "shoot")
TOLERANCE = 0.00002
REFERENCE = Path(__file__).with_name("bench.csv")
KEYS = ("red", "blue", "coach", "wrist", "peak")


def mode(name):
    if name not in PACKS:
        raise ValueError("Unknown team pack")
    info = json.loads((rink.ROOT / "progress" / "runs" / (name + ".json")).read_bytes())["spec"]
    if info["mode"] not in ("2v2-g", "5v5"):
        raise ValueError("Unknown game format")
    return info["mode"]


def commands_for_house(team, fmt, leg, tape):
    """Replay the full history. Never advance the puck with a changed request."""
    play = openings.schedule([leg["start"]], fmt)[0]
    if not np.array_equal(play.roles, leg["roles"]):
        raise ValueError("Mismatched roster")
    team.skating.assign(1)
    team.begin(play)
    unchanged = [i for i in np.flatnonzero(play.roles) if i not in (0, 5)]
    commands = []
    wrists = []
    wi = 0
    peak = np.zeros(2)
    for k, saved in enumerate(tape["commands"]):
        frame = Frame(*(tape[key][k].copy() for key in ("f", "spin", "b", "extra")))
        u = team.step(frame)
        wrist = team.skating.wrists(frame, k, u)
        n = timing(k)
        targets = np.zeros((n, 10, 4), "<f4")
        for i, m in wrist.items():
            targets[:, i, 0] = 1
            targets[:, i, 1:] = m
        recorded = tape["wrists"][wi : wi + n]
        wi += n
        v = u.copy()
        # Ice.pack suppresses pads outside the slide. Goalies are never league entry slots.
        v[(u[:, 3] == 0) & (play.roles == 3), 8:10] = 0
        peak = np.maximum(
            peak,
            [
                np.max(abs(v[unchanged] - saved[unchanged])),
                np.max(abs(targets[:, unchanged] - recorded[:, unchanged])),
            ],
        )
        if not np.isfinite(peak).all() or peak.max() > TOLERANCE:
            raise ValueError(f"House replay differs at command {k}, maximum errors {peak}")
        wrists.append(targets[:, [0, 5]])
        commands.append(v[[0, 5]])
    if wi != len(tape["ticks"]) or not unchanged or set(team.guards) != {4, 9}:
        raise ValueError("Incomplete match")
    red, blue = team.skating.benches
    return dict(
        red=np.asarray(red.logs, "<f8").reshape(-1, 36),
        blue=np.asarray(blue.logs, "<f8").reshape(-1, 36),
        coach=np.asarray(commands, "<f4"),
        wrist=np.concatenate(wrists, axis=0),
        peak=peak,
    )


def validate(data, leg):
    n = leg["frames"]
    ticks = leg["physics"]["ticks"]
    if set(data) != set(KEYS) or any(v.dtype.kind != "f" or not np.isfinite(v).all() for v in data.values()):
        raise ValueError("Invalid recording")
    if (
        data["peak"].shape != (2,)
        or data["peak"].max() > TOLERANCE
        or data["peak"].min() < 0
        or data["coach"].shape != (n, 2, 12)
        or data["wrist"].shape != (ticks, 2, 4)
        or not np.isin(data["wrist"][..., 0], [0.0, 1.0]).all()
    ):
        raise ValueError("Mismatched clocks")
    for side, color in enumerate(("red", "blue")):
        t = data[color]
        if t.ndim != 2 or t.shape[1] != 36 or t.dtype != np.dtype("<f8"):
            raise ValueError("Unknown bench data")
        if (
            not np.isin(t[:, 0], np.arange(n)).all()
            or (np.diff(t[:, 0]) <= 0).any()
            or not np.isin(t[:, 1], np.arange(5 * side, 5 * side + 4)).all()
            or not np.isin(t[:, 2], np.arange(5)).all()
            or not np.allclose(t[:, 21:26].sum(1), 1.0, atol=1e-7, rtol=0)
            or (t[:, 21:26] < 0).any()
            or not np.array_equal(t[:, 2], t[:, 21:26].argmax(1))
            or not np.isin(t[:, 4], [-1, *range(5 * side, 5 * side + 4)]).all()
            or ((t[:, 2] == 3) & (t[:, 4] < 0)).any()
        ):
            raise ValueError(f"Invalid {color} decisions")


def differences(data, tape):
    """One boolean per decision and entry slot for skating, wrist aim or substep path."""
    u = data["coach"]
    diff = np.abs(tape["commands"][:, [0, 5]] - u) > TOLERANCE
    step = np.abs(tape["wrists"][:, [0, 5]] - data["wrist"]) > TOLERANCE
    ends = np.cumsum([timing(k) for k in range(len(u))])
    if ends[-1] != len(step):
        raise ValueError("Wrong number of wrist samples")
    override = np.logical_or.reduceat(step.any(2), np.r_[0, ends[:-1]], axis=0)
    return diff[:, :, :5].any(2), diff[:, :, 5:8].any(2), override


def fields(name, j, leg, data, tape):
    """Tabulate actual decisions, including both sides and all changes to the proposed pass."""
    validate(data, leg)
    feet, aim, path = differences(data, tape)
    wrist = aim | path
    rows = np.concatenate([data["red"], data["blue"]])
    starts = np.r_[0, np.cumsum([timing(k) for k in range(len(aim))])]
    for i in np.lexsort((rows[:, 1], rows[:, 0])):
        r = rows[i]
        k, actor, choice, index, receiver = map(int, r[:5])
        # A bench choice is made at the start of a command, before its first physical tick.
        entry = actor in (0, 5)
        side = actor // 5
        shift = slice(k, k + 12)
        after = slice(k + 1, k + 13)

        def changes(mask, part=shift):
            return int(mask[part, side].sum()) if entry else 0

        decision = dict(
            pack=name,
            leg=j,
            start=leg["start"],
            candidate_slot=5 * ((j - 1) % 2),
            command=k,
            tick=int(starts[k]),
            actor=actor,
            entry_slot=int(entry),
            action=MODES[choice],
            index=index,
            receiver=receiver,
            has_pass=int(receiver >= 0),
            pass_count=int(r[8]),
            shot_count=int(r[9]),
            gap=r[7],
            distance=r[5],
            pass_value=r[29] if receiver >= 0 else None,
            progress=r[17] if receiver >= 0 else None,
            secure=r[18] if receiver >= 0 else None,
            stolen=r[19] if receiver >= 0 else None,
        )
        for key, a in [("p", 21), ("value", 26), ("intent", 31)]:
            decision.update({key + "_" + m: r[a + c] for c, m in enumerate(MODES)})
        decision.update(
            frames=min(12, len(wrist) - k),
            wrist_changed=int(changes(wrist) > 0),
            changed_commands=changes(wrist),
            aim_changes=changes(aim),
            path_changes=changes(path),
            feet_changes=changes(feet),
            following_frames=min(12, len(wrist) - k - 1),
            following_changes=changes(wrist, after),
        )
        yield decision


def format_row(row):
    return {
        k: format(float(v), ".10g") if isinstance(v, (np.floating, float)) else "" if v is None else str(v)
        for k, v in row.items()
    }


def replay(name, folder, dest, *, fetch=False, leg_number=None, weights=None):
    """Run the public house networks on recordings and validate untouched controls."""
    import torch
    from phl_brains.ctu import cli, house, assets

    cli.numerics()
    fmt = mode(name)
    Path(dest).mkdir(exist_ok=True, parents=True)
    with torch.inference_mode():
        team = house.load(assets.weights(weights, download=fetch and not weights))
        for j, leg, tape in rink.readings(name, folder, fetch=fetch, audit=True):
            if leg_number is not None and leg_number != j:
                continue
            path = Path(dest) / f"{name}-{j:02d}.npz"
            if path.exists():
                raise FileExistsError(f"Use a new output folder for {path.name}")
            data = commands_for_house(team, fmt, leg, tape)
            validate(data, leg)
            with path.open("xb") as f:
                np.savez_compressed(f, **data)
            print(name, j, len(data["red"]) + len(data["blue"]), "choices, errors", data["peak"], flush=True)
            yield from fields(name, j, leg, data, tape)


def choices(name, leg_number=None):
    """Read verified bench choices from the repository with no network access."""
    with REFERENCE.open(encoding="ascii", newline="") as f:
        for row in csv.DictReader(f):
            if row["pack"] == name and (leg_number is None or int(row["leg"]) == leg_number):
                yield row


def compare(rows, baseline):
    if not rows or len(rows) != len(baseline):
        raise ValueError("Missing or additional choices")
    peak = 0.0
    for a, b in zip(rows, baseline, strict=True):
        if set(a) != set(b):
            raise ValueError("Different fields")
        for k, x in a.items():
            if x == b[k]:
                continue
            if k in ("pack", "start", "action") or not x or not b[k]:
                raise ValueError(f"Different option at {a['leg']} / {a['command']} in {k}")
            delta = abs(float(x) - float(b[k]))
            if not np.isfinite(delta) or delta > TOLERANCE:
                raise ValueError(f"Different value at {a['leg']} / {a['command']} in {k}")
            peak = max(peak, delta)
    return peak


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("name", choices=PACKS)
    p.add_argument("--leg", type=int, choices=range(1, 13))
    p.add_argument("--replay", type=Path, help="Reconstruct the house decisions into a fresh folder")
    p.add_argument("--rink", type=Path, default=rink.DEFAULT)
    p.add_argument("--weights", type=Path)
    p.add_argument(
        "--fetch", action="store_true", help="Download missing tapes and house weights for reconstruction"
    )
    args = p.parse_args()
    baseline = list(choices(args.name, args.leg))
    if args.replay:
        rows = [
            format_row(row)
            for row in replay(
                args.name, args.rink, args.replay, fetch=args.fetch, leg_number=args.leg, weights=args.weights
            )
        ]
        if baseline:
            print("Largest numerical difference from bench.csv", compare(rows, baseline))
        path = args.replay / f"{args.name}-{args.leg or 'all'}.csv"
        with path.open("x", newline="", encoding="ascii") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        if not baseline:
            p.error("No published rows for this pack yet. Run with --replay instead.")
        rows = baseline
    passes = [r for r in rows if r["action"] == "pass"]
    by_entry = [r for r in passes if r["entry_slot"] == "1"]
    changed = [r for r in by_entry if r["wrist_changed"] == "1"]
    print(
        len(rows),
        "bench choices,",
        len(passes),
        "pass calls,",
        len(by_entry),
        "at entry slots,",
        len(changed),
        "with wrist changes",
    )


if __name__ == "__main__":
    main()
