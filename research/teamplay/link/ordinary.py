"""Match a local candidate against Outlet in ten public, replay-based development poses."""

import csv
import json
from pathlib import Path

import numpy as np

from phl_brains.ctu import install, openings, report, series
from research import replays
from research.more_starts import rebuild as rb

PAIRS = ("G106", "G107")


def build(folder, mode="5v5"):
    if mode not in ("1v1-g", "2v2-g", "5v5"):
        raise ValueError("Bad lineup")
    with (rb.HERE / "starts.csv").open(encoding="utf8", newline="") as f:
        table = [r for r in csv.DictReader(f) if r["bank"] == "A" and r["game"] in PAIRS]
    if len(table) != 10:
        raise ValueError("Inconsistent bank A subset")
    rules = rb.learn(sum(rb.six(), []))
    deck = {}
    for name in PAIRS:
        if name not in replays.games("train"):
            raise ValueError("Use only public training games")
        source = replays.read(name, folder)
        for r in table:
            if r["game"] != name:
                continue
            (at,) = np.flatnonzero(
                (source["shift"] == int(r["shift"])) & (source["offset"] == int(r["offset"]))
            )
            pos = np.searchsorted(source["start"], at, "right") - 1
            if at - source["start"][pos] < 33:
                raise ValueError("Missing history")
            history = slice(at - 33, at + 1)
            order = [*map(int, r["red_slots"].split()), 4, *map(int, r["blue_slots"].split()), 9]
            a = source["skaters"][history][:, order].astype("f8")
            a[..., :16] /= 1000
            h = source["hand"][pos][order].astype("f8")
            b = rb.rebuild(a, np.tile(h, (34, 1)), rules).astype("f4")
            f = np.zeros((34, 12), "f")
            f[:, 0] = np.arange(-33, 1)
            f[:, 4:10] = source["ice"][history] / 1000
            p = openings.Opening(
                r["id"],
                r["puck"],
                int(r["focus"]),
                f,
                b,
                np.array([1, 1, 2, 2, 3] * 2, "i1"),
                np.array([0, 0, 0, 1, 0, 0, 0], "f"),
            )
            rb.validate(b[-1])
            if not np.isfinite(b).all() or not np.isfinite(f).all():
                raise ValueError("Invalid pose")
            deck[p.id] = openings.adapt(p, mode)
    return [deck[r["id"]] for r in table]


def run(brains, folder, source, mode, resume=False):
    import torch

    from phl_brains.ctu import cli, house, runner

    torch.set_num_threads(1)
    cli.numerics()
    folder = Path(folder).resolve()
    if folder.is_relative_to(install.CACHE) or folder.is_relative_to(series.ROOT):
        raise ValueError("Choose a new local research folder")
    deck = build(source, mode)
    version = series.cached_version("B1692")
    runtime, engine = install.installed(version)
    spec = series.specification(engine, deck, brains, 900, True, True)
    # Record a distinct opening digest. These research shifts are outside the competition.
    spec.update(
        openings=install.fingerprint(spec["starts"]),
        research="PHL ordinary A106-107",
        source="public estimates",
    )
    if resume:
        if json.loads((folder / "series.json").read_bytes()) != spec:
            raise ValueError("Different models, openings or runtime")
    else:
        folder.mkdir(exist_ok=False, parents=True)
        series.store(folder / "series.json", spec)
    records = []
    for j in range(2 * len(deck)):
        play = deck[j // 2]
        if resume and series.record_file(folder, j).exists():
            records.append(series.load_receipt(folder, spec, j))
            continue
        pair = brains[::-1] if j % 2 else brains
        path = folder / f"shift-{j + 1:02d}-{play.id}"
        if path.exists():
            # Retain partial attempts after an interrupted native run.
            from uuid import uuid4

            path = folder / f"shift-{j + 1:02d}-{play.id}-{uuid4().hex[:12]}"
        if series.revision() != spec["runner"] or install.installed(version)[1] != engine:
            raise ValueError("Runner changed")
        team = house.load()
        leg = runner.leg(team, runtime, version.ctu, play, pair, 900, path, traces=True, save_ticks=True)
        del team
        report.validate_leg(leg, spec, j)
        if j % 2 and leg["initial"] != records[-1]["result"]["initial"]:
            raise ValueError("Unpaired reset")
        receipt = dict(
            series=install.fingerprint(spec),
            directory=path.name,
            result=leg,
            files={k: install.sha(path / k) for k in series.outputs(spec)},
        )
        series.store(series.record_file(folder, j), receipt)
        records.append(receipt)
        print(j + 1, mode, play.id, "goal", leg["goal"], "commands", leg["frames"], flush=True)
    series.publish_local(folder, spec, records)
    series.audit(folder, brains)
