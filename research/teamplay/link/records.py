"""Replay the original 96 Link trials on saved inputs and inspect both teams' decisions."""

import io
import json
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from examples.drive.duels import verified
from phl_brains import CONTROLS, FIELDS
from phl_brains.ctu import report, series
from phl_brains.ctu.install import encoded
from research.teamplay import stock
from research.teamplay.play import totals

from .resources import ASSETS

BASE = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-link-v1/"
DEFAULT = Path("local/link")
TRIALS = {
    "duel": ("Link", "Outlet", "1v1-g"),
    "pair": ("Link", "Outlet", "2v2-g"),
    "team": ("Link", "Outlet", "5v5"),
    "lanes": ("Lanes", "Cradle Lines", "5v5"),
    "feet": ("Feet", "Cradle Lines", "5v5"),
    "switch": ("Link", "Cradle Lines", "5v5"),
}
# 30 Hz command numbers, zero-based. Reconstructed independently by --decisions.
SWINGS = {
    2: [654],
    6: [711, 851],
    8: [485],
    11: [599],
    13: [34],
    14: [318, 500],
    15: [479],
    16: [482],
    18: [100, 576, 622, 642],
    20: [61],
}


def read(name, ext, folder, fetch):
    if name not in TRIALS:
        raise ValueError("Unknown trial")
    return verified(folder, "link-" + name + ext, fetch, assets=ASSETS, base=BASE)


def metadata(name, folder=DEFAULT, *, fetch=False):
    doc = json.loads(read(name, ".json", folder, fetch))
    spec = doc["spec"]
    legs = doc["legs"]
    candidate, opponent, mode = TRIALS[name]
    if (doc["pack"], doc["candidate"], doc["opponent"], spec["mode"]) != (
        "link-" + name,
        candidate,
        opponent,
        mode,
    ):
        raise ValueError("Different players or lineup")
    if spec["brains"][1] != stock.BRAINS[opponent] or spec["game"] != "B1692" or spec["ctu"] != "0.6a-b1127":
        raise ValueError("Different house opponent or build")
    if len(legs) != (20 if opponent == "Outlet" else 12):
        raise ValueError("Missing paired shifts")
    if opponent == "Outlet" and any(
        l["players"][1 - i % 2]["changed"] or l["players"][1 - i % 2]["fired"] for i, l in enumerate(legs)
    ):
        raise ValueError("Unexpected changes on the control side")
    doc["summary"] = report.summarize(spec, legs)
    return doc


def inputs(name, folder=DEFAULT, *, fetch=False):
    """The featured forward's original observation rows, in FIELDS order."""
    doc = metadata(name, folder, fetch=fetch)
    with np.load(io.BytesIO(read(name, "-inputs.npz", folder, fetch)), allow_pickle=False) as z:
        obs = z["obs"]
        offset = z["offset"]
    lengths = [l["frames"] for l in doc["legs"]]
    if (
        obs.dtype.str != "<f8"
        or obs.shape != (sum(lengths), 160)
        or not np.isfinite(obs).all()
        or not np.array_equal(offset, np.cumsum([0] + lengths))
    ):
        raise ValueError("Wrong observation layout")
    return tuple(np.split(obs, offset[1:-1]))


def bundle(name, ext, folder, fetch, n):
    with ZipFile(io.BytesIO(read(name, ext, folder, fetch))) as z:
        files = [f"leg-{j:02d}.npz" for j in range(1, n + 1)]
        if z.namelist() != files:
            raise ValueError("Unexpected shift list")
        for k in files:
            yield io.BytesIO(z.read(k))


def shifts(name, folder=DEFAULT, *, fetch=False, audit=False):
    """Leg, outcome and 30/100 Hz arrays. The featured player is red first."""
    legs = metadata(name, folder, fetch=fetch)["legs"]
    for j, (item, raw) in enumerate(
        zip(legs, bundle(name, ".zip", folder, fetch, len(legs)), strict=True), 1
    ):
        if audit:
            series.audit_tape(raw, item)
            raw.seek(0)
        with np.load(raw, allow_pickle=False) as data:
            yield j, item, dict(data)


def plans(name, folder=DEFAULT, *, fetch=False):
    from examples import bench

    if name == "duel":
        raise ValueError("No teammates in the duel")
    legs = metadata(name, folder, fetch=fetch)["legs"]
    for l, raw in zip(legs, bundle(name, "-plans.zip", folder, fetch, len(legs)), strict=True):
        with np.load(raw, allow_pickle=False) as z:
            data = dict(z)
        bench.validate(data, l)
        yield data


def associate(leg, rows):
    """Find the next measured transfer or shot. Association does not establish intent."""
    for i, r in enumerate(rows):
        if r["action"] not in ("pass", "shoot"):
            continue
        start = r["tick"]
        stop = start + (200 if r["action"] == "pass" else 60)
        later = next(
            (
                q["tick"]
                for q in rows[i + 1 :]
                if q["action"] in ("pass", "shoot") and q["actor"] == r["actor"]
            ),
            stop,
        )
        events = [
            e
            for e in leg["events"]
            if start <= e["tick"] < min(stop, later) and e["event"] in ("transfer", "shot")
        ]
        event = min(events, key=lambda e: e["tick"], default=None)
        match = (
            event is not None
            and event["actor"] == r["actor"]
            and (
                (event["event"] == "shot" and r["action"] == "shoot")
                or (
                    event["event"] == "transfer"
                    and r["action"] == "pass"
                    and event["receiver"] == r["receiver"]
                )
            )
        )
        yield dict(r, matched=int(match), event_tick=event["tick"] if event else None)


def verify(j, leg, tape, observed, model=None):
    """Rebuild the observation hash. With a model, compare the actual commands too."""
    from examples import handoff

    state = handoff.ZERO
    seal = sha256()
    commands = []
    starts = []
    side = (j - 1) % 2
    for k, row in enumerate(observed):
        x = dict(zip(FIELDS, row.tolist(), strict=True))
        seal.update(encoded(x) + b"\n")
        if model is not None:
            r = model.step(x, state)
            state = r.memory
            commands.append([r.controls[key] if key in r.assigned else x["base." + key] for key in CONTROLS])
            if state[31] == 2:
                starts.append(k)
    if seal.hexdigest() != leg["players"][side]["observations"]:
        raise ValueError(f"Different inputs in leg {j}")
    if model is not None and not np.allclose(
        np.asarray(commands, "f"), tape["commands"][:, 5 * side, :8], atol=0.0002, rtol=0
    ):
        raise ValueError(f"Different controls in leg {j}")
    return starts


def rows(doc, forward=False):
    for side in (0, 1):
        result = Counter()
        for i, l in enumerate(doc["legs"]):
            actor = i % 2 ^ side
            team = totals(l, actor)
            if forward:
                result.update(l["metrics"][5 * actor])
                result.update(gf=team["gf"], ga=team["ga"])
            else:
                result.update(team)
            result.update(legs=1, ticks=l["physics"]["ticks"], commands=l["frames"])
        who = doc["opponent" if side else "candidate"]
        yield dict(player=who, scope="forward" if forward else "team", **result)


def run(name, folder=DEFAULT, *, fetch=False, audit=False, decisions=False, calls=False, film=None):
    doc = metadata(name, folder, fetch=fetch)
    connected = decisions or audit
    if connected or calls or film is not None:
        from examples import bench

        obs = inputs(name, folder, fetch=fetch) if connected else None
        model = None
        if decisions:
            from .skater import player

            model = player(doc["candidate"], "finish")
        sidecar = plans(name, folder, fetch=fetch) if name != "duel" and (audit or calls) else None
        movies = []
        events = []
        for j, leg, tape in shifts(name, folder, fetch=fetch, audit=audit):
            if connected:
                starts = verify(j, leg, tape, obs[j - 1], model)
                if decisions and name == "duel" and starts != SWINGS.get(j, []):
                    raise ValueError(f"Swing timing differs in leg {j}")
            if sidecar is not None:
                data = next(sidecar)
                if doc["opponent"] == "Outlet" and any(
                    np.any(x[:, j % 2]) for x in bench.differences(data, tape)
                ):
                    raise ValueError("Different commands from the Outlet forward")
                fields = [
                    r for r in bench.fields(name, j, leg, data, tape) if r["actor"] == 5 * ((j - 1) % 2)
                ]
                events.extend(associate(leg, fields))
            if film is not None:
                movies.append(stock.film(tape))
        if film is not None:
            path = Path(film)
            movie = stock.render(
                dict(spec=doc["spec"], summary=doc["summary"], legs=doc["legs"]),
                movies,
                doc["candidate"],
                doc["opponent"],
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(movie)
        if calls:
            doc["calls"] = events
    return doc


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("trial", choices=(*TRIALS, "all"), help="Use all to run all six trials.")
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--fetch", action="store_true", help="Download missing verified data")
    p.add_argument(
        "--audit", action="store_true", help="Recompute both clocks and check observations and plans"
    )
    p.add_argument(
        "--decisions", action="store_true", help="Replay measured controls with the optional Finish player"
    )
    p.add_argument("--film", type=Path, help="Write one interactive HTML recording")
    p.add_argument(
        "--forward", action="store_true", help="Count only the featured forward. Goals are team totals."
    )
    p.add_argument(
        "--calls", action="store_true", help="Compare planned releases to recorded transfers and shots"
    )
    p.add_argument("--json", action="store_true", help="Print one JSON object per side or tactical decision")
    a = p.parse_args()
    if a.film and a.trial == "all":
        p.error("Choose a single trial for a film")
    if a.calls and (a.forward or a.trial == "duel"):
        p.error("Use --calls for trials with teammates and without --forward")
    if not a.json:
        print(
            "Trial   Player          Legs   GF-GA   Control s  Pass  Kept  Shots   On  Placed"
            if not a.calls
            else "Trial   Choice    Wrist      Calls   Matched"
        )
    for name in TRIALS if a.trial == "all" else [a.trial]:
        if a.calls and name == "duel":
            continue
        doc = run(
            name, a.folder, fetch=a.fetch, audit=a.audit, decisions=a.decisions, calls=a.calls, film=a.film
        )
        if a.calls:
            if a.json:
                from examples import bench

                for e in doc["calls"]:
                    print(json.dumps(bench.format_row(e), sort_keys=True))
            else:
                for action in ("pass", "shoot"):
                    for changed in (0, 1):
                        q = [
                            r for r in doc["calls"] if r["action"] == action and r["wrist_changed"] == changed
                        ]
                        if q:
                            print(
                                f"{name:7} {action:9} {('preserved', 'changed')[changed]:10} {len(q):5} {sum(r['matched'] for r in q):9}"
                            )
        else:
            for r in rows(doc, a.forward):
                if a.json:
                    print(json.dumps(dict(trial=name, **r), sort_keys=True))
                else:
                    print(
                        f"{name:7} {r['player']:15} {r['legs']:4} {r['gf']:4}-{r['ga']:<4} {r['controlTicks'] / 100:9.2f} {r['transfers']:5} {r['keptMoves']:5} {r['shots']:6} {r['targets']:4} {r['placed']:7}"
                    )
    if not a.json and a.audit:
        print("Checked both clocks, all input hashes and available plan recordings.")
    if not a.json and a.decisions:
        print("Reproduced all featured forwards' eight controls.")


if __name__ == "__main__":
    main()
