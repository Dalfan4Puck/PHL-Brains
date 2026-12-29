"""Match schedules, side swaps and local receipts for drills and matched play."""

import datetime
import hashlib
import json
import platform
import tempfile
import time
from pathlib import Path

from . import assets, install, reference, report
from .install import encoded, fingerprint, sha

FORMAT = "phl.ctu-series.v1"
ROOT = Path(__file__).resolve().parent


def revision():
    """Normalize repository line endings without consulting the contributor's git config."""
    files = [
        *ROOT.glob("*.py"),
        *(ROOT / "roster").rglob("*.py"),
        ROOT.parent / "sensors.py",
        ROOT.parent / "runtime.py",
    ]
    return fingerprint(
        {
            p.relative_to(ROOT.parent).as_posix(): hashlib.sha256(
                p.read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            for p in files
        }
    )


def specification(engine, deck, brains, frames, traces, tapes):
    import numpy
    import torch

    from phl_brains import __version__

    return dict(
        format=FORMAT,
        runner=revision(),
        sdk=__version__,
        game=engine["game"],
        ctu=engine["ctu"],
        tuner="s5",
        engine=engine,
        weights=assets.HASH,
        layout=assets.LAYOUT,
        openings=assets.POSES,
        environment=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            numpy=numpy.__version__,
            machine=platform.machine(),
        ),
        starts=[[p.id, p.digest()] for p in deck],
        brains=[b.digest for b in brains],
        frames=frames,
        traces=traces,
        tapes=tapes,
        mode=deck[0].name,
        solo=bool(deck[0].solo),
        roles=[p.roles.tolist() for p in deck],
        human=sha(reference.PATH),
    )


def cached_version(build):
    ready = [
        v
        for v in install.SUPPORTED
        if (not build or v.build == build) and (install.runtime(v) / "ready.json").is_file()
    ]
    if not ready:
        raise ValueError("Run python -m phl_brains match setup for this version first.")
    if len(ready) != 1:
        raise ValueError("Multiple runtimes. Select one with --build B1692 or --build B1572.")
    return ready[0]


def new_run():
    return Path("local/ctu") / datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def store(path, value):
    with Path(path).open("xb") as stream:
        stream.write(encoded(value) + b"\n")


def record_file(folder, j):
    return folder / f"shift-{j + 1:02d}.json"


def outputs(spec):
    names = ["rink.json", "unity.log"]
    if spec["traces"]:
        names += ["red.jsonl.gz"] if spec["solo"] else ["red.jsonl.gz", "blue.jsonl.gz"]
    if spec["tapes"]:
        names.append("tape.npz")
    return names


def load_receipt(folder, spec, j):
    info = json.loads(record_file(folder, j).read_bytes())
    name = info["directory"]
    if (
        not name.startswith(f"shift-{j + 1:02d}-")
        or Path(name).name != name
        or (folder / name).resolve().parent != folder.resolve()
    ):
        raise ValueError("Unexpected shift directory.")
    if info["series"] != fingerprint(spec) or info["files"] != {
        key: sha(folder / name / key) for key in outputs(spec)
    }:
        raise ValueError(f"Changed shift receipt {j + 1}.")
    report.validate_leg(info["result"], spec, j)
    return info


def publish_local(folder, spec, records):
    from .viewer import render

    legs = [r["result"] for r in records]
    summary = report.summarize(spec, legs)
    doc = dict(spec=spec, summary=summary, legs=legs)
    human = report.text(summary, spec)
    movies = [json.loads((folder / r["directory"] / "rink.json").read_bytes()) for r in records]
    content = {
        "result.json": encoded(doc) + b"\n",
        "scorecard.md": human.encode("utf8"),
        "match.brain.html": render(doc, movies),
    }
    for name, data in content.items():
        path = folder / name
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"Refusing to replace {path}")
            continue
        with path.open("xb") as stream:
            stream.write(data)
    print("\n" + human + f"\nWatch {folder / 'match.brain.html'}")
    return doc


def play(
    brains,
    ids,
    seconds,
    out=None,
    build=None,
    traces=True,
    tapes=False,
    resume=False,
    weights=None,
    mode="5v5",
):
    """Run each start with a freshly initialized host, models and entry memories."""
    from . import house, runner
    from .openings import schedule

    if len(brains) != 2 or type(seconds) is not int or not 1 <= seconds <= 30:
        raise ValueError("Use two brains and a length from one to thirty seconds.")
    version = cached_version(build)
    runtime, engine = install.installed(version)
    deck = schedule(ids, mode)
    assets.weights(weights)
    spec = specification(engine, deck, brains, seconds * 30, traces, tapes)
    if resume and out is None:
        raise ValueError("Choose the original folder with --out when using --resume.")
    folder = Path(out or new_run()).resolve()
    if folder.is_relative_to(install.CACHE) or folder.is_relative_to(ROOT):
        raise ValueError("Keep match results outside the game cache and package.")
    if not resume:
        folder.mkdir(exist_ok=False, parents=True)
        store(folder / "series.json", spec)
    elif json.loads((folder / "series.json").read_bytes()) != spec:
        raise ValueError("Cannot resume with a different build, schedule, entrant or log option.")
    print(
        f"{spec['mode']} · {version.build} · CTU {version.ctu} S5 · {len(deck)} starts · "
        f"{len(deck) * 2} shifts · {seconds}s cap\n{folder}",
        flush=True,
    )
    saved = []
    for j in range(2 * len(deck)):
        p = deck[j // 2]
        active = brains if j % 2 == 0 else brains[::-1]
        side = report.SIDES[j % 2]
        if spec["solo"]:
            active = active[:1]
            side = "baseline" if j % 2 else "candidate"
        label = side if spec["solo"] else f"candidate {side}"
        prefix = f"[{j + 1}/{2 * len(deck)}] {p.id} {p.kind} · {label}"
        if resume and record_file(folder, j).exists():
            saved.append(load_receipt(folder, spec, j))
            print(f"{prefix} · verified and reused", flush=True)
            continue
        if revision() != spec["runner"] or install.installed(version)[1] != engine:
            raise ValueError("The runner changed during the series. Start a fresh experiment.")
        start = time.monotonic()
        team = house.load(weights)
        # A fresh attempt never overwrites a partial leg from an interrupted run.
        name = Path(tempfile.mkdtemp(prefix=f"shift-{j + 1:02d}-{p.id}-{side}-", dir=folder))
        name.rmdir()
        item = runner.leg(
            team, runtime, version.ctu, p, active, spec["frames"], name, traces=traces, save_ticks=tapes
        )
        del team
        report.validate_leg(item, spec, j)
        if j % 2 and item["initial"] != saved[-1]["result"]["initial"]:
            raise ValueError("The two measured openings differ. No result can be claimed.")
        info = dict(
            series=fingerprint(spec),
            directory=name.name,
            result=item,
            files={file: sha(name / file) for file in outputs(spec)},
        )
        store(record_file(folder, j), info)
        saved.append(info)
        outcome = (
            "no goal"
            if not item["goal"]
            else "goal for"
            if item["goal"] == (-1 if j % 2 and not spec["solo"] else 1)
            else "goal against"
        )
        metric = item["metrics"][0 if spec["solo"] else 5 * (j % 2)]
        print(
            f"{prefix} · {outcome} · {metric['controlTicks'] / 100:.2f}s control · "
            f"{item['physics']['ticks']} ticks · {time.monotonic() - start:.1f}s elapsed",
            flush=True,
        )
    if revision() != spec["runner"]:
        raise ValueError("Runner changed while playing.")
    return publish_local(folder, spec, saved)


def audit_tape(path, item):
    """Recompute both clocks from the saved states, without loading the game or PyTorch."""
    try:
        import numpy as np
    except ImportError as error:
        raise ValueError("Install NumPy to check a run saved with --tapes.") from error
    from . import score, tracking
    from .protocol import Frame

    n = item["frames"]
    ticks = item["physics"]["ticks"]
    expected = {
        "f": (n + 1, 12),
        "b": (n + 1, 10, 48),
        "spin": (n + 1, 7),
        "extra": (n + 1, 10, 12),
        "ticks": (ticks, 623),
        "commands": (n, 10, 12),
        "wrists": (ticks, 10, 4),
    }
    with np.load(path, allow_pickle=False) as file:
        if set(file.files) != set(expected):
            raise ValueError("Incomplete tape.")
        data = dict(file)
    for key, shape in expected.items():
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid tape field {key}.")
    frames = [
        Frame(*values) for values in zip(*(data[k] for k in ("f", "spin", "b", "extra")), strict=True)
    ]
    metrics, events = score.measure(frames, data["ticks"])
    if (
        metrics != item["metrics"]
        or events != item["events"]
        or frames[-1].f[11] != item["goal"]
        or tracking.from_game(frames, item["roles"]) != item["tracking"]
    ):
        raise ValueError("Score disagrees with the physics tape.")


def audit(folder, brains):
    """Verify saved inputs and decisions offline. This does not certify a leaderboard claim."""
    import gzip

    from phl_brains import MEMORY
    from phl_brains.review import observations

    from .record import Fingerprints

    folder = Path(folder)
    spec = json.loads((folder / "series.json").read_bytes())
    if (
        spec["format"] != FORMAT
        or spec["brains"] != [brain.digest for brain in brains]
        or not spec["traces"]
        or not 1 <= len(spec["starts"]) <= 24
    ):
        raise ValueError("Audit requires the two original brains, a supported series and saved traces.")
    rows = []
    n = 0
    for j in range(2 * len(spec["starts"])):
        info = load_receipt(folder, spec, j)
        item = info["result"]
        if spec["tapes"]:
            audit_tape(folder / info["directory"] / "tape.npz", item)
        for slot, color in enumerate(report.SIDES[: len(item["players"])]):
            brain = brains[slot ^ (j % 2)]
            log = folder / info["directory"] / (color + ".jsonl.gz")
            memory = (0.0,) * MEMORY
            totals = Fingerprints()
            count = 0
            active = 0
            with gzip.open(log, "rb") as stream:
                for obs in observations(stream):
                    if obs["time"] != count / 30:
                        raise ValueError("Mismatched observation time.")
                    action = brain.step(obs, memory)
                    totals.append(encoded(obs) + b"\n", action)
                    memory = action.memory
                    active += int(bool(action.fired))
                    count += 1
            record = item["players"][slot]
            if (
                count != item["frames"]
                or active != record["fired"]
                or any(record[k] != v for k, v in totals.seal().items())
            ):
                raise ValueError("Mismatch between observation log and saved decisions.")
            n += count
        rows.append(item)
    doc = json.loads((folder / "result.json").read_bytes())
    if doc != dict(spec=spec, legs=rows, summary=report.summarize(spec, rows)):
        raise ValueError("Summary and shift receipts differ.")
    if (folder / "scorecard.md").read_bytes() != report.text(doc["summary"], spec).encode("utf8"):
        raise ValueError("Changed scorecard.")
    extras = " Recomputed both clocks from the tapes." if spec["tapes"] else ""
    print(f"Checked {len(rows)} shifts and {n:,} decisions. Receipts and results agree.{extras}")
    return doc
