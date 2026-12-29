"""Small-sided play, all using the same CTU runner and a fresh clock per attempt."""

import json
from pathlib import Path

from . import hockey, series

MODES = ("5v5", "1v0", "1v0-g") + tuple(
    f"{r}v{b}{suffix}"
    for r in range(1, 5)
    for b in range(1, 5)
    for suffix in ("", "-g")
    if (r, b, suffix) != (4, 4, "-g")
)

# A short survey. Deliberately no combined "leaderboard points".
LADDER = (
    ("1v0", ("S01", "S02"), "Carry and finish"),
    ("1v0-g", ("S02", "S03"), "Beat the goalie"),
    ("1v1", ("D01",), "Win the loose puck"),
    ("1v1-g", ("D03",), "Win a duel and finish"),
    ("2v1-g", ("D06",), "Create an open shot"),
    ("2v2-g", ("D02",), "Keep support available"),
    ("3v2-g", ("D04",), "Advance the breakout"),
    ("3v3-g", ("D05",), "Escape pressure"),
    ("4v4", ("D06",), "Play without keepers"),
    ("5v5", ("D03",), "Full lines"),
)


def rollup(docs):
    if [v["spec"]["mode"] for v in docs] != [v[0] for v in LADDER]:
        raise ValueError("Incomplete ladder.")
    first = docs[0]["spec"]
    data = []
    lines = [
        "# CTU drill ladder",
        "",
        "Read each row separately. Both brains play both sides, or take turns in solo drills. "
        "Each cell shows candidate / baseline. Loose puck is shared in contested games.",
        "",
        "| Format | Situation | Goals | Loose | Control | Kept handles | Passes | On target | Edge or high |",
        "|:--|:--|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for doc, (mode, ids, purpose) in zip(docs, LADDER, strict=True):
        spec, result = doc["spec"], doc["summary"]
        if [r[0] for r in spec["starts"]] != list(ids) or any(
            first[k] != spec[k] for k in first if k not in ("roles", "starts", "solo", "mode")
        ):
            raise ValueError("Mixed experiments in ladder.")

        def pair(vals):
            return " / ".join(map(str, vals))

        def rate(name):
            return pair(hockey.show(name, t["rates"][name]) for t in result["common"])

        def count(name):
            return pair(t["counts"][name] for t in result["common"])

        def physics(name):
            return pair(t[name] for t in result["teams"])

        row = [
            f"[{mode}]({mode}/scorecard.md)",
            purpose,
            pair(result["goals"]),
            rate("unresolved") if spec["solo"] else rate("unresolved").split(" / ")[0],
            rate("control"),
            count("kept"),
            "—" if spec["solo"] else count("passes"),
            physics("targets"),
            physics("placed"),
        ]
        lines.append("| " + " | ".join(row) + " |")
        data.append(dict(mode=mode, purpose=purpose, summary=result))
    lines += [
        "",
        "Control, loose time, retained handles and completed passes use the 30 Hz replay method. Loose excludes completed pass and on-frame shot flights. "
        "Shot counts use 100 Hz contacts. Each folder includes a tactical replay and a scorecard. "
        "Expand a promising drill over more starts and retest it in full 5v5.",
    ]
    return dict(format="phl.ctu-ladder.v1", brains=first["brains"], stages=data), "\n".join(lines) + "\n"


def manifest(brains, seconds, build, traces, tapes):
    return dict(
        brains=[b.digest for b in brains],
        seconds=seconds,
        build=build,
        traces=traces,
        tapes=tapes,
        schedule=[[m, list(ids)] for m, ids, _ in LADDER],
    )


def play(brains, seconds, out, build, traces, tapes, resume, weights):
    if not 1 <= seconds <= 30 or (resume and out is None):
        raise ValueError("Use 1–30 seconds and supply --out when resuming.")
    folder = Path(out or series.new_run()).resolve()
    version = series.cached_version(build)
    if folder.is_relative_to(series.install.CACHE) or folder.is_relative_to(series.ROOT):
        raise ValueError("Keep results outside the game cache and package.")
    config = manifest(brains, seconds, version.build, traces, tapes)
    if resume:
        if json.loads((folder / "schedule.json").read_bytes()) != config:
            raise ValueError("Cannot resume with different ladder settings.")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        series.store(folder / "schedule.json", config)
    docs = []
    for mode, ids, purpose in LADDER:
        print(f"\n{mode} · {purpose}", flush=True)
        where = folder / mode
        docs.append(
            series.play(
                brains,
                ids,
                seconds,
                where,
                version.build,
                traces,
                tapes,
                resume and where.exists(),
                weights,
                mode,
            )
        )
    obj, page = rollup(docs)
    for name, data in (("ladder.md", page.encode("utf8")), ("ladder.json", series.encoded(obj) + b"\n")):
        path = folder / name
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"Refusing to replace {name}.")
        else:
            with path.open("xb") as stream:
                stream.write(data)
    print(page, folder, sep="\n")


def audit(folder, brains):
    folder = Path(folder)
    if not (folder / "schedule.json").is_file():
        return series.audit(folder, brains)
    docs = [series.audit(folder / mode, brains) for mode, _, _ in LADDER]
    spec = docs[0]["spec"]
    config = manifest(brains, spec["frames"] // 30, spec["game"], spec["traces"], spec["tapes"])
    data, page = rollup(docs)
    if (
        json.loads((folder / "schedule.json").read_bytes()) != config
        or json.loads((folder / "ladder.json").read_bytes()) != data
        or (folder / "ladder.md").read_bytes() != page.encode("utf8")
    ):
        raise ValueError("The ladder summary differs from its runs.")
    print("Verified every stage of the ladder.")
    return data
