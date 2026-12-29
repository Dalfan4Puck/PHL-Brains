"""Recompute the drill scores in research/. Run python -m tools.check_research.

A report counts when it sits next to its brain and shares its name, such as
mine.brain.json with mine.dev.json. Add study folders to check only those.

A test report is never rerun here. Every look at a test score weakens it, so
the maintainer repeats that one by hand.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import math
import sys

from phl_brains import BrainError, compile_brain
from phl_brains.challenge import bench
from phl_brains.challenge.archive import DEFAULT, catalog

ROOT = Path(__file__).resolve().parent.parent
CLOSE = 1e-4
# Benchmark name, and whether it uses the replay packs.
KNOWN = {bench.VERSION: False, "pickup-recent-v1": True}


def differences(saved, fresh, where=""):
    """Paths where two reports disagree. Rounding on another computer may move the last digit."""
    if isinstance(saved, dict) and isinstance(fresh, dict):
        out = []
        for key in sorted(saved.keys() | fresh.keys()):
            path = f"{where}.{key}" if where else key
            if key not in saved or key not in fresh:
                out.append(f"{path} is only in the {'new' if key in fresh else 'saved'} report")
            else:
                out += differences(saved[key], fresh[key], path)
        return out
    if isinstance(saved, list) and isinstance(fresh, list):
        if len(saved) != len(fresh):
            return [f"{where} has {len(saved)} entries, not {len(fresh)}"]
        return [d for i, (a, b) in enumerate(zip(saved, fresh)) for d in differences(a, b, f"{where}[{i}]")]
    numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (saved, fresh))
    if numbers and (float in (type(saved), type(fresh))):
        same = math.isclose(saved, fresh, rel_tol=0, abs_tol=CLOSE)
    else:
        same = type(saved) is type(fresh) and saved == fresh
    return [] if same else [f"{where} is {saved!r}, but a rerun gives {fresh!r}"]


def jobs(folders):
    """Pairs of a brain and one of its reports."""
    for folder in folders:
        for brain in sorted(folder.glob("*.brain.json")):
            stem = brain.name[:-len(".brain.json")]
            reports = [p for p in sorted(folder.glob(stem + ".*.json")) if p != brain]
            if not reports:
                yield brain, None
            for report in reports:
                yield brain, report


def missing(split):
    """Replay packs that a recent report needs and this computer does not have."""
    return [str(p["pack"]) for p in catalog()["packs"]
            if p["split"] == split and not (Path(DEFAULT) / p["file"]).exists()]


def check(job):
    """Return (name, problems, note)."""
    path, report = job
    name = (report or path).relative_to(ROOT).as_posix()
    try:
        brain = compile_brain(path.read_bytes())
    except BrainError as error:
        return name, [f"does not compile: {error}"], ""
    if report is None:
        return name, ["has no report. Add one with python -m phl_brains bench"], ""
    try:
        saved = json.loads(report.read_text(encoding="utf-8"))
        kind, split = saved["benchmark"], saved["split"]
    except (ValueError, KeyError, TypeError):
        return name, ["is not a bench report"], ""
    if saved.get("brain_sha256") != brain.digest:
        return name, [f"belongs to another brain. This one is {brain.digest}"], ""
    if split == "test":
        return name, [], "test report, left for the maintainer"
    if kind not in KNOWN:
        return name, [f"has the unknown benchmark {kind!r}"], ""
    if KNOWN[kind] and missing(split):
        return name, [], "skipped. Run python -m phl_brains data --pack " + " ".join(missing(split))
    return name, differences(saved, bench.evaluate(brain, split, recent=KNOWN[kind])), ""


def main(names=()):
    home = ROOT / "research"
    folders = [home / n for n in names] or sorted(p for p in home.iterdir() if p.is_dir())
    absent = [f.name for f in folders if not f.is_dir()]
    if absent:
        print("No such study: " + ", ".join(absent))
        return 1
    failed, count, left = 0, 0, 0
    with ProcessPoolExecutor() as pool:
        for name, found, note in pool.map(check, list(jobs(folders))):
            count += 1
            failed += bool(found)
            left += bool(note)
            print(f"{'WRONG' if found else 'ok' if not note else '--'}  {name}" + (f": {note}" if note else ""))
            for line in found[:5]:
                print("       " + line)
            if len(found) > 5:
                print(f"       and {len(found) - 5} more")
    print(f"{count - failed - left} of {count} reports hold up, {left} not checked." if count else "No study has a brain with a report.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
