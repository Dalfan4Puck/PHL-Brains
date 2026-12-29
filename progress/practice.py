"""Compare six matched starts in any of the ten CTU practice formats.

With no arguments, read the published Edge vs Rush results using standard Python.
--play requires a local Windows CTU setup. It always keeps and audits the tapes.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

from phl_brains.ctu import cli, compare, drills, hockey, series

from . import pairs

DATA = Path(__file__).resolve().parent / "runs"
MODES = tuple(mode for mode, _, _ in drills.LADDER)
PURPOSE = {mode: aim for mode, _, aim in drills.LADDER}


def schedule(mode):
    if mode not in MODES:
        raise ValueError("Unknown practice format.")
    solo = mode.startswith("1v0")
    prefix = "S" if solo else "D"
    return [f"{prefix}{i:02d}" for i in range(1, 7)], 12 if solo else 30


def archive(mode):
    schedule(mode)
    if mode == "5v5":
        return "s5-dev"
    return ("skills-" if mode.startswith("1v0") else "team-") + mode


def validate(spec, mode):
    starts, seconds = schedule(mode)
    if (
        spec["mode"] != mode
        or spec["solo"] != mode.startswith("1v0")
        or [p[0] for p in spec["starts"]] != starts
        or spec["frames"] != 30 * seconds
    ):
        raise ValueError(f"Expected the six practice starts for {mode} with a {seconds} s cap.")


def manifest(brains, modes, build):
    if not modes or len(set(modes)) != len(modes):
        raise ValueError("Choose each format at most once.")
    return dict(
        format="phl.practice.v1",
        entries=[brain.digest for brain in brains],
        runner=series.revision(),
        game=build,
        schedule=[[mode, *schedule(mode)] for mode in modes],
    )


def play(folder, modes, candidate, opponent, build, resume):
    if os.name != "nt":
        raise ValueError("Local play requires Windows and Puck with CTU. See SANDBOX.md.")
    folder = Path(folder).resolve()
    if folder.is_relative_to(series.install.CACHE) or folder.is_relative_to(series.ROOT):
        raise ValueError("Keep results outside the game cache and package.")
    brains = cli.entry(candidate), cli.entry(opponent)
    cfg = manifest(brains, modes, build)
    manifest_path = folder / "practice.json"
    if resume:
        if json.loads(manifest_path.read_bytes()) != cfg:
            raise ValueError("Keep the original builds, players and format list when resuming.")
    elif folder.exists():
        raise ValueError("Choose a new output directory or use --resume with the original arguments.")
    cli.numerics()
    version = series.cached_version(build)
    series.install.installed(version)
    if not resume:
        folder.mkdir(parents=True)
        series.store(manifest_path, cfg)
    for mode in modes:
        ids, seconds = schedule(mode)
        print(f"\n{mode} · {PURPOSE[mode]}", flush=True)
        where = folder / mode
        if where.resolve().parent != folder:
            raise ValueError("Practice results must stay inside the selected directory.")
        series.play(
            brains,
            ids,
            seconds,
            where,
            build,
            traces=True,
            tapes=True,
            resume=resume and where.exists(),
            mode=mode,
        )
        series.audit(where, brains)


def records(modes, folder=None):
    """Keep a consistent pair of entries and environment across all formats."""
    items = {}
    signature = None
    for mode in modes:
        path = folder / mode if folder else DATA / (archive(mode) + ".json")
        doc = compare.read(path)
        s = doc["spec"]
        validate(s, mode)
        common = {k: v for k, v in s.items() if k not in {"mode", "solo", "starts", "frames", "roles"}}
        if signature is not None and common != signature:
            raise ValueError("Mixed entries, logs or simulation settings across practice formats.")
        signature = common
        items[mode] = path, doc
    if not items or len(items) != len(modes):
        raise ValueError("Choose each format at most once.")
    return items


def card(items, published=False):
    s = next(iter(items.values()))[1]["spec"]
    names = "Edge vs Rush" if published else "Candidate versus opponent"
    left, right = s["brains"]
    rows = [
        f"# Practice · {names} · {s['game']} · CTU {s['ctu']}",
        "",
        f"Entries `{left[:12]}` / `{right[:12]}`. Every row covers six starts from both sides, or six separate attempts each in solo play.",
        "",
        "| Format | Goals | No control | Loose | Team control | Kept / moves | Passes | On target / shots | Edge or high / target |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for mode, (_, doc) in items.items():
        summary = doc["summary"]
        solo = doc["spec"]["solo"]
        one = solo or mode.startswith("1v1")
        name = (
            f"[{mode}](https://dalfan4puck.github.io/PHL-Brains/?run={archive(mode)})"
            if published
            else f"[{mode}]({mode}/scorecard.md)"
        )

        def values(key):
            scores = [hockey.show(key, t["rates"][key]) for t in summary["common"]]
            if not solo and key in ("free", "unresolved"):
                return scores[0]
            return " · ".join(scores)

        def ratios(source, key, den):
            return " · ".join(f"{t[key]}/{t[den]}" if t[den] else "—" for t in source)

        counts = [row["counts"] for row in summary["common"]]
        teams = summary["teams"]
        row = [
            name,
            "–".join(map(str, summary["goals"])),
            values("free"),
            values("unresolved"),
            values("control"),
            ratios(counts, "kept", "moves"),
            "—" if one else " · ".join(str(t["passes"]) for t in counts),
            ratios(teams, "targets", "shots"),
            ratios(teams, "placed", "targets"),
        ]
        rows.append("| " + " | ".join(row) + " |")
    rows.extend(
        [
            "",
            "Read paired values left then right. A dash means no opportunity. In unequal games each entry takes both sides. The puck clock is shared in contested games. Loose time excludes completed pass and on-frame shot flights.",
            "",
            "Control, retained stickhandles and completions use 30 Hz tracking. Shots and placement use 100 Hz contacts. A goal ends play early. Keep formats separate. Solo attempts last up to 12 s and team shifts up to 30 s.",
            "",
            "The suffix `-g` adds goalies. The 4v4 nets are open. Full 5v5 includes both goalies. The short ladder, the repeat and the public test are separate.",
        ]
    )
    return "\n".join(rows)


def report(modes, folder=None, baseline=None):
    current = records(modes, folder)
    text = card(current, published=folder is None)
    if baseline:
        original = records(modes, baseline)
        for mode in modes:
            text += f"\n\n## {mode} change\n\n" + pairs.run(original[mode][0], current[mode][0])
    return text + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--play", metavar="BRAIN", help="Run a brain locally in each selected format.")
    action.add_argument(
        "--view", type=Path, help="Read the selected formats from a local practice directory."
    )
    parser.add_argument(
        "--formats", nargs="+", choices=MODES, default=MODES, help="Default is all ten, 120 shifts."
    )
    parser.add_argument("--against", help="Opponent for --play. Default rush.")
    parser.add_argument("--out", type=Path, help="New directory for --play.")
    parser.add_argument("--build", choices=("B1692", "B1572"), help="Local game for --play. Default B1692.")
    parser.add_argument(
        "--resume", action="store_true", help="Continue an interrupted practice with the same options."
    )
    parser.add_argument(
        "--compare", type=Path, help="Compare to a local practice baseline, one format at a time."
    )
    args = parser.parse_args()
    if bool(args.play) != bool(args.out):
        parser.error("--play and --out must be used together.")
    if not args.play and (args.resume or args.against or args.build):
        parser.error("Only local play takes --resume, --against or --build.")
    if args.compare and not (args.play or args.view):
        parser.error("Use --compare BASELINE with --play or --view.")
    try:
        if args.play:
            play(
                args.out,
                args.formats,
                args.play,
                args.against or "rush",
                args.build or "B1692",
                args.resume,
            )
        folder = args.out or args.view
        page = report(args.formats, folder, args.compare)
        if args.play:
            path = folder / "practice.md"
            summary = report(args.formats, folder).encode("utf8") if args.compare else page.encode("utf8")
            if not path.exists():
                with path.open("xb") as file:
                    file.write(summary)
            elif path.read_bytes() != summary:
                raise ValueError("Refusing to overwrite a different practice summary.")
        print(page, end="")
    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        EOFError,
        ImportError,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
