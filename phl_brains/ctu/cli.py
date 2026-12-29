"""Optional local Puck + CTU sandbox. Imports no numerical packages at startup."""

import os
import subprocess
import sys
import zipfile
from pathlib import Path

from . import assets, drills, install, series


def register(commands):
    p = commands.add_parser(
        "match", help="Test puck control and scoring from 1v0 drills to 5v5 in local CTU"
    )
    sub = p.add_subparsers(dest="action", required=True)
    setup = sub.add_parser("setup", help="Build an isolated Windows runtime and check the house weights")
    setup.add_argument("--game", type=Path, help="Puck folder containing Puck.exe")
    setup.add_argument("--ctu", type=Path, help="Workshop item 3775277370, build folder or exact CTU DLL")
    verify = sub.add_parser("verify", help="Check frozen house decisions without installing the game")
    verify.add_argument("--full", action="store_true", help="All 1,680 reference decisions")
    ref = sub.add_parser("reference", help="Measure full-strength human play from local replay packs")
    ref.add_argument("--dir", type=Path, default=Path("local/replays"))
    ref.add_argument("--pack", type=int, nargs="+", help="Optional training pack numbers in 1–12")
    ref.add_argument("--out", type=Path, help="New JSON file. Omit to check the shipped reference.")
    ladder = sub.add_parser("ladder", help="Run ten solo, contested and full-team drill formats")
    play = sub.add_parser("play", help="Play matched starts with solo or team lineups")
    play.add_argument(
        "--format",
        choices=drills.MODES,
        default="5v5",
        metavar="FORMAT",
        help="Skaters 1v0 to 4v4. Append -g for goalies. 5v5 includes both goalies.",
    )
    mode = play.add_mutually_exclusive_group()
    mode.add_argument(
        "--set",
        choices=("smoke", "skills", "dev", "test", "all"),
        default="dev",
        help="Smoke runs one pair, skills six solo drills, dev six pairs, test eighteen",
    )
    mode.add_argument("--starts", nargs="+", help="Custom list, e.g. D03 D05")
    for run in (play, ladder):
        run.add_argument("--build", choices=[v.build for v in install.SUPPORTED])
        run.add_argument(
            "--seconds", type=int, help="1–30 per shift. Default 30 for play, 12 for ladder, 4 for smoke."
        )
        run.add_argument("-o", "--out", type=Path, help="New directory, defaults to local/ctu/<timestamp>")
        run.add_argument("--resume", action="store_true", help="Reuse completed shifts of this exact run")
        run.add_argument(
            "--tapes", action="store_true", help="Also keep high-rate trajectories and controls"
        )
        run.add_argument(
            "--no-traces", action="store_true", help="Skip private observation logs and decision audit"
        )
    audit = sub.add_parser("audit", help="Recheck the files and replay the two decision logs locally")
    audit.add_argument("directory", type=Path)
    compare = sub.add_parser("compare", help="Compare two series against a fixed opponent")
    compare.add_argument("original", type=Path)
    compare.add_argument("candidate", type=Path)
    for parser in (play, ladder, audit):
        parser.add_argument(
            "brain", nargs="?", default="edge", help="Your brain file, edge, rush or house (outlet)"
        )
        parser.add_argument("--against", default="rush", help="Opponent file or starter, defaults to rush")
    for parser in (setup, verify, play, ladder):
        parser.add_argument("--weights", type=Path, help="Use a local copy of " + assets.NAME)


def entry(name):
    from phl_brains import compile_brain
    from phl_brains.__main__ import load, starter

    if name == "house":
        name = "outlet"
    if name in ("edge", "rush", "outlet"):
        return compile_brain(starter(name))
    return load(Path(name))


def numerics():
    if sys.version_info < (3, 11):
        raise ValueError("Use Python 3.11–3.13 for the CTU sandbox. See SANDBOX.md.")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.GetCurrentProcess.restype = wintypes.HANDLE
        api.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        api.SetPriorityClass.restype = wintypes.BOOL
        if not api.SetPriorityClass(api.GetCurrentProcess(), subprocess.BELOW_NORMAL_PRIORITY_CLASS):
            raise ctypes.WinError(ctypes.get_last_error())
    try:
        import numpy
        import torch

        from . import house, verify
    except ImportError as exc:
        raise ValueError(f"Missing numerical runtime ({exc}). Follow the CPU setup in SANDBOX.md.") from exc
    if numpy.__version__ != "2.3.5" or str(torch.__version__).split("+")[0] != "2.11.0":
        print(
            "Different NumPy or PyTorch version. Use the pinned environment before making comparisons.",
            file=sys.stderr,
        )
    return house, verify


def run(args):
    try:
        if args.action == "audit":
            drills.audit(args.directory, (entry(args.brain), entry(args.against)))
            return 0
        if args.action == "compare":
            from .compare import compare

            print(compare(args.original, args.candidate))
            return 0
        if args.action == "reference":
            from . import reference

            try:
                reference.run(args.dir, args.pack, args.out)
            except ImportError as exc:
                raise ValueError("Install NumPy to measure the replay reference.") from exc
            return 0
        if args.action in ("play", "ladder"):
            brains = (entry(args.brain), entry(args.against))
        if args.action != "verify" and os.name != "nt":
            raise ValueError("5v5 play requires Windows x64. Use match verify to check inference on CPU.")
        if args.action == "setup":
            game, plugin, version = install.detect(args.game, args.ctu)
            install.check_home(game, plugin)
            print(f"Selected {version.build} with CTU {version.ctu} from local files.", flush=True)
        house, verify = numerics()
        if args.action in ("setup", "verify"):
            file = assets.weights(args.weights, download=True)
            if args.action == "setup":
                file = assets.cache_copy(file)
                _, proof = install.prepare(game, plugin)
                print(f"Isolated host {proof['files']['LeagueIce.dll'][:12]} ready.")
            verify.verify(house.load(file), full=getattr(args, "full", False))
            if args.action == "setup":
                print("Try python -m phl_brains match play edge --against rush --set smoke")
        else:
            if args.action == "ladder":
                length = 12 if args.seconds is None else args.seconds
                drills.play(
                    brains,
                    length,
                    args.out,
                    args.build,
                    not args.no_traces,
                    args.tapes,
                    args.resume,
                    args.weights,
                )
                return 0
            from .openings import ALL, DEV, SOLO, TEST

            ids = (
                args.starts
                or {
                    "smoke": ("S02",) if args.format.startswith("1v0") else ("D03",),
                    "skills": tuple(SOLO),
                    "dev": DEV,
                    "test": TEST,
                    "all": ALL,
                }[args.set]
            )
            length = args.seconds if args.seconds is not None else (4 if args.set == "smoke" else 30)
            print(f"Candidate {brains[0].name} vs {brains[1].name}", flush=True)
            series.play(
                brains,
                ids,
                length,
                args.out,
                args.build,
                not args.no_traces,
                args.tapes,
                args.resume,
                args.weights,
                args.format,
            )
        return 0
    except (EOFError, RuntimeError, subprocess.SubprocessError, zipfile.BadZipFile) as error:
        raise ValueError(str(error)) from error
