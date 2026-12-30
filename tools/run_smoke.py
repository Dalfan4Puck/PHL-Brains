"""Try the long training runs for a minute each before anybody starts one for hours. Run python -m tools.run_smoke.

Every script in research/brain that has the option --smoke is started as python -m research.brain.NAME --smoke, each in a
process of its own, on a processor. It fails when a script stops with an error, takes too long, or leaves a new or changed
file in the checkout: results belong in local/. GitHub runs this on Linux and on Windows from a fresh copy, because the
training machine runs Windows and most of us cannot see it. So a smoke test needs no game, no download and no private file.

    python -m tools.run_smoke              all of them on a processor
    python -m tools.run_smoke --card       the same on a pretended graphics card, see tools/pretend_card
    python -m tools.run_smoke learn        only research/brain/learn.py
"""
from argparse import ArgumentParser
from pathlib import Path
import os
import platform
import subprocess
import sys
import time

BRAIN = "research/brain"


def scripts(root="."):
    """The names of the scripts that have the option --smoke."""
    return [p.stem for p in sorted(Path(root, BRAIN).glob("*.py"))
            if any(f"{q}--smoke{q}" in p.read_text(encoding="utf-8") for q in "'\"")]


def left(root="."):
    """New and changed files in the checkout, without those that git ignores."""
    run = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root, capture_output=True, text=True, check=True)
    return set(run.stdout.splitlines())


def processor():
    """Its name in the log. GitHub gives us another machine every time, and some errors come on one kind only."""
    try:
        return next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def attempt(name, minutes=5, root=".", card=False):
    """Run one script. Returns what went wrong, or an empty text."""
    command = [sys.executable, *(["-m", "tools.pretend_card"] if card else []), "-m", f"{BRAIN.replace('/', '.')}.{name}", "--smoke"]
    print("\n> python", *command[1:], flush=True)
    before, start = left(root), time.perf_counter()
    try:
        # A process that dies without a word of its own, as Windows ends one after an unknown instruction, still says in which line it was
        code = subprocess.run(command, cwd=root, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONFAULTHANDLER": "1"}, timeout=60 * minutes).returncode
    except subprocess.TimeoutExpired:
        return f"{name} did not end within {minutes:g} minutes"
    print(f"  code {code} after {time.perf_counter() - start:.0f} s", flush=True)
    if code:
        return f"{name} stopped with code {code}"
    if new := left(root) - before:
        return f"{name} left files in the checkout: {', '.join(sorted(line[3:] for line in new))}"
    return ""


def main(argv=None):
    p = ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("names", nargs="*", help="only these scripts, such as net selfplay")
    p.add_argument("--minutes", type=float, default=5, help="the longest time for one script")
    p.add_argument("--card", action="store_true", help="on a pretended graphics card")
    a = p.parse_args(argv)
    found = [s for s in scripts() if not a.names or s in a.names]
    if lost := sorted(set(a.names) - set(found)):
        raise SystemExit(f"No --smoke in {', '.join(lost)}")
    if not found:
        print(f"No script in {BRAIN} has the option --smoke yet")
        return 0
    print("Processor:", processor(), flush=True)
    bad = [wrong for s in found if (wrong := attempt(s, a.minutes, card=a.card))]
    print("\n" + ("\n".join(f"FAILED: {wrong}" for wrong in bad) or f"Smoke runs passed: {', '.join(found)}"), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
