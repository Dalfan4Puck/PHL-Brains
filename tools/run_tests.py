"""Run every test and say plainly which ones did not run. Run python -m tools.run_tests.

python -m unittest quietly skips the hockey measurements when NumPy is missing, and the one brain when PyTorch is missing.
This command fails when a test is skipped although it could run here. What it cannot run here it names in one line that
starts with NOT RUN.

    python -m tools.run_tests                  every test
    python -m tools.run_tests --torch          only the files with tests for PyTorch, among them all of the one brain
    python -m tools.run_tests test_brain_net   only the files whose names start like this
"""
from argparse import ArgumentParser
from importlib.util import find_spec
from pathlib import Path
import re
import sys
import unittest

from phl_brains.ctu import assets

TESTS = Path("tests")
TORCH = "python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu"


def missing():
    """What a test may ask for and this machine does not have: the words in its reason, and how to run it after all."""
    here = {}
    if find_spec("torch") is None:
        here["PyTorch"] = ("PyTorch", "CPU training", "match packages", "Offline packages", "inference environment", "practice openings"), "With a Python that has PyTorch: python -m tools.run_tests --torch"
        card = False
    else:
        import torch
        card = torch.cuda.is_available()
    if not card:
        here["a graphics card"] = ("graphics card", "CUDA"), "They run on the training machine"
    if not Path("local").exists():
        here["the games in local/"] = ("local/",), "They run on a machine with the games"
    if not Path("local/response").exists():
        here["Read's files in local/response"] = ("inference weights", "optional recovery files"), "They come from the releases, see research/response"
    if not (assets.CACHE / assets.NAME).exists():
        here["the house weights"] = ("house weights",), "After python -m phl_brains match verify, which loads them (62 MB)"
    return here


def report(skipped, here):
    """One line for everything this machine cannot run, and the tests that were skipped without such a reason."""
    lines, rest = [], list(skipped)
    for what, (words, how) in here.items():
        tests = [t.id() for t, reason in rest if any(w in reason for w in words)]
        rest = [(t, reason) for t, reason in rest if not any(w in reason for w in words)]
        if tests:
            names = sorted({m[0] for m in map(re.compile(r"\btest_\w+").search, tests) if m})
            lines.append(f"NOT RUN, this machine lacks {what}: {len(tests)} of the tests in {', '.join(names)}. {how}")
    return lines, rest


def files(names, torch):
    """The test files that were asked for. A test of the one brain always counts as a test for PyTorch."""
    found = sorted(p.stem for p in TESTS.glob("test_*.py") if not torch or p.stem.startswith("test_brain")
                   or "import torch" in p.read_text(encoding="utf-8"))
    names = tuple(Path(n).stem for n in names)
    if lost := [n for n in names if not any(p.startswith(n) for p in found)]:
        raise SystemExit(f"No test file starts with {', '.join(lost)}")
    return [p for p in found if not names or p.startswith(names)]


def main(argv=None):
    p = ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("names", nargs="*", help="test files, such as test_brain_net")
    p.add_argument("--torch", action="store_true", help="only the files with tests for PyTorch")
    a = p.parse_args(argv)
    here = missing()
    if a.torch and "PyTorch" in here:
        raise SystemExit(f"This Python has no PyTorch. Install it: {TORCH}")
    loader = unittest.defaultTestLoader
    if a.names or a.torch:
        suite = unittest.TestSuite(loader.loadTestsFromName(f"{TESTS.name}.{f}") for f in files(a.names, a.torch))
    else:
        suite = loader.discover(str(TESTS), top_level_dir=".")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    lines, rest = report(result.skipped, here)
    for test, reason in rest:
        print(f"SKIPPED, but it can run here: {test}: {reason}", file=sys.stderr)
    for line in lines:
        print(line, file=sys.stderr)
    return 0 if result.wasSuccessful() and not rest else 1


if __name__ == "__main__":
    sys.exit(main())
