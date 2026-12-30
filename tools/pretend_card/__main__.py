"""Run a script as if this machine had a graphics card: python -m tools.pretend_card -m research.brain.learn --smoke

Everything after pretend_card goes to Python as it is. Our long training runs use a graphics card that most of us cannot see,
and the lines for it have never run when somebody types the command there. Here the card is pretended. All sums are done on
the processor, but every tensor knows where it would be. The script takes its branches for a card, and it stops with the error
of a real card when it mixes a tensor on the card with one on the processor, calls .numpy() without .cpu(), or uses a random
generator of the wrong kind. The processes that the script starts pretend too.

It cannot find what only a real card has: too little memory, wrong speed, numbers that get too big in half precision. The
numbers about memory are made up.
"""
from pathlib import Path
import os
import subprocess
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    path = [str(Path(__file__).parent), *filter(None, [os.environ.get("PYTHONPATH")])]
    return subprocess.run([sys.executable, *argv], env={**os.environ, "PYTHONPATH": os.pathsep.join(path)}).returncode


if __name__ == "__main__":
    sys.exit(main())
