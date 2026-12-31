"""Add the trained choices to a duelling skater without changing any earlier component."""

from pathlib import Path
import argparse
from .physical import attach

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "ranks", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--role", choices=("defend", "attack", "both"), default="both")
    p.add_argument("--gain", type=float, default=0.84)
    attach(p.parse_args())
