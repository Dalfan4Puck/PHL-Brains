"""The Pickup v2 tests live next to the drill. This lets `python -m unittest discover tests` find them. They skip without NumPy."""
from benchmarks.v2.test_drill import *  # noqa: F401,F403
