"""Run every test and fail if one is skipped that only needs NumPy. Run python -m tools.run_tests.

python -m unittest quietly skips the hockey measurements when NumPy is missing. A few tests also need PyTorch or the
house players' weights, a large download. They may be skipped, and this script lists them.
"""
import sys
import unittest

LARGE = ("PyTorch", "CPU training", "match verify")


def main():
    suite = unittest.defaultTestLoader.discover("tests", top_level_dir=".")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    for test, reason in result.skipped:
        print(f"Skipped {test}: {reason}", file=sys.stderr)
    missed = [test for test, reason in result.skipped if not any(word in reason for word in LARGE)]
    return 0 if result.wasSuccessful() and not missed else 1


if __name__ == "__main__":
    sys.exit(main())
