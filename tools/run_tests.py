"""Run every test and fail if one is skipped. Needs numpy. Run python -m tools.run_tests.

python -m unittest quietly skips the hockey measurements when NumPy is missing.
"""
import sys
import unittest


def main():
    suite = unittest.defaultTestLoader.discover("tests", top_level_dir=".")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    for test, reason in result.skipped:
        print(f"Skipped {test}: {reason}", file=sys.stderr)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
