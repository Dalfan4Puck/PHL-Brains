"""The commands in tools/ that run the tests and the smoke runs notice what they should. For check_repo see test_repo.py."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import subprocess

from tools import run_smoke, run_tests


class RunTests(TestCase):
    def test_a_missing_package_is_named_and_everything_else_fails(self):
        here = {"PyTorch": (("PyTorch",), "Install it.")}
        skipped = [(self, "PyTorch is not installed"), (self, "needs PyTorch"), (self, "Requires NumPy")]
        lines, rest = run_tests.report(skipped, here)
        self.assertEqual(lines, ["NOT RUN, this machine lacks PyTorch: 2 of the tests in test_tools. Install it."])
        self.assertEqual(rest, skipped[2:])
        # With PyTorch installed the same reasons are no excuse, for example after a failed import in the brain itself
        self.assertEqual(run_tests.report(skipped, {}), ([], skipped))

    def test_every_test_of_the_brain_runs_with_pytorch(self):
        torch = run_tests.files([], True)
        self.assertTrue({p.stem for p in Path("tests").glob("test_brain*.py")} <= set(torch))
        self.assertIn("test_retrieval", torch)
        self.assertNotIn("test_tools", run_tests.files(["test_repo"], False))
        with self.assertRaises(SystemExit):
            run_tests.files(["test_nothing_like_this"], False)


class RunSmoke(TestCase):
    def test_finds_errors_long_runs_and_files_left_behind(self):
        known = "import sys, time\nfrom pathlib import Path\nassert sys.argv[1:] == ['--smoke']\n"
        scripts = dict(good=known, error=known + "sys.exit(3)", slow=known + "time.sleep(60)",
                       untidy=known + "Path('kept.txt').write_text('x')", plain="print('no such option')")
        with TemporaryDirectory() as root, redirect_stdout(StringIO()), mock.patch.dict("os.environ", PYTHONDONTWRITEBYTECODE="1"):
            home = Path(root, run_smoke.BRAIN)
            home.mkdir(parents=True)
            for name, text in scripts.items():
                (home / f"{name}.py").write_text(text, encoding="utf-8")
            subprocess.run(["git", "init", "-q", root], check=True)
            self.assertEqual(run_smoke.scripts(root), ["error", "good", "slow", "untidy"])
            self.assertEqual(run_smoke.attempt("good", root=root), "")
            self.assertEqual(run_smoke.attempt("error", root=root), "error stopped with code 3")
            self.assertEqual(run_smoke.attempt("untidy", root=root), "untidy left files in the checkout: kept.txt")
            self.assertEqual(run_smoke.attempt("slow", .01, root), "slow did not end within 0.01 minutes")
