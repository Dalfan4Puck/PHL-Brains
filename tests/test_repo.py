from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from tools import check_repo


class RepoTest(TestCase):
    def test_repository_is_consistent(self):
        self.assertEqual(check_repo.problems() + check_repo.runner(), [])
        self.assertEqual(check_repo.frozen() + check_repo.research(), [])

    def test_finds_broken_links(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "b.md").write_text("# Two words\n# Two words\n", encoding="utf-8")
            (root / "a.md").write_text(
                "[ok](b.md#two-words-1) [web](https://example.com) [gone](c.md)\n"
                "[heading](b.md#three) [out](../secret.md)\n"
                f"[main]({check_repo.SELF}blob/main/d.md)\n"
                "```\n[code](e.md)\n```\n", encoding="utf-8")
            self.assertEqual(check_repo.problems(root), [
                "a.md: missing c.md", "a.md: no heading b.md#three",
                "a.md: missing ../secret.md", "a.md: missing d.md"])

    def test_notices_a_changed_runner(self):
        with mock.patch("phl_brains.ctu.series.revision", return_value="0"):
            self.assertEqual(len(check_repo.runner()), 1)
        with mock.patch("phl_brains.__version__", "9"):
            self.assertEqual(len(check_repo.runner()), 1)

    def test_notices_changed_frozen_files(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tools").mkdir()
            digest = "2c26b46b68ffc68ff99b453c1d30413413422d706483bfa0f98a5e886266e7ae"
            (root / "tools" / "frozen.txt").write_text(
                f"# note\n{digest}  a.txt\n{digest}  b.txt\n{digest}  c.txt\n", encoding="utf-8")
            (root / "a.txt").write_bytes(b"foo")
            (root / "b.txt").write_bytes(b"food")
            self.assertEqual([line.split()[0] for line in check_repo.frozen(root)], ["b.txt", "c.txt"])

    def test_research_needs_a_page_a_row_and_small_files(self):
        with TemporaryDirectory() as folder:
            home = Path(folder) / "research"
            for name in ("done", "lonely", "empty"):
                (home / name).mkdir(parents=True)
            for name in ("done", "lonely"):
                (home / name / "README.md").write_text("x", encoding="utf-8")
            (home / "README.md").write_text("| [Done](done/README.md) |", encoding="utf-8")
            (home / "done" / "big.json").write_bytes(b" " * (check_repo.LARGEST + 1))
            self.assertEqual(check_repo.research(folder), [
                "research/empty has no README.md", "research/README.md has no row for lonely",
                "research/done/big.json is over 1 MB. Keep it in local/."])
