"""The check that recomputes submitted scores must catch a wrong one."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, mock
import copy
import json

from phl_brains import compile_brain
from tools import check_research

BRAIN = '{"format": "phl.skater.v1", "name": "Plain", "rules": []}'
REPORT = dict(benchmark="pickup-v1", split="dev", brain_sha256=compile_brain(BRAIN).digest,
              overall=dict(candidate=dict(gap_m=.5, clean=70)), cases=[dict(id="E08-01", tags=["fast"])])


class StudiesTest(TestCase):
    def test_every_submitted_brain_has_a_report(self):
        """The slow check would say it too, but that one is easy to forget."""
        folders = sorted(p for p in (check_research.ROOT / "research").iterdir() if p.is_dir())
        self.assertEqual([brain.name for brain, report in check_research.jobs(folders) if report is None], [])


class ResearchTest(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.study = self.root / "research" / "mine"
        self.study.mkdir(parents=True)
        for where in ("ROOT",):
            patch = mock.patch.object(check_research, where, self.root)
            patch.start()
            self.addCleanup(patch.stop)

    def save(self, report, name="plain.dev.json", brain=BRAIN):
        (self.study / "plain.brain.json").write_text(brain)
        if report is not None:
            (self.study / name).write_text(report if isinstance(report, str) else json.dumps(report))
        return next(iter(check_research.jobs([self.study])))

    def found(self, report, fresh=REPORT, **more):
        with mock.patch.object(check_research.bench, "evaluate", return_value=copy.deepcopy(fresh)) as run:
            _, problems, note = check_research.check(self.save(report, **more))
        return problems, note, run.call_count

    def test_an_honest_report_passes(self):
        self.assertEqual(self.found(REPORT), ([], "", 1))

    def test_a_last_digit_may_move_but_a_score_may_not(self):
        for gap, wrong in ((.50005, 0), (.4998, 1)):
            report = copy.deepcopy(REPORT)
            report["overall"]["candidate"]["gap_m"] = gap
            self.assertEqual(len(self.found(report)[0]), wrong, gap)
        for path, value in ((("clean",), 71), (("clean",), 70.0), (("clean",), True)):
            report = copy.deepcopy(REPORT)
            report["overall"]["candidate"][path[0]] = value
            wrong = self.found(report)[0]
            self.assertEqual(len(wrong), 0 if value == 70.0 and type(value) is float else 1, value)

    def test_missing_and_extra_parts_are_named(self):
        report = copy.deepcopy(REPORT)
        del report["overall"]["candidate"]["clean"]
        report["cases"].append(dict(id="E08-02", tags=[]))
        report["note"] = "trust me"
        text = "\n".join(self.found(report)[0])
        for part in ("overall.candidate.clean is only in the new", "cases has 2 entries, not 1",
                     "note is only in the saved"):
            self.assertIn(part, text)

    def test_a_report_must_belong_to_its_brain(self):
        report = dict(REPORT, brain_sha256="0" * 64)
        problems, _, runs = self.found(report)
        self.assertIn("another brain", problems[0])
        self.assertEqual(runs, 0)

    def test_test_scores_are_never_rerun(self):
        problems, note, runs = self.found(dict(REPORT, split="test"), name="plain.test.json")
        self.assertEqual((problems, runs), ([], 0))
        self.assertIn("maintainer", note)

    def test_recent_reports_need_their_packs(self):
        report = dict(REPORT, benchmark="pickup-recent-v1")
        with mock.patch.object(check_research, "missing", return_value=["13"]):
            problems, note, runs = self.found(report)
        self.assertEqual((problems, runs), ([], 0))
        self.assertIn("--pack 13", note)
        with mock.patch.object(check_research, "missing", return_value=[]):
            self.assertEqual(self.found(report, fresh=report), ([], "", 1))

    def test_bad_files_are_problems_not_crashes(self):
        for report, more in (("not json", {}), ("[1]", {}), ("{}", {}), (dict(REPORT, benchmark="mine-v1"), {}),
                             (None, {}), (REPORT, dict(brain="{}"))):
            self.assertEqual(len(self.found(report, **more)[0]), 1, (report, more))
            for path in self.study.iterdir():
                path.unlink()

    def test_command_fails_on_a_wrong_report(self):
        report = copy.deepcopy(REPORT)
        report["overall"]["candidate"]["clean"] = 90
        self.save(report)

        class Here:
            __enter__ = lambda self: self
            __exit__ = lambda *a: None
            map = staticmethod(map)

        with mock.patch.object(check_research, "ProcessPoolExecutor", Here), \
                mock.patch.object(check_research.bench, "evaluate", return_value=REPORT), \
                redirect_stdout(StringIO()) as screen:
            self.assertEqual(check_research.main(), 1)
            self.assertEqual(check_research.main(["nobody"]), 1)
        self.assertIn("overall.candidate.clean is 90, but a rerun gives 70", screen.getvalue())
        self.assertIn("No such study: nobody", screen.getvalue())


if __name__ == "__main__":
    main()
