"""Check the public evidence without a game install, PyTorch or network calls."""

import csv
import gzip
import json
import re
import shutil
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from phl_brains import compile_brain
from phl_brains.__main__ import starter
from phl_brains.ctu import compare, drills
from progress import build, collect

# Just enough of a page to run docs/bench.js without a browser.
PAGE = """
class El{
  constructor(text="",value=""){this.kids=[text];this.value=value;this.style={};this.className=""}
  get textContent(){return this.kids.map(k=>k.textContent??k).join("")}
  set textContent(text){this.kids=[text]}
  append(...kids){this.kids.push(...kids)}
  replaceChildren(...kids){this.kids=kids}
  setAttribute(){}
  removeAttribute(){}
  get classList(){
    const names=this.className.split(" "),drop=n=>names.filter(x=>x!==n);
    const toggle=(n,on)=>{this.className=[...drop(n),...on?[n]:[]].join(" ")};
    return {contains:n=>names.includes(n),toggle};
  }
}
const ids={},$=id=>ids[id]??=new El();
const window={PHL_RESULTS:data,addEventListener:(name,f)=>{window[name]=f}};
const location={href:"http://localhost/"+query};
const history={pushState:(a,b,link)=>{location.href=link.href}};
new Function("window","document","location","history","Option",script)(
  window,{getElementById:$,createElement:()=>new El(),querySelectorAll:()=>[]},location,history,El);
const go={
  click:id=>$(id).onclick(),
  pick:id=>{$("run").value=id;$("run").onchange()},
  open:link=>{location.href=new URL(link,location.href).href;window.popstate()}
};
const look=()=>({run:$("run").value,notice:$("notice").textContent,shot:$("shotinfo").textContent});
const seen=[look(),...steps.map(([name,value])=>{go[name](value);return look()})];
console.log(JSON.stringify({seen,error:ids.error?.textContent,details:$("details").textContent,
  labels:$("run").kids.slice(1).flatMap(group=>group.kids.slice(1).map(o=>[o.value,o.textContent])),
  links:$("details").kids.filter(k=>k.href).map(k=>k.href),
  marks:$("target").kids.slice(1).map(m=>[m.title,m.style.left,m.style.bottom,m.style.marginLeft])}));
"""


def published():
    raw = (build.SITE / "results.js").read_text(encoding="utf8")
    return json.loads(raw.removeprefix("window.PHL_RESULTS=").rstrip(";\n"))


class TestProgress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {row["id"]: row for row in build.ledger()}
        cls.row = cls.rows["ladder-1v0"]
        cls.doc = compare.read(build.DATA / "ladder-1v0.json")
        cls.frames = json.loads(gzip.decompress((build.DATA / "ladder-1v0.json.gz").read_bytes()))

    def test_human_census_is_training_only(self):
        builds, raw = build.public_humans()
        rows = list(csv.DictReader(StringIO(raw.decode())))
        self.assertEqual(len(rows), 240)
        self.assertEqual(len({s["game"] for s in rows}), 120)
        self.assertEqual({g: v["games"] for g, v in builds.items()}, {"B1572": 58, "B1692": 62})
        self.assertEqual(sum(int(x["sample_frames"]) for x in rows), 3484735 * 2)
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a["game"], b["game"])
            self.assertEqual(a["unresolved"], b["unresolved"])
            self.assertLessEqual(float(a["unresolved"]), float(a["free"]))

    def test_complete_ladder_and_starter_names(self):
        for mode, _, _ in drills.LADDER:
            key = "ladder-" + mode
            doc = compare.read(build.DATA / (key + ".json"))
            run = build.record(self.rows[key], doc)
            self.assertEqual(run["mode"], mode)
            self.assertEqual(run["entries"], ["edge", "rush"])
            self.assertEqual(run["cap"], 12)
            self.assertEqual(run["shifts"], 2 * len(run["pairs"]))
        with self.assertRaisesRegex(ValueError, "digest"):
            build.record(dict(self.row, candidate="Rush"), self.doc)
        with self.assertRaisesRegex(ValueError, "schedule"):
            build.record(dict(self.row, stage="public test"), self.doc)

    def test_verify_export_rejects_malformed_data(self):
        # A local change to the house must not prevent a contributor testing
        # the record format. The release check verifies the real runner hash.
        with patch.object(collect.series, "revision", return_value=self.doc["spec"]["runner"]):
            collect.verify(self.doc, self.frames)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                collect.verify(self.doc, self.frames[:-1])
            with self.assertRaisesRegex(ValueError, "tracking"):
                collect.verify(self.doc, [self.frames[0][1:], *self.frames[1:]])
            short = deepcopy(self.frames)
            short[0][0][0] = True
            with self.assertRaisesRegex(ValueError, "coordinate"):
                collect.verify(self.doc, short)
            bad = deepcopy(self.doc)
            bad["summary"]["goals"][0] += 1
            with self.assertRaisesRegex(ValueError, "Counters"):
                collect.verify(bad, self.frames)
            bad = deepcopy(self.doc)
            bad["spec"]["tapes"] = False
            with self.assertRaisesRegex(ValueError, "complete official"):
                collect.verify(bad, self.frames)
        used = self.doc["spec"]["runner"][:12]
        with patch.object(collect.series, "revision", return_value="f" * 64):
            with self.assertRaisesRegex(ValueError, f"{used}.*{'f' * 12}.*commit"):
                collect.verify(self.doc, self.frames)

    def test_solo_replays_and_opposite_sides(self):
        run = build.record(self.row, self.doc)
        self.assertTrue(run["solo"])
        goals = [e for e in run["shots"] if e["result"] == "goal"]
        self.assertEqual([(e["shift"], e["actor"]) for e in goals], [(2, 0), (3, 1)])
        table = list(csv.DictReader(StringIO(build.summary_csv([run]).decode())))
        self.assertEqual([row["conceded"] for row in table], ["", ""])
        row = self.rows["s5-dev"]
        doc = compare.read(build.DATA / "s5-dev.json")
        r = build.record(row, doc)
        for team in (0, 1):
            subset = [s for s in r["shots"] if s["target"] and s["actor"] == team]
            self.assertEqual(len(subset), r["teams"][team]["targets"])
        shot = r["shots"][-1]
        self.assertEqual((shot["shift"], shot["actor"], shot["result"]), (11, 0, "goal"))
        self.assertLess(shot["xy"][0], 0)
        bad = deepcopy(doc)
        bad["summary"]["teams"][0]["targets"] += 1
        with self.assertRaisesRegex(ValueError, "Shot map"):
            build.record(row, bad)

    def test_replay_preserves_measurements_and_safe_links(self):
        raw = build.film(self.doc, self.frames, self.row).decode()
        self.assertIn("requested.get('shift')", raw)
        self.assertIn("requested.get('time')", raw)
        self.assertIn("../index.html?run=ladder-1v0", raw)
        self.assertIn("A · Edge", raw)
        self.assertIn("B · Rush", raw)
        data = raw.split('<script type="application/json" id="data">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(data), dict(self.doc, movies=self.frames))
        for key, value in [("candidate", "<script>"), ("opponent", 'a"b'), ("id", "../x")]:
            with self.assertRaises(ValueError):
                build.film(self.doc, self.frames, dict(self.row, **{key: value}))

    def test_featured_run_is_the_most_recent(self):
        def pick(*rows):
            runs = [
                dict(id=i, stage=s, date=d, mode=mode[0] if mode else "5v5")
                for i, (s, d, *mode) in enumerate(rows)
            ]
            run = build.featured(runs)
            return run and run["id"]

        dev, test = "development", "public test"
        self.assertEqual(pick((dev, "2026-12-29"), (dev, "2027-01-02"), (dev, "2026-12-31")), 1)
        self.assertEqual(pick((dev, "2026-12-29"), (dev, "2026-12-29"), ("ladder", "2027-01-02")), 0)
        self.assertEqual(pick((test, "2026-12-29"), (test, "2026-12-30"), (dev, "2027-01-02")), 1)
        self.assertEqual(pick((test, "2026-12-29"), (test, "2026-12-30", "1v1-g")), 0)
        self.assertEqual(pick((dev, "2026-12-29"), (test, "2026-12-30", "1v1-g")), 0)
        self.assertIsNone(pick(("ladder", "2026-12-29")))

    def test_long_names_fit_the_chart(self):
        data = published()
        run = next(r for r in data["runs"] if r["id"] == data["featured"])
        ranges = data["human"][run["game"]]["ranges"]
        self.assertEqual(build.chart(run, ranges), (build.ROOT / "hockey.svg").read_bytes())
        long, wide = "Patient Finisher Bot v12", "W" * 40
        for a, b, heads in (
            (long, "Baseline House Forward v3", [long, "Baseline…"]),
            (wide, "House", [wide[:17] + "…", "House"]),
        ):
            svg = build.chart(dict(run, candidate=a, opponent=b), ranges).decode()
            title = re.search(r'<title id="heading">(.*?)</title>', svg)[1]
            self.assertTrue(title.startswith(a) and title.endswith(b))
            size, shown = re.search(r'y="48" font-size="(\d+)"[^>]*>(.*?)<', svg).groups()
            self.assertEqual(shown, title)
            self.assertLess(int(size), 26)
            self.assertEqual(re.findall(r'y="93"[^>]*>(.*?)<', svg)[1:3], heads)

    def test_archive_finds_new_brains_and_old_pages(self):
        edge = json.loads(starter("edge"))
        brain = json.dumps(dict(edge, name="Newbot"))
        old, new = compile_brain(json.dumps(edge)).digest, compile_brain(brain).digest
        text = (build.DATA / "s5-dev.json").read_text(encoding="utf8")
        coordinates = (build.DATA / "s5-dev.json.gz").read_bytes()
        rows = [self.rows["s5-dev"], dict(self.rows["s5-dev"], id="newbot-dev", candidate="Newbot", date="2027-01-02")]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            runs, home = root / "progress/runs", root / "research/new_bot"
            runs.mkdir(parents=True)
            home.mkdir(parents=True)
            (root / "progress/experiments.csv").write_bytes(build.csv_file(rows))
            plan = [dict(first="s5-dev", second="newbot-dev", repeat="")]
            (root / "progress/comparisons.csv").write_bytes(build.csv_file(plan))
            for name, content in (("s5-dev", text), ("newbot-dev", text.replace(old, new))):
                (runs / (name + ".json")).write_text(content, encoding="utf8")
                (runs / (name + ".json.gz")).write_bytes(coordinates)
            with (
                patch.multiple(build, ROOT=root / "progress", SITE=root / "docs", DATA=runs),
                patch.object(collect.series, "revision", return_value=self.doc["spec"]["runner"]),
                patch.object(build, "film", return_value=b"film"),
                redirect_stdout(StringIO()),
            ):
                (home / "broken.brain.json").write_text("{", encoding="utf8")
                spaced = home / "new bot.brain.json"
                spaced.write_text(brain, encoding="utf8")
                with self.assertRaisesRegex(ValueError, f"Newbot in newbot-dev.*{new[:12]}"):
                    build.build(False)
                spaced.rename(home / "new-bot.brain.json")
                build.build(False)
                build.build(True)
                data = published()
                self.assertEqual(data["featured"], "newbot-dev")
                self.assertEqual(
                    [r["entries"] for r in data["runs"]],
                    [["edge", "rush"], ["research/new_bot/new-bot.brain.json", "rush"]],
                )
                self.assertIn(">Newbot<", (root / "progress/hockey.svg").read_text(encoding="utf8"))
                self.assertEqual([c["page"] for c in data["comparisons"]], ["compare/newbot-dev.html"])
                (root / "examples").mkdir()
                (home / "new-bot.brain.json").rename(root / "examples/new-bot.brain.json")
                self.assertEqual(build.source(new, "Newbot"), "examples/new-bot.brain.json")
                (root / "examples/new-bot.brain.json").rename(home / "new-bot.brain.json")
                for kind in ("film", "study", "compare"):
                    (root / "docs" / kind / "stale.html").write_bytes(b"film")
                (root / "docs/results.js").write_bytes(b"old")
                for flags in (["--check"], []):
                    with (
                        patch("sys.argv", ["build", *flags]),
                        redirect_stderr(StringIO()) as said,
                        self.assertRaises(SystemExit),
                    ):
                        build.main()
                    stale = "no run: compare/stale.html, film/stale.html, study/stale.html."
                    self.assertIn(stale, " ".join(said.getvalue().split()))
                    self.assertEqual("first: results.js" in said.getvalue(), bool(flags))
                self.assertEqual(published(), data)

    def test_export_matches_the_catalog(self):
        self.assertNotIn("<", (build.SITE / "results.js").read_text(encoding="utf8"))
        payload = published()
        front = build.featured(payload["runs"])
        self.assertEqual((payload["featured"], front["mode"]), (front["id"], "5v5"))
        self.assertEqual([r["id"] for r in payload["runs"]], list(self.rows))
        for r in payload["runs"]:
            key = r["id"]
            doc = compare.read(build.DATA / (key + ".json"))
            frames = json.loads(gzip.decompress((build.DATA / (key + ".json.gz")).read_bytes()))
            self.assertEqual(build.record(self.rows[key], doc, frames), r)
            self.assertTrue((build.SITE / "film" / (key + ".html")).is_file())
            for name in r["entries"]:
                self.assertTrue(name in ("edge", "rush", "house") or (build.ROOT.parent / name).is_file())

    def test_controls_and_published_comparison_links(self):
        pairs = published()["comparisons"]
        self.assertTrue(any(c["first"] == "s5-dev" and c["second"] == "s5-control" for c in pairs))
        with (build.ROOT / "changes.csv").open(encoding="utf8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual({r["second"] for r in rows}, {c["second"] for c in pairs})
        for c in pairs:
            self.assertTrue((build.SITE / c["page"]).is_file())
            self.assertTrue((build.ROOT / c["report"]).is_file())
            first, second = [build.DATA / (c[key] + ".json") for key in ("first", "second")]
            compare.compare(first, second)
            measures = [row for row in rows if row["second"] == c["second"]]
            self.assertTrue(
                {"margin", "unresolved", "control", "consistency", "quality", "targetShare"}
                <= {v["measure"] for v in measures}
            )
            for x in measures:
                self.assertLessEqual(int(x["usable"]), int(x["starts"]))
                if x["change"]:
                    self.assertAlmostEqual(float(x["change"]), float(x["candidate"]) - float(x["baseline"]))
                if x["omitLow"]:
                    self.assertLessEqual(float(x["omitLow"]), float(x["omitHigh"]))

    def test_page_has_what_the_script_needs(self):
        page = (build.SITE / "index.html").read_text(encoding="utf8")
        script = (build.SITE / "bench.js").read_text(encoding="utf8")
        used = set(re.findall(r'(?:\$|set)\("(\w+)"', script))
        self.assertGreater(len(used), 20)
        self.assertEqual(used - set(re.findall(r'id="(\w+)"', page)), set())
        self.assertIn("releases/tag/replays", page.split("<footer>")[1])
        shortcuts = re.findall(r'href="\?run=([\w-]+)" data-match="([\w-]+)"', page)
        self.assertEqual(len(shortcuts), page.count("data-match="))
        for link, match in shortcuts:
            self.assertEqual(link, match)
            self.assertIn(link, self.rows)


@unittest.skipUnless(shutil.which("node"), "needs Node")
class TestPage(unittest.TestCase):
    def setUp(self):
        self.data = dict(published(), featured="s5-dev")
        self.runs = {r["id"]: r for r in self.data["runs"]}
        self.dev, self.solo = self.runs["s5-dev"], self.runs["ladder-1v0"]

    def only(self, *runs):
        self.data.update(runs=[*runs], comparisons=[])

    def visit(self, query="", *steps):
        script = (build.SITE / "bench.js").read_text(encoding="utf8")
        given = dict(script=script, data=self.data, query=query, steps=steps)
        setup = "".join(f"const {k}={json.dumps(v)};\n" for k, v in given.items())
        result = subprocess.run(
            [shutil.which("node"), "-"], input=setup + PAGE, capture_output=True, encoding="utf8"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        page = json.loads(result.stdout)
        self.assertNotIn("error", page)
        return page

    def test_picker_tells_runs_apart(self):
        labels = dict(self.visit()["labels"])
        self.assertEqual(set(labels), set(self.runs))
        self.assertEqual(len(set(labels.values())), len(labels))
        self.only(self.dev, self.solo)
        self.assertEqual(
            self.visit()["labels"],
            [
                ["s5-dev", "5v5 · Development · Edge vs Rush"],
                ["ladder-1v0", "1v0 · empty net · carry / slot"],
            ],
        )
        self.data["runs"].append(dict(self.dev, id="rerun"))
        self.data["runs"].append(dict(self.solo, id="newbot-1v0", candidate="Newbot"))
        self.assertEqual(
            self.visit()["labels"],
            [
                ["s5-dev", "5v5 · Development · Edge vs Rush · s5-dev"],
                ["rerun", "5v5 · Development · Edge vs Rush · rerun"],
                ["ladder-1v0", "1v0 · empty net · carry / slot · Edge vs Rush"],
                ["newbot-1v0", "1v0 · empty net · carry / slot · Newbot vs Rush"],
            ],
        )

    def test_unknown_run_says_so(self):
        steps = ["pick", "ladder-1v0"], ["open", "?run=gone"], ["open", "?run=s5-dev"]
        seen = self.visit("?run=missing", *steps)["seen"]
        self.assertEqual([s["run"] for s in seen], ["s5-dev", "ladder-1v0", "s5-dev", "s5-dev"])
        said = "Run {} is not published. Showing s5-dev.".format
        self.assertEqual([s["notice"] for s in seen], [said("missing"), "", said("gone"), ""])

    def test_links_on_the_page_keep_the_shot(self):
        for query in ("", "?run=s5-dev", "?run=missing"):
            page = self.visit(query, ["click", "beforeShot"], ["open", "#cases"])
            first, chosen, after = (s["shot"] for s in page["seen"])
            self.assertNotEqual(first, chosen)
            self.assertEqual(chosen, after)

    def test_shots_at_one_spot_are_both_visible(self):
        marks = self.visit()["marks"]
        self.assertEqual(len(marks), sum(t["targets"] for t in self.dev["teams"]))
        pair = [m for m in marks if "D02 · 0.74 s" in m[0]]
        self.assertEqual(pair[0][1:3], pair[1][1:3])
        self.assertEqual([m[3] for m in pair], ["-7px", "7px"])
        self.assertEqual({m[3] for m in marks if m not in pair}, {"0px"})
        # In this run the two shots are 9 mm apart. The left one moves left.
        for shots in (self.solo["shots"], self.solo["shots"][::-1]):
            self.only(dict(self.solo, shots=shots))
            marks = sorted(self.visit()["marks"], key=lambda m: float(m[1].rstrip("%")))
            self.assertEqual([m[3] for m in marks], ["-7px", "7px"])
        # Here three shots fall within 4 cm of each other.
        self.only(self.runs["skills-1v0-g"])
        marks = sorted(self.visit()["marks"], key=lambda m: float(m[1].rstrip("%")))
        self.assertEqual([m[3] for m in marks], ["-14px", "0px", "14px"])

    def test_setup_guide_and_brains_are_linked(self):
        main = "https://github.com/Dalfan4Puck/PHL-Brains/blob/main/"
        self.assertEqual(self.visit()["links"], [main + "SANDBOX.md"])
        for run, name in (("stride-dev", "stride"), ("pickup-duel", "gather")):
            links = self.visit("?run=" + run)["links"]
            self.assertEqual(links, [main + "SANDBOX.md", f"{main}examples/{name}.brain.json"])
        path = "research/new_bot/new-bot.brain.json"
        self.only(dict(self.dev, entries=[path, "rush"]))
        page = self.visit()
        self.assertEqual(page["links"], [main + "SANDBOX.md", main + path])
        self.assertIn(path, page["details"])
