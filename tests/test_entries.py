"""Development approach packs, independent of the official benchmark."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from examples.craft import shifts


class PacketTests(TestCase):
    def test_published_replays_match_pairs(self):
        for name in shifts.PACKS:
            page = (Path(__file__).resolve().parents[1] / "docs" / "entries" / (name + ".html")).read_bytes()
            block = page.split(b'id="data">')[1].split(b"</script>")[0]
            d = json.loads(block)
            self.assertEqual(d["spec"]["mode"], "1v1-g")
            self.assertEqual([k["start"] for k in d["legs"]], [f"D{i // 2 + 1:02d}" for i in range(8)])
            self.assertEqual(sum(k["physics"]["ticks"] for k in d["legs"]), shifts.PACKS[name][4])
            self.assertEqual([len(v) - 1 for v in d["movies"]], [k["frames"] for k in d["legs"]])
            self.assertEqual(shifts.report.summarize(d["spec"], d["legs"]), d["summary"])
            self.assertEqual(d["summary"]["goals"], [0, int(name == "none-touch")])

    def test_offline_refuses_changed_file(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                shifts.verified(d, "../outside", ".zip", True)
            with self.assertRaises(FileNotFoundError):
                shifts.verified(d, "none-touch", ".zip", False)
            f = Path(d) / "none-touch.zip"
            f.write_bytes(b"short")
            with self.assertRaises(ValueError):
                shifts.verified(d, "none-touch", ".zip", True)
            self.assertEqual(f.read_bytes(), b"short")


@skipUnless(find_spec("numpy"), "requires NumPy")
class EntryTests(TestCase):
    def test_ready_requires_control_and_angle_on_same_start(self):
        import numpy as np
        from research.entries.run import tables

        z = np.zeros((2, 6, 46, 41), "f")
        z[:, :, :, 10] = 1
        z[:, :, :, 30] = 1
        z[0, :, -1, 30:32] = [0, 1]
        h = np.zeros((2, 6, 150), bool)
        h[1] = True
        a = dict(game=np.array([86, 87], "i1"), obs=z, move=np.zeros((2, 6, 45, 8), "f"), custody=h)
        first = next(tables(a))
        self.assertEqual((first["n"], first["ready"], first["end"], first["last"]), (2, 0, 0.5, 0))
        h[0, :, -3:] = True
        self.assertAlmostEqual(next(tables(a))["ready"], 0.1)
        z[1, 5, 0, 3] = 0.0002
        self.assertEqual(next(tables(a))["n"], 1)
        a["move"][0, 0, 2, 7] = 17.1
        with self.assertRaises(ValueError):
            list(tables(a))

    def test_handoffs_are_bounded(self):
        import numpy as np
        from examples.craft.forward import bound, carrying

        prev = np.zeros(3)
        target = np.array([3.0, 40.0, -90.0])
        np.testing.assert_array_equal(bound(prev, target), [1.0, 11.5, -17.0])
        np.testing.assert_array_equal(bound(prev, target, True), [1.0, 14.0, -27.0])
        inputs = {"stick.gap": 1.4, "puck.height": 0.36, "fallen": 0}
        self.assertTrue(carrying(inputs))
        for key, v in [("stick.gap", 1.45), ("puck.height", 0.42), ("fallen", 1)]:
            self.assertFalse(carrying({**inputs, key: v}))

    def test_two_players_do_not_share_memory(self):
        from examples.craft.forward import Forward
        from examples.craft import pairs
        from phl_brains import FIELDS, CONTROLS
        from phl_brains.ctu import cli

        x = dict.fromkeys(FIELDS, 0.0)
        x.update(zip(FIELDS[:41], map(float, pairs.data()["obs"][0, 0, 0])))
        a = Forward(
            cli.entry(str(Path(__file__).resolve().parents[1] / "examples" / "cradle-lines.brain.json"))
        )
        r = a.step(x)
        self.assertEqual(len(r.memory), 73)
        self.assertEqual(set(r.controls), set(CONTROLS))
        a.step(x, r.memory)
        self.assertEqual(a.step(x), r)
        with self.assertRaises(ValueError):
            a.step(x, (0.0,))
