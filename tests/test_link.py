"""Check Link's public interface and the films offline. No game or network."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples import handoff
    from phl_brains import CONTROLS, FIELDS
    from phl_brains.ctu.install import encoded
    from research.teamplay import replay, stock
    from research.teamplay.link import check, options, plays, records, skater

HERE = Path(__file__).resolve().parents[1] / "docs" / "drive"


@unittest.skipIf(np is None, "Install NumPy")
class LinkTest(unittest.TestCase):
    def observation(self, mode="5v5"):
        (x, _), _ = replay.fixture(mode)
        return dict(zip(FIELDS, x[0].tolist() + [0.0] * 8, strict=True))

    def test_shared_receiver(self):
        (x, _), _ = replay.fixture("5v5")
        w = options.load()
        self.assertEqual(sum(v.size for k, v in w.items() if "." in k), 87500)
        p = options.prob(w, x)
        self.assertEqual(p.shape, (4, len(options.NAMES)))
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        y = x.copy()
        y[:, 44:80] = x[:, 44:80].reshape(4, 3, 12)[:, [2, 0, 1]].reshape(4, 36)
        np.testing.assert_allclose(options.prob(w, y), p[:, [*range(11), 13, 11, 12]], atol=2e-6)
        with self.assertRaises(ValueError):
            options.prob(w, np.pad(x, ((0, 0), (0, 8))))
        y[0, 0] = np.nan
        with self.assertRaises(ValueError):
            options.make(y)
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "partial.npz"
            np.savez(bad, m=w["m"])
            with self.assertRaises(ValueError):
                options.load(bad)
            w = dict(w, s=w["s"].copy())
            w["s"][0] = 0
            bad2 = Path(tmp) / "scale.npz"
            np.savez(bad2, **w)
            with self.assertRaises(ValueError):
                options.load(bad2)

    def test_no_receiver(self):
        x = self.observation("1v1-g")
        v = np.array(list(x.values())[:152], "f")[None]
        self.assertLess(options.prob(options.load(), v)[0, 11:].max(), 1e-8)
        link = skater.Link()
        solo = link.single
        a = b = handoff.ZERO
        for i in range(6):
            x["time"] = i / 30
            l = link.step(x, a)
            r = solo.step(x, b)
            self.assertEqual((l.controls, l.assigned, l.fired), (r.controls, r.assigned, r.fired))
            self.assertEqual(l.memory[:-3], r.memory)
            a, b = l.memory, r.memory

    def test_yield_preserves_house(self):
        x = self.observation()
        x.update(
            {"base.pitch": 37.2, "base.yaw": -14.5, "base.roll": 1.0, "base.drive": 0.66, "base.pivot": 1.0}
        )
        x["stick.gap"] = 5.0
        m = skater.player("Link")
        r = m.step(x)
        self.assertFalse(r.assigned)
        self.assertEqual(r.controls, {k: x["base." + k] for k in CONTROLS})
        self.assertEqual(r.memory[29:34], (37.2, -14.5, 0.0, 0.0, 1.0))
        r = skater.player("Feet").step(x)
        self.assertTrue(r.assigned.isdisjoint(handoff.WRIST))
        self.assertTrue(all(r.controls[k] == x["base." + k] for k in handoff.WRIST))
        with self.assertRaises(ValueError):
            skater.player("Lanes", weights="irrelevant")
        x["stick.gap"] = 0.5
        self.assertEqual(skater.choose(x, None, (3.0, 0.0, 0.0)), (2.0, 0.0, 0.0))
        x["fallen"] = 1.0
        self.assertEqual(skater.choose(x, None, (3.0, 1.0, 0.0)), (0.0, 0.0, 0.0))

    def test_past_and_future(self):
        self.assertFalse(set(plays.FIT) & set(plays.VALIDATE))
        self.assertEqual(len(plays.FIT), 41)
        self.assertEqual(len(plays.VALIDATE), 5)
        self.assertFalse(set(plays.FIT + plays.VALIDATE) & {106, 107})
        (x, _), _ = replay.fixture("5v5")
        y = np.zeros((4, 14), "f")
        y[1, 3] = y[1, 9] = 1
        y[1, 12] = 10
        rows = check.grade(x, y, options.load())
        self.assertEqual(rows.shape, (1, 4))
        self.assertEqual(rows[0, 0], 10)
        self.assertEqual(rows[0, 2], 1)
        y[3, 3] = 1
        with self.assertRaises(ValueError):
            check.grade(x, y, options.load())

    def test_linkage(self):
        def call(t, receiver):
            return dict(action="pass", tick=t, actor=0, receiver=receiver)

        move = dict(event="transfer", tick=170, actor=0, receiver=2)
        rows = [call(0, 2), call(71, 2)]

        def measure(event=move):
            return [r["matched"] for r in records.associate(dict(events=[event]), rows)]

        self.assertEqual(measure(), [0, 1])
        self.assertEqual(measure(dict(move, receiver=1)), [0, 0])
        self.assertEqual(measure(dict(move, tick=271)), [0, 0])
        self.assertEqual(measure(dict(move, actor=5)), [0, 0])
        self.assertEqual(measure(dict(move, tick=70)), [1, 0])

    def test_input_seal(self):
        x = self.observation()
        rows = np.array([list(x.values())])
        seal = sha256(encoded(dict(zip(FIELDS, rows[0].tolist()))) + b"\n").hexdigest()
        leg = dict(players=[dict(observations=seal)])
        self.assertEqual(records.verify(1, leg, {}, rows), [])
        rows[0, 155] += 0.25
        with self.assertRaises(ValueError):
            records.verify(1, leg, {}, rows)

    def test_assets(self):
        self.assertEqual(
            set(records.ASSETS),
            {
                "link-" + name + s
                for name in records.TRIALS
                for s in [".json", ".zip", "-inputs.npz", "-plans.zip"]
                if (name, s) != ("duel", "-plans.zip")
            },
        )
        for n, h in records.ASSETS.values():
            self.assertGreater(n, 0)
            self.assertRegex(h, "^[a-f0-9]{64}$")

    def test_films(self):
        for name, n, forwards in [
            ("duel", 17965, [18611, 2304]),
            ("pair", 17266, [5591, 2834]),
            ("team", 17452, [3643, 3244]),
        ]:
            raw = (HERE / f"link-{name}.html").read_bytes().replace(b"\r\n", b"\n")
            doc = json.loads(
                raw.split(b'<script type="application/json" id="data">')[1].split(b"</script>")[0]
            )
            movies = doc.pop("movies")
            self.assertEqual([len(m) for m in movies], [l["frames"] + 1 for l in doc["legs"]])
            self.assertEqual(sum(len(m) - 1 for m in movies), n)
            self.assertEqual(stock.render(doc, movies, "Link", "Outlet"), raw)
            info = dict(
                pack="link-" + name, candidate="Link", opponent="Outlet", legs=doc["legs"], spec=doc["spec"]
            )
            with patch.object(records, "read", side_effect=lambda *a: json.dumps(info).encode()):
                result = records.metadata(name)
                self.assertEqual(result["summary"], doc["summary"])
                self.assertEqual([r["controlTicks"] for r in records.rows(result, True)], forwards)
                info["legs"][0]["players"][1]["changed"] = 1
                with self.assertRaises(ValueError):
                    records.metadata(name)

    def test_all_swings(self):
        payload = (HERE / "link.js").read_text(encoding="ascii").strip()
        doc = json.loads(payload.removeprefix("window.LINK_GAMES=").removesuffix(";"))
        clips = doc["clips"]
        self.assertEqual(len(clips), 15)
        self.assertEqual(
            sorted((c["shift"], c["swing"]) for c in clips),
            sorted((j, round(k * 10 / 3)) for j, frames in records.SWINGS.items() for k in frames),
        )
        self.assertEqual(sum(c["shot"] is not None for c in clips), 10)
        self.assertEqual(sum(c["shot"]["onTarget"] for c in clips if c["shot"]), 3)
        h = clips[0]
        self.assertEqual(h["shot"]["result"], "goal")
        i = h["bar"] - h["first"]
        self.assertGreater(h["track"][i - 1][4], 0)
        self.assertLess(h["track"][i][4], 0)
        self.assertEqual(h["shot"]["end"] - h["bar"], 6)
        self.assertEqual(h["track"][i][1], 1508)
