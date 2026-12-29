from copy import deepcopy
import json
from math import exp, log
from pathlib import Path
import unittest

from phl_brains.challenge import reads
from phl_brains.challenge.archive import Block

ROSTER = tuple((1 if i < 5 else -1, 1, int(i % 5 == 4)) for i in range(10))
QUESTION = 15
SAVED = Path(__file__).resolve().parents[1] / "benchmarks/reads-v1/scores.json"


def scene(ticks=140, speed=20000):
    """A puck sliding up the ice from slot 0. Slot 1 waits ahead of it."""
    rows = []
    for t in range(ticks):
        players = []
        for i in range(10):
            x, z = (-15000 + 3000*i, 5000*(1 if i > 4 else -1))
            players.append([x, z, 0, 0, 0, 1000, 1000, x, 50, z+500, 0, 0, 0, 1000, 0, 0]
                           + [0]*13)
        rows.append([[0, 76, -20000 + speed*t//30, 0, 0, speed], *players])
    event(rows, 10, 0, enters=1)
    event(rows, 12, 0, exits=1)
    return rows


def event(rows, tick, slot, enters=0, exits=0):
    rows[tick][1+slot][23] += enters
    rows[tick][1+slot][24] += exits


def found(rows):
    return list(reads.reads(rows, "G", lambda t: f"G/0/{t}"))


class Population(unittest.TestCase):
    def test_release_and_labels(self):
        rows = scene()
        event(rows, 40, 1, enters=1)
        event(rows, 41, 1, exits=1)
        first, second = found(rows)
        self.assertEqual((first.id, first.view.releaser, first.touched, first.delay),
                         ("G/0/12", 0, (1,), 25))
        self.assertEqual((second.id, second.touched, second.delay, second.cut),
                         ("G/0/41", (), reads.HORIZON, False))

    def test_speed_and_other_contacts_reject_a_release(self):
        self.assertEqual(found(scene(speed=14000)), [])
        rows = scene()
        event(rows, 14, 6, enters=1)           # a touch before the question
        self.assertEqual(found(rows), [])
        rows = scene()
        event(rows, 11, 6, enters=1)           # another blade is still on the puck
        self.assertEqual(found(rows), [])
        rows = scene()
        event(rows, 12, 6, enters=1, exits=1)  # two blades in the release tick
        self.assertEqual(found(rows), [])

    def test_one_touch_release(self):
        rows = scene()
        event(rows, 40, 6, enters=1, exits=1)
        self.assertEqual([r.id for r in found(rows)], ["G/0/12", "G/0/40"])

    def test_answers_ties_and_the_last_tick(self):
        for slots, name in (((0,), "releaser"), ((4,), "own_goalie"), ((9,), "rival_goalie"),
                            ((1, 7), "simultaneous")):
            rows = scene()
            for slot in slots:
                event(rows, 30, slot, enters=1)
            event(rows, 35, 2, enters=1)
            read, = found(rows)
            self.assertEqual((read.touched, reads.label(read)), (slots, name))
            self.assertEqual(reads.census([read])["labels"][name], 1)
        for tick, touched in ((QUESTION+reads.HORIZON, (3,)), (QUESTION+reads.HORIZON+1, ())):
            rows = scene()
            event(rows, tick, 3, enters=1)
            self.assertEqual(found(rows)[0].touched, touched)

    def test_only_the_length_of_the_recording_cuts_a_read(self):
        end = QUESTION+reads.HORIZON
        self.assertFalse(found(scene()[:end+1])[0].cut)
        self.assertTrue(found(scene()[:end])[0].cut)
        for tick in range(QUESTION+1, end):    # a touch must not rescue or remove a read
            for length in (end, end+1):
                rows = scene()[:length]
                event(rows, tick, 3, enters=1)
                read = found(rows)[0]
                self.assertEqual((read.touched, read.cut), ((3,), length == end))

    def test_a_goal_means_nobody(self):
        rows = scene()[:60]
        rows[-1][0][:3] = [0, 500, 40500]
        read, = found(rows)
        self.assertEqual((read.touched, read.goal, read.cut), ((), True, False))
        self.assertEqual(reads.label(read), "nobody")
        event(rows, 50, 9, enters=1)           # the goalie got a stick on it first
        read, = found(rows)
        self.assertEqual((read.touched, read.goal, read.cut), ((9,), False, False))

    def test_blocks_join_only_when_they_agree(self):
        rows = scene()
        a = Block("G", "train", "1692", 1, 100, 1, ROSTER, rows[:14])
        b = Block("G", "train", "1692", 1, 114, 1, ROSTER, rows[14:])
        joined, = reads.shifts([a, b])
        self.assertEqual((joined.offset, len(joined.rows)), (100, len(rows)))
        self.assertEqual(len(a.packed), 14)
        swapped = tuple((s, -h, g) for s, h, g in ROSTER)
        for change in (dict(offset=115), dict(shift=2), dict(game="H"), dict(roster=swapped)):
            other = Block(**{**b.__dict__, **change})
            self.assertEqual(len(list(reads.shifts([a, other]))), 2)
        pulled = Block(**{**b.__dict__, "roster": ROSTER[:9]})
        self.assertEqual(len(list(reads.shifts([a, pulled]))), 1)


class Causality(unittest.TestCase):
    def test_the_future_never_changes_the_question(self):
        rows = scene()
        event(rows, 40, 1, enters=1)
        before = found(rows)[0]
        for tick in range(QUESTION+1, len(rows)):
            changed = deepcopy(rows)
            for i, value in enumerate(changed[tick][0]):
                changed[tick][0][i] = -value + 777
            for b in changed[tick][1:]:
                b[:] = [99-v for v in b[:23]] + [1, 1] + [1-v for v in b[25:]]
            after = found(changed)[0]
            self.assertEqual((after.id, after.view, after.cut),
                             (before.id, before.view, before.cut))
        self.assertEqual(next(reads.releases(rows[:QUESTION+1])), (QUESTION, 0))
        self.assertEqual(reads.look(rows[:QUESTION+1], QUESTION, 0), before.view)

    def test_players_are_late_and_inputs_are_absent(self):
        rows = scene()
        view = found(rows)[0].view
        for tick in range(QUESTION-reads.LAG+1, QUESTION+1):   # movement still in transit
            for b in rows[tick][1:]:
                b[:20] = [v+5000 for v in b[:20]]
        for i in (4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 25, 26, 27, 28):
            for b in rows[QUESTION-reads.LAG][1:]:             # facing, stamina, controls
                b[i] += 1
        self.assertEqual(reads.look(rows, QUESTION, 0), view)
        rows[QUESTION-reads.LAG][2][0] += 1000
        self.assertNotEqual(reads.look(rows, QUESTION, 0), view)
        self.assertEqual(reads.Body._fields, ("x", "z", "vx", "vz", "bx", "by", "bz", "fallen"))


class Scoring(unittest.TestCase):
    def test_metrics_with_a_tie_and_a_cut_read(self):
        tie, plain = scene(), scene()
        event(tie, 40, 1, enters=1)
        event(tie, 40, 7, enters=1)
        event(plain, 40, 2, enters=1)
        population = [found(tie)[0], found(plain)[0], found(scene()[:60])[0]]
        p = [0.]*11
        p[1], p[7], p[2] = .5, .25, .25
        result = reads.score(lambda view: p, population)["overall"]
        self.assertEqual((result["n"], result["top1"], result["team"]), (2, .5, 1.))
        self.assertAlmostEqual(result["log_loss"], -(log(.75)+log(.25))/2, places=4)
        for bad in ([.1]*10, [.2]*11, [float("nan")]*11):
            with self.assertRaises(ValueError):
                reads.score(lambda view: bad, population)

    def test_gain_resamples_whole_games(self):
        def result(*games):
            return dict(games={str(i): dict(n=n, top1=v) for i, (n, v) in enumerate(games)})
        base = result((100, .5), (300, .4))
        self.assertEqual(reads.gain(result((100, .6), (300, .5)), base), [.1, .1, .1])
        mean, low, high = reads.gain(result((100, .9), (300, .4)), base)
        self.assertEqual((mean, low, high), (.1, 0., .4))


class Baselines(unittest.TestCase):
    def setUp(self):
        self.still = reads.Body(20, -40, 0, 0, 20, 0, -40, 0)   # out of every play below
        self.rink = reads.Rink(0., 0., .5, .5, 6.)

    def view(self, puck=reads.Puck(0, .1, 0, 0, 0, 20), **bodies):
        return reads.View(puck, tuple(bodies.get(f"p{i}", self.still) for i in range(10)), 0)

    def test_path(self):
        puck = reads.Puck(0, 1, 0, 0, 0, 20)
        track = reads.path(puck, self.rink, False)
        self.assertAlmostEqual(track[10][2], 20)
        self.assertEqual((track[-1][2], track[-1][3]), (46.5, 0))
        self.assertLess(reads.path(puck, self.rink)[-1][2], 46)
        heights = [y for _, y, _, _ in track]
        self.assertAlmostEqual(heights[4], 1-4.905*.16)
        self.assertEqual(heights[5:], [reads.ICE]*26)

    def test_first_to_the_path(self):
        ahead = reads.Body(3, 20, 0, 0, 3, 0, 20, 0)
        behind = ahead._replace(z=-10)
        track = reads.path(self.view().puck, self.rink)
        self.assertEqual(reads.first(self.view(p7=ahead, p2=behind), track, self.rink), 7)
        self.assertEqual(reads.first(self.view(p0=ahead), track, self.rink), reads.NOBODY)
        # Both arrive in the same tenth of a second. The closer one wins from either slot.
        closer = ahead._replace(x=2.9)
        for near, far in ((2, 7), (7, 2)):
            view = self.view(**{f"p{near}": closer, f"p{far}": ahead})
            self.assertEqual(reads.first(view, track, self.rink), near)

    def test_a_player_coasts_through_the_delay(self):
        """0.1 s late and one step of 0.1 s ahead. At 5 m/s he meets the puck at z = 2."""
        meets = reads.Body(0, 1, 0, 5, 0, 0, 1, 0)
        rows = next(reads.chances(self.view(p3=meets), self.rink))
        for name in ("near", "blade on the path"):
            self.assertAlmostEqual(rows[3][reads.RACE.index(name)], 1)

    def test_measured_ice_with_uneven_frames(self):
        """Frames come after 30, 30 and 40 ms. The true drag is 0.3 per second."""
        rows, clock = [], 0.
        for t in range(300):
            row = deepcopy(scene(1+QUESTION)[0])
            row[0] = [0, 76, 0, 0, 0, 40000*exp(-.3*clock)]
            rows.append(row)
            clock += .04 if t % 3 == 2 else .03
        wall = deepcopy(rows[:8])
        for t, row in enumerate(wall):         # straight into a side board and out again
            row[0] = [22000, 76, 0, 10000 if t < 5 else -2000, 0, 0]
        slow, fast, kept = reads.measure_ice([rows, wall])
        self.assertAlmostEqual(slow, (1-exp(-.03))/.1, places=3)
        self.assertAlmostEqual(fast, slow, places=3)
        self.assertAlmostEqual(kept, .2/(1-.1*slow), places=3)

    def test_the_same_data_gives_the_same_model(self):
        population = []
        for slot in (1, 2, 1, 6, None):
            rows = scene()
            if slot is not None:
                event(rows, 40, slot, enters=1)
            population += found(rows)
        model = reads.fit(population, (.3, .5, .2))
        self.assertEqual(model, reads.fit(population, (.3, .5, .2)))
        self.assertEqual(model, reads.Model.load(json.loads(json.dumps(model.data()))))
        for name in reads.BASELINES:
            p = model.predictor(name)(population[0].view)
            self.assertEqual(len(p), 11)
            self.assertAlmostEqual(sum(p), 1)
        self.assertEqual(reads.score(model.predictor("nobody"), population)["overall"]["top1"], .2)
        with self.assertRaises(ValueError):
            model.predictor("data")


class Saved(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads(SAVED.read_bytes())
        cls.model = reads.Model.load(cls.saved["model"])

    def test_saved_baselines_run_on_the_bundled_clips(self):
        self.assertEqual(self.saved["benchmark"], reads.VERSION)
        self.assertEqual(len(self.model.race), len(reads.RACE))
        self.assertEqual(set(self.saved["splits"]["dev"]["scores"]), set(reads.BASELINES))
        population = list(reads.bundled("dev"))
        counts = reads.census(population)
        self.assertEqual((counts["reads"], counts["scored"]), (15, 12))
        self.assertEqual(sum(counts["labels"].values()), 12)
        for name in reads.BASELINES:
            result = reads.score(self.model.predictor(name), population)
            self.assertEqual(result["overall"]["n"], 12)

    def test_race_reads_who_is_skating_to_the_puck(self):
        """Two mirrored players. Only the direction they skate in is different."""
        still = reads.Body(20, -40, 0, 0, 20, 0, -40, 0)
        coming = reads.Body(8, 20, -5, 0, 7, 0, 20, 0)
        going = reads.Body(-8, 20, -5, 0, -7, 0, 20, 0)
        bodies = [still]*10
        bodies[2], bodies[7] = coming, going
        view = reads.View(reads.Puck(0, .1, 0, 0, 0, 20), tuple(bodies), 0)
        p = self.model.predictor("race")(view)
        self.assertGreater(p[2], 3*p[7])
        self.assertAlmostEqual(sum(p), 1)
        k = reads.RACE.index("skating to it")
        for rows in reads.chances(view, self.model.rink):
            self.assertGreater(rows[2][k], .3)
            self.assertAlmostEqual(rows[2][k], -rows[7][k])
        self.assertGreater(self.model.race[k], .5)
