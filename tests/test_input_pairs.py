"""Synthetic mentor tapes. No simulator, recordings or NumPy required."""

from io import BytesIO
import json
from math import prod
import unittest
from zipfile import ZipFile

from research.mentor.input_pairs import compare, report, tick


def recording(n=4, command=None, wrist=None, physics=None):
    # Change the last field in the last slot so checking only the focal skater fails.
    def stream(length, width, changed):
        values = bytearray(length * width * 4)
        if changed is not None:
            values[(changed + 1) * width * 4 - 1] = 1
        return bytes(values)

    return dict(commands=stream(n, 120, command), wrists=stream(tick(n), 40, wrist),
                ticks=stream(tick(n), 623, physics), b=b"", f=b"", spin=b"", extra=b"")


def pack(records, dtype="<f4"):
    buf = BytesIO()
    dims = dict(commands=(4, 10, 12), wrists=(13, 10, 4), ticks=(13, 623),
                b=(5, 10, 48), f=(5, 12), spin=(5, 7), extra=(5, 10, 12))
    with ZipFile(buf, "w") as z:
        for k, shape in dims.items():
            layout = str(dict(descr=dtype, fortran_order=False, shape=shape))[:-1] + ", }"
            header = b"\x93NUMPY\x01\x00v\x00" + layout.encode().ljust(117) + b"\n"
            z.writestr(k + ".npy", header + (records[k] or bytes(prod(shape) * 4)))
    return buf.getvalue()


def packet(slots=(0, 5), dtype="<f4", extra=()):
    name = "1v1-G001-1"
    players = dict(night=recording(command=0, physics=0),
                   first=recording(command=2, physics=6), second=recording())
    players.update({p: recording() for p in extra})
    schedule = []
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        for slot in slots:
            side = "red" if slot == 0 else "blue"
            folder = "focus" if slot == 0 else "other"
            schedule.append(dict(opening=name, seed=12, folder=folder, slot=slot, seconds=7))
            for player, data in players.items():
                root = f"{player}/group/{folder}/{name}/"
                response = dict(opening=name, seed=12, seconds=7, variant=player, side=side, ticks=13)
                z.writestr(root + "response.json", json.dumps(response))
                score = dict(start=name, controlled=[slot], frames=4, physics={"ticks": 13})
                z.writestr(root + "score.json", json.dumps(score))
                z.writestr(root + "tape.npz", pack(data, dtype))
        manifest = dict(players=list(players), format="phl.mentor.1", schedule=dict(group=schedule))
        z.writestr("manifest.json", json.dumps(manifest))
    return buf


class InputPairs(unittest.TestCase):
    def test_only_the_two_students_show_the_difference(self):
        result = report(packet())
        self.assertEqual((result["comparisons"], result["investigate"]), (6, 2))
        flagged = [p for p in result["pairs"] if p["investigate"]]
        self.assertEqual([p["slot"] for p in flagged], [0, 5])
        for row in flagged:
            self.assertEqual((row["left"], row["right"]), ("first", "second"))
            self.assertEqual((row["firstCommand"], row["commandTick"], row["firstPhysicsTick"]), (2, 7, 6))
            self.assertIsNone(row["firstWristTick"])
            self.assertTrue(row["physicsBeforeInput"])

    def test_five_players_make_ten_pairs_per_seat(self):
        result = report(packet(extra=("third", "fourth")))
        keys = {(q["slot"], q["left"], q["right"]) for q in result["pairs"]}
        self.assertEqual(len(keys), 20)
        self.assertEqual(result["comparisons"], 20)
        self.assertIn((5, "third", "fourth"), keys)

    def test_start_of_command_and_earlier_wrist(self):
        self.assertEqual([tick(i) for i in range(5)], [0, 3, 7, 10, 13])
        self.assertEqual(tick(40), 133)
        for when in (4, 5, 6):
            result = compare(recording(), recording(command=3, wrist=5, physics=when))
            self.assertEqual(result["firstInputTick"], 5)
            self.assertEqual(result["investigate"], when < 5)
        self.assertFalse(compare(recording(), recording(command=2, physics=7))["investigate"])

    def test_no_command_change(self):
        self.assertFalse(compare(recording(), recording())["investigate"])
        self.assertTrue(compare(recording(), recording(physics=12))["investigate"])
        self.assertFalse(compare(recording(), recording(wrist=8, physics=8))["investigate"])
        other = recording()
        other["spin"] = b"changed"
        self.assertEqual(compare(recording(), other)["differentInitial"], ["spin"])
        self.assertTrue(compare(recording(), other)["investigate"])

    def test_unequal_lengths_use_only_the_common_prefix(self):
        result = compare(recording(3), recording(command=3, wrist=10, physics=10))
        self.assertTrue(result["unequalLength"])
        self.assertIsNone(result["firstInputTick"])
        self.assertIsNone(result["firstPhysicsTick"])
        self.assertTrue(result["investigate"])
        self.assertFalse(compare(recording(3), recording(command=1, physics=8))["investigate"])

    def test_missing_colour_and_wrong_layout(self):
        with self.assertRaisesRegex(ValueError, "both colours"):
            report(packet(slots=(0,)))
        with self.assertRaisesRegex(ValueError, "layout"):
            report(packet(dtype="<i4"))
