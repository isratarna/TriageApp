"""Cutting names out of real calls (scripts/cut_identity.py). Invented sentences only: never real calls in tests."""
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("cut_identity", Path(__file__).resolve().parents[1] / "scripts" / "cut_identity.py")
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)

ROW = {"id": "x", "duration_sec": 20.0, "turns": 3, "lines": [
    {"start": 0.0, "end": 2.0, "speaker": "HW", "text": "আপনার নাম বলুন"},
    {"start": 2.0, "end": 4.0, "speaker": "CG", "text": "কখগ ঘঙচ"},
    {"start": 4.0, "end": 9.0, "speaker": "CG", "text": "ছজঝ থেকে বলছি আমার জ্বর"}]}


class CutIdentity(unittest.TestCase):
    def test_words_go_and_times_move(self):
        r = ci.clean(ROW, {"n": 10, "words": [3, 4, 5, 6, 7], "cuts": [[2.0, 4.0], [4.5, 6.0]]})
        self.assertEqual([x["text"] for x in r["lines"]], ["আপনার নাম বলুন", "আমার জ্বর"])
        self.assertEqual([(x["start"], x["end"]) for x in r["lines"]], [(0.0, 2.0), (2.0, 5.5)])
        self.assertEqual((r["duration_sec"], r["turns"]), (16.5, 2))

    def test_unchecked_or_changed_call_is_left_out(self):
        self.assertIsNone(ci.clean(ROW, None))
        self.assertIsNone(ci.clean(ROW, {"n": 9, "words": [], "cuts": []}))

    def test_keeps_is_everything_outside_the_cuts(self):
        self.assertEqual(ci.keeps([[0.0, 1.0], [3.0, 4.0]], 5.0), [(1.0, 3.0), (4.0, 5.0)])
        self.assertEqual(ci.keeps([], 5.0), [(0.0, 5.0)])


if __name__ == "__main__":
    unittest.main()
