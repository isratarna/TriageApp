"""The demo-call labeller cuts text into words without losing a character, keeps line times inside their cue, and
can change speaker mid-sentence."""
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("label_demo_calls",
                                              Path(__file__).resolve().parents[1] / "scripts" / "label_demo_calls.py")
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)

SRT = """1
00:00:01,000 --> 00:00:03,000
হ্যালো আসসালামু আলাইকুম।

2
00:00:03,000 --> 00:00:07,000
>> ওয়ালাইকুম আসসালাম। জ্বী, বলুন? >> আমার বাচ্চার তিন দিন ধরে জ্বর
"""


class Labeller(unittest.TestCase):
    def test_pieces_keep_every_character(self):
        for text in ["আচ্ছা। তিন দিন ধরে জ্বর, মাথা ব্যথা আপনার বয়স কত?", ">> জ্বী। >> হ্যাঁ, কাশি আছে", "শুধু লেখা", "", "  ।  "]:
            ps = lab.pieces(text)
            self.assertEqual(lab.norm("".join(p["text"] for p in ps)), lab.norm(text))
            self.assertTrue(all(p["text"].strip() for p in ps))

    def test_marks_and_timing(self):
        tp = lab.timed_pieces(lab.parse_srt(SRT))
        # words: হ্যালো আসসালামু আলাইকুম। | >>ওয়ালাইকুম আসসালাম। জ্বী, বলুন? | >>আমার বাচ্চার তিন দিন ধরে জ্বর
        self.assertEqual([i for i, p in enumerate(tp) if p["mark"]], [3, 7])
        self.assertEqual(len(tp), 13)
        self.assertEqual((tp[0]["start"], tp[2]["end"]), (1.0, 3.0))  # cue 1's three words fill its time
        self.assertEqual(tp[3]["start"], 3.0)
        self.assertAlmostEqual(tp[-1]["end"], 7.0, places=1)
        self.assertTrue(all(a["end"] <= b["start"] + 0.01 for a, b in zip(tp, tp[1:])))

    def test_lines_merge_neighbours(self):
        tp = lab.timed_pieces(lab.parse_srt(SRT))
        lines = lab.lines_of(tp, lab.speakers_of([{"word": 1, "speaker": "CG"}, {"word": 4, "speaker": "HW"},
                                                  {"word": 8, "speaker": "CG"}], len(tp)))
        self.assertEqual([x["speaker"] for x in lines], ["CG", "HW", "CG"])
        self.assertEqual(lines[1]["text"], "ওয়ালাইকুম আসসালাম। জ্বী, বলুন?")
        glued = lab.lines_of(tp, ["CG"] * len(tp))[0]["text"]
        self.assertIn("আলাইকুম। ওয়ালাইকুম", glued)  # words of two cues are not glued together
        self.assertEqual(lab.norm(" ".join(x["text"] for x in lines)), lab.norm(" ".join(c[2] for c in lab.parse_srt(SRT))))


    def test_speaker_changes_mid_sentence(self):
        tp = lab.timed_pieces(lab.parse_srt("1\n00:00:16,000 --> 00:00:18,000\nআপনার বাচ্চা রাতে ঘুমাতে পারে না, ছটফট করতেছে।\n"))
        lines = lab.lines_of(tp, lab.speakers_of([{"word": 1, "speaker": "HW"}, {"word": 3, "speaker": "CG"}], len(tp)))
        self.assertEqual([(x["speaker"], x["text"]) for x in lines],
                         [("HW", "আপনার বাচ্চা"), ("CG", "রাতে ঘুমাতে পারে না, ছটফট করতেছে।")])
        self.assertTrue(16 < lines[1]["start"] < 18)

    def test_bad_turns_are_refused(self):
        for turns in ([], [{"word": 2, "speaker": "HW"}], [{"word": 1, "speaker": "HW"}, {"word": 1, "speaker": "CG"}],
                      [{"word": 1, "speaker": "HW"}, {"word": 9, "speaker": "CG"}], [{"word": 1, "speaker": "X"}]):
            with self.assertRaises(ValueError):
                lab.speakers_of(turns, 5)
        self.assertEqual(lab.speakers_of([{"word": 1, "speaker": "HW"}, {"word": 5, "speaker": "CG"}], 5),
                         ["HW"] * 4 + ["CG"])

    def test_overlapping_cues_stay_in_order(self):
        tp = lab.timed_pieces(lab.parse_srt("1\n00:00:05,000 --> 00:00:09,000\nএক।\n\n2\n00:00:04,000 --> 00:00:06,000\nদুই।\n"))
        lines = lab.lines_of(tp, ["CG", "HW"])
        self.assertEqual([x["start"] for x in lines], [5.0, 5.0])


if __name__ == "__main__":
    unittest.main()
