"""Protocol rule 3: numbers are parsed in code. Word lists are pending native-speaker review,
so these tests check the parser, not the completeness of the lexicon."""
import unittest

from triage.numbers import candidates, parse


class Parse(unittest.TestCase):
    def test_values(self):
        cases = [
            ("দেড় বছর", "months", 18), ("২ বছর ৩ মাস", "months", 27), ("সাড়ে তিন বছর", "months", 42),
            ("৬ মাস", "months", 6), ("ek bochor", "months", 12), ("2 years", "months", 24),
            ("৩দিন", "days", 3), ("তিন দিন", "days", 3), ("5 din", "days", 5), ("1 week", "days", 7),
            ("৪", "days", 4), ("dui bar", "doses", 2), ("২ ডোজ", "doses", 2), ("৫০", "breaths_per_minute", 50),
            ("একবার", "doses", 1), ("দুইবার", "doses", 2), ("তিনদিন", "days", 3),
        ]
        for span, unit, want in cases:
            with self.subTest(span=span):
                self.assertAlmostEqual(parse(span, unit), want)

    def test_undetermined(self):
        for span, unit in [("২", "months"), ("", "days"), (None, "days"), ("jor", "days"),
                           ("৩ দিন ২ ডোজ", "days"), ("৩ মাস", "doses")]:
            with self.subTest(span=span):
                self.assertIsNone(parse(span, unit))

    def test_repeated_age_is_not_added_up(self):
        # a real call: the caregiver says the age, the health worker repeats it two ways (was read as 90 months)
        self.assertAlmostEqual(parse("দুই বছর ছয় মাস দুই বছর ছয় মাস আড়াই বছর", "months"), 30)
        self.assertIsNone(parse("২ বছর ৩ মাস, ২ বছর", "months"))  # two different ages: not determined

    def test_age_in_days(self):
        self.assertAlmostEqual(parse("১৫ দিন", "months"), 15 / (365.25 / 12))


class Candidates(unittest.TestCase):
    def test_finds_phrases_in_order(self):
        text = "আমার দেড় বছরের বাচ্চার তিন দিন ধরে জ্বর, ১০২ জ্বর। tin din dhore bomi, ek kotha"
        self.assertEqual(candidates(text), ["দেড় বছরের", "তিন দিন", "১০২", "tin din"])

    def test_number_word_needs_unit(self):
        self.assertEqual(candidates("ek kotha, one more thing, tin-ta"), [])
        # a number word as a prefix of an ordinary word is not a number
        self.assertEqual(candidates("একটু দুধ খেয়েছে, ekhon bhalo, বারবার বমি"), [])
