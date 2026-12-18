"""De-identification layers (src/triage/deid.py). Invented sentences only: never real calls in tests."""
import unittest

from triage import deid

P = deid.protected_words()


class TestDeid(unittest.TestCase):
    def test_name_between_from_and_verb_and_its_repeat(self):
        text, n = deid.local("আসসালামু আলাইকুম। আমি মিরপুর থেকে ফারিয়া ইসলাম বলতেছি। "
                             "ফারিয়া শুনতে পাচ্ছি। তিন দিন ধরে জ্বর।", {}, P)
        for gone in ("মিরপুর", "ফারিয়া", "ইসলাম"):
            self.assertNotIn(gone, text)
        self.assertIn("তিন দিন ধরে জ্বর", text)  # evidence and duration survive
        self.assertGreater(n["spread:person"], 0)

    def test_my_name_spreads(self):
        text, _ = deid.local("আমার নাম রহিম। রহিম ভাই বলুন, কাশি আছে?", {}, P)
        self.assertNotIn("রহিম", text)
        self.assertIn("কাশি", text)

    def test_symptom_words_are_never_removed(self):
        text, _ = deid.local("আমি জ্বর নিয়ে বলছি, বাচ্চার গায়ে দানা উঠেছে", {}, P)
        self.assertIn("জ্বর", text)
        self.assertIn("দানা", text)

    def test_metadata_and_phone(self):
        text, n = deid.local("করিম সাহেব, নম্বর ০১৭১১ ২২৩৩৪৪, বরিশাল", {"caller_name": "করিম",
                                                                        "caller_location": "বরিশাল"}, P)
        for gone in ("করিম", "বরিশাল", "০১৭১১"):
            self.assertNotIn(gone, text)
        self.assertEqual(n["rules:phone"], 1)

    def test_llm_items_are_verified_not_trusted(self):
        text, n = deid.from_llm("জি সালমা আপা, জ্বর কত দিন?",
                                [{"text": "সালমা", "type": "person"}, {"text": "নেই এমন নাম", "type": "person"},
                                 {"text": "জ্বর", "type": "other"}], P)
        self.assertEqual(text, "জি [নাম] আপা, জ্বর কত দিন?")  # absent string ignored, symptom kept
        self.assertEqual(n, {"llm:person": 1})


if __name__ == "__main__":
    unittest.main()
