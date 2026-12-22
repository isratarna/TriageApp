"""Bangla language layer: folding, clauses, cue matching, negation scope, hedges, yes/no answers.
Sentences are SYNTHETIC; the lexicon is an engineer draft (configs/bangla.yaml)."""
import unittest

from triage import bangla
from triage.config import load_registry
from triage.numbers import parse, phrases

R = bangla.resources()
REG = load_registry()
CHOICE = [f for f, d in REG.items() if d["answer_type"] == "choice3"]


def read(*lines):
    """lines: (speaker, text) pairs -> {finding: argmax state}."""
    turns = [{"speaker": s, "text": t} for s, t in lines]
    ev = bangla.evidence(turns, CHOICE, R)
    out = {}
    for f in CHOICE:
        p = bangla.lexical_reading(ev[f], R)
        out[f] = max(p, key=p.get)
    return out


class Folding(unittest.TestCase):
    def test_spelling_variants_fold_together(self):
        for a, b in (("জ্বর", "জর"), ("কাশি", "কাসি"), ("বমি", "বমী"), ("শ্বাসকষ্ট", "সাসকস্ট")):
            self.assertEqual(R.fold(a), R.fold(b), (a, b))

    def test_nukta_ya_is_not_folded_into_ja(self):
        self.assertNotEqual(R.fold("হয়"), R.fold("হজ"))

    def test_digits_and_case(self):
        self.assertEqual(R.fold("৩ Din"), "3 din")


class Clauses(unittest.TestCase):
    def test_punctuation_and_conjunctions_split(self):
        self.assertEqual(len(bangla.clauses("চোখ লাল কিন্তু কাশি নেই", R)), 2)
        self.assertEqual(len(bangla.clauses("জ্বর আছে। কাশি নেই, সর্দি আছে", R)), 3)

    def test_decimal_point_is_not_a_break(self):
        self.assertEqual(len(bangla.clauses("জ্বর 101.5 ছিল", R)), 1)


class Readings(unittest.TestCase):
    def test_present_and_unmentioned(self):
        out = read(("CG", "তিন দিন ধরে জ্বর, গায়ে লাল লাল দানা উঠেছে।"))
        self.assertEqual(out["fever"], "present")
        self.assertEqual(out["rash"], "present")
        self.assertEqual(out["cough"], "not_discussed")  # never mentioned: not "absent"

    def test_negation_words_and_negated_verbs(self):
        self.assertEqual(read(("CG", "কাশি নেই"))["cough"], "absent")
        self.assertEqual(read(("CG", "গায়ে কোনো দানা দেখিনি"))["rash"], "absent")
        self.assertEqual(read(("CG", "এখনো কিছু ওঠেনি"))["rash"], "absent")
        self.assertEqual(read(("CG", "no cough"))["cough"], "absent")

    def test_words_ending_in_ni_are_not_negations(self):
        self.assertEqual(read(("CG", "একটু আগে খিঁচুনি হয়েছে"))["convulsions"], "present")
        self.assertEqual(read(("CG", "পানি খাচ্ছে"))["unable_to_drink_or_breastfeed"], "absent")

    def test_longest_cue_wins_and_absent_cues(self):
        self.assertEqual(read(("CG", "বুকের দুধ টানতে পারছে না"))["unable_to_drink_or_breastfeed"], "present")
        self.assertEqual(read(("CG", "কিছুই পেটে থাকছে না"))["vomits_everything"], "present")

    def test_negation_scope_stays_with_its_finding(self):
        out = read(("CG", "চোখ লাল কিন্তু কাশি নেই"))
        self.assertEqual((out["red_eyes"], out["cough"]), ("present", "absent"))
        out = read(("CG", "চোখ লাল কাশি নেই"))  # no punctuation (speech recognition)
        self.assertEqual((out["red_eyes"], out["cough"]), ("present", "absent"))
        self.assertEqual(read(("CG", "পানি খাচ্ছে কোনো সমস্যা নেই"))["unable_to_drink_or_breastfeed"], "absent")

    def test_collective_denial(self):
        out = read(("CG", "না, কাশি সর্দি কিছুই নাই।"))
        self.assertEqual((out["cough"], out["runny_nose"]), ("absent", "absent"))

    def test_hedge_is_not_a_negation(self):
        out = read(("CG", "গায়ে কী যেন উঠছে মনে হয়"))
        self.assertEqual(out["rash"], "present")
        ev = bangla.evidence([{"speaker": "CG", "text": "গা গরম গরম লাগে ঠিক বুঝতেছি না"}], ["fever"], R)
        self.assertEqual(ev["fever"][-1].polarity, "present")
        self.assertEqual(ev["fever"][-1].kind, "hedged")

    def test_yes_no_answers_link_to_the_question(self):
        self.assertEqual(read(("HW", "খিঁচুনি হয়েছে?"), ("CG", "জি না।"))["convulsions"], "absent")
        self.assertEqual(read(("HW", "প্রস্রাব কি কম হচ্ছে?"), ("CG", "হ্যাঁ।"))["reduced_urine"], "present")
        out = read(("HW", "কাশি আছে?"), ("CG", "হ্যাঁ।"), ("HW", "আচ্ছা।"), ("CG", "না।"))
        self.assertEqual(out["cough"], "present")  # a later bare "না" answers the later turn, not the cough

    def test_number_answer_affirms_the_finding(self):
        self.assertEqual(read(("HW", "জ্বর কত দিনের?"), ("CG", "পাঁচ দিন হয়ে গেল।"))["fever"], "present")
        self.assertEqual(read(("HW", "দানা? বয়স কত?"), ("CG", "সাত বছর।"))["rash"], "not_discussed")

    def test_latest_statement_wins(self):
        out = read(("CG", "না, কাশি নেই।"), ("HW", "আচ্ছা।"), ("CG", "ভুল বললাম, কাল থেকে কাশি হচ্ছে।"))
        self.assertEqual(out["cough"], "present")

    def test_exclusions_and_entailed_denials(self):
        self.assertEqual(read(("CG", "হামের টিকা দুইবার দেওয়া হয়েছে"))["measles_contact"], "not_discussed")
        out = read(("CG", "না, vomiting নাই"))
        self.assertEqual((out["persistent_vomiting"], out["vomits_everything"]), ("absent", "absent"))

    def test_health_worker_turns_are_not_evidence(self):
        out = read(("HW", "কাশি, জ্বর বা দানা আছে?"))
        self.assertEqual({out[f] for f in ("cough", "fever", "rash")}, {"not_discussed"})

    def test_banglish_and_code_mixed(self):
        out = read(("CG", "Tin din dhore jor, kashi nai"))
        self.assertEqual((out["fever"], out["cough"]), ("present", "absent"))
        out = read(("CG", "Rash আছে, কিন্তু bleeding কিছু দেখি নাই।"))
        self.assertEqual((out["rash"], out["bleeding"]), ("present", "absent"))


class Distributions(unittest.TestCase):
    def test_readings_are_distributions_and_hedges_are_less_confident(self):
        direct = bangla.lexical_reading(bangla.evidence([{"speaker": "CG", "text": "জ্বর আছে"}], ["fever"], R)["fever"])
        hedged = bangla.lexical_reading(bangla.evidence([{"speaker": "CG", "text": "মনে হয় জ্বর"}], ["fever"], R)["fever"])
        for p in (direct, hedged, bangla.lexical_reading([])):
            self.assertAlmostEqual(sum(p.values()), 1.0)
        self.assertGreater(direct["present"], hedged["present"])

    def test_every_cue_finding_is_registered(self):
        self.assertLessEqual(set(R.cues), set(CHOICE))
        self.assertLessEqual(set(R.quantity_context), set(REG))
        self.assertTrue(R.pending)  # still an engineer draft: the final run must refuse it


class Quantities(unittest.TestCase):
    def test_spans_fit_the_finding(self):
        turns = [{"speaker": "HW", "text": "বয়স কত?"}, {"speaker": "CG", "text": "দুই বছর। জ্বর তিন দিন।"}]
        self.assertEqual(bangla.quantity_spans(turns, "age", phrases, R)[0], "দুই বছর")
        self.assertEqual(bangla.quantity_spans(turns, "fever_days", phrases, R)[0], "তিন দিন")
        doses = [{"speaker": "CG", "text": "হামের টিকা একবার দিয়েছি, জ্বর দুই দিন"}]
        self.assertEqual(bangla.quantity_spans(doses, "mr_vaccine_doses", phrases, R)[0], "একবার")

    def test_denied_vaccine_is_zero_doses(self):
        asked = {"speaker": "HW", "text": "হামের টিকা দিয়েছেন?"}
        spans = bangla.quantity_spans([asked, {"speaker": "CG", "text": "না, এখনো কোনো টিকা দেওয়া হয়নি।"}],
                                      "mr_vaccine_doses", phrases, R)
        self.assertEqual(spans[0], "টিকা দেওয়া হয়নি")
        self.assertEqual(parse(spans[0], "doses"), 0)
        later = [asked, {"speaker": "CG", "text": "না"}, {"speaker": "CG", "text": "না মানে একবার টিকা দিয়েছি"}]
        self.assertEqual(bangla.quantity_spans(later, "mr_vaccine_doses", phrases, R)[0], "একবার")
        self.assertEqual(bangla.quantity_spans([asked, {"speaker": "CG", "text": "জি"}], "mr_vaccine_doses", phrases, R), [])
        self.assertEqual(bangla.quantity_spans([{"speaker": "HW", "text": "জ্বর আছে?"}, {"speaker": "CG", "text": "না"}],
                                               "mr_vaccine_doses", phrases, R), [])
        self.assertIsNone(parse("জি না", "months"))  # only a dose count can be zero by denial

    def test_zero_doses_needs_a_measles_vaccine_denial(self):
        # demo call 8A3MSAZKf_0_02: the denial shares a clause with a temperature
        said = [{"speaker": "CG", "text": "হ্যা 101 102 এরকম আসে তো ওর হামের টিকাটা এখনো দেওয়া হয় নাই হ্যা"}]
        self.assertEqual(bangla.quantity_spans(said, "mr_vaccine_doses", phrases, R), ["টিকাটা এখনো দেওয়া হয় নাই"])
        for text in ["হামের কথা বলছি, টিকা নেওয়ার পর থেকে আমার কোনো অসুবিধা নেই",  # the negation is about something else
                     "হাম কিনা জানি না, আমি টিকা দিতে পারব কি না",                  # a question
                     "করোনার টিকা পাইনি"]:                                       # not measles: no MR word in the call
            self.assertEqual(bangla.quantity_spans([{"speaker": "CG", "text": text}], "mr_vaccine_doses", phrases, R), [],
                             text)
        covid = [{"speaker": "HW", "text": "ভ্যাকসিন কি নিয়েছেন?"}, {"speaker": "CG", "text": "না"}]
        self.assertEqual(bangla.quantity_spans(covid, "mr_vaccine_doses", phrases, R), [])


if __name__ == "__main__":
    unittest.main()
