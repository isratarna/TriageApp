"""VOI question selection and stopping rule (spec E), on synthetic rules (tests/fixtures.py)."""
import unittest

from fixtures import PARAMS, REG, RULES, table
from triage.engine import Engine
from triage.voi import Selector

ENGINE = Engine(REG, RULES, PARAMS, n_samples=4000, seed=3)


def selector(**kw):
    return Selector(ENGINE, REG, PARAMS, **kw)


class Voi(unittest.TestCase):
    def test_asks_the_question_that_matters(self):
        fid, scores = selector().next(table(), {})
        self.assertEqual(fid, "c")            # c drives urgency, the costliest error
        self.assertNotIn("e", scores)         # e is in no rule: never a VOI candidate
        # Bayesian VOI is non-negative (up to Monte Carlo noise), except for rash (invariant 1)
        self.assertTrue(all(v >= -0.01 for f, (v, _) in scores.items() if f != "rash"))

    def test_never_stops_with_a_danger_sign_unasked(self):
        t = table(a="absent", c="absent")
        fid, scores = selector().next(t, {})
        self.assertEqual(fid, "d")            # stopping rule met, but d (danger sign) is still open
        self.assertIsNone(selector().next(t, {}, asked={"d"})[0])
        self.assertIsNone(selector().next(table(a="absent", c="absent", d="absent"), {})[0])

    def test_quantity_question_when_it_decides(self):
        fid, _ = selector().next(table(a="absent", c="present"), {})
        self.assertEqual(fid, "q")            # c present: age decides GO_NOW vs FACILITY_24H

    def test_stops_when_no_answer_can_change_the_decision(self):
        fid, scores = selector().next(table(a="absent", c="absent", d="absent"), {})
        self.assertIsNone(fid)
        self.assertTrue(all(c < PARAMS["voi_stop_threshold"] for _, c in scores.values()))

    def test_never_reasks(self):
        fid, _ = selector().next(table(), {}, asked={"c"})
        self.assertNotEqual(fid, "c")


class Comparators(unittest.TestCase):
    def test_fixed_order(self):
        s = selector(strategy="fixed", stop="none")
        self.assertEqual(s.next(table(), {})[0], "e")                 # guideline order, relevant or not
        self.assertEqual(s.next(table(e="absent"), {}, asked={"a"})[0], "b")

    def test_random_order_is_seeded(self):
        a = selector(strategy="random", stop="none", seed=1).order
        self.assertEqual(a, selector(strategy="random", stop="none", seed=1).order)
        self.assertEqual(sorted(a), sorted(PARAMS["question_order"]))

    def test_same_stopping_rule_for_comparators(self):
        self.assertIsNone(selector(strategy="fixed").next(table(a="absent", c="absent", d="absent"), {})[0])
        # with a danger sign open, the comparator keeps following its own order
        self.assertEqual(selector(strategy="fixed").next(table(a="absent", c="absent"), {})[0], "e")


class Groups(unittest.TestCase):
    """Live-only question groups and answers simulated at the reader's confidence (decisions 54)."""

    def test_group_is_one_question_with_two_outcomes(self):
        params = {**PARAMS, "question_groups": {"ab": ["a", "b"]}}
        off = Selector(ENGINE, REG, params).next(table(), {})[1]
        self.assertNotIn("group:ab", off)                       # experiments: groups not used
        sel = Selector(ENGINE, REG, params, groups=True)
        _, scores = sel.next(table(), {})
        self.assertIn("group:ab", scores)
        outs = sel.outcomes(table(), {}, "group:ab")
        self.assertAlmostEqual(sum(p for p, _, _ in outs), 1.0)
        none_of_them = outs[0][1]
        self.assertEqual((none_of_them["a"]["state"], none_of_them["b"]["state"]), ("absent", "absent"))
        self.assertNotIn("group:ab", sel.next(table(a="absent"), {})[1])  # one open member: ask it alone

    def test_group_comes_first_until_the_call_is_urgent(self):
        sel = Selector(ENGINE, REG, {**PARAMS, "question_groups": {"ab": ["a", "b"]}}, groups=True)
        self.assertEqual(sel.next(table(), {})[0], "group:ab")
        self.assertEqual(sel.next(table(a="absent"), {})[0], "group:ab")  # its last open member too
        self.assertNotEqual(sel.next(table(a="absent", b="absent"), {})[0], "group:ab")
        urgent = table(d="present")
        self.assertEqual(ENGINE.decide(urgent, {}).urgency, "GO_NOW")
        self.assertEqual(sel.next(urgent, {})[0], max(sel.next(urgent, {})[1], key=lambda f: sel.next(urgent, {})[1][f][0]))

    def test_answer_confidence(self):
        sure = Selector(ENGINE, REG, PARAMS).outcomes(table(), {}, "c")[0][1]["c"]["p"]
        self.assertEqual(sure["present"], 1.0)
        unsure = Selector(ENGINE, REG, {**PARAMS, "voi_answer_confidence": 0.9}).outcomes(table(), {}, "c")[0][1]["c"]["p"]
        self.assertAlmostEqual(unsure["present"], 0.9)
        self.assertAlmostEqual(sum(unsure.values()), 1.0)


if __name__ == "__main__":
    unittest.main()
