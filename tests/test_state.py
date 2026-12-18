"""State manager update rules U1-U5 and escalation rule E1 (src/triage/state.py)."""
import unittest

from fixtures import PARAMS, REG, RULES, reading
from triage.engine import Engine
from triage.state import CallState


def state(window=None):
    s = CallState(REG, PARAMS, window)
    s.add_turn("CG", "...")
    return s


class UpdateRules(unittest.TestCase):
    def test_u1_commit_thresholds(self):
        s = state()
        s.update({"a": reading(0.6, 0.1), "b": reading(0.8, 0.1), "c": reading(0.1, 0.75)})
        self.assertEqual([s.findings[f]["state"] for f in "abc"], ["not_discussed", "present", "absent"])

    def test_u1_danger_signs_commit_earlier(self):
        s = state()
        s.update({"d": reading(0.45, 0.1), "a": reading(0.45, 0.1)})
        self.assertEqual((s.findings["d"]["state"], s.findings["a"]["state"]), ("present", "not_discussed"))

    def test_u2_latest_explicit_statement_wins(self):
        s = state()
        s.update({"a": reading(0.9, 0.0)})
        s.add_turn("CG", "no, actually not")
        s.update({"a": reading(0.05, 0.9)})
        self.assertEqual(s.findings["a"]["state"], "absent")
        self.assertEqual(s.history, [{"turn": 0, "finding": "a", "from": "not_discussed", "to": "present"},
                                     {"turn": 1, "finding": "a", "from": "present", "to": "absent"}])

    def test_u3_silence_never_erases(self):
        s = state()
        s.update({"a": reading(0.9, 0.0)})
        s.update({"a": reading(0.0, 0.0)})  # scrolled out of the window: "not discussed"
        self.assertEqual(s.findings["a"], {"state": "present", "p": reading(0.9, 0.0)})

    def test_u3_vague_reading_feeds_undiscussed_probabilities(self):
        s = state()
        s.update({"b": reading(0.4, 0.3)})
        self.assertEqual(s.findings["b"], {"state": "not_discussed", "p": reading(0.4, 0.3)})

    def test_u4_retracted_danger_sign_escalates(self):
        e = Engine(REG, RULES, PARAMS, n_samples=500, seed=0)
        s = state()
        s.update({"d": reading(0.9, 0.0)})
        self.assertEqual(s.escalation(e), [])
        s.update({"d": reading(0.0, 0.9)})
        self.assertEqual(s.findings["d"]["state"], "absent")
        self.assertEqual(s.escalation(e), ["retracted danger sign: d"])

    def test_u5_quantities_latest_parse_wins(self):
        s = state()
        s.update({"q": {"span": "দেড় বছর"}})
        self.assertEqual(s.quantities["q"], 18)
        s.update({"q": {"span": "not a number"}})
        self.assertEqual(s.quantities["q"], 18)
        s.update({"q": {"span": "২ বছর"}})
        self.assertEqual(s.quantities["q"], 24)

    def test_rolling_window(self):
        s = state(window=2)
        for k in range(4):
            s.add_turn("HW", str(k))
        self.assertEqual([t["text"] for t in s.window()], ["2", "3"])
        self.assertEqual(len(state().window()), 1)


class Escalation(unittest.TestCase):
    def test_e1_persistent_uncertainty_on_critical_finding(self):
        e = Engine(REG, RULES, PARAMS, n_samples=2000, seed=0)
        s = state()
        vague = reading(0.35, 0.3)  # u = 0.65 > 0.5
        s.update({"c": vague, "e": vague})
        self.assertEqual(s.escalation(e), [])  # one turn < persistence 2
        s.update({"c": vague, "e": vague})
        self.assertEqual(s.escalation(e), ["uncertain decision-critical finding: c (2 turns)"])  # e is not critical
        s.update({"c": reading(0.9, 0.0)})
        self.assertEqual(s.escalation(e), [])


if __name__ == "__main__":
    unittest.main()
