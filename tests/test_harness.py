"""Replay and interactive harnesses with synthetic rules and fake readers/caregiver (no network)."""
import unittest

from fixtures import PARAMS, REG, RULES, reading
from triage.adapters import CardOracle, OracleExtractor
from triage.engine import Engine
from triage.harness import LLMSystem, Pipeline, interactive, recalibrate, replay
from triage.safety import Decision
from triage.voi import Selector

ENGINE = Engine(REG, RULES, PARAMS, n_samples=2000, seed=0)
DIALOGUE = {"id": "d1", "card_id": "c1", "variant": "bangla", "source": "synthetic", "turns": [
    {"speaker": "HW", "text": "hello"}, {"speaker": "CG", "text": "c yes", "t": 3.0},
    {"speaker": "HW", "text": "d?"}, {"speaker": "CG", "text": "d yes", "t": 9.5}]}
GOLD = {1: {"c": "present", "q": 5}, 3: {"d": "present"}}  # q known: otherwise P(GO_NOW) = 0.5 -> GO_NOW


def pipeline(make_reader, **kw):
    return Pipeline("p", make_reader, ENGINE, REG, PARAMS, **kw)


class Replay(unittest.TestCase):
    def test_one_record_per_caregiver_turn(self):
        trace = replay(DIALOGUE, pipeline(lambda d, c: OracleExtractor(REG, GOLD), window=2))
        recs = trace["records"]
        self.assertEqual([(r["turn"], r["t"]) for r in recs], [(1, 3.0), (3, 9.5)])
        self.assertEqual(recs[0]["decision"]["urgency"], "FACILITY_24H")
        self.assertEqual(recs[1]["decision"]["urgency"], "GO_NOW")         # danger sign d
        self.assertEqual(recs[1]["findings"]["c"], "present")              # kept after leaving window
        self.assertEqual(recs[1]["window"], [2, 3])

    def test_model_failure_is_recorded_not_skipped(self):
        class Broken:
            remote = False

            def read(self, turns, fids):
                raise RuntimeError("context limit")
        trace = replay(DIALOGUE, pipeline(lambda d, c: Broken()))
        self.assertEqual([r["error"] for r in trace["records"]], ["RuntimeError: context limit"] * 2)

    def test_remote_system_refuses_real_undeidentified_data(self):
        class Remote:
            remote = True
        system = pipeline(lambda d, c: Remote())
        system.new_call()
        with self.assertRaises(PermissionError):
            replay({**DIALOGUE, "source": "roleplay", "deidentified": False}, system)

    def test_llm_system(self):
        class FakeLLM:
            name = "llm-fake"

            def decide(self, turns):
                p = {"GO_NOW": 0.2, "FACILITY_24H": 0.3, "HOME_CARE_CALLBACK": 0.5}
                return Decision(0.1, False, p, "HOME_CARE_CALLBACK"), len(turns) > 2, {"latency_ms": 5}
        trace = replay(DIALOGUE, LLMSystem(FakeLLM()))
        self.assertEqual([r["escalate"] for r in trace["records"]], [[], ["llm requested escalation"]])


class Interactive(unittest.TestCase):
    class Caregiver:
        def opening(self):
            return [{"speaker": "HW", "text": "hi"}, {"speaker": "CG", "text": "fever"}], {}

        def ask(self, fid):
            return [{"speaker": "HW", "text": f"{fid}?"}, {"speaker": "CG", "text": "..."}], {}

    def test_asks_until_the_stopping_rule(self):
        card = {"id": "c1", "age_months": 12, "true_findings": {"a": "absent", "c": "absent", "d": "absent"}}
        system = pipeline(lambda d, c: CardOracle(REG, c), selector=Selector(ENGINE, REG, PARAMS))
        trace = interactive(card, "bangla", system, self.Caregiver(), max_questions=10)
        self.assertEqual(trace["stopped_by"], "stopping_rule")
        self.assertEqual(len(set(trace["asked"])), trace["questions_asked"])  # never re-asks
        self.assertIn("d", trace["asked"])                                  # danger sign always asked
        self.assertEqual(trace["records"][-1]["decision"]["urgency"], "HOME_CARE_CALLBACK")

    def test_max_questions(self):
        card = {"id": "c1", "age_months": 12, "true_findings": {}}
        system = pipeline(lambda d, c: CardOracle(REG, c),
                          selector=Selector(ENGINE, REG, PARAMS, strategy="fixed", stop="none"))
        trace = interactive(card, "bangla", system, self.Caregiver(), max_questions=2)
        self.assertEqual((trace["asked"], trace["stopped_by"]), (["e", "a"], "max_questions"))


class TemperatureScaling(unittest.TestCase):
    def test_softens_and_sharpens(self):
        p = reading(0.8, 0.15)
        self.assertLess(max(recalibrate(p, 2.0).values()), 0.8)
        self.assertGreater(max(recalibrate(p, 0.5).values()), 0.8)
        self.assertAlmostEqual(recalibrate(p, 1.0)["present"], 0.8)


if __name__ == "__main__":
    unittest.main()
