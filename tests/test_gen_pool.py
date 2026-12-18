import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from triage.config import load_registry
from unittest import mock

from triage import gen_pool
from triage.gen_pool import CostCap, DailyLimit, check, judge_run, prompt, sample_specs


class GenPoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = load_registry()

    def test_specs_deterministic_and_balanced(self):
        a, b = sample_specs(240, 7, self.reg), sample_specs(240, 7, self.reg)
        self.assertEqual(a, b)
        cells = Counter((f, s) for sp in a for f, s in sp["stated"].items())
        self.assertEqual(len(cells), 46)  # every stated (finding, state) cell is used
        self.assertLessEqual(max(cells.values()) - min(cells.values()), 2)
        self.assertEqual(len(Counter(sp["pattern"] for sp in a)), 6)
        for sp in a:
            if sp["distractor"]:
                self.assertNotIn(sp["distractor"], sp["stated"])
                self.assertNotIn(sp["distractor"] + " (", prompt(sp, self.reg).split("Do NOT")[1])

    def _spec(self):
        sp = sample_specs(1, 0, self.reg)[0]
        sp.update(variety="standard colloquial Bangla", pattern="plain", correction=None, quantities={},
                  stated={"fever": "present", "cough": "absent"})
        return sp

    def test_round4_traps_are_never_present(self):
        for sp in sample_specs(200, 4, self.reg, gen_pool.PATTERNS_V4):
            self.assertEqual(len(sp["traps"]), 2)
            text = prompt(sp, self.reg)
            for f in sp["traps"]:
                self.assertEqual(sp["stated"].get(f), "absent" if sp["pattern"] == "hn_negation" else None)
                self.assertNotIn(f + " (", text.split("Do NOT mention")[1])

    def test_denial_twin(self):
        src = {"id": "a", "split": "train", "labels": {"fever": "present", "cough": "present"},
               "statements": {"fever": [[1, "present"]], "cough": [[3, "present"]]},
               "turns": [{"speaker": "HW", "text": "কী সমস্যা?"}, {"speaker": "CG", "text": "বাচ্চার কাশি"},
                         {"speaker": "HW", "text": "আর কিছু?"}, {"speaker": "CG", "text": "অনেক জ্বর"}],
               "gen": {"spec": {**self._spec(), "hedge": "cough"}}}
        sp, = gen_pool.twin_specs([src, {**src, "id": "b", "split": "dev"}], 0, self.reg)  # no twin of a dev call
        self.assertEqual((sp["twin_of"], sp["denied"], sp["stated"]), ("a", "fever", {"fever": "absent", "cough": "present"}))
        turns = src["turns"][:2] + [{"speaker": "HW", "text": "জ্বর আছে?"}, {"speaker": "CG", "text": "না, জ্বর নেই"}]
        ev = [{"finding": "cough", "turn": 1, "state": "present"}, {"finding": "fever", "turn": 3, "state": "absent"}]
        call, why = check(sp, {"turns": turns, "evidence": ev}, self.reg)
        self.assertIsNone(why)
        self.assertEqual(call["labels"], sp["stated"])
        other = [{**t, "text": t["text"] + " আচ্ছা"} for t in turns]
        self.assertEqual(check(sp, {"turns": other, "evidence": ev}, self.reg)[1], "twin changed too much")

    def test_check_accepts_and_rejects(self):
        sp = self._spec()
        turns = [{"speaker": "HW", "text": "কী সমস্যা?"}, {"speaker": "CG", "text": "বাচ্চার জ্বর"},
                 {"speaker": "HW", "text": "আর কিছু?"}, {"speaker": "CG", "text": "কাশি নাই"}]
        good = {"turns": turns, "evidence": [{"finding": "fever", "turn": 1, "state": "present"},
                                             {"finding": "cough", "turn": 3, "state": "absent"}]}
        call, why = check(sp, good, self.reg)
        self.assertIsNone(why)
        self.assertEqual(call["statements"], {"fever": [[1, "present"]], "cough": [[3, "absent"]]})
        wrong = {"turns": turns, "evidence": [{"finding": "fever", "turn": 1, "state": "absent"},
                                              {"finding": "cough", "turn": 3, "state": "absent"}]}
        self.assertIn("final state", check(sp, wrong, self.reg)[1])
        extra = {"turns": turns, "evidence": good["evidence"] + [{"finding": "rash", "turn": 3, "state": "absent"}]}
        self.assertIn("unlisted", check(sp, extra, self.reg)[1])
        question = {"turns": turns, "evidence": [{"finding": "fever", "turn": 0, "state": "present"},
                                                 {"finding": "cough", "turn": 3, "state": "absent"}]}
        self.assertEqual(check(sp, question, self.reg)[0]["statements"]["fever"], [[1, "present"]])  # moved to answer
        outside = {"turns": turns, "evidence": [{"finding": "fever", "turn": 9, "state": "present"},
                                                {"finding": "cough", "turn": 3, "state": "absent"}]}
        self.assertIn("bad evidence turn", check(sp, outside, self.reg)[1])
        latin = {"turns": [{"speaker": t["speaker"], "text": "bacchar jor ache"} for t in turns],
                 "evidence": good["evidence"]}
        self.assertIn("script", check(sp, latin, self.reg)[1])

    def test_cost_cap_holds_across_restarts(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cost.json"
            cap = CostCap(path, 1.0, (0.4, 1.6))
            self.assertTrue(cap.reserve(0.6))
            self.assertFalse(cap.reserve(0.6))  # in-flight reservation counts
            cap.settle(0.6, 0.5)
            self.assertFalse(CostCap(path, 1.0, (0.4, 1.6)).reserve(0.6))  # spend persisted
            self.assertTrue(CostCap(path, 1.0, (0.4, 1.6)).reserve(0.4))

    def test_judge_keeps_agreeing_calls_and_switches_on_daily_limit(self):
        good = {"id": "a", "turns": [{"speaker": "CG", "text": "জ্বর আছে"}], "labels": {"fever": "present"}}
        bad = {"id": "b", "turns": [{"speaker": "CG", "text": "জ্বর আছে, কাশিও"}], "labels": {"fever": "present"}}
        calls = {"জ্বর আছে\n": good, "কাশিও": bad}
        seen = []

        def fake(req):
            seen.append(req["judge"])
            if req["judge"] == "j1":
                raise DailyLimit("limit: 20 requests per day")
            out = {"fever": "present", **({"cough": "present"} if "কাশিও" in req["prompt"] else {})}
            return json.dumps(out), {"model": "j2", "model_version": "j2", "input_tokens": 1, "output_tokens": 1}

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(gen_pool, "cached_call", lambda b, req, fn: {"raw_output": fn(req)[0], "cache_hit": True}), \
                mock.patch.dict(gen_pool.JUDGE_PRICES, {"j1": (0, 0), "j2": (0, 0)}), \
                mock.patch.object(gen_pool, "ROOT", Path(d)):
            src = Path(d) / "calls.jsonl"
            src.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in (good, bad)), encoding="utf-8")
            state = judge_run(src, Path(d) / "judged.jsonl", judges=("j1", "j2"), workers=1, chat=fake, log=lambda *a: None)
            kept = [json.loads(l) for l in (Path(d) / "judged.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([c["id"] for c in kept], ["a"])
        self.assertEqual(kept[0]["judge"], "j2")
        self.assertEqual((state["kept"], state["dropped"]), (1, 1))
        self.assertIn("j1", seen)


if __name__ == "__main__":
    unittest.main()
