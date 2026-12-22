"""Adapters with fake backends (no network): parsing, caching, invariant 4 at the adapter boundary."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from triage import cache
from triage.adapters import (CardOracle, ChecklistExtractor, LLMTriage, ModelExtractor, OracleExtractor,
                             Questions)
from triage.config import CONFIG_DIR, ConfigError, load_registry
from triage.numbers import parse

PROMPTS = yaml.safe_load((CONFIG_DIR / "prompts.yaml").read_text(encoding="utf-8"))
REG = load_registry()
TURNS = [{"i": 0, "speaker": "HW", "text": "আসসালামু আলাইকুম, কী সমস্যা?"},
         {"i": 1, "speaker": "CG", "text": "আমার দেড় বছরের বাচ্চার তিন দিন ধরে জ্বর, গায়ে লাল দানা।"}]


class FakeBackend:
    """Answers in the Jev/Laya wire format; records every request it receives."""
    name, remote, version = "fake", False, "fake-1"

    def __init__(self, extra=None):
        self.requests, self.extra = [], extra or {}

    def __call__(self, request):
        self.requests.append(request)
        answers = {}
        for qid, q in request["questions"].items():
            if q["type"] == "noul":
                answers[qid] = {"type": "noul", "noul": 0.7}
            elif "present" in q["criteria"]:
                answers[qid] = {"type": "choice", "choice": "present",
                                "probabilities": {"present": 0.6, "absent": 0.2, "not_discussed": 0.2001}}
            else:  # quantity: pick the phrase that parses in the finding's unit, if any
                answers[qid] = {"type": "choice", "choice": "A", "probabilities": {}}
        answers.update(self.extra)
        return {"model": "fake-1", "answers": answers, "usage": {"input_tokens": 10, "output_tokens": 0}}, {
            "model": "fake", "model_version": "fake-1", "input_tokens": 10, "output_tokens": 0,
            "cost_usd": 0.0, "context_truncated": False}


class TempCache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, value in (("CACHE_DIR", Path(tmp.name) / "cache"), ("LOG_PATH", Path(tmp.name) / "calls.jsonl")):
            patcher = mock.patch.object(cache, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.log = Path(tmp.name) / "calls.jsonl"


class ModelExtractorTests(TempCache):
    def test_readings_are_validated_distributions(self):
        readings, records = ModelExtractor(FakeBackend(), REG, PROMPTS["extraction"]).read(TURNS, ["rash", "fever", "age"])
        self.assertAlmostEqual(sum(readings["rash"].values()), 1.0)  # rounded answer renormalized
        self.assertEqual(readings["age"], {"span": "দেড় বছরের"})     # phrase found by code, chosen by model
        self.assertEqual(parse(readings["age"]["span"], "months"), 18)
        self.assertEqual(len(records), 1)

    def test_cache_replays_and_logs(self):
        backend = FakeBackend()
        ex = ModelExtractor(backend, REG, PROMPTS["extraction"])
        first = ex.read(TURNS, ["rash"])[1][0]
        second = ex.read(TURNS, ["rash"])[1][0]
        self.assertEqual(len(backend.requests), 1)
        self.assertEqual((first["cache_hit"], second["cache_hit"]), (False, True))
        logged = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(logged), 2)
        for field in ("model_version", "input_hash", "input_tokens", "raw_output", "latency_ms", "cost_usd", "timestamp"):
            self.assertIn(field, logged[0])

    def test_offline_miss_does_not_call(self):
        backend = FakeBackend()
        with self.assertRaises(cache.CacheMiss):
            ModelExtractor(backend, REG, PROMPTS["extraction"], offline=True).read(TURNS, ["rash"])
        self.assertEqual(backend.requests, [])

    def test_question_groups(self):
        backend = FakeBackend()
        ModelExtractor(backend, REG, PROMPTS["extraction"], group_size=2).read(TURNS, ["rash", "fever", "cough"])
        self.assertEqual([len(r["questions"]) for r in backend.requests], [2, 1])

    def test_backend_cannot_smuggle_a_decision(self):  # invariant 4 at the adapter boundary
        extra = {"diagnosis": {"type": "choice", "choice": "measles", "probabilities": {"measles": 1.0}}}
        with self.assertRaises((ValueError, KeyError)):
            ModelExtractor(FakeBackend(extra), REG, PROMPTS["extraction"]).read(TURNS, ["rash"])

    def test_noul_ablation_cannot_say_not_discussed(self):
        readings, _ = ModelExtractor(FakeBackend(), REG, PROMPTS["extraction"], qtype="noul").read(TURNS, ["rash"])
        self.assertEqual(readings["rash"]["not_discussed"], 0.0)

    def test_no_number_phrase_means_no_question(self):
        backend = FakeBackend()
        turns = [{"i": 0, "speaker": "CG", "text": "জ্বর আছে"}]
        readings, _ = ModelExtractor(backend, REG, PROMPTS["extraction"]).read(turns, ["fever_days"])
        self.assertEqual(readings["fever_days"], {"span": None})
        self.assertEqual(backend.requests, [])

    def test_no_to_the_vaccine_question_is_zero_doses(self):
        # demo call dnmgR7rsn_M_03: the only number said is the age, the vaccine answers are a bare "no"
        backend = FakeBackend()
        turns = [{"i": 0, "speaker": "CG", "text": "সাত মাস"},
                 {"i": 1, "speaker": "HW", "text": "হামের ভ্যাকসিন সেটা কি দেওয়া হয়েছিল?"}, {"i": 2, "speaker": "CG", "text": "জি না"}]
        readings, _ = ModelExtractor(backend, REG, PROMPTS["extraction"]).read(turns, ["mr_vaccine_doses"])
        self.assertEqual(readings["mr_vaccine_doses"], {"span": "জি না"})
        self.assertEqual(parse("জি না", "doses"), 0)
        self.assertEqual(backend.requests, [])

    def test_examples_ablation(self):
        reg = {**REG, "rash": {**REG["rash"], "synonyms_bn": ["লাল দানা"]}}
        with_ex = Questions(reg, PROMPTS["extraction"], examples=True).finding("rash")
        without = Questions(reg, PROMPTS["extraction"], examples=False).finding("rash")
        self.assertIn("লাল দানা", with_ex["criteria"]["present"])
        self.assertNotIn("লাল দানা", json.dumps(without, ensure_ascii=False))


class JevRoutes(unittest.TestCase):
    """Wire format per docs, with urlopen mocked: no network, no real key."""

    def call(self, via, served, key_env):
        from triage.adapters import Jev
        seen = {}

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps({"model": served, "provider": "TypeSafe", "id": "gen-1", "answers": {},
                                   "usage": {"input_tokens": 100, "output_tokens": 5, "cost": 0.0000042}}).encode()

        def urlopen(req, timeout):
            seen.update(url=req.full_url, auth=req.get_header("Authorization"), body=json.loads(req.data))
            return Resp()
        with mock.patch.dict("os.environ", {key_env: "test-key"}), \
                mock.patch("triage.adapters.urllib.request.urlopen", urlopen):
            raw, meta = Jev(via=via)({"state": ["CG: x"], "questions": {}})
        return seen, meta

    def test_openrouter_route(self):
        seen, meta = self.call("openrouter", "typesafe/jev-1.13-20260917", "OPENROUTER_API_KEY")
        self.assertEqual(seen["url"], "https://openrouter.ai/api/v1/systemone")
        self.assertEqual(seen["auth"], "Bearer test-key")
        self.assertEqual(seen["body"]["model"], "typesafe/jev-1.13")
        self.assertEqual(seen["body"]["provider"], {"only": ["typesafe"], "allow_fallbacks": False})
        self.assertEqual((meta["model_version"], meta["cost_usd"]), ("typesafe/jev-1.13-20260917", 0.0000042))

    def test_direct_route_and_pinning(self):
        seen, _ = self.call("typesafe", "jev-1.13.0", "TYPESAFE_API_KEY")
        self.assertEqual((seen["url"], seen["body"]["model"]), ("https://api.typesafe.ai/v1/systemone", "jev-1.13.0"))
        self.assertNotIn("provider", seen["body"])
        with self.assertRaisesRegex(RuntimeError, "pinned"):
            self.call("openrouter", "typesafe/jev-1.14-20261201", "OPENROUTER_API_KEY")

    def test_key_never_reaches_the_cache_request(self):
        from triage.adapters import Jev
        self.assertNotIn("key", json.dumps(Jev(via="openrouter").version))


class Oracles(unittest.TestCase):
    def test_window_gold_latest_statement_wins(self):
        gold = {1: {"rash": "present", "fever_days": 3}, 3: {"rash": "absent"}}
        turns = [{"i": i, "speaker": "CG", "text": ""} for i in range(4)]
        r, _ = OracleExtractor(REG, gold).read(turns, ["rash", "fever_days", "cough"])
        self.assertEqual(r["rash"]["absent"], 1.0)
        self.assertEqual(r["cough"]["not_discussed"], 1.0)
        self.assertEqual(parse(r["fever_days"]["span"], "days"), 3)
        r, _ = OracleExtractor(REG, gold).read(turns[:2], ["rash"])  # correction not yet in window
        self.assertEqual(r["rash"]["present"], 1.0)

    def test_card_oracle_reveals_only_asked(self):
        card = {"age_months": 18, "true_findings": {"rash": "present", "cough": "absent"}}
        o = CardOracle(REG, card)
        turns = [{"i": 0, "speaker": "CG", "text": ""}]
        self.assertEqual(o.read(turns, ["rash"])[0]["rash"]["not_discussed"], 1.0)
        o.reveal("rash")
        o.reveal("age")
        r, _ = o.read(turns, ["rash", "cough", "age"])
        self.assertEqual((r["rash"]["present"], r["cough"]["not_discussed"]), (1.0, 1.0))
        self.assertEqual(parse(r["age"]["span"], "months"), 18)


class Checklist(unittest.TestCase):
    def test_needs_clinician_synonyms(self):
        with self.assertRaises(ConfigError):
            ChecklistExtractor(REG, negation_cues=["নেই"])

    def test_keyword_matching_with_negation(self):
        reg = {fid: dict(f, synonyms_bn=["জ্বর"] if fid == "fever" else ["কাশি"] if fid == "cough" else ["x-none"])
               for fid, f in REG.items()}
        turns = [{"i": 0, "speaker": "CG", "text": "তিন দিন জ্বর, কাশি নেই"},
                 {"i": 1, "speaker": "HW", "text": "জ্বর নেই?"}]
        r, _ = ChecklistExtractor(reg, negation_cues=["নেই"]).read(turns, ["fever", "cough", "rash", "fever_days"])
        self.assertEqual((r["fever"]["present"], r["cough"]["absent"], r["rash"]["not_discussed"]), (1.0, 1.0, 1.0))
        self.assertEqual(parse(r["fever_days"]["span"], "days"), 3)


class LLMBaseline(unittest.TestCase):
    def test_output_becomes_validated_decision(self):
        out = {"isolate": True, "p_isolate": 0.8, "urgency": "GO_NOW", "escalate": False,
               "p_urgency": {"GO_NOW": 0.5, "FACILITY_24H": 0.3, "HOME_CARE_CALLBACK": 0.3}}
        with mock.patch("triage.adapters.complete_json", return_value=(out, {"cost_usd": 0})):
            d, esc, _ = LLMTriage("anthropic", "claude-opus-5", PROMPTS["llm_baseline"]).decide(TURNS)
        self.assertEqual((d.isolate, d.urgency, esc), (True, "GO_NOW", False))
        self.assertAlmostEqual(sum(d.p_urgency.values()), 1.0)


if __name__ == "__main__":
    unittest.main()
