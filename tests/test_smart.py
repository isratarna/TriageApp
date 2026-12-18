"""Smart reader with fake backends (no network, no model): gating, focus, rotation averaging,
fusion, quantities, caching, and the bench harness end to end with the lexical reader."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from triage import bangla, bench, cache
from triage.config import CONFIG_DIR, load_registry
from triage.safety import STATES
from triage.smart import KEYS, SmartExtractor, pool, rotations

PROMPTS = yaml.safe_load((CONFIG_DIR / "prompts.yaml").read_text(encoding="utf-8"))["extraction"]
REG = load_registry()


class PositionBiased:
    """A reader that always prefers the FIRST option it is shown (pure position bias), plus a
    fixed preference for option key A when asked plainly. Records requests."""
    name, remote, version = "fake", False, "fake-1"

    def __init__(self):
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        answers = {}
        for qid, q in request["questions"].items():
            keys = list(q["criteria"])
            if "@" in qid:
                probs = {k: (0.7 if i == 0 else 0.15) for i, k in enumerate(keys)}
            else:  # quantity: choose the first phrase
                probs = {k: (1.0 if i == 0 else 0.0) for i, k in enumerate(keys)}
            answers[qid] = {"type": "choice", "choice": max(probs, key=probs.get), "probabilities": probs}
        return {"model": "fake-1", "answers": answers, "usage": {"input_tokens": 5, "output_tokens": 0}}, {
            "model": "fake", "model_version": "fake-1", "input_tokens": 5, "output_tokens": 0, "cost_usd": 0.0,
            "context_truncated": False}


class TempCache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        for name, value in (("CACHE_DIR", self.tmp / "cache"), ("LOG_PATH", self.tmp / "calls.jsonl")):
            patcher = mock.patch.object(cache, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)


TURNS = [{"i": 0, "speaker": "HW", "text": "বাচ্চার কী হয়েছে?"},
         {"i": 1, "speaker": "CG", "text": "তিন দিন ধরে জ্বর, কিন্তু কাশি নেই।"},
         {"i": 2, "speaker": "HW", "text": "খিঁচুনি হয়েছে?"},
         {"i": 3, "speaker": "CG", "text": "এরকম কিছু হয়নি আপা।"}]


class Lexical(TempCache):
    def test_lexical_reader_needs_no_model(self):
        readings, records = SmartExtractor(None, REG, PROMPTS).read(TURNS, list(REG))
        top = {f: max(p, key=p.get) for f, p in readings.items() if "present" in p}
        self.assertEqual((top["fever"], top["cough"], top["rash"]), ("present", "absent", "not_discussed"))
        self.assertEqual(readings["fever_days"], {"span": "তিন দিন"})
        self.assertEqual(records[0]["model_calls"], 0)
        self.assertIn("fever", records[0]["evidence"])


class WithBackend(TempCache):
    def test_gating_focus_and_rotation(self):
        backend = PositionBiased()
        reader = SmartExtractor(backend, REG, PROMPTS, weight=1.0)
        readings, records = reader.read(TURNS, list(REG))
        self.assertEqual(len(backend.requests), 1)  # one request for everything
        asked = {q.split("@")[0] for q in backend.requests[0]["questions"] if "@" in q}
        # evidence (fever, cough) + asked by the health worker (convulsions); nothing else
        self.assertEqual(asked, {"fever", "cough", "convulsions"})
        self.assertEqual(readings["rash"]["not_discussed"], max(readings["rash"].values()))
        # pure position bias averages out over the rotations: a flat reading
        for s in STATES:
            self.assertAlmostEqual(readings["fever"][s], 1 / 3, places=6)
        # the focused state holds the evidence turns and the questions before them
        self.assertEqual(backend.requests[0]["state"][0], "HW: বাচ্চার কী হয়েছে?")
        self.assertTrue(all(set(q["criteria"]) == set(KEYS) for k, q in backend.requests[0]["questions"].items()
                            if "@" in k))
        self.assertEqual(records[0]["asked"], ["fever", "cough", "convulsions"])

    def test_no_rotation_shows_the_bias(self):
        reader = SmartExtractor(PositionBiased(), REG, PROMPTS, weight=1.0, rotate=False)
        readings, _ = reader.read(TURNS, ["fever"])
        self.assertAlmostEqual(readings["fever"]["present"], 0.7)  # option A (present) is shown first

    def test_fusion_and_cache(self):
        backend = PositionBiased()
        reader = SmartExtractor(backend, REG, PROMPTS, weight=0.5)
        r1, rec1 = reader.read(TURNS, ["cough"])
        r2, rec2 = reader.read(TURNS, ["cough"])
        self.assertEqual(len(backend.requests), 1)  # second read replayed from the cache
        self.assertTrue(rec2[0]["cache_hit"])
        lex = bangla.lexical_reading(bangla.evidence(TURNS, ["cough"])["cough"])
        expected = pool({s: 1 / 3 for s in STATES}, lex, 0.5)
        for s in STATES:
            self.assertAlmostEqual(r1["cough"][s], expected[s], places=6)
        self.assertEqual(max(r1["cough"], key=r1["cough"].get), "absent")

    def test_quantity_with_one_fitting_phrase_skips_the_model(self):
        backend = PositionBiased()
        readings, _ = SmartExtractor(backend, REG, PROMPTS).read(TURNS, ["fever_days"])
        self.assertEqual(readings["fever_days"], {"span": "তিন দিন"})
        self.assertEqual(backend.requests, [])

    def test_pool_and_rotations(self):
        self.assertEqual(rotations(3), [[0, 1, 2], [1, 2, 0], [2, 0, 1]])
        p = {"present": 0.8, "absent": 0.1, "not_discussed": 0.1}
        q = {"present": 0.1, "absent": 0.8, "not_discussed": 0.1}
        for s in STATES:
            self.assertAlmostEqual(pool(p, q, 1.0)[s], p[s])
        self.assertAlmostEqual(sum(pool(p, q, 0.3).values()), 1.0)


class Bench(TempCache):
    def test_noise_is_seeded_and_drops_punctuation(self):
        import random
        a = bench.asr_noise("জ্বর আছে, কাশি নেই।", 0.5, random.Random(1))
        b = bench.asr_noise("জ্বর আছে, কাশি নেই।", 0.5, random.Random(1))
        self.assertEqual(a, b)
        self.assertNotIn("।", a)
        self.assertNotIn(",", a)

    def test_cases_load_and_reference_registered_findings(self):
        for which in ("probe", "probe-v1", "scripts"):
            cases = bench.load_cases(which, REG)
            self.assertTrue(cases, which)
            self.assertTrue(all(c["turns"][-1]["speaker"] == "CG" for c in cases))

    def test_run_writes_report(self):
        out, manifest, metrics = bench.run(["lexical"], "probe", ("clean", "asr-0.2"), name="t", B=20,
                                           out_root=self.tmp / "bench")
        self.assertEqual(set(metrics), {"lexical|clean", "lexical|asr-0.2"})
        m = metrics["lexical|clean"]
        self.assertGreater(m["n"], 0)
        self.assertEqual(m["engineering"]["new_calls"], 0)
        for f in ("report.md", "table.tex", "rows.jsonl", "manifest.json", "metrics.json"):
            self.assertTrue((out / f).exists(), f)
        self.assertIn("not a study result", (out / "report.md").read_text(encoding="utf-8"))
        row = json.loads((out / "rows.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(len(row["p"]), 3)

    def test_budget_stops_remote_readers(self):
        b = bench.Budget(PositionBiased(), max_calls=1, max_cost=1.0)
        b({"questions": {}, "state": []})
        with self.assertRaises(bench.BudgetExceeded):
            b({"questions": {}, "state": []})

    def test_reader_specs(self):
        self.assertEqual(bench.parse_reader("laya-smart:w=0.5,rotate=0"), ("laya-smart", {"w": 0.5, "rotate": False}))


class ConfigHygiene(unittest.TestCase):
    def test_no_yaml_booleans_in_word_lists(self):  # YAML 1.1 reads bare yes/no as booleans
        data = yaml.safe_load((CONFIG_DIR / "bangla.yaml").read_text(encoding="utf-8"))

        flags = ("ambiguous", "alone", "only_last", "after_number", "before_number")  # asr_variants switches

        def walk(x, where):
            if isinstance(x, bool) and where.rsplit("/", 1)[-1] not in flags:
                self.fail(f"boolean at {where}: quote it")
            for k, v in (x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, list) else []):
                walk(v, f"{where}/{k}")
        walk(data, "bangla.yaml")


class AsrRepair(unittest.TestCase):
    """configs/bangla.yaml asr_variants: speech-recognition spellings -> lexicon words, with guards."""

    def test_repairs_and_guards(self):
        from triage import bangla
        from triage.numbers import phrases
        fix = lambda x: bangla.repair(x)[0]  # noqa: E731
        self.assertEqual(fix("ওর বয় সাদ বছোর।"), "ওর বয়স সাত বছর।")              # chained guards
        self.assertEqual(phrases(fix("বয়স ছায় মাশ"))[0][1:], (6, "months"))      # the PI's example
        self.assertEqual(fix("বয়স ছয় মার্চ"), "বয়স ছয় মাস")                      # after a number
        self.assertEqual(fix("৫ মার্চ থেকে জ্বর"), "৫ মার্চ থেকে জ্বর")              # a date stays a date
        self.assertEqual(fix("জোর করে খাওয়াই"), "জোর করে খাওয়াই")                # force, not fever
        self.assertEqual(fix("খুব জোরে জোরে শ্বাস"), "খুব জোরে জোরে শ্বাস")          # loudly
        self.assertEqual(fix("কোনো কস্টো নিই"), "কোনো কষ্ট নেই")                    # clause-final negation
        self.assertEqual(fix("নিই কিছু"), "নিই কিছু")                              # not clause-final

    def test_ambiguous_rewrite_lowers_the_evidence_kind(self):
        from triage import bangla
        turns, log = bangla.repair_turns([{"speaker": "CG", "text": "তিন দিন ধরে জোর"}])
        self.assertEqual([x["id"] for x in log], ["jwor"])
        ev = bangla.evidence(turns, ["fever"])["fever"]
        self.assertEqual((ev[0].polarity, ev[0].kind), ("present", "asr_variant"))
        clean = bangla.evidence([{"speaker": "CG", "text": "তিন দিন ধরে জ্বর"}], ["fever"])["fever"]
        self.assertEqual(clean[0].kind, "direct")


class RecogniserFolder(unittest.TestCase):
    def test_local_asr_reads_the_chosen_folder_and_its_speakers(self):
        import json
        import os
        import tempfile
        from pathlib import Path
        from unittest import mock
        from triage.bench import apply_condition
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"TRIAGE_ASR_DIR": d}):
            Path(d, "c1.json").write_text(json.dumps({"segments": [["0:00:01", "a"], ["0:00:02", " "], ["0:00:03", "b", "HW"]]}))
            turns = apply_condition({"id": "c1", "turns": []}, "local-asr", 0)["turns"]
            self.assertEqual(turns, [{"speaker": "CG", "text": "a"}, {"speaker": "HW", "text": "b"}])
            with self.assertRaises(FileNotFoundError):  # never the default recogniser's text instead
                apply_condition({"id": "c2", "turns": []}, "local-asr", 0)


if __name__ == "__main__":
    unittest.main()
