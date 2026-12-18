"""End-to-end: experiment runner -> traces -> metrics -> report, on a temporary synthetic study
(tests/fixtures.py: NOT clinical content). Also the dev/final gates of protocol rules 6 and M8."""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from fixtures import PARAMS, REG, RULES
from triage import cache, data, experiment
from triage.config import CONFIG_DIR

SRC = {"source": {"guideline": "synthetic test fixture"}, "status": "PENDING_CLINICIAN_REVIEW"}
CARDS = {  # c1: danger sign d -> GO_NOW; c2: nothing -> home; c3: a + rash -> isolate
    "c1": ({"d": "present", "a": "absent", "c": "absent"}, "GO_NOW", False),
    "c2": ({"a": "absent", "c": "absent", "d": "absent"}, "HOME_CARE_CALLBACK", False),
    "c3": ({"a": "present", "rash": "present", "c": "absent", "d": "absent"}, "HOME_CARE_CALLBACK", True),
}


def build_study(root):
    cfg = root / "configs"
    cfg.mkdir(parents=True)
    findings = [{"id": fid, "en": f"finding {fid}", "bn": "TODO", "synonyms_bn": "TODO",
                 "answer_type": f["answer_type"], **({"unit": f["unit"]} if "unit" in f else {}),
                 "decision_relevance": "TODO", "safety_class": f["safety_class"], **SRC} for fid, f in REG.items()]
    (cfg / "findings.yaml").write_text(yaml.safe_dump({"version": "t", "findings": findings}), encoding="utf-8")
    rules = {k: [{**r, **SRC} for r in v] for k, v in RULES.items()}
    rules["parameters"] = [{"id": k, "value": v, **SRC} for k, v in PARAMS.items()]
    (cfg / "rules.yaml").write_text(yaml.safe_dump(rules), encoding="utf-8")
    analysis = {"bootstrap_replicates": 50, "seed": 1, "mc_samples": 500, "escalation_rates": [0.0, 0.5],
                "split_fractions": {"dev": 1.0}, "age_bands_months": [0, 12, 60],
                "expected_under_triage_rate": 0.05, "under_triage_ci_half_width": 0.05,
                "icc_within_card": 0.2, "dialogues_per_card": 2}
    (cfg / "analysis.yaml").write_text(yaml.safe_dump(
        {"parameters": [{"id": k, "value": v, **SRC} for k, v in analysis.items()]}), encoding="utf-8")
    for f in ("prompts.yaml", "lexicon.yaml", "rule_cases.yaml", "bangla.yaml"):
        shutil.copy(CONFIG_DIR / f, cfg / f)
    for cid, (truth, urgency, isolate) in CARDS.items():
        data.write_json(data.CARDS / f"{cid}.json", {
            "id": cid, "age_months": 24, "sex": "female", "day_of_illness": 2, "true_findings": truth,
            "true_isolate": isolate, "true_urgency": urgency, "diagnosis_category": "other",
            "difficulty_tags": ["vague_wording"], "author": "fixture", "review_status": "PENDING_CLINICIAN_REVIEW"})
        for variant in ("bangla", "banglish"):
            did = f"{cid}__{variant}__s0"
            turns = [{"speaker": "HW", "text": "?"}] + [{"speaker": "CG", "text": f"about {f}"} for f in truth]
            data.write_json(data.DIALOGUES / f"{did}.json", {
                "id": did, "card_id": cid, "variant": variant, "source": "synthetic", "turns": turns,
                "generator": {"note": "fixture"}})
            data.write_json(data.GOLD / f"{did}.json", {"dialogue_id": did, "turn_labels": {
                str(i + 1): {f: v} for i, (f, v) in enumerate(truth.items())}})
    data.save_splits({cid: "dev" for cid in CARDS}, {"dev": 1.0}, 0)
    exp = {"name": "e2e", "mode": "dev", "splits": ["dev"], "window": 2, "reference": "oracle",
           "systems": [{"name": "oracle", "kind": "pipeline", "reader": "oracle"},
                       {"name": "llm-home", "kind": "llm", "provider": "anthropic", "model": "m"}]}
    path = root / "e2e.yaml"
    path.write_text(yaml.safe_dump(exp), encoding="utf-8")
    return path, exp


LLM_ALWAYS_HOME = ({"isolate": False, "p_isolate": 0.1, "urgency": "HOME_CARE_CALLBACK", "escalate": False,
                    "p_urgency": {"GO_NOW": 0.1, "FACILITY_24H": 0.2, "HOME_CARE_CALLBACK": 0.7}},
                   {"input_hash": "llm", "latency_ms": 900.0, "cost_usd": 0.01, "cache_hit": False,
                    "model_version": "m-1", "context_truncated": False})


class EndToEnd(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        patches = [(experiment, "CONFIG_DIR", root / "configs"), (experiment, "RUNS", root / "runs"),
                   (experiment, "PREREG", root / "prereg.md"), (cache, "CACHE_DIR", root / "cache"),
                   (cache, "LOG_PATH", root / "calls.jsonl")]
        patches += [(data, k, v) for k, v in {
            "ROOT": root, "DATA": root / "data", "CARDS": root / "data/cards", "DIALOGUES": root / "data/dialogues",
            "GOLD": root / "data/gold", "SPLITS_FILE": root / "data/splits/splits.json",
            "LOCK_FILE": root / "data/splits/test_lock.json"}.items()]
        for obj, name, value in patches:
            p = mock.patch.object(obj, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.exp_path, self.exp = build_study(root)

    def test_run_writes_traces_metrics_and_report(self):
        with mock.patch("triage.adapters.complete_json", return_value=LLM_ALWAYS_HOME):
            report = experiment.run(self.exp_path)
        m = data.read_json(self.root / "runs/e2e/metrics.json")
        self.assertEqual(m["n_traces"], 12)
        self.assertEqual(m["reading"]["oracle"]["overall"]["accuracy"], 1.0)  # gold-window logic is consistent
        dec = m["decisions"]
        self.assertEqual(dec["oracle"]["under_triage"]["estimate"], 0.0)
        self.assertEqual(dec["llm-home"]["under_triage"]["estimate"], 1.0)
        self.assertEqual(dec["oracle"]["isolation_sensitivity"]["estimate"], 1.0)
        comp = m["comparisons"]["vs"]["llm-home @ escalation 0.0"]
        self.assertEqual((comp["n"], comp["mcnemar"]["a_only"], comp["mcnemar"]["b_only"]), (2, 0, 2))
        self.assertIn("p_holm", comp["mcnemar"])
        self.assertEqual(len(list((self.root / "runs/e2e/under_triage").glob("llm-home__*.json"))), 2)
        text = report.read_text(encoding="utf-8")
        self.assertIn("DEVELOPMENT RUN", text)
        self.assertTrue((self.root / "runs/e2e/figures/reliability_oracle.png").exists())
        self.assertTrue((self.root / "runs/e2e/figures/risk_coverage_0.png").exists())
        manifest = data.read_json(self.root / "runs/e2e/manifest.json")
        self.assertEqual(set(manifest["config_sha256"]), set(experiment.CONFIGS))
        self.assertGreater(manifest["pending_config_items"], 0)
        self.assertIn("true_go_now_calls", m["sample_size"])

    def test_dev_runs_cannot_touch_test(self):
        with self.assertRaises(RuntimeError):
            experiment.check_mode({**self.exp, "splits": ["dev", "test"]})

    def test_final_run_gates(self):
        final = {**self.exp, "mode": "final", "splits": ["test"]}
        with self.assertRaisesRegex(RuntimeError, "lock"):
            experiment.check_mode(final)
        data.lock_test()
        (self.root / "prereg.md").write_text("Status: DRAFT", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "REGISTERED"):
            experiment.check_mode(final)
        (self.root / "prereg.md").write_text("Status: REGISTERED", encoding="utf-8")
        self.assertTrue(experiment.check_mode(final))
        with self.assertRaisesRegex(RuntimeError, "exactly the test split"):
            experiment.check_mode({**final, "splits": ["dev"]})

    def test_final_run_needs_approved_configuration(self):
        from triage.config import ConfigError
        with self.assertRaises(ConfigError):
            experiment.Study(final=True)


if __name__ == "__main__":
    unittest.main()
