"""Clinician-approved rule cases (configs/rule_cases.yaml) run through the REAL configs.

Skipped, with the reason shown, until clinicians have approved rules, parameters and cases; it
then fails if any approved rule has no approved case or any case's decision differs.
"""
import unittest

from triage.config import CONFIG_DIR, ConfigError, load_config, load_params, load_registry, load_rules
from triage.engine import Engine
from triage.safety import STATES


class ClinicalRuleCases(unittest.TestCase):
    def setUp(self):
        self.registry = load_registry()
        self.rules = load_rules(self.registry)
        cases, _ = load_config(CONFIG_DIR / "rule_cases.yaml")
        self.cases = [c for c in cases["cases"] if c["status"] == "APPROVED"]
        analysis = load_params(CONFIG_DIR / "analysis.yaml")
        try:
            self.engine = Engine(self.registry, self.rules, load_params(CONFIG_DIR / "rules.yaml"),
                                 analysis["mc_samples"], analysis["seed"])
        except ConfigError as e:
            self.skipTest(f"rules/parameters pending clinician input: {e}")

    def test_every_approved_rule_has_an_approved_case(self):
        covered = {r for c in self.cases for r in c["covers"]}
        approved = [r["id"] for k in ("isolate_rules", "urgency_rules") for r in self.rules[k]
                    if r["status"] == "APPROVED"]
        if not approved:
            self.skipTest("no APPROVED rules yet")
        self.assertEqual([r for r in approved if r not in covered], [], "approved rules without a test case")

    def test_cases(self):
        if not self.cases:
            self.skipTest("no APPROVED rule cases yet (configs/rule_cases.yaml)")
        for case in self.cases:
            with self.subTest(case["id"]):
                findings = {f: {"state": s, "p": {x: float(x == s) for x in STATES}}
                            for f, s in case["findings"].items()}
                d = self.engine.decide(findings, case.get("quantities", {}))
                self.assertEqual({"isolate": d.isolate, "urgency": d.urgency}, case["expect"])


class RuleSources(unittest.TestCase):
    def test_every_rule_has_a_source(self):
        rules = load_rules(load_registry())
        for r in rules["isolate_rules"] + rules["urgency_rules"]:
            with self.subTest(r["id"]):
                self.assertNotEqual(r["status"], "APPROVED", "no clinician reviewed the rules")
                s = r["source"]
                if s == {"none": "no official source found"}:
                    continue
                for field in ("publisher", "document", "edition", "quote"):
                    self.assertTrue(isinstance(s.get(field), str) and s[field].strip(), f"source has no {field}")
                for field in ("printed_page", "pdf_page"):
                    self.assertIsInstance(s.get(field), int, f"source has no {field}")


if __name__ == "__main__":
    unittest.main()
