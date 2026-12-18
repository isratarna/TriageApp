"""Config governance (protocol rule 1) and the case card schema (rule 8)."""
import json
import tempfile
import unittest
from pathlib import Path

import jsonschema
import yaml

from triage.config import APPROVED, PI_APPROVED, CONFIG_DIR, PENDING, ConfigError, load_config, load_registry

ROOT = Path(__file__).resolve().parents[1]
PENDING_FINDING = dict(id="x", en="X", bn="TODO", synonyms_bn="TODO", answer_type="choice3",
                       decision_relevance="TODO", safety_class="TODO",
                       source={"guideline": "TODO", "edition": "TODO", "page": "TODO"}, status=PENDING)
APPROVED_FINDING = dict(PENDING_FINDING, bn="bn-x", synonyms_bn=["syn"], decision_relevance="urgency",
                        safety_class="none", source={"guideline": "g", "edition": "e", "page": 1},
                        status=APPROVED)


class RegistryValidation(unittest.TestCase):
    def load(self, *findings, require_approved=False):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "findings.yaml"
            path.write_text(yaml.safe_dump({"version": "t", "findings": list(findings)}), encoding="utf-8")
            return load_registry(path, require_approved)

    def test_pending_with_todo_loads(self):
        self.assertIn("x", self.load(PENDING_FINDING))

    def test_approved_clean_loads_in_strict_mode(self):
        self.assertIn("x", self.load(APPROVED_FINDING, require_approved=True))
        self.assertIn("x", self.load(dict(APPROVED_FINDING, status=PI_APPROVED), require_approved=True))

    def test_rejected(self):
        cases = {
            "pending in strict mode": [PENDING_FINDING],
            "approved with TODO": [dict(APPROVED_FINDING, bn="TODO")],
            "approved with TODO inside source": [dict(APPROVED_FINDING, source={"guideline": "g", "page": "TODO"})],
            "approved with null": [dict(APPROVED_FINDING, bn=None)],
            "missing source": [{k: v for k, v in PENDING_FINDING.items() if k != "source"}],
            "missing status": [{k: v for k, v in PENDING_FINDING.items() if k != "status"}],
            "unknown status": [dict(PENDING_FINDING, status="OK")],
            "missing field": [{k: v for k, v in PENDING_FINDING.items() if k != "safety_class"}],
            "duplicate id": [PENDING_FINDING, PENDING_FINDING],
            "bad answer_type": [dict(PENDING_FINDING, answer_type="yes_no")],
            "quantity without unit": [dict(PENDING_FINDING, answer_type="quantity")],
            "bad safety_class": [dict(PENDING_FINDING, safety_class="danger")],
            "bad relevance": [dict(PENDING_FINDING, decision_relevance="measles")],
            "synonyms not a list": [dict(APPROVED_FINDING, synonyms_bn="syn")],
        }
        for name, findings in cases.items():
            with self.subTest(name):
                with self.assertRaises(ConfigError):
                    self.load(*findings, require_approved=name == "pending in strict mode")


class ShippedConfigs(unittest.TestCase):
    def test_load_and_report_hash(self):
        for name in ("findings.yaml", "rules.yaml"):
            with self.subTest(name):
                data, digest = load_config(CONFIG_DIR / name)
                self.assertEqual(len(digest), 64)
                self.assertIn("version", data)

    def test_registry_has_rash(self):  # invariant 1 is keyed on this id
        self.assertEqual(load_registry()["rash"]["answer_type"], "choice3")


class CaseCardSchema(unittest.TestCase):
    schema = json.loads((ROOT / "data/schemas/case_card.schema.json").read_text(encoding="utf-8"))
    card = {
        "id": "CC-0001", "age_months": 18, "sex": "female", "day_of_illness": 3,
        "true_findings": {"fever": "present", "rash": "absent", "fever_days": 3},
        "true_isolate": True, "true_urgency": "FACILITY_24H", "diagnosis_category": "measles",
        "difficulty_tags": ["measles_without_rash"], "author": "clinician-A",
        "review_status": "PENDING_CLINICIAN_REVIEW",
    }

    def test_schema_is_valid_and_accepts_example(self):
        jsonschema.Draft202012Validator.check_schema(self.schema)
        jsonschema.validate(self.card, self.schema)

    def test_rejected(self):
        cases = {
            "patient name field": {**self.card, "name": "x"},
            "phone field": {**self.card, "phone": "x"},
            "unknown urgency": {**self.card, "true_urgency": "SOON"},
            "unknown finding state": {**self.card, "true_findings": {"rash": "maybe"}},
            "unknown tag": {**self.card, "difficulty_tags": ["easy"]},
            "missing isolate": {k: v for k, v in self.card.items() if k != "true_isolate"},
        }
        for name, card in cases.items():
            with self.subTest(name):
                with self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate(card, self.schema)


if __name__ == "__main__":
    unittest.main()
