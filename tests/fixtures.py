"""SYNTHETIC TEST FIXTURES. NOT CLINICAL CONTENT.

Abstract findings (a, b, c, ...) with made-up rules, losses and base rates, used only to test that
the machinery works. They encode no medical knowledge and must never be used outside tests.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triage.safety import STATES  # noqa: E402


def _f(answer_type="choice3", safety_class="none", **kw):
    return {"answer_type": answer_type, "safety_class": safety_class, "en": "x", "bn": "TODO",
            "synonyms_bn": "TODO", **kw}


REG = {
    "a": _f(), "b": _f(), "c": _f(), "e": _f(), "rash": _f(),
    "d": _f(safety_class="general_danger_sign"),
    "q": _f("quantity", unit="months"),
}
RULES = {
    "isolate_rules": [{"id": "I1", "when": {"a": "present", "rash": "present"}},
                      {"id": "I2", "when": {"a": "present", "b": "present"}}],
    "urgency_rules": [{"id": "U1", "when": {"c": "present"}, "then": "FACILITY_24H"},
                      {"id": "U2", "when": {"c": "present", "q": {"<": 2}}, "then": "GO_NOW"}],
}
PARAMS = {
    "default_urgency": "HOME_CARE_CALLBACK",
    "loss_matrix": {
        "isolate": {"yes": {"yes": 0, "no": 10}, "no": {"yes": 1, "no": 0}},
        "urgency": {"GO_NOW": {"GO_NOW": 0, "FACILITY_24H": 10, "HOME_CARE_CALLBACK": 20},
                    "FACILITY_24H": {"GO_NOW": 1, "FACILITY_24H": 0, "HOME_CARE_CALLBACK": 10},
                    "HOME_CARE_CALLBACK": {"GO_NOW": 2, "FACILITY_24H": 1, "HOME_CARE_CALLBACK": 0}},
    },
    "base_rates": {"a": 0.1, "b": 0.1, "c": 0.1, "rash": 0.1, "d": 0.01, "e": 0.1},
    "commit_threshold": 0.7,
    "danger_commit_threshold": 0.4,
    "escalation_uncertainty_threshold": 0.5,
    "escalation_persistence": 2,
    "voi_stop_threshold": 0.05,
    "question_order": ["e", "a", "b", "c", "rash", "d", "q"],
}


def reading(present=0.0, absent=0.0):
    return {"present": present, "absent": absent, "not_discussed": 1.0 - present - absent}


def table(**states):
    """Findings table with committed one-hot states; unspecified findings not_discussed."""
    out = {}
    for fid, f in REG.items():
        if f["answer_type"] == "choice3":
            s = states.get(fid, "not_discussed")
            out[fid] = {"state": s, "p": {x: float(x == s) for x in STATES}}
    return out
