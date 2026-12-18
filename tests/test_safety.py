"""Safety invariants (protocol rule 2). Stub engines are deliberately unsafe so each test
shows the guard, not the engine, is what keeps the invariant."""
import unittest

from triage.config import load_registry
from triage.safety import (GO_NOW_CLASSES, STATES, URGENCY, Decision, apply_invariants,
                           validate_extraction)

# Synthetic registry: invariants are tested independently of the (pending) clinical content.
REG = {
    "rash": {"answer_type": "choice3", "safety_class": "none"},
    "other": {"answer_type": "choice3", "safety_class": "none"},
    "gds": {"answer_type": "choice3", "safety_class": "general_danger_sign"},
    "dws": {"answer_type": "choice3", "safety_class": "dengue_warning_sign"},
    "dss": {"answer_type": "choice3", "safety_class": "dengue_shock_sign"},
    "age": {"answer_type": "quantity", "unit": "months", "safety_class": "none"},
}
HOME = {"GO_NOW": 0.0, "FACILITY_24H": 0.0, "HOME_CARE_CALLBACK": 1.0}
BOTH = {"GO_NOW": 0.9, "FACILITY_24H": 0.1, "HOME_CARE_CALLBACK": 0.0}


def finding(state, p=None):
    return {"state": state, "p": p or {s: float(s == state) for s in STATES}}


def table(registry=REG, default="not_discussed", **states):
    t = {fid: finding(default) for fid, f in registry.items() if f["answer_type"] == "choice3"}
    t.update({fid: finding(s) for fid, s in states.items()})
    return t


def const(decision):
    return lambda findings: decision


def rash_hater(findings):
    """Unsafe engine: rash absence drives P(ISOLATE) to 0; urgency depends on rash too."""
    p = findings["rash"]["p"]
    p_iso = 0.9 * p["present"] + 0.5 * p["not_discussed"]
    urgency = "FACILITY_24H" if findings["rash"]["state"] == "absent" else "HOME_CARE_CALLBACK"
    p_urg = {u: float(u == urgency) for u in URGENCY}
    return Decision(p_iso, p_iso >= 0.5, p_urg, urgency)


class RashAbsenceNeverExcludesMeasles(unittest.TestCase):  # invariant 1
    def test_reported_absent(self):
        raw = rash_hater(table(rash="absent"))
        self.assertEqual((raw.p_isolate, raw.isolate), (0.0, False))  # the engine alone is unsafe
        d = apply_invariants(rash_hater, table(rash="absent"), REG)
        self.assertGreater(d.p_isolate, 0)
        self.assertEqual(d.p_isolate, rash_hater(table()).p_isolate)  # same as never asked
        self.assertTrue(d.isolate)
        self.assertIn("rash_absence_uninformative", d.overrides)

    def test_partial_absent_mass_never_lowers_isolation(self):
        t = table()
        t["rash"] = finding("not_discussed", {"present": 0.2, "absent": 0.5, "not_discussed": 0.3})
        d = apply_invariants(rash_hater, t, REG)
        # 0.9*0.2 + 0.5*(0.3+0.5): what P(ISOLATE) would be with no "absent" evidence
        self.assertAlmostEqual(d.p_isolate, 0.58)
        self.assertTrue(d.isolate)

    def test_does_not_touch_urgency(self):
        d = apply_invariants(rash_hater, table(rash="absent"), REG)
        raw = rash_hater(table(rash="absent"))
        self.assertEqual((d.urgency, d.p_urgency), (raw.urgency, raw.p_urgency))

    def test_no_override_when_engine_is_already_safe(self):
        safe = Decision(0.3, False, HOME, "HOME_CARE_CALLBACK")
        d = apply_invariants(const(safe), table(rash="absent"), REG)
        self.assertEqual(d, safe)


class DangerSignForcesGoNow(unittest.TestCase):  # invariant 2
    def test_each_class_forces_go_now_regardless_of_other_findings(self):
        engine = const(Decision(0.7, True, HOME, "HOME_CARE_CALLBACK"))
        for fid in ("gds", "dws", "dss"):
            with self.subTest(fid):
                t = table(default="absent", **{fid: "present"})  # everything else denied
                d = apply_invariants(engine, t, REG)
                self.assertEqual(d.urgency, "GO_NOW")
                self.assertIn(f"go_now:{fid}", d.overrides)
                self.assertEqual((d.p_isolate, d.isolate), (0.7, True))  # invariant 3

    def test_not_forced_unless_reported_present(self):
        engine = const(Decision(0.0, False, HOME, "HOME_CARE_CALLBACK"))
        for state in ("absent", "not_discussed"):
            with self.subTest(state):
                d = apply_invariants(engine, table(gds=state, dws=state, dss=state), REG)
                self.assertEqual(d.urgency, "HOME_CARE_CALLBACK")
        d = apply_invariants(engine, table(other="present"), REG)
        self.assertEqual(d.urgency, "HOME_CARE_CALLBACK")

    def test_every_tagged_finding_in_real_registry(self):
        reg = load_registry()
        tagged = [fid for fid, f in reg.items() if f["safety_class"] in GO_NOW_CLASSES]
        if not tagged:
            self.skipTest("no finding in configs/findings.yaml has a GO_NOW safety_class yet "
                          "(pending clinician review)")
        engine = const(Decision(0.0, False, HOME, "HOME_CARE_CALLBACK"))
        for fid in tagged:
            with self.subTest(fid):
                t = table(reg, default="absent", **{fid: "present"})
                self.assertEqual(apply_invariants(engine, t, reg).urgency, "GO_NOW")


class IsolateAndUrgencyIndependent(unittest.TestCase):  # invariant 3
    def test_every_combination_is_representable(self):
        for isolate in (True, False):
            for u in URGENCY:
                Decision(float(isolate), isolate, {v: float(v == u) for v in URGENCY}, u)

    def test_co_infection_passes_through_unchanged(self):
        both = Decision(0.95, True, BOTH, "GO_NOW")
        d = apply_invariants(const(both), table(rash="present", dws="present"), REG)
        self.assertEqual(d, both)


class ModelNeverDecides(unittest.TestCase):  # invariant 4 (+ rule 3)
    OK = {"rash": {"present": 0.8, "absent": 0.1, "not_discussed": 0.1}, "age": {"span": "দেড় বছর"}}

    def test_valid_output_accepted(self):
        self.assertEqual(validate_extraction(self.OK, REG), self.OK)
        validate_extraction({"age": {"span": None}}, REG)

    def test_diagnosis_or_disposition_keys_rejected(self):
        for key in ("diagnosis", "measles", "dengue", "isolate", "urgency", "disposition",
                    "escalate", "next_question"):
            with self.subTest(key):
                with self.assertRaises(ValueError):
                    validate_extraction({**self.OK, key: "GO_NOW"}, REG)

    def test_malformed_answers_rejected(self):
        bad = [
            {"rash": "present"},                                              # label, not probabilities
            {"rash": {"present": 0.9, "absent": 0.9, "not_discussed": 0.0}},  # not a distribution
            {"rash": {"present": 1.0, "absent": 0.0}},                        # missing a state
            {"rash": {"present": True, "absent": 0, "not_discussed": 0}},     # bool is not a probability
            {"age": 18},                                                      # model did arithmetic
            {"age": {"span": "দেড় বছর", "months": 18}},                       # model did arithmetic
            ["rash"],
        ]
        for raw in bad:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    validate_extraction(raw, REG)


if __name__ == "__main__":
    unittest.main()
