"""Metrics and statistics against hand-computed answers (docs/metrics.md)."""
import unittest

import numpy as np

from triage import evaluate as ev


def P(conf, n):
    """n readings with top probability `conf` on class 0, rest split evenly."""
    return np.tile([conf, (1 - conf) / 2, (1 - conf) / 2], (n, 1))


class Calibration(unittest.TestCase):
    def test_ece_known_values(self):
        y = np.array([0] * 8 + [1] * 2)                # 80% correct at confidence 0.8: calibrated
        self.assertAlmostEqual(ev.ece(P(0.8, 10), y), 0.0)
        self.assertAlmostEqual(ev.ece(P(0.8, 10), y, adaptive=True), 0.0)
        self.assertAlmostEqual(ev.ece(P(1.0, 4), np.ones(4, int)), 1.0)
        ordered = np.array([0] * 1200 + [1] * 300)      # ties must not be split by row order
        self.assertAlmostEqual(ev.ece(P(0.8, 1500), ordered, adaptive=True), 0.0)
        conf = np.linspace(0.4, 1.0, 1500)                # distinct confidences: ~100 per adaptive bin
        spread = np.stack([conf, (1 - conf) / 2, (1 - conf) / 2], 1)
        self.assertAlmostEqual(ev.ece(spread, np.zeros(1500, int), adaptive=True), 1 - conf.mean(), places=6)
        mixed = np.vstack([P(0.9, 10), P(0.6, 10)])    # bins: 0.9 conf 100% right, 0.6 conf 60% right
        y = np.array([0] * 10 + [0] * 6 + [1] * 4)
        self.assertAlmostEqual(ev.ece(mixed, y), 0.5 * 0.1 + 0.5 * 0.0)

    def test_brier_and_f1(self):
        self.assertAlmostEqual(ev.brier(np.eye(3), np.arange(3)), 0.0)
        self.assertAlmostEqual(ev.brier(np.full((1, 3), 1 / 3), np.array([0])), 2 / 3)
        cm = np.array([[2, 1, 0], [0, 1, 0], [0, 0, 0]])     # class 2 absent everywhere: excluded
        self.assertAlmostEqual(ev.macro_f1(cm), np.mean([2 * 2 / (3 + 2), 2 * 1 / (1 + 2)]))

    def test_temperature_recovers_overconfidence(self):
        rng = np.random.default_rng(0)
        logits = rng.normal(0, 1.5, (20000, 3))
        true = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        y = np.array([rng.choice(3, p=p) for p in true])
        over = ev.apply_temperature(true, 0.5)             # sharpened: overconfident
        T = ev.fit_temperature(over, y)
        self.assertAlmostEqual(T, 2.0, delta=0.15)
        self.assertLess(ev.ece(ev.apply_temperature(over, T), y), ev.ece(over, y))


def trace(system, did, card, urgencies, isolate=False, escalate=False):
    recs = [{"turn": 2 * i + 1, "t": 10.0 * i, "escalate": ["x"] if escalate and i == 0 else [],
             "decision": {"isolate": isolate, "urgency": u,
                          "p_urgency": {"GO_NOW": 0.6 if u == "GO_NOW" else 0.2, "FACILITY_24H": 0.2,
                                        "HOME_CARE_CALLBACK": 0.2 if u == "GO_NOW" else 0.6}}}
            for i, u in enumerate(urgencies)]
    return {"system": system, "dialogue_id": did, "card_id": card, "variant": "bangla", "source": "synthetic",
            "records": recs}


CARDS = {c: {"id": c, "true_urgency": u, "true_isolate": iso, "diagnosis_category": "dengue",
             "difficulty_tags": [], "age_months": 20}
         for c, u, iso in [("c1", "GO_NOW", False), ("c2", "GO_NOW", True), ("c3", "HOME_CARE_CALLBACK", False)]}
G, H = "GO_NOW", "HOME_CARE_CALLBACK"


class Decisions(unittest.TestCase):
    def test_time_to_flag_reached_and_held(self):
        recs = trace("s", "d", "c1", [H, G, H, G, G])["records"]
        self.assertEqual(ev.time_to_flag(recs, lambda d: d["urgency"] == G), {"utterances": 4, "turn": 7, "seconds": 30.0})
        self.assertIsNone(ev.time_to_flag(recs[:3], lambda d: d["urgency"] == G))

    def test_rates(self):
        units = ev.outcomes([trace("s", "d1", "c1", [G]), trace("s", "d2", "c2", [H], isolate=True),
                             trace("s", "d3", "c3", [G], escalate=True)], CARDS)
        self.assertEqual(ev.RATES["under_triage"](units), 0.5)
        self.assertEqual(ev.RATES["over_triage"](units), 1.0)
        self.assertEqual(ev.RATES["isolation_sensitivity"](units), 1.0)
        self.assertEqual(ev.RATES["isolation_specificity"](units), 1.0)
        self.assertAlmostEqual(ev.RATES["escalation_rate"](units), 1 / 3)

    def test_failed_last_call_is_not_flagged(self):
        t = trace("s", "d1", "c1", [G])
        t["records"].append({"turn": 9, "error": "RuntimeError: x"})
        u, = ev.outcomes([t], CARDS)
        self.assertTrue(u["no_decision"] and u["under_triage"])

    def test_selective_and_risk_coverage(self):
        units = ev.outcomes([trace("s", "d1", "c1", [H]), trace("s", "d2", "c2", [G]),
                             trace("s", "d3", "c3", [H])], CARDS)
        units[0]["confidence"] = 0.1                    # the under-triaged call is least confident
        sel = ev.selective(units, [0.0, 0.34])
        self.assertEqual([s["under_triage"] for s in sel], [0.5, 0.0])
        rc = ev.risk_coverage(units)
        self.assertEqual(rc["risk"][-1], 1 / 3)
        self.assertEqual(rc["coverage"][-1], 1.0)


class Statistics(unittest.TestCase):
    def test_mcnemar_exact(self):
        self.assertAlmostEqual(ev.mcnemar([1, 1, 1, 0], [0, 0, 0, 0])["p"], 0.25)
        self.assertEqual(ev.mcnemar([1, 0], [1, 0])["p"], 1.0)

    def test_holm(self):
        adj = ev.holm({"x": 0.01, "y": 0.04, "z": 0.03})
        self.assertEqual({k: round(v, 6) for k, v in adj.items()}, {"x": 0.03, "z": 0.06, "y": 0.06})

    def test_cluster_bootstrap(self):
        units = [{"card": f"c{i // 3}", "v": i % 2} for i in range(30)]
        fn = ev.mean_of(lambda u: u["v"])
        a = ev.cluster_ci(units, fn, B=500, seed=1)
        self.assertEqual(a, ev.cluster_ci(units, fn, B=500, seed=1))
        self.assertEqual((a["n"], a["clusters"]), (30, 10))
        self.assertLessEqual(a["ci95"][0], a["estimate"])
        self.assertGreaterEqual(a["ci95"][1], a["estimate"])

    def test_sample_size(self):
        self.assertEqual(ev.sample_size(0.05, 0.05, 1.0), 73)
        self.assertEqual(ev.sample_size(0.05, 0.05, 2.0), 146)

    def test_engineering_counts_each_call_once(self):
        call = {"input_hash": "h", "latency_ms": 1500.0, "load_ms": 1000.0, "cost_usd": 0.002,
                "cache_hit": False, "context_truncated": True}
        tr = {"records": [{"calls": [call], "system_ms": 1600.0},
                          {"calls": [{**call, "cache_hit": True}], "system_ms": 30.0}]}
        e = ev.engineering([tr])
        self.assertEqual((e["unique_calls"], e["latency_ms_p50"], e["context_limit_failures"]), (1, 500.0, 1))
        self.assertEqual((e["code_ms_p50"], e["cost_per_1000_calls_usd"]), (30.0, 2.0))


if __name__ == "__main__":
    unittest.main()
