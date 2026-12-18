"""Decision engine (spec D) on synthetic rules (tests/fixtures.py): Monte Carlo propagation, the
independence assumption, loss-based labels, and invariants applied to real engine output."""
import copy
import unittest

import numpy as np

from fixtures import PARAMS, REG, RULES, reading, table
from triage.config import ConfigError
from triage.engine import Engine


def engine(n=20000, **overrides):
    return Engine(REG, RULES, {**PARAMS, **overrides}, n_samples=n, seed=7)


class MonteCarlo(unittest.TestCase):
    def test_matches_exact_probability(self):
        t = table()
        for fid in ("a", "b", "rash"):
            t[fid]["p"] = reading(0.5, 0.5)
        p_iso, _ = engine().distribution(t, {})
        self.assertAlmostEqual(p_iso, 0.5 * (1 - 0.5 * 0.5), delta=0.015)  # a and (rash or b)

    def test_not_discussed_falls_back_to_base_rate(self):
        p_iso, _ = engine().distribution(table(), {})
        self.assertAlmostEqual(p_iso, 0.1 * (1 - 0.9 * 0.9), delta=0.01)
        t = table()
        t["c"]["p"] = reading(0.2, 0.3)  # half of the reading "not discussed": 0.2 + 0.5 * 0.1
        _, p_urg = engine().distribution(t, {}, unasked=True)
        self.assertAlmostEqual(p_urg["FACILITY_24H"] + p_urg["GO_NOW"], 0.25, delta=0.015)

    def test_what_nobody_mentioned_never_raises_urgency(self):
        always = engine(base_rates=dict.fromkeys(PARAMS["base_rates"], 1.0))
        self.assertEqual(always.decide(table(), {}).p_urgency["HOME_CARE_CALLBACK"], 1.0)
        t = table()
        t["c"]["p"] = reading(0.2, 0.3)
        _, p_urg = always.distribution(t, {})
        self.assertAlmostEqual(p_urg["FACILITY_24H"], 0.2, delta=0.015)

    def test_deterministic_common_random_numbers(self):
        t = table()
        t["a"]["p"] = reading(0.3, 0.3)
        e = engine(n=500)
        self.assertEqual(e.decide(t, {}), e.decide(t, {}))
        self.assertEqual(engine(n=500).decide(t, {}), e.decide(t, {}))  # same seed, new engine

    def test_independence_assumption(self):
        """Stated assumption: findings are sampled independently given the readings."""
        e = engine()
        q = np.full(len(e.ids), 0.5)
        S = (e.U < q).astype(float)
        corr = np.corrcoef(S, rowvar=False)
        off_diagonal = corr[~np.eye(len(corr), dtype=bool)]
        self.assertLess(np.abs(off_diagonal).max(), 0.03)
        a, b = e.ids.index("a"), e.ids.index("b")
        self.assertAlmostEqual((S[:, a] * S[:, b]).mean(), 0.25, delta=0.015)

    def test_unknown_quantity(self):
        t = table(c="present")
        self.assertEqual(engine().distribution(t, {})[1]["FACILITY_24H"], 1.0)  # its rule does not fire
        self.assertAlmostEqual(engine().distribution(t, {}, unasked=True)[1]["GO_NOW"], 0.5, delta=0.015)
        self.assertEqual(engine().distribution(t, {"q": 1})[1]["GO_NOW"], 1.0)
        self.assertEqual(engine().distribution(t, {"q": 5})[1]["FACILITY_24H"], 1.0)


class Labels(unittest.TestCase):
    def test_lowest_expected_loss(self):
        e = engine(n=100)
        home = {"GO_NOW": 0.0, "FACILITY_24H": 0.0, "HOME_CARE_CALLBACK": 1.0}
        self.assertTrue(e.labels(0.1, home)[0])     # miss costs 10x a false alarm: yes above 1/11
        self.assertFalse(e.labels(0.05, home)[0])
        self.assertEqual(e.labels(0, {"GO_NOW": 0.2, "FACILITY_24H": 0.1, "HOME_CARE_CALLBACK": 0.7})[1], "GO_NOW")
        self.assertEqual(e.labels(0, {"GO_NOW": 0.0, "FACILITY_24H": 0.2, "HOME_CARE_CALLBACK": 0.8})[1],
                         "FACILITY_24H")

    def test_ties_go_to_the_safer_option(self):
        e = engine(n=100)
        self.assertTrue(e.labels(1 / 11, {"GO_NOW": 0, "FACILITY_24H": 0, "HOME_CARE_CALLBACK": 1})[0])


class InvariantsOnEngineOutput(unittest.TestCase):
    def test_danger_sign_forces_go_now_without_any_rule(self):
        d = engine().decide(table(d="present", c="absent"), {})
        self.assertEqual(d.urgency, "GO_NOW")
        self.assertIn("go_now:d", d.overrides)

    def test_rash_absence_uninformative(self):
        e = engine()
        d = e.decide(table(a="present", b="absent", rash="absent"), {})
        self.assertAlmostEqual(d.p_isolate, 0.1, delta=0.01)  # rules need rash; absence treated as unknown
        self.assertTrue(d.isolate)
        self.assertIn("rash_absence_uninformative", d.overrides)

    def test_co_infection(self):
        d = engine().decide(table(a="present", rash="present", c="present"), {"q": 1})
        self.assertEqual((d.isolate, d.urgency), (True, "GO_NOW"))

    def test_decision_critical(self):
        e = engine()
        t = table(a="absent")
        self.assertTrue(e.critical(t, {}, "c"))
        self.assertFalse(e.critical(t, {}, "e"))


class ConfigGuards(unittest.TestCase):
    def test_pending_values_stop_the_engine(self):
        for key in ("default_urgency", "loss_matrix", "base_rates"):
            with self.subTest(key):
                with self.assertRaises(ConfigError):
                    engine(**{key: "TODO"})

    def test_missing_base_rate(self):
        params = copy.deepcopy(PARAMS)
        del params["base_rates"]["a"]
        with self.assertRaises(ConfigError):
            Engine(REG, RULES, params, n_samples=10, seed=0)

    def test_malformed_loss(self):
        with self.assertRaises(ConfigError):
            engine(loss_matrix={"isolate": {}})


if __name__ == "__main__":
    unittest.main()
