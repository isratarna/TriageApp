"""Decision engine (spec D): approved rules, Monte Carlo uncertainty propagation, loss-based labels.

Uncertainty model. For URGENCY each choice3 finding f is sampled as present with probability
P_read(present): what nobody mentioned never raises the urgency, and a rule on an unknown quantity
does not fire (PI, 16 Dec 2026, docs/decisions.md). For ISOLATE, and for choosing the next question
(`unasked=True`, voi.py), the share that says "not discussed" falls back to the population prior:
    q_f = P_read(present) + P_read(not_discussed) * base_rate_f
ASSUMPTION (tested in tests/test_engine.py): findings are sampled independently of each other,
given the readings. Where the prior is used, an unknown quantity makes each rule condition on it true
with probability 0.5 (maximum entropy), again independently.
# ponytail: per-condition 0.5 can make "age<X" and "age>=X" both true in one sample (over-triage
# direction); replace with a per-quantity prior if clinicians supply one.

The same uniform draws are reused on every call (common random numbers), so a decision is a
deterministic function of its inputs and VOI comparisons are not swamped by sampling noise.

Labels are the options with the lowest expected loss under the clinician loss matrix (ties go
to the safer option), then the hard-coded safety invariants are applied (safety.py).
"""
import operator
from functools import lru_cache

import numpy as np

from .config import ConfigError, require
from .safety import GO_NOW_CLASSES, STATES, URGENCY, Decision, apply_invariants

OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
LEVEL = {u: len(URGENCY) - 1 - i for i, u in enumerate(URGENCY)}  # GO_NOW=2 ... HOME=0
NOT_DISCUSSED = {s: float(s == "not_discussed") for s in STATES}


class Engine:
    def __init__(self, registry, rules, params, n_samples, seed):
        self.registry = registry
        self.ids = [f for f, d in registry.items() if d["answer_type"] == "choice3"]
        col = {f: i for i, f in enumerate(self.ids)}
        self.quant_literals = []  # (finding, op, value)

        def compile_rule(r):
            choice, quant = [], []
            for fid, cond in r["when"].items():
                if fid in col:
                    choice.append((col[fid], cond == "present"))
                else:
                    (op, value), = cond.items()
                    quant.append(len(self.quant_literals))
                    self.quant_literals.append((fid, op, value))
            return choice, quant

        self.iso_rules = [compile_rule(r) for r in rules["isolate_rules"]]
        self.urg_rules = [(compile_rule(r), LEVEL[r["then"]]) for r in rules["urgency_rules"]]
        # Decision-relevant findings: those in a rule, plus GO_NOW-class findings (invariant 2).
        self.danger = sorted(f for f, d in registry.items() if d["safety_class"] in GO_NOW_CLASSES)
        self.used = sorted({f for r in rules["isolate_rules"] + rules["urgency_rules"] for f in r["when"]}
                           | set(self.danger))
        self.default = LEVEL[require(params.get("default_urgency"), "default_urgency")]
        loss = require(params.get("loss_matrix"), "loss_matrix")
        try:
            self.L_iso = np.array([[loss["isolate"][t][d] for d in ("yes", "no")] for t in ("yes", "no")], float)
            self.L_urg = np.array([[loss["urgency"][t][d] for d in URGENCY] for t in URGENCY], float)
        except (KeyError, TypeError) as e:
            raise ConfigError(f"loss_matrix has the wrong shape ({e}); see configs/rules.yaml") from None
        base = require(params.get("base_rates"), "base_rates")
        missing = [f for f in self.used if f in col and f not in base]
        if missing:
            raise ConfigError(f"base_rates missing for findings used in rules: {missing}")
        self.base = np.array([base.get(f, 0.0) for f in self.ids], float)
        rng = np.random.default_rng(seed)
        self.U = rng.random((n_samples, len(self.ids)))
        self.Uq = rng.random((n_samples, max(1, len(self.quant_literals))))
        # The live page re-decides the whole call after every turn: the same inputs come back again and again.
        self._sample = lru_cache(maxsize=10000)(self._sample)

    def _fires(self, rule, S, quantities, unasked=True):
        choice, quant = rule
        m = np.ones(len(S), bool)
        for c, want in choice:
            m &= S[:, c] == want
        for k in quant:
            fid, op, value = self.quant_literals[k]
            x = quantities.get(fid)
            m &= OPS[op](x, value) if x is not None else unasked & (self.Uq[:, k] < 0.5)
        return m

    def distribution(self, findings, quantities, unasked=False):
        """(P(ISOLATE), {level: P}) from the readings, by Monte Carlo over findings. `unasked`: the levels
        also count what nobody mentioned, at its base rate (to value a question, never to decide)."""
        p = [findings.get(f, {"p": NOT_DISCUSSED})["p"] for f in self.ids]
        iso, levels = self._sample(tuple(r["present"] for r in p), tuple(r["not_discussed"] for r in p),
                                   tuple(quantities.items()), unasked)
        return iso, dict(levels)

    def _sample(self, present, not_discussed, quantities, unasked):
        """distribution() on hashable inputs, remembered per engine (the draws are fixed, so it is a pure function)."""
        quantities = dict(quantities)
        S = self.U < np.array(present) + np.array(not_discussed) * self.base
        iso = np.zeros(len(S), bool)
        for rule in self.iso_rules:
            iso |= self._fires(rule, S, quantities)
        if not unasked:
            S = self.U < np.array(present)
        level = np.full(len(S), self.default)
        for rule, lv in self.urg_rules:
            level = np.where(self._fires(rule, S, quantities, unasked), np.maximum(level, lv), level)
        return float(iso.mean()), {u: float((level == LEVEL[u]).mean()) for u in URGENCY}

    def option_losses(self, p_isolate, p_urgency):
        """Expected loss of deciding each option: ({yes, no}, {urgency level: loss})."""
        el_iso = np.array([p_isolate, 1 - p_isolate]) @ self.L_iso        # columns: decide yes, no
        el_urg = np.array([p_urgency[u] for u in URGENCY]) @ self.L_urg   # columns in URGENCY order
        return dict(zip(("yes", "no"), el_iso.tolist())), dict(zip(URGENCY, el_urg.tolist()))

    def labels(self, p_isolate, p_urgency):
        """Lowest expected loss; min() keeps the first minimum, i.e. the safer option on ties."""
        el_iso, el_urg = self.option_losses(p_isolate, p_urgency)
        return el_iso["yes"] <= el_iso["no"], min(URGENCY, key=el_urg.get)

    def expected_loss(self, d, p_urgency):
        """Of the labels in `d`, when the urgency levels have the probabilities `p_urgency`."""
        el_iso = np.array([d.p_isolate, 1 - d.p_isolate]) @ self.L_iso[:, 0 if d.isolate else 1]
        el_urg = np.array([p_urgency[u] for u in URGENCY]) @ self.L_urg[:, URGENCY.index(d.urgency)]
        return float(el_iso + el_urg)

    def raw_decide(self, findings, quantities):
        p_iso, p_urg = self.distribution(findings, quantities)
        isolate, urgency = self.labels(p_iso, p_urg)
        return Decision(p_iso, isolate, p_urg, urgency)

    def decide(self, findings, quantities):
        """The system's ISOLATE / URGENCY after the hard-coded safety invariants."""
        return apply_invariants(lambda f: self.raw_decide(f, quantities), findings, self.registry)

    def critical(self, findings, quantities, fid):
        """True if the decision differs between `fid` present and `fid` absent (decision-critical)."""
        def forced(state):
            return self.decide({**findings, fid: {"state": state, "p": {s: float(s == state) for s in STATES}}},
                               quantities)
        a, b = forced("present"), forced("absent")
        return (a.isolate, a.urgency) != (b.isolate, b.urgency)
