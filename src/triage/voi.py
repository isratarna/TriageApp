"""Next-question selection and stopping (spec E).

VOI(f) = EL(now) - sum_a P(a) * EL(after answer a), where EL is the expected loss of the current
labels under the clinician loss matrix, and P(present) = P_read(present) + P_read(not_discussed)
* base_rate. The labels count only what was said, but their loss is weighed with the base rates of
what was not asked yet: that is what makes a question worth asking. For an unknown quantity,
the possible answers are one value in each interval between the rule thresholds, and at each
threshold, all equally likely.
# ponytail: uniform over threshold intervals; use a per-quantity prior if clinicians give one.

VOI can be negative for `rash`: invariant 1 treats "no rash" as uninformative, which is
deliberately not Bayesian.

Stopping rule: stop when max over remaining questions of P(ISOLATE or URGENCY label changes)
< voi_stop_threshold, but never while a GO_NOW-class finding is still open: a low base rate
must not let the call end without asking about danger signs. Strategies: "voi" (highest VOI), "fixed" (clinician question_order), and
"random" (question_order shuffled with a seed). A finding already asked is never asked again,
even if the caregiver could not answer it.

Question groups (opt-in, `groups=True`; used by the live page, not by experiments): myopic VOI
undervalues a set of findings that only matter together. With seven open danger signs, ruling out
one cannot lower the urgency, so every single question scores zero and the stopping rule's danger
guard falls back to an arbitrary one. A group from rules.yaml `question_groups` is scored as one
question asked together (as IMCI asks the general danger signs): answers "none of them"
(probability prod(1 - q_f)) or "at least one" (approximated by the most likely member present).
Ties are broken by the clinician question_order when there is one. With groups on, a group's open
members come before every other question until the urgency is GO_NOW (docs/decisions.md, 16 Dec 2026).
"""
import random

from .config import require
from .safety import STATES


def _answer(state, c=1.0):
    """A simulated answer as the reader would record it: confidence `c` on the answered state, the
    rest split like the lexical reader's residual (60% opposite state, 40% not discussed)."""
    other = {"present": "absent", "absent": "present"}.get(state)
    p = {s: c if s == state else (1 - c) * (0.6 if s == other else 0.4) for s in STATES}
    return {"state": state, "p": p}


class Selector:
    def __init__(self, engine, registry, params, strategy="voi", stop="voi", seed=0, groups=False):
        if strategy not in ("voi", "fixed", "random") or stop not in ("voi", "none"):
            raise ValueError(f"unknown strategy/stop {strategy}/{stop}")
        self.engine, self.registry, self.strategy, self.stop = engine, registry, strategy, stop
        self.threshold = require(params.get("voi_stop_threshold"), "voi_stop_threshold") if stop == "voi" else None
        self.order = None
        if strategy != "voi":
            self.order = list(require(params.get("question_order"), "question_order"))
            if strategy == "random":
                random.Random(seed).shuffle(self.order)
        self.base = dict(zip(engine.ids, engine.base))
        # voi_answer_confidence (rules.yaml, optional): how sure the reader is of a clear answer. 1.0
        # (the default, as before) assumes perfect reading, which overstates the value of asking.
        c = params.get("voi_answer_confidence")
        self.c = float(c) if isinstance(c, (int, float)) else 1.0
        order = params.get("question_order")
        self.rank = {f: i for i, f in enumerate(order)} if isinstance(order, list) else {}
        g = params.get("question_groups") if groups else None
        self.groups = {f"group:{k}": list(v) for k, v in g.items()} if isinstance(g, dict) else {}

    def members(self, gid, findings, quantities, asked):
        """Open members of a question group (not yet discussed, not yet asked)."""
        return [f for f in self.groups.get(gid, []) if f in self.registry and self._open(f, findings, quantities, asked)]

    def _q(self, findings, fid):
        p = findings[fid]["p"]
        return p["present"] + p["not_discussed"] * self.base[fid]

    def outcomes(self, findings, quantities, fid, asked=()):
        """[(P(answer), findings after, quantities after)] for a question about `fid` (or a group)."""
        if fid in self.groups:
            open_ = self.members(fid, findings, quantities, asked)
            p_none = 1.0
            for f in open_:
                p_none *= 1 - self._q(findings, f)
            likely = max(open_, key=lambda f: self._q(findings, f))
            return [(p_none, {**findings, **{f: _answer("absent", self.c) for f in open_}}, quantities),
                    (1 - p_none, {**findings, likely: _answer("present", self.c)}, quantities)]
        if self.registry[fid]["answer_type"] == "choice3":
            p = findings[fid]["p"]
            q = p["present"] + p["not_discussed"] * self.base[fid]
            return [(q, {**findings, fid: _answer("present", self.c)}, quantities),
                    (1 - q, {**findings, fid: _answer("absent", self.c)}, quantities)]
        cuts = sorted({v for g, _, v in self.engine.quant_literals if g == fid})
        if not cuts:
            return []
        points = [cuts[0] - 1, *cuts, *((a + b) / 2 for a, b in zip(cuts, cuts[1:])), cuts[-1] + 1]
        return [(1 / len(points), findings, {**quantities, fid: x}) for x in points]

    def score(self, findings, quantities, fid, asked=()):
        """(VOI, P(decision changes)) for asking about `fid` now."""
        e = self.engine
        loss = lambda d, f, q: e.expected_loss(d, e.distribution(f, q, unasked=True)[1])
        d0 = e.decide(findings, quantities)
        voi, change = loss(d0, findings, quantities), 0.0
        for pr, f2, q2 in self.outcomes(findings, quantities, fid, asked):
            d = e.decide(f2, q2)
            voi -= pr * loss(d, f2, q2)
            change += pr * ((d.isolate, d.urgency) != (d0.isolate, d0.urgency))
        return voi, change

    def _open(self, fid, findings, quantities, asked):
        if fid in asked:
            return False
        if self.registry[fid]["answer_type"] == "choice3":
            return findings[fid]["state"] == "not_discussed"
        return quantities.get(fid) is None

    def next(self, findings, quantities, asked=()):
        """(finding to ask or None to stop, {finding: (voi, p_change)} over decision-relevant open ones)."""
        relevant = [f for f in self.engine.used if self._open(f, findings, quantities, asked)]
        relevant += [g for g in self.groups if len(self.members(g, findings, quantities, asked)) >= 2]
        scores = {f: self.score(findings, quantities, f, asked) for f in relevant}
        if self.strategy == "voi" and self.groups and self.engine.decide(findings, quantities).urgency != "GO_NOW":
            for g in self.groups:
                if self.members(g, findings, quantities, asked):
                    return g, scores
        # Highest VOI; ties go to the clinician question_order (a group ranks as its first member).
        first = lambda f: min((self.rank.get(m, 1e9) for m in self.groups.get(f, [f])), default=1e9)
        key = lambda f: (round(scores[f][0], 9), -first(f))
        if self.stop == "voi" and max((c for _, c in scores.values()), default=0.0) < self.threshold:
            danger = [f for f in scores if f in self.engine.danger
                      or any(m in self.engine.danger for m in self.groups.get(f, []))]
            if not danger:
                return None, scores
            if self.strategy == "voi":  # the stopping rule would skip a danger sign: ask it first
                return max(danger, key=key), scores
        if self.strategy == "voi":
            best = max(scores, key=key, default=None)
            return best, scores
        return next((f for f in self.order if self._open(f, findings, quantities, asked)), None), scores
