"""Conversation state manager (spec C): a rolling window of recent turns plus a findings table
kept in code. Update rules (documented in docs/decisions.md, tested in tests/test_state.py):

U1  A reading commits `present` when P(present) >= threshold and P(present) >= P(absent), and
    `absent` when P(absent) >= commit_threshold and P(absent) > P(present). The threshold for
    `present` is danger_commit_threshold for GO_NOW-class findings, commit_threshold otherwise.
U2  A commit replaces the recorded state and its probabilities: the latest explicit statement
    wins, so a later denial or correction takes effect. Every change is logged in `history`.
U3  A reading that commits nothing never erases a recorded present/absent (the statement may
    have scrolled out of the rolling window). A still-undiscussed finding takes the latest
    reading's probabilities, so vague mentions feed the uncertainty propagation.
U4  A GO_NOW-class finding going from present to absent (a retracted danger sign) raises
    ESCALATE_TO_CLINICIAN for the rest of the call.
U5  Quantities: a newly parsed value replaces the old one; an unparseable phrase changes nothing.
E1  Reader uncertainty u = 1 - max state probability of the latest reading. ESCALATE when a
    decision-critical finding has u > escalation_uncertainty_threshold for at least
    escalation_persistence consecutive caregiver turns, or on U4.
"""
from .config import require
from .numbers import parse
from .safety import GO_NOW_CLASSES, STATES


class CallState:
    def __init__(self, registry, params, window=None):
        self.registry, self.window_size = registry, window
        self.commit = require(params.get("commit_threshold"), "commit_threshold")
        self.danger_commit = require(params.get("danger_commit_threshold"), "danger_commit_threshold")
        self.u_threshold = require(params.get("escalation_uncertainty_threshold"), "escalation_uncertainty_threshold")
        self.persistence = require(params.get("escalation_persistence"), "escalation_persistence")
        self.turns, self.history, self.retracted = [], [], []
        self.findings = {f: {"state": "not_discussed", "p": {s: float(s == "not_discussed") for s in STATES}}
                         for f, d in registry.items() if d["answer_type"] == "choice3"}
        self.quantities = {f: None for f, d in registry.items() if d["answer_type"] == "quantity"}
        self.streak = dict.fromkeys(self.findings, 0)

    def add_turn(self, speaker, text, t=None):
        self.turns.append({"i": len(self.turns), "speaker": speaker, "text": text, "t": t})

    def window(self):
        return self.turns[-self.window_size:] if self.window_size else list(self.turns)

    def update(self, readings):
        """Apply one set of readings (after a caregiver turn). Returns this turn's state changes."""
        turn, changes = len(self.turns) - 1, []
        for fid, r in readings.items():
            if fid in self.quantities:
                value = parse(r["span"], self.registry[fid]["unit"]) if r["span"] else None
                if value is not None and value != self.quantities[fid]:  # U5
                    changes.append((fid, self.quantities[fid], value))
                    self.quantities[fid] = value
                continue
            cur = self.findings[fid]
            danger = self.registry[fid]["safety_class"] in GO_NOW_CLASSES
            present_at = self.danger_commit if danger else self.commit
            if r["present"] >= present_at and r["present"] >= r["absent"]:  # U1
                new = "present"
            elif r["absent"] >= self.commit and r["absent"] > r["present"]:
                new = "absent"
            else:
                new = None
            if new:  # U2
                if new != cur["state"]:
                    changes.append((fid, cur["state"], new))
                    if danger and cur["state"] == "present" and new == "absent":  # U4
                        self.retracted.append(fid)
                self.findings[fid] = {"state": new, "p": dict(r)}
            elif cur["state"] == "not_discussed":  # U3
                cur["p"] = dict(r)
            uncertain = 1 - max(r.values()) > self.u_threshold  # E1
            self.streak[fid] = self.streak[fid] + 1 if uncertain else 0
        self.history += [{"turn": turn, "finding": f, "from": a, "to": b} for f, a, b in changes]
        return changes

    def escalation(self, engine):
        """ESCALATE_TO_CLINICIAN reasons (empty list = no escalation)."""
        reasons = [f"retracted danger sign: {f}" for f in self.retracted]
        for fid, n in self.streak.items():
            if n >= self.persistence and engine.critical(self.findings, self.quantities, fid):
                reasons.append(f"uncertain decision-critical finding: {fid} ({n} turns)")
        return reasons
