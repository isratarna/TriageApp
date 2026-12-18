"""Hard-coded safety invariants (protocol rule 2). Not configurable.

`apply_invariants` wraps any decision engine, so the invariants hold even if the approved
rules or the engine are wrong. Tests: tests/test_safety.py. Design notes: docs/decisions.md.

Findings table format (built by code, never by a model):
    {finding_id: {"state": committed state, "p": {state: probability}}}   for choice3 findings
"""
from dataclasses import dataclass, replace
from math import isclose

STATES = ("present", "absent", "not_discussed")
URGENCY = ("GO_NOW", "FACILITY_24H", "HOME_CARE_CALLBACK")
GO_NOW_CLASSES = {"general_danger_sign", "dengue_warning_sign", "dengue_shock_sign"}
RASH = "rash"


def _is_dist(p, keys):
    return (isinstance(p, dict) and set(p) == set(keys)
            and all(type(v) in (int, float) and 0 <= v <= 1 for v in p.values())
            and isclose(sum(p.values()), 1, abs_tol=1e-6))


@dataclass(frozen=True)
class Decision:
    """The only disposition object in the system. Built by code, never by a model.

    Invariant 3: ISOLATE and URGENCY are separate fields with nothing coupling them, so
    any combination (e.g. co-infection: isolate and GO_NOW) is representable.
    """
    p_isolate: float
    isolate: bool
    p_urgency: dict  # {level: probability} over URGENCY
    urgency: str
    overrides: tuple = ()  # invariants that changed the engine's output, for the audit trail

    def __post_init__(self):
        if not 0 <= self.p_isolate <= 1:
            raise ValueError(f"p_isolate out of range: {self.p_isolate}")
        if not _is_dist(self.p_urgency, URGENCY):
            raise ValueError(f"p_urgency is not a distribution over {URGENCY}: {self.p_urgency}")
        if self.urgency not in URGENCY:
            raise ValueError(f"unknown urgency {self.urgency!r}")


def validate_extraction(raw, registry):
    """Invariant 4 (and rule 3): a model may only report finding states, never a diagnosis,
    disposition or computed number. Anything else is rejected, not repaired."""
    if not isinstance(raw, dict):
        raise ValueError("model output must be a mapping of finding id -> answer")
    for fid, val in raw.items():
        if fid not in registry:
            raise ValueError(f"model output has non-finding key {fid!r}")
        if registry[fid]["answer_type"] == "choice3":
            if not _is_dist(val, STATES):
                raise ValueError(f"{fid}: expected a probability over {STATES}, got {val!r}")
        elif not (isinstance(val, dict) and set(val) == {"span"}
                  and (val["span"] is None or isinstance(val["span"], str))):
            raise ValueError(f"{fid}: quantity findings return only a verbatim span, got {val!r}")
    return raw


def apply_invariants(decide, findings, registry):
    """Run `decide(findings) -> Decision` and enforce invariants 1-3 on its output."""
    d = decide(findings)

    # Invariant 1: rash reported absent is treated as uninformative for ISOLATE. Re-run
    # with the "absent" mass moved to not_discussed and keep the higher P(ISOLATE), so
    # absence of rash can never lower it (to zero or at all) or flip ISOLATE to no.
    rash = findings.get(RASH)
    if rash and (rash["state"] == "absent" or rash["p"]["absent"] > 0):
        p = rash["p"]
        cf = decide({**findings, RASH: {
            "state": "not_discussed" if rash["state"] == "absent" else rash["state"],
            "p": {"present": p["present"], "absent": 0.0,
                  "not_discussed": p["not_discussed"] + p["absent"]},
        }})
        if cf.p_isolate > d.p_isolate or (cf.isolate and not d.isolate):
            d = replace(d, p_isolate=max(d.p_isolate, cf.p_isolate), isolate=d.isolate or cf.isolate,
                        overrides=d.overrides + ("rash_absence_uninformative",))

    # Invariant 2: any danger / dengue warning / shock sign reported present => GO_NOW,
    # regardless of other findings. Only the label is forced; P(URGENCY) is left as
    # computed so calibration is reported honestly, and the override is recorded.
    triggers = sorted(f for f, v in findings.items()
                      if v["state"] == "present" and registry[f]["safety_class"] in GO_NOW_CLASSES)
    if triggers and d.urgency != "GO_NOW":
        d = replace(d, urgency="GO_NOW", overrides=d.overrides + tuple(f"go_now:{f}" for f in triggers))

    # Invariant 3: each guard above edits only its own output's fields.
    return d
