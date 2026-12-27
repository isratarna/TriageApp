"""Load and validate the versioned YAML configs (protocol rule 1).

Every item in a top-level list must carry `source` and `status`. Clinical content stays
PENDING_CLINICIAN_REVIEW until the PI sets APPROVED, and an APPROVED item may not contain
TODO or null anywhere. Experiments load with require_approved=True.
"""
import hashlib
from pathlib import Path

import yaml

from .safety import URGENCY

OPS = ("<", "<=", ">", ">=")
CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
PENDING, APPROVED = "PENDING_CLINICIAN_REVIEW", "APPROVED"
PI_APPROVED = "PI_APPROVED"  # guideline-derived, PI-approved, not clinician-reviewed (docs/decisions.md, 16 Dec 2026)
ACCEPTED = (APPROVED, PI_APPROVED)
TODO = "TODO"
FINDING_FIELDS = ("id", "en", "bn", "synonyms_bn", "answer_type", "decision_relevance",
                  "safety_class", "source", "status")
ANSWER_TYPES = {"choice3", "quantity"}
ALLOWED = {
    "decision_relevance": {"isolate", "urgency", "both", "none"},
    "safety_class": {"none", "general_danger_sign", "dengue_warning_sign", "dengue_shock_sign"},
}


class ConfigError(ValueError):
    pass


def _unfilled(x):
    if isinstance(x, dict):
        return any(_unfilled(v) for v in x.values())
    if isinstance(x, list):
        return any(_unfilled(v) for v in x)
    return x is None or (isinstance(x, str) and TODO in x)


def load_yaml(raw):
    """yaml.safe_load with the C parser where PyYAML has it: 8x faster, which a small server feels at every start."""
    return yaml.load(raw, getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def load_config(path, require_approved=False):
    """Return (data, sha256 of the file bytes) after checking source/status on every list item."""
    raw = Path(path).read_bytes()
    data = load_yaml(raw)
    for section, items in data.items():
        if not isinstance(items, list):
            continue
        for i, item in enumerate(items):
            where = f"{Path(path).name}:{section}[{i}] {item.get('id', '')}"
            if not isinstance(item.get("source"), dict) or not item["source"]:
                raise ConfigError(f"{where}: missing source {{guideline, edition, page}}")
            if item.get("status") not in (PENDING, *ACCEPTED):
                raise ConfigError(f"{where}: status must be {PENDING}, {APPROVED} or {PI_APPROVED}")
            if item["status"] in ACCEPTED and _unfilled(item):
                raise ConfigError(f"{where}: {item['status']} but still contains TODO/null")
            if require_approved and item["status"] not in ACCEPTED:
                raise ConfigError(f"{where}: not APPROVED")
    return data, hashlib.sha256(raw).hexdigest()


def load_registry(path=CONFIG_DIR / "findings.yaml", require_approved=False):
    """Findings registry as {id: finding}. Fields may be TODO only while PENDING."""
    data, _ = load_config(path, require_approved)
    registry = {}
    for f in data["findings"]:
        missing = [k for k in FINDING_FIELDS if k not in f]
        if missing:
            raise ConfigError(f"finding {f.get('id')!r}: missing {missing}")
        if f["id"] in registry:
            raise ConfigError(f"duplicate finding id {f['id']!r}")
        if f["answer_type"] not in ANSWER_TYPES:
            raise ConfigError(f"finding {f['id']!r}: answer_type must be one of {sorted(ANSWER_TYPES)}")
        if f["answer_type"] == "quantity" and not f.get("unit"):
            raise ConfigError(f"finding {f['id']!r}: quantity finding needs a unit")
        for field, allowed in ALLOWED.items():
            if f[field] != TODO and f[field] not in allowed:
                raise ConfigError(f"finding {f['id']!r}: {field} must be TODO or one of {sorted(allowed)}")
        if f["synonyms_bn"] != TODO and not isinstance(f["synonyms_bn"], list):
            raise ConfigError(f"finding {f['id']!r}: synonyms_bn must be a list")
        registry[f["id"]] = f
    return registry


def require(value, name):
    """A config value an algorithm needs right now. TODO/null stops the run with a clear message."""
    if _unfilled(value):
        raise ConfigError(f"{name} is not set yet (TODO in configs/); it needs clinician/PI input")
    return value


def load_params(path, require_approved=False, section="parameters"):
    """{id: value} for a parameters-style config section."""
    data, _ = load_config(path, require_approved)
    return {p["id"]: p["value"] for p in data[section]}


def load_rules(registry, path=CONFIG_DIR / "rules.yaml", require_approved=False):
    """Rules config with every rule condition checked against the registry (format: rules.yaml header)."""
    data, _ = load_config(path, require_approved)
    for kind in ("isolate_rules", "urgency_rules"):
        for r in data[kind]:
            where = f"{kind} {r.get('id')!r}"
            if not isinstance(r.get("when"), dict) or not r["when"]:
                raise ConfigError(f"{where}: `when` must be a non-empty mapping")
            for fid, cond in r["when"].items():
                if fid not in registry:
                    raise ConfigError(f"{where}: unknown finding {fid!r}")
                if registry[fid]["answer_type"] == "choice3":
                    ok = cond in ("present", "absent")
                else:
                    ok = (isinstance(cond, dict) and len(cond) == 1 and next(iter(cond)) in OPS
                          and type(next(iter(cond.values()))) in (int, float))
                if not ok:
                    raise ConfigError(f"{where}: bad condition {fid}: {cond!r}")
            if kind == "urgency_rules" and r.get("then") not in URGENCY:
                raise ConfigError(f"{where}: `then` must be one of {URGENCY}")
            if kind == "isolate_rules" and "then" in r:
                raise ConfigError(f"{where}: isolate rules have no `then`")
    return data
