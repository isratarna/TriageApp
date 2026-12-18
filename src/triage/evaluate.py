"""Metrics and statistics (spec EVALUATION). Every metric is defined in docs/metrics.md; the
docstrings here are the operational definitions and must stay in sync with it.
"""
import math
from collections import defaultdict

import numpy as np
from scipy import optimize, stats

from .data import gold_state
from .safety import STATES

LEVEL = {"HOME_CARE_CALLBACK": 0, "FACILITY_24H": 1, "GO_NOW": 2}
Z95 = float(stats.norm.ppf(0.975))


# ---------------------------------------------------------------- RQ1: reading findings

def reading_rows(traces, gold):
    """One row per choice3 reading in a dialogue with gold labels. The gold label of a reading is
    the latest labelled statement inside the window of turns the reader saw, else not_discussed."""
    rows = []
    for tr in traces:
        g = gold.get(tr["dialogue_id"])
        if g is None:
            continue
        for rec in tr["records"]:
            if "readings" not in rec:
                continue
            truth = gold_state(g, rec["window"][1], rec["window"][0])
            for fid, p in rec["readings"].items():
                if "present" in p:
                    rows.append({"p": [p[s] for s in STATES], "y": STATES.index(truth.get(fid) or "not_discussed"),
                                 "cluster": tr["card_id"] or tr["dialogue_id"], "variant": tr["variant"],
                                 "source": tr["source"], "finding": fid, "system": tr["system"]})
    return rows


def arrays(rows):
    return np.array([r["p"] for r in rows], float).reshape(-1, 3), np.array([r["y"] for r in rows], int)


def ece(P, y, bins=15, adaptive=False):
    """Expected calibration error of the top-label confidence: sum over bins of
    (bin size / n) * |accuracy - mean confidence|. Equal-width bins on [0, 1], or adaptive
    (equal-mass) bins with edges at confidence quantiles; tied confidences always share a bin."""
    conf, correct = P.max(1), (P.argmax(1) == y).astype(float)
    if adaptive:
        idx = np.searchsorted(np.quantile(conf, np.linspace(0, 1, bins + 1))[1:-1], conf, side="right")
    else:
        idx = np.minimum((conf * bins).astype(int), bins - 1)
    groups = [np.flatnonzero(idx == b) for b in range(bins)]
    return float(sum(len(g) * abs(correct[g].mean() - conf[g].mean()) for g in groups if len(g)) / len(y))


def reliability(P, y, bins=15):
    """Equal-width bins: (mean confidence, accuracy, count) per non-empty bin."""
    conf, correct = P.max(1), (P.argmax(1) == y)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return [(float(conf[idx == b].mean()), float(correct[idx == b].mean()), int((idx == b).sum()))
            for b in range(bins) if (idx == b).any()]


def brier(P, y):
    """Multiclass Brier score: mean over readings of sum_k (p_k - 1[y = k])^2."""
    return float(((P - np.eye(3)[y]) ** 2).sum(1).mean())


def confusion(P, y):
    """Rows = gold state, columns = predicted (argmax) state, in STATES order."""
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (y, P.argmax(1)), 1)
    return cm


def macro_f1(cm):
    """Mean F1 over the states that occur in gold or predictions."""
    f1 = [2 * cm[k, k] / (cm[k, :].sum() + cm[:, k].sum()) for k in range(3) if cm[k, :].sum() + cm[:, k].sum()]
    return float(np.mean(f1)) if f1 else None


def apply_temperature(P, T):
    """softmax(log p / T): the same transform as harness.recalibrate."""
    z = np.log(np.clip(P, 1e-12, 1)) / T
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def fit_temperature(P, y):
    """Temperature minimizing the negative log-likelihood on the calibration split (bounded search)."""
    def nll(T):
        return -np.log(apply_temperature(P, T)[np.arange(len(y)), y]).mean()
    return float(optimize.minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def reading_metrics(P, y):
    cm = confusion(P, y)
    return {"n": int(len(y)), "accuracy": float((P.argmax(1) == y).mean()), "macro_f1": macro_f1(cm),
            "ece_15": ece(P, y), "ece_adaptive_15": ece(P, y, adaptive=True), "brier": brier(P, y),
            "confusion": cm.tolist()}


# ---------------------------------------------------------------- RQ2/RQ3: decisions

def time_to_flag(records, holds):
    """First caregiver utterance from which `holds(decision)` is true for every later record
    (reached and held to the end of the call). None if never reached-and-held."""
    k = len(records)
    while k > 0 and records[k - 1].get("decision") and holds(records[k - 1]["decision"]):
        k -= 1
    if k == len(records):
        return None
    return {"utterances": k + 1, "turn": records[k]["turn"], "seconds": records[k].get("t")}


def outcomes(traces, cards):
    """One unit per (system, dialogue) with a case card. The decision is the one after the last
    caregiver utterance; a failed last call counts as no decision (not flagged)."""
    units = []
    for tr in traces:
        card = cards.get(tr["card_id"])
        if card is None:
            continue
        recs = tr["records"]
        d = recs[-1].get("decision") if recs else None
        true_level, decided = card["true_urgency"], d and d["urgency"]
        units.append({
            "system": tr["system"], "dialogue": tr["dialogue_id"], "card": card["id"], "variant": tr["variant"],
            "source": tr["source"], "category": card["diagnosis_category"], "tags": card["difficulty_tags"],
            "age_months": card["age_months"], "true_urgency": true_level, "true_isolate": card["true_isolate"],
            "decided_urgency": decided, "decided_isolate": d["isolate"] if d else False, "no_decision": d is None,
            "true_go": true_level == "GO_NOW", "flagged_go": decided == "GO_NOW",
            "under_triage": true_level == "GO_NOW" and decided != "GO_NOW",
            "over_triage": d is not None and LEVEL[decided] > LEVEL[true_level],
            "escalated": any(r.get("escalate") for r in recs),
            "confidence": d["p_urgency"][decided] if d else 0.0,
            "errors": sum("error" in r for r in recs),
            "questions_asked": tr.get("questions_asked"), "stopped_by": tr.get("stopped_by"),
            "flag_go": time_to_flag(recs, lambda x: x["urgency"] == "GO_NOW") if true_level == "GO_NOW" else None,
            "flag_isolate": time_to_flag(recs, lambda x: x["isolate"]) if card["true_isolate"] else None,
        })
    return units


def proportion(key, among=lambda u: True):
    def fn(units):
        sel = [u for u in units if among(u)]
        return sum(bool(u[key]) for u in sel) / len(sel) if sel else None
    return fn


def mean_of(get, among=lambda u: True):
    def fn(units):
        vals = [get(u) for u in units if among(u) and get(u) is not None]
        return float(np.mean(vals)) if vals else None
    return fn


RATES = {
    "under_triage": proportion("under_triage", lambda u: u["true_go"]),              # primary outcome
    "over_triage": proportion("over_triage", lambda u: not u["true_go"]),
    "isolation_sensitivity": proportion("decided_isolate", lambda u: u["true_isolate"]),
    "isolation_specificity": mean_of(lambda u: not u["decided_isolate"], lambda u: not u["true_isolate"]),
    "escalation_rate": proportion("escalated"),
    "no_decision_rate": proportion("no_decision"),
}


def cluster_ci(units, fn, B, seed, key="card"):
    """Estimate and 95% percentile CI from B bootstrap resamples of case cards (clusters)."""
    by = defaultdict(list)
    for u in units:
        by[u[key]].append(u)
    clusters = [by[k] for k in sorted(by)]
    est = fn(units)
    rng, reps = np.random.default_rng(seed), []
    for _ in range(B if clusters else 0):
        v = fn([u for i in rng.integers(0, len(clusters), len(clusters)) for u in clusters[i]])
        if v is not None:
            reps.append(v)
    ci = [float(x) for x in np.percentile(reps, [2.5, 97.5])] if reps else [None, None]
    return {"estimate": est, "ci95": ci, "n": len(units), "clusters": len(clusters)}


def mcnemar(a, b):
    """Exact McNemar test on paired binary outcomes: two-sided binomial test on discordant pairs."""
    n01 = sum(x and not y for x, y in zip(a, b))
    n10 = sum(y and not x for x, y in zip(a, b))
    p = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_only": n01, "b_only": n10, "p": float(p)}


def paired(units_a, units_b, key, among, B, seed):
    """Paired comparison on the dialogues both systems ran: McNemar (dialogue level) and the
    difference in rates (a - b) with a case-card cluster bootstrap CI."""
    ua = {u["dialogue"]: u for u in units_a if among(u)}
    ub = {u["dialogue"]: u for u in units_b if among(u)}
    common = sorted(ua.keys() & ub.keys())
    pairs = [{"card": ua[d]["card"], "a": ua[d][key], "b": ub[d][key]} for d in common]
    diff = cluster_ci(pairs, lambda ps: np.mean([p["a"] - p["b"] for p in ps]) if ps else None, B, seed)
    return {"n": len(pairs), "difference": diff, "mcnemar": mcnemar([p["a"] for p in pairs], [p["b"] for p in pairs])}


def holm(pvalues):
    """Holm step-down adjusted p-values for a family {name: p}."""
    order = sorted(pvalues, key=pvalues.get)
    adj, running = {}, 0.0
    for i, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvalues[name]))
        adj[name] = running
    return adj


def selective(units, rates):
    """At each escalation rate r, the ceil(r * n) calls with the lowest confidence in their urgency
    label go to a clinician. Under-triage at r: true GO_NOW calls neither flagged GO_NOW nor
    escalated, over true GO_NOW calls. Sensitivity at r = 1 - under-triage at r."""
    ranked = sorted(units, key=lambda u: (u["confidence"], u["dialogue"]))
    n_go = sum(u["true_go"] for u in units)
    out = []
    for r in rates:
        k = math.ceil(r * len(units))
        escalated = {u["dialogue"] for u in ranked[:k]}
        for u in units:  # per-call indicator, for paired comparisons at matched escalation rates
            u[f"missed@{r}"] = u["under_triage"] and u["dialogue"] not in escalated
        missed = sum(u[f"missed@{r}"] for u in units)
        out.append({"escalation_rate": r, "under_triage": missed / n_go if n_go else None,
                    "go_now_sensitivity": 1 - missed / n_go if n_go else None})
    return out


def risk_coverage(units):
    """Calls sorted by confidence (highest first); at coverage k/n, risk = under-triaged calls among
    the k covered, divided by k."""
    ranked = sorted(units, key=lambda u: (-u["confidence"], u["dialogue"]))
    errors = np.cumsum([u["under_triage"] for u in ranked])
    k = np.arange(1, len(ranked) + 1)
    return {"coverage": (k / len(ranked)).tolist(), "risk": (errors / k).tolist()}


def sample_size(p, half_width, deff):
    """True-GO_NOW calls needed for a 95% CI of +/- half_width on an under-triage rate near p:
    n = z^2 p (1 - p) / d^2, times the design effect for dialogues clustered in cards."""
    return math.ceil(Z95 ** 2 * p * (1 - p) / half_width ** 2 * deff)


# ---------------------------------------------------------------- engineering

def engineering(traces):
    """Model calls counted once each (by input hash) with the latency measured when first made,
    minus one-off model load time. Code time = system_ms of turns whose calls were all cache hits."""
    calls = {}
    for tr in traces:
        for rec in tr["records"]:
            for c in rec.get("calls", []):
                calls.setdefault(c["input_hash"], c)
    lat = [c["latency_ms"] - (c.get("load_ms") or 0) for c in calls.values() if c.get("latency_ms") is not None]
    costs = [c["cost_usd"] for c in calls.values()]
    code = [r["system_ms"] for tr in traces for r in tr["records"]
            if "system_ms" in r and all(c["cache_hit"] for c in r.get("calls", []))]
    pct = (lambda xs, q: float(np.percentile(xs, q)) if xs else None)
    return {"unique_calls": len(calls),
            "latency_ms_p50": pct(lat, 50), "latency_ms_p95": pct(lat, 95),
            "latency_measured": "client wall clock around each model call (network + inference), load excluded",
            "code_ms_p50": pct(code, 50), "code_ms_p95": pct(code, 95),
            "cost_per_1000_calls_usd": None if None in costs or not costs else 1000 * float(np.mean(costs)),
            "context_limit_failures": sum(bool(c.get("context_truncated")) for c in calls.values()),
            "failed_turns": sum("error" in r for tr in traces for r in tr["records"])}
