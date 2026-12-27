"""Experiment runner, one command per experiment:  python -m triage run experiments/<name>.yaml

Dev runs use only train/calibration/dev splits and may run on configuration still PENDING
clinician review; their reports are stamped as development diagnostics. The final run (M8)
needs APPROVED configuration, the locked and unchanged test set, and a pre-registration marked
"Status: REGISTERED"; it is never overwritten.
"""
import importlib.metadata as md
import json
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import data
from . import evaluate as ev
from .adapters import CardOracle, ChecklistExtractor, Jev, Laya, LLMTriage, ModelExtractor, OracleExtractor
from .cache import ROOT
from .config import ACCEPTED, CONFIG_DIR, ConfigError, _unfilled, load_params, load_registry, load_rules, load_yaml, require
from .engine import Engine
from .harness import LLMSystem, Pipeline, interactive, replay
from .voi import Selector

RUNS = ROOT / "runs"
PREREG = ROOT / "docs" / "preregistration.md"
CONFIGS = ("findings.yaml", "rules.yaml", "rule_cases.yaml", "analysis.yaml", "prompts.yaml", "lexicon.yaml",
           "bangla.yaml")
PACKAGES = ("numpy", "scipy", "PyYAML", "jsonschema", "laya", "torch", "transformers", "huggingface_hub",
            "anthropic", "openai", "faster-whisper", "matplotlib")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def versions():
    out = {"python": sys.version.split()[0]}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


class Study:
    """Configuration, engine and system builders for one run (APPROVED-only when final)."""

    def __init__(self, final):
        self.final = final
        self.registry = load_registry(CONFIG_DIR / "findings.yaml", require_approved=final)
        self.rules = load_rules(self.registry, CONFIG_DIR / "rules.yaml", require_approved=final)
        self.params = load_params(CONFIG_DIR / "rules.yaml", final)
        self.analysis = load_params(CONFIG_DIR / "analysis.yaml", final)
        self.prompts = load_yaml((CONFIG_DIR / "prompts.yaml").read_text(encoding="utf-8"))
        self.seed = require(self.analysis["seed"], "seed")
        self.engine = Engine(self.registry, self.rules, self.params,
                             require(self.analysis["mc_samples"], "mc_samples"), self.seed)

    def reader_factory(self, spec, offline):
        kind, reg = spec["reader"], self.registry
        if kind in ("laya", "jev"):
            backend = (Laya if kind == "laya" else Jev)(**spec.get("backend", {}))
            ex = ModelExtractor(backend, reg, self.prompts["extraction"], qtype=spec.get("qtype", "choice"),
                                examples=spec.get("examples", True), group_size=spec.get("group_size"), offline=offline)
            return lambda d, c: ex
        if kind in ("lexical", "laya-smart", "jev-smart"):
            from . import bangla
            from .smart import SmartExtractor
            if self.final and bangla.resources().pending:
                raise ConfigError(f"reader {kind} uses configs/bangla.yaml, which is not APPROVED "
                                  f"({len(bangla.resources().pending)} items pending review)")
            backend = None if kind == "lexical" else (Laya if kind == "laya-smart" else Jev)(**spec.get("backend", {}))
            ex = SmartExtractor(backend, reg, self.prompts["extraction"], rotate=spec.get("rotate", True),
                                gate=spec.get("gate", True), weight=spec.get("weight"), offline=offline)
            return lambda d, c: ex
        if kind == "oracle":
            def make(d, c):
                if d is None:
                    return CardOracle(reg, c)
                gold = data.load_gold(d["id"])
                if gold is None:
                    raise RuntimeError(f"oracle needs gold labels for {d['id']}")
                return OracleExtractor(reg, gold)
            return make
        if kind == "checklist":
            ex = ChecklistExtractor(reg)
            return lambda d, c: ex
        raise ValueError(f"unknown reader {kind!r}")

    def system(self, spec, cfg, strategy=None, stop="voi"):
        """Replay: strategy None (VOI suggests NEXT_QUESTION). Interactive: the questioning strategy."""
        offline, window = cfg.get("offline", False), spec.get("window", cfg.get("window"))  # null = full call
        if spec["kind"] == "llm":
            return LLMSystem(LLMTriage(spec["provider"], spec["model"], self.prompts["llm_baseline"],
                                       spec.get("effort"), offline), window, spec["name"])
        temperature = None
        if spec.get("temperature_from"):
            fitted = json.loads((ROOT / spec["temperature_from"]).read_text(encoding="utf-8"))
            temperature = fitted[spec.get("calibrated_as", spec["name"])]["temperature"]
        selector = Selector(self.engine, self.registry, self.params, strategy or "voi", stop, self.seed)
        name = spec["name"] if strategy is None else f"{spec['name']}-{strategy}"
        return Pipeline(name, self.reader_factory(spec, offline), self.engine, self.registry, self.params,
                        window, selector, temperature)


def check_mode(cfg):
    if cfg["mode"] not in ("dev", "final"):
        raise ValueError("mode must be dev or final")
    if cfg["mode"] == "dev":
        if "test" in cfg["splits"]:
            raise RuntimeError("the test split is used only by the final run (M8)")
        return False
    data.require_lock()
    if "Status: REGISTERED" not in PREREG.read_text(encoding="utf-8"):
        raise RuntimeError("docs/preregistration.md is not marked 'Status: REGISTERED'")
    if cfg["splits"] != ["test"]:
        raise RuntimeError("the final run uses exactly the test split")
    if (RUNS / cfg["name"]).exists():
        raise RuntimeError(f"final run {cfg['name']} exists and is never overwritten")
    return True


def load_traces(run_dir):
    return [data.read_json(p) for p in sorted((Path(run_dir) / "traces").rglob("*.json"))]


def run(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    final = check_mode(cfg)
    study = Study(final)
    out = RUNS / cfg["name"]
    if out.exists():
        shutil.rmtree(out)  # dev runs only; check_mode refuses to overwrite a final run
    split, variants = data.split_of(), cfg.get("variants")
    manifest = {"experiment": cfg, "experiment_file": str(Path(path).as_posix()), "mode": cfg["mode"],
                "started_utc": now(), "versions": versions(),
                "config_sha256": {f: data.file_sha256(CONFIG_DIR / f) for f in CONFIGS},
                "pending_config_items": pending_items()}
    if final:
        manifest["test_lock"] = data.require_lock()["lock_sha256"]
        manifest["preregistration_sha256"] = data.file_sha256(PREREG)
    traces = []

    def save(tr):
        data.write_json(out / "traces" / tr["system"] / f"{tr['dialogue_id']}.json", tr)
        traces.append(tr)

    dialogues = [d for d in map(data.read_json, sorted(data.DIALOGUES.glob("*.json")))
                 if split.get(data.unit_key(d)) in cfg["splits"] and (not variants or d["variant"] in variants)]
    for spec in cfg.get("systems", []):
        system = study.system(spec, cfg)
        for d in dialogues:
            save(replay(d, system))
    inter = cfg.get("interactive")
    if inter:
        cards = [c for c in data.load_cards(approved_only=final).values() if split.get(c["id"]) in cfg["splits"]]
        for spec in inter["systems"]:
            for strategy in inter["strategies"]:
                system = study.system(spec, cfg, strategy, inter.get("stop", "voi"))
                for card in cards:
                    for variant in inter["variants"]:
                        cg = data.SimulatedCaregiver(card, study.registry, study.prompts, variant,
                                                     inter["caregiver"], cfg.get("offline", False))
                        save(interactive(card, variant, system, cg, inter["max_questions"]))
    manifest.update(finished_utc=now(), dialogues=len(dialogues), traces=len(traces))
    if final:
        manifest["gold_sha256"] = {p.name: data.file_sha256(p) for p in sorted(data.GOLD.glob("*.json"))}
    calibration = None
    if cfg.get("calibration_from"):
        calibration = json.loads((ROOT / cfg["calibration_from"]).read_text(encoding="utf-8"))
    metrics = evaluate_run(traces, data.load_cards(approved_only=final), study.analysis, split,
                           cfg.get("reference"), calibration)
    data.write_json(out / "manifest.json", manifest)
    data.write_json(out / "metrics.json", metrics)
    export_under_triage(out, traces, metrics)
    from .report import write_report  # matplotlib only when reporting
    return write_report(out, manifest, metrics)


def pending_items():
    n = 0
    for f in CONFIGS:
        cfg = load_yaml((CONFIG_DIR / f).read_text(encoding="utf-8"))
        n += sum(item.get("status") not in ACCEPTED for v in cfg.values() if isinstance(v, list)
                 for item in v if isinstance(item, dict))
    return n


def reading_block(rows, B, seed, temperature=None):
    P, y = ev.arrays(rows)

    def ci(P_fn):
        return {m: ev.cluster_ci(rows, lambda rs: ev.reading_metrics(P_fn(ev.arrays(rs)[0]), ev.arrays(rs)[1])[m]
                                 if rs else None, B, seed, key="cluster")
                for m in ("accuracy", "macro_f1", "ece_15", "ece_adaptive_15", "brier")}

    def by(key):
        groups = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        return {k: ev.reading_metrics(*ev.arrays(g)) for k, g in sorted(groups.items())}

    out = {"overall": ev.reading_metrics(P, y), "ci95": ci(lambda p: p), "reliability": ev.reliability(P, y),
           "by_finding": by("finding"), "by_variant": by("variant"), "by_source": by("source")}
    if temperature:
        PT = ev.apply_temperature(P, temperature)
        out["recalibrated"] = {"temperature": temperature, "overall": ev.reading_metrics(PT, y),
                               "ci95": ci(lambda p: ev.apply_temperature(p, temperature)),
                               "reliability": ev.reliability(PT, y)}
    return out


def age_band(months, edges):
    for lo, hi in zip(edges, edges[1:]):
        if lo <= months < hi:
            return f"{lo}-{hi}m"
    return "outside bands"


def subgroups(units, analysis, B, seed):
    edges = analysis.get("age_bands_months")
    groups = defaultdict(list)
    for u in units:
        groups[f"variant={u['variant']}"].append(u)
        groups[f"category={u['category']}"].append(u)
        for t in u["tags"] or ["none"]:
            groups[f"tag={t}"].append(u)
        if not _unfilled(edges):
            groups[f"age={age_band(u['age_months'], edges)}"].append(u)
    out = {k: ev.cluster_ci(g, ev.RATES["under_triage"], B, seed) for k, g in sorted(groups.items())}
    if _unfilled(edges):
        out["note"] = "age bands pending (analysis.yaml age_bands_months)"
    return out


def evaluate_run(traces, cards, analysis, split, reference=None, calibration=None):
    """All metrics for one run (definitions: docs/metrics.md). Readings from the calibration split
    are left out of reading metrics when a temperature fitted on them is being evaluated."""
    B = require(analysis["bootstrap_replicates"], "bootstrap_replicates")
    seed = require(analysis["seed"], "seed")
    rates = require(analysis["escalation_rates"], "escalation_rates")
    gold = {tr["dialogue_id"]: data.load_gold(tr["dialogue_id"]) for tr in traces if tr["mode"] == "replay"}
    gold = {k: v for k, v in gold.items() if v is not None}
    by_system = defaultdict(list)
    for tr in traces:
        by_system[tr["system"]].append(tr)
    m = {k: {} for k in ("reading", "decisions", "timing", "selective", "risk_coverage", "subgroups",
                         "engineering", "under_triage_cases")}
    m.update(systems=sorted(by_system), n_traces=len(traces), n_gold=len(gold), comparisons={})
    units_by = {}
    for name, trs in sorted(by_system.items()):
        m["engineering"][name] = ev.engineering(trs)
        rows = ev.reading_rows(trs, gold)
        T = calibration.get(name, {}).get("temperature") if calibration else None
        if T:
            rows = [r for r in rows if split.get(r["cluster"]) != "calibration"]
        if rows:
            m["reading"][name] = reading_block(rows, B, seed, T)
        units = units_by[name] = ev.outcomes(trs, cards)
        if not units:
            continue
        m["decisions"][name] = {k: ev.cluster_ci(units, fn, B, seed) for k, fn in ev.RATES.items()}
        flag = lambda key, part: ev.mean_of(lambda u: u[key] and u[key][part])  # noqa: E731
        m["timing"][name] = {
            "utterances_to_go_now": ev.cluster_ci(units, flag("flag_go", "utterances"), B, seed),
            "seconds_to_go_now": ev.cluster_ci(units, flag("flag_go", "seconds"), B, seed),
            "utterances_to_isolate": ev.cluster_ci(units, flag("flag_isolate", "utterances"), B, seed),
            "questions_asked": ev.cluster_ci(units, ev.mean_of(lambda u: u["questions_asked"]), B, seed)}
        m["selective"][name] = ev.selective(units, rates)
        m["risk_coverage"][name] = ev.risk_coverage(units)
        m["subgroups"][name] = subgroups(units, analysis, B, seed)
        m["under_triage_cases"][name] = [u["dialogue"] for u in units if u["under_triage"]]
    if reference in units_by:
        family = {}
        for other in sorted(units_by):
            if other != reference:
                for r in rates:
                    family[f"{other} @ escalation {r}"] = ev.paired(
                        units_by[reference], units_by[other], f"missed@{r}", lambda u: u["true_go"], B, seed)
        adjusted = ev.holm({k: v["mcnemar"]["p"] for k, v in family.items()})
        for k, v in family.items():
            v["mcnemar"]["p_holm"] = adjusted[k]
        m["comparisons"] = {"reference": reference, "outcome": "under-triage at matched escalation rate",
                            "difference": "reference minus comparator", "vs": family}
    p, d, icc, k = (analysis.get(x) for x in ("expected_under_triage_rate", "under_triage_ci_half_width",
                                               "icc_within_card", "dialogues_per_card"))
    if any(_unfilled(x) for x in (p, d, icc, k)):
        m["sample_size"] = {"note": "pending: set expected_under_triage_rate, under_triage_ci_half_width, "
                                    "icc_within_card and dialogues_per_card in configs/analysis.yaml"}
    else:
        deff = 1 + (k - 1) * icc
        m["sample_size"] = {"true_go_now_calls": ev.sample_size(p, d, deff), "design_effect": deff,
                            "inputs": {"p": p, "half_width": d, "icc": icc, "dialogues_per_card": k}}
    return m


def export_under_triage(out, traces, metrics):
    """Error analysis: every under-triaged call with its full trace."""
    wanted = {(s, d) for s, ds in metrics["under_triage_cases"].items() for d in ds}
    for tr in traces:
        if (tr["system"], tr["dialogue_id"]) in wanted:
            data.write_json(out / "under_triage" / f"{tr['system']}__{tr['dialogue_id']}.json", tr)


def calibrate(run_name):
    """Fit one temperature per reader on the calibration split of a finished run (rule 6: only
    after the test set is locked, never on test data)."""
    data.assert_not_test(["calibration"])
    run_dir = RUNS / run_name
    split = data.split_of()
    out = {}
    for name, trs in sorted(_by_system(load_traces(run_dir)).items()):
        cal = [tr for tr in trs if split.get(tr["card_id"] or tr["dialogue_id"]) == "calibration"]
        gold = {tr["dialogue_id"]: g for tr in cal if (g := data.load_gold(tr["dialogue_id"]))}
        rows = ev.reading_rows(cal, gold)
        if rows:
            P, y = ev.arrays(rows)
            out[name] = {"temperature": ev.fit_temperature(P, y), "n_readings": len(rows), "split": "calibration",
                         "fitted_utc": now()}
    data.write_json(run_dir / "calibration.json", out)
    return out


def _by_system(traces):
    g = defaultdict(list)
    for tr in traces:
        g[tr["system"]].append(tr)
    return g
