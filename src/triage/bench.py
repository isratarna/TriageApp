"""Reader benchmark:  python -m triage bench [--readers lexical laya-smart jev ...] [--set probe|scripts]

A fast, versioned, reproducible check of RQ1-style reading quality that needs no case cards or
clinician labels yet, for development and thesis method chapters. It is NOT a study result:
the probe set and script expectations are engineer-written (what the words say), not clinical
gold, and every report says so.

Sets (cases are clusters for the bootstrap):
- probe:    data/bench/probe_v2.yaml, held out from lexicon development (see its header).
- probe-v1: data/bench/probe_v1.yaml, a development set since its first run (see its header).
- probe-v3: data/bench/probe_v3.yaml, held out from the ASR-variant layer and smart-v2 (frozen
           sha256 in data/bench/FROZEN.sha256; see its header).
- synth-test / synth-dev: the synthetic calls (synth.py) with labels by construction; the test
           split uses phrasings held out from training (fine-tuned readers never saw them).
- scripts: configs/live_scripts.yaml, one case per caregiver line, cumulative expectations.
           The lexicon was developed on these, so they are a dev set: never report them as held-out.
Conditions:
- clean:       the text as written.
- asr-<rate>:  simulated speech-recognition noise at a per-word rate (punctuation dropped,
               Bangla spelling confusions, character drops, word drops), seeded. Caveat: the
               spelling confusions overlap the lexicon's spelling folds by design, which favours
               the lexical reader; real ASR transcripts are the real test.
Readers: lexical | laya | laya-smart | jev | jev-smart | oracle-free ablations with options, e.g.
"laya-smart:w=0.5,rotate=0,gate=0". Jev uses OpenRouter when OPENROUTER_API_KEY is set, else
TYPESAFE_API_KEY. Remote readers stop at --max-calls new (uncached) calls and --max-cost USD;
repeated runs replay the cache and cost nothing.

Outputs in runs/bench/<name>/: rows.jsonl (every reading), metrics.json, report.md, table.tex,
figures/*.png, manifest.json (versions, hashes, seeds, settings).
"""
import json
import os
import random
import re
import time
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from . import evaluate as ev
from .cache import ROOT, sha256_json
from .config import CONFIG_DIR, load_registry
from .numbers import parse
from .safety import STATES

BENCH = ROOT / "data" / "bench"
PROBE = BENCH / "probe_v2.yaml"  # held-out; probe_v1.yaml became a dev set (see its header)
OUT = ROOT / "runs" / "bench"
CONFUSIONS = [("ি", "ী"), ("ী", "ি"), ("ু", "ূ"), ("ূ", "ু"), ("শ", "স"), ("স", "শ"), ("ষ", "শ"), ("ণ", "ন"),
              ("ন", "ণ"), ("জ", "য"), ("্ব", ""), ("ড়", "র"), ("ং", "ঙ"), ("ঁ", "")]
PUNCT = re.compile(r"[,;।!?.]")


ROOT_DATA = BENCH.parent


class BudgetExceeded(RuntimeError):
    pass


# ---------------------------------------------------------------- cases and noise

def load_cases(which, registry):
    """[{id, set, variant, tags, turns, expect}] — expectations over every finding."""
    cases = []
    probes = {"probe": [PROBE], "probe-v1": [BENCH / "probe_v1.yaml"], "probe-v3": [BENCH / "probe_v3.yaml"],
              "all": [BENCH / "probe_v1.yaml", PROBE]}
    if which in ("synth-test", "synth-dev"):
        from . import synth
        for c in synth.load(which.split("-")[1]):
            cases.append({"id": c["id"], "set": which, "variant": c["variant"], "tags": c["structures"],
                          "turns": c["turns"], "expect": {**c["labels"], **c["quantities"]}})
    if which == "gen-dev":  # held-out 10% of the judged LLM-written training pool (gen_pool.py); development only
        import json
        for line in (ROOT_DATA / "train_bn" / "pool.jsonl").read_text(encoding="utf-8").split("\n"):
            if not line:
                continue
            c = json.loads(line)
            if c["split"] == "dev":
                cases.append({"id": c["id"], "set": which, "variant": c["variant"], "tags": c["structures"],
                              "turns": c["turns"], "expect": {**c["labels"], **c["quantities"]}})
    if which.startswith("real-"):  # de-identified real calls, PI's machine only (docs/DEIDENTIFICATION.md)
        import json
        read = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x] if p.exists() else []  # noqa: E731
        human = {h["id"]: h for h in read(ROOT_DATA / "real" / "human.jsonl")}
        split = {"real-dev-a": "dev-A", "real-dev-b": "dev-B"}.get(which, "test")
        for c in read(ROOT_DATA / "real" / "calls.jsonl"):
            if c["split"] != split or not c.get("turns"):
                continue
            if which == "real-test-human":  # the PI's corrected labels and speaker tags
                if c["id"] not in human:
                    continue
                h = human[c["id"]]
                turns, expect, skip = h["turns"], h["labels"], []
            elif c.get("silver") is not None:  # two-model agreement; disputed findings are not scored
                turns, expect, skip = c["turns"], c["silver"], c["silver_skip"]
            else:
                continue
            cases.append({"id": c["id"], "set": which, "variant": c["region"], "tags": [c["transcript_source"]],
                          "turns": turns, "expect": expect, "skip": skip})
    for path in probes.get(which, []):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for c in data["cases"]:
            cases.append({**c, "set": f"probe_v{data['version']}"})
    if which in ("scripts", "all"):
        data = yaml.safe_load((CONFIG_DIR / "live_scripts.yaml").read_text(encoding="utf-8"))
        for s in data["scripts"]:
            turns, expect = [], {}
            for k, line in enumerate(s["lines"]):
                turns.append({"speaker": line["speaker"], "text": line["text"]})
                expect.update(line.get("expect", {}))
                if line["speaker"] == "CG":
                    cases.append({"id": f"{s['id']}#{k}", "set": "scripts", "variant": s["variant"],
                                  "tags": s["tags"] or ["plain"], "turns": list(turns), "expect": dict(expect),
                                  "cluster": s["id"]})
    for c in cases:
        bad = [f for f in c["expect"] if f not in registry]
        if bad:
            raise ValueError(f"case {c['id']}: unknown findings {bad}")
        c.setdefault("cluster", c["id"])
        c["turns"] = [{"i": i, **t} for i, t in enumerate(c["turns"])]
    return cases


def asr_noise(text, rate, rng):
    """Simulated speech-recognition output: no punctuation; per word, with probability `rate`,
    one of: a Bangla spelling confusion, a dropped character, a dropped word."""
    words = PUNCT.sub(" ", unicodedata.normalize("NFC", text)).split()
    out = []
    for w in words:
        if rng.random() >= rate:
            out.append(w)
            continue
        op = rng.random()
        if op < 0.6:
            pairs = [(a, b) for a, b in CONFUSIONS if unicodedata.normalize("NFC", a) in w]
            if pairs:
                a, b = rng.choice(pairs)
                w = w.replace(unicodedata.normalize("NFC", a), b, 1)
            out.append(w)
        elif op < 0.85 and len(w) > 3:
            k = rng.randrange(1, len(w) - 1)
            out.append(w[:k] + w[k + 1:])
        elif op >= 0.85:
            continue  # word dropped
        else:
            out.append(w)
    return " ".join(out) or text


_HYPS = {}
ASR_REPO = Path(os.environ.get("TRIAGE_DATASET_REPO", "C:/Users/User/Downloads/doctor patient convo dataset"))


def _local_asr(call_id):
    """Segments [(time, text)] or [(time, text, speaker)] of the offline recogniser for one call: the folder in
    TRIAGE_ASR_DIR (another recogniser, issue #18), else the copy in data/real/local_asr/ (Kaggle snapshot,
    kaggle_push.sh), else the dataset repo's origin/main, read with git show."""
    import subprocess
    other = os.environ.get("TRIAGE_ASR_DIR")
    local = Path(other or CONFIG_DIR.parent / "data" / "real" / "local_asr") / f"{call_id}.json"
    if other or local.exists():  # a call missing from the chosen folder is an error, never the default's text
        return json.loads(local.read_text(encoding="utf-8"))["segments"]
    out = subprocess.run(["git", "-C", str(ASR_REPO), "show", f"origin/main:work/local_asr/{call_id}.json"],
                         capture_output=True, check=True).stdout.decode("utf-8")
    return json.loads(out)["segments"]


def apply_condition(case, condition, seed):
    """clean | asr-<rate> (simulated noise) | asr-run:<run>:<engine>[:<channel>[:<bias on|off>]]: the
    caregiver turns replaced by a real STT engine's transcript of TTS audio (roundtrip.py). Health
    worker turns stay as written (only caregiver lines are synthesized)."""
    if condition == "clean":
        return case
    if condition == "local-asr":  # T2 (docs/issues/issue4): offline recogniser text of the whole call, all CG unless the file has speakers
        segs = _local_asr(case["id"])
        return {**case, "turns": [{"speaker": who[0] if who else "CG", "text": t} for _, t, *who in segs if t.strip()]}
    if condition.startswith("asr-run:"):
        from .roundtrip import load_hypotheses
        _, run_name, engine, *rest = condition.split(":")
        channel, bias = (rest + ["clean", "on"])[:2] if rest else ("clean", "on")
        key = (run_name, engine, channel, bias)
        if key not in _HYPS:
            _HYPS[key] = load_hypotheses(run_name, engine, channel, bias == "on")
        hyps = _HYPS[key]
        missing = [t["text"] for t in case["turns"] if t["speaker"] == "CG" and t["text"] not in hyps]
        if missing:
            raise RuntimeError(f"{condition}: no transcript for {len(missing)} caregiver line(s) of {case['id']}")
        return {**case, "turns": [{**t, "text": hyps[t["text"]]} if t["speaker"] == "CG" else t for t in case["turns"]]}
    rate = float(condition.split("-", 1)[1])
    rng = random.Random(f"{seed}:{condition}:{case['id']}")
    turns = [{**t, "text": asr_noise(t["text"], rate, rng)} for t in case["turns"]]
    return {**case, "turns": turns}


# ---------------------------------------------------------------- readers

def parse_reader(spec):
    name, _, opts = spec.partition(":")
    kw = {}
    for kv in filter(None, opts.split(",")):
        k, v = kv.split("=", 1)
        kw[k] = float(v) if k == "w" else v if k in ("ckpt", "focus") else bool(int(v))  # rotate, gate, repair
    return name, kw


class Budget:
    """Wraps a remote backend: counts new calls and their cost, and stops at the limits."""

    def __init__(self, backend, max_calls, max_cost):
        self.b, self.max_calls, self.max_cost = backend, max_calls, max_cost
        self.calls, self.cost = 0, 0.0
        self.name, self.version, self.remote = backend.name, backend.version, backend.remote

    def __call__(self, request):
        if self.calls >= self.max_calls or self.cost >= self.max_cost:
            raise BudgetExceeded(f"{self.name}: budget reached ({self.calls} new calls, ${self.cost:.5f}); "
                                 "raise --max-calls/--max-cost to continue (cached calls stay free)")
        raw, meta = self.b(request)
        self.calls += 1
        self.cost += meta.get("cost_usd") or 0.0
        return raw, meta


def build_reader(spec, registry, prompts, budget, checkpoint=None):
    from .adapters import Jev, Laya, ModelExtractor
    from .smart import SmartExtractor
    name, kw = parse_reader(spec)
    base, smart = name.removesuffix("-smart"), name.endswith("-smart")
    if name == "lexical":
        return SmartExtractor(None, registry, prompts["extraction"], repair=kw.get("repair", True)), None
    if name == "bert":  # T5b plain-encoder baseline (bert_baseline.py)
        from .bert_baseline import BertReader
        return BertReader(kw.get("ckpt") or checkpoint), None
    if base == "laya":
        backend = Laya()
    elif base == "laya-ft":
        ckpt = kw.get("ckpt") or checkpoint or os.environ.get("TRIAGE_LAYA_CHECKPOINT")
        if not ckpt:
            raise ValueError("laya-ft needs --checkpoint DIR (or TRIAGE_LAYA_CHECKPOINT)")
        backend = Laya(path=ckpt)
    elif base == "jev":
        via = "openrouter" if os.environ.get("OPENROUTER_API_KEY") else "typesafe"
        backend = Budget(Jev(via=via), *budget)
    else:
        raise ValueError(f"unknown reader {spec!r}")
    if smart:
        return SmartExtractor(backend, registry, prompts["extraction"], rotate=kw.get("rotate", True),
                              gate=kw.get("gate", True), weight=kw.get("w"), focus=kw.get("focus", "shared"),
                              repair=kw.get("repair", True)), backend
    return ModelExtractor(backend, registry, prompts["extraction"]), backend


# ---------------------------------------------------------------- run

def run_reader(reader, cases, registry, condition, seed, spec):
    rows, qrows, fails = [], [], []
    choice = [f for f, d in registry.items() if d["answer_type"] == "choice3"]
    for case in cases:
        c = apply_condition(case, condition, seed)
        t0 = time.perf_counter()
        try:
            readings, records = reader.read(c["turns"], list(registry))
        except BudgetExceeded:
            raise
        except Exception as e:  # a failed call is recorded and counted, never skipped silently
            fails.append({"case": c["id"], "error": f"{type(e).__name__}: {e}"})
            continue
        ms = (time.perf_counter() - t0) * 1000
        rec = records[0] if records else {}
        new = [r for r in records if not r.get("cache_hit")]
        meta = {"latency_ms": ms if not records or new else None,  # replayed calls say nothing about speed
                "cost_usd": sum(r.get("cost_usd") or 0 for r in new),
                "calls": sum(r.get("model_calls", 1) for r in new)}
        for fid in choice:
            if fid in c.get("skip", ()):  # silver labels: the two labelling models disagreed, so the truth is unknown
                continue
            want = c["expect"].get(fid, "not_discussed")
            rows.append({"reader": spec, "condition": condition, "case": c["id"], "cluster": c["cluster"],
                         "set": c["set"], "variant": c["variant"], "tags": c["tags"], "finding": fid,
                         "y": STATES.index(want), "p": [readings[fid][s] for s in STATES],
                         "evidence": (rec.get("evidence") or {}).get(fid)})
        for fid, want in c["expect"].items():
            if registry[fid]["answer_type"] != "quantity":
                continue
            span = readings[fid]["span"]
            got = parse(span, registry[fid]["unit"]) if span else None
            qrows.append({"reader": spec, "condition": condition, "case": c["id"], "cluster": c["cluster"],
                          "finding": fid, "want": want, "got": got, "span": span,
                          "ok": got is not None and abs(got - want) < 0.01})
        rows[-1]["_meta"] = meta  # per-case engineering numbers ride on the case's last row
    return rows, qrows, fails


def block(rows, B, seed):
    """Reading metrics with case-cluster bootstrap CIs for accuracy and macro-F1."""
    if not rows:
        return None
    P, y = ev.arrays(rows)
    m = ev.reading_metrics(P, y)
    units = [{"card": r["cluster"], "ok": float(np.argmax(r["p"]) == r["y"]), "r": r} for r in rows]
    m["accuracy_ci"] = ev.cluster_ci(units, lambda us: float(np.mean([u["ok"] for u in us])), B, seed)
    m["macro_f1_ci"] = ev.cluster_ci(units, lambda us: ev.macro_f1(ev.confusion(*ev.arrays([u["r"] for u in us]))),
                                     B, seed)
    pred = P.argmax(1)
    for k, s in enumerate(STATES):
        gold = y == k
        m[f"recall_{s}"] = float((pred[gold] == k).mean()) if gold.any() else None
    disc = y != 2
    m["accuracy_discussed"] = float((pred[disc] == y[disc]).mean()) if disc.any() else None  # stated findings only
    nd = y == 2
    m["false_absent_rate"] = float((pred[nd] == 1).mean()) if nd.any() else None   # never said, read as denied
    pos = y == 0
    m["missed_present_rate"] = float((pred[pos] != 0).mean()) if pos.any() else None
    m["reliability"] = ev.reliability(P, y)
    return m


def engineering(rows):
    metas = [r["_meta"] for r in rows if "_meta" in r]
    lat = [m["latency_ms"] for m in metas if m["latency_ms"] is not None]
    return {"cases": len(metas), "new_calls": sum(m["calls"] for m in metas),
            "cost_usd": sum(m["cost_usd"] for m in metas),
            "latency_ms_median": float(np.median(lat)) if lat else None,
            "latency_ms_p90": float(np.percentile(lat, 90)) if lat else None}


def fit_weight(rows_model, rows_lex):
    """Fusion weight minimizing NLL when pooling a model's raw readings with the lexicon's
    (grid over [0, 1]). Use on train/calibration cases only."""
    from .smart import pool
    key = lambda r: (r["condition"], r["case"], r["finding"])  # noqa: E731
    lex = {key(r): r for r in rows_lex}
    pairs = [(r, lex[key(r)]) for r in rows_model if key(r) in lex]
    best = None
    for w in np.linspace(0, 1, 21):
        nll = 0.0
        for rm, rl in pairs:
            p = pool(dict(zip(STATES, rm["p"])), dict(zip(STATES, rl["p"])), w)
            nll -= np.log(max(p[STATES[rm["y"]]], 1e-12))
        nll /= max(1, len(pairs))
        if best is None or nll < best[1]:
            best = (float(w), float(nll))
    return {"weight": best[0], "nll": best[1], "n": len(pairs)}


def run(readers, which="probe", conditions=("clean",), name=None, seed=0, B=1000, max_calls=80, max_cost=0.05,
        offline=False, fit=False, out_root=OUT, checkpoint=None):
    registry = load_registry()
    prompts = yaml.safe_load((CONFIG_DIR / "prompts.yaml").read_text(encoding="utf-8"))
    cases = load_cases(which, registry)
    name = name or f"{which}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    out = Path(out_root) / name
    (out / "figures").mkdir(parents=True, exist_ok=True)
    all_rows, all_q, failures, metrics, stopped = [], [], {}, {}, None
    for spec in readers:
        reader, backend = build_reader(spec, registry, prompts, (max_calls, max_cost), checkpoint)
        if offline and hasattr(reader, "offline"):
            reader.offline = True
        for cond in conditions:
            try:
                rows, qrows, fails = run_reader(reader, cases, registry, cond, seed, spec)
            except BudgetExceeded as e:
                stopped = str(e)
                break
            all_rows += rows
            all_q += qrows
            failures[f"{spec}|{cond}"] = fails
            m = block(rows, B, seed) or {}
            m["quantity_accuracy"] = float(np.mean([q["ok"] for q in qrows])) if qrows else None
            m["engineering"] = engineering(rows)
            m["failures"] = len(fails)
            by_variant = defaultdict(list)
            by_tag = defaultdict(list)
            for r in rows:
                by_variant[r["variant"]].append(r)
                for t in r["tags"]:
                    by_tag[t].append(r)
            m["by_variant"] = {k: _acc(v) for k, v in sorted(by_variant.items())}
            m["by_tag"] = {k: _acc(v) for k, v in sorted(by_tag.items())}
            metrics[f"{spec}|{cond}"] = m
        if stopped:
            break
    fits = {}
    if fit:
        lex_rows = [r for r in all_rows if r["reader"] == "lexical"]
        for spec in {r["reader"] for r in all_rows} - {"lexical"}:
            if (not parse_reader(spec)[0].endswith("-smart") or parse_reader(spec)[1].get("w") == 1.0) and lex_rows:
                fits[spec] = fit_weight([r for r in all_rows if r["reader"] == spec], lex_rows)
    manifest = {"name": name, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "set": which, "cases": len(cases), "conditions": list(conditions), "readers": list(readers),
                "seed": seed, "bootstrap": B, "max_calls": max_calls, "max_cost": max_cost, "offline": offline,
                "stopped": stopped, "fits": fits,
                "hashes": {p: sha256_json(Path(p).read_text(encoding="utf-8")) for p in (
                    str(PROBE), str(BENCH / "probe_v1.yaml"), str(CONFIG_DIR / "bangla.yaml"), str(CONFIG_DIR / "prompts.yaml"),
                    str(CONFIG_DIR / "live_scripts.yaml"), str(CONFIG_DIR / "lexicon.yaml"))},
                "note": "Engineer-written expectations (what the words say), not clinical gold. Development "
                        "diagnostic, not a study result."}
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "_meta"}, ensure_ascii=False) + "\n")
    (out / "quantities.json").write_text(json.dumps(all_q, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(out, manifest, metrics, all_rows)
    return out, manifest, metrics


def _acc(rows):
    P, y = ev.arrays(rows)
    return {"n": len(rows), "accuracy": float((P.argmax(1) == y).mean())}


# ---------------------------------------------------------------- report

def _f(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def _ci(c):
    lo, hi = c["ci95"]
    return f"{_f(c['estimate'])} [{_f(lo)}, {_f(hi)}]" if lo is not None else _f(c["estimate"])


def write_report(out, manifest, metrics, rows):
    from .report import reliability_figure, table
    head = ["reader · condition", "n", "accuracy [95% CI]", "macro-F1 [95% CI]", "acc. stated", "ECE", "Brier",
            "false absent", "missed present", "quantities", "median ms", "new calls", "cost $"]
    body = []
    for key, m in metrics.items():
        e = m["engineering"]
        body.append([key.replace("|", " · "), m.get("n", 0), _ci(m["accuracy_ci"]) if "accuracy_ci" in m else "–",
                     _ci(m["macro_f1_ci"]) if "macro_f1_ci" in m else "–", _f(m.get("accuracy_discussed")),
                     _f(m.get("ece_15")), _f(m.get("brier")),
                     _f(m.get("false_absent_rate")), _f(m.get("missed_present_rate")), _f(m.get("quantity_accuracy")),
                     _f(e["latency_ms_median"], 0), e["new_calls"], _f(e["cost_usd"], 5)])
    lines = [f"# Reader benchmark: {manifest['name']}", "",
             "> **Development diagnostic, not a study result.** Expectations are engineer-written (what the words "
             "say), not clinician gold labels; native-speaker review is pending. CIs are case-cluster bootstrap "
             f"percentile intervals (B={manifest['bootstrap']}).", "",
             f"Set: `{manifest['set']}` ({manifest['cases']} cases) · conditions: {', '.join(manifest['conditions'])} "
             f"· seed {manifest['seed']} · created {manifest['created']}", ""]
    if manifest["set"] in ("scripts", "all"):
        lines += ["> The lexicon was developed on `configs/live_scripts.yaml`: script rows are a dev set and favour "
                  "the lexical reader. Report the held-out probe set.", ""]
    if manifest["stopped"]:
        lines += [f"> **Stopped early:** {manifest['stopped']}", ""]
    lines += ["## Readings (23 present/absent/not-discussed findings per case)", "", table(head, body), "",
              "*Acc. stated*: accuracy on the findings the case states (present or absent); most rows are "
              "not-discussed, so overall accuracy alone flatters every reader. *False absent*: never mentioned but "
              "read as denied. *Missed present*: stated but not read as present.",
              ""]
    variants = sorted({v for m in metrics.values() for v in m.get("by_variant", {})})
    if variants:
        lines += ["## Accuracy by language variant", "",
                  table(["reader · condition"] + variants,
                        [[k.replace("|", " · ")] + [_f(m["by_variant"].get(v, {}).get("accuracy")) for v in variants]
                         for k, m in metrics.items()]), ""]
    tags = sorted({t for m in metrics.values() for t in m.get("by_tag", {})})
    if tags:
        lines += ["## Accuracy by case type", "",
                  table(["reader · condition"] + tags,
                        [[k.replace("|", " · ")] + [_f(m["by_tag"].get(t, {}).get("accuracy")) for t in tags]
                         for k, m in metrics.items()]), ""]
    if manifest["fits"]:
        lines += ["## Fitted fusion weights (use only when this run is on training data)", "",
                  table(["reader", "weight", "NLL", "n"], [[k, v["weight"], _f(v["nll"]), v["n"]]
                                                           for k, v in manifest["fits"].items()]), ""]
    figs = out / "figures"
    for key, m in metrics.items():
        if m.get("reliability"):
            fn = re.sub(r"[^a-zA-Z0-9.-]+", "_", key) + "_reliability.png"
            reliability_figure(figs / fn, key.replace("|", " · "), m)
            lines.append(f"![reliability {key}](figures/{fn})")
    lines += ["", "Every reading, with the words it was based on (smart readers), is in `rows.jsonl`.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    tex = ["\\begin{tabular}{lrrrrr}", "\\toprule",
           "Reader (condition) & $n$ & Accuracy [95\\% CI] & Macro-F1 & ECE & False absent \\\\", "\\midrule"]
    for key, m in metrics.items():
        if "accuracy_ci" not in m:
            continue
        a = m["accuracy_ci"]
        tex.append(f"{key.replace('|', ' (') + ')'} & {m['n']} & {_f(a['estimate'])} [{_f(a['ci95'][0])}, "
                   f"{_f(a['ci95'][1])}] & {_f(m['macro_f1'])} & {_f(m['ece_15'])} & "
                   f"{_f(m['false_absent_rate'])} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (out / "table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
