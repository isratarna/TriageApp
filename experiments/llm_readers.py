"""Hosted general-LLM reference readers on the de-identified real calls (bench sets real-dev-b, real-dev-a, real-test).

Each model reads a case with the SAME labelling prompt and 23-finding schema as experiments/real_labels.py, so the
comparison with Laya and Jev is like-for-like. Outputs runs/bench/llm-<short>--<set>/ in the bench row format
(rows.jsonl, metrics.json, manifest.json, failures.json). Responses are cached (cache/llm-reader-<short>/), so reruns
are free and resumable.

Models (the three labelling models are never used as readers: gpt-4.1-mini, Llama 3.3 70B, gpt-oss-120b/20b):
  phi4               Azure AI Services deployment `phi4` (AZURE_AIS_*), json_object, $30 cap via runs/gen/cost.json
  gemini-3.8-flash   Gemini free tier, interactions API (as judge_chat), no cap spend
  qwen3.8-27b        Groq, chat completions, strict json_schema (Groq's docs list strict for this model), free tier

Usage: python experiments/llm_readers.py --model phi4 --set real-dev-b [--limit N]
"""
import argparse
import hashlib
import inspect
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np  # noqa: E402

import real_labels  # noqa: E402  (prompt(), the labelling prompt, unchanged)
from triage import evaluate as ev  # noqa: E402
from triage.__main__ import load_dotenv  # noqa: E402
from triage.bench import load_cases  # noqa: E402
from triage.cache import cached_call, sha256_json  # noqa: E402
from triage.config import load_registry  # noqa: E402
from triage.gen_pool import DailyLimit, CostCap, judge_chat  # noqa: E402
from triage.safety import STATES  # noqa: E402
from triage.speech import _http, _key  # noqa: E402

OUT = ROOT / "runs" / "bench"
CAP_FILE = ROOT / "runs" / "gen" / "cost.json"
BANNED = ("gpt-4.1", "llama", "gpt-oss-120b", "gpt-oss-20b", "gpt-oss")  # the labelling models, any provider

# Azure Retail Prices API (prices.azure.com, Azure Phi Models): Phi-4-Input 0.000125 and Phi-4-Output 0.0005 USD per 1K
# tokens, i.e. 0.125 and 0.50 per 1M (meters seen in eastus2/southcentralus/swedencentral). The AIS resource is in
# Japan East and that region was not in the fetched page, so the cap uses these values as a stated assumption.
READERS = {
    "phi4": {"provider": "azure", "model": "phi4", "price": (0.125, 0.50), "gap": 0.5, "workers": 2, "max_out": 1500},
    "gemini-3.8-flash": {"provider": "gemini", "model": "gemini-3.8-flash", "price": (0.0, 0.0), "gap": 6.0,
                         "workers": 1, "max_out": 1500},
    "qwen3.8-27b": {"provider": "groq", "model": "qwen/qwen3.8-27b", "price": (0.0, 0.0), "gap": 3.0, "workers": 1,
                    "max_out": 4000, "strict": True},
    # 2026-12-12: strict json_schema failed on ~35% of real calls (Groq HTTP 400 "Generated JSON does not match the
    # expected schema" / "Failed to generate JSON"), not at random; json_object mode is the reported configuration.
    "qwen3.8-27b-json": {"provider": "groq", "model": "qwen/qwen3.8-27b", "price": (0.0, 0.0), "gap": 3.0,
                         "workers": 1, "max_out": 4000, "strict": False},
    # OpenRouter (paid; prices per 1M in/out from openrouter.ai/api/v1/models, read 2026-12-12). Own cap file
    # (OR_CAP_USD) so these readers can never eat the credit Jev needs. json_object mode (OpenRouter API docs).
    "deepseek-v4.1-flash": {"provider": "openrouter", "model": "deepseek/deepseek-v4.1-flash", "price": (0.05, 0.48),
                            "gap": 0.3, "workers": 4, "max_out": 3000},
    # first DeepSeek configuration failed on ~35% of calls with finish_reason=length (reasoning tokens use the
    # output budget); reasoning switched off per openrouter.ai/docs/use-cases/reasoning-tokens (effort "none").
    "deepseek-v4.1-flash-noreason": {"provider": "openrouter", "model": "deepseek/deepseek-v4.1-flash",
                                     "price": (0.05, 0.48), "gap": 0.3, "workers": 4, "max_out": 3000,
                                     "reasoning": {"effort": "none"}},
    "claude-haiku-5.5": {"provider": "openrouter", "model": "anthropic/claude-haiku-5.5", "price": (0.10, 0.50),
                         "gap": 0.3, "workers": 4, "max_out": 3000},
    "qwen4-35b-a3b": {"provider": "openrouter", "model": "qwen/qwen4-35b-a3b", "price": (0.024, 0.144),
                      "gap": 0.3, "workers": 4, "max_out": 3000},
}
OR_CAP_FILE, OR_CAP_USD = ROOT / "runs" / "gen" / "openrouter_readers_cost.json", 1.20


def openrouter_chat(req):
    """One OpenRouter chat completion (OpenAI-compatible, json_object)."""
    body = {"model": req["model"], "temperature": 0, "max_tokens": req["max_out"],
            "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": req["prompt"]}]}
    if req.get("reasoning"):
        body["reasoning"] = req["reasoning"]
    r = _http("https://openrouter.ai/api/v1/chat/completions", json.dumps(body).encode(),
              {"Authorization": f"Bearer {_key('OPENROUTER_API_KEY')}", "Content-Type": "application/json"}, timeout=240)
    ch = r["choices"][0]
    if ch.get("finish_reason") not in ("stop", None):
        raise RuntimeError(f"finish_reason={ch.get('finish_reason')}")
    text = ch["message"]["content"] or ""
    a, b = text.find("{"), text.rfind("}")  # some models wrap the object in prose or a code fence
    u = r.get("usage", {})
    return text[a:b + 1] if a >= 0 else text, {
        "model": req["model"], "model_version": r.get("model"), "input_tokens": u.get("prompt_tokens", 0),
        "output_tokens": u.get("completion_tokens", 0), "request_id": r.get("id"), "context_truncated": False,
        "provider_cost": u.get("cost")}


class Throttle:
    """Spaces network calls at least `gap` seconds apart (free-tier request limits); shared by the workers."""

    def __init__(self, gap):
        self.gap, self.lock, self.next = gap, threading.Lock(), 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next)
            self.next = start + self.gap
        time.sleep(start - now)


def groq_chat(req):
    """One Groq chat completion (OpenAI-compatible). strict json_schema when req['strict'], else json_object."""
    fmt = ({"type": "json_schema", "json_schema": {"name": "states", "strict": True, "schema": req["schema"]}}
           if req["strict"] else {"type": "json_object"})
    body = {"model": req["model"], "temperature": 0, "response_format": fmt,
            "messages": [{"role": "user", "content": req["prompt"]}]}
    r = _http("https://api.groq.com/openai/v1/chat/completions", json.dumps(body).encode(),
              {"Authorization": f"Bearer {_key('GROQ_API_KEY')}", "Content-Type": "application/json"}, timeout=240)
    ch = r["choices"][0]
    if ch["finish_reason"] != "stop":
        raise RuntimeError(f"finish_reason={ch['finish_reason']}")
    u = r["usage"]
    return ch["message"]["content"], {"model": req["model"], "model_version": r.get("model"),
                                      "input_tokens": u["prompt_tokens"], "output_tokens": u["completion_tokens"],
                                      "request_id": r.get("id"), "context_truncated": False}


def call_model(spec, req):
    if spec["provider"] == "openrouter":
        return openrouter_chat({"model": spec["model"], "prompt": req["prompt"], "max_out": spec["max_out"],
                                "reasoning": spec.get("reasoning")})
    if spec["provider"] == "groq":
        return groq_chat({"model": spec["model"], "prompt": req["prompt"], "schema": req["schema"],
                          "strict": spec["strict"]})
    # Azure AIS (judge_chat's phi4 path: json_object, temperature 0) or Gemini (interactions API, free tier)
    return judge_chat({"judge": spec["model"], "prompt": req["prompt"], "schema": req["schema"]})


class Stop(RuntimeError):
    pass


def run(short, which, limit=None, workers=None):
    spec = READERS[short]
    if any(b in spec["model"].lower() for b in BANNED):
        raise SystemExit(f"{short}: refused, a labelling model cannot be a reader")
    registry = load_registry()
    choice = [f for f, d in registry.items() if d["answer_type"] == "choice3"]
    schema = {"type": "object", "additionalProperties": False, "required": choice,
              "properties": {f: {"type": "string", "enum": STATES} for f in choice}}
    out = OUT / f"llm-{short}--{which}"
    man = out / "manifest.json"
    if which == "real-test" and man.exists() and json.loads(man.read_text(encoding="utf-8")).get("stopped") is None:
        raise SystemExit("real-test is run once per model; this model's real-test run already exists")
    cases = load_cases(which, registry)[:limit]
    backend = f"llm-reader-{short}"
    cap = (CostCap(OR_CAP_FILE, OR_CAP_USD, spec["price"]) if spec["provider"] == "openrouter"
           else CostCap(CAP_FILE, 30.0, spec["price"]))
    throttle = Throttle(spec["gap"])
    stop, stats, failures, results = threading.Event(), {"new": 0, "hit": 0}, [], {}
    meta_log = []
    lock = threading.Lock()

    def read_case(case):
        if stop.is_set():
            return
        user = real_labels.prompt(case, choice, registry)
        req = {"model": spec["model"], "prompt": user, "schema": schema, "strict": spec.get("strict", False)}
        worst = cap.cost(len(user) * 2, spec["max_out"], spec["price"])
        if not cap.reserve(worst):
            stop.set()
            raise Stop("cost cap reached")

        def fn(r):
            throttle.wait()
            return call_model(spec, r)
        try:
            rec = cached_call(backend, req, fn)
        except DailyLimit as e:
            cap.settle(worst, 0.0)
            stop.set()
            raise Stop(f"daily limit: {str(e)[:200]}")
        except Exception as e:  # recorded, not retried with other settings; the case is left out
            cap.settle(worst, 0.0)
            with lock:
                failures.append({"case": case["id"], "error": f"{type(e).__name__}: {str(e)[:300]}"})
            return
        cost = 0.0 if rec.get("cache_hit") else cap.cost(rec["input_tokens"], rec["output_tokens"], spec["price"])
        cap.settle(worst, cost)
        with lock:
            stats["hit" if rec.get("cache_hit") else "new"] += 1
            if not rec.get("cache_hit"):
                meta_log.append({"cost": cost, "lat": rec.get("latency_ms"), "in": rec["input_tokens"],
                                 "out": rec["output_tokens"], "version": rec.get("model_version")})
        try:
            got = json.loads(rec["raw_output"])
        except ValueError:
            with lock:
                failures.append({"case": case["id"], "error": "output is not JSON"})
            return
        results[case["id"]] = {f: got.get(f) if got.get(f) in STATES else "not_discussed" for f in choice}

    t0 = time.perf_counter()
    stopped = None
    with ThreadPoolExecutor(workers or spec["workers"]) as pool:
        futs = [pool.submit(read_case, c) for c in cases]
        for f in futs:
            try:
                f.result()
            except Stop as e:
                stopped = stopped or str(e)
    print(f"{short} {which}: {len(results)} of {len(cases)} read; new {stats['new']}, cached {stats['hit']}, "
          f"failed {len(failures)}, {time.perf_counter() - t0:.0f}s; stopped: {stopped}", flush=True)

    rows = []
    for case in cases:
        if case["id"] not in results:
            continue
        got = results[case["id"]]
        for fid in choice:  # same loop as bench.run_reader: skipped (disputed silver) findings are left out
            if fid in case.get("skip", ()):
                continue
            want = case["expect"].get(fid, "not_discussed")
            p = [1.0 if s == got[fid] else 0.0 for s in STATES]
            rows.append({"reader": f"llm-{short}", "condition": "clean", "case": case["id"],
                         "cluster": case["cluster"], "set": case["set"], "variant": case["variant"],
                         "tags": case["tags"], "finding": fid, "y": STATES.index(want), "p": p, "evidence": None})
    P, y = ev.arrays(rows)
    pred = P.argmax(1)
    disc, nd, pos = y != 2, y == 2, y == 0
    metrics = {f"llm-{short}|clean": {
        "macro_f1": ev.macro_f1(ev.confusion(P, y)),
        "accuracy_discussed": float((pred[disc] == y[disc]).mean()) if disc.any() else None,
        "false_absent_rate": float((pred[nd] == 1).mean()) if nd.any() else None,
        "missed_present_rate": float((pred[pos] != 0).mean()) if pos.any() else None,
        "n": len(rows)}}
    lat = [m["lat"] for m in meta_log if m["lat"] is not None]
    manifest = {
        "name": f"llm-{short}--{which}", "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reader": f"llm-{short}", "provider": spec["provider"], "model_id_requested": spec["model"],
        "model_versions_served": sorted({m["version"] for m in meta_log if m["version"]}),
        "set": which, "cases_in_set": len(cases), "cases_read": len(results), "failed_cases": len(failures),
        "limit": limit, "stopped": stopped, "temperature": 0 if spec["provider"] != "gemini" else "provider default",
        "max_output_tokens": spec["max_out"], "response_format": "json_schema strict" if spec.get("strict")
        else "json_object" if spec["provider"] != "gemini" else "interactions text/application/json with schema",
        "prompt_sha256": hashlib.sha256(inspect.getsource(real_labels.prompt).encode()).hexdigest(),
        "schema_sha256": sha256_json(schema), "new_calls": stats["new"], "cache_hits": stats["hit"],
        "input_tokens": sum(m["in"] for m in meta_log), "output_tokens": sum(m["out"] for m in meta_log),
        "cost_usd": round(sum(m["cost"] for m in meta_log), 6), "price_usd_per_1M_in_out": list(spec["price"]),
        "latency_ms_median_new_calls": float(np.median(lat)) if lat else None,
        "latency_ms_p90_new_calls": float(np.percentile(lat, 90)) if lat else None,
        "cap_file_spent_usd_after": json.loads(CAP_FILE.read_text())["spent_usd"] if CAP_FILE.exists() else None,
        "note": "Reader scored against model-made silver labels (majority of the three labelling models); "
                "disputed findings left out. Development or held-out reference reading, not clinician gold."}
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    (out / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=1), encoding="utf-8")
    man.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(metrics, indent=1))
    return out, rows


def check_against_baseline(rows, which):
    """Same case ids, findings and gold y as the bench's lexical reader on this set."""
    base = ROOT / "runs" / "bench" / f"baselines--{which}" / "rows.jsonl"
    ref = {(r["case"], r["finding"]): r["y"] for r in map(json.loads, base.read_text(encoding="utf-8").splitlines())
           if r["reader"] == "lexical"}
    mine = {(r["case"], r["finding"]): r["y"] for r in rows}
    same = set(ref) == set(mine) and all(ref[k] == mine[k] for k in mine)
    print(f"check vs baselines--{which}: {len(mine)} rows, keys and y identical: {same}")
    return same


if __name__ == "__main__":
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(READERS))
    ap.add_argument("--set", required=True, choices=["real-dev-b", "real-dev-a", "real-test"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    folder, rows = run(a.model, a.set, a.limit)
    if a.limit is None:
        check_against_baseline(rows, a.set)
