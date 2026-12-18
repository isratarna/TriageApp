"""Jev on the Lindvall-lab symptom-detection benchmark (JAMIA Open 2026; github.com/lindvalllab/symptom-extraction-demo,
data copied to cache/lindvall/, commit in cache/lindvall/SOURCE_COMMIT), plus latency timing of hosted LLMs.

  python experiments/lindvall/bench.py jev        # both tasks, every excerpt, 8 parallel requests, $2 cap
  python experiments/lindvall/bench.py timing [azure deployments...]  # 100+100 fixed excerpts, one at a time: jev + Azure (default llama33)
  python experiments/lindvall/bench.py score      # runs/lindvall/results.md

Tasks as in the benchmark (demo.ipynb): "status" = any symptom mentioned (3,085 excerpts); "detail" = which of 16 symptoms
+ other (2,087 excerpts with a symptom). Jev gets the benchmark's own wording as yes/no ("noul") questions, written once
before any result was seen; no tuning on these excerpts.
"""
import csv
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DATA, OUT = ROOT / "cache" / "lindvall", ROOT / "runs" / "lindvall"
SYMPTOMS = ["anxiety", "concentration problems", "constipation", "cough", "diarrhea", "fatigue", "fever", "headache",
            "nausea", "numbness and tingling", "pain", "poor appetite", "rash", "shortness of breath",
            "trouble drinking fluids", "vomiting", "other"]
# The benchmark's system messages (demo.ipynb, cell 0), verbatim.
STATUS_SYSTEM = "Are any medical symptoms mentioned in the transcript"
DETAIL_SYSTEM = ("For each symptom in symptom list return True if present and False if absent from the transcript. "
                 "All symptoms required. Symptom list: " + ", ".join(f"'{s}'" for s in SYMPTOMS))
JEV_CAP_USD = 2.0


def key(s):
    return s.strip().lower().replace(" ", "_").replace("-", "_")


def load(task):
    with open(DATA / f"{task}_data.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def timing_sample(rows, n=100):
    """Fixed sample without randomness: the n excerpts with the smallest sha256 of their text (same on Kaggle)."""
    return sorted(range(len(rows)), key=lambda i: hashlib.sha256(rows[i]["text"].encode()).hexdigest())[:n]


def load_env():
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))


MENTION = " (mentioned at all, even if the patient says they do not have it)"  # post-hoc wording, run "jev-mention"


def jev_questions(task, mention=False):
    verb = "mentioned in the transcript" + MENTION if mention else "present in the transcript"
    if task == "status":
        return {"status": {"type": "noul", "instructions": STATUS_SYSTEM + "?"}}
    others = ", ".join(SYMPTOMS[:-1])
    return {key(s): {"type": "noul", "instructions": (
        f"Is {s} {verb}?" if s != "other" else
        f"Is any symptom other than {others} {verb}?")} for s in SYMPTOMS}


def jev_one(jev, cap, text, task, mention=False):
    worst = 0.001  # ~24k input tokens at $0.042/M; an excerpt plus 17 questions is far below
    if not cap.reserve(worst):
        raise RuntimeError(f"Jev cap ${JEV_CAP_USD} reached")
    t0 = time.perf_counter()
    try:
        resp, meta = jev({"state": text, "questions": jev_questions(task, mention)})
    except Exception:
        cap.settle(worst, 0.0)
        raise
    ms = (time.perf_counter() - t0) * 1000
    cap.settle(worst, meta["cost_usd"])
    return {k: a["noul"] for k, a in resp["answers"].items()}, ms, meta


def done_ids(path):
    if not path.exists():
        return set()
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["i"] for r in rows if "error" not in r}  # failed requests are retried on the next run


def run_jev(workers=8, limit=None, mention=False):
    from triage.adapters import Jev
    from triage.gen_pool import CostCap
    load_env()
    jev, cap = Jev(via="openrouter"), CostCap(OUT / "cost.json", JEV_CAP_USD, (0.042, 0.0))
    lock = threading.Lock()
    for task in ("detail",) if mention else ("status", "detail"):
        rows, path = load(task), OUT / f"jev-{task}{'-mention' if mention else ''}.jsonl"
        todo = [i for i in range(len(rows)) if i not in done_ids(path)][:limit]
        print(f"{task}: {len(todo)} to do", flush=True)

        def one(i):
            probs, ms, meta = jev_one(jev, cap, rows[i]["text"], task, mention)
            rec = {"i": i, "p": probs, "ms": round(ms, 1), "cost_usd": meta["cost_usd"],
                   "input_tokens": meta["input_tokens"], "model_version": meta["model_version"]}
            with lock, open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        with ThreadPoolExecutor(workers) as ex:
            for n, _ in enumerate(ex.map(one, todo), 1):
                if n % 250 == 0:
                    print(f"  {task} {n}/{len(todo)} spent ${cap.spent:.4f}", flush=True)
    print(f"Jev total spent ${cap.spent:.4f}")


def chat(url, headers, body):
    for attempt in range(6):
        try:
            t0 = time.perf_counter()
            r = json.load(urllib.request.urlopen(urllib.request.Request(
                url, data=json.dumps(body).encode(), headers=headers), timeout=180))
            return r, (time.perf_counter() - t0) * 1000
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500 or attempt == 5:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}") from None
            time.sleep(float(e.headers.get("Retry-After") or 2 ** attempt))
        except (urllib.error.URLError, ConnectionError, TimeoutError):  # DNS or dropped connection: retry
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def llm_schema(task):
    names = ["status"] if task == "status" else [s.title().replace(" ", "_") for s in SYMPTOMS]
    return {"type": "object", "properties": {n: {"type": "boolean"} for n in names}, "required": names,
            "additionalProperties": False}


AZURE_PRICES = {"llama33": (0.94, 0.94), "gptoss120": (0.15, 0.60),  # USD per 1M (in, out); src/triage/gen_pool.py
                "phi4": (0.125, 0.50)}  # Azure retail prices API, "Azure Phi Models", read 2026-12-16
REASONING = {"gptoss120": "low"}


def azure(dep, strict=False):
    """call(text, task) -> (answer dict or None, ms, meta) on the Azure AI Services deployment `dep`, the benchmark's
    system prompt plus a JSON-only instruction; spend under the shared Azure cap in runs/gen/cost.json."""
    from triage.gen_pool import CostCap
    load_env()
    url = os.environ["AZURE_AIS_BASE_URL"].rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", "api-key": os.environ["AZURE_AIS_API_KEY"]}
    cap = CostCap(ROOT / "runs" / "gen" / "cost.json", min(70.0, float(os.environ.get("AZURE_CAP", 70))),
                  AZURE_PRICES.get(dep, (5.0, 30.0)))  # AZURE_CAP: a lower cap for one session (PI)

    def call(text, task):
        if not cap.reserve(0.02):
            raise RuntimeError("Azure cap reached")
        schema = llm_schema(task)
        body = {"model": dep, "temperature": 0, "max_tokens": 300,
                "messages": [{"role": "system", "content": (STATUS_SYSTEM if task == "status" else DETAIL_SYSTEM)
                              + "\nAnswer with a JSON object only, with these boolean keys: "
                              + ", ".join(schema["required"])},
                             {"role": "user", "content": text}],
                "response_format": {"type": "json_object"}}
        if strict:  # re-ask of unparsed answers only: the schema itself, enforced by the server
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "answer", "strict": True, "schema": schema}}
        if dep in REASONING:  # reasoning model: its thinking counts as output; lowest effort = closest to "none"
            body.update(max_tokens=4000, reasoning_effort=REASONING[dep])
        r, ms = chat(url, headers, body)
        u = r["usage"]
        cap.settle(0.02, cap.cost(u["prompt_tokens"], u["completion_tokens"]))
        try:
            ans = json.loads(r["choices"][0]["message"]["content"])
        except (json.JSONDecodeError, TypeError):
            ans = None
        return ans, ms, {"model_version": r.get("model"), "output_tokens": u["completion_tokens"]}
    return call


def run_timing(deployments=("llama33",)):
    """One request at a time on the same 100+100 excerpts, so latency is not shared between requests.
    PI rule (docs/decisions.md, 14 Dec 2026): Jev through OpenRouter; every other model through the Azure AI Services
    resource, under the shared Azure cap in runs/gen/cost.json."""
    from triage.adapters import Jev
    from triage.gen_pool import CostCap
    load_env()
    jev = Jev(via="openrouter")
    jcap = CostCap(OUT / "cost.json", JEV_CAP_USD, (0.042, 0.0))

    def jevt(text, task):
        probs, ms, meta = jev_one(jev, jcap, text, task)
        return probs, ms, {"model_version": meta["model_version"]}

    for name, fn in [("jev", jevt)] + [(f"azure-{d}", azure(d)) for d in deployments]:
        path = OUT / f"timing-{name}.jsonl"
        for task in ("status", "detail"):
            rows = load(task)
            have = {(r["task"], r["i"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
            for i in timing_sample(rows):
                if (task, i) in have:
                    continue
                try:
                    ans, ms, meta = fn(rows[i]["text"], task)
                except RuntimeError as e:
                    ans, ms, meta = None, None, {"error": str(e)[:200]}
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"task": task, "i": i, "ms": ms, "ans": ans, **meta}) + "\n")
        print(f"timing {name} done", flush=True)


CONDITIONS = ("clean", "asr15", "lay")  # fixed 14 Dec 2026 (docs/PLAN_V2.md, T4 robustness follow-up)


def noisy_rows(task, cond):
    """[(original row index, text)] for the quarter subset (noisy_subset.json) under a condition."""
    if cond == "clean":
        rows, keep = load(task), json.loads((ROOT / "experiments/lindvall/noisy_subset.json").read_text())[f"{task}_rows"]
        return [(i, rows[i]["text"]) for i in keep]
    with open(DATA / "noisy" / f"{cond}-{task}.csv", encoding="utf-8") as f:
        return [(int(r["i"]), r["text"]) for r in csv.DictReader(f)]


def run_noisy(cond, readers=("jev", "llama33"), workers=8):
    """Robustness runs on the quarter subset: Jev (benchmark wording and post-hoc "mentioned") and Llama 3.3 70B on Azure.
    Clean Jev answers are the full runs' rows (no new calls); everything else is written to runs/lindvall/noisy/<cond>/."""
    from triage.adapters import Jev
    from triage.gen_pool import CostCap
    load_env()
    out = OUT / "noisy" / cond
    out.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    jobs = []
    if "jev" in readers and cond != "clean":
        jev, cap = Jev(via="openrouter"), CostCap(OUT / "cost.json", JEV_CAP_USD, (0.042, 0.0))
        for task, mention in (("status", False), ("detail", False), ("detail", True)):
            def fn(text, task=task, mention=mention):
                probs, ms, meta = jev_one(jev, cap, text, task, mention)
                return {"p": probs, "ms": round(ms, 1), "cost_usd": meta["cost_usd"], "model_version": meta["model_version"]}
            jobs.append((f"jev-{task}{'-mention' if mention else ''}", task, fn))
    if "llama33" in readers:
        call = azure("llama33")
        for task in ("status", "detail"):
            def fn(text, task=task):
                ans, ms, meta = call(text, task)
                return {"ans": ans, "ms": round(ms, 1), **meta}
            jobs.append((f"llama33-{task}", task, fn))
    for name, task, fn in jobs:
        path = out / f"{name}.jsonl"
        todo = [(i, t) for i, t in noisy_rows(task, cond) if i not in done_ids(path)]
        print(f"{cond} {name}: {len(todo)} to do", flush=True)

        def one(it, fn=fn, path=path):
            i, text = it
            try:
                rec = {"i": i, **fn(text)}
            except Exception as e:  # network or API failure: recorded, retried by the next run (done_ids skips it)
                rec = {"i": i, "error": str(e)[:200]}
            with lock, open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, todo))


def run_full(dep, workers=2, limit=None):
    """T4c: an Azure deployment on every excerpt of both tasks (the benchmark's prompt), run by us; resumable."""
    call, lock = azure(dep), threading.Lock()
    for task in ("status", "detail"):
        path = OUT / f"azure-{dep}-{task}.jsonl"
        todo = [(i, r["text"]) for i, r in enumerate(load(task)) if i not in done_ids(path)][:limit]
        print(f"{dep} {task}: {len(todo)} to do", flush=True)

        def one(it, path=path, task=task):
            i, text = it
            try:
                ans, ms, meta = call(text, task)
                rec = {"i": i, "ans": ans, "ms": round(ms, 1), **meta}
            except Exception as e:
                rec = {"i": i, "error": str(e)[:200]}
            with lock, open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, todo))


def reask_unparsed(dep, workers=2):
    """T4c: rows whose answer did not parse (no boolean per key) are asked once more with a strict JSON schema;
    the new record is appended (score.py keeps the last successful record per row). Disclosed in results.md."""
    call, lock = azure(dep, strict=True), threading.Lock()
    for task in ("status", "detail"):
        path = OUT / f"azure-{dep}-{task}.jsonl"
        need = set(llm_schema(task)["required"])
        last = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "error" not in r:
                last[r["i"]] = r
        bad = [i for i in range(len(load(task))) if not (isinstance((last.get(i) or {}).get("ans"), dict)
               and need <= set(last[i]["ans"]) and all(isinstance(last[i]["ans"][k], bool) for k in need))]
        rows = load(task)
        print(f"{dep} {task}: re-asking {len(bad)} unparsed", flush=True)

        def one(i, path=path, task=task):
            try:
                ans, ms, meta = call(rows[i]["text"], task)
                rec = {"i": i, "ans": ans, "ms": round(ms, 1), "reask": "strict-schema", **meta}
            except Exception as e:
                rec = {"i": i, "error": str(e)[:200]}
            with lock, open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, bad))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "jev-mention":  # post-hoc: the benchmark's labels mean "mentioned" (runs/lindvall/results.md)
        run_jev(mention=True)
    elif cmd == "noisy":  # noisy <clean|asr15|lay> [jev] [llama33]
        assert sys.argv[2] in CONDITIONS
        run_noisy(sys.argv[2], tuple(sys.argv[3:]) or ("jev", "llama33"))
    elif cmd == "jev":
        run_jev(limit=int(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif cmd == "full":  # full <deployment> [limit]
        run_full(sys.argv[2], limit=int(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif cmd == "reask":  # reask <deployment>
        reask_unparsed(sys.argv[2])
    elif cmd == "timing":
        run_timing(tuple(sys.argv[2:]) or ("llama33",))
    elif cmd == "score":
        from score import main
        main()
