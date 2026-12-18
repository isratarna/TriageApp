"""Model labels for the de-identified real calls (data/real/calls.jsonl, after real_remote.py). PI decision
2026-12-11: no human labels (no time); the test labels are model-made too. Three labelling models read each
call's checked turns and state all 23 three-way findings; each finding takes the MAJORITY answer, and only cells
where all three differ go in `silver_skip` (left out of scoring).
Models, all on the PI's paid Azure credit, never a free tier (docs/DEIDENTIFICATION.md principle 3):
gpt-4.1-mini (Azure OpenAI, strict JSON schema), Llama 3.3 70B (Azure AI Services, json_object; a missing key
counts as not_discussed) and gpt-oss-120b (Azure AI Services, strict JSON schema; the strongest of the three).
Shares the $30 cap file. Usage: python experiments/real_labels.py
"""
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from triage.__main__ import load_dotenv  # noqa: E402
from triage.cache import ROOT, cached_call  # noqa: E402
from triage.config import load_registry  # noqa: E402
from triage.gen_pool import JUDGE_MAX_OUT, JUDGE_PRICES, CostCap, azure_chat, judge_chat  # noqa: E402

PATH = Path("data/real/calls.jsonl")
STATES = ["present", "absent", "not_discussed"]


def prompt(call, choice, registry):
    text = "\n".join(f"{t['speaker']}: {t['text']}" for t in call["turns"])
    return (
        "Read this phone call to a TV or radio health show. HW is the show's side (doctor or host), CG is the caller. "
        "The PATIENT is the person the caller asks about; it may be the caller. For each symptom below, say what the "
        "call establishes about the PATIENT: present (the caller says the patient has it, even hedged), absent (the "
        "caller says the patient does not have it), or not_discussed (never said about the patient; symptoms of other "
        "people, and the doctor's general advice, do not count). If the caller corrects themselves, use the final "
        "answer. Placeholders like [নাম] and [স্থান] replace removed names and places. Answer with one JSON object "
        "mapping every symptom id to its state.\nSymptoms:\n"
        + "\n".join(f"- {f}: {registry[f]['en']}" for f in choice) + "\n\nCall:\n" + text)


def main():
    load_dotenv()
    registry = load_registry()
    choice = [f for f, d in registry.items() if d["answer_type"] == "choice3"]
    schema = {"type": "object", "additionalProperties": False, "required": choice,
              "properties": {f: {"type": "string", "enum": STATES} for f in choice}}
    calls = [json.loads(x) for x in PATH.read_text(encoding="utf-8").split("\n") if x]
    todo = [c for c in calls if c.get("turns")]
    cap = CostCap(ROOT / "runs" / "gen" / "cost.json", 30.0, (0.40, 1.60))

    def label(model, c):
        user = prompt(c, choice, registry)
        if model == "gpt-4.1-mini":
            req, fn, backend, price = ({"model": model, "deployment": "mini", "temperature": 0, "max_tokens": 1500,
                                        "system": "You label medical phone calls carefully.", "user": user,
                                        "schema": schema}, azure_chat, "llm-azure-real-labels", (0.40, 1.60))
        else:
            req, fn, backend, price = ({"judge": model, "prompt": user, "schema": schema}, judge_chat,
                                       "llm-judge-real-labels", JUDGE_PRICES[model])
        worst = cap.cost(len(user) * 2, JUDGE_MAX_OUT.get(model, 1500), price)
        if not cap.reserve(worst):
            raise RuntimeError("cost cap reached")
        try:
            rec = cached_call(backend, req, fn)
        except Exception:
            cap.settle(worst, 0.0)
            raise
        cap.settle(worst, 0.0 if rec.get("cache_hit") else cap.cost(rec["input_tokens"], rec["output_tokens"], price))
        got = json.loads(rec["raw_output"])
        return {f: got.get(f, "not_discussed") if got.get(f) in STATES else "not_discussed" for f in choice}

    raw = {}
    models = (("gpt-4.1-mini", 8), ("llama33", 2), ("gptoss120", 8))  # Llama 3.3: 20 requests a minute
    for model, workers in models:  # Llama 3.3 is limited to 20 requests a minute
        def safe(c, model=model):
            try:
                return label(model, c)
            except Exception as e:
                print(f"{c['id']} {model}: {type(e).__name__}: {e}"[:300], flush=True)
                return None
        with ThreadPoolExecutor(workers) as pool:
            raw[model] = dict(zip([c["id"] for c in todo], pool.map(safe, todo)))
        print(model, "labelled", sum(v is not None for v in raw[model].values()), "of", len(todo), flush=True)
    votes_n = collections.Counter()
    pair = collections.Counter()
    names = [m for m, _ in models]
    for c in calls:
        got = {m: raw[m].get(c["id"]) for m in names}
        if not all(got.values()):
            c.update(silver=None, silver_skip=None, silver_raw=None)
            continue
        c["silver"], c["silver_skip"] = {}, []
        for f in choice:
            top, k = collections.Counter(got[m][f] for m in names).most_common(1)[0]
            votes_n[k] += 1
            if k >= 2:
                if top != "not_discussed":
                    c["silver"][f] = top
            else:
                c["silver_skip"].append(f)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                pair[f"{a}~{b}"] += sum(got[a][f] == got[b][f] for f in choice)
        c["silver_raw"] = got
    PATH.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in calls), encoding="utf-8")
    done = [c for c in calls if c.get("silver") is not None]
    cells = len(done) * len(choice)
    print(json.dumps({"calls_labelled": len(done),
                      "cells_unanimous": round(votes_n[3] / max(1, cells), 3),
                      "cells_majority_2_of_3": round(votes_n[2] / max(1, cells), 3),
                      "cells_no_majority": round(votes_n[1] / max(1, cells), 3),
                      "pairwise_agreement": {k: round(v / max(1, cells), 3) for k, v in pair.items()},
                      "stated_labels_kept": sum(len(c["silver"]) for c in done),
                      "skipped_cells": sum(len(c["silver_skip"]) for c in done),
                      "spend": json.loads((ROOT / "runs" / "gen" / "cost.json").read_text())}, indent=1))


if __name__ == "__main__":
    main()
