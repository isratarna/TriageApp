"""Step 2 of the real-call pipeline (docs/DEIDENTIFICATION.md). Both calls go to gpt-4.1-mini on Azure (the PI's
paid credit, never a free tier) and only receive text that has passed the local layers 2-4:
  a. layer 5 name-finder: the model lists identifiers left; they are verified and replaced on this machine;
  b. turn split: the model places HW/CG turn boundaries on the fully de-identified text; a split is accepted only
     if its turns, joined, equal that text once whitespace and '>>' are removed. Failed calls are listed, not used.
Shares the $30 cap file with gen-pool. Usage: python experiments/real_remote.py  ->  data/real/calls.jsonl updated
"""
import collections
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from triage import deid  # noqa: E402
from triage.__main__ import load_dotenv  # noqa: E402
from triage.cache import ROOT, cached_call  # noqa: E402
from triage.gen_pool import CostCap, azure_chat  # noqa: E402

PRICE = (0.40, 1.60)  # gpt-4.1-mini global, per 1M tokens (prices.azure.com, 2026-12-11)
TURN_SYSTEM = (
    "You split a transcript of a TV or radio health call-in show into speaker turns. Speakers: HW = anyone on the "
    "show's side (the doctor, the host or presenter); CG = the caller who phoned in, whether the patient or a "
    "relative. Copy the transcript text exactly and in order, character for character: do not translate, correct, "
    "summarise, add or remove anything. Only decide where each turn starts and who speaks it. '>>' marks in the "
    "input are speaker changes; leave them out of the turns. Placeholders like [নাম] and [স্থান] stay as they are.")
TURN_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["turns"], "properties": {"turns": {
    "type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["speaker", "text"],
                               "properties": {"speaker": {"type": "string", "enum": ["HW", "CG"]},
                                              "text": {"type": "string"}}}}}}
norm = lambda s: re.sub(r"[\s>]+", "", s)  # noqa: E731
PATH = Path("data/real/calls.jsonl")


def main():
    load_dotenv()
    calls = [json.loads(x) for x in PATH.read_text(encoding="utf-8").split("\n") if x]
    assert all("turns" not in c for c in calls), "run prepare_real.py first: this step expects fresh local output"
    cap, protect = CostCap(ROOT / "runs" / "gen" / "cost.json", 30.0, PRICE), deid.protected_words()

    def ask(backend, system, user, schema):
        req = {"model": "gpt-4.1-mini", "deployment": "mini", "temperature": 0, "max_tokens": 8000,
               "system": system, "user": user, "schema": schema}
        worst = cap.cost(len(user) + len(system), 8000)
        if not cap.reserve(worst):
            raise RuntimeError("cost cap reached")
        try:
            rec = cached_call(backend, req, azure_chat)
        except Exception:
            cap.settle(worst, 0.0)
            raise
        cap.settle(worst, 0.0 if rec.get("cache_hit") else cap.cost(rec["input_tokens"], rec["output_tokens"]))
        return json.loads(rec["raw_output"]), rec.get("model_version")

    def one(c):
        try:
            found, _ = ask("llm-azure-real-deid", deid.LLM_SYSTEM, c["text"], deid.LLM_SCHEMA)
            text, n = deid.from_llm(c["text"], found["items"], protect)
            c = {**c, "text": text, "deid": dict(collections.Counter(c["deid"]) + n)}
            split, version = ask("llm-azure-real-turns", TURN_SYSTEM, text, TURN_SCHEMA)
        except Exception as e:
            return {**c, "turns": None, "turns_error": f"{type(e).__name__}: {e}"[:300]}
        turns = [t for t in split["turns"] if t["text"].strip()]
        ok = norm("".join(t["text"] for t in turns)) == norm(text)
        return {**c, "turns": turns if ok else None, "turns_error": None if ok else "text changed",
                "turns_model": version}

    with ThreadPoolExecutor(8) as pool:
        out = list(pool.map(one, calls))
    PATH.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in out), encoding="utf-8")
    bad = [c for c in out if c["turns"] is None]
    total = sum((collections.Counter(c["deid"]) for c in out), collections.Counter())
    print(json.dumps({"turns_ok": len(out) - len(bad), "turns_failed": {c["id"]: c["turns_error"] for c in bad},
                      "replacements_by_layer": dict(sorted(total.items())),
                      "spend": json.loads((ROOT / "runs" / "gen" / "cost.json").read_text())},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
